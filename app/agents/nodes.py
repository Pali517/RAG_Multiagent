"""各 Agent 节点实现。

Agent 分工（成本分层）：
- RouterAgent   (qwen-turbo): 意图识别 + 多轮查询改写 —— 高频、轻量
- RetrieverAgent(无 LLM)    : 混合检索 + 重排
- ExpertAgent   (qwen-plus) : 领域专家分析，按意图注入不同领域提示词
- AnswerAgent   (qwen-max)  : 最终答案生成，带引用标注
- VerifierAgent (qwen-plus) : 事实一致性校验，防幻觉；未通过则携带反馈重生成
"""

import json

from app.config import get_settings
from app.observability import RETRIEVAL_EMPTY, logger, stage_timer
from app.llm import chat, chat_multimodal
from app.agents.state import INTENT_CATEGORY, AgentState, Intent
from app.rag.retriever import hybrid_retrieve

_settings = get_settings()

_BUSINESS_KEYWORDS = {
    "云", "云服务", "云服务器", "服务器", "实例", "ecs", "gpu 云", "gpu实例",
    "a100", "h100", "l20", "gn7", "qwen", "按量", "包年包月", "计费", "定价",
    "价格", "规格", "vCPU", "内存", "带宽", "iops", "nvidia-smi", "故障",
    "报错", "架构", "最佳实践", "工单",
}


def _looks_like_business_question(text: str) -> bool:
    normalized = text.lower().replace(" ", "")
    return any(keyword.lower().replace(" ", "") in normalized for keyword in _BUSINESS_KEYWORDS)


def _response_model(state: AgentState, default_model: str) -> str:
    """解析用户选择的文本回答模型；图片理解仍由 vision 节点使用视觉模型。"""
    return state.get("response_model") or default_model

# ============ 1. 路由 Agent ============

_ROUTER_PROMPT = """你是云服务智能客服的路由模块。给定用户问题与会话历史，完成两件事：

1. 意图分类，从以下选项中选一个：
   - product_spec: 产品规格查询（实例规格、CPU/内存/网络参数等）
   - pricing: 定价、计费方式、折扣、账单问题
   - gpu_selection: GPU 选型、推荐、对比（A100/H100/L20 等）
   - troubleshooting: 故障排查、报错、性能问题
   - best_practice: 架构建议、最佳实践、操作指南
   - general: 通用知识问答、写作、翻译、编程、生活常识、与云服务无关的问题
   - chitchat: 问候、寒暄、闲聊

2. 查询改写：结合会话历史，把用户问题改写成一个独立、完整、适合检索的查询
   （补全指代词，如"它多少钱" → "GN7 实例多少钱"）。general/chitchat 时可保留原问题。

分类规则：
- 只有明确涉及云服务器、GPU 云产品、计费、故障排查、架构最佳实践的问题，才归入业务意图。
- 例如"牛顿是谁""帮我写一首诗""Python 怎么排序列表""北京有什么景点"都归入 general。

只输出 JSON：{"intent": "...", "rewritten_query": "..."}"""


async def router_node(state: AgentState) -> AgentState:
    if state.get("image_data_url"):
        return {"intent": Intent.VISION.value, "rewritten_query": state["query"]}

    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in state.get("history", [])[-6:]
    ) or "（无）"
    with stage_timer("router"):
        raw = await chat(
            model=_settings.llm_router_model,
            messages=[
                {"role": "system", "content": _ROUTER_PROMPT},
                {"role": "user", "content": f"会话历史：\n{history_text}\n\n用户问题：{state['query']}"},
            ],
            temperature=0.0,
            json_mode=True,
            max_tokens=256,
        )
    try:
        parsed = json.loads(raw)
        intent = Intent(parsed.get("intent", "general")).value
        rewritten = parsed.get("rewritten_query") or state["query"]
    except (json.JSONDecodeError, ValueError):
        logger.warning("router_parse_failed", raw=raw[:200])
        intent, rewritten = Intent.GENERAL.value, state["query"]
    if intent not in {Intent.GENERAL.value, Intent.CHITCHAT.value}:
        probe = f"{state['query']}\n{rewritten}"
        if not _looks_like_business_question(probe):
            intent = Intent.GENERAL.value
    logger.info("routed", intent=intent, rewritten=rewritten)
    return {"intent": intent, "rewritten_query": rewritten}


# ============ 1.5 图片理解 Agent（多模态）============

_VISION_PROMPT = """你是一个严谨的中文多模态识图助手。根据用户上传的图片和问题作答。

要求：
1. 先观察图片中可见内容，只描述能从图片确认的信息
2. 如果用户问图片里的文字、表格、界面、报错、设备、商品或场景，请尽量提取关键细节
3. 如果无法确认某个细节，明确说明“不确定”或“图片中看不清”
4. 不要编造图片外的信息
5. 如果图片内容与云服务器、GPU、控制台或报错有关，可结合通用运维知识给出下一步建议"""


async def vision_node(state: AgentState) -> AgentState:
    """图片理解 / 图文问答：带图请求直连视觉模型，不走知识库检索。"""
    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in state.get("history", [])[-6:]
    ) or "（无）"
    query = state.get("query") or "请描述这张图片"
    model = _settings.llm_vision_model
    with stage_timer("vision"):
        answer = await chat_multimodal(
            model=model,
            messages=[
                {"role": "system", "content": _VISION_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": f"会话历史：\n{history_text}\n\n用户问题：{query}",
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": state["image_data_url"]},
                        },
                    ],
                },
            ],
            temperature=0.2,
            max_tokens=1024,
        )
    return {
        "intent": Intent.VISION.value,
        "model": model,
        "answer": answer,
        "citations": [],
        "verified": True,
    }


# ============ 2. 检索 Agent（无 LLM，纯工具节点）============

async def retriever_node(state: AgentState) -> AgentState:
    category = INTENT_CATEGORY.get(Intent(state["intent"]))
    docs = await hybrid_retrieve(state["rewritten_query"], category=category)
    if not docs and category:
        # 分类过滤无命中时降级为全库检索，提升召回
        docs = await hybrid_retrieve(state["rewritten_query"], category=None)
    if not docs:
        RETRIEVAL_EMPTY.inc()
    return {"documents": docs}


# ============ 3. 领域专家 Agent ============

_EXPERT_PROMPTS: dict[str, str] = {
    Intent.PRODUCT_SPEC.value: (
        "你是云产品规格专家。基于检索资料，提取与问题相关的精确规格参数"
        "（vCPU、内存、网络带宽、存储 IOPS 等），注意区分相似型号，标注资料出处编号。"
    ),
    Intent.PRICING.value: (
        "你是云服务计费专家。基于检索资料，梳理与问题相关的定价信息：单价、计费粒度、"
        "包年包月与按量付费差异、可用折扣。金额必须严格来自资料，禁止推算未给出的价格。"
    ),
    Intent.GPU_SELECTION.value: (
        "你是 GPU 选型专家。基于检索资料，结合用户场景（训练/推理/显存需求/预算），"
        "对比候选 GPU 的显存、算力、互联带宽与性价比，给出选型逻辑，标注资料出处编号。"
    ),
    Intent.TROUBLESHOOTING.value: (
        "你是云运维故障排查专家。基于检索资料，按'现象 → 可能原因 → 排查步骤 → 解决方案'"
        "组织分析，优先给出可执行的诊断命令或控制台操作路径，标注资料出处编号。"
    ),
    Intent.BEST_PRACTICE.value: (
        "你是云架构最佳实践专家。基于检索资料，总结与问题相关的推荐做法、"
        "注意事项与常见误区，标注资料出处编号。"
    ),
}


def _format_docs(docs) -> str:
    return "\n\n".join(
        f"[{i + 1}] 来源: {d.doc_id} | {d.title_path}\n{d.text}"
        for i, d in enumerate(docs)
    )


async def expert_node(state: AgentState) -> AgentState:
    system = _EXPERT_PROMPTS.get(state["intent"], _EXPERT_PROMPTS[Intent.BEST_PRACTICE.value])
    with stage_timer("expert"):
        analysis = await chat(
            model=_settings.llm_expert_model,
            messages=[
                {"role": "system", "content": system + "\n\n只做事实分析，不直接回答用户。输出要点式分析。"},
                {"role": "user", "content": f"用户问题：{state['rewritten_query']}\n\n检索资料：\n{_format_docs(state['documents'])}"},
            ],
            temperature=0.2,
            max_tokens=1024,
        )
    return {"expert_analysis": analysis}


# ============ 4. 答案生成 Agent ============

_ANSWER_PROMPT = """你是云服务商的智能客服。基于领域专家分析和检索资料，用中文回答用户问题。

要求：
1. 只使用资料中的事实，禁止编造规格、价格或命令
2. 回答中引用事实处标注来源编号，如 [1][2]
3. 结构清晰：直接结论在前，细节展开在后，必要时用列表/表格
4. 若资料不足以完整回答，明确说明哪部分无法确认，并建议联系人工支持
5. 语气专业友好，不堆砌套话"""


async def answer_node(state: AgentState) -> AgentState:
    feedback = state.get("verify_feedback", "")
    feedback_part = f"\n\n上一版回答未通过校验，修正建议：{feedback}" if feedback else ""
    model = _response_model(state, _settings.llm_answer_model)
    with stage_timer("answer"):
        answer = await chat(
            model=model,
            messages=[
                {"role": "system", "content": _ANSWER_PROMPT},
                {"role": "user", "content": (
                    f"用户问题：{state['rewritten_query']}\n\n"
                    f"专家分析：\n{state['expert_analysis']}\n\n"
                    f"检索资料：\n{_format_docs(state['documents'])}{feedback_part}"
                )},
            ],
            temperature=0.3,
            max_tokens=2048,
        )
    citations = [
        {"index": i + 1, "doc_id": d.doc_id, "title_path": d.title_path,
         "score": round(d.score, 4)}
        for i, d in enumerate(state["documents"])
    ]
    return {"answer": answer, "model": model, "citations": citations}


# ============ 5. 校验 Agent ============

_VERIFY_PROMPT = """你是答案质检员。检查客服回答是否满足：
1. 事实一致性：回答中的规格、价格、命令等是否都能在检索资料中找到依据（允许合理转述）
2. 无幻觉：没有资料之外编造的具体数字、型号、API 名称
3. 切题：确实回答了用户问题

只输出 JSON：{"passed": true/false, "feedback": "未通过时给出具体修正建议，通过则为空字符串"}"""


async def verifier_node(state: AgentState) -> AgentState:
    with stage_timer("verify"):
        raw = await chat(
            model=_settings.llm_expert_model,
            messages=[
                {"role": "system", "content": _VERIFY_PROMPT},
                {"role": "user", "content": (
                    f"用户问题：{state['rewritten_query']}\n\n"
                    f"检索资料：\n{_format_docs(state['documents'])}\n\n"
                    f"待校验回答：\n{state['answer']}"
                )},
            ],
            temperature=0.0,
            json_mode=True,
            max_tokens=512,
        )
    try:
        parsed = json.loads(raw)
        passed = bool(parsed.get("passed", True))
        feedback = parsed.get("feedback", "")
    except json.JSONDecodeError:
        passed, feedback = True, ""  # 校验器自身异常时放行，不阻塞主链路
    count = state.get("regenerate_count", 0)
    if not passed:
        logger.warning("verify_failed", feedback=feedback, count=count)
    return {
        "verified": passed,
        "verify_feedback": feedback,
        "regenerate_count": count + (0 if passed else 1),
    }


# ============ 兜底节点 ============

async def fallback_node(state: AgentState) -> AgentState:
    """检索无命中：明确告知未覆盖，避免幻觉，引导人工。"""
    if not _looks_like_business_question(state.get("rewritten_query") or state["query"]):
        logger.info("fallback_to_general_llm", query=state["query"], intent=state.get("intent"))
        return await chitchat_node(state)
    return {
        "answer": (
            "抱歉，当前知识库中没有找到与您问题直接相关的资料，为避免给出不准确的信息，"
            "我不做猜测性回答。您可以：\n"
            "1. 换个说法描述问题（例如补充具体产品型号或报错信息）；\n"
            "2. 通过工单系统联系人工支持获取帮助。"
        ),
        "citations": [],
        "verified": True,
    }


async def chitchat_node(state: AgentState) -> AgentState:
    """通用问题直连轻量模型，不走知识库检索，控制成本与延时。"""
    history_text = "\n".join(
        f"{m['role']}: {m['content']}" for m in state.get("history", [])[-6:]
    ) or "（无）"
    model = _response_model(state, _settings.llm_router_model)
    answer = await chat(
        model=model,
        messages=[
            {"role": "system", "content": (
                "你是一个友好、可靠的中文问答助手。用户提出问候、闲聊或通用问题时，"
                "直接给出有帮助的回答；若问题涉及实时信息、医疗、法律、金融等高风险内容，"
                "说明不确定性并建议用户核实权威来源。"
                "如果用户问题转向云服务器、GPU、定价、故障排查或架构最佳实践，"
                "提醒用户可以继续追问具体云服务问题。"
            )},
            {"role": "user", "content": f"会话历史：\n{history_text}\n\n用户问题：{state['query']}"},
        ],
        temperature=0.7,
        max_tokens=1024,
    )
    return {"answer": answer, "model": model, "citations": [], "verified": True}
