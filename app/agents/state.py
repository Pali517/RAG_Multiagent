"""LangGraph 全局状态定义与意图枚举。"""

from enum import Enum
from typing import TypedDict

from app.rag.retriever import RetrievedDoc


class Intent(str, Enum):
    """业务意图 → 决定路由到哪个领域专家，以及检索的 category 过滤。"""

    PRODUCT_SPEC = "product_spec"          # 产品规格查询
    PRICING = "pricing"                    # 定价 / 计费
    GPU_SELECTION = "gpu_selection"        # GPU 选型推荐
    TROUBLESHOOTING = "troubleshooting"    # 故障排查
    BEST_PRACTICE = "best_practice"        # 最佳实践
    VISION = "vision"                      # 图片理解 / 多模态问答
    GENERAL = "general"                    # 通用知识问答
    CHITCHAT = "chitchat"                  # 闲聊 / 与业务无关


# 意图 → 知识库分类的映射（None 表示跨分类全库检索）
INTENT_CATEGORY: dict[Intent, str | None] = {
    Intent.PRODUCT_SPEC: "product",
    Intent.PRICING: "pricing",
    Intent.GPU_SELECTION: "gpu",
    Intent.TROUBLESHOOTING: "troubleshooting",
    Intent.BEST_PRACTICE: None,
    Intent.VISION: None,
    Intent.GENERAL: None,
    Intent.CHITCHAT: None,
}


class AgentState(TypedDict, total=False):
    """贯穿整个 LangGraph 流程的共享状态。"""

    # 输入
    query: str                       # 用户原始问题
    history: list[dict[str, str]]    # 会话历史（多轮）
    session_id: str
    response_model: str              # 可选回答模型，影响通用回答与最终生成
    image_data_url: str              # 可选图片 data URL，多模态节点使用

    # 路由阶段
    intent: str                      # Intent 值
    rewritten_query: str             # 结合历史改写后的独立查询

    # 检索阶段
    documents: list[RetrievedDoc]

    # 专家阶段
    expert_analysis: str             # 领域专家的结构化分析

    # 生成阶段
    answer: str
    citations: list[dict]            # 引用溯源 [{doc_id, title_path, score}]

    # 校验阶段
    verified: bool
    verify_feedback: str             # 校验未通过时的修正建议
    regenerate_count: int            # 重生成次数（防死循环）
