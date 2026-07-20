"""无外部依赖的单元测试：分块、RRF 融合、图路由逻辑。

运行：pytest tests/ -v
（不需要 Milvus / Redis / API Key）
"""

import pytest

from app.rag.chunking import Chunk, chunk_markdown
from app.rag.retriever import _rrf_fuse
import app.agents.nodes as agent_nodes
from app.agents.state import AgentState, Intent
from app.agents.graph import MAX_REGENERATE, _after_retriever, _after_router, _after_verifier
from app.rag import kb_manager


# ===== 分块 =====

def test_chunk_markdown_preserves_title_path():
    md = "# 指南\n\n## GPU 对比\n\nA100 显存 80GB。\n\n## 定价\n\n按量计费。"
    chunks = chunk_markdown(md, doc_id="guide.md")
    assert len(chunks) == 2
    assert chunks[0].title_path == "指南 > GPU 对比"
    assert "A100" in chunks[0].text
    assert "【指南 > GPU 对比】" in chunks[0].text  # 标题路径注入正文


def test_chunk_hash_stable_and_unique():
    md = "# T\n\n内容一。\n\n# T2\n\n内容二。"
    c1 = chunk_markdown(md, doc_id="a.md")
    c2 = chunk_markdown(md, doc_id="a.md")
    assert [c.chunk_hash for c in c1] == [c.chunk_hash for c in c2]  # 幂等
    c3 = chunk_markdown(md, doc_id="b.md")
    assert c1[0].chunk_hash != c3[0].chunk_hash  # doc_id 参与哈希


def test_long_section_split_with_metadata():
    body = "这是一个很长的句子，用来填充内容。" * 200
    md = f"# 长文\n\n{body}"
    chunks = chunk_markdown(md, doc_id="long.md", metadata={"category": "gpu"})
    assert len(chunks) > 1
    assert all(c.metadata["category"] == "gpu" for c in chunks)


# ===== 知识库管理 =====

def test_kb_make_doc_id_sanitizes_and_dedupes():
    doc_id = kb_manager.make_doc_id("../A100 价格表.txt", existing={"A100-价格表.md"})
    assert doc_id == "A100-价格表-2.md"


def test_kb_resolve_doc_path_blocks_traversal(tmp_path):
    with pytest.raises(kb_manager.KnowledgeBaseError):
        kb_manager.resolve_doc_path("../secret.md", tmp_path)


def test_kb_save_and_preview_chunks(tmp_path, monkeypatch):
    monkeypatch.setattr(kb_manager.vector_store, "existing_hashes", lambda doc_id: set())

    record = kb_manager.save_document(
        title="A100 手动资料.txt",
        category="gpu_selection",
        content="# A100 手动资料\n\nA100 提供 80GB HBM2e 显存，适合大模型训练。",
        kb_dir=tmp_path,
    )

    assert record.doc_id == "A100-手动资料.md"
    assert record.category == "gpu_selection"
    assert record.chunk_count == 1
    assert record.status == "not_indexed"
    assert (tmp_path / record.doc_id).exists()

    chunks = kb_manager.preview_chunks(record.doc_id, tmp_path)
    assert chunks[0].title_path == "A100 手动资料"
    assert "80GB" in chunks[0].text


# ===== RRF 融合 =====

def _doc(h: str) -> dict:
    return {"chunk_hash": h, "text": h, "doc_id": "d", "category": "g",
            "title_path": "", "score": 0.0}


def test_rrf_dedup_and_boost_common_hits():
    vec = [_doc("a"), _doc("b"), _doc("c")]
    bm25 = [_doc("b"), _doc("d")]
    fused = _rrf_fuse([vec, bm25], k=60)
    hashes = [d["chunk_hash"] for d in fused]
    assert len(hashes) == len(set(hashes)) == 4  # 去重
    assert hashes[0] == "b"  # 双路命中的 b 应排第一


# ===== 图路由逻辑 =====

def test_router_branch():
    assert _after_router({"intent": Intent.VISION.value}) == "vision"
    assert _after_router({"intent": Intent.CHITCHAT.value}) == "chitchat"
    assert _after_router({"intent": Intent.GENERAL.value}) == "chitchat"
    assert _after_router({"intent": Intent.PRICING.value}) == "retriever"


def test_retriever_branch_fallback_on_empty():
    assert _after_retriever({"documents": []}) == "fallback"
    assert _after_retriever({"documents": [object()]}) == "expert"


def test_verifier_branch_regenerate_loop_bounded():
    state: AgentState = {"verified": False, "regenerate_count": 1}
    assert _after_verifier(state) == "answer"  # 未通过且未达上限 → 重生成
    state = {"verified": False, "regenerate_count": MAX_REGENERATE}
    assert _after_verifier(state) == "__end__"  # 达上限强制结束，防死循环
    state = {"verified": True, "regenerate_count": 0}
    assert _after_verifier(state) == "__end__"


@pytest.mark.asyncio
async def test_chitchat_node_calls_llm_for_general_questions(monkeypatch):
    calls = []

    async def fake_chat(**kwargs):
        calls.append(kwargs)
        return "牛顿是经典力学的重要奠基者。"

    monkeypatch.setattr(agent_nodes, "chat", fake_chat)

    result = await agent_nodes.chitchat_node({
        "query": "牛顿是谁？",
        "history": [{"role": "user", "content": "我们聊科学"}],
    })

    assert result["answer"] == "牛顿是经典力学的重要奠基者。"
    assert result["citations"] == []
    assert result["verified"] is True
    assert calls[0]["model"] == agent_nodes._settings.llm_router_model
    assert calls[0]["max_tokens"] == 1024
    assert "通用问题" in calls[0]["messages"][0]["content"]
    assert "我们聊科学" in calls[0]["messages"][1]["content"]


@pytest.mark.asyncio
async def test_chitchat_node_uses_selected_response_model(monkeypatch):
    calls = []

    async def fake_chat(**kwargs):
        calls.append(kwargs)
        return "已使用选择的模型回答。"

    monkeypatch.setattr(agent_nodes, "chat", fake_chat)

    result = await agent_nodes.chitchat_node({
        "query": "解释一下 RAG",
        "history": [],
        "response_model": "qwen-plus",
    })

    assert result["model"] == "qwen-plus"
    assert calls[0]["model"] == "qwen-plus"


@pytest.mark.asyncio
async def test_answer_node_uses_selected_response_model(monkeypatch):
    calls = []

    async def fake_chat(**kwargs):
        calls.append(kwargs)
        return "最终答案"

    monkeypatch.setattr(agent_nodes, "chat", fake_chat)

    result = await agent_nodes.answer_node({
        "rewritten_query": "A100 价格",
        "expert_analysis": "资料显示价格如下。",
        "documents": [],
        "response_model": "qwen-max",
    })

    assert result["answer"] == "最终答案"
    assert result["model"] == "qwen-max"
    assert calls[0]["model"] == "qwen-max"


@pytest.mark.asyncio
async def test_router_accepts_general_intent(monkeypatch):
    async def fake_chat(**kwargs):
        return '{"intent": "general", "rewritten_query": "牛顿是谁？"}'

    monkeypatch.setattr(agent_nodes, "chat", fake_chat)

    result = await agent_nodes.router_node({
        "query": "牛顿是谁？",
        "history": [],
    })

    assert result["intent"] == Intent.GENERAL.value
    assert result["rewritten_query"] == "牛顿是谁？"


@pytest.mark.asyncio
async def test_router_overrides_non_business_misclassification(monkeypatch):
    async def fake_chat(**kwargs):
        return '{"intent": "best_practice", "rewritten_query": "牛顿是谁？"}'

    monkeypatch.setattr(agent_nodes, "chat", fake_chat)

    result = await agent_nodes.router_node({
        "query": "牛顿是谁？",
        "history": [],
    })

    assert result["intent"] == Intent.GENERAL.value


@pytest.mark.asyncio
async def test_fallback_uses_llm_for_non_business_questions(monkeypatch):
    async def fake_chitchat(state):
        return {"answer": "这是通用 LLM 回答。", "citations": [], "verified": True}

    monkeypatch.setattr(agent_nodes, "chitchat_node", fake_chitchat)

    result = await agent_nodes.fallback_node({
        "query": "牛顿是谁？",
        "rewritten_query": "牛顿是谁？",
        "intent": Intent.BEST_PRACTICE.value,
    })

    assert result["answer"] == "这是通用 LLM 回答。"
    assert result["citations"] == []


@pytest.mark.asyncio
async def test_router_short_circuits_image_requests(monkeypatch):
    async def fail_chat(**kwargs):
        raise AssertionError("image requests should not call text router")

    monkeypatch.setattr(agent_nodes, "chat", fail_chat)

    result = await agent_nodes.router_node({
        "query": "这张图里有什么？",
        "history": [],
        "image_data_url": "data:image/png;base64,AAAA",
    })

    assert result["intent"] == Intent.VISION.value
    assert result["rewritten_query"] == "这张图里有什么？"


@pytest.mark.asyncio
async def test_vision_node_calls_multimodal_llm(monkeypatch):
    calls = []

    async def fake_chat_multimodal(**kwargs):
        calls.append(kwargs)
        return "图片中有一台服务器。"

    monkeypatch.setattr(agent_nodes, "chat_multimodal", fake_chat_multimodal)

    result = await agent_nodes.vision_node({
        "query": "请识别图片",
        "history": [],
        "image_data_url": "data:image/png;base64,AAAA",
    })

    assert result["intent"] == Intent.VISION.value
    assert result["answer"] == "图片中有一台服务器。"
    assert result["citations"] == []
    assert result["verified"] is True
    assert calls[0]["model"] == agent_nodes._settings.llm_vision_model
    content = calls[0]["messages"][1]["content"]
    assert content[0]["type"] == "text"
    assert content[1]["type"] == "image_url"
    assert content[1]["image_url"]["url"] == "data:image/png;base64,AAAA"
