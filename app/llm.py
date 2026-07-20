"""统一的 LLM / Embedding / Rerank 客户端封装（通义千问 DashScope）。

- LLM 走 OpenAI 兼容协议（AsyncOpenAI），便于未来切换供应商
- Rerank 走 DashScope 原生 SDK（gte-rerank-v2 暂无 OpenAI 兼容端点）
- 带指数退避重试，符合生产可靠性要求
"""

from typing import Any

from openai import AsyncOpenAI
from tenacity import retry, stop_after_attempt, wait_exponential

from app.config import get_settings
from app.observability import LLM_TOKENS, logger

_settings = get_settings()

_client = AsyncOpenAI(
    api_key=_settings.dashscope_api_key,
    base_url=_settings.llm_base_url,
    timeout=60.0,
    max_retries=0,  # 重试交给 tenacity 统一管理
)


def _get_dashscope():
    """惰性导入 dashscope：其导入链较重（aiohttp/ssl），且可能因环境证书问题失败，
    推迟到真正调用 rerank 时再加载，避免拖垮模块导入与单元测试。"""
    import dashscope

    dashscope.api_key = _settings.dashscope_api_key
    return dashscope


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, max=8))
async def chat(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.3,
    json_mode: bool = False,
    max_tokens: int = 2048,
) -> str:
    """非流式对话调用，记录 token 消耗用于成本监控。"""
    kwargs: dict[str, Any] = {}
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    resp = await _client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        **kwargs,
    )
    if resp.usage:
        LLM_TOKENS.labels(model=model, kind="prompt").inc(resp.usage.prompt_tokens)
        LLM_TOKENS.labels(model=model, kind="completion").inc(resp.usage.completion_tokens)
    return resp.choices[0].message.content or ""


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, max=8))
async def chat_multimodal(
    model: str,
    messages: list[dict[str, Any]],
    temperature: float = 0.2,
    max_tokens: int = 1024,
) -> str:
    """多模态对话调用，支持 OpenAI 兼容的 text + image_url content parts。"""
    resp = await _client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
    )
    if resp.usage:
        LLM_TOKENS.labels(model=model, kind="prompt").inc(resp.usage.prompt_tokens)
        LLM_TOKENS.labels(model=model, kind="completion").inc(resp.usage.completion_tokens)
    return resp.choices[0].message.content or ""


async def chat_stream(
    model: str,
    messages: list[dict[str, str]],
    temperature: float = 0.3,
    max_tokens: int = 2048,
):
    """流式对话，用于降低首字延时（TTFT）。"""
    stream = await _client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=temperature,
        max_tokens=max_tokens,
        stream=True,
        stream_options={"include_usage": True},
    )
    async for chunk in stream:
        if chunk.usage:
            LLM_TOKENS.labels(model=model, kind="prompt").inc(chunk.usage.prompt_tokens)
            LLM_TOKENS.labels(model=model, kind="completion").inc(chunk.usage.completion_tokens)
        if chunk.choices and chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content


@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, max=8))
async def embed(texts: list[str]) -> list[list[float]]:
    """批量向量化。text-embedding-v3 单批上限 10 条，自动分批。"""
    vectors: list[list[float]] = []
    for i in range(0, len(texts), 10):
        batch = texts[i : i + 10]
        resp = await _client.embeddings.create(
            model=_settings.embedding_model,
            input=batch,
            dimensions=_settings.embedding_dim,
        )
        vectors.extend(item.embedding for item in resp.data)
    return vectors


def rerank(query: str, documents: list[str], top_n: int) -> list[tuple[int, float]]:
    """重排：返回 (原始下标, 相关性分) 列表，按分数降序。

    DashScope SDK 为同步接口，调用方需用 asyncio.to_thread 包装。
    """
    if not documents:
        return []
    dashscope = _get_dashscope()
    resp = dashscope.TextReRank.call(
        model=_settings.rerank_model,
        query=query,
        documents=documents,
        top_n=top_n,
        return_documents=False,
    )
    if resp.status_code != 200:
        logger.warning("rerank_failed", code=resp.status_code, message=str(resp.message))
        # 降级：保持原始顺序，给出中性分数，不阻断主流程
        return [(i, 0.5) for i in range(min(top_n, len(documents)))]
    return [(r.index, r.relevance_score) for r in resp.output.results]
