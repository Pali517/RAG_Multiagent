"""FastAPI 服务入口。

端点：
- GET  /                前端聊天界面
- GET  /docs            Swagger 交互文档
- POST /api/v1/chat     多轮智能问答（多 Agent 流程）
- POST /api/v1/ingest   触发知识库摄取（增量）
- DELETE /api/v1/session/{id}  清除会话
- GET  /healthz         存活探针
- GET  /readyz          就绪探针（检查 Milvus / Redis 依赖）
- GET  /metrics         Prometheus 指标
"""

import asyncio
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException
from fastapi.responses import FileResponse, PlainTextResponse
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from app.config import get_settings
from app.observability import REQUEST_COUNT, REQUEST_LATENCY, logger, setup_logging
from app.agents.graph import agent_graph
from app.memory import append_turn, clear_history, get_history, get_redis
from app.rag import vector_store
from app.rag.ingest import ingest_directory
from app.rag.retriever import bm25_index
from app.ratelimit import rate_limit
from app.schemas import ChatRequest, ChatResponse, IngestRequest, IngestResponse

settings = get_settings()
_STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def lifespan(app: FastAPI):
    setup_logging(settings.log_level)
    # 启动时初始化向量库集合与 BM25 索引；失败不阻塞启动（readyz 会暴露）
    try:
        await asyncio.to_thread(vector_store.ensure_collection)
        await asyncio.to_thread(bm25_index.rebuild)
    except Exception as e:  # noqa: BLE001
        logger.error("startup_init_failed", error=str(e))
    logger.info("service_started", port=settings.app_port)
    yield


app = FastAPI(title="RAG+ 多 Agent 智能客服平台", version="1.0.0", lifespan=lifespan)


@app.get("/", include_in_schema=False)
async def root() -> FileResponse:
    """前端聊天界面。"""
    return FileResponse(_STATIC_DIR / "index.html")


@app.post("/api/v1/chat", response_model=ChatResponse, dependencies=[Depends(rate_limit)])
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    start = time.perf_counter()
    request_id = uuid.uuid4().hex[:12]
    log = logger.bind(request_id=request_id, session_id=req.session_id)
    log.info("chat_request", query=req.query)

    history = await get_history(req.session_id)
    try:
        result = await agent_graph.ainvoke({
            "query": req.query,
            "history": history,
            "session_id": req.session_id,
            "regenerate_count": 0,
        })
    except Exception as e:  # noqa: BLE001
        REQUEST_COUNT.labels(intent="unknown", status="error").inc()
        log.error("chat_failed", error=str(e))
        raise HTTPException(status_code=502, detail="服务暂时不可用，请稍后重试") from e

    latency = time.perf_counter() - start
    REQUEST_LATENCY.observe(latency)
    intent = result.get("intent", "unknown")
    REQUEST_COUNT.labels(intent=intent, status="ok").inc()

    answer = result.get("answer", "")
    await append_turn(req.session_id, req.query, answer)
    log.info("chat_done", intent=intent, latency_ms=int(latency * 1000),
             verified=result.get("verified"))

    return ChatResponse(
        answer=answer,
        intent=intent,
        citations=result.get("citations", []),
        verified=bool(result.get("verified", False)),
        session_id=req.session_id,
        latency_ms=int(latency * 1000),
    )


@app.post("/api/v1/ingest", response_model=IngestResponse)
async def ingest_endpoint(req: IngestRequest) -> IngestResponse:
    """增量摄取知识库。生产环境应挂在内网 / 加鉴权，由 CI 或定时任务触发。"""
    try:
        stats = await ingest_directory(req.kb_dir)
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=f"目录不存在: {req.kb_dir}") from e
    return IngestResponse(**stats)


@app.delete("/api/v1/session/{session_id}")
async def clear_session(session_id: str) -> dict:
    await clear_history(session_id)
    return {"ok": True}


@app.get("/healthz")
async def healthz() -> dict:
    return {"status": "ok"}


@app.get("/readyz")
async def readyz() -> dict:
    checks = {}
    try:
        await get_redis().ping()
        checks["redis"] = "ok"
    except Exception as e:  # noqa: BLE001
        checks["redis"] = f"error: {e}"
    try:
        ok = await asyncio.to_thread(
            vector_store.get_client().has_collection, settings.milvus_collection
        )
        checks["milvus"] = "ok" if ok else "collection missing"
    except Exception as e:  # noqa: BLE001
        checks["milvus"] = f"error: {e}"
    healthy = all(v == "ok" for v in checks.values())
    if not healthy:
        raise HTTPException(status_code=503, detail=checks)
    return {"status": "ready", **checks}


@app.get("/metrics")
async def metrics() -> PlainTextResponse:
    return PlainTextResponse(generate_latest().decode("utf-8"), media_type=CONTENT_TYPE_LATEST)
