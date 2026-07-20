"""结构化日志与 Prometheus 指标：满足可观测性要求。"""

import logging
import time
from contextlib import contextmanager

import structlog
from prometheus_client import Counter, Gauge, Histogram

# ===== Prometheus 指标 =====
REQUEST_COUNT = Counter(
    "rag_requests_total", "问答请求总数", ["intent", "status"]
)
REQUEST_LATENCY = Histogram(
    "rag_request_latency_seconds", "端到端问答延时",
    buckets=(0.5, 1, 2, 3, 5, 8, 13, 21, 34),
)
STAGE_LATENCY = Histogram(
    "rag_stage_latency_seconds", "各阶段延时", ["stage"],
    buckets=(0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8),
)
LLM_TOKENS = Counter(
    "rag_llm_tokens_total", "LLM token 消耗（成本监控）", ["model", "kind"]
)
RETRIEVAL_EMPTY = Counter(
    "rag_retrieval_empty_total", "检索无命中次数（知识库覆盖率监控）"
)
ACTIVE_SESSIONS = Gauge("rag_active_sessions", "活跃会话数")


def setup_logging(level: str = "INFO") -> None:
    logging.basicConfig(level=getattr(logging, level.upper(), logging.INFO), format="%(message)s")
    structlog.configure(
        processors=[
            structlog.processors.TimeStamper(fmt="iso"),
            structlog.processors.add_log_level,
            structlog.processors.JSONRenderer(ensure_ascii=False),
        ],
        wrapper_class=structlog.make_filtering_bound_logger(
            getattr(logging, level.upper(), logging.INFO)
        ),
    )


logger = structlog.get_logger()


@contextmanager
def stage_timer(stage: str):
    """记录管道各阶段耗时，用于定位延时瓶颈。"""
    start = time.perf_counter()
    try:
        yield
    finally:
        STAGE_LATENCY.labels(stage=stage).observe(time.perf_counter() - start)
