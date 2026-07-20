"""全局配置：基于 pydantic-settings，从环境变量 / .env 加载。"""

from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # ===== LLM（通义千问 DashScope OpenAI 兼容端点）=====
    dashscope_api_key: str = "sk-placeholder"
    llm_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    # 模型分层：路由用 turbo（低延时低成本），专家用 plus，最终生成用 max
    llm_router_model: str = "qwen-turbo"
    llm_expert_model: str = "qwen-plus"
    llm_answer_model: str = "qwen-max"
    llm_vision_model: str = "qwen-vl-plus"
    embedding_model: str = "text-embedding-v3"
    embedding_dim: int = 1024
    rerank_model: str = "gte-rerank-v2"

    # ===== Milvus =====
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "cloud_kb_v1"

    # ===== Redis =====
    redis_url: str = "redis://localhost:6379/0"

    # ===== 检索参数 =====
    chunk_size: int = 512          # token 数，兼顾语义完整与召回粒度
    chunk_overlap: int = 64
    retrieval_top_k: int = 20      # 混合检索粗召回
    rerank_top_n: int = 5          # 重排后进入上下文的条数
    rrf_k: int = 60                # RRF 融合常数
    min_relevance_score: float = 0.35  # 低于此分判定"知识库未覆盖"，走兜底

    # ===== 服务 =====
    app_host: str = "0.0.0.0"
    app_port: int = 8000
    rate_limit_per_minute: int = 30
    session_ttl_seconds: int = 3600
    max_history_turns: int = 6     # 会话记忆窗口
    log_level: str = "INFO"


@lru_cache
def get_settings() -> Settings:
    return Settings()
