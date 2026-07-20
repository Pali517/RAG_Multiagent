"""API 请求/响应模型。"""

from pydantic import BaseModel, Field, field_validator


_KB_CATEGORIES = {
    "product_spec",
    "pricing",
    "gpu_selection",
    "troubleshooting",
    "best_practice",
    "general",
}


class ChatRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: str = Field(..., min_length=8, max_length=128, description="会话标识，客户端生成 UUID")
    response_model: str | None = Field(
        default=None,
        description="可选回答模型：qwen-turbo / qwen-plus / qwen-max",
    )
    image_data_url: str | None = Field(
        default=None,
        max_length=8_000_000,
        description="可选图片 data URL，格式如 data:image/png;base64,...",
    )

    @field_validator("response_model")
    @classmethod
    def validate_response_model(cls, value: str | None) -> str | None:
        if value is None:
            return value
        allowed = {"qwen-turbo", "qwen-plus", "qwen-max"}
        if value not in allowed:
            raise ValueError(f"response_model 仅支持: {', '.join(sorted(allowed))}")
        return value

    @field_validator("image_data_url")
    @classmethod
    def validate_image_data_url(cls, value: str | None) -> str | None:
        if value is None:
            return value
        allowed_prefixes = (
            "data:image/png;base64,",
            "data:image/jpeg;base64,",
            "data:image/jpg;base64,",
            "data:image/webp;base64,",
            "data:image/gif;base64,",
        )
        if not value.startswith(allowed_prefixes):
            raise ValueError("image_data_url 仅支持 png/jpeg/webp/gif 的 base64 data URL")
        return value


class Citation(BaseModel):
    index: int
    doc_id: str
    title_path: str
    score: float


class ChatResponse(BaseModel):
    answer: str
    intent: str
    model: str | None = None
    citations: list[Citation]
    verified: bool
    session_id: str
    latency_ms: int


class IngestRequest(BaseModel):
    kb_dir: str = Field(default="data/knowledge_base", description="知识库目录路径")


class IngestResponse(BaseModel):
    docs: int
    chunks_new: int
    chunks_skipped: int
    chunks_deleted: int


class KnowledgeDocumentSaveRequest(BaseModel):
    title: str | None = Field(default=None, max_length=120, description="文档标题或文件名")
    category: str = Field(default="general", description="知识分类")
    content: str = Field(..., min_length=1, max_length=1_000_000, description="Markdown/文本内容")
    doc_id: str | None = Field(default=None, max_length=140, description="覆盖保存时使用的文档 ID")
    ingest_now: bool = Field(default=False, description="保存后是否立即手动入库")

    @field_validator("category")
    @classmethod
    def validate_category(cls, value: str) -> str:
        if value not in _KB_CATEGORIES:
            raise ValueError(f"category 仅支持: {', '.join(sorted(_KB_CATEGORIES))}")
        return value

    @field_validator("doc_id")
    @classmethod
    def validate_doc_id(cls, value: str | None) -> str | None:
        if value is None:
            return value
        if not value.endswith(".md") or "/" in value or "\\" in value or ".." in value:
            raise ValueError("doc_id 必须是知识库目录下的单个 .md 文件名")
        return value


class KnowledgeDocumentInfo(BaseModel):
    doc_id: str
    title: str
    category: str
    size_bytes: int
    updated_at: str
    chunk_count: int
    indexed_chunk_count: int | None = None
    status: str
    vector_error: str | None = None


class KnowledgeDocumentResponse(BaseModel):
    doc: KnowledgeDocumentInfo
    ingested: IngestResponse | None = None


class KnowledgeDocumentContentResponse(BaseModel):
    doc: KnowledgeDocumentInfo
    content: str


class KnowledgeChunkPreview(BaseModel):
    index: int
    chunk_hash: str
    title_path: str
    text: str


class KnowledgeChunksResponse(BaseModel):
    doc_id: str
    chunks: list[KnowledgeChunkPreview]


class KnowledgeDeleteResponse(BaseModel):
    ok: bool
    doc_id: str
    chunks_deleted: int = 0
    file_deleted: bool = False
