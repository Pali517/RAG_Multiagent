"""知识库文件管理：保存手动资料、预览分块、统计入库状态。"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import frontmatter

from app.rag import vector_store
from app.rag.chunking import Chunk, chunk_markdown

DEFAULT_KB_DIR = Path("data/knowledge_base")
ALLOWED_CATEGORIES = {
    "product_spec",
    "pricing",
    "gpu_selection",
    "troubleshooting",
    "best_practice",
    "general",
}


class KnowledgeBaseError(ValueError):
    """用户输入导致的知识库管理错误。"""


@dataclass(frozen=True)
class DocumentRecord:
    doc_id: str
    title: str
    category: str
    size_bytes: int
    updated_at: str
    chunk_count: int
    indexed_chunk_count: int | None
    status: str
    vector_error: str | None = None


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _kb_path(kb_dir: str | Path = DEFAULT_KB_DIR) -> Path:
    return Path(kb_dir)


def normalize_category(category: str | None) -> str:
    value = (category or "general").strip()
    if value not in ALLOWED_CATEGORIES:
        raise KnowledgeBaseError(f"category 仅支持: {', '.join(sorted(ALLOWED_CATEGORIES))}")
    return value


def make_doc_id(name: str | None, existing: set[str] | None = None) -> str:
    """把用户输入/文件名转换为安全的 Markdown 文档 ID。"""
    existing = existing or set()
    raw = (name or "").strip() or "manual"
    raw = Path(raw.replace("\\", "/")).name
    raw = re.sub(r"\.(md|markdown|txt)$", "", raw, flags=re.IGNORECASE)
    cleaned = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "-", raw).strip(".-_")
    cleaned = cleaned[:96].strip(".-_") or "manual"
    candidate = f"{cleaned}.md"
    if candidate not in existing:
        return candidate
    idx = 2
    while True:
        candidate = f"{cleaned}-{idx}.md"
        if candidate not in existing:
            return candidate
        idx += 1


def resolve_doc_path(doc_id: str, kb_dir: str | Path = DEFAULT_KB_DIR) -> Path:
    """解析 doc_id，限制在知识库目录内，避免路径穿越。"""
    if not doc_id or "/" in doc_id or "\\" in doc_id or ".." in doc_id:
        raise KnowledgeBaseError("doc_id 只能是知识库目录下的单个 Markdown 文件名")
    if not doc_id.lower().endswith(".md"):
        raise KnowledgeBaseError("doc_id 必须以 .md 结尾")
    root = _kb_path(kb_dir).resolve()
    path = (root / doc_id).resolve()
    if not path.is_relative_to(root):
        raise KnowledgeBaseError("doc_id 超出知识库目录")
    return path


def _read_post(path: Path) -> frontmatter.Post:
    if not path.exists():
        raise KnowledgeBaseError(f"文档不存在: {path.name}")
    return frontmatter.load(path)


def _document_chunks(path: Path, kb_dir: str | Path = DEFAULT_KB_DIR) -> list[Chunk]:
    root = _kb_path(kb_dir).resolve()
    doc_id = path.relative_to(root).as_posix()
    post = _read_post(path)
    category = normalize_category(post.get("category", "general"))
    return chunk_markdown(post.content, doc_id=doc_id, metadata={"category": category})


def _vector_status(doc_id: str, chunk_count: int) -> tuple[int | None, str, str | None]:
    try:
        indexed_count = len(vector_store.existing_hashes(doc_id))
    except Exception as e:  # noqa: BLE001
        return None, "vector_unavailable", str(e)[:160]
    if chunk_count == 0 and indexed_count == 0:
        return indexed_count, "empty", None
    if indexed_count == 0:
        return indexed_count, "not_indexed", None
    if indexed_count == chunk_count:
        return indexed_count, "indexed", None
    return indexed_count, "partial", None


def list_documents(kb_dir: str | Path = DEFAULT_KB_DIR) -> list[DocumentRecord]:
    """列出知识库 Markdown 文件与当前向量入库状态。"""
    root = _kb_path(kb_dir)
    if not root.exists():
        return []
    records: list[DocumentRecord] = []
    for path in sorted(root.rglob("*.md")):
        post = frontmatter.load(path)
        doc_id = path.relative_to(root).as_posix()
        category = normalize_category(post.get("category", "general"))
        chunks = chunk_markdown(post.content, doc_id=doc_id, metadata={"category": category})
        indexed_count, status, vector_error = _vector_status(doc_id, len(chunks))
        stat = path.stat()
        records.append(
            DocumentRecord(
                doc_id=doc_id,
                title=str(post.get("title") or path.stem),
                category=category,
                size_bytes=stat.st_size,
                updated_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc)
                .isoformat(timespec="seconds")
                .replace("+00:00", "Z"),
                chunk_count=len(chunks),
                indexed_chunk_count=indexed_count,
                status=status,
                vector_error=vector_error,
            )
        )
    return sorted(records, key=lambda item: item.updated_at, reverse=True)


def save_document(
    *,
    content: str,
    title: str | None = None,
    category: str | None = None,
    doc_id: str | None = None,
    kb_dir: str | Path = DEFAULT_KB_DIR,
) -> DocumentRecord:
    """保存或覆盖一篇 Markdown 知识文档。"""
    text = content.strip()
    if not text:
        raise KnowledgeBaseError("文档内容不能为空")

    root = _kb_path(kb_dir)
    root.mkdir(parents=True, exist_ok=True)
    existing = {p.relative_to(root).as_posix() for p in root.rglob("*.md")}
    resolved_doc_id = doc_id or make_doc_id(title, existing=existing)
    path = resolve_doc_path(resolved_doc_id, root)
    category_value = normalize_category(category)
    title_value = (title or path.stem).strip()[:120] or path.stem

    post = frontmatter.Post(
        text + "\n",
        title=title_value,
        category=category_value,
        updated_at=_utc_now(),
    )
    path.write_text(frontmatter.dumps(post), encoding="utf-8")
    return get_document(resolved_doc_id, root)


def get_document(doc_id: str, kb_dir: str | Path = DEFAULT_KB_DIR) -> DocumentRecord:
    root = _kb_path(kb_dir)
    path = resolve_doc_path(doc_id, root)
    post = _read_post(path)
    category = normalize_category(post.get("category", "general"))
    chunks = chunk_markdown(post.content, doc_id=doc_id, metadata={"category": category})
    indexed_count, status, vector_error = _vector_status(doc_id, len(chunks))
    stat = path.stat()
    return DocumentRecord(
        doc_id=doc_id,
        title=str(post.get("title") or path.stem),
        category=category,
        size_bytes=stat.st_size,
        updated_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z"),
        chunk_count=len(chunks),
        indexed_chunk_count=indexed_count,
        status=status,
        vector_error=vector_error,
    )


def get_document_content(doc_id: str, kb_dir: str | Path = DEFAULT_KB_DIR) -> tuple[DocumentRecord, str]:
    path = resolve_doc_path(doc_id, kb_dir)
    post = _read_post(path)
    return get_document(doc_id, kb_dir), post.content


def preview_chunks(doc_id: str, kb_dir: str | Path = DEFAULT_KB_DIR, limit: int = 200) -> list[Chunk]:
    path = resolve_doc_path(doc_id, kb_dir)
    return _document_chunks(path, kb_dir)[:limit]


def delete_document_file(doc_id: str, kb_dir: str | Path = DEFAULT_KB_DIR) -> None:
    path = resolve_doc_path(doc_id, kb_dir)
    if not path.exists():
        raise KnowledgeBaseError(f"文档不存在: {doc_id}")
    path.unlink()
