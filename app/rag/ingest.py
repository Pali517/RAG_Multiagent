"""知识库摄取管道：扫描 Markdown 文档 → 分块 → 增量向量化 → upsert → 清理陈旧数据。

数据新鲜度策略：
- chunk 内容哈希做主键：未变更的 chunk 直接跳过（省 embedding 成本）
- 文档更新后自动删除其中已消失的旧 chunk
- 文档 frontmatter 里的 category 字段决定领域分类，供过滤检索
"""

import asyncio
from pathlib import Path

import frontmatter

from app.observability import logger
from app.llm import embed
from app.rag import vector_store
from app.rag.chunking import chunk_markdown
from app.rag.retriever import bm25_index


async def _ingest_markdown_file(md_file: Path, kb_path: Path) -> dict:
    """摄取单个 Markdown 文件，调用方负责初始化集合与刷新 BM25。"""
    stats = {"docs": 0, "chunks_new": 0, "chunks_skipped": 0, "chunks_deleted": 0}
    doc_id = md_file.relative_to(kb_path).as_posix()
    post = frontmatter.load(md_file)
    metadata = {"category": post.get("category", "general")}
    chunks = chunk_markdown(post.content, doc_id=doc_id, metadata=metadata)
    if not chunks:
        return stats

    # 增量：跳过已入库且未变更的 chunk
    known = await asyncio.to_thread(vector_store.existing_hashes, doc_id)
    new_chunks = [c for c in chunks if c.chunk_hash not in known]
    stats["chunks_skipped"] += len(chunks) - len(new_chunks)

    if new_chunks:
        vectors = await embed([c.text for c in new_chunks])
        await asyncio.to_thread(vector_store.upsert_chunks, new_chunks, vectors)
        stats["chunks_new"] += len(new_chunks)

    # 清理该文档中已消失的旧 chunk
    keep = {c.chunk_hash for c in chunks}
    deleted = await asyncio.to_thread(vector_store.delete_stale, doc_id, keep)
    stats["chunks_deleted"] += deleted
    stats["docs"] += 1
    logger.info("doc_ingested", doc=doc_id, new=len(new_chunks), deleted=deleted)
    return stats


async def ingest_directory(kb_dir: str | Path) -> dict:
    """摄取目录下全部 .md 文档，返回统计信息。"""
    kb_path = Path(kb_dir)
    vector_store.ensure_collection()

    stats = {"docs": 0, "chunks_new": 0, "chunks_skipped": 0, "chunks_deleted": 0}
    for md_file in sorted(kb_path.rglob("*.md")):
        file_stats = await _ingest_markdown_file(md_file, kb_path)
        for key in stats:
            stats[key] += file_stats[key]

    # 刷新 BM25 内存索引
    await asyncio.to_thread(bm25_index.rebuild)
    logger.info("ingest_done", **stats)
    return stats


async def ingest_document(kb_dir: str | Path, doc_id: str) -> dict:
    """摄取单个 Markdown 文档，返回统计信息。"""
    kb_path = Path(kb_dir)
    md_file = (kb_path / doc_id).resolve()
    kb_root = kb_path.resolve()
    if not md_file.is_relative_to(kb_root):
        raise FileNotFoundError(doc_id)
    if not md_file.exists():
        raise FileNotFoundError(doc_id)

    vector_store.ensure_collection()
    stats = await _ingest_markdown_file(md_file, kb_root)
    await asyncio.to_thread(bm25_index.rebuild)
    logger.info("ingest_document_done", doc=doc_id, **stats)
    return stats
