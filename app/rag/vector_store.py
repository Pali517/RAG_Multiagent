"""Milvus 向量库封装：集合管理、写入（upsert）、向量检索、增量去重。

集合 Schema:
    chunk_hash (PK, VARCHAR) — 内容哈希，天然实现幂等 upsert
    doc_id     (VARCHAR)     — 来源文档，支持按文档删除（数据新鲜度）
    category   (VARCHAR)     — 领域分类（pricing/gpu/troubleshooting/...），支持过滤检索
    title_path (VARCHAR)     — 标题路径，用于引用溯源展示
    text       (VARCHAR)     — 原文
    vector     (FLOAT_VECTOR)
    updated_at (INT64)       — 摄取时间戳，用于新鲜度监控
"""

import time

from pymilvus import CollectionSchema, DataType, FieldSchema, MilvusClient

from app.config import get_settings
from app.observability import logger
from app.rag.chunking import Chunk

_settings = get_settings()
_client: MilvusClient | None = None

# Milvus 单次 query 的 (offset+limit) 硬上限（max query result window）
_MAX_QUERY_WINDOW = 16384


def _filter_value(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"')


def get_client() -> MilvusClient:
    global _client
    if _client is None:
        _client = MilvusClient(uri=_settings.milvus_uri)
    return _client


def ensure_collection() -> None:
    """幂等创建集合与 HNSW 索引。"""
    client = get_client()
    name = _settings.milvus_collection
    if client.has_collection(name):
        return
    fields = [
        FieldSchema("chunk_hash", DataType.VARCHAR, is_primary=True, max_length=32),
        FieldSchema("doc_id", DataType.VARCHAR, max_length=512),
        FieldSchema("category", DataType.VARCHAR, max_length=64),
        FieldSchema("title_path", DataType.VARCHAR, max_length=1024),
        FieldSchema("text", DataType.VARCHAR, max_length=8192),
        FieldSchema("vector", DataType.FLOAT_VECTOR, dim=_settings.embedding_dim),
        FieldSchema("updated_at", DataType.INT64),
    ]
    schema = CollectionSchema(fields, description="云服务知识库")
    index_params = client.prepare_index_params()
    # HNSW + 余弦相似度：中型规模（<1000 万向量）下召回率与延时的最佳平衡
    index_params.add_index(field_name="vector", index_type="HNSW", metric_type="COSINE",
                           params={"M": 16, "efConstruction": 200})
    client.create_collection(name, schema=schema, index_params=index_params)
    logger.info("milvus_collection_created", collection=name)


def existing_hashes(doc_id: str) -> set[str]:
    """查询某文档已入库的 chunk 哈希，用于增量摄取。"""
    client = get_client()
    rows = client.query(
        collection_name=_settings.milvus_collection,
        filter=f'doc_id == "{_filter_value(doc_id)}"',
        output_fields=["chunk_hash"],
        limit=10000,
    )
    return {r["chunk_hash"] for r in rows}


def upsert_chunks(chunks: list[Chunk], vectors: list[list[float]]) -> None:
    client = get_client()
    now = int(time.time())
    data = [
        {
            "chunk_hash": c.chunk_hash,
            "doc_id": c.doc_id,
            "category": c.metadata.get("category", "general"),
            "title_path": c.title_path[:1000],
            "text": c.text[:8000],
            "vector": v,
            "updated_at": now,
        }
        for c, v in zip(chunks, vectors)
    ]
    client.upsert(collection_name=_settings.milvus_collection, data=data)


def delete_stale(doc_id: str, keep_hashes: set[str]) -> int:
    """删除文档中已不存在的旧 chunk（文档更新后保证数据新鲜度）。"""
    stale = existing_hashes(doc_id) - keep_hashes
    if stale:
        client = get_client()
        hash_list = ", ".join(f'"{h}"' for h in stale)
        client.delete(collection_name=_settings.milvus_collection,
                      filter=f"chunk_hash in [{hash_list}]")
    return len(stale)


def delete_doc(doc_id: str) -> int:
    """按文档删除已入库 chunk，返回删除前匹配的 chunk 数。"""
    client = get_client()
    count = len(existing_hashes(doc_id))
    if count:
        client.delete(
            collection_name=_settings.milvus_collection,
            filter=f'doc_id == "{_filter_value(doc_id)}"',
        )
    return count


def vector_search(query_vector: list[float], top_k: int,
                  category: str | None = None) -> list[dict]:
    """向量检索，可选按领域分类过滤。返回带 score 的命中列表。"""
    client = get_client()
    filter_expr = f'category == "{category}"' if category else ""
    results = client.search(
        collection_name=_settings.milvus_collection,
        data=[query_vector],
        limit=top_k,
        filter=filter_expr,
        search_params={"metric_type": "COSINE", "params": {"ef": 128}},
        output_fields=["chunk_hash", "doc_id", "category", "title_path", "text"],
    )
    hits = []
    for hit in results[0]:
        entity = hit["entity"]
        hits.append({
            "chunk_hash": entity["chunk_hash"],
            "doc_id": entity["doc_id"],
            "category": entity["category"],
            "title_path": entity["title_path"],
            "text": entity["text"],
            "score": hit["distance"],
        })
    return hits


def fetch_all_texts(limit: int = 50000) -> list[dict]:
    """拉取全量语料供 BM25 内存索引构建（中型规模可行；超大规模应换 ES）。

    Milvus 限制单次 query 的 (offset+limit) 不能超过 16384（max query result window），
    因此按主键 chunk_hash 游标式分页拉取，规避窗口上限且支持任意总量。
    """
    client = get_client()
    batch_size = min(limit, _MAX_QUERY_WINDOW)
    results: list[dict] = []
    last_hash = ""  # 主键游标：每轮只取比上一批最大主键更大的记录
    while len(results) < limit:
        rows = client.query(
            collection_name=_settings.milvus_collection,
            filter=f'chunk_hash > "{last_hash}"',
            output_fields=["chunk_hash", "doc_id", "category", "title_path", "text"],
            limit=min(batch_size, limit - len(results)),
        )
        if not rows:
            break
        # query 不保证排序，游标取本批最大主键，并按主键去重防止重复拉取
        rows.sort(key=lambda r: r["chunk_hash"])
        last_hash = rows[-1]["chunk_hash"]
        results.extend(rows)
    return results
