"""混合检索器：向量检索 + BM25 关键词检索 → RRF 融合 → gte-rerank 重排。

工业实践要点：
- 云产品问答大量涉及型号/SKU（如 "A100-80G"、"ecs.g8i.xlarge"），纯向量检索
  对精确 token 匹配不敏感，必须叠加 BM25
- RRF（Reciprocal Rank Fusion）无需调权，对两路分数尺度不一致天然鲁棒
- 重排后设最低相关分阈值，低于阈值判定"知识库未覆盖"，避免幻觉
"""

import asyncio
import threading
from dataclasses import dataclass

import jieba
from rank_bm25 import BM25Okapi

from app.config import get_settings
from app.observability import logger, stage_timer
from app.llm import embed, rerank
from app.rag import vector_store

_settings = get_settings()


@dataclass
class RetrievedDoc:
    chunk_hash: str
    doc_id: str
    category: str
    title_path: str
    text: str
    score: float  # 重排后的相关性分


def _tokenize(text: str) -> list[str]:
    return [t for t in jieba.cut_for_search(text) if t.strip()]


class BM25Index:
    """内存 BM25 索引，摄取完成后重建。线程安全。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._bm25: BM25Okapi | None = None
        self._docs: list[dict] = []

    def rebuild(self) -> None:
        docs = vector_store.fetch_all_texts()
        if not docs:
            with self._lock:
                self._bm25, self._docs = None, []
            return
        corpus = [_tokenize(d["text"]) for d in docs]
        bm25 = BM25Okapi(corpus)
        with self._lock:
            self._bm25, self._docs = bm25, docs
        logger.info("bm25_rebuilt", size=len(docs))

    def search(self, query: str, top_k: int, category: str | None = None) -> list[dict]:
        with self._lock:
            bm25, docs = self._bm25, self._docs
        if bm25 is None:
            return []
        scores = bm25.get_scores(_tokenize(query))
        ranked = sorted(range(len(docs)), key=lambda i: scores[i], reverse=True)
        hits = []
        for i in ranked:
            if scores[i] <= 0:
                break
            if category and docs[i]["category"] != category:
                continue
            hits.append({**docs[i], "score": float(scores[i])})
            if len(hits) >= top_k:
                break
        return hits


bm25_index = BM25Index()


def _rrf_fuse(result_lists: list[list[dict]], k: int) -> list[dict]:
    """RRF 融合多路检索结果，按 chunk_hash 去重。"""
    scores: dict[str, float] = {}
    doc_map: dict[str, dict] = {}
    for results in result_lists:
        for rank, doc in enumerate(results):
            h = doc["chunk_hash"]
            scores[h] = scores.get(h, 0.0) + 1.0 / (k + rank + 1)
            doc_map.setdefault(h, doc)
    fused = sorted(doc_map.values(), key=lambda d: scores[d["chunk_hash"]], reverse=True)
    return fused


async def hybrid_retrieve(query: str, category: str | None = None) -> list[RetrievedDoc]:
    """混合检索主入口：两路并发召回 → RRF → 重排 → 阈值过滤。"""
    top_k = _settings.retrieval_top_k

    with stage_timer("retrieve"):
        query_vec_task = embed([query])
        bm25_task = asyncio.to_thread(bm25_index.search, query, top_k, category)
        (query_vec,), bm25_hits = await asyncio.gather(query_vec_task, bm25_task)
        vec_hits = await asyncio.to_thread(
            vector_store.vector_search, query_vec, top_k, category
        )

    fused = _rrf_fuse([vec_hits, bm25_hits], k=_settings.rrf_k)[: top_k]
    if not fused:
        return []

    with stage_timer("rerank"):
        ranked = await asyncio.to_thread(
            rerank, query, [d["text"] for d in fused], _settings.rerank_top_n
        )

    results = []
    for idx, score in ranked:
        if score < _settings.min_relevance_score:
            continue  # 低相关命中直接丢弃，防幻觉
        d = fused[idx]
        results.append(RetrievedDoc(
            chunk_hash=d["chunk_hash"], doc_id=d["doc_id"], category=d["category"],
            title_path=d["title_path"], text=d["text"], score=score,
        ))
    return results
