from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from rank_bm25 import BM25Okapi

from retrieval_platform.embeddings import EmbeddingBackend
from retrieval_platform.rerankers import LexicalReranker, Reranker
from retrieval_platform.schemas import Chunk, SearchResult
from retrieval_platform.state import RetrievalState
from retrieval_platform.tokenization import tokenize
from retrieval_platform.vector_store import VectorStore


@dataclass(frozen=True)
class SearchProfile:
    name: str
    use_bm25: bool = True
    use_semantic: bool = True
    use_rerank: bool = True
    rrf_k: int = 60
    candidate_pool: int = 100
    bm25_weight: float = 0.97
    semantic_weight: float = 0.03
    rerank_top_n: int = 50


PROFILES = {
    "bm25": SearchProfile(name="bm25", use_bm25=True, use_semantic=False, use_rerank=False),
    "semantic": SearchProfile(
        name="semantic", use_bm25=False, use_semantic=True, use_rerank=False
    ),
    "hybrid": SearchProfile(name="hybrid", use_bm25=True, use_semantic=True, use_rerank=False),
    "hybrid-rerank": SearchProfile(
        name="hybrid-rerank", use_bm25=True, use_semantic=True, use_rerank=True
    ),
}


class RetrievalEngine:
    def __init__(
        self,
        state: RetrievalState,
        embedding_backend: EmbeddingBackend,
        reranker: Reranker | None = None,
        vector_store: VectorStore | None = None,
    ) -> None:
        self.state = state
        self.embedding_backend = embedding_backend
        self.reranker = reranker or LexicalReranker()
        self.vector_store = vector_store
        self.chunks = state.load_chunks()
        if not self.chunks:
            raise ValueError("No chunks indexed. Run ingest first.")
        self.chunk_by_id = {chunk.chunk_id: chunk for chunk in self.chunks}
        self.tokenized = [tokenize(chunk.title + " " + chunk.text) for chunk in self.chunks]
        self.bm25 = BM25Okapi(self.tokenized)
        self.embedding_ids: list[str] = []
        self.embedding_matrix = np.zeros((0, 0), dtype=np.float32)
        if self.vector_store is None:
            embedding_ids, matrix = state.load_embedding_matrix(embedding_backend.name)
            if not embedding_ids:
                raise ValueError(
                    f"No embeddings found for model {embedding_backend.name}. Run ingest first."
                )
            self.embedding_ids = embedding_ids
            self.embedding_matrix = matrix

    def search(
        self,
        query: str,
        top_k: int = 10,
        profile: str = "hybrid-rerank",
    ) -> tuple[list[SearchResult], float]:
        started = time.perf_counter()
        selected = PROFILES[profile]
        rankings: dict[str, list[tuple[str, float]]] = {}

        if selected.use_bm25:
            rankings["bm25"] = self._bm25_ranking(query, selected.candidate_pool)
        if selected.use_semantic:
            rankings["semantic"] = self._semantic_ranking(query, selected.candidate_pool)

        if selected.name in {"bm25", "semantic"}:
            _, ranking = next(iter(rankings.items()))
            chunk_scores = {chunk_id: score for chunk_id, score in ranking}
        else:
            chunk_scores = reciprocal_rank_fusion(
                rankings,
                weights={"bm25": selected.bm25_weight, "semantic": selected.semantic_weight},
                k=selected.rrf_k,
            )

        if selected.use_rerank:
            chunk_scores = self._rerank(query, chunk_scores, selected.rerank_top_n)

        results = self._to_doc_results(chunk_scores, top_k)
        latency_ms = (time.perf_counter() - started) * 1000
        return results, latency_ms

    def _bm25_ranking(self, query: str, top_n: int) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        indexes = top_indexes(scores, top_n)
        return [(self.chunks[index].chunk_id, float(scores[index])) for index in indexes]

    def _semantic_ranking(self, query: str, top_n: int) -> list[tuple[str, float]]:
        query_vector = self.embedding_backend.encode([query])[0]
        if self.vector_store is not None:
            return self.vector_store.search(query_vector, top_n)
        scores = self.embedding_matrix @ query_vector
        indexes = top_indexes(scores, top_n)
        return [(self.embedding_ids[index], float(scores[index])) for index in indexes]

    def close(self) -> None:
        if self.vector_store is not None:
            self.vector_store.close()
        self.state.close()

    def _rerank(
        self,
        query: str,
        chunk_scores: dict[str, float],
        rerank_top_n: int,
    ) -> dict[str, float]:
        ranked_chunk_ids = sorted(
            chunk_scores,
            key=lambda chunk_id: chunk_scores[chunk_id],
            reverse=True,
        )
        rerank_ids = ranked_chunk_ids[:rerank_top_n]
        passthrough_ids = ranked_chunk_ids[rerank_top_n:]
        rerank_chunks = [self.chunk_by_id[chunk_id] for chunk_id in rerank_ids]
        reranked = self.reranker.rerank(query, rerank_chunks, chunk_scores)
        return reranked | {chunk_id: chunk_scores[chunk_id] for chunk_id in passthrough_ids}

    def _to_doc_results(self, chunk_scores: dict[str, float], top_k: int) -> list[SearchResult]:
        doc_best: dict[str, tuple[Chunk, float]] = {}
        for chunk_id, score in chunk_scores.items():
            chunk = self.chunk_by_id.get(chunk_id)
            if not chunk:
                continue
            current = doc_best.get(chunk.doc_id)
            if current is None or score > current[1]:
                doc_best[chunk.doc_id] = (chunk, score)

        ranked = sorted(doc_best.values(), key=lambda item: item[1], reverse=True)[:top_k]
        return [
            SearchResult(
                doc_id=chunk.doc_id,
                chunk_id=chunk.chunk_id,
                title=chunk.title,
                snippet=snippet(chunk.text),
                score=float(score),
                rank=rank,
                source_path=chunk.source_path,
                scores={"combined": float(score)},
            )
            for rank, (chunk, score) in enumerate(ranked, start=1)
        ]


def reciprocal_rank_fusion(
    rankings: dict[str, list[tuple[str, float]]],
    weights: dict[str, float] | None = None,
    k: int = 60,
) -> dict[str, float]:
    weights = weights or {}
    fused: dict[str, float] = {}
    for name, ranking in rankings.items():
        weight = weights.get(name, 1.0)
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + weight / (k + rank)
    return fused


def top_indexes(scores: np.ndarray, top_n: int) -> list[int]:
    if len(scores) == 0:
        return []
    top_n = min(top_n, len(scores))
    indexes = np.argpartition(scores, -top_n)[-top_n:]
    return sorted(indexes.tolist(), key=lambda index: float(scores[index]), reverse=True)


def snippet(text: str, max_chars: int = 320) -> str:
    compact = " ".join(text.split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 1].rstrip() + "..."
