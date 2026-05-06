from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class RawDocument:
    doc_id: str
    title: str
    text: str
    source_path: Path
    source_type: str
    row_number: int | None = None


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    chunk_index: int
    source_path: str
    source_type: str
    text_hash: str


@dataclass(frozen=True)
class SearchResult:
    doc_id: str
    chunk_id: str
    title: str
    snippet: str
    score: float
    rank: int
    source_path: str
    scores: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class IngestStats:
    files_seen: int
    documents_seen: int
    chunks_seen: int
    documents_changed: int
    documents_metadata_updated: int
    documents_deleted: int
    chunks_inserted: int
    embeddings_computed: int
    embeddings_skipped: int
    elapsed_ms: float
    vector_store: str | None = None
    vector_points_upserted: int = 0
    vector_points_deleted: int = 0
    vector_points_total: int = 0


@dataclass(frozen=True)
class EvalMetrics:
    recall_at_5: float
    recall_at_10: float
    recall_at_50: float
    mrr_at_10: float
    ndcg_at_10: float
    latency_ms_avg: float
    latency_ms_p50: float
    latency_ms_p95: float
    queries: int
