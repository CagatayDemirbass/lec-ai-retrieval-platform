from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from retrieval_platform.metrics import compute_metrics, load_qrels, load_queries
from retrieval_platform.schemas import EvalMetrics
from retrieval_platform.search import RetrievalEngine


def evaluate(
    engine: RetrievalEngine,
    queries_path: Path,
    qrels_path: Path,
    profile: str,
    top_k: int = 50,
    limit: int | None = None,
) -> tuple[EvalMetrics, dict[str, list[str]], list[float]]:
    queries = load_queries(queries_path)
    qrels = load_qrels(qrels_path)
    query_ids = [query_id for query_id in qrels if query_id in queries]
    if limit:
        query_ids = query_ids[:limit]
        qrels = {query_id: qrels[query_id] for query_id in query_ids}

    results: dict[str, list[str]] = {}
    latencies: list[float] = []
    for query_id in tqdm(query_ids, desc=f"eval:{profile}", unit="query"):
        hits, latency_ms = engine.search(queries[query_id], top_k=top_k, profile=profile)
        results[query_id] = [hit.doc_id for hit in hits]
        latencies.append(latency_ms)
    return compute_metrics(qrels, results, latencies), results, latencies
