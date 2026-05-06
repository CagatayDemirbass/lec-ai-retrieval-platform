from __future__ import annotations

import math
import statistics
from pathlib import Path

import orjson

from retrieval_platform.schemas import EvalMetrics


def load_queries(path: Path) -> dict[str, str]:
    queries: dict[str, str] = {}
    with path.open("rb") as handle:
        for line in handle:
            row = orjson.loads(line)
            queries[str(row["_id"])] = row["text"]
    return queries


def load_qrels(path: Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with path.open(encoding="utf-8") as handle:
        next(handle, None)
        for line in handle:
            if not line.strip():
                continue
            query_id, corpus_id, score = line.rstrip("\n").split("\t")
            qrels.setdefault(query_id, {})[corpus_id] = int(score)
    return qrels


def compute_metrics(
    qrels: dict[str, dict[str, int]],
    results: dict[str, list[str]],
    latencies_ms: list[float],
) -> EvalMetrics:
    query_ids = sorted(qrels.keys())
    return EvalMetrics(
        recall_at_5=mean([recall_at_k(qrels[qid], results.get(qid, []), 5) for qid in query_ids]),
        recall_at_10=mean([recall_at_k(qrels[qid], results.get(qid, []), 10) for qid in query_ids]),
        recall_at_50=mean([recall_at_k(qrels[qid], results.get(qid, []), 50) for qid in query_ids]),
        mrr_at_10=mean([mrr_at_k(qrels[qid], results.get(qid, []), 10) for qid in query_ids]),
        ndcg_at_10=mean([ndcg_at_k(qrels[qid], results.get(qid, []), 10) for qid in query_ids]),
        latency_ms_avg=round(mean(latencies_ms), 2),
        latency_ms_p50=round(percentile(latencies_ms, 50), 2),
        latency_ms_p95=round(percentile(latencies_ms, 95), 2),
        queries=len(query_ids),
    )


def recall_at_k(relevant: dict[str, int], ranked_doc_ids: list[str], k: int) -> float:
    relevant_ids = {doc_id for doc_id, score in relevant.items() if score > 0}
    if not relevant_ids:
        return 0.0
    retrieved = set(ranked_doc_ids[:k])
    return len(relevant_ids.intersection(retrieved)) / len(relevant_ids)


def mrr_at_k(relevant: dict[str, int], ranked_doc_ids: list[str], k: int) -> float:
    relevant_ids = {doc_id for doc_id, score in relevant.items() if score > 0}
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        if doc_id in relevant_ids:
            return 1 / rank
    return 0.0


def ndcg_at_k(relevant: dict[str, int], ranked_doc_ids: list[str], k: int) -> float:
    dcg = 0.0
    for rank, doc_id in enumerate(ranked_doc_ids[:k], start=1):
        gain = relevant.get(doc_id, 0)
        dcg += gain / math.log2(rank + 1)
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(gain / math.log2(rank + 1) for rank, gain in enumerate(ideal, start=1))
    return dcg / idcg if idcg else 0.0


def mean(values: list[float]) -> float:
    return round(statistics.mean(values), 6) if values else 0.0


def percentile(values: list[float], pct: int) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, round((pct / 100) * (len(ordered) - 1)))
    return ordered[index]
