# Assignment 1 Report: Production-Grade Retrieval Platform

## Scope

This implementation is a real retrieval platform rather than a RAG demo. It
ingests mixed PDF, text, and CSV data; stores incremental state in SQLite;
syncs semantic vectors into local Qdrant; skips unchanged embeddings on re-runs;
supports BM25, semantic vector search, hybrid Reciprocal Rank Fusion, and
reranking; and evaluates against BEIR qrels.

The benchmark is BEIR SciFact. The raw ingestion files are derived from the
public SciFact corpus so every qrels document id remains recoverable.

## Data

- Source: BEIR SciFact
- Corpus: 5,183 documents
- Queries: 1,109
- Test qrels: 300 unique test queries, 340 relevance rows including header
- Raw ingestion files: 3,500 text, 300 PDF, 28 CSV batch files
- Retrieval documents represented by raw files: 5,183

The archive checksum is recorded in
`data/external/beir/download_manifest.json`.

## Architecture

```text
raw PDF/TXT/CSV
  -> loaders
  -> word chunker
  -> SQLite state tables: documents, chunks, embedding cache
  -> embedding cache keyed by chunk hash + model name
  -> Qdrant collection for semantic vector search
  -> BM25 index + Qdrant or exact local vector backend
  -> profile search: bm25 / semantic / hybrid / hybrid-rerank
  -> reranker backend: lexical fallback, Nemotron, or cross-encoder model
  -> BEIR eval: recall@k, MRR@10, nDCG@10, p50/p95 latency
```

## Incremental Ingestion

First run:

```text
documents_seen: 5183
chunks_seen: 8855
documents_changed: 5183
documents_metadata_updated: 0
documents_deleted: 0
embeddings_computed: 8855
embeddings_skipped: 0
```

Second unchanged run:

```text
documents_seen: 5183
chunks_seen: 8855
documents_changed: 0
documents_metadata_updated: 0
documents_deleted: 0
embeddings_computed: 0
embeddings_skipped: 8855
vector_points_upserted: 0
vector_points_deleted: 0
vector_points_total: 8855
```

This demonstrates the core production requirement: re-running ingestion does
not re-embed unchanged content. The indexer also updates source metadata without
re-embedding and prunes documents that disappear from the raw corpus.

With `--vector-db`, the same ingest pass compares Qdrant payload hashes, upserts
only missing or changed vector points, and deletes stale points for removed
chunks. SQLite is not pretending to be the production vector index; it is the
metadata and incremental-state store. Qdrant owns the semantic nearest-neighbor
path.

## Evaluation

Default local embedding backend: `hashing-embedding-384`. This is deterministic
and fast for CI. The code also supports `sentence-transformers/all-MiniLM-L6-v2`
through the optional semantic extra. The default reranker is a deterministic
lexical fallback; a real cross-encoder reranker is available via
`--reranker nemotron`, backed by
`nvidia/llama-nemotron-rerank-1b-v2`. A smaller MS MARCO cross-encoder is also
available via `--reranker cross-encoder`.

Latest BEIR SciFact test-qrels results:

| Profile | Recall@5 | Recall@10 | Recall@50 | MRR@10 | nDCG@10 | p95 latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `bm25` | 0.720111 | 0.764000 | 0.865722 | 0.623571 | 0.652374 | 42.33 ms |
| `semantic` | 0.227778 | 0.286111 | 0.416111 | 0.189321 | 0.210890 | 1.25 ms |
| `hybrid` | 0.720111 | 0.759000 | 0.865722 | 0.619381 | 0.648128 | 52.01 ms |
| `hybrid-rerank` | 0.698444 | 0.759000 | 0.865722 | 0.595919 | 0.630086 | 70.12 ms |

Interpretation: BM25 is the strongest local baseline on SciFact with the
deterministic hashing embedding backend. Hybrid and lexical reranking are
implemented and evaluated honestly, but the local semantic signal is weak. In
production I would enable `sentence-transformers/all-MiniLM-L6-v2` or a stronger
embedding model, run `--reranker nemotron`, and tune fusion/reranker
weights on validation qrels.

## Failure Modes

- The default hashing embedding backend is a local fallback, not a substitute
  for a high-quality semantic model.
- The default reranker is feature-based for deterministic local runs. Nemotron
  and other cross-encoder rerankers give a stronger relevance signal but add
  model download, inference cost, and higher p95 latency.
- Local Qdrant embedded mode is good for reproducible review. Production should
  run Qdrant as a managed service or daemon with snapshots, monitoring,
  replication, and collection migrations.
- SQLite is still used for metadata and incremental hashing. A higher-scale
  deployment should move that state to Postgres or another managed store.
- PDF generation is derived from SciFact text to exercise parsers; it is not a
  claim that SciFact was originally distributed as PDFs.
- BM25 is rebuilt in memory at process start. For larger corpora, BM25 should be
  persisted, memory-mapped, or served as a daemon; vector search is already
  isolated behind Qdrant.

## Runbook

```bash
uv sync --extra dev --extra vector
make verify-data
uv run retrieval ingest --raw-dir data/raw --vector-db
uv run retrieval search "breast cancer cells apoptotic response" --vector-db
uv run retrieval eval --profile hybrid-rerank --reranker lexical \
  --vector-db --out docs/eval_hybrid_rerank.json
```

Optional semantic model:

```bash
uv sync --extra dev --extra semantic
uv run retrieval ingest --embedding sentence-transformers
uv run retrieval eval --embedding sentence-transformers --profile hybrid-rerank \
  --reranker cross-encoder
```

Optional Nemotron reranker:

```bash
uv sync --extra dev --extra rerank
uv run retrieval eval --profile hybrid-rerank --reranker nemotron \
  --out docs/eval_hybrid_nemotron.json
```
