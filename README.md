# Assignment 1: Production-Grade Retrieval Platform

This folder contains Assignment 1: a production-grade retrieval platform over
BEIR SciFact. It includes downloaded benchmark data, mixed-format raw ingestion
files, incremental indexing, hybrid search, reranking, and qrels-based eval.

## Downloaded Data

Source: BEIR SciFact

- Dataset index: https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/
- Downloaded file: `data/external/beir/scifact.zip`
- Unpacked dataset: `data/external/beir/scifact/`
- SHA-256: `536e14446a0ba56ed1398ab1055f39fe852686ecad24a6306c80c490fa8e0165`

Dataset files:

- `corpus.jsonl`: 5,183 retrieval documents
- `queries.jsonl`: 1,109 queries
- `qrels/train.tsv`: 920 relevance rows
- `qrels/test.tsv`: 340 relevance rows

## Raw Ingestion Corpus

The script `scripts/prepare_raw_corpus.py` derives mixed-format raw files from
the public SciFact corpus:

- `data/raw/text/`: 3,500 `.txt` documents
- `data/raw/pdf/`: 300 generated `.pdf` documents
- `data/raw/csv/`: 28 `.csv` files, 50 rows each except the final batch

That gives 3,828 source files and all 5,183 SciFact retrieval documents when CSV
rows are indexed as documents.

Run again with:

```bash
python3 scripts/prepare_raw_corpus.py
```

## Build The Index

```bash
uv sync --extra dev --extra vector
make verify-data
uv run retrieval ingest \
  --raw-dir data/raw \
  --state-db data/processed/retrieval_state.sqlite3 \
  --vector-db
uv run retrieval stats
uv run retrieval search "breast cancer cells apoptotic response" --top-k 5 --vector-db
```

Re-running the same ingest skips unchanged embeddings:

```text
documents_changed: 0
documents_metadata_updated: 0
documents_deleted: 0
embeddings_computed: 0
embeddings_skipped: 8855
vector_points_upserted: 0
vector_points_total: 8855
```

## Vector DB

The platform now has a real vector-store path through embedded local Qdrant:

```bash
uv sync --extra dev --extra vector
uv run retrieval ingest --raw-dir data/raw --vector-db
uv run retrieval search "breast cancer cells apoptotic response" \
  --profile hybrid-rerank \
  --vector-db
uv run retrieval eval --profile hybrid --vector-db --out docs/eval_hybrid_qdrant.json
```

SQLite remains in the architecture deliberately: it stores documents, chunks,
content hashes, embedding hashes, and incremental ingestion state. Qdrant stores
and serves the semantic vectors. In a deployed environment, the same interface
can be backed by a managed Qdrant client; the local embedded mode is used here
so the assignment runs reproducibly without a separate daemon.

## Evaluate

```bash
uv run retrieval eval --profile bm25 --out docs/eval_bm25.json
uv run retrieval eval --profile semantic --out docs/eval_semantic.json
uv run retrieval eval --profile hybrid --out docs/eval_hybrid.json
uv run retrieval eval --profile hybrid-rerank --reranker lexical \
  --out docs/eval_hybrid_rerank.json
```

The default `hybrid-rerank` path uses a deterministic lexical reranker so the
repo works offline and in CI. The stronger production path uses NVIDIA's
Nemotron text reranker from Hugging Face:

```bash
uv sync --extra dev --extra rerank
uv run retrieval search "breast cancer cells apoptotic response" \
  --profile hybrid-rerank \
  --reranker nemotron
uv run retrieval eval \
  --profile hybrid-rerank \
  --reranker nemotron \
  --out docs/eval_hybrid_nemotron.json
```

A smaller MS MARCO cross-encoder is also available through the semantic extra:

```bash
uv sync --extra dev --extra semantic
uv run retrieval search "breast cancer cells apoptotic response" \
  --profile hybrid-rerank \
  --reranker cross-encoder
uv run retrieval eval \
  --profile hybrid-rerank \
  --reranker cross-encoder \
  --out docs/eval_hybrid_cross_encoder.json
```

Report: [docs/report.md](docs/report.md)

## Local UI

The Gradio UI lets you run search, incremental ingest, stats, and small eval
smoke tests from the browser:

```bash
uv sync --extra dev --extra ui --extra vector
uv run retrieval-ui
```

Open http://127.0.0.1:7860. The UI defaults to Qdrant for semantic vector
search and Nemotron for reranking. For the fastest local path, switch semantic
backend to `sqlite-exact` and reranker to `lexical`. To try the heavier NVIDIA
reranker, install UI, vector, and rerank extras:

```bash
uv sync --extra dev --extra ui --extra vector --extra rerank
uv run retrieval-ui
```

## Sources

BEIR documents the SciFact download pattern in its dataset wiki:
https://github.com/beir-cellar/beir/wiki/Datasets-available

The BEIR paper describes the benchmark:
https://arxiv.org/abs/2104.08663
