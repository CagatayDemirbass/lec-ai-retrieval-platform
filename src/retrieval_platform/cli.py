from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from retrieval_platform.embeddings import EmbeddingBackend, build_embedding_backend
from retrieval_platform.evaluate import evaluate
from retrieval_platform.ingest import ingest_directory
from retrieval_platform.rerankers import build_reranker
from retrieval_platform.search import PROFILES, RetrievalEngine
from retrieval_platform.state import RetrievalState
from retrieval_platform.vector_store import VectorStore, build_qdrant_store

app = typer.Typer(no_args_is_help=True)
console = Console()

DEFAULT_STATE = Path("data/processed/retrieval_state.sqlite3")
DEFAULT_RAW = Path("data/raw")
DEFAULT_QUERIES = Path("data/external/beir/scifact/queries.jsonl")
DEFAULT_QRELS = Path("data/external/beir/scifact/qrels/test.tsv")
DEFAULT_QDRANT_PATH = Path("data/processed/qdrant")
DEFAULT_QDRANT_COLLECTION = "retrieval_chunks"


@app.command()
def ingest(
    raw_dir: Annotated[Path, typer.Option(help="Raw PDF/TXT/CSV directory.")] = DEFAULT_RAW,
    state_db: Annotated[Path, typer.Option(help="SQLite state DB path.")] = DEFAULT_STATE,
    embedding: Annotated[
        str,
        typer.Option(help="hashing, sentence-transformers, or model id."),
    ] = "hashing",
    target_words: Annotated[int, typer.Option(help="Chunk target size in words.")] = 180,
    overlap_words: Annotated[int, typer.Option(help="Chunk overlap in words.")] = 40,
    vector_db: Annotated[
        bool,
        typer.Option("--vector-db/--no-vector-db", help="Sync embeddings into local Qdrant."),
    ] = False,
    vector_path: Annotated[Path, typer.Option(help="Local Qdrant storage path.")] = (
        DEFAULT_QDRANT_PATH
    ),
    vector_collection: Annotated[str, typer.Option(help="Qdrant collection name.")] = (
        DEFAULT_QDRANT_COLLECTION
    ),
) -> None:
    backend = build_embedding_backend(embedding)
    vector_store = build_optional_vector_store(
        vector_db=vector_db,
        vector_path=vector_path,
        vector_collection=vector_collection,
        embedding_backend=backend,
    )
    state = RetrievalState(state_db)
    try:
        stats = ingest_directory(
            raw_dir=raw_dir,
            state=state,
            embedding_backend=backend,
            vector_store=vector_store,
            target_words=target_words,
            overlap_words=overlap_words,
        )
        console.print(asdict(stats))
    finally:
        state.close()
        if vector_store is not None:
            vector_store.close()


@app.command()
def search(
    query: str,
    state_db: Annotated[Path, typer.Option(help="SQLite state DB path.")] = DEFAULT_STATE,
    embedding: Annotated[
        str,
        typer.Option(help="hashing, sentence-transformers, or model id."),
    ] = "hashing",
    profile: Annotated[str, typer.Option(help=f"One of: {', '.join(PROFILES)}")] = "hybrid-rerank",
    reranker: Annotated[
        str,
        typer.Option(help="lexical, nemotron, cross-encoder, or reranker model id."),
    ] = "lexical",
    top_k: Annotated[int, typer.Option(help="Number of results.")] = 10,
    vector_db: Annotated[
        bool,
        typer.Option("--vector-db/--no-vector-db", help="Use local Qdrant for semantic search."),
    ] = False,
    vector_path: Annotated[Path, typer.Option(help="Local Qdrant storage path.")] = (
        DEFAULT_QDRANT_PATH
    ),
    vector_collection: Annotated[str, typer.Option(help="Qdrant collection name.")] = (
        DEFAULT_QDRANT_COLLECTION
    ),
) -> None:
    backend = build_embedding_backend(embedding)
    vector_store = build_optional_vector_store(
        vector_db=vector_db,
        vector_path=vector_path,
        vector_collection=vector_collection,
        embedding_backend=backend,
    )
    engine = RetrievalEngine(
        RetrievalState(state_db),
        backend,
        reranker=build_reranker(reranker),
        vector_store=vector_store,
    )
    try:
        results, latency_ms = engine.search(query, top_k=top_k, profile=profile)
        semantic_backend = vector_store.name if vector_store else "sqlite-exact"
        table = Table(
            title=(
                f"{profile} search with {engine.reranker.name} "
                f"and {semantic_backend} in {latency_ms:.2f} ms"
            )
        )
        table.add_column("rank")
        table.add_column("doc_id")
        table.add_column("score")
        table.add_column("title")
        table.add_column("snippet")
        for hit in results:
            table.add_row(
                str(hit.rank), hit.doc_id, f"{hit.score:.4f}", hit.title[:80], hit.snippet
            )
        console.print(table)
    finally:
        engine.close()


@app.command(name="eval")
def eval_command(
    state_db: Annotated[Path, typer.Option(help="SQLite state DB path.")] = DEFAULT_STATE,
    embedding: Annotated[
        str,
        typer.Option(help="hashing, sentence-transformers, or model id."),
    ] = "hashing",
    profile: Annotated[str, typer.Option(help=f"One of: {', '.join(PROFILES)}")] = "hybrid-rerank",
    reranker: Annotated[
        str,
        typer.Option(help="lexical, nemotron, cross-encoder, or reranker model id."),
    ] = "lexical",
    queries: Annotated[Path, typer.Option(help="BEIR queries.jsonl path.")] = DEFAULT_QUERIES,
    qrels: Annotated[Path, typer.Option(help="BEIR qrels TSV path.")] = DEFAULT_QRELS,
    limit: Annotated[int | None, typer.Option(help="Optional query limit for smoke tests.")] = None,
    out: Annotated[Path | None, typer.Option(help="Write JSON results.")] = None,
    vector_db: Annotated[
        bool,
        typer.Option("--vector-db/--no-vector-db", help="Use local Qdrant for semantic search."),
    ] = False,
    vector_path: Annotated[Path, typer.Option(help="Local Qdrant storage path.")] = (
        DEFAULT_QDRANT_PATH
    ),
    vector_collection: Annotated[str, typer.Option(help="Qdrant collection name.")] = (
        DEFAULT_QDRANT_COLLECTION
    ),
) -> None:
    backend = build_embedding_backend(embedding)
    vector_store = build_optional_vector_store(
        vector_db=vector_db,
        vector_path=vector_path,
        vector_collection=vector_collection,
        embedding_backend=backend,
    )
    engine = RetrievalEngine(
        RetrievalState(state_db),
        backend,
        reranker=build_reranker(reranker),
        vector_store=vector_store,
    )
    try:
        metrics, results, latencies = evaluate(
            engine=engine,
            queries_path=queries,
            qrels_path=qrels,
            profile=profile,
            limit=limit,
        )
        payload = {
            "profile": profile,
            "embedding": engine.embedding_backend.name,
            "reranker": engine.reranker.name,
            "semantic_backend": vector_store.name if vector_store else "sqlite-exact",
            "metrics": asdict(metrics),
            "latency_ms": latencies,
            "results": results,
        }
        if out:
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        console.print(asdict(metrics))
    finally:
        engine.close()


@app.command()
def stats(
    state_db: Annotated[Path, typer.Option(help="SQLite state DB path.")] = DEFAULT_STATE,
) -> None:
    state = RetrievalState(state_db)
    try:
        console.print(state.stats())
    finally:
        state.close()


def build_optional_vector_store(
    vector_db: bool,
    vector_path: Path,
    vector_collection: str,
    embedding_backend: EmbeddingBackend,
) -> VectorStore | None:
    if not vector_db:
        return None
    return build_qdrant_store(
        path=vector_path,
        collection_name=vector_collection,
        model_name=embedding_backend.name,
    )
