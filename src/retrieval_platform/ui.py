from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import gradio as gr

from retrieval_platform.cli import (
    DEFAULT_QDRANT_COLLECTION,
    DEFAULT_QDRANT_PATH,
    DEFAULT_QRELS,
    DEFAULT_QUERIES,
    DEFAULT_RAW,
    DEFAULT_STATE,
)
from retrieval_platform.embeddings import build_embedding_backend
from retrieval_platform.evaluate import evaluate
from retrieval_platform.ingest import ingest_directory
from retrieval_platform.rerankers import build_reranker
from retrieval_platform.search import PROFILES, RetrievalEngine
from retrieval_platform.state import RetrievalState
from retrieval_platform.vector_store import VectorStore, build_qdrant_store

EMBEDDING_CHOICES = ["hashing", "sentence-transformers"]
RERANKER_CHOICES = ["nemotron", "lexical", "cross-encoder", "none"]
VECTOR_BACKEND_CHOICES = ["qdrant", "sqlite-exact"]
ENGINE_CACHE: dict[tuple[str, ...], RetrievalEngine] = {}


def build_app() -> gr.Blocks:
    with gr.Blocks(title="LEC AI Retrieval Platform") as app:
        gr.Markdown("# LEC AI Retrieval Platform")
        gr.Markdown(
            "Local UI for Assignment 1: mixed-file ingestion, hybrid search, reranking, "
            "and BEIR evaluation."
        )

        with gr.Row():
            state_db = gr.Textbox(
                label="SQLite state DB",
                value=str(DEFAULT_STATE),
                scale=2,
            )
            embedding = gr.Dropdown(
                label="Embedding backend",
                choices=EMBEDDING_CHOICES,
                value="hashing",
            )
        with gr.Row():
            vector_backend = gr.Dropdown(
                label="Semantic vector backend",
                choices=VECTOR_BACKEND_CHOICES,
                value="qdrant",
            )
            qdrant_path = gr.Textbox(
                label="Qdrant local path",
                value=str(DEFAULT_QDRANT_PATH),
                scale=2,
            )
            qdrant_collection = gr.Textbox(
                label="Qdrant collection",
                value=DEFAULT_QDRANT_COLLECTION,
            )

        with gr.Tab("Search"):
            query = gr.Textbox(
                label="Query",
                value="breast cancer cells apoptotic response",
                lines=3,
            )
            with gr.Row():
                profile = gr.Dropdown(
                    label="Search profile",
                    choices=list(PROFILES),
                    value="hybrid-rerank",
                )
                reranker = gr.Dropdown(
                    label="Reranker",
                    choices=RERANKER_CHOICES,
                    value="nemotron",
                )
                top_k = gr.Slider(label="Top K", minimum=1, maximum=25, step=1, value=10)
            search_button = gr.Button("Search", variant="primary")
            search_status = gr.Markdown()
            search_results = gr.Dataframe(
                label="Results",
                headers=["rank", "doc_id", "score", "title", "source", "snippet"],
                datatype=["number", "str", "number", "str", "str", "str"],
                wrap=True,
                interactive=False,
            )

            search_button.click(
                fn=run_search,
                inputs=[
                    query,
                    top_k,
                    profile,
                    embedding,
                    reranker,
                    state_db,
                    vector_backend,
                    qdrant_path,
                    qdrant_collection,
                ],
                outputs=[search_results, search_status],
            )

        with gr.Tab("Ingest"):
            raw_dir = gr.Textbox(label="Raw corpus directory", value=str(DEFAULT_RAW))
            with gr.Row():
                target_words = gr.Slider(
                    label="Target words per chunk",
                    minimum=60,
                    maximum=500,
                    step=10,
                    value=180,
                )
                overlap_words = gr.Slider(
                    label="Overlap words",
                    minimum=0,
                    maximum=160,
                    step=5,
                    value=40,
                )
            ingest_button = gr.Button("Run incremental ingest", variant="primary")
            ingest_output = gr.JSON(label="Ingest stats")
            ingest_button.click(
                fn=run_ingest,
                inputs=[
                    raw_dir,
                    state_db,
                    embedding,
                    vector_backend,
                    qdrant_path,
                    qdrant_collection,
                    target_words,
                    overlap_words,
                ],
                outputs=ingest_output,
            )

        with gr.Tab("Evaluate"):
            gr.Markdown(
                "Use a small limit for quick UI checks. Full SciFact test evaluation uses 300 "
                "queries and is better run from the CLI when using large rerankers."
            )
            with gr.Row():
                eval_profile = gr.Dropdown(
                    label="Profile",
                    choices=list(PROFILES),
                    value="hybrid-rerank",
                )
                eval_reranker = gr.Dropdown(
                    label="Reranker",
                    choices=RERANKER_CHOICES,
                    value="nemotron",
                )
                eval_limit = gr.Slider(
                    label="Query limit",
                    minimum=1,
                    maximum=300,
                    step=1,
                    value=25,
                )
            queries_path = gr.Textbox(label="queries.jsonl", value=str(DEFAULT_QUERIES))
            qrels_path = gr.Textbox(label="qrels TSV", value=str(DEFAULT_QRELS))
            eval_button = gr.Button("Run eval smoke", variant="primary")
            eval_output = gr.JSON(label="Metrics")
            eval_button.click(
                fn=run_eval,
                inputs=[
                    state_db,
                    embedding,
                    vector_backend,
                    qdrant_path,
                    qdrant_collection,
                    eval_profile,
                    eval_reranker,
                    queries_path,
                    qrels_path,
                    eval_limit,
                ],
                outputs=eval_output,
            )

        with gr.Tab("Stats"):
            stats_button = gr.Button("Refresh stats")
            stats_output = gr.JSON(label="Index stats")
            stats_button.click(fn=run_stats, inputs=state_db, outputs=stats_output)
            app.load(fn=run_stats, inputs=state_db, outputs=stats_output)

    return app


def run_search(
    query: str,
    top_k: int,
    profile: str,
    embedding: str,
    reranker: str,
    state_db: str,
    vector_backend: str,
    qdrant_path: str,
    qdrant_collection: str,
) -> tuple[list[list[Any]], str]:
    if not query.strip():
        return [], "Enter a query first."

    try:
        selected_reranker = reranker if PROFILES[profile].use_rerank else "none"
        engine = get_engine(
            state_db,
            embedding,
            selected_reranker,
            vector_backend,
            qdrant_path,
            qdrant_collection,
        )
        results, latency_ms = engine.search(query, top_k=int(top_k), profile=profile)
        rows = [
            [
                hit.rank,
                hit.doc_id,
                round(hit.score, 6),
                hit.title,
                hit.source_path,
                hit.snippet,
            ]
            for hit in results
        ]
        status = (
            f"Profile `{profile}` with `{engine.embedding_backend.name}` and "
            f"`{engine.reranker.name}` using `{semantic_backend_name(engine)}` "
            f"returned {len(rows)} results in {latency_ms:.2f} ms."
        )
        return rows, status
    except Exception as exc:
        return [], f"Search failed: `{type(exc).__name__}: {exc}`"


def run_ingest(
    raw_dir: str,
    state_db: str,
    embedding: str,
    vector_backend: str,
    qdrant_path: str,
    qdrant_collection: str,
    target_words: int,
    overlap_words: int,
) -> dict[str, Any]:
    try:
        clear_engine_cache()
        backend = build_embedding_backend(embedding)
        vector_store = build_vector_store(
            vector_backend,
            Path(qdrant_path),
            qdrant_collection,
            backend.name,
        )
        state = RetrievalState(Path(state_db))
        try:
            stats = ingest_directory(
                raw_dir=Path(raw_dir),
                state=state,
                embedding_backend=backend,
                vector_store=vector_store,
                target_words=int(target_words),
                overlap_words=int(overlap_words),
            )
            return asdict(stats)
        finally:
            state.close()
            if vector_store is not None:
                vector_store.close()
            clear_engine_cache()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_eval(
    state_db: str,
    embedding: str,
    vector_backend: str,
    qdrant_path: str,
    qdrant_collection: str,
    profile: str,
    reranker: str,
    queries_path: str,
    qrels_path: str,
    limit: int,
) -> dict[str, Any]:
    try:
        selected_reranker = reranker if PROFILES[profile].use_rerank else "none"
        engine = get_engine(
            state_db,
            embedding,
            selected_reranker,
            vector_backend,
            qdrant_path,
            qdrant_collection,
        )
        metrics, _, _ = evaluate(
            engine=engine,
            queries_path=Path(queries_path),
            qrels_path=Path(qrels_path),
            profile=profile,
            limit=int(limit),
        )
        return {
            "profile": profile,
            "embedding": engine.embedding_backend.name,
            "reranker": engine.reranker.name,
            "semantic_backend": semantic_backend_name(engine),
            "metrics": asdict(metrics),
        }
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def run_stats(state_db: str) -> dict[str, Any]:
    try:
        state = RetrievalState(Path(state_db))
        try:
            return state.stats()
        finally:
            state.close()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def get_engine(
    state_db: str,
    embedding: str,
    reranker: str,
    vector_backend: str,
    qdrant_path: str,
    qdrant_collection: str,
) -> RetrievalEngine:
    db_path = Path(state_db)
    signature = db_path.stat().st_mtime_ns if db_path.exists() else 0
    key = (
        str(db_path.resolve()),
        embedding,
        reranker,
        vector_backend,
        str(Path(qdrant_path).resolve()),
        qdrant_collection,
        str(signature),
    )
    if key not in ENGINE_CACHE:
        if len(ENGINE_CACHE) >= 4:
            clear_engine_cache()
        backend = build_embedding_backend(embedding)
        vector_store = build_vector_store(
            vector_backend,
            Path(qdrant_path),
            qdrant_collection,
            backend.name,
        )
        ENGINE_CACHE[key] = RetrievalEngine(
            RetrievalState(db_path),
            backend,
            reranker=build_reranker(reranker),
            vector_store=vector_store,
        )
    return ENGINE_CACHE[key]


def clear_engine_cache() -> None:
    for engine in ENGINE_CACHE.values():
        engine.close()
    ENGINE_CACHE.clear()


def build_vector_store(
    vector_backend: str,
    qdrant_path: Path,
    qdrant_collection: str,
    model_name: str,
) -> VectorStore | None:
    if vector_backend == "sqlite-exact":
        return None
    if vector_backend == "qdrant":
        return build_qdrant_store(qdrant_path, qdrant_collection, model_name)
    raise ValueError(f"Unknown vector backend: {vector_backend}")


def semantic_backend_name(engine: RetrievalEngine) -> str:
    return engine.vector_store.name if engine.vector_store else "sqlite-exact"


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the local retrieval UI.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--share", action="store_true")
    args = parser.parse_args()

    print(
        json.dumps(
            {
                "url": f"http://{args.host}:{args.port}",
                "state_db": str(DEFAULT_STATE),
                "raw_dir": str(DEFAULT_RAW),
            },
            indent=2,
        )
    )
    app = build_app().queue()
    app.launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(),
        share=args.share,
        show_error=True,
        prevent_thread_lock=True,
    )
    try:
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        clear_engine_cache()
        app.close()


if __name__ == "__main__":
    main()
