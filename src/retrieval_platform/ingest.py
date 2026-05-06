from __future__ import annotations

import time
from pathlib import Path

from tqdm import tqdm

from retrieval_platform.chunking import chunk_document
from retrieval_platform.embeddings import EmbeddingBackend
from retrieval_platform.loaders import SUPPORTED_SUFFIXES, iter_raw_documents
from retrieval_platform.schemas import Chunk, IngestStats
from retrieval_platform.state import RetrievalState
from retrieval_platform.vector_store import VectorStore, VectorSyncStats


def ingest_directory(
    raw_dir: Path,
    state: RetrievalState,
    embedding_backend: EmbeddingBackend,
    vector_store: VectorStore | None = None,
    target_words: int = 180,
    overlap_words: int = 40,
    batch_size: int = 64,
) -> IngestStats:
    started = time.perf_counter()
    files_seen = len(
        [
            path
            for path in raw_dir.rglob("*")
            if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
        ]
    )
    documents_seen = 0
    chunks_seen = 0
    documents_changed = 0
    documents_metadata_updated = 0
    documents_deleted = 0
    chunks_inserted = 0
    embeddings_computed = 0
    embeddings_skipped = 0
    pending: list[Chunk] = []
    documents = list(iter_raw_documents(raw_dir))
    valid_doc_ids: set[str] = set()

    for document in tqdm(documents, desc="ingest", unit="doc"):
        valid_doc_ids.add(document.doc_id)
        documents_seen += 1
        chunks = chunk_document(document, target_words=target_words, overlap_words=overlap_words)
        chunks_seen += len(chunks)
        upsert_result = state.upsert_document(document, chunks)
        if upsert_result.content_changed:
            documents_changed += 1
            chunks_inserted += len(chunks)
        elif upsert_result.metadata_updated:
            documents_metadata_updated += 1
        for chunk in chunks:
            if state.embedding_is_current(chunk, embedding_backend.name):
                embeddings_skipped += 1
            else:
                pending.append(chunk)
            if len(pending) >= batch_size:
                embeddings_computed += embed_pending(state, embedding_backend, pending)
                pending = []

    if pending:
        embeddings_computed += embed_pending(state, embedding_backend, pending)

    documents_deleted = state.prune_missing_documents(valid_doc_ids)
    vector_stats = VectorSyncStats()
    if vector_store is not None:
        vector_stats = vector_store.sync_from_state(state)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return IngestStats(
        files_seen=files_seen,
        documents_seen=documents_seen,
        chunks_seen=chunks_seen,
        documents_changed=documents_changed,
        documents_metadata_updated=documents_metadata_updated,
        documents_deleted=documents_deleted,
        chunks_inserted=chunks_inserted,
        embeddings_computed=embeddings_computed,
        embeddings_skipped=embeddings_skipped,
        elapsed_ms=elapsed_ms,
        vector_store=vector_store.name if vector_store else None,
        vector_points_upserted=vector_stats.points_upserted,
        vector_points_deleted=vector_stats.points_deleted,
        vector_points_total=vector_stats.points_total,
    )


def embed_pending(
    state: RetrievalState,
    embedding_backend: EmbeddingBackend,
    chunks: list[Chunk],
) -> int:
    vectors = embedding_backend.encode([chunk.text for chunk in chunks])
    for chunk, vector in zip(chunks, vectors, strict=True):
        state.upsert_embedding(chunk, embedding_backend.name, vector)
    return len(chunks)
