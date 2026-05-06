from pathlib import Path

import pytest

from retrieval_platform.embeddings import HashingEmbeddingBackend
from retrieval_platform.ingest import ingest_directory
from retrieval_platform.search import RetrievalEngine
from retrieval_platform.state import RetrievalState
from retrieval_platform.vector_store import build_qdrant_store

pytest.importorskip("qdrant_client")


def test_qdrant_vector_store_syncs_and_serves_semantic_search(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc1.txt").write_text(
        "ID: doc1\nTitle: Cancer response\n\nBreast cancer cells show apoptotic response.",
        encoding="utf-8",
    )
    (raw / "doc2.txt").write_text(
        "ID: doc2\nTitle: Astronomy\n\nTelescopes observe distant galaxies.",
        encoding="utf-8",
    )
    backend = HashingEmbeddingBackend(n_features=64)
    state = RetrievalState(tmp_path / "state.sqlite3")
    vector_store = build_qdrant_store(tmp_path / "qdrant", "test_chunks", backend.name)

    stats = ingest_directory(raw, state, backend, vector_store=vector_store, target_words=50)

    assert stats.vector_store == "qdrant-local:test_chunks"
    assert stats.vector_points_upserted == 2
    assert stats.vector_points_total == 2
    second = ingest_directory(raw, state, backend, vector_store=vector_store, target_words=50)
    assert second.embeddings_computed == 0
    assert second.vector_points_upserted == 0
    assert second.vector_points_total == 2
    vector_store.close()

    search_store = build_qdrant_store(tmp_path / "qdrant", "test_chunks", backend.name)
    engine = RetrievalEngine(state, backend, vector_store=search_store)
    results, _ = engine.search(
        "breast cancer cells apoptotic response",
        top_k=1,
        profile="semantic",
    )

    assert results[0].doc_id == "doc1"
    engine.close()


def test_qdrant_vector_store_prunes_removed_documents(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    doc1 = raw / "doc1.txt"
    doc2 = raw / "doc2.txt"
    doc1.write_text("ID: doc1\nTitle: One\n\nalpha beta gamma", encoding="utf-8")
    doc2.write_text("ID: doc2\nTitle: Two\n\ndelta epsilon zeta", encoding="utf-8")
    backend = HashingEmbeddingBackend(n_features=32)
    state = RetrievalState(tmp_path / "state.sqlite3")
    vector_path = tmp_path / "qdrant"

    vector_store = build_qdrant_store(vector_path, "test_chunks", backend.name)
    ingest_directory(raw, state, backend, vector_store=vector_store, target_words=50)
    assert vector_store.count() == 2
    vector_store.close()

    doc2.unlink()
    vector_store = build_qdrant_store(vector_path, "test_chunks", backend.name)
    stats = ingest_directory(raw, state, backend, vector_store=vector_store, target_words=50)

    assert stats.documents_deleted == 1
    assert stats.vector_points_deleted == 1
    assert stats.vector_points_total == 1
    vector_store.close()
    state.close()
