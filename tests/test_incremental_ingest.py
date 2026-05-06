from pathlib import Path

from retrieval_platform.embeddings import HashingEmbeddingBackend
from retrieval_platform.ingest import ingest_directory
from retrieval_platform.state import RetrievalState


def test_incremental_ingest_skips_unchanged_embeddings(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc1.txt").write_text(
        "ID: doc1\nTitle: Example\n\nThis document discusses retrieval systems.",
        encoding="utf-8",
    )
    state = RetrievalState(tmp_path / "state.sqlite3")
    backend = HashingEmbeddingBackend(n_features=32)

    first = ingest_directory(raw, state, backend, target_words=50)
    second = ingest_directory(raw, state, backend, target_words=50)

    assert first.embeddings_computed == 1
    assert first.embeddings_skipped == 0
    assert second.documents_changed == 0
    assert second.embeddings_computed == 0
    assert second.embeddings_skipped == 1


def test_changed_document_removes_stale_embeddings(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    doc = raw / "doc1.txt"
    doc.write_text(
        "ID: doc1\nTitle: Example\n\none two three four five six seven eight nine ten",
        encoding="utf-8",
    )
    state = RetrievalState(tmp_path / "state.sqlite3")
    backend = HashingEmbeddingBackend(n_features=32)

    ingest_directory(raw, state, backend, target_words=4, overlap_words=0)
    assert state.stats()["chunks"] == 3
    assert state.stats()["embeddings"] == 3

    doc.write_text("ID: doc1\nTitle: Example\n\nshort text", encoding="utf-8")
    stats = ingest_directory(raw, state, backend, target_words=4, overlap_words=0)

    assert stats.documents_changed == 1
    assert state.stats()["chunks"] == 1
    assert state.stats()["embeddings"] == 1


def test_removed_document_is_pruned(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    doc1 = raw / "doc1.txt"
    doc2 = raw / "doc2.txt"
    doc1.write_text("ID: doc1\nTitle: One\n\nalpha beta", encoding="utf-8")
    doc2.write_text("ID: doc2\nTitle: Two\n\ngamma delta", encoding="utf-8")
    state = RetrievalState(tmp_path / "state.sqlite3")
    backend = HashingEmbeddingBackend(n_features=32)

    ingest_directory(raw, state, backend, target_words=20)
    doc2.unlink()
    stats = ingest_directory(raw, state, backend, target_words=20)

    assert stats.documents_deleted == 1
    assert state.stats()["documents"] == 1
    assert state.stats()["chunks"] == 1
    assert state.stats()["embeddings"] == 1
