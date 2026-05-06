from pathlib import Path

from retrieval_platform.embeddings import HashingEmbeddingBackend
from retrieval_platform.ingest import ingest_directory
from retrieval_platform.schemas import Chunk
from retrieval_platform.search import RetrievalEngine
from retrieval_platform.state import RetrievalState


def test_search_returns_relevant_document(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc1.txt").write_text(
        "ID: doc1\nTitle: Mitochondrial respiration\n\nBreast cancer cells respond to starvation.",
        encoding="utf-8",
    )
    (raw / "doc2.txt").write_text(
        "ID: doc2\nTitle: Astronomy\n\nTelescopes observe distant galaxies.",
        encoding="utf-8",
    )
    state = RetrievalState(tmp_path / "state.sqlite3")
    backend = HashingEmbeddingBackend(n_features=64)
    ingest_directory(raw, state, backend, target_words=50)

    engine = RetrievalEngine(state, backend)
    results, _ = engine.search("breast cancer cells", top_k=1, profile="hybrid-rerank")

    assert results[0].doc_id == "doc1"


class BoostDocTwoReranker:
    name = "test-model-reranker"

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        initial_scores: dict[str, float],
    ) -> dict[str, float]:
        del query
        return {
            chunk.chunk_id: initial_scores[chunk.chunk_id] + (10.0 if chunk.doc_id == "doc2" else 0)
            for chunk in chunks
        }


def test_search_uses_pluggable_reranker(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "doc1.txt").write_text(
        "ID: doc1\nTitle: Mitochondrial respiration\n\nBreast cancer cells respond to starvation.",
        encoding="utf-8",
    )
    (raw / "doc2.txt").write_text(
        "ID: doc2\nTitle: Breast cancer model\n\nCells are measured in an unrelated assay.",
        encoding="utf-8",
    )
    state = RetrievalState(tmp_path / "state.sqlite3")
    backend = HashingEmbeddingBackend(n_features=64)
    ingest_directory(raw, state, backend, target_words=50)

    engine = RetrievalEngine(state, backend, reranker=BoostDocTwoReranker())
    results, _ = engine.search("breast cancer cells", top_k=1, profile="hybrid-rerank")

    assert results[0].doc_id == "doc2"
