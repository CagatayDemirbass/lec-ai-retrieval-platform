from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.preprocessing import normalize


class EmbeddingBackend(ABC):
    name: str

    @abstractmethod
    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError


class HashingEmbeddingBackend(EmbeddingBackend):
    """Fast local embedding fallback for reproducible CI runs."""

    def __init__(self, n_features: int = 384) -> None:
        self.name = f"hashing-embedding-{n_features}"
        self.vectorizer = HashingVectorizer(
            n_features=n_features,
            alternate_sign=False,
            norm=None,
            lowercase=True,
            ngram_range=(1, 2),
        )

    def encode(self, texts: list[str]) -> np.ndarray:
        matrix = self.vectorizer.transform(texts)
        matrix = normalize(matrix, norm="l2", copy=False)
        return matrix.astype(np.float32).toarray()


class SentenceTransformerBackend(EmbeddingBackend):
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise RuntimeError("Install semantic extras: uv sync --extra semantic") from exc
        self.name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> np.ndarray:
        return self.model.encode(
            texts,
            batch_size=64,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype(np.float32)


def build_embedding_backend(name: str) -> EmbeddingBackend:
    if name in {"hashing", "local", "ci"}:
        return HashingEmbeddingBackend()
    if name in {"sentence-transformers", "sbert", "miniLM"}:
        return SentenceTransformerBackend()
    if name.startswith("sentence-transformers/"):
        return SentenceTransformerBackend(name)
    raise ValueError(f"Unknown embedding backend: {name}")
