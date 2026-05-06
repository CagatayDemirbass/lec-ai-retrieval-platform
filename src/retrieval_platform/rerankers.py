from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from retrieval_platform.schemas import Chunk
from retrieval_platform.tokenization import tokenize


class Reranker(Protocol):
    name: str

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        initial_scores: dict[str, float],
    ) -> dict[str, float]:
        """Return final scores for candidate chunks."""


@dataclass(frozen=True)
class NoopReranker:
    name: str = "no-reranker"

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        initial_scores: dict[str, float],
    ) -> dict[str, float]:
        del query
        return {chunk.chunk_id: initial_scores[chunk.chunk_id] for chunk in chunks}


@dataclass(frozen=True)
class LexicalReranker:
    name: str = "lexical-reranker"

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        initial_scores: dict[str, float],
    ) -> dict[str, float]:
        query_tokens = set(tokenize(query))
        reranked = {}
        for chunk in chunks:
            doc_tokens = set(tokenize(chunk.title + " " + chunk.text))
            overlap = len(query_tokens.intersection(doc_tokens)) / max(1, len(query_tokens))
            title_overlap = len(query_tokens.intersection(tokenize(chunk.title))) / max(
                1, len(query_tokens)
            )
            phrase_bonus = 0.005 if query.lower() in chunk.text.lower() else 0.0
            reranked[chunk.chunk_id] = (
                initial_scores[chunk.chunk_id]
                + 0.006 * overlap
                + 0.004 * title_overlap
                + phrase_bonus
            )
        return reranked


class CrossEncoderReranker:
    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        model_weight: float = 0.65,
    ) -> None:
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "Cross-encoder reranking requires the semantic extra. "
                "Run: uv sync --extra dev --extra semantic"
            ) from exc
        self.model_name = model_name
        self.name = f"cross-encoder:{model_name}"
        self.model_weight = model_weight
        self.model = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        initial_scores: dict[str, float],
    ) -> dict[str, float]:
        pairs = [(query, chunk.title + "\n" + chunk.text) for chunk in chunks]
        model_scores = np.asarray(self.model.predict(pairs), dtype=np.float32)
        model_scores = normalize(model_scores)
        fused_scores = normalize(
            np.asarray([initial_scores[chunk.chunk_id] for chunk in chunks], dtype=np.float32)
        )
        combined = self.model_weight * model_scores + (1.0 - self.model_weight) * fused_scores
        return {
            chunk.chunk_id: float(score)
            for chunk, score in zip(chunks, combined.tolist(), strict=True)
        }


class NemotronReranker:
    def __init__(
        self,
        model_name: str = "nvidia/llama-nemotron-rerank-1b-v2",
        model_weight: float = 0.75,
        max_length: int = 1024,
        batch_size: int = 4,
        device: str | None = None,
    ) -> None:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, AutoTokenizer
        except ImportError as exc:
            raise RuntimeError(
                "Nemotron reranking requires the rerank extra. "
                "Run: uv sync --extra dev --extra rerank"
            ) from exc

        self.model_name = model_name
        self.name = f"nemotron:{model_name}"
        self.model_weight = model_weight
        self.max_length = max_length
        self.batch_size = batch_size
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.bfloat16 if self.device.startswith("cuda") else torch.float32
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            trust_remote_code=True,
            torch_dtype=dtype,
        )
        self.model.to(self.device)
        self.model.eval()

    def rerank(
        self,
        query: str,
        chunks: list[Chunk],
        initial_scores: dict[str, float],
    ) -> dict[str, float]:
        texts = [
            prompt_template(query, chunk.title + "\n" + chunk.text)
            for chunk in chunks
        ]
        model_scores: list[float] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = self.tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with self.torch.no_grad():
                logits = self.model(**encoded).logits
            scores = logits[:, -1] if logits.ndim == 2 else logits
            model_scores.extend(scores.detach().float().cpu().numpy().tolist())

        normalized_model_scores = normalize(np.asarray(model_scores, dtype=np.float32))
        fused_scores = normalize(
            np.asarray([initial_scores[chunk.chunk_id] for chunk in chunks], dtype=np.float32)
        )
        combined = (
            self.model_weight * normalized_model_scores
            + (1.0 - self.model_weight) * fused_scores
        )
        return {
            chunk.chunk_id: float(score)
            for chunk, score in zip(chunks, combined.tolist(), strict=True)
        }


def build_reranker(name: str) -> Reranker:
    normalized = name.strip()
    if normalized in {"none", "off"}:
        return NoopReranker()
    if normalized in {"lexical", "heuristic"}:
        return LexicalReranker()
    if normalized in {"nemotron", "llama-nemotron", "nvidia-nemotron"}:
        return NemotronReranker()
    if normalized.startswith("nvidia/llama-nemotron") or normalized.startswith(
        "llama-nemotron"
    ):
        return NemotronReranker(model_name=normalized)
    if normalized in {"cross-encoder", "ms-marco"}:
        return CrossEncoderReranker()
    if normalized.startswith("cross-encoder/"):
        return CrossEncoderReranker(model_name=normalized)
    return CrossEncoderReranker(model_name=normalized)


def prompt_template(query: str, passage: str) -> str:
    return f"question:{query} \n \n passage:{passage}"


def normalize(scores: np.ndarray) -> np.ndarray:
    if scores.size == 0:
        return scores
    low = float(scores.min())
    high = float(scores.max())
    if high - low < 1e-9:
        return np.zeros_like(scores, dtype=np.float32)
    return ((scores - low) / (high - low)).astype(np.float32)
