from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from retrieval_platform.schemas import Chunk
from retrieval_platform.state import RetrievalState

POINT_NAMESPACE = uuid.UUID("7c1d33a8-3a6e-4878-9f3b-aefdc207de76")


@dataclass(frozen=True)
class VectorSyncStats:
    points_upserted: int = 0
    points_deleted: int = 0
    points_total: int = 0


class VectorStore(Protocol):
    @property
    def name(self) -> str: ...

    def sync_from_state(self, state: RetrievalState) -> VectorSyncStats: ...

    def search(self, query_vector: np.ndarray, top_n: int) -> list[tuple[str, float]]: ...

    def count(self) -> int: ...

    def close(self) -> None: ...


@dataclass
class QdrantVectorStore:
    path: Path
    collection_name: str
    model_name: str
    batch_size: int = 256

    def __post_init__(self) -> None:
        qdrant = require_qdrant()
        self.path.mkdir(parents=True, exist_ok=True)
        self.client = qdrant.QdrantClient(path=str(self.path))

    @property
    def name(self) -> str:
        return f"qdrant-local:{self.collection_name}"

    def sync_from_state(self, state: RetrievalState) -> VectorSyncStats:
        chunk_by_id = {chunk.chunk_id: chunk for chunk in state.load_chunks()}
        embedding_ids, matrix = state.load_embedding_matrix(self.model_name)
        if not embedding_ids:
            return VectorSyncStats()

        self._ensure_collection(int(matrix.shape[1]))
        qdrant = require_qdrant()
        existing_payloads = self._existing_payloads()
        valid_point_ids: set[str] = set()
        points: list[Any] = []
        points_upserted = 0

        for chunk_id, vector in zip(embedding_ids, matrix, strict=True):
            chunk = chunk_by_id.get(chunk_id)
            if chunk is None:
                continue
            point_id = self._point_id(chunk_id)
            valid_point_ids.add(point_id)
            payload = self._payload_for_chunk(chunk)
            if existing_payloads.get(chunk_id) == payload:
                continue
            points.append(
                qdrant.PointStruct(
                    id=point_id,
                    vector=vector.astype(np.float32).tolist(),
                    payload=payload,
                )
            )
            if len(points) >= self.batch_size:
                points_upserted += self._upsert(points)
                points = []

        if points:
            points_upserted += self._upsert(points)

        points_deleted = self._delete_stale_points(valid_point_ids)
        return VectorSyncStats(
            points_upserted=points_upserted,
            points_deleted=points_deleted,
            points_total=self.count(),
        )

    def search(self, query_vector: np.ndarray, top_n: int) -> list[tuple[str, float]]:
        if not self.client.collection_exists(self.collection_name):
            raise RuntimeError(
                f"Qdrant collection {self.collection_name!r} does not exist. "
                "Run ingest with --vector-db first."
            )

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.astype(np.float32),
            query_filter=self._model_filter(),
            limit=top_n,
            with_payload=True,
            with_vectors=False,
        )
        ranking: list[tuple[str, float]] = []
        for point in response.points:
            payload = point.payload or {}
            chunk_id = payload.get("chunk_id")
            if isinstance(chunk_id, str):
                ranking.append((chunk_id, float(point.score)))
        return ranking

    def count(self) -> int:
        if not self.client.collection_exists(self.collection_name):
            return 0
        return int(
            self.client.count(
                collection_name=self.collection_name,
                count_filter=self._model_filter(),
                exact=True,
            ).count
        )

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def _ensure_collection(self, dim: int) -> None:
        qdrant = require_qdrant()
        if self.client.collection_exists(self.collection_name):
            info = self.client.get_collection(self.collection_name)
            vectors = info.config.params.vectors
            current_dim = getattr(vectors, "size", None)
            if current_dim != dim:
                raise RuntimeError(
                    f"Qdrant collection {self.collection_name!r} has dimension "
                    f"{current_dim}, but {self.model_name!r} produced {dim}. "
                    "Use a different --vector-collection for this embedding model."
                )
            return

        self.client.create_collection(
            collection_name=self.collection_name,
            vectors_config=qdrant.VectorParams(size=dim, distance=qdrant.Distance.COSINE),
        )

    def _upsert(self, points: list[Any]) -> int:
        self.client.upsert(collection_name=self.collection_name, points=points, wait=True)
        return len(points)

    def _delete_stale_points(self, valid_point_ids: set[str]) -> int:
        qdrant = require_qdrant()
        deleted = 0
        offset: Any | None = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._model_filter(),
                limit=1000,
                offset=offset,
                with_payload=False,
                with_vectors=False,
            )
            stale_ids = [
                str(record.id) for record in records if str(record.id) not in valid_point_ids
            ]
            if stale_ids:
                self.client.delete(
                    collection_name=self.collection_name,
                    points_selector=qdrant.PointIdsList(points=stale_ids),
                    wait=True,
                )
                deleted += len(stale_ids)
            if offset is None:
                break
        return deleted

    def _existing_payloads(self) -> dict[str, dict[str, Any]]:
        payloads: dict[str, dict[str, Any]] = {}
        offset: Any | None = None
        while True:
            records, offset = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=self._model_filter(),
                limit=1000,
                offset=offset,
                with_payload=True,
                with_vectors=False,
            )
            for record in records:
                payload = dict(record.payload or {})
                chunk_id = payload.get("chunk_id")
                if isinstance(chunk_id, str):
                    payloads[chunk_id] = payload
            if offset is None:
                break
        return payloads

    def _payload_for_chunk(self, chunk: Chunk) -> dict[str, Any]:
        return {
            "chunk_id": chunk.chunk_id,
            "doc_id": chunk.doc_id,
            "title": chunk.title,
            "source_path": chunk.source_path,
            "source_type": chunk.source_type,
            "text_hash": chunk.text_hash,
            "model": self.model_name,
        }

    def _model_filter(self) -> Any:
        qdrant = require_qdrant()
        return qdrant.Filter(
            must=[
                qdrant.FieldCondition(
                    key="model",
                    match=qdrant.MatchValue(value=self.model_name),
                )
            ]
        )

    def _point_id(self, chunk_id: str) -> str:
        return str(uuid.uuid5(POINT_NAMESPACE, f"{self.model_name}:{chunk_id}"))


def build_qdrant_store(path: Path, collection_name: str, model_name: str) -> QdrantVectorStore:
    return QdrantVectorStore(path=path, collection_name=collection_name, model_name=model_name)


def require_qdrant() -> Any:
    try:
        from qdrant_client import QdrantClient
        from qdrant_client.models import (
            Distance,
            FieldCondition,
            Filter,
            MatchValue,
            PointIdsList,
            PointStruct,
            VectorParams,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Qdrant vector DB requires the vector extra. "
            "Run: uv sync --extra dev --extra vector"
        ) from exc

    return type(
        "QdrantImports",
        (),
        {
            "QdrantClient": QdrantClient,
            "Distance": Distance,
            "FieldCondition": FieldCondition,
            "Filter": Filter,
            "MatchValue": MatchValue,
            "PointIdsList": PointIdsList,
            "PointStruct": PointStruct,
            "VectorParams": VectorParams,
        },
    )
