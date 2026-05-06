from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from retrieval_platform.hashing import sha256_text
from retrieval_platform.schemas import Chunk, RawDocument


@dataclass(frozen=True)
class UpsertResult:
    content_changed: bool
    metadata_updated: bool


class RetrievalState:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path)
        self.conn.row_factory = sqlite3.Row
        self._init_db()

    def close(self) -> None:
        self.conn.close()

    def _init_db(self) -> None:
        self.conn.executescript(
            """
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS documents (
              doc_id TEXT PRIMARY KEY,
              title TEXT NOT NULL,
              source_path TEXT NOT NULL,
              source_type TEXT NOT NULL,
              content_hash TEXT NOT NULL,
              indexed_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS chunks (
              chunk_id TEXT PRIMARY KEY,
              doc_id TEXT NOT NULL,
              title TEXT NOT NULL,
              text TEXT NOT NULL,
              chunk_index INTEGER NOT NULL,
              source_path TEXT NOT NULL,
              source_type TEXT NOT NULL,
              text_hash TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id);
            CREATE TABLE IF NOT EXISTS embeddings (
              chunk_id TEXT NOT NULL,
              model TEXT NOT NULL,
              text_hash TEXT NOT NULL,
              dim INTEGER NOT NULL,
              vector BLOB NOT NULL,
              updated_at REAL NOT NULL,
              PRIMARY KEY (chunk_id, model)
            );
            """
        )
        self.conn.commit()

    def upsert_document(self, document: RawDocument, chunks: list[Chunk]) -> UpsertResult:
        content_hash = sha256_text(document.title + "\n" + document.text)
        current = self.conn.execute(
            """
            SELECT content_hash, title, source_path, source_type
            FROM documents
            WHERE doc_id = ?
            """,
            (document.doc_id,),
        ).fetchone()
        content_changed = current is None or current["content_hash"] != content_hash
        metadata_updated = bool(
            current
            and (
                current["title"] != document.title
                or current["source_path"] != str(document.source_path)
                or current["source_type"] != document.source_type
            )
        )
        if not content_changed and not metadata_updated:
            return UpsertResult(content_changed=False, metadata_updated=False)

        with self.conn:
            self.conn.execute(
                """
                INSERT INTO documents(
                  doc_id, title, source_path, source_type, content_hash, indexed_at
                )
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(doc_id) DO UPDATE SET
                  title=excluded.title,
                  source_path=excluded.source_path,
                  source_type=excluded.source_type,
                  content_hash=excluded.content_hash,
                  indexed_at=excluded.indexed_at
                """,
                (
                    document.doc_id,
                    document.title,
                    str(document.source_path),
                    document.source_type,
                    content_hash,
                    time.time(),
                ),
            )
            if content_changed:
                self.conn.execute(
                    """
                    DELETE FROM embeddings
                    WHERE chunk_id IN (SELECT chunk_id FROM chunks WHERE doc_id = ?)
                    """,
                    (document.doc_id,),
                )
                self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (document.doc_id,))
                self.conn.executemany(
                    """
                    INSERT INTO chunks(
                      chunk_id, doc_id, title, text, chunk_index, source_path, source_type,
                      text_hash
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            chunk.chunk_id,
                            chunk.doc_id,
                            chunk.title,
                            chunk.text,
                            chunk.chunk_index,
                            chunk.source_path,
                            chunk.source_type,
                            chunk.text_hash,
                        )
                        for chunk in chunks
                    ],
                )
            elif metadata_updated:
                self.conn.execute(
                    """
                    UPDATE chunks
                    SET source_path = ?, source_type = ?
                    WHERE doc_id = ?
                    """,
                    (str(document.source_path), document.source_type, document.doc_id),
                )
        return UpsertResult(
            content_changed=content_changed,
            metadata_updated=metadata_updated and not content_changed,
        )

    def embedding_is_current(self, chunk: Chunk, model: str) -> bool:
        row = self.conn.execute(
            "SELECT text_hash FROM embeddings WHERE chunk_id = ? AND model = ?",
            (chunk.chunk_id, model),
        ).fetchone()
        return bool(row and row["text_hash"] == chunk.text_hash)

    def upsert_embedding(self, chunk: Chunk, model: str, vector: np.ndarray) -> None:
        vector = vector.astype(np.float32)
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO embeddings(chunk_id, model, text_hash, dim, vector, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(chunk_id, model) DO UPDATE SET
                  text_hash=excluded.text_hash,
                  dim=excluded.dim,
                  vector=excluded.vector,
                  updated_at=excluded.updated_at
                """,
                (
                    chunk.chunk_id,
                    model,
                    chunk.text_hash,
                    int(vector.shape[0]),
                    vector.tobytes(),
                    time.time(),
                ),
            )

    def load_chunks(self) -> list[Chunk]:
        rows = self.conn.execute(
            """
            SELECT chunk_id, doc_id, title, text, chunk_index, source_path, source_type, text_hash
            FROM chunks
            ORDER BY doc_id, chunk_index
            """
        ).fetchall()
        return [
            Chunk(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                title=row["title"],
                text=row["text"],
                chunk_index=row["chunk_index"],
                source_path=row["source_path"],
                source_type=row["source_type"],
                text_hash=row["text_hash"],
            )
            for row in rows
        ]

    def load_embedding_matrix(self, model: str) -> tuple[list[str], np.ndarray]:
        rows = self.conn.execute(
            """
            SELECT chunk_id, dim, vector
            FROM embeddings
            WHERE model = ?
            ORDER BY chunk_id
            """,
            (model,),
        ).fetchall()
        if not rows:
            return [], np.zeros((0, 0), dtype=np.float32)
        chunk_ids = [row["chunk_id"] for row in rows]
        vectors = [
            np.frombuffer(row["vector"], dtype=np.float32).reshape(row["dim"]) for row in rows
        ]
        return chunk_ids, np.vstack(vectors).astype(np.float32)

    def stats(self) -> dict[str, int]:
        return {
            "documents": self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0],
            "chunks": self.conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
            "embeddings": self.conn.execute("SELECT COUNT(*) FROM embeddings").fetchone()[0],
        }

    def prune_missing_documents(self, valid_doc_ids: set[str]) -> int:
        rows = self.conn.execute("SELECT doc_id FROM documents").fetchall()
        stale_ids = [row["doc_id"] for row in rows if row["doc_id"] not in valid_doc_ids]
        for batch in batched(stale_ids, 500):
            placeholders = ",".join("?" for _ in batch)
            with self.conn:
                self.conn.execute(
                    f"""
                    DELETE FROM embeddings
                    WHERE chunk_id IN (
                      SELECT chunk_id FROM chunks WHERE doc_id IN ({placeholders})
                    )
                    """,
                    batch,
                )
                self.conn.execute(
                    f"DELETE FROM chunks WHERE doc_id IN ({placeholders})",
                    batch,
                )
                self.conn.execute(
                    f"DELETE FROM documents WHERE doc_id IN ({placeholders})",
                    batch,
                )
        return len(stale_ids)


def batched(values: list[str], size: int) -> list[tuple[str, ...]]:
    return [tuple(values[index : index + size]) for index in range(0, len(values), size)]
