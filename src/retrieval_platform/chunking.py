from __future__ import annotations

from retrieval_platform.hashing import sha256_text
from retrieval_platform.schemas import Chunk, RawDocument


def chunk_document(
    document: RawDocument,
    target_words: int = 180,
    overlap_words: int = 40,
) -> list[Chunk]:
    full_text = " ".join(part for part in [document.title, document.text] if part).strip()
    words = full_text.split()
    if not words:
        return []
    if len(words) <= target_words:
        text = " ".join(words)
        return [build_chunk(document, text, 0)]

    chunks: list[Chunk] = []
    start = 0
    chunk_index = 0
    step = max(1, target_words - overlap_words)
    while start < len(words):
        end = min(len(words), start + target_words)
        text = " ".join(words[start:end])
        chunks.append(build_chunk(document, text, chunk_index))
        if end == len(words):
            break
        start += step
        chunk_index += 1
    return chunks


def build_chunk(document: RawDocument, text: str, chunk_index: int) -> Chunk:
    text_hash = sha256_text(text)
    return Chunk(
        chunk_id=f"{document.doc_id}:{chunk_index}",
        doc_id=document.doc_id,
        title=document.title,
        text=text,
        chunk_index=chunk_index,
        source_path=str(document.source_path),
        source_type=document.source_type,
        text_hash=text_hash,
    )
