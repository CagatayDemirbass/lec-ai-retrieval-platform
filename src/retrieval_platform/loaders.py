from __future__ import annotations

import csv
import re
from collections.abc import Iterable
from pathlib import Path

from pypdf import PdfReader

from retrieval_platform.schemas import RawDocument

SUPPORTED_SUFFIXES = {".txt", ".pdf", ".csv"}


def iter_raw_documents(root: Path) -> Iterable[RawDocument]:
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIXES:
            continue
        yield from load_file(path)


def load_file(path: Path) -> list[RawDocument]:
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return [load_text(path)]
    if suffix == ".pdf":
        return [load_pdf(path)]
    if suffix == ".csv":
        return load_csv(path)
    raise ValueError(f"Unsupported file type: {path}")


def load_text(path: Path) -> RawDocument:
    content = path.read_text(encoding="utf-8")
    doc_id, title, text = parse_id_title_body(content, fallback_id=path.stem)
    return RawDocument(
        doc_id=doc_id,
        title=title,
        text=text,
        source_path=path,
        source_type="text",
    )


def load_pdf(path: Path) -> RawDocument:
    reader = PdfReader(str(path))
    content = "\n".join(page.extract_text() or "" for page in reader.pages)
    doc_id, title, text = parse_id_title_body(content, fallback_id=path.stem)
    return RawDocument(
        doc_id=doc_id,
        title=title,
        text=text,
        source_path=path,
        source_type="pdf",
    )


def load_csv(path: Path) -> list[RawDocument]:
    documents: list[RawDocument] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row_number, row in enumerate(reader, start=1):
            doc_id = normalise_whitespace(row.get("id") or f"{path.stem}:{row_number}")
            title = normalise_whitespace(row.get("title") or "")
            text = normalise_whitespace(row.get("text") or "")
            documents.append(
                RawDocument(
                    doc_id=doc_id,
                    title=title,
                    text=text,
                    source_path=path,
                    source_type="csv",
                    row_number=row_number,
                )
            )
    return documents


def parse_id_title_body(content: str, fallback_id: str) -> tuple[str, str, str]:
    lines = [line.strip() for line in content.splitlines()]
    doc_id = fallback_id
    title = ""
    body_start = 0
    for index, line in enumerate(lines[:8]):
        if line.lower().startswith("id:"):
            doc_id = normalise_whitespace(line.split(":", 1)[1])
            body_start = max(body_start, index + 1)
        elif line.lower().startswith("title:"):
            title = normalise_whitespace(line.split(":", 1)[1])
            body_start = max(body_start, index + 1)
    body = normalise_whitespace(" ".join(lines[body_start:]))
    body = re.sub(r"^Title:\s*", "", body)
    return doc_id, title, body


def normalise_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()
