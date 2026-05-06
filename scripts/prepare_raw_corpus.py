from __future__ import annotations

import csv
import json
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCIFACT = ROOT / "data" / "external" / "beir" / "scifact"
RAW = ROOT / "data" / "raw"

TEXT_COUNT = 3_500
PDF_COUNT = 300
CSV_ROWS_PER_FILE = 50


def main() -> None:
    docs = load_corpus(SCIFACT / "corpus.jsonl")
    (RAW / "text").mkdir(parents=True, exist_ok=True)
    (RAW / "pdf").mkdir(parents=True, exist_ok=True)
    (RAW / "csv").mkdir(parents=True, exist_ok=True)

    clear_generated_files()
    text_docs = docs[:TEXT_COUNT]
    pdf_docs = docs[TEXT_COUNT : TEXT_COUNT + PDF_COUNT]
    csv_docs = docs[TEXT_COUNT + PDF_COUNT :]
    csv_files = (len(csv_docs) + CSV_ROWS_PER_FILE - 1) // CSV_ROWS_PER_FILE

    for doc in text_docs:
        write_text_doc(doc)

    for doc in pdf_docs:
        write_pdf_doc(doc)

    for batch_id in range(csv_files):
        start = batch_id * CSV_ROWS_PER_FILE
        batch = csv_docs[start : start + CSV_ROWS_PER_FILE]
        write_csv_batch(batch_id, batch)

    manifest = {
        "source": "BEIR SciFact",
        "source_url": "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip",
        "raw_files": {
            "text": len(text_docs),
            "pdf": len(pdf_docs),
            "csv": csv_files,
            "total_files": len(text_docs) + len(pdf_docs) + csv_files,
        },
        "retrieval_documents_represented": len(text_docs) + len(pdf_docs) + len(csv_docs),
        "notes": [
            "Text/PDF/CSV files are derived from the public BEIR SciFact corpus.",
            "CSV files contain multiple corpus rows so a row-aware CSV loader can index each row.",
            (
                "The original BEIR corpus, queries, and qrels remain unchanged under "
                "data/external/beir."
            ),
        ],
    }
    (ROOT / "data" / "raw" / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=True), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))


def load_corpus(path: Path) -> list[dict[str, str]]:
    docs = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            docs.append(
                {
                    "id": str(row["_id"]),
                    "title": row.get("title", ""),
                    "text": row.get("text", ""),
                }
            )
    return docs


def clear_generated_files() -> None:
    for folder, suffix in [("text", "*.txt"), ("pdf", "*.pdf"), ("csv", "*.csv")]:
        for path in (RAW / folder).glob(suffix):
            path.unlink()


def write_text_doc(doc: dict[str, str]) -> None:
    path = RAW / "text" / f"{safe_id(doc['id'])}.txt"
    content = f"ID: {doc['id']}\nTitle: {doc['title']}\n\n{doc['text']}\n"
    path.write_text(content, encoding="utf-8")


def write_csv_batch(batch_id: int, docs: list[dict[str, str]]) -> None:
    path = RAW / "csv" / f"scifact_batch_{batch_id:03d}.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "title", "text"])
        writer.writeheader()
        writer.writerows(docs)


def write_pdf_doc(doc: dict[str, str]) -> None:
    path = RAW / "pdf" / f"{safe_id(doc['id'])}.pdf"
    title = doc["title"] or f"SciFact document {doc['id']}"
    lines = [f"ID: {doc['id']}", f"Title: {title}", ""]
    lines.extend(textwrap.wrap(doc["text"], width=92)[:58])
    path.write_bytes(build_simple_pdf(lines))


def build_simple_pdf(lines: list[str]) -> bytes:
    text_commands = ["BT", "/F1 10 Tf", "40 750 Td"]
    for index, line in enumerate(lines):
        escaped = pdf_escape(line)
        if index == 0:
            text_commands.append(f"({escaped}) Tj")
        else:
            text_commands.append(f"0 -12 Td ({escaped}) Tj")
    text_commands.append("ET")
    stream = "\n".join(text_commands).encode("latin-1", errors="replace")

    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        (
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Resources << /Font << /F1 4 0 R >> >> /Contents 5 0 R >>"
        ),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
        (
            b"<< /Length "
            + str(len(stream)).encode("ascii")
            + b" >>\nstream\n"
            + stream
            + b"\nendstream"
        ),
    ]

    output = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_id, obj in enumerate(objects, start=1):
        offsets.append(len(output))
        output.extend(f"{obj_id} 0 obj\n".encode("ascii"))
        output.extend(obj)
        output.extend(b"\nendobj\n")

    xref_offset = len(output)
    output.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    output.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        output.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    output.extend(
        (
            f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_offset}\n%%EOF\n"
        ).encode("ascii")
    )
    return bytes(output)


def pdf_escape(value: str) -> str:
    return value.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def safe_id(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "_" for char in value)


if __name__ == "__main__":
    main()
