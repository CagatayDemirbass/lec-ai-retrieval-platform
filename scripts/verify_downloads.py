from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "external" / "beir" / "download_manifest.json"


def main() -> None:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    archive = ROOT / manifest["downloaded_archive"]
    actual_sha = sha256(archive)
    if actual_sha != manifest["sha256"]:
        raise SystemExit(f"SHA mismatch for {archive}: {actual_sha} != {manifest['sha256']}")

    expected = {
        "corpus.jsonl": manifest["unpacked_files"]["corpus_jsonl_rows"],
        "queries.jsonl": manifest["unpacked_files"]["queries_jsonl_rows"],
        "qrels/train.tsv": manifest["unpacked_files"]["qrels_train_rows_including_header"],
        "qrels/test.tsv": manifest["unpacked_files"]["qrels_test_rows_including_header"],
    }
    base = ROOT / "data" / "external" / "beir" / "scifact"
    for rel_path, expected_rows in expected.items():
        path = base / rel_path
        actual_rows = sum(1 for _ in path.open(encoding="utf-8"))
        if actual_rows != expected_rows:
            raise SystemExit(f"Row mismatch for {path}: {actual_rows} != {expected_rows}")

    raw_manifest = json.loads((ROOT / "data" / "raw" / "manifest.json").read_text(encoding="utf-8"))
    raw_files = raw_manifest["raw_files"]
    checks = {
        "text": len(list((ROOT / "data" / "raw" / "text").glob("*.txt"))),
        "pdf": len(list((ROOT / "data" / "raw" / "pdf").glob("*.pdf"))),
        "csv": len(list((ROOT / "data" / "raw" / "csv").glob("*.csv"))),
    }
    for key, count in checks.items():
        if count != raw_files[key]:
            raise SystemExit(f"Raw {key} count mismatch: {count} != {raw_files[key]}")

    print(
        json.dumps(
            {
                "status": "ok",
                "archive_sha256": actual_sha,
                "beir_rows": expected,
                "raw_files": raw_files,
            },
            indent=2,
        )
    )


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


if __name__ == "__main__":
    main()
