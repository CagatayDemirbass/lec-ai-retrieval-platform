# Data Layout

```text
data/
  external/beir/scifact.zip       # Original BEIR SciFact archive
  external/beir/scifact/          # Unpacked BEIR corpus, queries, qrels
  raw/text/                       # Generated text inputs
  raw/pdf/                        # Generated PDF inputs
  raw/csv/                        # Generated CSV inputs
  raw/manifest.json               # Counts and source metadata
  processed/                      # Reserved for indexes/cache/eval artifacts
```

The raw files are generated from public SciFact records, not synthetic claims.
The generated PDF/CSV/TXT formats exist to exercise Assignment 1 ingestion
requirements while preserving BEIR qrels for evaluation.
