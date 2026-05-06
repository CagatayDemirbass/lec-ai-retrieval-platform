# Sources

## Primary Dataset

BEIR SciFact was downloaded from the TU Darmstadt public BEIR dataset index:

- https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/
- https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip

The BEIR project documents this download pattern here:

- https://github.com/beir-cellar/beir/wiki/Datasets-available

The benchmark paper:

- https://arxiv.org/abs/2104.08663

## Reranking Models

The optional production reranker uses NVIDIA's Hugging Face model:

- https://huggingface.co/nvidia/llama-nemotron-rerank-1b-v2

The model card describes it as a multilingual cross-encoder reranker for
query-passage relevance scoring, with support for long documents up to 8,192
tokens. The README keeps it optional because downloading and running a 1B
parameter reranker is expensive for local CI.

## Why SciFact

SciFact gives the key ingredients needed for a serious Assignment 1 evaluation:

- 5,183 retrieval documents
- query set
- train/test qrels
- small enough to run locally in a one-day assignment
- standard BEIR format, so recall, MRR, and nDCG are meaningful

The mixed PDF/TXT/CSV files in `data/raw/` are generated from the public SciFact
corpus to exercise ingestion code across file formats. The evaluation still uses
the original SciFact query/qrels files.
