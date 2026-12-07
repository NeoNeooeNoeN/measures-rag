# rag-system

A local retrieval-augmented generation pipeline: vector embeddings, cross-encoder reranking,
retrieval evaluation, and answers grounded in the retrieved passages.

**Status: work in progress.** It is being built in stages, and there is no command line yet:
the pieces below are used from Python and exercised by the tests. The design is in
[docs/planning](docs/planning).

## What works so far

- Value types for documents, chunks and search results, the default settings, and the error types.
- Reading a corpus: a folder of `.md`/`.txt` files, or a JSONL file with one document per line.
- Chunking by token count, with character offsets back into the source document.
- A single-file SQLite index with exact cosine search over chunk embeddings.
- Embeddings from any sentence-transformers model (default `BAAI/bge-small-en-v1.5`).
- Incremental ingestion: new documents are added, changed ones re-embedded, removed ones dropped.
- Optional cross-encoder reranking of the best candidates.
- A `Retriever` that runs both stages and returns passages with both scores.
- Retrieval evaluation on labelled queries: hit, precision, recall, MRR, MAP and nDCG with trec_eval's definitions, and a paired bootstrap interval for comparing two configurations.

## Still to come

- Answers with citations and the `rag` command line
- A sample corpus, a benchmark script and measured results

## Development

Python 3.12 or newer. From this folder, in PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
# NVIDIA GPU only. PyPI's Windows build of PyTorch is CPU-only, so install a CUDA build first:
.venv\Scripts\python -m pip install torch --index-url https://download.pytorch.org/whl/cu132
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```
