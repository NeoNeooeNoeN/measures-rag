# rag-system

A local retrieval-augmented generation pipeline: vector embeddings, cross-encoder reranking,
retrieval evaluation, and answers grounded in the retrieved passages.

**Status: work in progress.** It is being built in stages, and there is no command line yet:
the pieces below are used from Python and exercised by the tests. The design is in
[docs/planning](docs/planning).

## What works so far

- Value types for documents, chunks and search results, the default settings, and the error types.

## Still to come

- Corpus loading and chunking
- The vector index
- Embeddings and ingestion
- Reranking and two-stage retrieval
- Retrieval evaluation
- Answers with citations and the `rag` command line
- A sample corpus, a benchmark script and measured results

## Development

Python 3.12 or newer. From this folder, in PowerShell:

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python -m pip install --upgrade pip
.venv\Scripts\python -m pip install -e ".[dev]"
.venv\Scripts\python -m pytest
```
