# Task list

Tests were written before the code in every phase.

## P0: scaffold
- [x] `pyproject.toml`, `.gitignore`, virtual environment
- [x] `tests/conftest.py`, `tests/fakes.py` (hashing embedder, scripted reranker)

## P1: types and configuration
- [x] `domain.py`, `config.py`, `errors.py`

## P2: independent tracks (each needs only P1)
- [x] 2A `loaders.py`, `chunking.py`
- [x] 2B `embedding.py`, `reranking.py`
- [x] 2C `store.py`
- [x] 2D `evaluation/metrics.py`, `evaluation/stats.py`, parity test against `pytrec_eval`

## P3: pipeline (needs 2A-2C)
- [x] `ingest.py`
- [x] `retrieval.py`

## P4
- [x] 4A `evaluation/datasets.py`, `runner.py`, `report.py`, `manifest.py`
- [x] 4B `generation.py`
- [x] 4C `data/sample/`, `scripts/fetch_scifact.py`

## P5: CLI
- [x] `cli.py`, `backends.py`, `console.py`, `__main__.py`, end-to-end tests

## P6: validation
- [x] Real-model end-to-end run on the sample corpus
- [x] SciFact: dense-only nDCG@10 against the published score
- [x] SciFact: dense vs reranked, two rerankers, default chosen on the training split
- [x] Saved rankings re-scored with `pytrec_eval`
- [x] Answer step driven through the real SDK against a local stand-in server
- [ ] Answer step against the live API (no credentials on the build machine)

## P7: review (code quality, Python, RAG methodology, security) and fixes
- [x] `--rebuild` builds beside the old index and replaces it only on success
- [x] Chunk size covers title plus text; the title is not repeated in a chunk that opens with it
- [x] No verdict below 10 queries; candidate ceiling reported
- [x] Control characters stripped from terminal output and from labels sent to the model
- [x] Index recognition tightened and read-only; damaged indexes reported as such
- [x] Directory junctions and symbolic links are not followed
- [x] Shared JSONL reader; environmental errors reported without a traceback

## Not done (see the README's Limits)
- BM25 / hybrid search, approximate index, PDF parsing, answer-quality evaluation
