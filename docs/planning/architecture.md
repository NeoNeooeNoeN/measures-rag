# Architecture

## Data flow

```
INGEST   source ─► loaders ─► chunking ─► Embedder ─► VectorStore (SQLite file)
                   Document    Chunk       vectors

QUERY    question ─► Embedder ─► VectorStore.search ─► Reranker ─► top-k passages
                     vector      candidate_k chunks    (optional)        │
                                                                         ▼
ASK                                                    AnswerGenerator (Claude, citations)

EVAL     labelled queries ─► one "arm" per configuration ─► metrics ─► comparison ─► report
                             (dense, dense+reranker A, ...)            (bootstrap CI)
```

## Modules

| Module | Responsibility | Depends on |
|---|---|---|
| `domain` | Frozen value types: `Document`, `Chunk`, `ScoredChunk`, `RankedDoc`, `IndexMeta` | none |
| `config` | Defaults and `ChunkingConfig` | none |
| `errors` | `RagError` hierarchy for expected, user-facing failures | none |
| `loaders` | Read a directory of `.md`/`.txt` files or a JSONL corpus into `Document`s | domain |
| `chunking` | Split a `Document` into `Chunk`s with character offsets | domain, config |
| `embedding` | `Embedder` protocol and the sentence-transformers implementation | none |
| `reranking` | `Reranker` protocol and the cross-encoder implementation | none |
| `store` | `VectorStore` protocol and `SqliteVectorStore` (persistence and exact search) | domain |
| `text`, `jsonl` | Shared text checks; JSONL reading with file-and-line errors | errors |
| `backends` | Builds the real model backends and the API client | embedding, reranking |
| `console` | Formats results for the terminal | domain |
| `ingest` | Incremental sync of documents into the store | chunking, embedding, store |
| `retrieval` | Two-stage retrieval, plus document-level ranking for evaluation | embedding, reranking, store |
| `generation` | Grounded answer with citations through the Anthropic API | domain |
| `evaluation.metrics` | Pure ranking metrics | none |
| `evaluation.stats` | Paired bootstrap interval, win/tie/loss | none |
| `evaluation.datasets` | Load and validate labelled queries | errors |
| `evaluation.runner` | Run arms over queries, compare them | datasets, metrics, stats |
| `evaluation.manifest` | Record what produced a report: data, models, settings, versions | none |
| `evaluation.report` | Text table and JSON report | runner |
| `cli` | `rag` command; the only place backends are constructed | everything |

## Boundaries

- **Model backends sit behind protocols.** `Embedder` and `Reranker` each have one real
  implementation and one deterministic fake used by the tests, so the suite never downloads a
  model.
- **Storage sits behind `VectorStore`.** Business logic never touches SQL.
- **Heavy imports are lazy.** `torch` and `sentence_transformers` are imported only when a real
  backend is constructed, so `rag --help` and the tests stay fast.
- **The evaluation package knows nothing about models or storage.** It receives a function
  `query -> ranked documents`, which keeps the metric code independently testable.
