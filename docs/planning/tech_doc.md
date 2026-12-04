# Technical notes

## Stack

| Concern | Choice | Why | Rejected |
|---|---|---|---|
| Language | Python 3.12+ | The embedding and reranking ecosystem lives here | |
| Embeddings | `sentence-transformers`, default `BAAI/bge-small-en-v1.5` | Any Hugging Face model, runs on GPU or CPU | `fastembed`: lighter, but a fixed model list and awkward GPU setup on Windows |
| Reranking | `sentence-transformers` `CrossEncoder`, default `cross-encoder/ms-marco-MiniLM-L6-v2` | Same library, small and fast | |
| Vector store | SQLite + NumPy exact search | One file, transactional, no native dependency, no approximation error in evaluation | FAISS, Chroma, LanceDB: more moving parts with no benefit below ~1M chunks |
| Chunking | `semantic-text-splitter` | Splits on semantic boundaries, Markdown-aware, returns character offsets, sizes by any length function | Hand-rolled regex sentence splitting |
| Metrics | Pure Python, cross-checked against `pytrec_eval` in tests | A few lines each; no fragile runtime dependency | `ranx` (pulls in numba) |
| Generation | `anthropic` SDK, default `claude-opus-5-5` | Native citations over document blocks | Prompt-engineered `[1]` markers |
| CLI | `argparse` | Standard library is enough | |

## Chunk sizes are in tokens

Chunk size is measured with the embedding model's own tokenizer and covers everything that is
embedded for a chunk: its title and its text. The room a title takes is subtracted from every
chunk of its document, so nothing exceeds the model's input limit and gets cut off unnoticed.
Ingestion still counts any text over the limit, as a safety net.

## Query prefixes

Some embedding models expect an instruction in front of queries. For the BGE English v1.5
family that is `Represent this sentence for searching relevant passages: `. The prefix is
chosen when the index is created and stored in it, so query time always uses the right one.

## Environment

- Windows 11, Python 3.13, NVIDIA RTX 5070.
- PyTorch from PyPI is CPU-only on Windows. For the GPU, install a CUDA build first:
  `pip install torch --index-url https://download.pytorch.org/whl/cu132`.

## Testing

- **Unit:** pure functions and value types.
- **Integration:** ingest and retrieval against real SQLite in a temp directory, with fake
  model backends.
- **End to end:** the CLI driven in-process through `main(argv)`.
- **Opt-in:** `pytest -m models` runs the real models.
- The metric implementation is compared with `pytrec_eval` on randomised rankings.
