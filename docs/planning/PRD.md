# PRD: local RAG system

## Problem

Answering questions over a private document set needs three parts that are usually bolted
together ad hoc: a retriever, a way to know whether the retriever is any good, and an answer
step that stays grounded in what was retrieved. Without measurement, changes such as adding a
reranker get adopted on faith.

## User

A developer running the system on their own machine against their own documents.

## Goals

1. Ingest a folder of Markdown/text files, or a JSONL corpus, into a persistent vector index.
2. Retrieve passages by embedding similarity, and optionally reorder them with a cross-encoder
   reranker.
3. Measure retrieval quality on labelled queries and report whether reranking helps, with a
   confidence interval rather than a bare number.
4. Generate an answer grounded in the retrieved passages, with citations back to them.

## Non-goals for v0.1

- Lexical or hybrid search (BM25), query rewriting, multi-hop retrieval.
- Approximate nearest-neighbour indexes, or running as a server.
- PDF and Office parsing.
- Evaluating answer quality. Only retrieval is evaluated.

## Success criteria

- `rag ingest`, `rag query`, `rag ask` and `rag eval` work end to end from a clean checkout.
- Metric values agree with trec_eval (checked against `pytrec_eval`).
- Dense-only nDCG@10 on BEIR SciFact lands within about one point of the published score for
  the default embedding model. A larger gap means the pipeline is wrong.
- The test suite runs offline in seconds, with coverage of at least 80%.
