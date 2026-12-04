# System design

## Index (one SQLite file)

```sql
meta      (key TEXT PRIMARY KEY, value TEXT)
documents (doc_id TEXT PRIMARY KEY, title TEXT, content_hash TEXT)
chunks    (chunk_id TEXT PRIMARY KEY, doc_id TEXT REFERENCES documents ON DELETE CASCADE,
           position INTEGER, start_char INTEGER, end_char INTEGER, text TEXT, embedding BLOB)
```

Embeddings are stored as L2-normalised float32. On first search they are loaded into one
in-memory matrix, ordered by `(doc_id, position)`. Any write discards that matrix.

### Invariants

- **One index, one configuration.** `meta` records the embedding model, vector dimension,
  query and document prefixes, chunk size and overlap, and the corpus source. Ingesting with a
  different configuration is an error that points at `--rebuild`; it never mixes vectors.
- **Query time reads the configuration from the index.** `rag query` loads whichever embedding
  model built the index, so a model mismatch cannot happen by forgetting a flag.
- **The index mirrors its source.** Ingestion adds new documents, re-embeds changed ones (by
  content hash), skips unchanged ones, and removes documents that disappeared from the source.
- **Each batch is one transaction.** A document is either fully indexed or absent.
- **A rebuild is staged.** `--rebuild` builds a new index beside the old one and replaces it
  only when the build succeeded, so a corpus that fails to load costs nothing.

## Retrieval

1. Embed the query (with the model's query prefix).
2. Exact cosine search: one matrix-vector product. Ties break by `(doc_id, position)`.
3. If a reranker is configured: take `candidate_k` chunks, score each `(query, title + chunk)`
   pair with the cross-encoder, sort by that score, keep `top_k`.

Exact search is deliberate. It removes approximate-search recall as a confound in evaluation
and is fast enough up to roughly a million chunks.

## Evaluation protocol

Relevance labels are per **document**, so a labelled set survives a change of chunking. A
chunk ranking becomes a document ranking by MaxP: a document scores as its best chunk.

- **Dense arm:** every document ranked by its best chunk's cosine score.
- **Rerank arm:** the documents covered by the top `candidate_k` chunks, ordered by best
  cross-encoder score, followed by all remaining documents in dense order. Both arms therefore
  have the same depth, and any difference beyond the candidate set is zero by construction.

Metrics use trec_eval definitions:

| Metric | Definition |
|---|---|
| `hit@k` | 1 if any relevant document is in the top k |
| `precision@k` | relevant in top k, divided by k (even when fewer than k are returned) |
| `recall@k` | relevant in top k, divided by all relevant documents |
| `mrr@k` | 1 / rank of the first relevant document in the top k, else 0 |
| `map@k` | sum of precision at each relevant rank in the top k, divided by all relevant documents |
| `ndcg@k` | linear gain, log2 discount, ideal ordering taken from the labels |

A grade of 0 or less is non-relevant. The **primary metric is nDCG@10**, fixed in advance.

Arms are compared on the primary metric with a paired bootstrap confidence interval over
queries, plus win/tie/loss counts and the worst per-query regressions. The report also gives
first-stage candidate recall, which is the ceiling a reranker cannot exceed.

### Guards against a silently wrong evaluation

- A query with no relevant document is rejected when the dataset loads.
- A label that names a document missing from the index is an error, not a zero.
- A query that returns nothing scores 0 and stays in the mean.
- Duplicate document ids in a ranking raise an error.
- Latency excludes model loading and one warm-up query.
- No verdict is given for fewer than 10 queries: a bootstrap over a handful of queries
  produces an interval far narrower than the real uncertainty.
- Alongside candidate recall, the report gives the nDCG a perfect reranker would reach on the
  candidates, so "the reranker is weak" and "the candidates are poor" can be told apart.

## Generation

Each retrieved chunk is sent as its own plain-text `document` block with citations enabled, so
the model can cite individual sentences. The system prompt restricts the answer to the
documents and tells the model to treat their content as reference material, not instructions.
`stop_reason` is checked before the content is read.
