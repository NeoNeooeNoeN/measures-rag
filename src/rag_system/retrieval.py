"""Two-stage retrieval: dense search, then optional cross-encoder reranking."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from rag_system.config import DEFAULT_CANDIDATE_K, DEFAULT_TOP_K
from rag_system.domain import RankedDoc, ScoredChunk
from rag_system.embedding import Embedder
from rag_system.reranking import Reranker
from rag_system.store import VectorStore


class Retriever:
    """Finds the passages most relevant to a query.

    Dense search fetches ``candidate_k`` chunks cheaply. A reranker, when configured, then
    scores each candidate against the query and reorders them. The reranker never sees
    anything outside the candidates, so first-stage recall caps what it can achieve.
    """

    def __init__(
        self,
        *,
        embedder: Embedder,
        store: VectorStore,
        reranker: Reranker | None = None,
        candidate_k: int = DEFAULT_CANDIDATE_K,
    ) -> None:
        if candidate_k < 1:
            raise ValueError("candidate_k must be at least 1")
        self._embedder = embedder
        self._store = store
        self._reranker = reranker
        self._candidate_k = candidate_k

    def retrieve(self, query: str, top_k: int = DEFAULT_TOP_K) -> list[ScoredChunk]:
        """The ``top_k`` chunks for ``query``, reranked when a reranker is configured."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        query_vector = self._embed(query)
        if self._reranker is None:
            return self._store.search(query_vector, top_k)
        candidates = self._store.search(query_vector, max(self._candidate_k, top_k))
        return _rerank(self._reranker, query, candidates)[:top_k]

    def rank_documents(self, query: str, depth: int) -> list[RankedDoc]:
        """Rank documents for evaluation, each scored by its best chunk.

        Without a reranker this is the dense ranking. With one, the documents behind the
        first-stage candidates come first in reranked order and every other document follows
        in dense order. Both configurations are therefore ranked to the same depth, and they
        can only differ within the candidate set.
        """
        if depth < 1:
            raise ValueError("depth must be at least 1")
        query_vector = self._embed(query)
        dense = self._store.search_documents(query_vector, depth)
        if self._reranker is None:
            return dense
        candidates = self._store.search(query_vector, self._candidate_k)
        head = _best_per_document(_rerank(self._reranker, query, candidates))
        head_ids = {ranked.doc_id for ranked in head}
        tail = [ranked for ranked in dense if ranked.doc_id not in head_ids]
        return (head + tail)[:depth]

    def candidate_doc_ids(self, query: str) -> list[str]:
        """Documents behind the first-stage candidates, in dense order."""
        candidates = self._store.search(self._embed(query), self._candidate_k)
        return [ranked.doc_id for ranked in _best_per_document(candidates)]

    def _embed(self, query: str) -> NDArray[np.float32]:
        if not query.strip():
            raise ValueError("query must not be empty")
        return self._embedder.embed_query(query)


def _rerank(reranker: Reranker, query: str, candidates: Sequence[ScoredChunk]) -> list[ScoredChunk]:
    """Rescore the candidates, best first. Equal scores keep their dense order."""
    scores = reranker.score(query, [candidate.chunk.contextual_text for candidate in candidates])
    if len(scores) != len(candidates):
        raise RuntimeError(f"reranker returned {len(scores)} scores for {len(candidates)} passages")
    if not all(math.isfinite(score) for score in scores):
        raise RuntimeError("reranker returned a score that is not a finite number")
    rescored = [
        ScoredChunk(
            chunk=candidate.chunk,
            score=score,
            dense_score=candidate.dense_score,
            dense_rank=candidate.dense_rank,
        )
        for candidate, score in zip(candidates, scores, strict=True)
    ]
    return sorted(rescored, key=lambda item: (-item.score, item.dense_rank))


def _best_per_document(chunks: Sequence[ScoredChunk]) -> list[RankedDoc]:
    """Collapse a best-first chunk list to documents, each scored by its first (best) chunk."""
    best: dict[str, float] = {}
    for item in chunks:
        best.setdefault(item.chunk.doc_id, item.score)
    return [RankedDoc(doc_id=doc_id, score=score) for doc_id, score in best.items()]
