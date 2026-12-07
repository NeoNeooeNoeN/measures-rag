"""Retrieval metrics with trec_eval semantics.

``ranked`` is a list of document ids, best first, and only its first ``k`` entries count.
``qrels`` maps document id to a relevance grade; a grade of zero or less is non-relevant and a
document missing from ``qrels`` is non-relevant. All functions are pure.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Final

Qrels = Mapping[str, int]

METRIC_NAMES: Final = ("hit", "precision", "recall", "mrr", "map", "ndcg")


def metric_key(name: str, k: int) -> str:
    """Return the result key for a metric at a cutoff, e.g. ``ndcg@10``."""
    return f"{name}@{k}"


def _validate(ranked: Sequence[str], qrels: Qrels, k: int) -> int:
    """Check the inputs and return R, the number of relevant documents in ``qrels``."""
    if k < 1:
        raise ValueError(f"k must be >= 1, got {k}")
    seen: set[str] = set()
    for doc_id in ranked:
        if doc_id in seen:
            raise ValueError(f"duplicate document id {doc_id!r} in ranking")
        seen.add(doc_id)
    relevant_total = sum(1 for grade in qrels.values() if grade > 0)
    if relevant_total == 0:
        raise ValueError("qrels contain no relevant document (grade > 0); metrics are undefined")
    return relevant_total


def _grades(ranked: Sequence[str], qrels: Qrels, k: int) -> list[int]:
    """Positive grades (zero for non-relevant) of the first ``k`` ranked documents."""
    return [max(qrels.get(doc_id, 0), 0) for doc_id in ranked[:k]]


def hit_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """1.0 if any relevant document is in the top ``k``, else 0.0."""
    _validate(ranked, qrels, k)
    return 1.0 if any(grade > 0 for grade in _grades(ranked, qrels, k)) else 0.0


def precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """Relevant documents in the top ``k`` divided by ``k``."""
    _validate(ranked, qrels, k)
    return sum(1 for grade in _grades(ranked, qrels, k) if grade > 0) / k


def recall_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """Relevant documents in the top ``k`` divided by all relevant documents."""
    relevant_total = _validate(ranked, qrels, k)
    return sum(1 for grade in _grades(ranked, qrels, k) if grade > 0) / relevant_total


def reciprocal_rank_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """1 / rank of the first relevant document within the top ``k``, else 0.0."""
    _validate(ranked, qrels, k)
    for rank, grade in enumerate(_grades(ranked, qrels, k), start=1):
        if grade > 0:
            return 1.0 / rank
    return 0.0


def average_precision_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """Sum of precision at each relevant rank within ``k``, divided by all relevant documents."""
    relevant_total = _validate(ranked, qrels, k)
    found = 0
    precision_sum = 0.0
    for rank, grade in enumerate(_grades(ranked, qrels, k), start=1):
        if grade > 0:
            found += 1
            precision_sum += found / rank
    return precision_sum / relevant_total


def ndcg_at_k(ranked: Sequence[str], qrels: Qrels, k: int) -> float:
    """Normalised DCG with linear gain and a ``log2(rank + 1)`` discount."""
    _validate(ranked, qrels, k)
    dcg = sum(
        grade / math.log2(rank + 1) for rank, grade in enumerate(_grades(ranked, qrels, k), start=1)
    )
    ideal_grades = sorted((grade for grade in qrels.values() if grade > 0), reverse=True)[:k]
    ideal = sum(grade / math.log2(rank + 1) for rank, grade in enumerate(ideal_grades, start=1))
    return dcg / ideal


def compute_metrics(
    ranked: Sequence[str], qrels: Qrels, k_values: Sequence[int]
) -> dict[str, float]:
    """Score one ranking at every cutoff; keys follow ``k_values`` then ``METRIC_NAMES`` order."""
    if not k_values:
        raise ValueError("k_values must not be empty")
    if len(set(k_values)) != len(k_values):
        raise ValueError(f"duplicate k in k_values: {list(k_values)}")
    functions = {
        "hit": hit_at_k,
        "precision": precision_at_k,
        "recall": recall_at_k,
        "mrr": reciprocal_rank_at_k,
        "map": average_precision_at_k,
        "ndcg": ndcg_at_k,
    }
    return {
        metric_key(name, k): functions[name](ranked, qrels, k)
        for k in k_values
        for name in METRIC_NAMES
    }
