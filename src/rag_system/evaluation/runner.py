"""Run retrieval configurations ("arms") over labelled queries and compare them.

An arm is just a function from query text to a ranked list of document ids, so this module
knows nothing about models or storage.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final, Literal

import numpy as np

from rag_system.evaluation.datasets import EvalQuery
from rag_system.evaluation.metrics import compute_metrics, metric_key, ndcg_at_k
from rag_system.evaluation.stats import (
    BootstrapInterval,
    WinTieLoss,
    paired_bootstrap,
    win_tie_loss,
)

RankFunction = Callable[[str], Sequence[str]]
Clock = Callable[[], float]
Verdict = Literal["better", "worse", "unclear", "too few queries"]

DEFAULT_K_VALUES: Final = (1, 3, 5, 10)
DEFAULT_RESAMPLES: Final = 10_000
DEFAULT_WORST: Final = 5
# Resampling a handful of queries gives an interval far narrower than the real uncertainty
# (with one query it has zero width), so no verdict is given below this many.
MIN_QUERIES_FOR_VERDICT: Final = 10


@dataclass(frozen=True, slots=True)
class QueryResult:
    """One query in one arm."""

    query_id: str
    ranked_doc_ids: tuple[str, ...]
    metrics: Mapping[str, float]
    latency_ms: float


@dataclass(frozen=True, slots=True)
class ArmResult:
    """One retrieval configuration. ``metrics`` holds the mean over all queries."""

    name: str
    metrics: Mapping[str, float]
    queries: tuple[QueryResult, ...]
    latency_ms_mean: float
    latency_ms_p50: float
    latency_ms_p95: float


@dataclass(frozen=True, slots=True)
class Regression:
    """A query on which the candidate arm scored lower than the baseline."""

    query_id: str
    baseline: float
    candidate: float


@dataclass(frozen=True, slots=True)
class Comparison:
    """A candidate arm against the baseline on one metric, paired by query."""

    baseline: str
    candidate: str
    metric: str
    baseline_mean: float
    candidate_mean: float
    interval: BootstrapInterval
    outcomes: WinTieLoss
    worst_regressions: tuple[Regression, ...]

    @property
    def verdict(self) -> Verdict:
        """Whether the confidence interval for the difference excludes zero, and on which side."""
        outcomes = self.outcomes
        if outcomes.wins + outcomes.ties + outcomes.losses < MIN_QUERIES_FOR_VERDICT:
            return "too few queries"
        if self.interval.low > 0:
            return "better"
        if self.interval.high < 0:
            return "worse"
        return "unclear"


@dataclass(frozen=True, slots=True)
class CandidateStats:
    """What first-stage retrieval hands to a reranker, which only reorders it.

    ``recall`` is the mean share of each query's relevant documents found among the
    candidates. ``ceiling`` is the nDCG a perfect reranker would reach by putting those
    candidates in the best possible order. Neither can be exceeded by any reranker.
    """

    recall: float
    mean_documents: float
    ceiling: float


@dataclass(frozen=True, slots=True)
class EvalRun:
    """A complete evaluation. The first arm is the baseline every other arm is compared with."""

    arms: tuple[ArmResult, ...]
    comparisons: tuple[Comparison, ...]
    candidates: CandidateStats | None
    k_values: tuple[int, ...]
    primary_metric: str


def primary_metric(k_values: Sequence[int]) -> str:
    """The metric that decides a comparison: nDCG at the largest cutoff."""
    return metric_key("ndcg", max(k_values))


def run_evaluation(
    arms: Mapping[str, RankFunction],
    queries: Sequence[EvalQuery],
    *,
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    candidate_docs: RankFunction | None = None,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    clock: Clock = time.perf_counter,
) -> EvalRun:
    """Evaluate every arm, then compare each later arm with the first on the primary metric."""
    if not arms:
        raise ValueError("evaluation needs at least one arm")
    metric = primary_metric(k_values)
    results = tuple(
        evaluate_arm(name, rank, queries, k_values, clock=clock) for name, rank in arms.items()
    )
    comparisons = tuple(
        compare_arms(results[0], other, metric, n_resamples=n_resamples, seed=seed)
        for other in results[1:]
    )
    candidates = (
        None
        if candidate_docs is None
        else measure_candidates(candidate_docs, queries, max(k_values))
    )
    return EvalRun(
        arms=results,
        comparisons=comparisons,
        candidates=candidates,
        k_values=tuple(k_values),
        primary_metric=metric,
    )


def evaluate_arm(
    name: str,
    rank: RankFunction,
    queries: Sequence[EvalQuery],
    k_values: Sequence[int] = DEFAULT_K_VALUES,
    *,
    clock: Clock = time.perf_counter,
) -> ArmResult:
    """Score one arm on every query. A query that returns nothing scores 0 and still counts."""
    if not queries:
        raise ValueError("evaluation needs at least one query")
    # One untimed call first, so one-off start-up cost does not land in the first latency.
    rank(queries[0].text)
    results = tuple(_run_query(query, rank, k_values, clock) for query in queries)
    latencies = np.array([result.latency_ms for result in results], dtype=np.float64)
    means = {
        key: float(np.mean([result.metrics[key] for result in results]))
        for key in results[0].metrics
    }
    return ArmResult(
        name=name,
        metrics=MappingProxyType(means),
        queries=results,
        latency_ms_mean=float(latencies.mean()),
        latency_ms_p50=float(np.percentile(latencies, 50)),
        latency_ms_p95=float(np.percentile(latencies, 95)),
    )


def compare_arms(
    baseline: ArmResult,
    candidate: ArmResult,
    metric: str,
    *,
    n_resamples: int = DEFAULT_RESAMPLES,
    seed: int = 0,
    worst: int = DEFAULT_WORST,
) -> Comparison:
    """Compare two arms query by query, with a bootstrap interval on the mean difference."""
    if [query.query_id for query in baseline.queries] != [
        query.query_id for query in candidate.queries
    ]:
        raise ValueError("arms can only be compared over the same queries in the same order")
    if metric not in baseline.metrics or metric not in candidate.metrics:
        raise ValueError(f"metric {metric!r} was not computed for both arms")
    before = [query.metrics[metric] for query in baseline.queries]
    after = [query.metrics[metric] for query in candidate.queries]
    regressions = sorted(
        (
            Regression(query_id=query.query_id, baseline=old, candidate=new)
            for query, old, new in zip(baseline.queries, before, after, strict=True)
            if new < old
        ),
        key=lambda regression: (regression.candidate - regression.baseline, regression.query_id),
    )
    return Comparison(
        baseline=baseline.name,
        candidate=candidate.name,
        metric=metric,
        baseline_mean=baseline.metrics[metric],
        candidate_mean=candidate.metrics[metric],
        interval=paired_bootstrap(before, after, n_resamples=n_resamples, seed=seed),
        outcomes=win_tie_loss(before, after),
        worst_regressions=tuple(regressions[:worst]),
    )


def measure_candidates(
    candidate_docs: RankFunction, queries: Sequence[EvalQuery], k: int = max(DEFAULT_K_VALUES)
) -> CandidateStats:
    """Measure how much of what is relevant survives first-stage retrieval."""
    recalls: list[float] = []
    sizes: list[int] = []
    ceilings: list[float] = []
    for query in queries:
        candidates = list(dict.fromkeys(candidate_docs(query.text)))
        relevant = {doc_id for doc_id, grade in query.relevant.items() if grade > 0}
        if not relevant:
            raise ValueError(f"query {query.query_id!r} has no relevant document")
        recalls.append(len(relevant.intersection(candidates)) / len(relevant))
        sizes.append(len(candidates))
        ceilings.append(ndcg_at_k(_best_order(candidates, query.relevant), query.relevant, k))
    return CandidateStats(
        recall=float(np.mean(recalls)),
        mean_documents=float(np.mean(sizes)),
        ceiling=float(np.mean(ceilings)),
    )


def _best_order(candidates: Sequence[str], grades: Mapping[str, int]) -> list[str]:
    """The candidates as a perfect reranker would order them: highest grade first."""
    return sorted(candidates, key=lambda doc_id: -grades.get(doc_id, 0))


def _run_query(
    query: EvalQuery, rank: RankFunction, k_values: Sequence[int], clock: Clock
) -> QueryResult:
    started = clock()
    ranked = tuple(rank(query.text))
    latency_ms = (clock() - started) * 1000.0
    return QueryResult(
        query_id=query.query_id,
        ranked_doc_ids=ranked,
        metrics=MappingProxyType(compute_metrics(ranked, query.relevant, k_values)),
        latency_ms=latency_ms,
    )
