"""Running evaluation arms over labelled queries and comparing them."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence

import pytest

from rag_system.evaluation.datasets import EvalQuery
from rag_system.evaluation.runner import (
    compare_arms,
    evaluate_arm,
    measure_candidates,
    primary_metric,
    run_evaluation,
)

QUERIES = (
    EvalQuery(query_id="q1", text="first", relevant={"a": 1}),
    EvalQuery(query_id="q2", text="second", relevant={"b": 1}),
    EvalQuery(query_id="q3", text="third", relevant={"c": 2, "d": 1}),
)
PERFECT = {"first": ["a", "x"], "second": ["b", "x"], "third": ["c", "d", "x"]}
USELESS = {"first": ["x", "y"], "second": ["x", "y"], "third": ["x", "y"]}
MIXED = {"first": ["a"], "second": ["x", "b"], "third": ["x", "y"]}


def ranker(rankings: Mapping[str, Sequence[str]]) -> Callable[[str], Sequence[str]]:
    return lambda text: rankings[text]


class TickingClock:
    """Returns 0, step, 2 * step, ... seconds on successive calls."""

    def __init__(self, step: float) -> None:
        self._step = step
        self._calls = 0

    def __call__(self) -> float:
        value = self._calls * self._step
        self._calls += 1
        return value


class TestEvaluateArm:
    def test_a_perfect_ranking_scores_one(self) -> None:
        arm = evaluate_arm("perfect", ranker(PERFECT), QUERIES, k_values=(1, 10))

        assert arm.name == "perfect"
        assert arm.metrics["ndcg@10"] == pytest.approx(1.0)
        assert arm.metrics["recall@10"] == pytest.approx(1.0)
        assert arm.metrics["mrr@10"] == pytest.approx(1.0)
        assert arm.metrics["hit@1"] == pytest.approx(1.0)

    def test_a_ranking_without_relevant_documents_scores_zero(self) -> None:
        arm = evaluate_arm("useless", ranker(USELESS), QUERIES, k_values=(10,))

        assert set(arm.metrics.values()) == {0.0}

    def test_metrics_are_averaged_over_the_queries(self) -> None:
        arm = evaluate_arm("mixed", ranker(MIXED), QUERIES, k_values=(10,))

        assert arm.metrics["hit@10"] == pytest.approx(2 / 3)
        assert arm.metrics["mrr@10"] == pytest.approx((1.0 + 0.5 + 0.0) / 3)

    def test_keeps_each_querys_ranking_and_scores(self) -> None:
        arm = evaluate_arm("mixed", ranker(MIXED), QUERIES, k_values=(10,))

        second = arm.queries[1]
        assert second.query_id == "q2"
        assert second.ranked_doc_ids == ("x", "b")
        assert second.metrics["mrr@10"] == pytest.approx(0.5)

    def test_a_query_with_no_results_scores_zero_and_stays_in_the_mean(self) -> None:
        rankings = {**PERFECT, "second": []}

        arm = evaluate_arm("gap", ranker(rankings), QUERIES, k_values=(10,))

        assert len(arm.queries) == 3
        assert arm.queries[1].metrics["ndcg@10"] == 0.0
        assert arm.metrics["ndcg@10"] == pytest.approx(2 / 3)

    def test_one_untimed_warm_up_call_precedes_the_timed_ones(self) -> None:
        calls: list[str] = []

        def rank(text: str) -> Sequence[str]:
            calls.append(text)
            return PERFECT[text]

        evaluate_arm("perfect", rank, QUERIES, k_values=(10,))

        assert calls == ["first", "first", "second", "third"]

    def test_latency_is_measured_per_query(self) -> None:
        # The clock is read once before and once after every timed call: 250 ms apart.
        arm = evaluate_arm(
            "perfect", ranker(PERFECT), QUERIES, k_values=(10,), clock=TickingClock(0.25)
        )

        assert [query.latency_ms for query in arm.queries] == pytest.approx([250.0] * 3)
        assert arm.latency_ms_mean == pytest.approx(250.0)
        assert arm.latency_ms_p50 == pytest.approx(250.0)
        assert arm.latency_ms_p95 == pytest.approx(250.0)

    def test_a_ranking_that_repeats_a_document_is_an_error(self) -> None:
        rankings = {**PERFECT, "second": ["b", "b"]}

        with pytest.raises(ValueError, match="duplicate"):
            evaluate_arm("broken", ranker(rankings), QUERIES, k_values=(10,))

    def test_needs_at_least_one_query(self) -> None:
        with pytest.raises(ValueError, match="at least one query"):
            evaluate_arm("empty", ranker(PERFECT), (), k_values=(10,))


class TestCompareArms:
    def test_reports_both_means_and_an_interval_around_the_difference(self) -> None:
        baseline = evaluate_arm("baseline", ranker(MIXED), QUERIES, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(PERFECT), QUERIES, k_values=(10,))

        comparison = compare_arms(baseline, candidate, "ndcg@10", n_resamples=500)

        assert (comparison.baseline, comparison.candidate) == ("baseline", "candidate")
        assert comparison.metric == "ndcg@10"
        assert comparison.baseline_mean == pytest.approx(baseline.metrics["ndcg@10"])
        assert comparison.candidate_mean == pytest.approx(1.0)
        assert comparison.interval.mean_delta == pytest.approx(
            comparison.candidate_mean - comparison.baseline_mean
        )
        assert comparison.interval.low <= comparison.interval.mean_delta
        assert comparison.interval.mean_delta <= comparison.interval.high

    def test_counts_queries_won_tied_and_lost(self) -> None:
        baseline = evaluate_arm("baseline", ranker(MIXED), QUERIES, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(PERFECT), QUERIES, k_values=(10,))

        forward = compare_arms(baseline, candidate, "ndcg@10", n_resamples=200)
        backward = compare_arms(candidate, baseline, "ndcg@10", n_resamples=200)

        assert (forward.outcomes.wins, forward.outcomes.ties, forward.outcomes.losses) == (2, 1, 0)
        assert (backward.outcomes.wins, backward.outcomes.losses) == (0, 2)

    def test_lists_the_largest_regressions_first(self) -> None:
        baseline = evaluate_arm("baseline", ranker(PERFECT), QUERIES, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(MIXED), QUERIES, k_values=(10,))

        comparison = compare_arms(baseline, candidate, "ndcg@10", n_resamples=200)

        assert [regression.query_id for regression in comparison.worst_regressions] == ["q3", "q2"]
        worst = comparison.worst_regressions[0]
        assert (worst.baseline, worst.candidate) == (pytest.approx(1.0), 0.0)

    def test_limits_how_many_regressions_are_listed(self) -> None:
        baseline = evaluate_arm("baseline", ranker(PERFECT), QUERIES, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(USELESS), QUERIES, k_values=(10,))

        comparison = compare_arms(baseline, candidate, "ndcg@10", n_resamples=200, worst=1)

        assert len(comparison.worst_regressions) == 1

    @pytest.mark.parametrize(
        ("baseline_rankings", "candidate_rankings", "verdict"),
        [(USELESS, PERFECT, "better"), (PERFECT, USELESS, "worse"), (PERFECT, PERFECT, "unclear")],
    )
    def test_the_verdict_follows_the_interval(
        self,
        baseline_rankings: Mapping[str, Sequence[str]],
        candidate_rankings: Mapping[str, Sequence[str]],
        verdict: str,
    ) -> None:
        # Twelve queries: a verdict is only given for ten or more.
        many = tuple(
            EvalQuery(query_id=f"{query.query_id}-{copy}", text=query.text, relevant=query.relevant)
            for copy in range(4)
            for query in QUERIES
        )
        baseline = evaluate_arm("baseline", ranker(baseline_rankings), many, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(candidate_rankings), many, k_values=(10,))

        assert compare_arms(baseline, candidate, "ndcg@10", n_resamples=200).verdict == verdict

    def test_the_same_seed_gives_the_same_interval(self) -> None:
        baseline = evaluate_arm("baseline", ranker(MIXED), QUERIES, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(PERFECT), QUERIES, k_values=(10,))

        first = compare_arms(baseline, candidate, "ndcg@10", n_resamples=300, seed=5)
        second = compare_arms(baseline, candidate, "ndcg@10", n_resamples=300, seed=5)

        assert first.interval == second.interval

    def test_arms_run_over_different_queries_cannot_be_compared(self) -> None:
        baseline = evaluate_arm("baseline", ranker(PERFECT), QUERIES, k_values=(10,))
        candidate = evaluate_arm("candidate", ranker(PERFECT), QUERIES[:2], k_values=(10,))

        with pytest.raises(ValueError, match="same queries"):
            compare_arms(baseline, candidate, "ndcg@10")

    def test_an_unknown_metric_is_an_error(self) -> None:
        arm = evaluate_arm("arm", ranker(PERFECT), QUERIES, k_values=(10,))

        with pytest.raises(ValueError, match="ndcg@99"):
            compare_arms(arm, arm, "ndcg@99")


class TestMeasureCandidates:
    def test_recall_is_the_share_of_relevant_documents_among_the_candidates(self) -> None:
        candidates = {"first": ["a", "x"], "second": ["x", "y"], "third": ["c", "x", "y"]}

        stats = measure_candidates(ranker(candidates), QUERIES)

        assert stats.recall == pytest.approx((1.0 + 0.0 + 0.5) / 3)
        assert stats.mean_documents == pytest.approx(7 / 3)

    def test_documents_judged_non_relevant_do_not_count(self) -> None:
        queries = [EvalQuery(query_id="q", text="first", relevant={"a": 1, "x": 0})]

        stats = measure_candidates(ranker({"first": ["x"]}), queries)

        assert stats.recall == 0.0


class TestRunEvaluation:
    def test_every_later_arm_is_compared_with_the_first(self) -> None:
        arms = {"dense": ranker(MIXED), "rerank-a": ranker(PERFECT), "rerank-b": ranker(USELESS)}

        run = run_evaluation(arms, QUERIES, n_resamples=200)

        assert [arm.name for arm in run.arms] == ["dense", "rerank-a", "rerank-b"]
        assert [(c.baseline, c.candidate) for c in run.comparisons] == [
            ("dense", "rerank-a"),
            ("dense", "rerank-b"),
        ]
        assert run.candidates is None
        assert run.primary_metric == "ndcg@10"
        assert run.k_values == (1, 3, 5, 10)

    def test_candidate_statistics_are_included_when_a_source_is_given(self) -> None:
        run = run_evaluation(
            {"dense": ranker(PERFECT)}, QUERIES, candidate_docs=ranker(PERFECT), n_resamples=200
        )

        assert run.candidates is not None
        assert run.candidates.recall == pytest.approx(1.0)
        assert run.comparisons == ()

    def test_needs_at_least_one_arm(self) -> None:
        with pytest.raises(ValueError, match="at least one arm"):
            run_evaluation({}, QUERIES)


class TestPrimaryMetric:
    def test_is_ndcg_at_the_largest_cutoff(self) -> None:
        assert primary_metric((1, 3, 5, 10)) == "ndcg@10"
        assert primary_metric((20, 5)) == "ndcg@20"
