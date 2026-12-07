"""Retrieval metrics: one hand-computed golden test per trec_eval rule, and validation."""

from __future__ import annotations

import math

import pytest

from rag_system.evaluation.metrics import (
    METRIC_NAMES,
    average_precision_at_k,
    compute_metrics,
    hit_at_k,
    metric_key,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

QRELS = {"a": 1, "b": 0, "c": 2, "d": 1}  # R = 3
RANKED = ["x", "c", "b", "a", "d"]  # relevant at ranks 2, 4, 5

SINGLE_FUNCTIONS = [
    hit_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
    average_precision_at_k,
    ndcg_at_k,
]


class TestMetricKey:
    def test_joins_name_and_cutoff(self) -> None:
        assert metric_key("ndcg", 10) == "ndcg@10"


class TestHit:
    def test_is_zero_when_no_relevant_document_is_in_the_top_k(self) -> None:
        assert hit_at_k(RANKED, QRELS, 1) == 0.0

    def test_is_one_when_a_relevant_document_is_in_the_top_k(self) -> None:
        assert hit_at_k(RANKED, QRELS, 2) == 1.0

    def test_ignores_relevant_documents_below_the_cutoff(self) -> None:
        assert hit_at_k(["x", "y", "a"], QRELS, 2) == 0.0


class TestPrecision:
    def test_divides_relevant_in_top_k_by_k(self) -> None:
        assert precision_at_k(RANKED, QRELS, 4) == pytest.approx(0.5)

    def test_divides_by_k_even_when_fewer_documents_were_returned(self) -> None:
        assert precision_at_k(RANKED, QRELS, 10) == pytest.approx(0.3)

    def test_matches_the_pytrec_eval_reference_point(self) -> None:
        qrels = {"d1": 1, "d2": 0, "d3": 2}
        assert precision_at_k(["d2", "d3", "d9"], qrels, 3) == pytest.approx(1 / 3)


class TestRecall:
    def test_divides_by_all_relevant_documents_not_by_min_of_k_and_r(self) -> None:
        assert recall_at_k(["c", "x"], QRELS, 1) == pytest.approx(1 / 3)

    def test_reaches_one_when_every_relevant_document_is_retrieved(self) -> None:
        assert recall_at_k(RANKED, QRELS, 10) == pytest.approx(1.0)

    def test_matches_the_pytrec_eval_reference_point(self) -> None:
        qrels = {"d1": 1, "d2": 0, "d3": 2}
        assert recall_at_k(["d2", "d3", "d9"], qrels, 3) == pytest.approx(0.5)


class TestReciprocalRank:
    def test_is_one_over_the_rank_of_the_first_relevant_document(self) -> None:
        assert reciprocal_rank_at_k(RANKED, QRELS, 5) == pytest.approx(0.5)

    def test_is_zero_when_the_first_relevant_document_is_beyond_k(self) -> None:
        assert reciprocal_rank_at_k(["x", "y", "a"], QRELS, 2) == 0.0

    def test_counts_a_relevant_document_exactly_at_rank_k(self) -> None:
        assert reciprocal_rank_at_k(["x", "y", "a"], QRELS, 3) == pytest.approx(1 / 3)


class TestAveragePrecision:
    def test_sums_precision_at_each_relevant_rank_and_divides_by_r(self) -> None:
        # (1/2 + 2/4 + 3/5) / 3
        assert average_precision_at_k(RANKED, QRELS, 5) == pytest.approx(1.6 / 3)

    def test_only_counts_relevant_ranks_within_k(self) -> None:
        # (1/2 + 2/4) / 3
        assert average_precision_at_k(RANKED, QRELS, 4) == pytest.approx(1.0 / 3)

    def test_matches_the_pytrec_eval_reference_point(self) -> None:
        qrels = {"d1": 1, "d2": 0, "d3": 2}
        assert average_precision_at_k(["d2", "d3", "d9"], qrels, 3) == pytest.approx(0.25)


class TestNdcg:
    def test_uses_linear_gain_and_log2_rank_plus_one_discount(self) -> None:
        dcg = 2 / math.log2(3) + 1 / math.log2(5) + 1 / math.log2(6)
        ideal = 2 / math.log2(2) + 1 / math.log2(3) + 1 / math.log2(4)
        assert ndcg_at_k(RANKED, QRELS, 5) == pytest.approx(dcg / ideal)

    def test_cuts_the_ideal_ranking_at_k(self) -> None:
        dcg = 2 / math.log2(3)
        ideal = 2 / math.log2(2) + 1 / math.log2(3)
        assert ndcg_at_k(RANKED, QRELS, 2) == pytest.approx(dcg / ideal)

    def test_is_one_for_the_ideal_ordering(self) -> None:
        assert ndcg_at_k(["c", "a", "d", "b"], QRELS, 3) == pytest.approx(1.0)

    def test_matches_the_pytrec_eval_reference_point(self) -> None:
        qrels = {"d1": 1, "d2": 0, "d3": 2}
        assert ndcg_at_k(["d2", "d3", "d9"], qrels, 3) == pytest.approx(0.4796249331362629)

    def test_reference_point_reciprocal_rank(self) -> None:
        qrels = {"d1": 1, "d2": 0, "d3": 2}
        assert reciprocal_rank_at_k(["d2", "d3", "d9"], qrels, 3) == pytest.approx(0.5)


class TestRelevanceGrades:
    def test_negative_grades_are_non_relevant_for_every_metric(self) -> None:
        with_negative = {"a": 1, "b": -2}
        without = {"a": 1}
        ranked = ["b", "a", "z"]
        for function in SINGLE_FUNCTIONS:
            assert function(ranked, with_negative, 3) == pytest.approx(function(ranked, without, 3))

    def test_negative_grade_does_not_count_as_a_hit(self) -> None:
        assert hit_at_k(["b"], {"a": 1, "b": -2}, 1) == 0.0

    def test_documents_missing_from_qrels_are_non_relevant(self) -> None:
        assert precision_at_k(["unknown", "a"], {"a": 1}, 2) == pytest.approx(0.5)

    def test_graded_relevance_changes_ndcg_but_not_binary_metrics(self) -> None:
        low = ndcg_at_k(["a", "c"], {"a": 1, "c": 3}, 2)
        high = ndcg_at_k(["c", "a"], {"a": 1, "c": 3}, 2)
        assert low < high == pytest.approx(1.0)
        assert precision_at_k(["a", "c"], {"a": 1, "c": 3}, 2) == 1.0


class TestEmptyRanking:
    @pytest.mark.parametrize("function", SINGLE_FUNCTIONS)
    def test_scores_zero(self, function: object) -> None:
        assert function([], QRELS, 5) == 0.0  # type: ignore[operator]


class TestValidation:
    @pytest.mark.parametrize("function", SINGLE_FUNCTIONS)
    @pytest.mark.parametrize("k", [0, -1])
    def test_rejects_k_below_one(self, function: object, k: int) -> None:
        with pytest.raises(ValueError, match="k must be >= 1"):
            function(RANKED, QRELS, k)  # type: ignore[operator]

    @pytest.mark.parametrize("function", SINGLE_FUNCTIONS)
    def test_rejects_a_duplicated_document_id(self, function: object) -> None:
        with pytest.raises(ValueError, match="duplicate document id 'a'"):
            function(["a", "b", "a"], QRELS, 3)  # type: ignore[operator]

    @pytest.mark.parametrize("function", SINGLE_FUNCTIONS)
    @pytest.mark.parametrize("qrels", [{}, {"a": 0, "b": -1}])
    def test_rejects_qrels_without_a_relevant_document(
        self, function: object, qrels: dict[str, int]
    ) -> None:
        with pytest.raises(ValueError, match="no relevant document"):
            function(RANKED, qrels, 3)  # type: ignore[operator]

    def test_does_not_mutate_its_arguments(self) -> None:
        ranked = list(RANKED)
        qrels = dict(QRELS)
        compute_metrics(ranked, qrels, [1, 5])
        assert ranked == RANKED
        assert qrels == QRELS


class TestComputeMetrics:
    def test_returns_keys_by_k_in_given_order_then_metric_names_order(self) -> None:
        result = compute_metrics(RANKED, QRELS, [5, 1])
        expected = [f"{name}@{k}" for k in (5, 1) for name in METRIC_NAMES]
        assert list(result) == expected

    def test_values_match_the_single_metric_functions(self) -> None:
        result = compute_metrics(RANKED, QRELS, [4])
        assert result["precision@4"] == precision_at_k(RANKED, QRELS, 4)
        assert result["map@4"] == average_precision_at_k(RANKED, QRELS, 4)
        assert result["ndcg@4"] == ndcg_at_k(RANKED, QRELS, 4)
        assert result["mrr@4"] == reciprocal_rank_at_k(RANKED, QRELS, 4)
        assert result["hit@4"] == hit_at_k(RANKED, QRELS, 4)
        assert result["recall@4"] == recall_at_k(RANKED, QRELS, 4)

    def test_rejects_empty_k_values(self) -> None:
        with pytest.raises(ValueError, match="k_values must not be empty"):
            compute_metrics(RANKED, QRELS, [])

    def test_rejects_duplicate_k_values(self) -> None:
        with pytest.raises(ValueError, match="duplicate k"):
            compute_metrics(RANKED, QRELS, [3, 5, 3])

    def test_rejects_invalid_k_values(self) -> None:
        with pytest.raises(ValueError, match="k must be >= 1"):
            compute_metrics(RANKED, QRELS, [0])
