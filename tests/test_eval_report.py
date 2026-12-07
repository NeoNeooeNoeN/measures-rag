"""Rendering an evaluation run as text and as JSON."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from rag_system.evaluation.datasets import EvalQuery
from rag_system.evaluation.report import format_report, report_payload, write_report
from rag_system.evaluation.runner import EvalRun, run_evaluation

FEW = (
    EvalQuery(query_id="q1", text="first", relevant={"a": 1}),
    EvalQuery(query_id="q2", text="second", relevant={"b": 1}),
    EvalQuery(query_id="q3", text="third", relevant={"c": 1}),
)
# Twelve queries: enough for a verdict. Four copies of the three above, with distinct ids.
QUERIES = tuple(
    EvalQuery(query_id=f"{query.query_id}-{copy}", text=query.text, relevant=query.relevant)
    for copy in range(4)
    for query in FEW
)
PERFECT = {"first": ["a", "x"], "second": ["b", "x"], "third": ["c", "x"]}
USELESS = {"first": ["x", "y"], "second": ["x", "y"], "third": ["x", "y"]}
PARTIAL = {"first": ["a", "x"], "second": ["x", "b"], "third": ["x", "y"]}


def ranker(rankings: Mapping[str, Sequence[str]]) -> Callable[[str], Sequence[str]]:
    return lambda text: rankings[text]


def make_run(
    candidate: Mapping[str, Sequence[str]] = PERFECT,
    *,
    baseline: Mapping[str, Sequence[str]] = PARTIAL,
    with_candidates: bool = True,
    queries: Sequence[EvalQuery] = QUERIES,
) -> EvalRun:
    return run_evaluation(
        {"dense": ranker(baseline), "dense + rerank": ranker(candidate)},
        queries,
        candidate_docs=ranker(PERFECT) if with_candidates else None,
        n_resamples=200,
    )


class TestFormatReport:
    def test_names_the_arms_the_query_count_and_the_primary_metric(self) -> None:
        text = format_report(make_run())

        assert "12 queries" in text
        assert "ndcg@10" in text
        assert "dense + rerank" in text
        assert text.count("\ndense") >= 2

    def test_shows_each_arms_primary_score(self) -> None:
        run = make_run()

        text = format_report(run)

        for arm in run.arms:
            assert f"{arm.metrics['ndcg@10']:.4f}" in text

    def test_states_the_difference_its_interval_and_the_verdict(self) -> None:
        run = make_run()
        comparison = run.comparisons[0]

        text = format_report(run)

        assert f"{comparison.interval.mean_delta:+.4f}" in text
        assert "95% CI" in text
        assert "better (the interval excludes zero)" in text
        assert "8 better, 4 unchanged, 0 worse" in text

    def test_equal_arms_show_no_clear_difference(self) -> None:
        text = format_report(make_run(PARTIAL))

        assert "no clear difference" in text
        assert "0 better, 12 unchanged, 0 worse" in text

    def test_a_handful_of_queries_is_not_enough_for_a_verdict(self) -> None:
        text = format_report(make_run(baseline=USELESS, queries=FEW))

        assert "3 better, 0 unchanged, 0 worse" in text
        assert "too few queries" in text
        assert "excludes zero" not in text

    def test_lists_the_queries_that_got_worse(self) -> None:
        text = format_report(make_run(USELESS))

        assert "worse (the interval excludes zero)" in text
        assert "q1-0" in text
        assert "q2-0" in text

    def test_explains_what_the_candidates_allow_when_they_were_measured(self) -> None:
        measured = format_report(make_run())

        assert "First-stage candidates hold 100.0%" in measured
        assert "perfect reranker" in measured
        assert "candidate" not in format_report(make_run(with_candidates=False)).lower()

    def test_says_what_the_latency_covers(self) -> None:
        assert "model loading" in format_report(make_run())

    def test_a_single_arm_has_no_comparison_section(self) -> None:
        run = run_evaluation({"dense": ranker(PARTIAL)}, QUERIES, n_resamples=200)

        assert "95% CI" not in format_report(run)


class TestReportPayload:
    def test_is_json_serialisable_and_keeps_every_ranking(self) -> None:
        payload = report_payload(make_run(), {"embedding_model": "fake/model"})

        restored = json.loads(json.dumps(payload))

        assert restored["manifest"] == {"embedding_model": "fake/model"}
        assert restored["primary_metric"] == "ndcg@10"
        assert restored["k_values"] == [1, 3, 5, 10]
        assert [arm["name"] for arm in restored["arms"]] == ["dense", "dense + rerank"]
        second_query = restored["arms"][0]["queries"][1]
        assert second_query["query_id"] == "q2-0"
        assert second_query["ranked_doc_ids"] == ["x", "b"]
        assert "ndcg@10" in second_query["metrics"]
        assert set(restored["arms"][0]["latency_ms"]) == {"mean", "p50", "p95"}

    def test_includes_the_comparison_and_candidate_statistics(self) -> None:
        payload = report_payload(make_run(), {})

        comparison = payload["comparisons"][0]  # type: ignore[index]
        assert comparison["baseline"] == "dense"
        assert comparison["verdict"] == "better"
        assert comparison["ci_low"] <= comparison["delta"] <= comparison["ci_high"]
        assert (comparison["wins"], comparison["ties"], comparison["losses"]) == (8, 4, 0)
        assert payload["candidates"] == {"recall": 1.0, "mean_documents": 2.0, "ceiling": 1.0}

    def test_candidate_statistics_are_null_when_not_measured(self) -> None:
        assert report_payload(make_run(with_candidates=False), {})["candidates"] is None


class TestWriteReport:
    def test_writes_utf8_json_and_creates_the_directory(self, tmp_path: Path) -> None:
        path = tmp_path / "reports" / "run.json"
        payload = report_payload(make_run(), {"note": "Grüße"})

        write_report(path, payload)

        restored = json.loads(path.read_text(encoding="utf-8"))
        assert restored["manifest"]["note"] == "Grüße"
        assert "Grüße" in path.read_text(encoding="utf-8")
