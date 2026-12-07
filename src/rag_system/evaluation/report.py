"""Render an evaluation run as a text summary and as a JSON document."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Final

from rag_system.evaluation.metrics import metric_key
from rag_system.evaluation.runner import (
    MIN_QUERIES_FOR_VERDICT,
    ArmResult,
    Comparison,
    EvalRun,
)

_VERDICTS: Final = {
    "better": "better (the interval excludes zero)",
    "worse": "worse (the interval excludes zero)",
    "unclear": "no clear difference (the interval includes zero)",
    "too few queries": f"too few queries to judge (fewer than {MIN_QUERIES_FOR_VERDICT})",
}


def format_report(run: EvalRun) -> str:
    """A plain-text summary: one row per arm, then each comparison with the baseline."""
    lines = [
        f"Retrieval evaluation over {len(run.arms[0].queries)} queries. "
        f"Primary metric: {run.primary_metric}.",
        "",
        *_arm_table(run),
        "Latency is per query including query embedding; model loading is excluded.",
    ]
    if run.candidates is not None:
        lines += [
            "",
            f"First-stage candidates hold {run.candidates.recall:.1%} of the relevant documents "
            f"({run.candidates.mean_documents:.1f} documents per query on average).",
            "A reranker only reorders them: a perfect reranker would reach "
            f"{run.primary_metric} = {run.candidates.ceiling:.4f}.",
        ]
    for comparison in run.comparisons:
        lines += ["", *_comparison_lines(comparison)]
    return "\n".join(lines)


def report_payload(run: EvalRun, manifest: Mapping[str, object]) -> dict[str, object]:
    """Everything about a run as JSON-serialisable data, including every query's ranking."""
    candidates = run.candidates
    return {
        "manifest": dict(manifest),
        "primary_metric": run.primary_metric,
        "k_values": list(run.k_values),
        "arms": [_arm_payload(arm) for arm in run.arms],
        "comparisons": [_comparison_payload(comparison) for comparison in run.comparisons],
        "candidates": None
        if candidates is None
        else {
            "recall": candidates.recall,
            "mean_documents": candidates.mean_documents,
            "ceiling": candidates.ceiling,
        },
    }


def write_report(path: Path, payload: Mapping[str, object]) -> None:
    """Write a report payload as UTF-8 JSON, creating the parent directory if needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _summary_columns(run: EvalRun) -> list[str]:
    largest, smallest = max(run.k_values), min(run.k_values)
    columns = [
        run.primary_metric,
        metric_key("recall", largest),
        metric_key("mrr", largest),
        metric_key("map", largest),
        metric_key("hit", smallest),
    ]
    return list(dict.fromkeys(columns))


def _arm_table(run: EvalRun) -> list[str]:
    columns = _summary_columns(run)
    width = max(len("arm"), *(len(arm.name) for arm in run.arms))
    header = (
        f"{'arm':<{width}}  "
        + "  ".join(f"{column:>10}" for column in columns)
        + f"  {'p50 ms':>8}  {'p95 ms':>8}"
    )
    rows = [
        f"{arm.name:<{width}}  "
        + "  ".join(f"{arm.metrics[column]:>10.4f}" for column in columns)
        + f"  {arm.latency_ms_p50:>8.1f}  {arm.latency_ms_p95:>8.1f}"
        for arm in run.arms
    ]
    return [header, *rows]


def _comparison_lines(comparison: Comparison) -> list[str]:
    interval = comparison.interval
    outcomes = comparison.outcomes
    lines = [
        f"{comparison.candidate} vs {comparison.baseline} on {comparison.metric}:",
        f"  {comparison.baseline_mean:.4f} -> {comparison.candidate_mean:.4f}, "
        f"difference {interval.mean_delta:+.4f}, "
        f"{interval.confidence:.0%} CI [{interval.low:+.4f}, {interval.high:+.4f}]: "
        f"{_VERDICTS[comparison.verdict]}",
        f"  queries: {outcomes.wins} better, {outcomes.ties} unchanged, {outcomes.losses} worse",
    ]
    if comparison.worst_regressions:
        drops = ", ".join(
            f"{regression.query_id} ({regression.baseline:.2f} -> {regression.candidate:.2f})"
            for regression in comparison.worst_regressions
        )
        lines.append(f"  largest drops: {drops}")
    return lines


def _arm_payload(arm: ArmResult) -> dict[str, object]:
    return {
        "name": arm.name,
        "metrics": dict(arm.metrics),
        "latency_ms": {
            "mean": arm.latency_ms_mean,
            "p50": arm.latency_ms_p50,
            "p95": arm.latency_ms_p95,
        },
        "queries": [
            {
                "query_id": query.query_id,
                "ranked_doc_ids": list(query.ranked_doc_ids),
                "metrics": dict(query.metrics),
                "latency_ms": query.latency_ms,
            }
            for query in arm.queries
        ],
    }


def _comparison_payload(comparison: Comparison) -> dict[str, object]:
    return {
        "baseline": comparison.baseline,
        "candidate": comparison.candidate,
        "metric": comparison.metric,
        "baseline_mean": comparison.baseline_mean,
        "candidate_mean": comparison.candidate_mean,
        "delta": comparison.interval.mean_delta,
        "ci_low": comparison.interval.low,
        "ci_high": comparison.interval.high,
        "confidence": comparison.interval.confidence,
        "n_resamples": comparison.interval.n_resamples,
        "verdict": comparison.verdict,
        "wins": comparison.outcomes.wins,
        "ties": comparison.outcomes.ties,
        "losses": comparison.outcomes.losses,
        "worst_regressions": [
            {
                "query_id": regression.query_id,
                "baseline": regression.baseline,
                "candidate": regression.candidate,
            }
            for regression in comparison.worst_regressions
        ],
    }
