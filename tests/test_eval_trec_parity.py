"""Exact agreement with trec_eval (through pytrec_eval) on randomised queries."""

from __future__ import annotations

import random

import pytest

from rag_system.evaluation.metrics import (
    average_precision_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank_at_k,
)

pytrec_eval = pytest.importorskip("pytrec_eval")

CUTOFFS = (1, 3, 5, 10)
POOL = [f"doc{i:02d}" for i in range(30)]
N_QUERIES = 200
TOLERANCE = 1e-9


def build_cases() -> dict[str, tuple[dict[str, int], list[str]]]:
    rng = random.Random(20240607)
    cases: dict[str, tuple[dict[str, int], list[str]]] = {}
    for index in range(N_QUERIES):
        grades = [rng.randint(0, 3) for _ in POOL]
        if not any(grades):
            grades[rng.randrange(len(POOL))] = rng.randint(1, 3)
        judged = rng.sample(POOL, rng.randint(5, 30))
        qrels = {doc: grades[POOL.index(doc)] for doc in judged}
        if not any(grade > 0 for grade in qrels.values()):
            qrels[judged[0]] = rng.randint(1, 3)
        ranking = rng.sample(POOL, rng.randint(1, 30))
        cases[f"q{index}"] = (qrels, ranking)
    return cases


def reference_scores(
    cases: dict[str, tuple[dict[str, int], list[str]]],
) -> dict[str, dict[str, float]]:
    cutoffs = ",".join(str(k) for k in CUTOFFS)
    measures = {f"P.{cutoffs}", f"recall.{cutoffs}", f"ndcg_cut.{cutoffs}", f"map_cut.{cutoffs}"}
    measures.add("recip_rank")
    qrels = {query: dict(pair[0]) for query, pair in cases.items()}
    run = {
        query: {doc: float(len(pair[1]) - rank) for rank, doc in enumerate(pair[1])}
        for query, pair in cases.items()
    }
    evaluator = pytrec_eval.RelevanceEvaluator(qrels, measures)
    return dict(evaluator.evaluate(run))


@pytest.fixture(scope="module")
def parity() -> tuple[dict[str, tuple[dict[str, int], list[str]]], dict[str, dict[str, float]]]:
    cases = build_cases()
    return cases, reference_scores(cases)


@pytest.mark.parametrize("k", CUTOFFS)
class TestAgreesWithTrecEval:
    def test_precision(self, parity: tuple[dict, dict], k: int) -> None:
        cases, reference = parity
        for query, (qrels, ranking) in cases.items():
            assert precision_at_k(ranking, qrels, k) == pytest.approx(
                reference[query][f"P_{k}"], abs=TOLERANCE
            )

    def test_recall(self, parity: tuple[dict, dict], k: int) -> None:
        cases, reference = parity
        for query, (qrels, ranking) in cases.items():
            assert recall_at_k(ranking, qrels, k) == pytest.approx(
                reference[query][f"recall_{k}"], abs=TOLERANCE
            )

    def test_ndcg(self, parity: tuple[dict, dict], k: int) -> None:
        cases, reference = parity
        for query, (qrels, ranking) in cases.items():
            assert ndcg_at_k(ranking, qrels, k) == pytest.approx(
                reference[query][f"ndcg_cut_{k}"], abs=TOLERANCE
            )

    def test_average_precision(self, parity: tuple[dict, dict], k: int) -> None:
        cases, reference = parity
        for query, (qrels, ranking) in cases.items():
            assert average_precision_at_k(ranking, qrels, k) == pytest.approx(
                reference[query][f"map_cut_{k}"], abs=TOLERANCE
            )


def test_reciprocal_rank_agrees_with_trec_eval_over_the_whole_ranking(
    parity: tuple[dict, dict],
) -> None:
    cases, reference = parity
    for query, (qrels, ranking) in cases.items():
        assert reciprocal_rank_at_k(ranking, qrels, len(ranking)) == pytest.approx(
            reference[query]["recip_rank"], abs=TOLERANCE
        )
