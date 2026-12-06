"""The cross-encoder reranking backend, tested against a stand-in for the library."""

from __future__ import annotations

import pytest

from fakes import FakeCrossEncoder
from rag_system.errors import ConfigError
from rag_system.reranking import CrossEncoderReranker

pytestmark = pytest.mark.usefixtures("sentence_transformers_stub")


def created_model() -> FakeCrossEncoder:
    (model,) = FakeCrossEncoder.registry
    return model


class TestCrossEncoderReranker:
    def test_scores_every_passage_against_the_query_in_order(self) -> None:
        reranker = CrossEncoderReranker("org/reranker")

        scores = reranker.score("question", ["tiny", "a longer passage", "mid one"])

        ((pairs, options),) = created_model().calls
        assert pairs == [
            ("question", "tiny"),
            ("question", "a longer passage"),
            ("question", "mid one"),
        ]
        assert options["show_progress_bar"] is False
        assert scores == [4.0, 16.0, 7.0]
        assert all(type(score) is float for score in scores)

    def test_no_passages_gives_no_scores_without_calling_the_model(self) -> None:
        reranker = CrossEncoderReranker("org/reranker")

        assert reranker.score("question", []) == []
        assert created_model().calls == []

    def test_reports_its_model_name_and_device(self) -> None:
        reranker = CrossEncoderReranker("org/reranker", device="cuda:0")

        assert reranker.model_name == "org/reranker"
        assert reranker.device == "cuda:0"

    def test_the_batch_size_is_forwarded(self) -> None:
        reranker = CrossEncoderReranker("org/reranker", batch_size=3)

        reranker.score("question", ["passage"])

        assert created_model().calls[0][1]["batch_size"] == 3

    def test_a_model_that_returns_several_scores_per_pair_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeCrossEncoder, "scores_per_pair", 3)
        reranker = CrossEncoderReranker("org/classifier")

        with pytest.raises(ConfigError, match="one relevance score"):
            reranker.score("question", ["passage"])
