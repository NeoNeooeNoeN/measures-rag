"""The model factories: what they build, and how they report a model that will not load."""

from __future__ import annotations

from types import ModuleType

import anthropic
import pytest

from fakes import FakeCrossEncoder, FakeSentenceTransformer
from rag_system import backends
from rag_system.errors import ConfigError

pytestmark = pytest.mark.usefixtures("sentence_transformers_stub")


def failing_loader(message: str) -> type:
    class Unloadable:
        def __init__(self, model_name: str, **options: object) -> None:
            raise OSError(message)

    return Unloadable


class TestBuildEmbedder:
    def test_loads_the_model_with_the_given_prefixes_and_device(self) -> None:
        embedder = backends.build_embedder(
            "org/model", query_prefix="query: ", document_prefix="", device="cuda:0"
        )

        embedder.embed_query("what")

        (model,) = FakeSentenceTransformer.registry
        assert embedder.model_name == "org/model"
        assert model.device == "cuda:0"
        assert model.calls[0][2]["prompt"] == "query: "

    def test_a_model_that_cannot_be_loaded_is_a_configuration_error(
        self, sentence_transformers_stub: ModuleType
    ) -> None:
        sentence_transformers_stub.SentenceTransformer = failing_loader("no such repository")  # type: ignore[attr-defined]

        with pytest.raises(ConfigError) as raised:
            backends.build_embedder("org/missing", query_prefix="", document_prefix="", device=None)

        assert "org/missing" in str(raised.value)
        assert "no such repository" in str(raised.value)

    def test_a_configuration_error_from_the_backend_is_passed_on_as_it_is(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeSentenceTransformer, "has_fast_tokenizer", False)

        with pytest.raises(ConfigError) as raised:
            backends.build_embedder("org/slow", query_prefix="", document_prefix="", device=None)

        assert "tokenizer" in str(raised.value)
        assert "could not load" not in str(raised.value)


class TestBuildReranker:
    def test_loads_the_model_on_the_given_device(self) -> None:
        reranker = backends.build_reranker("org/reranker", device="cpu")

        assert reranker.model_name == "org/reranker"
        assert FakeCrossEncoder.registry[0].device == "cpu"

    def test_a_model_that_cannot_be_loaded_is_a_configuration_error(
        self, sentence_transformers_stub: ModuleType
    ) -> None:
        sentence_transformers_stub.CrossEncoder = failing_loader("connection refused")  # type: ignore[attr-defined]

        with pytest.raises(ConfigError) as raised:
            backends.build_reranker("org/reranker", device=None)

        assert "org/reranker" in str(raised.value)
        assert "connection refused" in str(raised.value)


def test_the_answer_client_is_an_anthropic_client() -> None:
    assert isinstance(backends.build_answer_client(), anthropic.Anthropic)
