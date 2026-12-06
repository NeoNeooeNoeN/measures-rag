"""The sentence-transformers embedding backend, tested against a stand-in for the library."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

from fakes import FakeSentenceTransformer
from rag_system.embedding import SentenceTransformerEmbedder
from rag_system.errors import ConfigError

pytestmark = pytest.mark.usefixtures("sentence_transformers_stub")

TEN_WORDS = "one two three four five six seven eight nine ten"


def created_model() -> FakeSentenceTransformer:
    (model,) = FakeSentenceTransformer.registry
    return model


class TestSentenceTransformerEmbedder:
    def test_reports_the_models_name_dimension_token_limit_and_device(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model", device="cuda:0")

        assert embedder.model_name == "org/model"
        assert embedder.dimension == 6
        assert embedder.max_tokens == 8
        assert embedder.device == "cuda:0"

    def test_documents_use_the_models_own_document_prompt_by_default(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model")

        vectors = embedder.embed_documents(["first", "second"])

        ((method, texts, options),) = created_model().calls
        assert method == "encode_document"
        assert texts == ["first", "second"]
        assert "prompt" not in options
        assert options["normalize_embeddings"] is True
        assert options["show_progress_bar"] is False
        assert vectors.shape == (2, 6)
        assert vectors.dtype == np.float32

    def test_an_explicit_document_prefix_is_sent_as_the_prompt(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model", document_prefix="passage: ")

        embedder.embed_documents(["first"])

        ((method, _, options),) = created_model().calls
        assert method == "encode"
        assert options["prompt"] == "passage: "

    def test_queries_use_the_models_own_query_prompt_by_default(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model")

        vector = embedder.embed_query("what is it")

        ((method, texts, options),) = created_model().calls
        assert method == "encode_query"
        assert texts == ["what is it"]
        assert "prompt" not in options
        assert vector.shape == (6,)
        assert vector.dtype == np.float32

    def test_an_explicit_query_prefix_is_sent_as_the_prompt(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model", query_prefix="query: ")

        embedder.embed_query("what is it")

        ((method, _, options),) = created_model().calls
        assert method == "encode"
        assert options["prompt"] == "query: "

    def test_no_documents_gives_an_empty_matrix_without_calling_the_model(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model")

        vectors = embedder.embed_documents([])

        assert vectors.shape == (0, 6)
        assert vectors.dtype == np.float32
        assert created_model().calls == []

    def test_the_batch_size_is_forwarded(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model", batch_size=7)

        embedder.embed_documents(["first"])

        assert created_model().calls[0][2]["batch_size"] == 7

    def test_counts_tokens_beyond_the_models_truncation_limit(self) -> None:
        # The model's own tokenizer truncates at 8 tokens; counting must not.
        embedder = SentenceTransformerEmbedder("org/model")

        assert embedder.count_tokens(TEN_WORDS) == 10

    def test_counting_leaves_the_models_tokenizer_untouched(self) -> None:
        embedder = SentenceTransformerEmbedder("org/model")

        embedder.count_tokens(TEN_WORDS)

        backend = created_model().tokenizer.backend_tokenizer
        assert backend.truncation["max_length"] == 8
        assert len(backend.encode(TEN_WORDS).ids) == 8

    def test_a_model_that_does_not_report_its_input_limit_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeSentenceTransformer, "max_seq_length", None)

        with pytest.raises(ConfigError, match="input limit"):
            SentenceTransformerEmbedder("org/odd-model")

    def test_a_model_without_a_fast_tokenizer_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(FakeSentenceTransformer, "has_fast_tokenizer", False)

        with pytest.raises(ConfigError, match="tokenizer"):
            SentenceTransformerEmbedder("org/slow-model")


def test_the_stub_is_what_the_backend_imported(sentence_transformers_stub: ModuleType) -> None:
    SentenceTransformerEmbedder("org/model")

    assert isinstance(created_model(), sentence_transformers_stub.SentenceTransformer)


def test_importing_the_package_does_not_load_torch() -> None:
    source_root = Path(__file__).resolve().parents[1] / "src"
    code = (
        "import sys, rag_system.embedding, rag_system.reranking, rag_system.retrieval;"
        "loaded = [name for name in ('torch', 'sentence_transformers') if name in sys.modules];"
        "print(','.join(loaded));"
        "raise SystemExit(len(loaded))"
    )

    completed = subprocess.run(
        [sys.executable, "-c", code],
        env={**os.environ, "PYTHONPATH": str(source_root)},
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, f"loaded eagerly: {completed.stdout}{completed.stderr}"
