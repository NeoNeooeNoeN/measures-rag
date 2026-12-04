"""Deterministic stand-ins for the model backends, so tests never download a model."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping, Sequence
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer, models, pre_tokenizers

_TOKEN = re.compile(r"\w+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class HashingEmbedder:
    """Bag-of-words embedder: every word is hashed into one of ``dimension`` buckets.

    Texts that share words get similar vectors, which is enough to exercise retrieval logic.
    The instance records what it was asked to embed so tests can assert on the calls.
    """

    device = "cpu"

    def __init__(
        self,
        dimension: int = 256,
        max_tokens: int = 512,
        model_name: str = "fake/hashing-embedder",
    ) -> None:
        self._dimension = dimension
        self._max_tokens = max_tokens
        self._model_name = model_name
        self.embedded_documents: list[str] = []
        self.embedded_queries: list[str] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def count_tokens(self, text: str) -> int:
        return len(tokenize(text))

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        self.embedded_documents.extend(texts)
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return np.stack([self._embed(text) for text in texts])

    def embed_query(self, text: str) -> NDArray[np.float32]:
        self.embedded_queries.append(text)
        return self._embed(text)

    def _embed(self, text: str) -> NDArray[np.float32]:
        vector = np.zeros(self._dimension, dtype=np.float32)
        for token in tokenize(text):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            vector[int.from_bytes(digest, "little") % self._dimension] += 1.0
        norm = float(np.linalg.norm(vector))
        if norm == 0.0:
            vector[0] = 1.0
            return vector
        return (vector / norm).astype(np.float32)


def word_tokenizer(truncate_at: int | None = None) -> Tokenizer:
    """A real ``tokenizers`` tokenizer that yields one token per word."""
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    if truncate_at is not None:
        tokenizer.enable_truncation(max_length=truncate_at)
    return tokenizer


class FakeSentenceTransformer:
    """Stands in for ``sentence_transformers.SentenceTransformer`` and records every call.

    Like the real class after an ``encode`` call, its tokenizer has truncation switched on.
    ``trust_remote_code`` defaults to True here so that a test can tell whether the code under
    test switched it off explicitly.
    """

    dimension = 6
    max_seq_length = 8
    has_fast_tokenizer = True
    registry: ClassVar[list[FakeSentenceTransformer]] = []

    def __init__(
        self, model_name: str, device: str | None = None, trust_remote_code: bool = True
    ) -> None:
        self.model_name = model_name
        self.device = device or "cpu"
        self.trust_remote_code = trust_remote_code
        self.calls: list[tuple[str, list[str], dict[str, Any]]] = []
        self.tokenizer = (
            SimpleNamespace(backend_tokenizer=word_tokenizer(truncate_at=self.max_seq_length))
            if self.has_fast_tokenizer
            else SimpleNamespace()
        )
        self.registry.append(self)

    def get_embedding_dimension(self) -> int:
        return self.dimension

    def encode(self, inputs: Sequence[str], **options: Any) -> NDArray[np.float64]:
        return self._record("encode", inputs, options)

    def encode_query(self, inputs: Sequence[str], **options: Any) -> NDArray[np.float64]:
        return self._record("encode_query", inputs, options)

    def encode_document(self, inputs: Sequence[str], **options: Any) -> NDArray[np.float64]:
        return self._record("encode_document", inputs, options)

    def _record(
        self, method: str, inputs: Sequence[str], options: dict[str, Any]
    ) -> NDArray[np.float64]:
        self.calls.append((method, list(inputs), dict(options)))
        return np.full((len(inputs), self.dimension), 0.5, dtype=np.float64)


class FakeCrossEncoder:
    """Stands in for ``sentence_transformers.CrossEncoder``: longer passages score higher."""

    scores_per_pair = 1
    max_length = 512
    registry: ClassVar[list[FakeCrossEncoder]] = []

    def __init__(
        self, model_name: str, device: str | None = None, trust_remote_code: bool = True
    ) -> None:
        self.model_name = model_name
        self.device = device or "cpu"
        self.trust_remote_code = trust_remote_code
        self.calls: list[tuple[list[tuple[str, str]], dict[str, Any]]] = []
        self.registry.append(self)

    def predict(self, inputs: Sequence[tuple[str, str]], **options: Any) -> NDArray[np.float32]:
        self.calls.append((list(inputs), dict(options)))
        scores = np.array([float(len(text)) for _, text in inputs], dtype=np.float32)
        if self.scores_per_pair == 1:
            return scores
        return np.repeat(scores[:, np.newaxis], self.scores_per_pair, axis=1)


class KeywordReranker:
    """Scores a passage by how many distinct query words it contains."""

    model_name = "fake/keyword-reranker"
    device = "cpu"
    max_tokens = 512

    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[str, ...]]] = []

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        self.calls.append((query, tuple(texts)))
        query_tokens = set(tokenize(query))
        return [float(len(query_tokens & set(tokenize(text)))) for text in texts]


class ScriptedReranker:
    """Gives each passage the score of the first marker string it contains."""

    model_name = "fake/scripted-reranker"
    device = "cpu"
    max_tokens = 512

    def __init__(self, scores_by_marker: Mapping[str, float], default: float = 0.0) -> None:
        self._scores = dict(scores_by_marker)
        self._default = default

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        return [self._score_one(text) for text in texts]

    def _score_one(self, text: str) -> float:
        for marker, score in self._scores.items():
            if marker in text:
                return score
        return self._default
