"""Reranking: the ``Reranker`` protocol and its cross-encoder implementation."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from rag_system.config import DEFAULT_BATCH_SIZE
from rag_system.errors import ConfigError


class Reranker(Protocol):
    """Scores how well each passage answers a query. Higher is better."""

    @property
    def model_name(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def max_tokens(self) -> int:
        """The longest query-plus-passage input the model reads, in its own tokens."""
        ...

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        """One score per text, in the order given."""
        ...


class CrossEncoderReranker:
    """A ``Reranker`` backed by a sentence-transformers cross-encoder.

    A cross-encoder reads the query and the passage together, which is slower than comparing
    two precomputed vectors but usually more accurate. That is why it only sees the candidates.
    """

    def __init__(
        self,
        model_name: str,
        *,
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        # Imported here because it pulls in torch, which takes seconds to load.
        from sentence_transformers import CrossEncoder

        self._model_name = model_name
        self._batch_size = batch_size
        # Never run code shipped inside a model repository.
        self._model: Any = CrossEncoder(model_name, device=device, trust_remote_code=False)
        max_tokens = self._model.max_length
        if max_tokens is None:
            raise ConfigError(f"reranker {model_name!r} does not report its input limit")
        self._max_tokens = int(max_tokens)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def device(self) -> str:
        return str(self._model.device)

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    def score(self, query: str, texts: Sequence[str]) -> list[float]:
        if not texts:
            return []
        raw = self._model.predict(
            [(query, text) for text in texts],
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        scores = np.asarray(raw, dtype=np.float64)
        if scores.shape != (len(texts),):
            raise ConfigError(
                f"reranker {self._model_name!r} must return one relevance score per passage; "
                f"it returned an array of shape {scores.shape} for {len(texts)} passages"
            )
        return [float(score) for score in scores]
