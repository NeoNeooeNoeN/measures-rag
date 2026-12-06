"""Text embedding: the ``Embedder`` protocol and its sentence-transformers implementation."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray
from tokenizers import Tokenizer

from rag_system.config import DEFAULT_BATCH_SIZE
from rag_system.errors import ConfigError


class Embedder(Protocol):
    """Turns text into L2-normalised vectors."""

    @property
    def model_name(self) -> str: ...

    @property
    def device(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    @property
    def max_tokens(self) -> int:
        """The longest input the model reads, in tokens. Anything beyond it is cut off."""
        ...

    def count_tokens(self, text: str) -> int:
        """The number of tokens ``text`` occupies, without any truncation."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        """One row per text: shape ``(len(texts), dimension)``."""
        ...

    def embed_query(self, text: str) -> NDArray[np.float32]:
        """A single vector of shape ``(dimension,)``."""
        ...


class SentenceTransformerEmbedder:
    """An ``Embedder`` backed by a sentence-transformers bi-encoder.

    A non-empty prefix is sent as the prompt for that side. With an empty prefix, the model's
    own query or document prompt applies, if it ships one.
    """

    def __init__(
        self,
        model_name: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        device: str | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        # Imported here because it pulls in torch, which takes seconds to load.
        from sentence_transformers import SentenceTransformer

        self._model_name = model_name
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._batch_size = batch_size
        # Never run code shipped inside a model repository: the name may come from an index.
        self._model: Any = SentenceTransformer(model_name, device=device, trust_remote_code=False)
        dimension = self._model.get_embedding_dimension()
        max_tokens = self._model.max_seq_length
        if dimension is None or max_tokens is None:
            raise ConfigError(
                f"embedding model {model_name!r} does not report its vector dimension "
                "or its input limit"
            )
        self._dimension = int(dimension)
        self._max_tokens = int(max_tokens)
        self._count_tokens = _independent_token_counter(self._model, model_name)

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def max_tokens(self) -> int:
        return self._max_tokens

    @property
    def device(self) -> str:
        return str(self._model.device)

    def count_tokens(self, text: str) -> int:
        return self._count_tokens(text)

    def embed_documents(self, texts: Sequence[str]) -> NDArray[np.float32]:
        if not texts:
            return np.zeros((0, self._dimension), dtype=np.float32)
        return self._encode(list(texts), self._document_prefix, self._model.encode_document)

    def embed_query(self, text: str) -> NDArray[np.float32]:
        vectors = self._encode([text], self._query_prefix, self._model.encode_query)
        vector: NDArray[np.float32] = vectors[0]
        return vector

    def _encode(
        self, texts: list[str], prefix: str, encode_with_model_prompt: Callable[..., Any]
    ) -> NDArray[np.float32]:
        options = {
            "batch_size": self._batch_size,
            "normalize_embeddings": True,
            "convert_to_numpy": True,
            "show_progress_bar": False,
        }
        if prefix:
            vectors = self._model.encode(texts, prompt=prefix, **options)
        else:
            vectors = encode_with_model_prompt(texts, **options)
        return np.asarray(vectors, dtype=np.float32)


def _independent_token_counter(model: Any, model_name: str) -> Callable[[str], int]:
    """Count tokens with a private copy of the model's tokenizer.

    Encoding switches truncation on in the model's own tokenizer, after which it reports at
    most ``max_seq_length`` tokens for any text. The copy has truncation and padding off, so
    text that is too long for the model can be detected.
    """
    backend = getattr(model.tokenizer, "backend_tokenizer", None)
    if backend is None:
        raise ConfigError(
            f"embedding model {model_name!r} has no fast tokenizer, "
            "which token-based chunking needs"
        )
    tokenizer = Tokenizer.from_str(backend.to_str())
    tokenizer.no_truncation()
    tokenizer.no_padding()

    def count_tokens(text: str) -> int:
        return len(tokenizer.encode(text).ids)

    return count_tokens
