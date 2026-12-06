"""Construct the model backends. Nothing else in the package loads a model or an API client."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from rag_system.embedding import Embedder, SentenceTransformerEmbedder
from rag_system.errors import ConfigError
from rag_system.reranking import CrossEncoderReranker, Reranker

if TYPE_CHECKING:
    import anthropic

logger = logging.getLogger(__name__)


def build_embedder(
    model_name: str, *, query_prefix: str, document_prefix: str, device: str | None
) -> Embedder:
    """Load an embedding model, downloading it on first use."""
    try:
        embedder = SentenceTransformerEmbedder(
            model_name,
            query_prefix=query_prefix,
            document_prefix=document_prefix,
            device=device,
        )
    except ConfigError:
        raise
    except Exception as error:
        # Loading fails in many unrelated ways (unknown model, no network, disk, CUDA), each
        # with its own exception type. All of them mean the same thing to the user.
        raise ConfigError(f"could not load the embedding model {model_name!r}: {error}") from error
    logger.info("Embedding model %s on %s", model_name, embedder.device)
    return embedder


def build_reranker(model_name: str, *, device: str | None) -> Reranker:
    """Load a cross-encoder reranker, downloading it on first use."""
    try:
        reranker = CrossEncoderReranker(model_name, device=device)
    except ConfigError:
        raise
    except Exception as error:
        # See build_embedder: any failure here is a model that could not be loaded.
        raise ConfigError(f"could not load the reranker {model_name!r}: {error}") from error
    logger.info("Reranker %s on %s", model_name, reranker.device)
    return reranker


def build_answer_client() -> anthropic.Anthropic:
    """An Anthropic client using whatever credentials the environment provides."""
    import anthropic

    return anthropic.Anthropic()
