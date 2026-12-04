"""Defaults and tunable settings, in one place."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

DEFAULT_EMBEDDING_MODEL: Final = "BAAI/bge-small-en-v1.5"
# Reranking is off unless a model is named here or with --reranker. On the one benchmark
# measured (BEIR SciFact, see the README) neither reranker tried beat dense retrieval, and the
# smaller one made it worse, so the default is the simpler, faster pipeline.
DEFAULT_RERANKER_MODEL: Final[str | None] = None
DEFAULT_ANSWER_MODEL: Final = "claude-opus-5-5"
DEFAULT_INDEX_PATH: Final = Path(".rag") / "index.sqlite"

DEFAULT_TOP_K: Final = 5
DEFAULT_CANDIDATE_K: Final = 50
DEFAULT_CHUNK_SIZE: Final = 256
DEFAULT_CHUNK_OVERLAP: Final = 32
DEFAULT_BATCH_SIZE: Final = 64
DEFAULT_EVAL_DEPTH: Final = 100

DEFAULT_EFFORT: Final = "medium"
EFFORT_LEVELS: Final = ("low", "medium", "high", "xhigh", "max")

BGE_EN_QUERY_INSTRUCTION: Final = "Represent this sentence for searching relevant passages: "
E5_QUERY_PREFIX: Final = "query: "
E5_DOCUMENT_PREFIX: Final = "passage: "

_BGE: Final = (BGE_EN_QUERY_INSTRUCTION, "")
_E5: Final = (E5_QUERY_PREFIX, E5_DOCUMENT_PREFIX)

# The (query, document) prefixes that models are trained to expect. Leaving one out does not
# fail; it quietly lowers retrieval quality, which is why known models get theirs by default.
_PREFIXES = MappingProxyType(
    {
        "BAAI/bge-small-en-v1.5": _BGE,
        "BAAI/bge-base-en-v1.5": _BGE,
        "BAAI/bge-large-en-v1.5": _BGE,
        "intfloat/e5-small-v2": _E5,
        "intfloat/e5-base-v2": _E5,
        "intfloat/e5-large-v2": _E5,
        "intfloat/multilingual-e5-small": _E5,
        "intfloat/multilingual-e5-base": _E5,
        "intfloat/multilingual-e5-large": _E5,
    }
)


def has_known_prefixes(model_name: str) -> bool:
    """Whether the prefixes this model expects are listed here."""
    return model_name in _PREFIXES


def default_query_prefix(model_name: str) -> str:
    """The text a model expects in front of queries, or "" when none is known."""
    return _PREFIXES.get(model_name, ("", ""))[0]


def default_document_prefix(model_name: str) -> str:
    """The text a model expects in front of documents, or "" when none is known."""
    return _PREFIXES.get(model_name, ("", ""))[1]


@dataclass(frozen=True, slots=True)
class ChunkingConfig:
    """Chunk size and overlap, measured in the embedding model's tokens.

    The size covers everything that is embedded for a chunk: its title and its text.
    """

    chunk_size: int = DEFAULT_CHUNK_SIZE
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP

    def __post_init__(self) -> None:
        if self.chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        if not 0 <= self.chunk_overlap < self.chunk_size:
            raise ValueError("chunk_overlap must be at least 0 and smaller than chunk_size")
