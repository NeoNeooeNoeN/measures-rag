"""Immutable value types shared by the whole pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal, get_args

ContentType = Literal["text", "markdown"]
_CONTENT_TYPES = frozenset(get_args(ContentType))

# What separates a prepended title from the chunk text.
TITLE_SEPARATOR: Final = "\n\n"


@dataclass(frozen=True, slots=True)
class Document:
    """A source document before chunking."""

    doc_id: str
    text: str
    title: str = ""
    content_type: ContentType = "text"

    def __post_init__(self) -> None:
        if not self.doc_id.strip():
            raise ValueError("doc_id must be a non-empty string")
        if self.content_type not in _CONTENT_TYPES:
            allowed = ", ".join(sorted(_CONTENT_TYPES))
            raise ValueError(f"content_type must be one of {allowed}; got {self.content_type!r}")


@dataclass(frozen=True, slots=True)
class Chunk:
    """A contiguous span of a document: ``document.text[start_char:end_char] == text``."""

    chunk_id: str
    doc_id: str
    position: int
    text: str
    start_char: int
    end_char: int
    title: str = ""

    def __post_init__(self) -> None:
        if self.position < 0:
            raise ValueError("position must not be negative")
        if self.start_char < 0:
            raise ValueError("start_char must not be negative")
        if self.end_char < self.start_char:
            raise ValueError("end_char must not be smaller than start_char")

    @property
    def contextual_text(self) -> str:
        """The text shown to the embedding and reranking models: title, then body.

        The title is left out when the chunk already opens with it as a heading, as the first
        chunk of a Markdown document does.
        """
        if not self.title or _opens_with_heading(self.text, self.title):
            return self.text
        return f"{self.title}{TITLE_SEPARATOR}{self.text}"


@dataclass(frozen=True, slots=True)
class ScoredChunk:
    """A retrieved chunk.

    ``score`` orders the final result: cosine similarity, or the reranker's score when a
    reranker ran. ``dense_score`` and ``dense_rank`` always describe first-stage retrieval,
    so the effect of reranking stays visible.
    """

    chunk: Chunk
    score: float
    dense_score: float
    dense_rank: int

    def __post_init__(self) -> None:
        if self.dense_rank < 1:
            raise ValueError("dense_rank is 1-based and must be at least 1")


@dataclass(frozen=True, slots=True)
class RankedDoc:
    """A document in a ranking. Scores are only comparable within one retrieval stage."""

    doc_id: str
    score: float


@dataclass(frozen=True, slots=True)
class IndexMeta:
    """The configuration an index was built with. One index holds exactly one configuration."""

    embedding_model: str
    dimension: int
    query_prefix: str
    document_prefix: str
    chunk_size: int
    chunk_overlap: int
    source: str

    def __post_init__(self) -> None:
        if not self.embedding_model.strip():
            raise ValueError("embedding_model must be a non-empty string")
        if self.dimension < 1:
            raise ValueError("dimension must be at least 1")


def _opens_with_heading(text: str, title: str) -> bool:
    """Whether the first line of ``text`` is ``title``, ignoring Markdown heading markers."""
    first_line = text.lstrip().split("\n", 1)[0]
    return first_line.strip("# \t") == title
