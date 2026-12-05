"""Split documents into chunks sized by a caller-supplied length function."""

from __future__ import annotations

import logging
from collections.abc import Callable

from semantic_text_splitter import MarkdownSplitter, TextSplitter

from rag_system.config import ChunkingConfig
from rag_system.domain import TITLE_SEPARATOR, Chunk, Document

logger = logging.getLogger(__name__)


class Chunker:
    """Splits a ``Document`` into ``Chunk`` objects.

    ``length_fn`` measures text in the unit the chunk size is expressed in (embedding-model
    tokens in production). The size applies to what is actually embedded, which is the title
    followed by the chunk text, so the room a title takes is subtracted from every chunk of
    its document. Each chunk's ``start_char`` and ``end_char`` are code-point offsets into the
    document: ``document.text[start_char:end_char] == chunk.text``.
    """

    def __init__(self, config: ChunkingConfig, length_fn: Callable[[str], int]) -> None:
        self._config = config
        self._length_fn = length_fn

    def chunk(self, document: Document) -> tuple[Chunk, ...]:
        """Chunks of ``document`` in reading order; empty for a blank document."""
        if not document.text.strip():
            return ()
        title, capacity = self._title_and_capacity(document)
        overlap = self._config.chunk_overlap
        splitter_type = MarkdownSplitter if document.content_type == "markdown" else TextSplitter
        splitter = splitter_type.from_callback(
            self._length_fn,
            capacity,
            overlap=overlap if overlap < capacity else capacity // 2,
            trim=True,
        )
        return tuple(
            Chunk(
                chunk_id=f"{document.doc_id}#{position}",
                doc_id=document.doc_id,
                position=position,
                text=text,
                start_char=offset,
                end_char=offset + len(text),
                title=title,
            )
            for position, (offset, text) in enumerate(splitter.chunk_indices(document.text))
        )

    def _title_and_capacity(self, document: Document) -> tuple[str, int]:
        """The title to prepend to this document's chunks, and the room left for their text.

        A title that would take more than half of every chunk is left off instead.
        """
        size = self._config.chunk_size
        if not document.title:
            return "", size
        capacity = size - self._length_fn(f"{document.title}{TITLE_SEPARATOR}")
        if capacity < max(size // 2, 1):
            logger.warning(
                "The title of %s is too long to prepend to chunks of %d; its chunks carry no title",
                document.doc_id,
                size,
            )
            return "", size
        return document.title, capacity
