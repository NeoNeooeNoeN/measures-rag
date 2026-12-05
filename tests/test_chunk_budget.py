"""A chunk and the title prepended to it must fit the configured chunk size together."""

from __future__ import annotations

import logging

import pytest

from rag_system.chunking import Chunker
from rag_system.config import ChunkingConfig
from rag_system.domain import Chunk, Document


def words(text: str) -> int:
    return len(text.split())


def numbered_words(count: int) -> str:
    return " ".join(f"w{number}" for number in range(count))


def make_chunk(title: str, text: str, position: int = 0) -> Chunk:
    return Chunk(
        chunk_id=f"d#{position}",
        doc_id="d",
        position=position,
        text=text,
        start_char=0,
        end_char=len(text),
        title=title,
    )


class TestTitleBudget:
    def test_the_title_and_the_chunk_together_stay_within_the_chunk_size(self) -> None:
        document = Document(doc_id="d", text=numbered_words(200), title="A Four Word Title")
        chunker = Chunker(ChunkingConfig(chunk_size=20, chunk_overlap=0), words)

        chunks = chunker.chunk(document)

        assert len(chunks) > 10
        assert max(words(chunk.contextual_text) for chunk in chunks) <= 20
        assert {chunk.title for chunk in chunks} == {"A Four Word Title"}

    def test_a_document_without_a_title_uses_the_whole_chunk_size(self) -> None:
        chunker = Chunker(ChunkingConfig(chunk_size=20, chunk_overlap=0), words)

        chunks = chunker.chunk(Document(doc_id="d", text=numbered_words(40)))

        assert [words(chunk.text) for chunk in chunks] == [20, 20]

    def test_the_whole_text_is_still_covered(self) -> None:
        document = Document(doc_id="d", text=numbered_words(100), title="Title")
        chunker = Chunker(ChunkingConfig(chunk_size=20, chunk_overlap=0), words)

        chunks = chunker.chunk(document)

        assert " ".join(chunk.text for chunk in chunks) == document.text

    def test_a_title_that_leaves_too_little_room_is_left_off_with_a_warning(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        document = Document(
            doc_id="long-title.txt", text=numbered_words(60), title=numbered_words(15)
        )
        chunker = Chunker(ChunkingConfig(chunk_size=20, chunk_overlap=0), words)

        with caplog.at_level(logging.WARNING):
            chunks = chunker.chunk(document)

        assert {chunk.title for chunk in chunks} == {""}
        assert max(words(chunk.contextual_text) for chunk in chunks) <= 20
        assert "long-title.txt" in caplog.text

    def test_an_overlap_too_large_for_the_room_left_is_reduced_instead_of_failing(self) -> None:
        document = Document(doc_id="d", text=numbered_words(120), title=numbered_words(8))
        chunker = Chunker(ChunkingConfig(chunk_size=20, chunk_overlap=15), words)

        chunks = chunker.chunk(document)

        assert len(chunks) > 1
        assert max(words(chunk.contextual_text) for chunk in chunks) <= 20
        assert all(document.text[c.start_char : c.end_char] == c.text for c in chunks)


class TestContextualText:
    def test_a_chunk_that_opens_with_the_title_as_a_heading_is_not_given_it_again(self) -> None:
        text = "# Dome safety rules\n\nOnly red torches may be used."

        assert make_chunk("Dome safety rules", text).contextual_text == text

    def test_a_later_chunk_of_the_same_document_still_gets_the_title(self) -> None:
        chunk = make_chunk("Dome safety rules", "The dome closes in high wind.", position=1)

        assert chunk.contextual_text == "Dome safety rules\n\nThe dome closes in high wind."

    def test_text_that_only_begins_with_the_title_words_still_gets_the_title(self) -> None:
        chunk = make_chunk("Cats", "Cats sleep all day.")

        assert chunk.contextual_text == "Cats\n\nCats sleep all day."

    @pytest.mark.parametrize(
        "heading", ["Dome safety rules", "## Dome safety rules ##", "  # Dome safety rules"]
    )
    def test_heading_markers_and_spacing_do_not_matter(self, heading: str) -> None:
        text = f"{heading}\nBody."

        assert make_chunk("Dome safety rules", text).contextual_text == text
