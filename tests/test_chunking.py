"""Chunker: offsets, size limits, overlap and determinism."""

from __future__ import annotations

import itertools
from collections.abc import Callable

import pytest

from rag_system.chunking import Chunker
from rag_system.config import ChunkingConfig
from rag_system.domain import Document

LENGTH_FUNCTIONS: dict[str, Callable[[str], int]] = {
    "characters": len,
    "words": lambda text: len(text.split()),
}

UNICODE_TEXT = (
    "Größe und Übung machen den Meister 🎉. Käse, Brötchen und Äpfel 🍎 sind lecker. "
    "Überall gibt es Müsli 🥣 mit Nüssen. Die Straße war nass 🌧️ und glatt. " * 6
)

PARAGRAPHS = "\n\n".join(
    f"Paragraph {i} talks about topic {i}. It has several short sentences. Each one adds words."
    for i in range(12)
)

LONG_PARAGRAPH = " ".join(f"word{i}" for i in range(300))


def make_chunker(
    size: int = 100, overlap: int = 0, length_fn: Callable[[str], int] = len
) -> Chunker:
    return Chunker(ChunkingConfig(chunk_size=size, chunk_overlap=overlap), length_fn)


class TestOffsets:
    @pytest.mark.parametrize("text", [UNICODE_TEXT, PARAGRAPHS], ids=["unicode", "paragraphs"])
    def test_every_chunk_is_a_slice_of_the_document(self, text: str) -> None:
        document = Document(doc_id="doc", text=text)

        chunks = make_chunker(size=80, overlap=10).chunk(document)

        assert len(chunks) > 1
        for chunk in chunks:
            assert document.text[chunk.start_char : chunk.end_char] == chunk.text

    def test_offsets_hold_for_markdown_documents(self) -> None:
        document = Document(doc_id="doc", text=f"# Title\n\n{PARAGRAPHS}", content_type="markdown")

        chunks = make_chunker(size=80).chunk(document)

        assert len(chunks) > 1
        for chunk in chunks:
            assert document.text[chunk.start_char : chunk.end_char] == chunk.text


class TestIdentity:
    def test_positions_count_from_zero_and_ids_follow_them(self) -> None:
        document = Document(doc_id="guides/setup.md", text=PARAGRAPHS)

        chunks = make_chunker(size=80).chunk(document)

        assert [c.position for c in chunks] == list(range(len(chunks)))
        assert [c.chunk_id for c in chunks] == [f"guides/setup.md#{i}" for i in range(len(chunks))]
        assert {c.doc_id for c in chunks} == {"guides/setup.md"}

    def test_returns_a_tuple(self) -> None:
        chunks = make_chunker().chunk(Document(doc_id="d", text="hello"))

        assert isinstance(chunks, tuple)


class TestSize:
    @pytest.mark.parametrize("name", sorted(LENGTH_FUNCTIONS))
    @pytest.mark.parametrize("text", [UNICODE_TEXT, PARAGRAPHS, LONG_PARAGRAPH])
    def test_no_chunk_exceeds_the_chunk_size(self, name: str, text: str) -> None:
        length_fn = LENGTH_FUNCTIONS[name]
        size = 60 if name == "characters" else 12
        document = Document(doc_id="doc", text=text)

        chunks = make_chunker(size=size, overlap=size // 5, length_fn=length_fn).chunk(document)

        assert chunks
        assert all(length_fn(c.text) <= size for c in chunks)

    def test_no_chunk_is_blank(self) -> None:
        text = "First.\n\n\n\n   \n\nSecond.\n\n\n\nThird.   \n\n  \n\nFourth."
        document = Document(doc_id="doc", text=text)

        chunks = make_chunker(size=10).chunk(document)

        assert chunks
        assert all(c.text.strip() for c in chunks)

    def test_text_without_spaces_is_split_at_the_size_limit(self) -> None:
        document = Document(doc_id="doc", text="x" * 1000)

        chunks = make_chunker(size=100).chunk(document)

        assert len(chunks) >= 10
        assert all(len(c.text) <= 100 for c in chunks)
        assert "".join(c.text for c in chunks) == "x" * 1000


class TestOverlap:
    def test_overlap_makes_consecutive_chunks_share_characters(self) -> None:
        document = Document(doc_id="doc", text=LONG_PARAGRAPH)

        chunks = make_chunker(size=100, overlap=30).chunk(document)

        assert len(chunks) > 2
        for previous, following in itertools.pairwise(chunks):
            assert following.start_char < previous.end_char

    def test_without_overlap_chunks_do_not_share_characters(self) -> None:
        document = Document(doc_id="doc", text=LONG_PARAGRAPH)

        chunks = make_chunker(size=100, overlap=0).chunk(document)

        assert len(chunks) > 2
        for previous, following in itertools.pairwise(chunks):
            assert following.start_char >= previous.end_char


class TestMarkdown:
    def test_heading_stays_with_the_paragraph_under_it(self) -> None:
        text = (
            "# Intro\n\nFirst paragraph of the intro.\n\n"
            "## Setup\n\nInstall the package and run it.\n\n"
            "## Usage\n\nCall the function with a path."
        )
        document = Document(doc_id="doc.md", text=text, content_type="markdown")

        chunks = make_chunker(size=60).chunk(document)

        setup_chunks = [c for c in chunks if "## Setup" in c.text]
        assert len(setup_chunks) == 1
        assert "Install the package and run it." in setup_chunks[0].text


class TestShortAndEmpty:
    def test_short_document_is_one_chunk_equal_to_its_stripped_text(self) -> None:
        document = Document(doc_id="doc", text="  \n A short note. \n\n")

        chunks = make_chunker(size=256).chunk(document)

        assert len(chunks) == 1
        assert chunks[0].text == "A short note."
        assert chunks[0].start_char == document.text.index("A short note.")
        assert chunks[0].end_char == chunks[0].start_char + len("A short note.")

    @pytest.mark.parametrize("text", ["", "   ", "\n\n \t\n"])
    @pytest.mark.parametrize("content_type", ["text", "markdown"])
    def test_blank_document_yields_no_chunks(self, text: str, content_type: str) -> None:
        document = Document(doc_id="doc", text=text, content_type=content_type)  # type: ignore[arg-type]

        assert make_chunker().chunk(document) == ()


class TestTitle:
    def test_title_is_on_every_chunk_but_only_in_the_contextual_text(self) -> None:
        document = Document(doc_id="doc", text=PARAGRAPHS, title="Quarterly Report")

        chunks = make_chunker(size=80).chunk(document)

        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk.title == "Quarterly Report"
            assert "Quarterly Report" not in chunk.text
            assert chunk.contextual_text.startswith("Quarterly Report\n\n")


class TestDeterminism:
    def test_chunking_twice_gives_equal_results(self) -> None:
        document = Document(doc_id="doc", text=UNICODE_TEXT, title="T")
        chunker = make_chunker(size=70, overlap=10)

        assert chunker.chunk(document) == chunker.chunk(document)

    def test_the_document_is_not_modified(self) -> None:
        document = Document(doc_id="doc", text=PARAGRAPHS, title="T")
        before = (document.doc_id, document.text, document.title, document.content_type)

        make_chunker(size=80).chunk(document)

        assert before == (document.doc_id, document.text, document.title, document.content_type)
