"""Value types: validation and immutability."""

from __future__ import annotations

import dataclasses

import pytest

from rag_system.domain import Chunk, Document, IndexMeta, RankedDoc, ScoredChunk


def make_chunk(**overrides: object) -> Chunk:
    fields: dict[str, object] = {
        "chunk_id": "doc#0",
        "doc_id": "doc",
        "position": 0,
        "text": "body",
        "start_char": 0,
        "end_char": 4,
        "title": "",
    }
    return Chunk(**{**fields, **overrides})  # type: ignore[arg-type]


def make_meta(**overrides: object) -> IndexMeta:
    fields: dict[str, object] = {
        "embedding_model": "fake/model",
        "dimension": 8,
        "query_prefix": "",
        "document_prefix": "",
        "chunk_size": 256,
        "chunk_overlap": 32,
        "source": "C:/corpus",
    }
    return IndexMeta(**{**fields, **overrides})  # type: ignore[arg-type]


class TestDocument:
    def test_keeps_its_fields(self) -> None:
        document = Document(doc_id="guide.md", text="hello", title="Guide", content_type="markdown")

        assert document.doc_id == "guide.md"
        assert document.text == "hello"
        assert document.title == "Guide"
        assert document.content_type == "markdown"

    def test_defaults_to_untitled_plain_text(self) -> None:
        document = Document(doc_id="a", text="hello")

        assert document.title == ""
        assert document.content_type == "text"

    @pytest.mark.parametrize("doc_id", ["", "   "])
    def test_rejects_blank_doc_id(self, doc_id: str) -> None:
        with pytest.raises(ValueError, match="doc_id"):
            Document(doc_id=doc_id, text="hello")

    def test_rejects_unknown_content_type(self) -> None:
        with pytest.raises(ValueError, match="content_type"):
            Document(doc_id="a", text="hello", content_type="pdf")  # type: ignore[arg-type]

    def test_is_immutable(self) -> None:
        document = Document(doc_id="a", text="hello")

        with pytest.raises(dataclasses.FrozenInstanceError):
            document.text = "changed"  # type: ignore[misc]


class TestChunk:
    def test_contextual_text_puts_the_title_before_the_body(self) -> None:
        chunk = make_chunk(title="Guide", text="body")

        assert chunk.contextual_text == "Guide\n\nbody"

    def test_contextual_text_without_a_title_is_just_the_body(self) -> None:
        assert make_chunk(title="", text="body").contextual_text == "body"

    def test_rejects_negative_position(self) -> None:
        with pytest.raises(ValueError, match="position"):
            make_chunk(position=-1)

    def test_rejects_negative_start_offset(self) -> None:
        with pytest.raises(ValueError, match="start_char"):
            make_chunk(start_char=-1)

    def test_rejects_offsets_that_run_backwards(self) -> None:
        with pytest.raises(ValueError, match="end_char"):
            make_chunk(start_char=5, end_char=4)

    def test_is_immutable(self) -> None:
        chunk = make_chunk()

        with pytest.raises(dataclasses.FrozenInstanceError):
            chunk.text = "changed"  # type: ignore[misc]


class TestScoredChunk:
    def test_keeps_both_the_final_and_the_dense_score(self) -> None:
        scored = ScoredChunk(chunk=make_chunk(), score=7.5, dense_score=0.61, dense_rank=4)

        assert scored.score == 7.5
        assert scored.dense_score == 0.61
        assert scored.dense_rank == 4

    def test_rejects_a_rank_below_one(self) -> None:
        with pytest.raises(ValueError, match="dense_rank"):
            ScoredChunk(chunk=make_chunk(), score=0.5, dense_score=0.5, dense_rank=0)


class TestRankedDoc:
    def test_is_immutable(self) -> None:
        ranked = RankedDoc(doc_id="a", score=0.5)

        with pytest.raises(dataclasses.FrozenInstanceError):
            ranked.score = 1.0  # type: ignore[misc]


class TestIndexMeta:
    @pytest.mark.parametrize("dimension", [0, -3])
    def test_rejects_a_non_positive_dimension(self, dimension: int) -> None:
        with pytest.raises(ValueError, match="dimension"):
            make_meta(dimension=dimension)

    def test_rejects_a_blank_embedding_model(self) -> None:
        with pytest.raises(ValueError, match="embedding_model"):
            make_meta(embedding_model=" ")

    def test_compares_by_value(self) -> None:
        assert make_meta() == make_meta()
        assert make_meta() != make_meta(chunk_size=128)
