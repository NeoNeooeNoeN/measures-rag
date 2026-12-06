"""Ingestion against a real SQLite index, with a fake embedding model."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterator
from pathlib import Path

import pytest

from fakes import HashingEmbedder
from rag_system import ingest as ingest_module
from rag_system.chunking import Chunker
from rag_system.config import ChunkingConfig
from rag_system.domain import Document
from rag_system.errors import CorpusError, IndexMismatchError
from rag_system.ingest import (
    IngestReport,
    build_index_meta,
    content_hash,
    ingest,
    open_or_create_index,
)
from rag_system.store import SqliteVectorStore

CHUNKING = ChunkingConfig(chunk_size=12, chunk_overlap=0)
CATS = "Cats sleep most of the day and hunt at dusk."
DOGS = "Dogs need daily walks and enjoy fetching sticks."
FISH = "Goldfish live in fresh water and eat flakes."


def word_count(text: str) -> int:
    return len(text.split())


def make_documents() -> list[Document]:
    return [
        Document(doc_id="cats.md", text=CATS, title="Cats", content_type="markdown"),
        Document(doc_id="dogs.md", text=DOGS, title="Dogs", content_type="markdown"),
        Document(doc_id="fish.txt", text=FISH, title="fish"),
    ]


def top_document(store: SqliteVectorStore, embedder: HashingEmbedder, query: str) -> str:
    return store.search(embedder.embed_query(query), top_k=1)[0].chunk.doc_id


@pytest.fixture
def chunker() -> Chunker:
    return Chunker(CHUNKING, word_count)


@pytest.fixture
def store(tmp_path: Path, embedder: HashingEmbedder) -> Iterator[SqliteVectorStore]:
    meta = build_index_meta(embedder, CHUNKING, source="corpus")
    with SqliteVectorStore.create(tmp_path / "index.sqlite", meta) as created:
        yield created


class TestIngest:
    def test_a_first_run_indexes_every_document(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        report = ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)

        assert report == IngestReport(
            added=3, updated=0, unchanged=0, removed=0, chunks_written=3, truncated_chunks=0
        )
        assert store.count_documents() == 3
        assert top_document(store, embedder, "daily walks for dogs") == "dogs.md"

    def test_the_embedded_text_is_the_title_followed_by_the_chunk(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)

        assert f"Cats\n\n{CATS}" in embedder.embedded_documents

    def test_a_second_run_over_the_same_corpus_embeds_nothing(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)
        embedded_before = len(embedder.embedded_documents)

        report = ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)

        assert report == IngestReport(
            added=0, updated=0, unchanged=3, removed=0, chunks_written=0, truncated_chunks=0
        )
        assert len(embedder.embedded_documents) == embedded_before

    def test_only_a_changed_document_is_embedded_again(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        documents = make_documents()
        ingest(documents, store=store, embedder=embedder, chunker=chunker)
        embedded_before = len(embedder.embedded_documents)
        rewritten = dataclasses.replace(documents[1], text="Dogs bark at the postman.")

        report = ingest(
            [documents[0], rewritten, documents[2]],
            store=store,
            embedder=embedder,
            chunker=chunker,
        )

        assert (report.added, report.updated, report.unchanged) == (0, 1, 2)
        assert embedder.embedded_documents[embedded_before:] == [
            "Dogs\n\nDogs bark at the postman."
        ]
        assert store.count_chunks() == 3
        assert top_document(store, embedder, "postman") == "dogs.md"

    def test_a_new_title_alone_counts_as_a_change(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        documents = make_documents()
        ingest(documents, store=store, embedder=embedder, chunker=chunker)
        retitled = dataclasses.replace(documents[0], title="Felines")

        report = ingest([retitled, *documents[1:]], store=store, embedder=embedder, chunker=chunker)

        assert report.updated == 1

    def test_a_document_gone_from_the_source_is_removed_from_the_index(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        documents = make_documents()
        ingest(documents, store=store, embedder=embedder, chunker=chunker)

        report = ingest(documents[:2], store=store, embedder=embedder, chunker=chunker)

        assert (report.unchanged, report.removed) == (2, 1)
        assert store.document_hashes().keys() == {"cats.md", "dogs.md"}
        assert store.count_chunks() == 2

    def test_a_long_document_is_split_into_several_chunks(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        long_text = " ".join(f"word{number}" for number in range(40))

        report = ingest(
            [Document(doc_id="long.txt", text=long_text)],
            store=store,
            embedder=embedder,
            chunker=chunker,
        )

        assert report.chunks_written >= 4
        assert store.count_chunks() == report.chunks_written

    def test_small_batches_index_the_same_documents(
        self,
        store: SqliteVectorStore,
        embedder: HashingEmbedder,
        chunker: Chunker,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        monkeypatch.setattr(ingest_module, "EMBED_BATCH_CHUNKS", 1)

        report = ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)

        assert (report.added, report.chunks_written) == (3, 3)
        assert store.document_hashes().keys() == {"cats.md", "dogs.md", "fish.txt"}
        assert top_document(store, embedder, "goldfish flakes") == "fish.txt"

    def test_text_longer_than_the_models_limit_is_counted(
        self, tmp_path: Path, chunker: Chunker
    ) -> None:
        short_limit = HashingEmbedder(max_tokens=5)
        meta = build_index_meta(short_limit, CHUNKING, source="corpus")

        with SqliteVectorStore.create(tmp_path / "short.sqlite", meta) as store:
            report = ingest(make_documents(), store=store, embedder=short_limit, chunker=chunker)

        assert report.truncated_chunks == 3

    def test_a_repeated_document_id_is_an_error(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        documents = make_documents()

        with pytest.raises(CorpusError, match=r"cats\.md"):
            ingest([*documents, documents[0]], store=store, embedder=embedder, chunker=chunker)

    def test_an_empty_corpus_is_an_error_and_leaves_the_index_alone(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)

        with pytest.raises(CorpusError, match="no documents"):
            ingest([], store=store, embedder=embedder, chunker=chunker)

        assert store.count_documents() == 3


class TestContentHash:
    def test_equal_documents_hash_the_same(self) -> None:
        assert content_hash(make_documents()[0]) == content_hash(make_documents()[0])

    @pytest.mark.parametrize(
        "change",
        [{"text": "Different."}, {"title": "Different"}, {"content_type": "text"}],
        ids=["text", "title", "content-type"],
    )
    def test_any_change_to_the_content_changes_the_hash(self, change: dict[str, str]) -> None:
        original = make_documents()[0]

        assert content_hash(dataclasses.replace(original, **change)) != content_hash(original)

    def test_moving_text_between_title_and_body_changes_the_hash(self) -> None:
        first = Document(doc_id="a", title="ab", text="c")
        second = Document(doc_id="a", title="a", text="bc")

        assert content_hash(first) != content_hash(second)


class TestBuildIndexMeta:
    def test_records_the_model_the_chunking_and_the_prefixes(
        self, embedder: HashingEmbedder
    ) -> None:
        meta = build_index_meta(
            embedder, CHUNKING, source="corpus", query_prefix="query: ", document_prefix="doc: "
        )

        assert meta.embedding_model == embedder.model_name
        assert meta.dimension == embedder.dimension
        assert (meta.chunk_size, meta.chunk_overlap) == (12, 0)
        assert (meta.query_prefix, meta.document_prefix) == ("query: ", "doc: ")
        assert meta.source == "corpus"


class TestOpenOrCreateIndex:
    def test_creates_an_index_that_does_not_exist_yet(
        self, tmp_path: Path, embedder: HashingEmbedder
    ) -> None:
        path = tmp_path / "new" / "index.sqlite"
        meta = build_index_meta(embedder, CHUNKING, source="corpus")

        with open_or_create_index(path, meta) as store:
            assert store.meta == meta

        assert path.is_file()

    def test_reopens_an_index_built_with_the_same_configuration(
        self, tmp_path: Path, embedder: HashingEmbedder, chunker: Chunker
    ) -> None:
        path = tmp_path / "index.sqlite"
        meta = build_index_meta(embedder, CHUNKING, source="corpus")
        with open_or_create_index(path, meta) as store:
            ingest(make_documents(), store=store, embedder=embedder, chunker=chunker)

        with open_or_create_index(path, meta) as reopened:
            assert reopened.count_documents() == 3

    def test_refuses_another_configuration_and_names_what_differs(
        self, tmp_path: Path, embedder: HashingEmbedder
    ) -> None:
        path = tmp_path / "index.sqlite"
        meta = build_index_meta(embedder, CHUNKING, source="corpus")
        open_or_create_index(path, meta).close()
        changed = dataclasses.replace(meta, chunk_size=64, embedding_model="other/model")

        with pytest.raises(IndexMismatchError) as raised:
            open_or_create_index(path, changed)

        message = str(raised.value)
        assert "chunk_size" in message
        assert "embedding_model" in message
        assert "chunk_overlap" not in message
        assert "--rebuild" in message
