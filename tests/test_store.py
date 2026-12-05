"""SqliteVectorStore against a real database file."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator, Sequence
from pathlib import Path

import numpy as np
import pytest

from rag_system.domain import Chunk, IndexMeta
from rag_system.errors import IndexCorruptError, IndexNotFoundError
from rag_system.store import DocumentRecord, SqliteVectorStore

DIMENSION = 4


def make_meta(dimension: int = DIMENSION) -> IndexMeta:
    return IndexMeta(
        embedding_model="fake/model",
        dimension=dimension,
        query_prefix="Represent this query: ",
        document_prefix="",
        chunk_size=256,
        chunk_overlap=32,
        source="C:/corpus",
    )


def make_record(
    doc_id: str,
    vectors: Sequence[Sequence[float]] | np.ndarray,
    *,
    title: str = "",
    content_hash: str = "hash-1",
) -> DocumentRecord:
    matrix = np.asarray(vectors, dtype=np.float32)
    chunks = tuple(
        Chunk(
            chunk_id=f"{doc_id}#{position}",
            doc_id=doc_id,
            position=position,
            text=f"{doc_id} part {position}",
            start_char=position * 10,
            end_char=position * 10 + 6,
            title=title,
        )
        for position in range(len(matrix))
    )
    return DocumentRecord(
        doc_id=doc_id, title=title, content_hash=content_hash, chunks=chunks, vectors=matrix
    )


def brute_force_chunks(
    records: Sequence[DocumentRecord], query: np.ndarray
) -> list[tuple[str, float]]:
    unit_query = query / np.linalg.norm(query)
    scored = [
        (chunk.chunk_id, float(np.dot(vector / np.linalg.norm(vector), unit_query)))
        for record in records
        for chunk, vector in zip(record.chunks, record.vectors, strict=True)
    ]
    return sorted(scored, key=lambda item: -item[1])


def brute_force_documents(
    records: Sequence[DocumentRecord], query: np.ndarray
) -> list[tuple[str, float]]:
    best: dict[str, float] = {}
    for chunk_id, score in brute_force_chunks(records, query):
        doc_id = chunk_id.rsplit("#", 1)[0]
        best[doc_id] = max(best.get(doc_id, -np.inf), score)
    return sorted(best.items(), key=lambda item: -item[1])


def random_records(rng: np.random.Generator, dimension: int) -> list[DocumentRecord]:
    return [
        make_record(f"doc{number:03d}", rng.normal(size=(int(rng.integers(1, 6)), dimension)))
        for number in range(60)
    ]


@pytest.fixture
def index_path(tmp_path: Path) -> Path:
    return tmp_path / "nested" / "index.sqlite"


@pytest.fixture
def store(index_path: Path) -> Iterator[SqliteVectorStore]:
    with SqliteVectorStore.create(index_path, make_meta()) as created:
        yield created


class TestLifecycle:
    def test_create_makes_parent_directories_and_keeps_the_meta(self, index_path: Path) -> None:
        with SqliteVectorStore.create(index_path, make_meta()) as created:
            assert index_path.is_file()
            assert created.meta == make_meta()

    def test_open_reads_back_the_meta_exactly(self, index_path: Path) -> None:
        SqliteVectorStore.create(index_path, make_meta()).close()

        with SqliteVectorStore.open(index_path) as reopened:
            assert reopened.meta == make_meta()
            assert reopened.meta.query_prefix.endswith(" ")

    def test_documents_survive_reopening(self, index_path: Path) -> None:
        with SqliteVectorStore.create(index_path, make_meta()) as created:
            created.upsert_documents([make_record("a", [[1, 0, 0, 0]])])

        with SqliteVectorStore.open(index_path) as reopened:
            results = reopened.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=1)

        assert [result.chunk.chunk_id for result in results] == ["a#0"]

    def test_open_fails_when_no_index_exists(self, index_path: Path) -> None:
        with pytest.raises(IndexNotFoundError, match=r"index\.sqlite"):
            SqliteVectorStore.open(index_path)

        assert not index_path.exists()

    def test_open_rejects_a_file_that_is_not_a_database(self, tmp_path: Path) -> None:
        path = tmp_path / "index.sqlite"
        path.write_bytes(b"this is not a sqlite database, just some bytes" * 50)

        with pytest.raises(IndexCorruptError):
            SqliteVectorStore.open(path)

    def test_open_rejects_a_database_without_index_tables(self, tmp_path: Path) -> None:
        path = tmp_path / "index.sqlite"
        connection = sqlite3.connect(path)
        connection.execute("CREATE TABLE unrelated (value TEXT)")
        connection.commit()
        connection.close()

        with pytest.raises(IndexCorruptError):
            SqliteVectorStore.open(path)

    def test_open_rejects_an_unknown_schema_version(self, index_path: Path) -> None:
        SqliteVectorStore.create(index_path, make_meta()).close()
        connection = sqlite3.connect(index_path)
        connection.execute("UPDATE meta SET value = '999' WHERE key = 'schema_version'")
        connection.commit()
        connection.close()

        with pytest.raises(IndexCorruptError, match="schema"):
            SqliteVectorStore.open(index_path)

    def test_create_refuses_to_overwrite_an_existing_file(self, index_path: Path) -> None:
        SqliteVectorStore.create(index_path, make_meta()).close()

        with pytest.raises(FileExistsError):
            SqliteVectorStore.create(index_path, make_meta())


class TestWrites:
    def test_counts_documents_and_chunks(self, store: SqliteVectorStore) -> None:
        store.upsert_documents(
            [make_record("a", [[1, 0, 0, 0], [0, 1, 0, 0]]), make_record("b", [[0, 0, 1, 0]])]
        )

        assert store.count_documents() == 2
        assert store.count_chunks() == 3

    def test_document_hashes_maps_ids_to_content_hashes(self, store: SqliteVectorStore) -> None:
        store.upsert_documents(
            [
                make_record("a", [[1, 0, 0, 0]], content_hash="hash-a"),
                make_record("b", [[0, 1, 0, 0]], content_hash="hash-b"),
            ]
        )

        assert store.document_hashes() == {"a": "hash-a", "b": "hash-b"}

    def test_upsert_replaces_every_chunk_of_a_changed_document(
        self, store: SqliteVectorStore
    ) -> None:
        store.upsert_documents([make_record("a", [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0]])])

        store.upsert_documents([make_record("a", [[0, 0, 0, 1]], content_hash="hash-2")])

        results = store.search(np.array([1, 1, 1, 1], dtype=np.float32), top_k=10)
        assert [result.chunk.chunk_id for result in results] == ["a#0"]
        assert store.count_chunks() == 1
        assert store.document_hashes() == {"a": "hash-2"}

    def test_a_document_without_chunks_is_recorded_but_not_searchable(
        self, store: SqliteVectorStore
    ) -> None:
        empty = make_record("empty", np.zeros((0, DIMENSION), dtype=np.float32))

        store.upsert_documents([empty, make_record("a", [[1, 0, 0, 0]])])

        assert store.document_hashes().keys() == {"empty", "a"}
        results = store.search_documents(np.array([1, 0, 0, 0], dtype=np.float32), top_k=10)
        assert [result.doc_id for result in results] == ["a"]

    def test_rejects_a_vector_count_that_differs_from_the_chunk_count(
        self, store: SqliteVectorStore
    ) -> None:
        record = make_record("a", [[1, 0, 0, 0], [0, 1, 0, 0]])
        broken = DocumentRecord(
            doc_id=record.doc_id,
            title=record.title,
            content_hash=record.content_hash,
            chunks=record.chunks,
            vectors=record.vectors[:1],
        )

        with pytest.raises(ValueError, match="one vector per chunk"):
            store.upsert_documents([broken])

    def test_rejects_vectors_of_the_wrong_dimension(self, store: SqliteVectorStore) -> None:
        with pytest.raises(ValueError, match="dimension"):
            store.upsert_documents([make_record("a", [[1, 0, 0]])])

    @pytest.mark.parametrize(
        "vector",
        [[0, 0, 0, 0], [np.nan, 0, 0, 1], [np.inf, 0, 0, 1]],
        ids=["zero", "nan", "infinite"],
    )
    def test_rejects_vectors_that_cannot_be_normalised(
        self, store: SqliteVectorStore, vector: list[float]
    ) -> None:
        with pytest.raises(ValueError, match="finite and non-zero"):
            store.upsert_documents([make_record("a", [vector])])

    def test_rejects_a_chunk_that_belongs_to_another_document(
        self, store: SqliteVectorStore
    ) -> None:
        other = make_record("other", [[1, 0, 0, 0]])
        mismatched = DocumentRecord(
            doc_id="a", title="", content_hash="hash-1", chunks=other.chunks, vectors=other.vectors
        )

        with pytest.raises(ValueError, match="belongs to"):
            store.upsert_documents([mismatched])

    def test_a_failed_batch_writes_nothing(self, store: SqliteVectorStore) -> None:
        good = make_record("good", [[1, 0, 0, 0]])
        bad = make_record("bad", [[0, 0, 0, 0]])

        with pytest.raises(ValueError, match="finite and non-zero"):
            store.upsert_documents([good, bad])

        assert store.count_documents() == 0
        assert store.count_chunks() == 0

    def test_delete_removes_documents_with_their_chunks(self, store: SqliteVectorStore) -> None:
        store.upsert_documents(
            [make_record("a", [[1, 0, 0, 0], [0, 1, 0, 0]]), make_record("b", [[0, 0, 1, 0]])]
        )

        removed = store.delete_documents(["a", "never-indexed"])

        assert removed == 1
        assert store.document_hashes().keys() == {"b"}
        assert store.count_chunks() == 1

    def test_ids_with_sql_metacharacters_round_trip(self, store: SqliteVectorStore) -> None:
        hostile = "notes'; DROP TABLE chunks; --\".md"

        store.upsert_documents([make_record(hostile, [[1, 0, 0, 0]], title='Tit"le')])

        results = store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=1)
        assert results[0].chunk.doc_id == hostile
        assert results[0].chunk.title == 'Tit"le'
        assert store.delete_documents([hostile]) == 1


class TestSearch:
    def test_orders_chunks_by_descending_cosine_similarity(self, store: SqliteVectorStore) -> None:
        store.upsert_documents(
            [
                make_record("far", [[0, 1, 0, 0]]),
                make_record("near", [[1, 0.1, 0, 0]]),
                make_record("exact", [[1, 0, 0, 0]]),
            ]
        )

        results = store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=3)

        assert [result.chunk.doc_id for result in results] == ["exact", "near", "far"]

    def test_scores_are_cosines_whatever_the_input_lengths(self, store: SqliteVectorStore) -> None:
        store.upsert_documents([make_record("a", [[3, 4, 0, 0]])])

        results = store.search(np.array([10, 0, 0, 0], dtype=np.float32), top_k=1)

        assert results[0].score == pytest.approx(0.6, abs=1e-6)

    def test_first_stage_fields_mirror_the_score_and_rank(self, store: SqliteVectorStore) -> None:
        store.upsert_documents([make_record("a", [[1, 0, 0, 0]]), make_record("b", [[1, 1, 0, 0]])])

        results = store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=2)

        assert [result.dense_rank for result in results] == [1, 2]
        assert all(result.dense_score == result.score for result in results)

    def test_returns_the_stored_chunk_fields(self, store: SqliteVectorStore) -> None:
        record = make_record("guide.md", [[1, 0, 0, 0], [0, 1, 0, 0]], title="Guide")
        store.upsert_documents([record])

        results = store.search(np.array([0, 1, 0, 0], dtype=np.float32), top_k=1)

        assert results[0].chunk == record.chunks[1]

    def test_a_top_k_beyond_the_index_returns_everything(self, store: SqliteVectorStore) -> None:
        store.upsert_documents([make_record("a", [[1, 0, 0, 0], [0, 1, 0, 0]])])

        results = store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=50)

        assert len(results) == 2

    def test_an_empty_index_returns_nothing(self, store: SqliteVectorStore) -> None:
        assert store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=5) == []

    def test_matches_brute_force_on_random_vectors(self, index_path: Path) -> None:
        rng = np.random.default_rng(7)
        dimension = 16
        records = random_records(rng, dimension)
        query = rng.normal(size=dimension).astype(np.float32)

        with SqliteVectorStore.create(index_path, make_meta(dimension)) as created:
            created.upsert_documents(records)
            results = created.search(query, top_k=25)

        expected = brute_force_chunks(records, query)[:25]
        assert [result.chunk.chunk_id for result in results] == [item[0] for item in expected]
        assert [result.score for result in results] == pytest.approx(
            [item[1] for item in expected], abs=1e-6
        )

    def test_ties_break_by_document_then_position(self, store: SqliteVectorStore) -> None:
        same = [1, 0, 0, 0]
        store.upsert_documents(
            [make_record("b", [same, same]), make_record("c", [same]), make_record("a", [same])]
        )

        results = store.search(np.array(same, dtype=np.float32), top_k=3)

        assert [result.chunk.chunk_id for result in results] == ["a#0", "b#0", "b#1"]

    def test_sees_writes_made_after_an_earlier_search(self, store: SqliteVectorStore) -> None:
        query = np.array([1, 0, 0, 0], dtype=np.float32)
        store.upsert_documents([make_record("a", [[0, 1, 0, 0]])])
        store.search(query, top_k=1)

        store.upsert_documents([make_record("b", [[1, 0, 0, 0]])])
        after_insert = store.search(query, top_k=1)
        store.delete_documents(["b"])
        after_delete = store.search(query, top_k=1)

        assert after_insert[0].chunk.doc_id == "b"
        assert after_delete[0].chunk.doc_id == "a"

    @pytest.mark.parametrize(
        "query",
        [[1, 0, 0], [0, 0, 0, 0], [np.nan, 0, 0, 1]],
        ids=["wrong-dimension", "zero", "nan"],
    )
    def test_rejects_an_unusable_query_vector(
        self, store: SqliteVectorStore, query: list[float]
    ) -> None:
        store.upsert_documents([make_record("a", [[1, 0, 0, 0]])])

        with pytest.raises(ValueError, match="query vector"):
            store.search(np.array(query, dtype=np.float32), top_k=1)

    def test_rejects_a_top_k_below_one(self, store: SqliteVectorStore) -> None:
        with pytest.raises(ValueError, match="top_k"):
            store.search(np.array([1, 0, 0, 0], dtype=np.float32), top_k=0)


class TestSearchDocuments:
    def test_scores_each_document_by_its_best_chunk(self, store: SqliteVectorStore) -> None:
        store.upsert_documents(
            [
                make_record("steady", [[1, 1, 0, 0], [1, 1, 0, 0]]),
                make_record("spiky", [[0, 1, 0, 0], [1, 0, 0, 0]]),
            ]
        )

        results = store.search_documents(np.array([1, 0, 0, 0], dtype=np.float32), top_k=2)

        assert [result.doc_id for result in results] == ["spiky", "steady"]
        assert results[0].score == pytest.approx(1.0, abs=1e-6)
        assert results[1].score == pytest.approx(2**-0.5, abs=1e-6)

    def test_ties_break_by_document_id(self, store: SqliteVectorStore) -> None:
        same = [1, 0, 0, 0]
        store.upsert_documents(
            [make_record("b", [same]), make_record("c", [same]), make_record("a", [same])]
        )

        results = store.search_documents(np.array(same, dtype=np.float32), top_k=2)

        assert [result.doc_id for result in results] == ["a", "b"]

    def test_matches_brute_force_on_random_vectors(self, index_path: Path) -> None:
        rng = np.random.default_rng(11)
        dimension = 16
        records = random_records(rng, dimension)
        query = rng.normal(size=dimension).astype(np.float32)

        with SqliteVectorStore.create(index_path, make_meta(dimension)) as created:
            created.upsert_documents(records)
            results = created.search_documents(query, top_k=len(records))

        expected = brute_force_documents(records, query)
        assert [result.doc_id for result in results] == [item[0] for item in expected]
        assert [result.score for result in results] == pytest.approx(
            [item[1] for item in expected], abs=1e-6
        )

    def test_an_empty_index_returns_nothing(self, store: SqliteVectorStore) -> None:
        assert store.search_documents(np.array([1, 0, 0, 0], dtype=np.float32), top_k=5) == []

    def test_rejects_a_top_k_below_one(self, store: SqliteVectorStore) -> None:
        with pytest.raises(ValueError, match="top_k"):
            store.search_documents(np.array([1, 0, 0, 0], dtype=np.float32), top_k=0)
