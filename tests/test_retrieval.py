"""Two-stage retrieval over a real SQLite index, with fake model backends."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from pathlib import Path

import pytest

from fakes import HashingEmbedder, KeywordReranker, ScriptedReranker
from rag_system.chunking import Chunker
from rag_system.config import ChunkingConfig
from rag_system.domain import Document
from rag_system.ingest import build_index_meta, ingest
from rag_system.retrieval import Retriever
from rag_system.store import SqliteVectorStore

CHUNKING = ChunkingConfig(chunk_size=4, chunk_overlap=0)

# Against the query "apple", cosine similarity falls as a document adds other words:
# d1 = 1.0, d2 = 0.71, d3 = 0.58, d4 = 0.5, d5 = 0.0.
DOCUMENTS = (
    Document(doc_id="d1", text="apple"),
    Document(doc_id="d2", text="apple banana"),
    Document(doc_id="d3", text="apple banana cherry"),
    Document(doc_id="d4", text="apple banana cherry date"),
    Document(doc_id="d5", text="elderberry"),
)


def word_count(text: str) -> int:
    return len(text.split())


def doc_ids(results: Sequence[object]) -> list[str]:
    return [getattr(result, "doc_id", None) or result.chunk.doc_id for result in results]  # type: ignore[attr-defined]


@pytest.fixture
def make_store(tmp_path: Path, embedder: HashingEmbedder) -> Iterator[object]:
    opened: list[SqliteVectorStore] = []

    def build(documents: Sequence[Document] = DOCUMENTS) -> SqliteVectorStore:
        meta = build_index_meta(embedder, CHUNKING, source="corpus")
        store = SqliteVectorStore.create(tmp_path / f"index{len(opened)}.sqlite", meta)
        opened.append(store)
        ingest(documents, store=store, embedder=embedder, chunker=Chunker(CHUNKING, word_count))
        return store

    yield build
    for store in opened:
        store.close()


@pytest.fixture
def store(make_store: object) -> SqliteVectorStore:
    return make_store()  # type: ignore[operator, no-any-return]


class TestRetrieve:
    def test_without_a_reranker_the_dense_order_is_returned(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        retriever = Retriever(embedder=embedder, store=store)

        results = retriever.retrieve("apple", top_k=3)

        assert doc_ids(results) == ["d1", "d2", "d3"]
        assert [result.dense_rank for result in results] == [1, 2, 3]

    def test_the_query_is_embedded_once(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        retriever = Retriever(embedder=embedder, store=store, reranker=KeywordReranker())

        retriever.retrieve("apple", top_k=3)

        assert embedder.embedded_queries == ["apple"]

    def test_a_reranker_reorders_the_candidates(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        reranker = ScriptedReranker({"cherry date": 9.0, "banana cherry": 5.0}, default=1.0)
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker, candidate_k=4)

        results = retriever.retrieve("apple", top_k=3)

        assert doc_ids(results) == ["d4", "d3", "d1"]

    def test_reranked_results_keep_their_first_stage_rank_and_score(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        reranker = ScriptedReranker({"cherry date": 9.0}, default=1.0)
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker, candidate_k=4)

        best = retriever.retrieve("apple", top_k=1)[0]

        assert best.chunk.doc_id == "d4"
        assert best.score == 9.0
        assert best.dense_rank == 4
        assert best.dense_score == pytest.approx(0.5, abs=1e-6)

    def test_equal_reranker_scores_keep_the_dense_order(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        reranker = ScriptedReranker({"cherry date": 9.0}, default=1.0)
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker, candidate_k=5)

        results = retriever.retrieve("apple", top_k=5)

        assert doc_ids(results) == ["d4", "d1", "d2", "d3", "d5"]

    def test_only_the_candidates_reach_the_reranker(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        reranker = KeywordReranker()
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker, candidate_k=2)

        results = retriever.retrieve("apple", top_k=2)

        ((query, texts),) = reranker.calls
        assert query == "apple"
        assert texts == ("apple", "apple banana")
        assert doc_ids(results) == ["d1", "d2"]

    def test_the_reranker_reads_the_title_with_the_text(
        self, make_store: object, embedder: HashingEmbedder
    ) -> None:
        titled = [Document(doc_id="guide", text="apple", title="Fruit Guide")]
        store = make_store(titled)  # type: ignore[operator]
        reranker = KeywordReranker()
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker)

        retriever.retrieve("apple", top_k=1)

        assert reranker.calls[0][1] == ("Fruit Guide\n\napple",)

    def test_asking_for_more_than_candidate_k_widens_the_candidate_pool(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        retriever = Retriever(
            embedder=embedder, store=store, reranker=KeywordReranker(), candidate_k=1
        )

        assert len(retriever.retrieve("apple", top_k=3)) == 3

    def test_a_reranker_returning_the_wrong_number_of_scores_is_an_error(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        class ShortReranker:
            model_name = "fake/short"

            def score(self, query: str, texts: Sequence[str]) -> list[float]:
                return [1.0]

        retriever = Retriever(embedder=embedder, store=store, reranker=ShortReranker())

        with pytest.raises(RuntimeError, match="scores"):
            retriever.retrieve("apple", top_k=3)

    @pytest.mark.parametrize("query", ["", "   \n"])
    def test_a_blank_query_is_rejected(
        self, store: SqliteVectorStore, embedder: HashingEmbedder, query: str
    ) -> None:
        retriever = Retriever(embedder=embedder, store=store)

        with pytest.raises(ValueError, match="query"):
            retriever.retrieve(query, top_k=3)

    def test_a_top_k_below_one_is_rejected(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        with pytest.raises(ValueError, match="top_k"):
            Retriever(embedder=embedder, store=store).retrieve("apple", top_k=0)

    def test_a_candidate_k_below_one_is_rejected(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        with pytest.raises(ValueError, match="candidate_k"):
            Retriever(embedder=embedder, store=store, candidate_k=0)


class TestRankDocuments:
    def test_without_a_reranker_every_document_is_ranked_by_dense_score(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        retriever = Retriever(embedder=embedder, store=store)

        ranking = retriever.rank_documents("apple", depth=10)

        assert doc_ids(ranking) == ["d1", "d2", "d3", "d4", "d5"]

    def test_reranked_documents_lead_and_the_rest_follow_in_dense_order(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        reranker = ScriptedReranker({"banana": 9.0}, default=1.0)
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker, candidate_k=2)

        ranking = retriever.rank_documents("apple", depth=10)

        assert doc_ids(ranking) == ["d2", "d1", "d3", "d4", "d5"]

    def test_a_document_with_several_chunks_appears_once(
        self, make_store: object, embedder: HashingEmbedder
    ) -> None:
        documents = [
            Document(doc_id="long", text="apple apple apple apple apple banana cherry date"),
            Document(doc_id="short", text="apple banana"),
        ]
        store = make_store(documents)  # type: ignore[operator]
        retriever = Retriever(
            embedder=embedder, store=store, reranker=KeywordReranker(), candidate_k=10
        )

        ranking = retriever.rank_documents("apple", depth=10)

        assert store.count_chunks() == 3
        assert sorted(doc_ids(ranking)) == ["long", "short"]

    def test_the_depth_limits_the_ranking(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        reranker = ScriptedReranker({"banana": 9.0}, default=1.0)
        retriever = Retriever(embedder=embedder, store=store, reranker=reranker, candidate_k=4)

        assert len(retriever.rank_documents("apple", depth=2)) == 2
        assert len(Retriever(embedder=embedder, store=store).rank_documents("apple", depth=2)) == 2

    def test_a_depth_below_one_is_rejected(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        with pytest.raises(ValueError, match="depth"):
            Retriever(embedder=embedder, store=store).rank_documents("apple", depth=0)


class TestCandidateDocIds:
    def test_lists_the_documents_behind_the_first_stage_candidates(
        self, store: SqliteVectorStore, embedder: HashingEmbedder
    ) -> None:
        retriever = Retriever(embedder=embedder, store=store, candidate_k=3)

        assert retriever.candidate_doc_ids("apple") == ["d1", "d2", "d3"]

    def test_a_document_reached_through_two_chunks_is_listed_once(
        self, make_store: object, embedder: HashingEmbedder
    ) -> None:
        documents = [Document(doc_id="long", text="apple apple apple apple apple apple")]
        store = make_store(documents)  # type: ignore[operator]
        retriever = Retriever(embedder=embedder, store=store, candidate_k=5)

        assert retriever.candidate_doc_ids("apple") == ["long"]
