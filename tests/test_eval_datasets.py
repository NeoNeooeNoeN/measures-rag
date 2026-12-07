"""Loading and validating labelled evaluation queries."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_system.errors import DatasetError
from rag_system.evaluation.datasets import EvalQuery, load_queries, require_labels_in_index


def write_lines(path: Path, lines: list[object]) -> Path:
    body = "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines)
    path.write_text(body + "\n", encoding="utf-8")
    return path


GOOD = {"query_id": "q1", "query": "what do cats eat", "relevant": ["cats.md"]}


class TestLoadQueries:
    def test_a_list_of_relevant_ids_means_grade_one(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "queries.jsonl", [GOOD])

        (query,) = load_queries(path)

        assert query.query_id == "q1"
        assert query.text == "what do cats eat"
        assert dict(query.relevant) == {"cats.md": 1}

    def test_reads_graded_relevance(self, tmp_path: Path) -> None:
        line = {"query_id": "q1", "query": "cats", "relevant": {"cats.md": 2, "pets.md": 1, "x": 0}}
        path = write_lines(tmp_path / "queries.jsonl", [line])

        (query,) = load_queries(path)

        assert dict(query.relevant) == {"cats.md": 2, "pets.md": 1, "x": 0}

    def test_integer_ids_become_strings(self, tmp_path: Path) -> None:
        path = write_lines(
            tmp_path / "queries.jsonl", [{"query_id": 7, "query": "cats", "relevant": [42]}]
        )

        (query,) = load_queries(path)

        assert query.query_id == "7"
        assert dict(query.relevant) == {"42": 1}

    def test_keeps_file_order_and_skips_blank_lines(self, tmp_path: Path) -> None:
        second = {**GOOD, "query_id": "q2"}
        path = write_lines(tmp_path / "queries.jsonl", [GOOD, "", "   ", second])

        assert [query.query_id for query in load_queries(path)] == ["q1", "q2"]

    def test_the_relevance_labels_are_read_only(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "queries.jsonl", [GOOD])

        (query,) = load_queries(path)

        with pytest.raises(TypeError):
            query.relevant["other.md"] = 1  # type: ignore[index]

    @pytest.mark.parametrize(
        ("bad_line", "problem"),
        [
            ("{not json", "invalid JSON"),
            ("[1, 2]", "JSON object"),
            ({"query": "cats", "relevant": ["a"]}, "query_id"),
            ({"query_id": True, "query": "cats", "relevant": ["a"]}, "query_id"),
            ({"query_id": " ", "query": "cats", "relevant": ["a"]}, "query_id"),
            ({"query_id": "q2", "relevant": ["a"]}, "'query'"),
            ({"query_id": "q2", "query": "  ", "relevant": ["a"]}, "'query'"),
            ({"query_id": "q2", "query": "cats"}, "'relevant'"),
            ({"query_id": "q2", "query": "cats", "relevant": "a"}, "'relevant'"),
            ({"query_id": "q2", "query": "cats", "relevant": []}, "no relevant"),
            ({"query_id": "q2", "query": "cats", "relevant": ["a", "a"]}, "twice"),
            ({"query_id": "q2", "query": "cats", "relevant": [None]}, "document id"),
            ({"query_id": "q2", "query": "cats", "relevant": {"a": "high"}}, "grade"),
            ({"query_id": "q2", "query": "cats", "relevant": {"a": True}}, "grade"),
            ({"query_id": "q2", "query": "cats", "relevant": {"a": 0, "b": -1}}, "no relevant"),
        ],
    )
    def test_a_malformed_line_is_reported_with_its_line_number(
        self, tmp_path: Path, bad_line: object, problem: str
    ) -> None:
        path = write_lines(tmp_path / "queries.jsonl", [GOOD, bad_line])

        with pytest.raises(DatasetError) as raised:
            load_queries(path)

        assert "queries.jsonl:2:" in str(raised.value)
        assert problem in str(raised.value)

    def test_a_repeated_query_id_is_rejected(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "queries.jsonl", [GOOD, GOOD])

        with pytest.raises(DatasetError, match="q1"):
            load_queries(path)

    def test_a_missing_file_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetError, match=r"absent\.jsonl"):
            load_queries(tmp_path / "absent.jsonl")

    def test_a_file_without_queries_is_an_error(self, tmp_path: Path) -> None:
        path = write_lines(tmp_path / "queries.jsonl", ["", ""])

        with pytest.raises(DatasetError, match="no queries"):
            load_queries(path)


class TestRequireLabelsInIndex:
    def test_passes_when_every_relevant_document_is_indexed(self) -> None:
        queries = [EvalQuery(query_id="q1", text="cats", relevant={"cats.md": 1})]

        require_labels_in_index(queries, {"cats.md", "dogs.md"})

    def test_names_the_queries_whose_relevant_documents_are_missing(self) -> None:
        queries = [
            EvalQuery(query_id="q1", text="cats", relevant={"cats.md": 1}),
            EvalQuery(query_id="q2", text="dogs", relevant={"Dogs.md": 1}),
        ]

        with pytest.raises(DatasetError) as raised:
            require_labels_in_index(queries, {"cats.md", "dogs.md"})

        message = str(raised.value)
        assert "q2" in message
        assert "Dogs.md" in message
        assert "q1" not in message

    def test_a_missing_document_judged_non_relevant_is_harmless(self) -> None:
        queries = [EvalQuery(query_id="q1", text="cats", relevant={"cats.md": 1, "gone.md": 0})]

        require_labels_in_index(queries, {"cats.md"})

    def test_reports_how_many_labels_are_missing_without_listing_thousands(self) -> None:
        queries = [
            EvalQuery(query_id=f"q{number}", text="cats", relevant={f"missing{number}": 1})
            for number in range(40)
        ]

        with pytest.raises(DatasetError) as raised:
            require_labels_in_index(queries, set())

        message = str(raised.value)
        assert "40" in message
        assert message.count("missing") < 40
