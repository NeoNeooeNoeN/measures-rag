"""Labelled queries for evaluating retrieval."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Final

from rag_system.errors import DatasetError
from rag_system.jsonl import iter_json_objects
from rag_system.text import is_storable

_MISSING_EXAMPLES: Final = 10


@dataclass(frozen=True, slots=True)
class EvalQuery:
    """A query and its relevance labels: document id to grade. A grade above 0 is relevant."""

    query_id: str
    text: str
    relevant: Mapping[str, int]


def load_queries(path: Path) -> tuple[EvalQuery, ...]:
    """Read labelled queries from a JSONL file.

    Each line is ``{"query_id": ..., "query": ..., "relevant": ...}``, where ``relevant`` is
    either a list of document ids or an object mapping document id to an integer grade.
    """
    queries: list[EvalQuery] = []
    seen: set[str] = set()
    for where, record in iter_json_objects(path, DatasetError):
        query = _parse_query(where, record)
        if query.query_id in seen:
            raise DatasetError(f"{where}: query_id {query.query_id!r} appears more than once")
        seen.add(query.query_id)
        queries.append(query)
    if not queries:
        raise DatasetError(f"{path}: no queries found")
    return tuple(queries)


def require_labels_in_index(queries: Iterable[EvalQuery], indexed_doc_ids: Collection[str]) -> None:
    """Fail when a document labelled relevant is not in the index.

    Such a document can never be retrieved, so its query would quietly score as a miss. The
    usual causes are an index built from another corpus, and ids that differ in case or type.
    """
    absent = [
        (query.query_id, doc_id)
        for query in queries
        for doc_id, grade in query.relevant.items()
        if grade > 0 and doc_id not in indexed_doc_ids
    ]
    if not absent:
        return
    shown = absent[:_MISSING_EXAMPLES]
    examples = ", ".join(f"{query_id} -> {doc_id}" for query_id, doc_id in shown)
    more = ", ..." if len(absent) > len(shown) else ""
    raise DatasetError(
        f"{len(absent)} documents labelled relevant are not in the index "
        f"(query -> document: {examples}{more}). "
        "Check that the index was built from the corpus these queries belong to."
    )


def _parse_query(where: str, record: dict[str, object]) -> EvalQuery:
    query_id = _read_id(record.get("query_id"), where, "query_id")
    text = record.get("query")
    if not isinstance(text, str) or not text.strip():
        raise DatasetError(f"{where}: 'query' is required and must be a non-empty string")
    if not is_storable(text):
        raise DatasetError(
            f"{where}: 'query' contains an unpaired surrogate, which is not valid text"
        )
    grades = _read_relevant(record.get("relevant"), where)
    return EvalQuery(query_id=query_id, text=text, relevant=MappingProxyType(grades))


def _read_id(raw: object, where: str, what: str) -> str:
    if isinstance(raw, bool) or not isinstance(raw, str | int) or not str(raw).strip():
        raise DatasetError(f"{where}: {what} must be a non-empty string or an integer")
    return str(raw)


def _read_relevant(raw: object, where: str) -> dict[str, int]:
    if isinstance(raw, list):
        grades = _grades_from_list(raw, where)
    elif isinstance(raw, dict):
        grades = _grades_from_mapping(raw, where)
    else:
        raise DatasetError(
            f"{where}: 'relevant' is required: a list of document ids, "
            "or an object mapping document id to grade"
        )
    if not any(grade > 0 for grade in grades.values()):
        raise DatasetError(f"{where}: no relevant document (at least one grade must be above 0)")
    return grades


def _grades_from_list(raw: list[object], where: str) -> dict[str, int]:
    grades: dict[str, int] = {}
    for item in raw:
        doc_id = _read_id(item, where, "every document id in 'relevant'")
        if doc_id in grades:
            raise DatasetError(f"{where}: document id {doc_id!r} is listed twice in 'relevant'")
        grades[doc_id] = 1
    return grades


def _grades_from_mapping(raw: dict[str, object], where: str) -> dict[str, int]:
    grades: dict[str, int] = {}
    for key, grade in raw.items():
        doc_id = _read_id(key, where, "every document id in 'relevant'")
        if isinstance(grade, bool) or not isinstance(grade, int):
            raise DatasetError(f"{where}: the grade of {doc_id!r} must be an integer")
        grades[doc_id] = grade
    return grades
