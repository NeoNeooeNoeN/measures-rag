"""Vector storage: one SQLite file, searched exactly with NumPy.

Embeddings are stored L2-normalised, so a dot product is a cosine similarity. Search is exact
(no approximate index), which keeps evaluation free of approximation error and is fast enough
up to roughly a million chunks.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from types import TracebackType
from typing import Final, Protocol, Self

import numpy as np
from numpy.typing import NDArray

from rag_system.domain import Chunk, IndexMeta, RankedDoc, ScoredChunk
from rag_system.errors import IndexCorruptError, IndexNotFoundError

SCHEMA_VERSION: Final = 1
_VECTOR_DTYPE: Final = "<f4"
_SQL_BATCH: Final = 500
_INDEX_TABLES: Final = frozenset({"meta", "documents", "chunks"})
_META_KEYS: Final = frozenset({"schema_version", "index_meta"})

_SCHEMA_STATEMENTS: Final = (
    "CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)",
    """
    CREATE TABLE documents (
        doc_id TEXT PRIMARY KEY,
        title TEXT NOT NULL,
        content_hash TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE chunks (
        chunk_id TEXT PRIMARY KEY,
        doc_id TEXT NOT NULL REFERENCES documents (doc_id) ON DELETE CASCADE,
        position INTEGER NOT NULL,
        start_char INTEGER NOT NULL,
        end_char INTEGER NOT NULL,
        text TEXT NOT NULL,
        embedding BLOB NOT NULL
    )
    """,
    "CREATE INDEX chunks_by_document ON chunks (doc_id, position)",
)


@dataclass(frozen=True, slots=True, eq=False)
class DocumentRecord:
    """A document ready to be written: its chunks and one embedding row per chunk."""

    doc_id: str
    title: str
    content_hash: str
    chunks: tuple[Chunk, ...]
    vectors: NDArray[np.float32]


class VectorStore(Protocol):
    """Persistence and exact similarity search over chunk embeddings."""

    @property
    def meta(self) -> IndexMeta: ...

    def document_hashes(self) -> dict[str, str]: ...

    def upsert_documents(self, records: Sequence[DocumentRecord]) -> None: ...

    def delete_documents(self, doc_ids: Iterable[str]) -> int: ...

    def search(self, query_vector: NDArray[np.float32], top_k: int) -> list[ScoredChunk]: ...

    def search_documents(
        self, query_vector: NDArray[np.float32], top_k: int
    ) -> list[RankedDoc]: ...

    def count_documents(self) -> int: ...

    def count_chunks(self) -> int: ...


@dataclass(frozen=True, slots=True, eq=False)
class _SearchIndex:
    """Every embedding in memory. Rows are ordered by (doc_id, position)."""

    matrix: NDArray[np.float32]
    chunk_ids: tuple[str, ...]
    doc_ids: tuple[str, ...]
    doc_starts: NDArray[np.intp]


class SqliteVectorStore:
    """A single-file index holding exactly one configuration (see ``IndexMeta``)."""

    def __init__(self, connection: sqlite3.Connection, meta: IndexMeta) -> None:
        self._connection = connection
        self._meta = meta
        self._index: _SearchIndex | None = None

    @classmethod
    def create(cls, path: Path, meta: IndexMeta) -> Self:
        """Create a new, empty index. Raises ``FileExistsError`` rather than replace a file."""
        if path.exists():
            raise FileExistsError(f"an index already exists at {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = _connect(path)
        try:
            _write_schema(connection, meta)
        except BaseException:
            connection.close()
            # Leave nothing behind: a half-made file would later be reported as corrupt.
            path.unlink(missing_ok=True)
            raise
        return cls(connection, meta)

    @classmethod
    def open(cls, path: Path) -> Self:
        """Open an existing index and read the configuration it was built with."""
        if not path.is_file():
            raise IndexNotFoundError(f"no index at {path}; create one with `rag ingest`")
        connection = _connect(path)
        try:
            meta = _read_meta(connection, path)
        except BaseException:
            connection.close()
            raise
        return cls(connection, meta)

    @staticmethod
    def looks_like_index(path: Path) -> bool:
        """Whether ``path`` is a file created by this class, whatever its schema version.

        Used before replacing an index, so that a mistyped path cannot destroy another file.
        The file is opened read-only and is never modified.
        """
        if not path.is_file():
            return False
        try:
            connection = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        except sqlite3.Error:
            return False
        try:
            tables = {
                row[0]
                for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")
            }
            if not tables >= _INDEX_TABLES:
                return False
            keys = {row[0] for row in connection.execute("SELECT key FROM meta")}
        except sqlite3.DatabaseError:
            return False
        finally:
            connection.close()
        return keys >= _META_KEYS

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        self.close()

    def close(self) -> None:
        self._connection.close()

    @property
    def meta(self) -> IndexMeta:
        return self._meta

    def count_documents(self) -> int:
        return int(self._connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0])

    def count_chunks(self) -> int:
        return int(self._connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0])

    def document_hashes(self) -> dict[str, str]:
        """Map every indexed document id to the hash of the content it was built from."""
        rows = self._connection.execute("SELECT doc_id, content_hash FROM documents")
        return dict(rows.fetchall())

    def upsert_documents(self, records: Sequence[DocumentRecord]) -> None:
        """Insert or fully replace documents. The whole batch is one transaction."""
        prepared = [(record, self._normalised_vectors(record)) for record in records]
        with self._connection:
            for record, vectors in prepared:
                self._write_document(record, vectors)
        self._index = None

    def delete_documents(self, doc_ids: Iterable[str]) -> int:
        """Remove documents and their chunks. Returns how many documents existed."""
        removed = 0
        with self._connection:
            for doc_id in doc_ids:
                cursor = self._connection.execute(
                    "DELETE FROM documents WHERE doc_id = ?", (doc_id,)
                )
                removed += cursor.rowcount
        if removed:
            self._index = None
        return removed

    def search(self, query_vector: NDArray[np.float32], top_k: int) -> list[ScoredChunk]:
        """The ``top_k`` chunks by cosine similarity. Ties break by (doc_id, position)."""
        _require_positive_top_k(top_k)
        query = self._unit_query(query_vector)
        index = self._search_index()
        if not index.chunk_ids:
            return []
        scores = index.matrix @ query
        rows = _top_rows(scores, top_k)
        chunks = self._fetch_chunks([index.chunk_ids[row] for row in rows])
        return [
            ScoredChunk(
                chunk=chunks[index.chunk_ids[row]],
                score=float(scores[row]),
                dense_score=float(scores[row]),
                dense_rank=rank,
            )
            for rank, row in enumerate(rows, start=1)
        ]

    def search_documents(self, query_vector: NDArray[np.float32], top_k: int) -> list[RankedDoc]:
        """The ``top_k`` documents, each scored by its best chunk. Ties break by doc_id."""
        _require_positive_top_k(top_k)
        query = self._unit_query(query_vector)
        index = self._search_index()
        if not index.doc_ids:
            return []
        doc_scores = np.maximum.reduceat(index.matrix @ query, index.doc_starts)
        return [
            RankedDoc(doc_id=index.doc_ids[row], score=float(doc_scores[row]))
            for row in _top_rows(doc_scores, top_k)
        ]

    def _write_document(self, record: DocumentRecord, vectors: NDArray[np.float32]) -> None:
        self._connection.execute("DELETE FROM documents WHERE doc_id = ?", (record.doc_id,))
        self._connection.execute(
            "INSERT INTO documents (doc_id, title, content_hash) VALUES (?, ?, ?)",
            (record.doc_id, record.title, record.content_hash),
        )
        self._connection.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, position, start_char, end_char, text, embedding)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [
                (
                    chunk.chunk_id,
                    chunk.doc_id,
                    chunk.position,
                    chunk.start_char,
                    chunk.end_char,
                    chunk.text,
                    vector.tobytes(),
                )
                for chunk, vector in zip(record.chunks, vectors, strict=True)
            ],
        )

    def _normalised_vectors(self, record: DocumentRecord) -> NDArray[np.float32]:
        vectors = np.asarray(record.vectors, dtype=np.float32)
        if vectors.ndim != 2 or vectors.shape[0] != len(record.chunks):
            raise ValueError(
                f"document {record.doc_id!r} needs one vector per chunk: it has "
                f"{len(record.chunks)} chunks and vectors of shape {vectors.shape}"
            )
        if vectors.shape[1] != self._meta.dimension:
            raise ValueError(
                f"document {record.doc_id!r} has vectors of dimension {vectors.shape[1]}; "
                f"the index dimension is {self._meta.dimension}"
            )
        for chunk in record.chunks:
            if chunk.doc_id != record.doc_id:
                raise ValueError(
                    f"chunk {chunk.chunk_id!r} belongs to {chunk.doc_id!r}, not {record.doc_id!r}"
                )
        norms = _row_norms(vectors)
        if norms is None:
            raise ValueError(f"document {record.doc_id!r}: vectors must be finite and non-zero")
        return (vectors / norms[:, np.newaxis]).astype(_VECTOR_DTYPE)

    def _unit_query(self, query_vector: NDArray[np.float32]) -> NDArray[np.float32]:
        query = np.asarray(query_vector, dtype=np.float32)
        if query.shape != (self._meta.dimension,):
            raise ValueError(
                f"query vector must have shape ({self._meta.dimension},); got {query.shape}"
            )
        norms = _row_norms(query[np.newaxis, :])
        if norms is None:
            raise ValueError("query vector must be finite and non-zero")
        unit: NDArray[np.float32] = (query / norms[0]).astype(np.float32)
        return unit

    def _search_index(self) -> _SearchIndex:
        if self._index is None:
            self._index = self._load_search_index()
        return self._index

    def _load_search_index(self) -> _SearchIndex:
        try:
            rows = self._connection.execute(
                "SELECT chunk_id, doc_id, embedding FROM chunks ORDER BY doc_id, position"
            ).fetchall()
        except sqlite3.DatabaseError as error:
            raise IndexCorruptError(f"the stored embeddings cannot be read: {error}") from error
        dimension = self._meta.dimension
        row_bytes = dimension * np.dtype(_VECTOR_DTYPE).itemsize
        if any(not isinstance(row[2], bytes) or len(row[2]) != row_bytes for row in rows):
            raise IndexCorruptError(
                f"a stored embedding does not match the index dimension {dimension}"
            )
        buffer = b"".join(row[2] for row in rows)
        matrix = np.frombuffer(buffer, dtype=_VECTOR_DTYPE).reshape(len(rows), dimension)
        doc_ids: list[str] = []
        doc_starts: list[int] = []
        for row_number, (_, doc_id, _) in enumerate(rows):
            if not doc_ids or doc_ids[-1] != doc_id:
                doc_ids.append(doc_id)
                doc_starts.append(row_number)
        return _SearchIndex(
            matrix=matrix,
            chunk_ids=tuple(row[0] for row in rows),
            doc_ids=tuple(doc_ids),
            doc_starts=np.asarray(doc_starts, dtype=np.intp),
        )

    def _fetch_chunks(self, chunk_ids: Sequence[str]) -> dict[str, Chunk]:
        chunks: dict[str, Chunk] = {}
        for start in range(0, len(chunk_ids), _SQL_BATCH):
            batch = chunk_ids[start : start + _SQL_BATCH]
            # Only "?" placeholders are interpolated; every value is bound as a parameter.
            placeholders = ", ".join("?" * len(batch))
            rows = self._connection.execute(
                "SELECT c.chunk_id, c.doc_id, c.position, c.text, c.start_char, c.end_char,"
                " d.title FROM chunks AS c JOIN documents AS d ON d.doc_id = c.doc_id"
                f" WHERE c.chunk_id IN ({placeholders})",
                batch,
            )
            for chunk_id, doc_id, position, text, start_char, end_char, title in rows:
                chunks[chunk_id] = Chunk(
                    chunk_id=chunk_id,
                    doc_id=doc_id,
                    position=position,
                    text=text,
                    start_char=start_char,
                    end_char=end_char,
                    title=title,
                )
        orphans = [chunk_id for chunk_id in chunk_ids if chunk_id not in chunks]
        if orphans:
            raise IndexCorruptError(
                f"chunk {orphans[0]!r} has no document row; the index is damaged"
            )
        return chunks


def _connect(path: Path) -> sqlite3.Connection:
    connection = sqlite3.connect(path)
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _write_schema(connection: sqlite3.Connection, meta: IndexMeta) -> None:
    connection.execute("BEGIN")
    for statement in _SCHEMA_STATEMENTS:
        connection.execute(statement)
    connection.executemany(
        "INSERT INTO meta (key, value) VALUES (?, ?)",
        [
            ("schema_version", str(SCHEMA_VERSION)),
            ("index_meta", json.dumps(asdict(meta), ensure_ascii=False)),
        ],
    )
    connection.commit()


def _read_meta(connection: sqlite3.Connection, path: Path) -> IndexMeta:
    try:
        entries = dict(connection.execute("SELECT key, value FROM meta").fetchall())
    except sqlite3.DatabaseError as exc:
        raise IndexCorruptError(f"{path} is not a usable index: {exc}") from exc
    version = entries.get("schema_version")
    if version != str(SCHEMA_VERSION):
        raise IndexCorruptError(
            f"{path} uses index schema version {version!r}, but this program reads version "
            f"{SCHEMA_VERSION}; rebuild it with `rag ingest --rebuild`"
        )
    try:
        return IndexMeta(**json.loads(entries["index_meta"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise IndexCorruptError(f"{path} has unreadable index metadata: {exc}") from exc


def _row_norms(vectors: NDArray[np.float32]) -> NDArray[np.float64] | None:
    """L2 norm of each row, or None when any row is non-finite or zero."""
    if not np.isfinite(vectors).all():
        return None
    norms: NDArray[np.float64] = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if (norms == 0.0).any():
        return None
    return norms


def _top_rows(scores: NDArray[np.float32], top_k: int) -> NDArray[np.intp]:
    """Rows holding the ``top_k`` highest scores, best first. Equal scores keep row order."""
    count = scores.shape[0]
    if top_k >= count:
        return np.argsort(-scores, kind="stable")
    threshold = np.partition(scores, count - top_k)[count - top_k]
    candidates = np.flatnonzero(scores >= threshold)
    order = np.argsort(-scores[candidates], kind="stable")
    return candidates[order][:top_k]


def _require_positive_top_k(top_k: int) -> None:
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
