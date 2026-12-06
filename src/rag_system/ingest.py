"""Bring an index in line with a corpus: add, re-embed what changed, drop what is gone."""

from __future__ import annotations

import hashlib
import json
import logging
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Final

from rag_system.chunking import Chunker
from rag_system.config import ChunkingConfig
from rag_system.domain import Chunk, Document, IndexMeta
from rag_system.embedding import Embedder
from rag_system.errors import CorpusError, IndexMismatchError
from rag_system.store import DocumentRecord, SqliteVectorStore, VectorStore

# Chunks embedded per model call and written per transaction.
EMBED_BATCH_CHUNKS: Final = 256

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class IngestReport:
    """What one ingestion run did.

    ``truncated_chunks`` counts texts longer than the embedding model's input limit. The model
    silently ignores the excess, so a non-zero value means part of the corpus is not searchable.
    """

    added: int
    updated: int
    unchanged: int
    removed: int
    chunks_written: int
    truncated_chunks: int


@dataclass(frozen=True, slots=True)
class _Pending:
    document: Document
    content_hash: str
    chunks: tuple[Chunk, ...]


def content_hash(document: Document) -> str:
    """A digest of everything that determines a document's chunks and embeddings."""
    payload = json.dumps([document.title, document.text, document.content_type])
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_index_meta(
    embedder: Embedder,
    chunking: ChunkingConfig,
    *,
    source: str,
    query_prefix: str = "",
    document_prefix: str = "",
) -> IndexMeta:
    """The configuration an index built with these settings carries."""
    return IndexMeta(
        embedding_model=embedder.model_name,
        dimension=embedder.dimension,
        query_prefix=query_prefix,
        document_prefix=document_prefix,
        chunk_size=chunking.chunk_size,
        chunk_overlap=chunking.chunk_overlap,
        source=source,
    )


def open_or_create_index(path: Path, meta: IndexMeta) -> SqliteVectorStore:
    """Open the index at ``path``, creating it if absent. An existing one must match ``meta``."""
    if not path.exists():
        return SqliteVectorStore.create(path, meta)
    store = SqliteVectorStore.open(path)
    differences = _differences(store.meta, meta)
    if differences:
        store.close()
        raise IndexMismatchError(
            f"the index at {path} was built with a different configuration "
            f"({'; '.join(differences)}). Pass --rebuild to replace it, or use another --index."
        )
    return store


def ingest(
    documents: Iterable[Document],
    *,
    store: VectorStore,
    embedder: Embedder,
    chunker: Chunker,
) -> IngestReport:
    """Make the index mirror ``documents``.

    New documents are added, documents whose content changed are re-embedded, unchanged ones
    are skipped, and indexed documents that no longer appear are removed.
    """
    known = store.document_hashes()
    seen: set[str] = set()
    tally: Counter[str] = Counter()
    batch: list[_Pending] = []
    for document in documents:
        if document.doc_id in seen:
            raise CorpusError(f"document id {document.doc_id!r} appears more than once")
        seen.add(document.doc_id)
        pending = _prepare(document, known, chunker)
        if pending is None:
            tally["unchanged"] += 1
            continue
        tally["updated" if document.doc_id in known else "added"] += 1
        batch.append(pending)
        if sum(len(item.chunks) for item in batch) >= EMBED_BATCH_CHUNKS:
            tally.update(_write_batch(batch, store, embedder))
            batch = []
    if not seen:
        raise CorpusError("no documents found in the corpus; the index was left unchanged")
    tally.update(_write_batch(batch, store, embedder))
    removed = store.delete_documents(sorted(known.keys() - seen))
    return IngestReport(
        added=tally["added"],
        updated=tally["updated"],
        unchanged=tally["unchanged"],
        removed=removed,
        chunks_written=tally["chunks_written"],
        truncated_chunks=tally["truncated_chunks"],
    )


def _prepare(document: Document, known: Mapping[str, str], chunker: Chunker) -> _Pending | None:
    """Chunk a new or changed document. None when the index already holds this content."""
    digest = content_hash(document)
    if known.get(document.doc_id) == digest:
        return None
    return _Pending(document=document, content_hash=digest, chunks=chunker.chunk(document))


def _write_batch(batch: Sequence[_Pending], store: VectorStore, embedder: Embedder) -> Counter[str]:
    """Embed every chunk of the batch in one model call and store it in one transaction."""
    if not batch:
        return Counter()
    texts = [chunk.contextual_text for item in batch for chunk in item.chunks]
    vectors = embedder.embed_documents(texts)
    records: list[DocumentRecord] = []
    start = 0
    for item in batch:
        end = start + len(item.chunks)
        records.append(
            DocumentRecord(
                doc_id=item.document.doc_id,
                title=item.document.title,
                content_hash=item.content_hash,
                chunks=item.chunks,
                vectors=vectors[start:end],
            )
        )
        start = end
    store.upsert_documents(records)
    truncated = sum(1 for text in texts if embedder.count_tokens(text) > embedder.max_tokens)
    logger.info("Indexed %d documents (%d chunks)", len(batch), len(texts))
    return Counter(chunks_written=len(texts), truncated_chunks=truncated)


def _differences(existing: IndexMeta, requested: IndexMeta) -> list[str]:
    requested_fields = asdict(requested)
    return [
        f"{name}: index has {value!r}, requested {requested_fields[name]!r}"
        for name, value in asdict(existing).items()
        if value != requested_fields[name]
    ]
