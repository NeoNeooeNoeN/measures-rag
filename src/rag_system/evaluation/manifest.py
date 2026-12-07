"""Record what an evaluation run was made of, so its numbers can be traced and reproduced."""

from __future__ import annotations

import hashlib
import json
import platform
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from importlib import metadata
from pathlib import Path
from typing import Final

import rag_system

_TRACKED_PACKAGES: Final = ("numpy", "sentence-transformers", "transformers", "torch")
_READ_BLOCK: Final = 1 << 20


def corpus_fingerprint(document_hashes: Mapping[str, str]) -> str:
    """One digest for the whole indexed corpus: it changes when any document does."""
    digest = hashlib.sha256()
    for doc_id in sorted(document_hashes):
        digest.update(json.dumps([doc_id, document_hashes[doc_id]]).encode("utf-8"))
    return digest.hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while block := handle.read(_READ_BLOCK):
            digest.update(block)
    return digest.hexdigest()


def build_manifest(
    *,
    queries_path: Path,
    query_count: int,
    index: Mapping[str, object],
    rerankers: Sequence[str],
    candidate_k: int,
    depth: int,
    n_resamples: int,
    seed: int,
    device: str | None,
) -> dict[str, object]:
    """Everything needed to say what produced a report: data, models, settings, versions."""
    return {
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "queries_file": str(queries_path),
        "queries_sha256": file_sha256(queries_path),
        "query_count": query_count,
        "index": dict(index),
        "rerankers": list(rerankers),
        "candidate_k": candidate_k,
        "depth": depth,
        "bootstrap": {"resamples": n_resamples, "seed": seed},
        "device": device,
        "versions": _versions(),
    }


def _versions() -> dict[str, str]:
    versions = {"rag_system": rag_system.__version__, "python": platform.python_version()}
    for package in _TRACKED_PACKAGES:
        try:
            versions[package] = metadata.version(package)
        except metadata.PackageNotFoundError:
            versions[package] = "not installed"
    return versions
