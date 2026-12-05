"""Read a corpus from a directory of text/markdown files or from a JSONL file."""

from __future__ import annotations

import logging
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Final

from rag_system.domain import ContentType, Document
from rag_system.errors import CorpusError
from rag_system.jsonl import iter_json_objects
from rag_system.text import is_storable

SUPPORTED_SUFFIXES: Final = (".md", ".markdown", ".txt")
_MARKDOWN_SUFFIXES: Final = frozenset({".md", ".markdown"})
_JSONL_SUFFIX: Final = ".jsonl"
_H1_PATTERN: Final = re.compile(r"^#[ \t]+(.*?)[ \t]*#*[ \t]*$")
_FENCE_PATTERN: Final = re.compile(r"^ {0,3}(```|~~~)")

logger = logging.getLogger(__name__)


def load_corpus(source: Path) -> Iterator[Document]:
    """Load documents from a directory or a ``.jsonl`` file."""
    if source.is_dir():
        yield from load_directory(source)
    elif source.is_file() and source.suffix.lower() == _JSONL_SUFFIX:
        yield from load_jsonl(source)
    else:
        raise CorpusError(f"{source}: expected a directory or a .jsonl file")


def load_directory(root: Path) -> Iterator[Document]:
    """Load every supported file below ``root``, ordered by relative POSIX path."""
    if not root.is_dir():
        raise CorpusError(f"{root}: not a directory")
    for doc_id, path in sorted(_discover_files(root)):
        document = _read_file(doc_id, path)
        if document is not None:
            yield document


def load_jsonl(path: Path) -> Iterator[Document]:
    """Load one document per non-blank line of a JSONL file."""
    seen: set[str] = set()
    for where, record in iter_json_objects(path, CorpusError):
        doc_id, text, title = _document_fields(where, record)
        if doc_id in seen:
            raise CorpusError(f"{where}: duplicate id {doc_id!r}")
        seen.add(doc_id)
        if not text.strip():
            logger.warning("Skipping document %r with empty text at %s", doc_id, where)
            continue
        yield Document(doc_id=doc_id, text=text, title=title, content_type="text")


def _discover_files(root: Path) -> Iterator[tuple[str, Path]]:
    """Regular, visible, supported files under ``root`` as ``(doc_id, path)`` pairs."""
    walk = os.walk(root, followlinks=False, onerror=_raise_unreadable_directory)
    for directory, subdirectories, filenames in walk:
        here = Path(directory)
        # Pruning in place is how os.walk is told not to descend into a directory.
        subdirectories[:] = [name for name in subdirectories if _may_descend(here / name)]
        for filename in filenames:
            path = here / filename
            if filename.startswith(".") or path.suffix.lower() not in SUPPORTED_SUFFIXES:
                continue
            if _is_link(path):
                logger.warning("Skipping symbolic link %s", path)
                continue
            if path.is_file():
                yield path.relative_to(root).as_posix(), path


def _may_descend(directory: Path) -> bool:
    if directory.name.startswith("."):
        return False
    if _is_link(directory):
        logger.warning("Skipping linked directory %s", directory)
        return False
    return True


def _is_link(path: Path) -> bool:
    """A symbolic link or a Windows directory junction.

    Either can lead outside the corpus folder, which would pull unrelated files into the
    index. ``os.walk`` leaves symbolic links alone by default but does follow junctions.
    """
    return path.is_symlink() or path.is_junction()


def _raise_unreadable_directory(error: OSError) -> None:
    """os.walk skips directories it cannot list unless told otherwise; fail loudly instead."""
    raise CorpusError(f"{error.filename}: cannot be listed ({error.strerror})") from error


def _read_file(doc_id: str, path: Path) -> Document | None:
    try:
        with path.open(encoding="utf-8-sig", newline=None) as handle:
            text = handle.read()
    except UnicodeDecodeError as error:
        raise CorpusError(f"{path}: not valid UTF-8 ({error.reason})") from error
    except OSError as error:
        raise CorpusError(f"{path}: cannot be read ({error})") from error
    if not text.strip():
        logger.warning("Skipping empty file %s", path)
        return None
    content_type: ContentType = "markdown" if path.suffix.lower() in _MARKDOWN_SUFFIXES else "text"
    title = (_first_heading(text) if content_type == "markdown" else "") or _title_from_stem(path)
    return Document(doc_id=doc_id, text=text, title=title, content_type=content_type)


def _first_heading(markdown: str) -> str:
    """Text of the first level-1 heading outside fenced code blocks, or "" when there is none."""
    open_fence = ""
    for line in markdown.splitlines():
        fence = _FENCE_PATTERN.match(line)
        if fence and open_fence in ("", fence.group(1)):
            open_fence = "" if open_fence else fence.group(1)
            continue
        if open_fence:
            continue
        match = _H1_PATTERN.match(line)
        if match and match.group(1):
            return match.group(1)
    return ""


def _title_from_stem(path: Path) -> str:
    return path.stem.replace("-", " ").replace("_", " ")


def _document_fields(where: str, record: dict[str, object]) -> tuple[str, str, str]:
    """Validate one corpus record and return its ``(doc_id, text, title)``."""
    doc_id = _read_id(record, where)
    text = record.get("text")
    if not isinstance(text, str):
        raise CorpusError(f"{where}: 'text' is required and must be a string")
    title = record.get("title", "")
    if not isinstance(title, str):
        raise CorpusError(f"{where}: 'title' must be a string")
    for field, value in (("id", doc_id), ("text", text), ("title", title)):
        if not is_storable(value):
            raise CorpusError(
                f"{where}: '{field}' contains an unpaired surrogate, which is not valid text"
            )
    return doc_id, text, title


def _read_id(record: dict[str, object], where: str) -> str:
    raw = record["id"] if "id" in record else record.get("_id")
    if isinstance(raw, bool) or not isinstance(raw, str | int):
        raise CorpusError(f"{where}: 'id' (or '_id') is required and must be a string or integer")
    doc_id = str(raw)
    if not doc_id.strip():
        raise CorpusError(f"{where}: 'id' must not be blank")
    return doc_id
