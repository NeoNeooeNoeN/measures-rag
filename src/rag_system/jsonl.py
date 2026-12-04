"""Read JSON Lines files, reporting every problem with its file and line number."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

from rag_system.errors import RagError


def iter_json_objects(path: Path, error: type[RagError]) -> Iterator[tuple[str, dict[str, object]]]:
    """Yield ``(location, object)`` for each non-blank line of a UTF-8 JSONL file.

    ``location`` is ``"<path>:<line number>"``, ready to put in front of an error message.
    An unreadable file, text that is not UTF-8, invalid JSON and a line that is not a JSON
    object all raise ``error``.
    """
    try:
        with path.open(encoding="utf-8-sig", newline=None) as handle:
            for line_number, line in enumerate(handle, start=1):
                if line.strip():
                    where = f"{path}:{line_number}"
                    yield where, _parse_object(where, line, error)
    except UnicodeDecodeError as failure:
        raise error(f"{path}: not valid UTF-8 ({failure.reason})") from failure
    except OSError as failure:
        raise error(f"{path}: cannot be read ({failure})") from failure


def _parse_object(where: str, line: str, error: type[RagError]) -> dict[str, object]:
    try:
        record = json.loads(line)
    except json.JSONDecodeError as failure:
        raise error(f"{where}: invalid JSON ({failure.msg})") from failure
    if not isinstance(record, dict):
        raise error(f"{where}: expected a JSON object")
    return record
