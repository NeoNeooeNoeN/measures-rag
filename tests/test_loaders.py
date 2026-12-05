"""Corpus loading from directories and JSONL files."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest

from rag_system.errors import CorpusError
from rag_system.loaders import SUPPORTED_SUFFIXES, load_corpus, load_directory, load_jsonl


def write(path: Path, text: str, encoding: str = "utf-8") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(text.encode(encoding))
    return path


def write_jsonl(path: Path, lines: list[object]) -> Path:
    body = "\n".join(line if isinstance(line, str) else json.dumps(line) for line in lines)
    return write(path, body + "\n")


class TestLoadDirectory:
    def test_supported_suffixes(self) -> None:
        assert SUPPORTED_SUFFIXES == (".md", ".markdown", ".txt")

    def test_nested_files_get_posix_relative_ids(self, tmp_path: Path) -> None:
        write(tmp_path / "guides" / "deep" / "setup.md", "# Setup\n\nbody")
        write(tmp_path / "notes.txt", "plain")

        documents = list(load_directory(tmp_path))

        assert [d.doc_id for d in documents] == ["guides/deep/setup.md", "notes.txt"]

    def test_yields_in_ascending_doc_id_order(self, tmp_path: Path) -> None:
        for name in ["b.txt", "a/z.txt", "a.txt", "c/a.txt"]:
            write(tmp_path / name, "text")

        ids = [d.doc_id for d in load_directory(tmp_path)]

        assert ids == sorted(ids)
        assert ids == ["a.txt", "a/z.txt", "b.txt", "c/a.txt"]

    def test_ignores_unsupported_suffixes_and_matches_case_insensitively(
        self, tmp_path: Path
    ) -> None:
        write(tmp_path / "keep.MD", "# Upper")
        write(tmp_path / "keep2.Txt", "mixed")
        write(tmp_path / "skip.pdf", "nope")
        write(tmp_path / "skip.py", "nope")
        write(tmp_path / "noext", "nope")

        ids = [d.doc_id for d in load_directory(tmp_path)]

        assert ids == ["keep.MD", "keep2.Txt"]

    def test_markdown_title_is_the_first_level_one_heading(self, tmp_path: Path) -> None:
        write(tmp_path / "a.md", "intro\n\n## Sub\n\n# Real Title ##\n\n# Second\n")

        (document,) = load_directory(tmp_path)

        assert document.title == "Real Title"
        assert document.content_type == "markdown"

    def test_markdown_without_a_level_one_heading_uses_the_file_stem(self, tmp_path: Path) -> None:
        write(tmp_path / "getting-started_guide.markdown", "## Only level two\n\ntext")

        (document,) = load_directory(tmp_path)

        assert document.title == "getting started guide"
        assert document.content_type == "markdown"

    def test_heading_marker_without_a_space_is_not_a_title(self, tmp_path: Path) -> None:
        write(tmp_path / "tags.md", "#hashtag\n\ntext")

        (document,) = load_directory(tmp_path)

        assert document.title == "tags"

    def test_plain_text_title_is_the_file_stem_even_with_a_heading(self, tmp_path: Path) -> None:
        write(tmp_path / "my_notes-2024.txt", "# Not a heading here\n\ntext")

        (document,) = load_directory(tmp_path)

        assert document.title == "my notes 2024"
        assert document.content_type == "text"

    def test_the_text_is_not_altered(self, tmp_path: Path) -> None:
        content = "# Title\n\n  indented  \n\ntrailing\n\n"
        write(tmp_path / "a.md", content)

        (document,) = load_directory(tmp_path)

        assert document.text == content

    def test_accepts_a_byte_order_mark(self, tmp_path: Path) -> None:
        write(tmp_path / "bom.md", "# Bom Title\n\nbody", encoding="utf-8-sig")

        (document,) = load_directory(tmp_path)

        assert document.title == "Bom Title"
        assert not document.text.startswith("﻿")

    def test_windows_line_endings_become_newlines(self, tmp_path: Path) -> None:
        write(tmp_path / "crlf.md", "# Title\r\n\r\nline one\r\nline two\r\n")

        (document,) = load_directory(tmp_path)

        assert document.text == "# Title\n\nline one\nline two\n"
        assert document.title == "Title"

    def test_reads_non_ascii_text(self, tmp_path: Path) -> None:
        write(tmp_path / "u.txt", "Größe 🎉")

        (document,) = load_directory(tmp_path)

        assert document.text == "Größe 🎉"

    def test_a_file_that_is_not_utf8_names_the_file(self, tmp_path: Path) -> None:
        write(tmp_path / "latin.txt", "Größe", encoding="latin-1")

        with pytest.raises(CorpusError, match=r"latin\.txt"):
            list(load_directory(tmp_path))

    def test_skips_hidden_files_and_directories(self, tmp_path: Path) -> None:
        write(tmp_path / ".git" / "notes.md", "hidden dir")
        write(tmp_path / "docs" / ".venv" / "x.txt", "hidden nested dir")
        write(tmp_path / ".secret.txt", "hidden file")
        write(tmp_path / "visible.txt", "visible")

        ids = [d.doc_id for d in load_directory(tmp_path)]

        assert ids == ["visible.txt"]

    def test_a_hidden_root_does_not_hide_its_contents(self, tmp_path: Path) -> None:
        root = tmp_path / ".corpus"
        write(root / "a.txt", "text")

        assert [d.doc_id for d in load_directory(root)] == ["a.txt"]

    def test_skips_symlinked_files_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        outside = write(tmp_path / "outside" / "secret.txt", "secret")
        root = tmp_path / "corpus"
        write(root / "real.txt", "real")
        try:
            (root / "link.txt").symlink_to(outside)
        except (OSError, NotImplementedError):
            pytest.skip("this OS does not allow creating symbolic links")

        with caplog.at_level(logging.WARNING):
            ids = [d.doc_id for d in load_directory(root)]

        assert ids == ["real.txt"]
        assert "link.txt" in caplog.text

    def test_does_not_follow_symlinked_directories(self, tmp_path: Path) -> None:
        outside = tmp_path / "outside"
        write(outside / "secret.txt", "secret")
        root = tmp_path / "corpus"
        write(root / "real.txt", "real")
        try:
            (root / "linked").symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip("this OS does not allow creating symbolic links")

        ids = [d.doc_id for d in load_directory(root)]

        assert ids == ["real.txt"]

    def test_a_link_is_skipped_even_where_the_os_cannot_create_one(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        # Windows refuses to create symlinks without developer mode, so simulate one.
        root = tmp_path / "corpus"
        write(root / "real.txt", "real")
        write(root / "link.txt", "stands in for a link to a file outside the corpus")
        is_symlink = Path.is_symlink
        monkeypatch.setattr(
            Path, "is_symlink", lambda self: self.name == "link.txt" or is_symlink(self)
        )

        with caplog.at_level(logging.WARNING):
            ids = [d.doc_id for d in load_directory(root)]

        assert ids == ["real.txt"]
        assert "link.txt" in caplog.text

    def test_an_unreadable_directory_is_an_error_not_a_silent_skip(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        root = tmp_path / "corpus"
        write(root / "open.txt", "readable")
        write(root / "locked" / "inside.txt", "unreachable")
        scandir = os.scandir

        def deny_locked(path: str) -> object:
            if Path(path).name == "locked":
                raise PermissionError(13, "Permission denied", str(path))
            return scandir(path)

        monkeypatch.setattr(os, "scandir", deny_locked)

        with pytest.raises(CorpusError, match="locked"):
            list(load_directory(root))

    def test_a_heading_inside_a_code_fence_is_not_the_title(self, tmp_path: Path) -> None:
        text = "```bash\n# install dependencies\npip install x\n```\n\n# Real Title\n\nBody.\n"
        write(tmp_path / "setup.md", text)

        (document,) = load_directory(tmp_path)

        assert document.title == "Real Title"

    def test_a_tilde_fence_is_not_closed_by_backticks(self, tmp_path: Path) -> None:
        text = "~~~\n```\n# still code\n~~~\n\n# After The Fence\n"
        write(tmp_path / "notes.md", text)

        (document,) = load_directory(tmp_path)

        assert document.title == "After The Fence"

    @pytest.mark.parametrize("content", ["", "   ", "\n\r\n\t \n"])
    def test_skips_blank_files_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture, content: str
    ) -> None:
        write(tmp_path / "blank.txt", content)
        write(tmp_path / "full.txt", "content")

        with caplog.at_level(logging.WARNING):
            ids = [d.doc_id for d in load_directory(tmp_path)]

        assert ids == ["full.txt"]
        assert "blank.txt" in caplog.text

    def test_an_empty_directory_yields_nothing(self, tmp_path: Path) -> None:
        assert list(load_directory(tmp_path)) == []


class TestLoadJsonl:
    def test_reads_id_text_and_title(self, tmp_path: Path) -> None:
        path = write_jsonl(
            tmp_path / "c.jsonl",
            [{"id": "d1", "text": "hello", "title": "Greeting"}, {"id": "d2", "text": "bye"}],
        )

        documents = list(load_jsonl(path))

        assert [(d.doc_id, d.text, d.title, d.content_type) for d in documents] == [
            ("d1", "hello", "Greeting", "text"),
            ("d2", "bye", "", "text"),
        ]

    def test_falls_back_to_the_beir_underscore_id(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "c.jsonl", [{"_id": "b1", "text": "x"}])

        (document,) = load_jsonl(path)

        assert document.doc_id == "b1"

    def test_id_wins_over_underscore_id(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "c.jsonl", [{"id": "main", "_id": "other", "text": "x"}])

        (document,) = load_jsonl(path)

        assert document.doc_id == "main"

    def test_integer_ids_become_strings(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "c.jsonl", [{"id": 42, "text": "x"}])

        (document,) = load_jsonl(path)

        assert document.doc_id == "42"

    def test_skips_blank_lines(self, tmp_path: Path) -> None:
        path = write_jsonl(
            tmp_path / "c.jsonl", [{"id": "a", "text": "x"}, "", "   ", {"id": "b", "text": "y"}]
        )

        assert [d.doc_id for d in load_jsonl(path)] == ["a", "b"]

    def test_accepts_a_byte_order_mark_and_windows_line_endings(self, tmp_path: Path) -> None:
        body = '{"id": "a", "text": "x"}\r\n{"id": "b", "text": "y"}\r\n'
        path = write(tmp_path / "c.jsonl", body, encoding="utf-8-sig")

        assert [d.doc_id for d in load_jsonl(path)] == ["a", "b"]

    def test_skips_documents_with_blank_text_with_a_warning(
        self, tmp_path: Path, caplog: pytest.LogCaptureFixture
    ) -> None:
        path = write_jsonl(
            tmp_path / "c.jsonl", [{"id": "empty", "text": "  \n"}, {"id": "full", "text": "x"}]
        )

        with caplog.at_level(logging.WARNING):
            ids = [d.doc_id for d in load_jsonl(path)]

        assert ids == ["full"]
        assert "empty" in caplog.text or ":1" in caplog.text

    @pytest.mark.parametrize(
        ("line", "problem"),
        [
            ("{not json", "JSON"),
            ("[1, 2]", "object"),
            ('"just a string"', "object"),
            ("null", "object"),
            ('{"text": "x"}', "id"),
            ('{"id": 1.5, "text": "x"}', "id"),
            ('{"id": true, "text": "x"}', "id"),
            ('{"id": ["a"], "text": "x"}', "id"),
            ('{"id": "  ", "text": "x"}', "id"),
            ('{"id": "a"}', "text"),
            ('{"id": "a", "text": 5}', "text"),
            ('{"id": "a", "text": null}', "text"),
            ('{"id": "a", "text": "x", "title": 3}', "title"),
        ],
    )
    def test_malformed_lines_raise_with_the_line_number(
        self, tmp_path: Path, line: str, problem: str
    ) -> None:
        path = write_jsonl(tmp_path / "c.jsonl", [{"id": "ok", "text": "fine"}, "", line])

        with pytest.raises(CorpusError) as excinfo:
            list(load_jsonl(path))

        message = str(excinfo.value)
        assert f"{path}:3:" in message
        assert problem in message

    def test_a_duplicate_id_names_the_id_and_line(self, tmp_path: Path) -> None:
        path = write_jsonl(
            tmp_path / "c.jsonl",
            [{"id": "a", "text": "x"}, {"id": "b", "text": "y"}, {"_id": "a", "text": "z"}],
        )

        with pytest.raises(CorpusError, match="duplicate") as excinfo:
            list(load_jsonl(path))

        assert f"{path}:3:" in str(excinfo.value)
        assert "'a'" in str(excinfo.value) or '"a"' in str(excinfo.value)

    def test_an_integer_and_a_string_id_with_the_same_value_collide(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "c.jsonl", [{"id": 7, "text": "x"}, {"id": "7", "text": "y"}])

        with pytest.raises(CorpusError, match="duplicate"):
            list(load_jsonl(path))

    def test_a_file_that_is_not_utf8_names_the_file(self, tmp_path: Path) -> None:
        path = write(tmp_path / "c.jsonl", '{"id": "a", "text": "Größe"}\n', encoding="latin-1")

        with pytest.raises(CorpusError, match=r"c\.jsonl"):
            list(load_jsonl(path))

    def test_a_missing_file_raises_corpus_error(self, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match=r"missing\.jsonl"):
            list(load_jsonl(tmp_path / "missing.jsonl"))


class TestLoadCorpus:
    def test_a_directory_is_loaded_as_a_directory(self, tmp_path: Path) -> None:
        write(tmp_path / "a.txt", "text")

        assert [d.doc_id for d in load_corpus(tmp_path)] == ["a.txt"]

    def test_a_jsonl_file_is_loaded_as_jsonl(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "c.jsonl", [{"id": "j", "text": "x"}])

        assert [d.doc_id for d in load_corpus(path)] == ["j"]

    def test_the_jsonl_suffix_is_case_insensitive(self, tmp_path: Path) -> None:
        path = write_jsonl(tmp_path / "c.JSONL", [{"id": "j", "text": "x"}])

        assert [d.doc_id for d in load_corpus(path)] == ["j"]

    def test_a_missing_path_is_an_error(self, tmp_path: Path) -> None:
        with pytest.raises(CorpusError, match=r"nowhere") as excinfo:
            list(load_corpus(tmp_path / "nowhere"))

        assert "directory" in str(excinfo.value)
        assert ".jsonl" in str(excinfo.value)

    def test_any_other_file_is_an_error(self, tmp_path: Path) -> None:
        path = write(tmp_path / "single.txt", "text")

        with pytest.raises(CorpusError, match=r"single\.txt") as excinfo:
            list(load_corpus(path))

        assert "directory" in str(excinfo.value)
        assert ".jsonl" in str(excinfo.value)
