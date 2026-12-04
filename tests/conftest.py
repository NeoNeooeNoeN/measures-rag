"""Shared fixtures."""

from __future__ import annotations

import sys
from types import ModuleType

import pytest

from fakes import FakeCrossEncoder, FakeSentenceTransformer, HashingEmbedder


@pytest.fixture
def embedder() -> HashingEmbedder:
    return HashingEmbedder()


@pytest.fixture
def sentence_transformers_stub(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    """Replace ``sentence_transformers`` with fakes, so no model is loaded or downloaded.

    The fake instances created during the test are listed in ``FakeSentenceTransformer.registry``
    and ``FakeCrossEncoder.registry``.
    """
    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer  # type: ignore[attr-defined]
    module.CrossEncoder = FakeCrossEncoder  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(FakeSentenceTransformer, "registry", [])
    monkeypatch.setattr(FakeCrossEncoder, "registry", [])
    return module
