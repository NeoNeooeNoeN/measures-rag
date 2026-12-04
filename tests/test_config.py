"""Configuration defaults and validation."""

from __future__ import annotations

import pytest

from rag_system.config import (
    BGE_EN_QUERY_INSTRUCTION,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_EMBEDDING_MODEL,
    ChunkingConfig,
    default_query_prefix,
)


class TestChunkingConfig:
    def test_uses_the_documented_defaults(self) -> None:
        config = ChunkingConfig()

        assert config.chunk_size == DEFAULT_CHUNK_SIZE
        assert config.chunk_overlap == DEFAULT_CHUNK_OVERLAP

    @pytest.mark.parametrize("chunk_size", [0, -1])
    def test_rejects_a_non_positive_chunk_size(self, chunk_size: int) -> None:
        with pytest.raises(ValueError, match="chunk_size"):
            ChunkingConfig(chunk_size=chunk_size, chunk_overlap=0)

    def test_rejects_a_negative_overlap(self) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            ChunkingConfig(chunk_size=10, chunk_overlap=-1)

    @pytest.mark.parametrize("chunk_overlap", [10, 11])
    def test_rejects_an_overlap_that_is_not_smaller_than_the_chunk(
        self, chunk_overlap: int
    ) -> None:
        with pytest.raises(ValueError, match="chunk_overlap"):
            ChunkingConfig(chunk_size=10, chunk_overlap=chunk_overlap)


class TestDefaultQueryPrefix:
    @pytest.mark.parametrize(
        "model_name",
        ["BAAI/bge-small-en-v1.5", "BAAI/bge-base-en-v1.5", "BAAI/bge-large-en-v1.5"],
    )
    def test_bge_english_models_get_the_retrieval_instruction(self, model_name: str) -> None:
        assert default_query_prefix(model_name) == BGE_EN_QUERY_INSTRUCTION

    def test_the_default_embedding_model_has_a_prefix(self) -> None:
        assert default_query_prefix(DEFAULT_EMBEDDING_MODEL) != ""

    def test_other_models_get_no_prefix(self) -> None:
        assert default_query_prefix("sentence-transformers/all-MiniLM-L6-v2") == ""
