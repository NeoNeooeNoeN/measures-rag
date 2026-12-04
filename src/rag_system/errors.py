"""Expected, user-facing failures. The CLI reports these without a traceback."""

from __future__ import annotations


class RagError(Exception):
    """Base class for failures the user can act on (bad input, missing index, ...)."""


class ConfigError(RagError):
    """A setting or command-line argument is invalid."""


class CorpusError(RagError):
    """The source documents cannot be read or are malformed."""


class IndexNotFoundError(RagError):
    """No index exists at the given path."""


class IndexCorruptError(RagError):
    """The file at the index path is not a usable index."""


class IndexMismatchError(RagError):
    """The index was built with a different configuration than the one requested."""


class DatasetError(RagError):
    """The evaluation dataset is malformed or inconsistent with the index."""


class GenerationError(RagError):
    """The answer could not be generated."""
