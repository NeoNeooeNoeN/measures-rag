"""Small text checks shared by the loaders, the answer step and the terminal output."""

from __future__ import annotations

# The C0 and C1 control characters and DEL, except tab and newline. Every terminal escape
# sequence starts with one of them, so removing them defuses sequences hidden in corpus text.
_CONTROL_CHARACTERS = {
    code: None
    for code in (*range(0x00, 0x20), 0x7F, *range(0x80, 0xA0))
    if code not in (0x09, 0x0A)
}


def strip_control_characters(text: str) -> str:
    """Remove control characters, keeping tabs and newlines."""
    return text.translate(_CONTROL_CHARACTERS)


def is_storable(text: str) -> bool:
    """False for text holding an unpaired surrogate.

    A JSON escape such as ``\\ud83d`` can produce one. It cannot be encoded as UTF-8, so it
    would fail much later, inside the tokenizer or the database, with an obscure error.
    """
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True
