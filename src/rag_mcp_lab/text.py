"""Small text helpers: whitespace normalisation and token counting with tiktoken."""

from __future__ import annotations

import re
from functools import cache

import tiktoken

from rag_mcp_lab.config import TOKEN_ENCODING


@cache
def encoder() -> tiktoken.Encoding:
    """Return the shared tiktoken encoder (o200k_base), loaded once."""
    return tiktoken.get_encoding(TOKEN_ENCODING)


def ntok(s: str) -> int:
    """Count tokens of ``s`` with o200k_base."""
    return len(encoder().encode(s))


def norm(s: str) -> str:
    """Collapse runs of spaces and tabs (not newlines) into one space and strip the ends."""
    return re.sub(r"[ \t\r\f\v\xa0]+", " ", s).strip()


def flat(s: str) -> str:
    """Collapse every kind of whitespace into one space, so evidence matching ignores line breaks."""
    return re.sub(r"\s+", " ", s).strip()
