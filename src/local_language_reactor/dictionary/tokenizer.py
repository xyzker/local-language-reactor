"""English subtitle word tokenizer ported from youtube-language-reactor."""

from __future__ import annotations

import re
from dataclasses import dataclass

WORD_RE = re.compile(r"([A-Za-z]+(?:['’][A-Za-z]+)*(?:-[A-Za-z]+)*)")


@dataclass(frozen=True, slots=True)
class Token:
    """Represents a piece of subtitle text (either an interactive word or plain text)."""

    kind: str  # "word" | "text"
    value: str
    normalized: str = ""


def normalize_lookup_word(raw: str) -> str:
    """Normalize a raw token into a dictionary lookup key."""
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = raw.replace("’", "'")
    cleaned = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", cleaned)
    return cleaned.lower()


def tokenize_text(text: str) -> list[Token]:
    """Split English subtitle text into interactive word tokens and plain punctuation/space tokens."""
    if not text or not isinstance(text, str):
        return []

    tokens: list[Token] = []
    last_index = 0
    for match in WORD_RE.finditer(text):
        start, end = match.span()
        if start > last_index:
            tokens.append(Token(kind="text", value=text[last_index:start]))
        word = match.group(1)
        normalized = normalize_lookup_word(word)
        if normalized:
            tokens.append(Token(kind="word", value=word, normalized=normalized))
        else:
            tokens.append(Token(kind="text", value=word))
        last_index = end

    if last_index < len(text):
        tokens.append(Token(kind="text", value=text[last_index:]))
    return tokens
