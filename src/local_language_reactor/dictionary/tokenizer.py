"""English subtitle word tokenizer ported from youtube-language-reactor."""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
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


def phrase_word_parts(text: str) -> list[str]:
    """Split a phrase into its normalized lookup words (punctuation is ignored)."""
    if not text or not isinstance(text, str):
        return []
    parts: list[str] = []
    for match in WORD_RE.finditer(text):
        word = normalize_lookup_word(match.group(1))
        if word:
            parts.append(word)
    return parts


def saved_phrase_parts(saved_words: Iterable[str]) -> list[tuple[str, ...]]:
    """Return the multi-word vocabulary keys split into normalized word tuples.

    Vocabulary keys are stored lowercased exactly as the user selected them, e.g.
    ``"a little bit"`` or ``"take, off"``. Splitting them into their word tokens is
    what lets the subtitle renderers underline every word of a saved phrase instead
    of only single saved words. Longer phrases come first so they win over shorter
    phrases sharing the same prefix.
    """
    phrases: list[tuple[str, ...]] = []
    for key in saved_words:
        if not key or not isinstance(key, str):
            continue
        parts = tuple(phrase_word_parts(key))
        if len(parts) >= 2:
            phrases.append(parts)
    phrases.sort(key=len, reverse=True)
    return phrases


def phrase_span_runs(
    words: Sequence[str], phrases: Sequence[tuple[str, ...]]
) -> list[list[int]]:
    """Return the consecutive word runs covered by saved phrases (longest match first)."""
    runs: list[list[int]] = []
    if not words or not phrases:
        return runs
    total = len(words)
    idx = 0
    while idx < total:
        for parts in phrases:
            size = len(parts)
            if size > total - idx:
                continue
            if all(words[idx + offset] == part for offset, part in enumerate(parts)):
                runs.append(list(range(idx, idx + size)))
                idx += size - 1
                break
        idx += 1
    return runs


def phrase_span_indices(
    words: Sequence[str], phrases: Sequence[tuple[str, ...]]
) -> set[int]:
    """Return the indices of ``words`` covered by any saved phrase occurrence."""
    marked: set[int] = set()
    for run in phrase_span_runs(words, phrases):
        marked.update(run)
    return marked
