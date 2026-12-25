"""Language-aware subtitle tokenizer for English words and Japanese segmenter words.

English subtitles are whitespace separated (with contractions/hyphens kept together).
Japanese subtitles have no spaces, so words come from `dictionary.japanese` (fugashi when
installed, otherwise a script-run scanner plus conjugated-kana-tail re-joining).  Every helper
takes an optional ``lang`` argument (``"en"`` / ``"ja"`` / ``"auto"``) and defaults to English so
existing English-only call sites keep working.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from local_language_reactor.dictionary import japanese as ja

WORD_RE = re.compile(r"([A-Za-z]+(?:['’][A-Za-z]+)*(?:-[A-Za-z]+)*)")


@dataclass(frozen=True, slots=True)
class Token:
    """Represents a piece of subtitle text (either an interactive word or plain text)."""

    kind: str  # "word" | "text"
    value: str
    normalized: str = ""


def normalize_lang(lang: str | None) -> str:
    """Normalize a language setting; 'auto' is resolved by the caller from text content."""
    value = str(lang or "en").strip().lower()
    if value in ("ja", "jp", "jpn", "japanese", "日本語", "日"):
        return "ja"
    if value in ("auto", ""):
        return "auto"
    return "en"


def resolve_text_language(text: str, lang: str | None = "en") -> str:
    """Resolve the language used to tokenize ``text`` for an explicit or auto language."""
    normalized = normalize_lang(lang)
    if normalized == "auto":
        return ja.detect_text_language(text)
    return normalized


def normalize_lookup_word(raw: str) -> str:
    """Normalize a raw English token into a dictionary lookup key."""
    if not raw or not isinstance(raw, str):
        return ""
    cleaned = raw.replace("’", "'")
    cleaned = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", cleaned)
    return cleaned.lower()


def normalize_lookup_word_for_lang(raw: str, lang: str | None = None) -> str:
    """Normalize a token for the given language ('ja' keeps Japanese script)."""
    normalized = normalize_lang(lang) if lang not in (None, "auto") else (
        "ja" if ja.is_japanese_text(raw) else "en"
    )
    if normalized == "ja":
        return ja.normalize_word(raw)
    return normalize_lookup_word(raw)


def _tokenize_english(text: str) -> list[Token]:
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


def _tokenize_japanese(text: str) -> list[Token]:
    tokens: list[Token] = []
    for segment in ja.segment_words(text):
        value = segment.text
        if not value:
            continue
        if segment.word:
            normalized = ja.normalize_word(value)
            if normalized:
                tokens.append(Token(kind="word", value=value, normalized=normalized))
            else:
                tokens.append(Token(kind="text", value=value))
        else:
            tokens.append(Token(kind="text", value=value))
    return tokens


def tokenize_text(text: str, lang: str | None = "en") -> list[Token]:
    """Split subtitle text into interactive word tokens and plain punctuation/space tokens."""
    if not text or not isinstance(text, str):
        return []
    if resolve_text_language(text, lang) == "ja":
        return _tokenize_japanese(text)
    return _tokenize_english(text)


def phrase_word_parts(text: str, lang: str | None = None) -> list[str]:
    """Split a phrase into its normalized lookup words (punctuation is ignored)."""
    if not text or not isinstance(text, str):
        return []
    resolved = "ja" if ja.is_japanese_text(text) else "en" if lang in (None, "auto") else normalize_lang(lang)
    if resolved == "ja":
        return ja.split_words(text)
    parts: list[str] = []
    for match in WORD_RE.finditer(text):
        word = normalize_lookup_word(match.group(1))
        if word:
            parts.append(word)
    return parts


def count_phrase_words(text: str, lang: str | None = None) -> int:
    """Count the word tokens in a phrase for the given (or auto-detected) language."""
    if not text or not isinstance(text, str):
        return 0
    resolved = "ja" if ja.is_japanese_text(text) else "en" if lang in (None, "auto") else normalize_lang(lang)
    if resolved == "ja":
        return ja.count_words(text)
    return len(WORD_RE.findall(text))


def saved_phrase_parts(
    saved_words: Iterable[str], lang: str | None = None
) -> list[tuple[str, ...]]:
    """Return the multi-word vocabulary keys split into normalized word tuples.

    Vocabulary keys are stored lowercased exactly as the user selected them, e.g.
    ``"a little bit"``, ``"take, off"``, or ``"食べてみる"``. Splitting them into their word
    tokens is what lets the subtitle renderers underline every word of a saved phrase instead
    of only single saved words. Longer phrases come first so they win over shorter phrases
    sharing the same prefix.  When ``lang`` is None each key's language is auto-detected, so
    mixed English/Japanese vocabulary books work when switching subtitle languages.
    """
    phrases: list[tuple[str, ...]] = []
    for key in saved_words:
        if not key or not isinstance(key, str):
            continue
        if lang in (None, "auto"):
            parts = phrase_word_parts(key)
        else:
            parts = phrase_word_parts(key, lang)
        if len(parts) >= 2:
            phrases.append(tuple(parts))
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
