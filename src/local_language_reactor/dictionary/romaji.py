"""Convert Japanese kana readings to Hepburn-style romaji for display."""

from __future__ import annotations

import re

_KANA_RE = re.compile(r"[\u3040-\u30ff\u31f0-\u31ff]")

_BASE_ROMAJI = {
    "あ": "a",
    "い": "i",
    "う": "u",
    "え": "e",
    "お": "o",
    "か": "ka",
    "き": "ki",
    "く": "ku",
    "け": "ke",
    "こ": "ko",
    "さ": "sa",
    "し": "shi",
    "す": "su",
    "せ": "se",
    "そ": "so",
    "た": "ta",
    "ち": "chi",
    "つ": "tsu",
    "て": "te",
    "と": "to",
    "な": "na",
    "に": "ni",
    "ぬ": "nu",
    "ね": "ne",
    "の": "no",
    "は": "ha",
    "ひ": "hi",
    "ふ": "fu",
    "へ": "he",
    "ほ": "ho",
    "ま": "ma",
    "み": "mi",
    "む": "mu",
    "め": "me",
    "も": "mo",
    "や": "ya",
    "ゆ": "yu",
    "よ": "yo",
    "ら": "ra",
    "り": "ri",
    "る": "ru",
    "れ": "re",
    "ろ": "ro",
    "わ": "wa",
    "ゐ": "wi",
    "ゑ": "we",
    "を": "o",
    "ん": "n",
    "が": "ga",
    "ぎ": "gi",
    "ぐ": "gu",
    "げ": "ge",
    "ご": "go",
    "ざ": "za",
    "じ": "ji",
    "ず": "zu",
    "ぜ": "ze",
    "ぞ": "zo",
    "だ": "da",
    "ぢ": "ji",
    "づ": "zu",
    "で": "de",
    "ど": "do",
    "ば": "ba",
    "び": "bi",
    "ぶ": "bu",
    "べ": "be",
    "ぼ": "bo",
    "ぱ": "pa",
    "ぴ": "pi",
    "ぷ": "pu",
    "ぺ": "pe",
    "ぽ": "po",
    "ゔ": "vu",
    "ゕ": "ka",
    "ゖ": "ke",
    "ぁ": "a",
    "ぃ": "i",
    "ぅ": "u",
    "ぇ": "e",
    "ぉ": "o",
    "ゃ": "ya",
    "ゅ": "yu",
    "ょ": "yo",
    "ゎ": "wa",
}

_DIGRAPH_ROMAJI = {
    "きゃ": "kya",
    "きゅ": "kyu",
    "きょ": "kyo",
    "しゃ": "sha",
    "しゅ": "shu",
    "しょ": "sho",
    "ちゃ": "cha",
    "ちゅ": "chu",
    "ちょ": "cho",
    "にゃ": "nya",
    "にゅ": "nyu",
    "にょ": "nyo",
    "ひゃ": "hya",
    "ひゅ": "hyu",
    "ひょ": "hyo",
    "みゃ": "mya",
    "みゅ": "myu",
    "みょ": "myo",
    "りゃ": "rya",
    "りゅ": "ryu",
    "りょ": "ryo",
    "ぎゃ": "gya",
    "ぎゅ": "gyu",
    "ぎょ": "gyo",
    "じゃ": "ja",
    "じゅ": "ju",
    "じょ": "jo",
    "びゃ": "bya",
    "びゅ": "byu",
    "びょ": "byo",
    "ぴゃ": "pya",
    "ぴゅ": "pyu",
    "ぴょ": "pyo",
    "しぇ": "she",
    "じぇ": "je",
    "ちぇ": "che",
    "うぃ": "wi",
    "うぇ": "we",
    "うぉ": "wo",
    "いぇ": "ye",
    "ふぁ": "fa",
    "ふぃ": "fi",
    "ふぇ": "fe",
    "ふぉ": "fo",
    "ふゅ": "fyu",
    "てぃ": "ti",
    "とぅ": "tu",
    "でぃ": "di",
    "どぅ": "du",
    "つぁ": "tsa",
    "つぃ": "tsi",
    "つぇ": "tse",
    "つぉ": "tso",
    "ゔぁ": "va",
    "ゔぃ": "vi",
    "ゔぇ": "ve",
    "ゔぉ": "vo",
    "くぁ": "kwa",
    "くぃ": "kwi",
    "くぇ": "kwe",
    "くぉ": "kwo",
    "ぐぁ": "gwa",
    "ぐぃ": "gwi",
    "ぐぇ": "gwe",
    "ぐぉ": "gwo",
}

# Single-kana particles are read differently from their base kana.
_KANA_WORD_OVERRIDES = {
    "は": "wa",
    "へ": "e",
    "を": "o",
}

# Whole-word readings whose final は is pronounced "wa".
_READING_OVERRIDES = {
    "こんにちは": "konnichiwa",
    "こんばんは": "konbanwa",
}

_VOWELS = "aeiou"


def contains_kana(text: str) -> bool:
    return bool(_KANA_RE.search(str(text or "")))


def _to_hiragana(text: str) -> str:
    out: list[str] = []
    for ch in text:
        code = ord(ch)
        if 0x30A1 <= code <= 0x30F6:
            out.append(chr(code - 0x60))
        else:
            out.append(ch)
    return "".join(out)


def _token_at(hira: str, index: int) -> tuple[str, int]:
    if index + 1 < len(hira):
        pair = hira[index : index + 2]
        if pair in _DIGRAPH_ROMAJI:
            return _DIGRAPH_ROMAJI[pair], index + 2
    ch = hira[index]
    return _BASE_ROMAJI.get(ch, ch), index + 1


def _last_vowel(romaji: str) -> str:
    for ch in reversed(romaji):
        if ch in _VOWELS:
            return ch
    return ""


def kana_to_romaji(text: str) -> str:
    """Romanize kana using Hepburn-style spelling (e.g. たべる -> taberu)."""
    raw = str(text or "")
    if not raw or not contains_kana(raw):
        return raw
    hira = _to_hiragana(raw)
    out: list[str] = []
    last_vowel = ""
    i = 0
    while i < len(hira):
        ch = hira[i]
        if ch == "っ":
            next_romaji, _ = _token_at(hira, i + 1) if i + 1 < len(hira) else ("", i + 1)
            if next_romaji:
                if next_romaji.startswith("ch"):
                    out.append("t")
                elif next_romaji[0].isalpha() and next_romaji[0] not in _VOWELS:
                    out.append(next_romaji[0])
            last_vowel = ""
            i += 1
            continue
        if ch == "ー":
            if last_vowel:
                out.append(last_vowel)
            i += 1
            continue
        if ch == "ん":
            next_romaji, _ = _token_at(hira, i + 1) if i + 1 < len(hira) else ("", i + 1)
            if next_romaji and next_romaji[0] in _VOWELS + "y":
                out.append("n'")
            else:
                out.append("n")
            last_vowel = ""
            i += 1
            continue
        romaji, next_i = _token_at(hira, i)
        out.append(romaji)
        last_vowel = _last_vowel(romaji) if romaji != ch else ""
        i = next_i
    return "".join(out)


def format_reading_with_romaji(reading: str, word: str = "") -> str:
    """Format a Japanese kana reading with romaji, leaving non-kana text untouched."""
    r = str(reading or "").strip()
    if not r or not contains_kana(r):
        return r
    w = str(word or "").strip()
    if w and w == r and w in _KANA_WORD_OVERRIDES:
        romaji = _KANA_WORD_OVERRIDES[w]
    elif r in _READING_OVERRIDES:
        romaji = _READING_OVERRIDES[r]
    else:
        romaji = kana_to_romaji(r)
    if not romaji or romaji == r:
        return r
    return f"{r} ({romaji})"


__all__ = [
    "contains_kana",
    "format_reading_with_romaji",
    "kana_to_romaji",
]
