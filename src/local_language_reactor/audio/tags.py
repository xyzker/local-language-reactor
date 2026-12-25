"""Read embedded audio tags, with legacy-codepage decoding for WAV RIFF INFO.

FFmpeg/libmpv expose WAV ``LIST/INFO`` fields as raw bytes and may decode them as
Big5/Latin-1, which turns a GBK-tagged file like ``柴田淳 / 夢`` into mojibake.  Windows
rippers commonly write RIFF INFO in the system ANSI code page (GBK, Shift-JIS, Big5,
EUC-KR).  This module parses the small ``LIST INFO`` chunk directly and picks the
candidate encoding that best matches the file path / filename, then falls back to the
usual encodings.
"""

from __future__ import annotations

import re
from pathlib import Path

_RIFF_INFO_KEYS = {
    b"INAM": "title",
    b"IART": "artist",
    b"IPRD": "album",
    b"ITRK": "track",
    b"IGNR": "genre",
    b"ICMT": "comment",
    b"ICOP": "copyright",
    b"ISFT": "encoder",
    b"IENG": "engineer",
    b"IAAR": "album_artist",
    b"ISBJ": "subject",
}
_TRACK_PREFIX_RE = re.compile(r"^\s*\d{1,3}[\s._-]+")


def read_audio_tags(path: str | Path) -> dict[str, str]:
    """Return normalized embedded tags for an audio file (currently WAV RIFF INFO)."""
    p = Path(path)
    if p.suffix.lower() not in (".wav", ".wave"):
        return {}
    return _read_riff_info(p)


def _read_riff_info(path: Path) -> dict[str, str]:
    try:
        with path.open("rb") as handle:
            header = handle.read(12)
            if len(header) < 12 or header[:4] not in (b"RIFF", b"RF64") or header[8:12] != b"WAVE":
                return {}
            while True:
                chunk_header = handle.read(8)
                if len(chunk_header) < 8:
                    break
                chunk_id = chunk_header[:4]
                size = int.from_bytes(chunk_header[4:8], "little")
                if chunk_id == b"LIST" and size >= 4:
                    if size > 1_000_000:
                        handle.seek(size + (size & 1), 1)
                        continue
                    payload = handle.read(size)
                    if len(payload) < 4:
                        break
                    if payload[:4] == b"INFO":
                        tags = _decode_info_values(_parse_info_chunks(payload[4:]), path)
                        if tags:
                            return tags
                    if size & 1:
                        handle.seek(1, 1)
                else:
                    if chunk_id == b"data":
                        break
                    handle.seek(size + (size & 1), 1)
    except OSError:
        return {}
    return {}


def _parse_info_chunks(payload: bytes) -> dict[str, bytes]:
    raw: dict[str, bytes] = {}
    pos = 0
    total = len(payload)
    while pos + 8 <= total:
        chunk_id = payload[pos : pos + 4]
        size = int.from_bytes(payload[pos + 4 : pos + 8], "little")
        pos += 8
        if pos + size > total:
            break
        value = payload[pos : pos + size]
        pos += size + (size & 1)
        key = _RIFF_INFO_KEYS.get(chunk_id)
        if key is None or not value:
            continue
        value = value.split(b"\x00", 1)[0].strip()
        if value:
            raw[key] = value
    return raw


def _path_context(path: Path) -> str:
    parts = [part for part in path.parts if part]
    stem = path.stem
    clean_stem = _TRACK_PREFIX_RE.sub("", stem).replace("_", " ").strip()
    parts.append(stem)
    parts.append(clean_stem)
    return " ".join(parts).casefold()


def _decode_with(raw: dict[str, bytes], encoding: str) -> dict[str, str] | None:
    out: dict[str, str] = {}
    for key, value in raw.items():
        try:
            text = value.decode(encoding)
        except (UnicodeDecodeError, LookupError):
            return None
        text = text.replace("\x00", "").strip()
        if text:
            out[key] = text
    return out or None


def _score_decoded(tags: dict[str, str], context: str) -> float:
    score = 0.0
    context_has_kana = any("\u3040" <= ch <= "\u30ff" for ch in context)
    for value in tags.values():
        text = value.strip()
        if not text:
            continue
        folded = text.casefold()
        if len(folded) >= 2 and folded in context:
            score += 24.0
        else:
            chars = [ch for ch in folded if not ch.isspace() and ch not in "·-_,.()[]（）【】"]
            if chars:
                overlap = sum(1 for ch in chars if ch in context)
                score += 4.0 * overlap / len(chars)
        if any(ord(ch) < 32 for ch in text) or "\ufffd" in text:
            score -= 30.0
        kana = sum(1 for ch in text if "\u3040" <= ch <= "\u30ff")
        if kana and context_has_kana:
            score += 5.0
    return score


def _decode_info_values(raw: dict[str, bytes], path: Path) -> dict[str, str]:
    if not raw:
        return {}
    # UTF-8 is unambiguous when every field decodes cleanly.
    for encoding in ("utf-8-sig", "utf-8"):
        decoded = _decode_with(raw, encoding)
        if decoded is not None:
            return decoded

    candidates: list[tuple[str, dict[str, str]]] = []
    for encoding in ("gb18030", "cp932", "big5", "euc_kr", "latin1"):
        decoded = _decode_with(raw, encoding)
        if decoded is not None:
            candidates.append((encoding, decoded))
    if not candidates:
        # Last-resort per-field decoding through the project's robust decoder.
        from local_language_reactor.subtitles.parser import decode_subtitle_bytes

        return {
            key: decode_subtitle_bytes(value).strip()
            for key, value in raw.items()
            if decode_subtitle_bytes(value).strip()
        }

    context = _path_context(path)
    # Prefer candidates that match the path; ties keep the earlier (more common) encoding.
    best_encoding, best_tags = max(
        candidates,
        key=lambda item: (_score_decoded(item[1], context), -candidates.index(item)),
    )
    return best_tags
