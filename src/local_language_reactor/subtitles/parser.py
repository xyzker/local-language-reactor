"""Subtitle file parsing, encoding detection, bilingual splitting, local discovery, and saving."""

from __future__ import annotations

import html
import re
from pathlib import Path

import pysubs2
from charset_normalizer import from_bytes

from local_language_reactor.dictionary.japanese import KANA_RE, is_japanese_text
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleTrack

SUBTITLE_EXTENSIONS = (".srt", ".ass", ".ssa", ".vtt", ".sub")
LYRIC_EXTENSIONS = (".lrc",)
SIDECAR_SUBTITLE_EXTENSIONS = SUBTITLE_EXTENSIONS + LYRIC_EXTENSIONS
ASS_OVERRIDE_RE = re.compile(r"\{[^}]*\}")
HTML_TAG_RE = re.compile(r"<[^>]+>")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf]")
LATIN_RE = re.compile(r"[A-Za-z]")


def _is_chinese_only_line(line: str) -> bool:
    """A line mostly written in Han characters with no kana/Latin (Chinese translation line)."""
    return bool(CJK_RE.search(line)) and not LATIN_RE.search(line) and not KANA_RE.search(line)


def decode_subtitle_bytes(raw: bytes) -> str:
    """Decode raw subtitle file bytes cleanly across UTF-8, UTF-16, GB18030, and Big5."""
    if raw.startswith(b"\xef\xbb\xbf"):
        return raw.decode("utf-8-sig", errors="replace")
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16", errors="replace")

    for enc in ("utf-8", "gb18030"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            pass

    best = from_bytes(raw).best()
    if best is not None:
        return str(best)
    return raw.decode("utf-8", errors="replace")


def clean_subtitle_line(raw: str) -> str:
    """Normalize ASS/VTT/SRT markup while preserving line breaks."""
    text = str(raw or "")
    text = text.replace("\\N", "\n").replace("\\n", "\n").replace("\\h", " ")
    text = ASS_OVERRIDE_RE.sub("", text)
    text = HTML_TAG_RE.sub("", text)
    text = html.unescape(text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in text.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def split_bilingual_lines(cleaned: str) -> tuple[str, str]:
    """Separate bilingual cues into `(original_text, chinese_text)` when both are present.

    Handles English + Chinese (the original use) and Japanese + Chinese.  Japanese is
    distinguished by kana; Chinese translation lines are Han-only without kana.  For
    kana-less Japanese lines that appear *before* the first kana line, they are treated as
    part of the Japanese original rather than as a Chinese translation.
    """
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    if not lines:
        return "", ""
    if len(lines) == 1:
        return lines[0], ""

    kana_indices = [i for i, ln in enumerate(lines) if KANA_RE.search(ln)]
    if kana_indices:
        first_kana = kana_indices[0]
        ja_lines: list[str] = []
        zh_lines: list[str] = []
        for i, ln in enumerate(lines):
            if KANA_RE.search(ln):
                ja_lines.append(ln)
            elif _is_chinese_only_line(ln) or (CJK_RE.search(ln) and not LATIN_RE.search(ln)):
                if i < first_kana:
                    ja_lines.append(ln)
                else:
                    zh_lines.append(ln)
            else:
                ja_lines.append(ln)
        primary = "".join(ja_lines)
        secondary = " ".join(zh_lines)
        return primary, secondary

    en_lines: list[str] = []
    cn_lines: list[str] = []
    for ln in lines:
        has_cjk = bool(CJK_RE.search(ln))
        has_latin = bool(LATIN_RE.search(ln))
        if has_cjk and not has_latin:
            cn_lines.append(ln)
        elif has_cjk and len(CJK_RE.findall(ln)) >= len(LATIN_RE.findall(ln)):
            cn_lines.append(ln)
        else:
            en_lines.append(ln)

    if en_lines and cn_lines:
        return " ".join(en_lines), " ".join(cn_lines)
    return " ".join(lines), ""


def cue_is_bilingual(cue: SubtitleCue) -> bool:
    """Return True when one cue carries both original (EN/JA) and Chinese text."""
    text = cue.text or ""
    secondary = cue.secondary_text or ""
    if secondary and CJK_RE.search(secondary) and (LATIN_RE.search(text) or KANA_RE.search(text)):
        return True
    return bool(CJK_RE.search(text) and LATIN_RE.search(text))


def bilingual_cue_ratio(cues: list[SubtitleCue]) -> float:
    """Fraction of cues that pair an English line with a Chinese line (0.0-1.0)."""
    if not cues:
        return 0.0
    return sum(1 for cue in cues if cue_is_bilingual(cue)) / len(cues)


def parse_subtitle_text(content: str, fmt: str | None = None) -> list[SubtitleCue]:
    """Parse subtitle file content (.srt/.ass/.vtt/etc.) into ordered SubtitleCue list."""
    cleaned_content = content.lstrip("\ufeff")
    subs = pysubs2.SSAFile.from_string(cleaned_content, format_=fmt) if fmt else pysubs2.SSAFile.from_string(cleaned_content)

    cues: list[SubtitleCue] = []
    for ev in subs.events:
        if getattr(ev, "is_comment", False):
            continue
        raw_text = clean_subtitle_line(ev.text)
        if not raw_text:
            continue
        primary, secondary = split_bilingual_lines(raw_text)
        if not primary:
            continue
        start_ms = max(0, int(ev.start))
        end_ms = max(start_ms + 150, int(ev.end))
        cues.append(SubtitleCue(start_ms=start_ms, end_ms=end_ms, text=primary, secondary_text=secondary))

    cues.sort(key=lambda c: (c.start_ms, c.end_ms))
    return _dedupe_adjacent_cues(cues)


def _dedupe_adjacent_cues(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Merge identical consecutive timestamps (common in dual-style ASS subtitles)."""
    if not cues:
        return []
    merged: list[SubtitleCue] = [cues[0]]
    for cue in cues[1:]:
        prev = merged[-1]
        if abs(cue.start_ms - prev.start_ms) <= 80 and abs(cue.end_ms - prev.end_ms) <= 80:
            if cue.text == prev.text:
                if cue.secondary_text and not prev.secondary_text:
                    prev.secondary_text = cue.secondary_text
                continue
            # If one is Chinese-only and one is English/Japanese at exact same timestamp, pair them
            if _is_chinese_only_line(cue.text) and (LATIN_RE.search(prev.text) or KANA_RE.search(prev.text)):
                prev.secondary_text = (prev.secondary_text + " " + cue.text).strip()
                continue
            if _is_chinese_only_line(prev.text) and (LATIN_RE.search(cue.text) or KANA_RE.search(cue.text)):
                prev.secondary_text = prev.text
                prev.text = cue.text
                continue
        merged.append(cue)
    return merged


WHISPER_FILENAME_TAG = ".whisper."


def max_plausible_cue_duration_ms(text: str) -> int:
    """Generous upper bound for how long a cue's text can reasonably stay on screen.

    Slow ballad lines can easily take 10-14 seconds even with a short text, so keep
    at least 12 seconds before clamping; only truly stretched segments (usually
    hallucinations spanning a whole 30s Whisper window) get shortened.
    """
    compact = re.sub(r"\s+", "", text or "")
    return max(12_000, min(30_000, 3_000 + 700 * len(compact)))


def clamp_long_cue_durations(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """Cap over-long cue end times while leaving normal cues untouched.

    Whisper's VAD-filtered timestamps can stretch a single short segment across many
    minutes (e.g. a line sung before a long instrumental break), which used to leave
    that line displayed until the next cue. Clamping generated cues to a text-length
    based maximum keeps the subtitle on screen only while its words could be spoken;
    very long spans in existing `.whisper.*.srt` files are repaired the same way.
    """
    if not cues:
        return cues
    clamped: list[SubtitleCue] = []
    for idx, cue in enumerate(cues):
        start = max(0, int(cue.start_ms))
        end = max(start + 150, int(cue.end_ms))
        limit = start + max_plausible_cue_duration_ms(cue.text)
        if idx + 1 < len(cues):
            next_start = int(cues[idx + 1].start_ms)
            if next_start > start:
                limit = min(limit, next_start)
        if end > limit:
            end = max(start + 150, limit)
        if start != cue.start_ms or end != cue.end_ms:
            clamped.append(
                SubtitleCue(
                    start_ms=start,
                    end_ms=end,
                    text=cue.text,
                    secondary_text=cue.secondary_text,
                )
            )
        else:
            clamped.append(cue)
    return clamped


def load_subtitle_file(path: str | Path) -> list[SubtitleCue]:
    """Read and parse a local subtitle or LRC lyric file with encoding auto-detection."""
    p = Path(path)
    raw = p.read_bytes()
    text = decode_subtitle_bytes(raw)
    ext = p.suffix.lower().lstrip(".")
    if ext == "lrc":
        from local_language_reactor.subtitles.lyrics import parse_lrc_text

        return parse_lrc_text(text)
    fmt = ext if ext in {"srt", "ass", "ssa", "vtt", "sub", "tmp"} else None
    try:
        cues = parse_subtitle_text(text, fmt=fmt)
    except Exception:
        cues = parse_subtitle_text(text, fmt=None)
    if WHISPER_FILENAME_TAG in p.name.lower():
        cues = clamp_long_cue_durations(cues)
    return cues


def save_subtitle_file(cues: list[SubtitleCue], path: str | Path, include_secondary: bool = True) -> Path:
    """Export cues to a UTF-8 `.srt` (or `.ass`/`.vtt`) file."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    subs = pysubs2.SSAFile()
    for cue in cues:
        text = cue.text
        if include_secondary and cue.secondary_text:
            text = f"{cue.text}\n{cue.secondary_text}"
        subs.events.append(pysubs2.SSAEvent(start=int(cue.start_ms), end=int(cue.end_ms), text=text))

    ext = p.suffix.lower().lstrip(".") or "srt"
    if ext not in {"srt", "ass", "ssa", "vtt"}:
        ext = "srt"
    subs.save(str(p), encoding="utf-8", format_=ext)
    return p


def discover_local_subtitles(video_path: str | Path) -> list[SubtitleTrack]:
    """Find matching sidecar subtitles/lyrics alongside the media or in Subs/Lyrics dirs."""
    vp = Path(video_path)
    if not vp.exists():
        return []

    stem_lower = vp.stem.lower()
    search_dirs = [
        vp.parent,
        vp.parent / "Subs",
        vp.parent / "Subtitles",
        vp.parent / "subs",
        vp.parent / "Lyrics",
        vp.parent / "lyrics",
    ]
    tracks: list[SubtitleTrack] = []
    seen_paths: set[Path] = set()

    for directory in search_dirs:
        if not directory.is_dir():
            continue
        for candidate in sorted(directory.iterdir()):
            if (
                not candidate.is_file()
                or candidate.suffix.lower() not in SIDECAR_SUBTITLE_EXTENSIONS
            ):
                continue
            resolved = candidate.resolve()
            if resolved in seen_paths:
                continue
            cand_lower = candidate.stem.lower()
            is_match = (
                directory == vp.parent
                and (cand_lower == stem_lower or cand_lower.startswith(stem_lower + "."))
            ) or (directory != vp.parent and (stem_lower in cand_lower or len(list(directory.iterdir())) <= 6))
            if is_match:
                seen_paths.add(resolved)
                try:
                    cues = load_subtitle_file(resolved)
                except Exception:
                    continue
                if cues:
                    is_lyric = candidate.suffix.lower() in LYRIC_EXTENSIONS
                    lang = _guess_language_from_name(candidate.name)
                    if is_lyric and lang not in ("en", "ja"):
                        lang = detect_language_from_cues(cues)
                    tracks.append(
                        SubtitleTrack(
                            track_id=f"file:{resolved}",
                            title=f"{'歌词' if is_lyric else '本地'} · {candidate.name}",
                            language=lang,
                            source="lyrics" if is_lyric else "external",
                            file_path=str(resolved),
                            cues=cues,
                        )
                    )
    return tracks


def _guess_language_from_name(filename: str) -> str:
    lower = filename.lower()
    if any(tag in lower for tag in (".ja", "_ja", ".jpn", "_jpn", "japanese", "日本語", "日语", "日字")):
        return "ja"
    if any(tag in lower for tag in (".en", "_en", "eng", "english")):
        return "en"
    if any(tag in lower for tag in (".zh", ".chs", ".cht", "chi", "chn", "中英", "双语")):
        return "bilingual"
    return "unknown"


def detect_language_from_cues(cues: list[SubtitleCue]) -> str:
    """Detect whether a parsed subtitle list is English or Japanese from its text."""
    if not cues:
        return "en"
    sample = " ".join((cue.text or "") for cue in cues[:80])[:5000]
    return "ja" if is_japanese_text(sample) else "en"

