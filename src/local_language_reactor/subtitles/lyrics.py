"""Synchronized lyrics (LRC) parsing, lyric-source search, and bilingual LRC merging.

Lyrics are ordinary timed cues once parsed, so the player can show them with the same
interactive subtitle overlay (word lookup, phrase drag, A/S/D navigation, calibration,
sidebar transcript, and Whisper-style translation).  Online lyrics are fetched from
two public/keyless endpoints:

* NetEase Cloud Music's public web API (search + LRC + optional Chinese translation)
* LRCLIB (https://lrclib.net, an open community lyrics database with synced LRC)
"""

from __future__ import annotations

import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote

import httpx

from local_language_reactor.subtitles.models import SubtitleCue
from local_language_reactor.subtitles.parser import (
    _is_chinese_only_line,
    clean_subtitle_line,
    decode_subtitle_bytes,
    max_plausible_cue_duration_ms,
    split_bilingual_lines,
)

USER_AGENT = "LocalLanguageReactor/1.1.0 (local desktop player)"
NETEASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Referer": "https://music.163.com/",
    "Accept": "application/json, text/plain, */*",
}
LRCLIB_HEADERS = {"User-Agent": USER_AGENT}

_LRC_TS_RE = re.compile(r"\[(\d{1,4}):(\d{1,2})(?:[.:](\d{1,3}))?\]")
_LRC_META_RE = re.compile(r"^\[([A-Za-z#][A-Za-z0-9#_-]*):(.*)\]\s*$")
_LRC_WORD_TAG_RE = re.compile(r"<\d{1,4}:\d{1,2}(?:[.:]\d{1,3})?>")
_SAFE_FILENAME_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_NOISE_BRACKET_RE = re.compile(
    r"[\(\（\[【][^\)\）\]】]*(?:official|lyrics?|audio|video|\bmv\b|\bhq\b|\bhd\b|4k|1080p|720p|"
    r"flac|mp3|320kbps|lossless|remaster(?:ed)?|高音[质質]|无[损損]|完整版|官方|中字|中文字幕|动态歌词)"
    r"[^\)\）\]】]*[\)\）\]】]",
    re.IGNORECASE,
)
_KEYWORD_NOISE_RE = re.compile(
    r"(?:\b(?:official\s+(?:video|audio|mv)|lyric\s+video|audio|mv|hq|hd|4k|flac|mp3|320kbps)\b|"
    r"高音[质質]|无[损損]|完整版|官方|中文字幕|中字)",
    re.IGNORECASE,
)
_TRACK_PREFIX_RE = re.compile(r"^\s*(?:\d{1,3}[\s._-]+|track[\s._-]*\d+[\s._-]+)", re.IGNORECASE)


@dataclass(slots=True)
class LyricSearchResult:
    """Normalized metadata for a downloadable synchronized lyric candidate."""

    provider: str
    title: str
    artist: str = ""
    album: str = ""
    duration_ms: int = 0
    lyric_id: str = ""
    has_synced: bool = True
    has_translation: bool = False


def _lrc_match_to_ms(match: re.Match[str]) -> int:
    minutes = int(match.group(1))
    seconds = int(match.group(2))
    frac = match.group(3) or ""
    millis = int(frac.ljust(3, "0")[:3]) if frac else 0
    return (minutes * 60 + seconds) * 1000 + millis


def _scan_lrc_line(line: str) -> tuple[list[int], str]:
    """Return all leading ``[mm:ss.xx]`` timestamps and the remaining lyric text."""
    pos = 0
    times: list[int] = []
    n = len(line)
    while True:
        while pos < n and line[pos].isspace():
            pos += 1
        match = _LRC_TS_RE.match(line, pos)
        if match is None:
            break
        times.append(_lrc_match_to_ms(match))
        pos = match.end()
    if not times:
        return [], ""
    return times, line[pos:].strip()


def _clean_lrc_content(raw: str) -> str:
    content = _LRC_WORD_TAG_RE.sub("", raw or "")
    content = clean_subtitle_line(content).replace("\n", " ")
    return re.sub(r"\s+", " ", content).strip()


def parse_lrc_metadata(text: str) -> dict[str, str]:
    """Extract LRC header tags such as ``ti`` (title), ``ar`` (artist), ``al`` (album)."""
    meta: dict[str, str] = {}
    for raw in str(text or "").splitlines():
        line = raw.strip()
        if not line:
            continue
        match = _LRC_META_RE.match(line)
        if match is None:
            continue
        key = match.group(1).strip().lower()
        value = match.group(2).strip()
        if key and value:
            meta[key] = value
    return meta


def load_lrc_metadata(path: str | Path) -> dict[str, str]:
    try:
        raw = Path(path).read_bytes()
    except OSError:
        return {}
    return parse_lrc_metadata(decode_subtitle_bytes(raw))


def parse_lrc_text(text: str, *, duration_ms: int = 0) -> list[SubtitleCue]:
    """Parse an LRC lyric file into timed cues.

    * Supports multiple timestamps on one line (``[00:10.00][01:20.00]Chorus``).
    * Supports the ``[offset:ms]`` global shift (positive shifts lyrics earlier).
    * Strips enhanced karaoke word tags (``<00:12.34>``).
    * Pairs duplicate-timestamp lines into original + Chinese translation (bilingual LRC,
      as produced by NetEase/QQ Music), or falls back to joining them with `` / ``.
    * Cue end times are derived from the next line, capped so a line does not linger
      through long instrumental breaks.
    """
    offset_ms = 0
    entries: list[tuple[int, str]] = []
    for raw in str(text or "").lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line:
            continue
        meta_match = _LRC_META_RE.match(line)
        if meta_match is not None:
            key = meta_match.group(1).strip().lower()
            if key == "offset":
                try:
                    offset_ms = int(float(meta_match.group(2).strip()))
                except (TypeError, ValueError):
                    pass
            continue
        times, content = _scan_lrc_line(line)
        if not times:
            continue
        cleaned = _clean_lrc_content(content)
        if not cleaned:
            continue
        for start_ms in times:
            entries.append((max(0, start_ms - offset_ms), cleaned))

    if not entries:
        return []

    entries.sort(key=lambda item: item[0])
    groups: list[tuple[int, list[str]]] = []
    for start_ms, content in entries:
        if groups and abs(start_ms - groups[-1][0]) <= 20:
            groups[-1][1].append(content)
        else:
            groups.append((start_ms, [content]))

    raw_cues: list[SubtitleCue] = []
    for start_ms, texts in groups:
        unique: list[str] = []
        for item in texts:
            if item and item not in unique:
                unique.append(item)
        if not unique:
            continue
        if len(unique) == 1:
            primary, secondary = unique[0], ""
        else:
            ordered = unique
            if len(unique) == 2:
                cn_idx = [i for i, item in enumerate(unique) if _is_chinese_only_line(item)]
                if len(cn_idx) == 1:
                    orig_idx = 1 - cn_idx[0]
                    ordered = [unique[orig_idx], unique[cn_idx[0]]]
            primary, secondary = split_bilingual_lines("\n".join(ordered))
            if not secondary:
                primary = " / ".join(unique)
        primary = primary.strip()
        if not primary:
            primary = " / ".join(unique)
        raw_cues.append(
            SubtitleCue(
                start_ms=start_ms,
                end_ms=start_ms + 150,
                text=primary,
                secondary_text=secondary.strip(),
            )
        )

    raw_cues.sort(key=lambda cue: cue.start_ms)
    cues: list[SubtitleCue] = []
    for idx, cue in enumerate(raw_cues):
        max_dur = max_plausible_cue_duration_ms(cue.text)
        if idx + 1 < len(raw_cues):
            next_start = raw_cues[idx + 1].start_ms
            end_ms = next_start - 10 if next_start > cue.start_ms else cue.start_ms + 150
            end_ms = min(end_ms, cue.start_ms + max_dur)
        else:
            end_ms = cue.start_ms + max_dur
            if duration_ms > cue.start_ms + 500:
                end_ms = min(end_ms, duration_ms)
        cue.end_ms = max(cue.start_ms + 150, int(end_ms))
        cues.append(cue)
    return cues


def load_lyric_file(path: str | Path, *, duration_ms: int = 0) -> list[SubtitleCue]:
    """Read an LRC file with robust encoding detection and parse it into cues."""
    raw = Path(path).read_bytes()
    return parse_lrc_text(decode_subtitle_bytes(raw), duration_ms=duration_ms)


def _format_lrc_timestamp(ms: int) -> str:
    ms = max(0, int(ms))
    total_sec, millis = divmod(ms, 1000)
    minutes, seconds = divmod(total_sec, 60)
    return f"[{minutes:02d}:{seconds:02d}.{millis:03d}]"


def _translation_entries(text: str) -> list[tuple[int, str]]:
    out: list[tuple[int, str]] = []
    for raw in str(text or "").lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line:
            continue
        times, content = _scan_lrc_line(line)
        if not times:
            continue
        cleaned = _clean_lrc_content(content)
        if not cleaned:
            continue
        for start_ms in times:
            out.append((start_ms, cleaned))
    out.sort(key=lambda item: item[0])
    return out


def merge_lrc_translation(lrc_text: str, translation_text: str) -> str:
    """Return ``lrc_text`` with translation lines inserted at matching timestamps.

    The result is a standard bilingual LRC with duplicate timestamps, which
    :func:`parse_lrc_text` pairs into ``(original, secondary_text)`` cues.  Unmatched or
    identical translation lines are skipped.
    """
    if not str(translation_text or "").strip():
        return str(lrc_text or "")
    translations = _translation_entries(translation_text)
    if not translations:
        return str(lrc_text or "")

    used = [False] * len(translations)
    output: list[str] = []
    for raw in str(lrc_text or "").lstrip("\ufeff").splitlines():
        line = raw.strip()
        if not line:
            continue
        times, content = _scan_lrc_line(line)
        if not times:
            output.append(line)
            continue
        output.append(line)
        original_clean = _clean_lrc_content(content)
        for start_ms in times:
            best_idx = -1
            best_diff = 10**9
            for idx, (tr_ms, tr_text) in enumerate(translations):
                if used[idx] or tr_text == original_clean:
                    continue
                diff = abs(tr_ms - start_ms)
                if diff <= 120 and diff < best_diff:
                    best_idx = idx
                    best_diff = diff
            if best_idx >= 0:
                used[best_idx] = True
                output.append(_format_lrc_timestamp(start_ms) + translations[best_idx][1])
    return "\n".join(output)


def guess_lyric_query(path: str | Path | None, metadata: dict[str, Any] | None = None) -> str:
    """Build a search query from media metadata or a song filename."""
    meta = {str(k).strip().lower(): str(v or "").strip() for k, v in (metadata or {}).items()}
    title = meta.get("title") or meta.get("song") or meta.get("track") or ""
    artist = (
        meta.get("artist")
        or meta.get("album_artist")
        or meta.get("albumartist")
        or meta.get("author")
        or ""
    )
    if title:
        if artist and artist.lower() not in title.lower():
            return f"{artist} {title}".strip()
        return title
    if path is None:
        return ""
    stem = Path(path).stem.replace("_", " ")
    stem = _TRACK_PREFIX_RE.sub("", stem)
    stem = _NOISE_BRACKET_RE.sub(" ", stem)
    stem = _KEYWORD_NOISE_RE.sub(" ", stem)
    stem = re.sub(r"\s+", " ", stem).strip(" -._")
    return stem


def _sanitize_lyric_filename(name: str) -> str:
    clean = _SAFE_FILENAME_RE.sub("_", str(name or "")).strip(" .")
    return clean[:120] or "lyrics"


class LyricSearcher:
    """Search and download synchronized lyrics from NetEase Cloud Music and LRCLIB."""

    def __init__(self, timeout: float = 12.0) -> None:
        self._client = httpx.Client(
            timeout=float(timeout),
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )

    def close(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    def _get_json(
        self,
        url: str,
        *,
        params: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> Any:
        resp = self._client.get(url, params=params, headers=headers)
        status = getattr(resp, "status_code", 200)
        if status >= 400:
            raise RuntimeError(f"HTTP {status}")
        return resp.json()

    # -------------------- Search --------------------
    def search(
        self,
        query: str,
        provider: str = "auto",
    ) -> tuple[list[LyricSearchResult], list[str]]:
        """Search lyric candidates. ``provider`` is ``auto`` / ``netease`` / ``lrclib``."""
        clean = str(query or "").strip()
        if not clean:
            return [], []
        provider = str(provider or "auto").strip().lower()
        if provider == "netease":
            choices = [("网易云音乐", self._search_netease)]
        elif provider == "lrclib":
            choices = [("LRCLIB", self._search_lrclib)]
        else:
            choices = [("网易云音乐", self._search_netease), ("LRCLIB", self._search_lrclib)]

        results: list[LyricSearchResult] = []
        notes: list[str] = []
        with ThreadPoolExecutor(max_workers=len(choices)) as pool:
            futures = [(label, pool.submit(fn, clean)) for label, fn in choices]

        for label, future in futures:
            try:
                items = future.result()
            except Exception as exc:
                notes.append(f"{label}失败: {exc}")
                continue
            if items:
                results.extend(items)
                notes.append(f"{label} {len(items)} 条")
            else:
                notes.append(f"{label} 0 条")
        return results, notes

    def _search_netease(self, query: str) -> list[LyricSearchResult]:
        requests = (
            (
                "https://music.163.com/api/cloudsearch/pc",
                {"s": query, "type": 1, "limit": 15, "offset": 0},
            ),
            (
                "https://music.163.com/api/search/get/web",
                {"s": query, "type": 1, "limit": 15, "offset": 0},
            ),
        )
        last_error: Exception | None = None
        for url, params in requests:
            try:
                data = self._get_json(url, params=params, headers=NETEASE_HEADERS)
            except Exception as exc:
                last_error = exc
                continue
            result = data.get("result") if isinstance(data, dict) else None
            songs = (result or {}).get("songs") if isinstance(result, dict) else None
            if not songs:
                continue
            out: list[LyricSearchResult] = []
            seen: set[str] = set()
            for song in songs:
                if not isinstance(song, dict):
                    continue
                song_id = str(song.get("id") or "").strip()
                title = str(song.get("name") or "").strip()
                if not song_id or not title or song_id in seen:
                    continue
                seen.add(song_id)
                artists_raw = song.get("ar") or song.get("artists") or []
                artist_names = []
                for artist in artists_raw if isinstance(artists_raw, list) else []:
                    if isinstance(artist, dict):
                        name = str(artist.get("name") or "").strip()
                        if name:
                            artist_names.append(name)
                album_obj = song.get("al") or song.get("album") or {}
                album = str(album_obj.get("name") or "").strip() if isinstance(album_obj, dict) else ""
                duration = song.get("dt") or song.get("duration") or 0
                try:
                    duration_ms = int(duration)
                except (TypeError, ValueError):
                    duration_ms = 0
                out.append(
                    LyricSearchResult(
                        provider="网易云音乐",
                        title=title,
                        artist=" / ".join(artist_names),
                        album=album,
                        duration_ms=duration_ms,
                        lyric_id=song_id,
                        has_synced=True,
                    )
                )
            if out:
                return out
        if last_error is not None:
            raise last_error
        return []

    def _search_lrclib(self, query: str) -> list[LyricSearchResult]:
        data = self._get_json(
            "https://lrclib.net/api/search",
            params={"q": query},
            headers=LRCLIB_HEADERS,
        )
        items = data if isinstance(data, list) else []
        out: list[LyricSearchResult] = []
        seen: set[str] = set()
        for item in items:
            if not isinstance(item, dict):
                continue
            synced = str(item.get("syncedLyrics") or "")
            if not synced.strip():
                continue
            lyric_id = str(item.get("id") or "").strip()
            title = str(item.get("trackName") or item.get("name") or "").strip()
            if not lyric_id or not title or lyric_id in seen:
                continue
            seen.add(lyric_id)
            try:
                duration_ms = int(round(float(item.get("duration") or 0) * 1000))
            except (TypeError, ValueError):
                duration_ms = 0
            out.append(
                LyricSearchResult(
                    provider="LRCLIB",
                    title=title,
                    artist=str(item.get("artistName") or "").strip(),
                    album=str(item.get("albumName") or "").strip(),
                    duration_ms=duration_ms,
                    lyric_id=lyric_id,
                    has_synced=True,
                )
            )
            if len(out) >= 20:
                break
        return out

    # -------------------- Fetch / save --------------------
    def _fetch_netease_lyrics(self, lyric_id: str) -> str:
        data = self._get_json(
            "https://music.163.com/api/song/lyric",
            params={"id": lyric_id, "lv": -1, "kv": -1, "tv": -1, "rv": -1},
            headers=NETEASE_HEADERS,
        )
        lrc_obj = data.get("lrc") if isinstance(data, dict) else None
        lrc = str((lrc_obj or {}).get("lyric") or "") if isinstance(lrc_obj, dict) else ""
        if not lrc.strip():
            raise RuntimeError("该歌曲没有可用的歌词")
        tlyric_obj = data.get("tlyric") if isinstance(data, dict) else None
        translation = (
            str((tlyric_obj or {}).get("lyric") or "") if isinstance(tlyric_obj, dict) else ""
        )
        return merge_lrc_translation(lrc, translation)

    def _fetch_lrclib_lyrics(self, lyric_id: str) -> str:
        data = self._get_json(
            f"https://lrclib.net/api/get/{quote(str(lyric_id), safe='')}",
            headers=LRCLIB_HEADERS,
        )
        if not isinstance(data, dict):
            raise RuntimeError("LRCLIB 返回了无效数据")
        synced = str(data.get("syncedLyrics") or "")
        if not synced.strip():
            raise RuntimeError("该歌词只有纯文本，没有时间轴，无法作为同步字幕")
        return synced

    def fetch_lyrics(self, result: LyricSearchResult) -> str:
        """Download raw (possibly bilingual) LRC text for a search result."""
        if result.provider == "网易云音乐":
            text = self._fetch_netease_lyrics(result.lyric_id)
        elif result.provider == "LRCLIB":
            text = self._fetch_lrclib_lyrics(result.lyric_id)
        else:
            raise RuntimeError(f"不支持的歌词来源: {result.provider}")

        if not parse_lrc_text(text):
            raise RuntimeError("该歌词没有可用的时间轴（可能为纯文本或纯音乐）")

        header: list[str] = []
        for tag, _label, value in (
            ("ti", "title", result.title),
            ("ar", "artist", result.artist),
            ("al", "album", result.album),
        ):
            clean = str(value or "").replace("]", ")").replace("[", "(").strip()
            if clean and not re.search(rf"(?im)^\[{tag}:", text):
                header.append(f"[{tag}:{clean}]")
        if header:
            text = "\n".join(header + [text])
        return text

    @staticmethod
    def save_lyrics(
        result: LyricSearchResult,
        lrc_text: str,
        target_dir: str | Path,
        preferred_stem: str = "",
    ) -> Path:
        """Save LRC text next to the song (without clobbering a user-authored ``song.lrc``)."""
        directory = Path(target_dir)
        directory.mkdir(parents=True, exist_ok=True)
        base = _sanitize_lyric_filename(preferred_stem or result.title or "lyrics")
        candidate = directory / f"{base}.lrc"
        if candidate.exists():
            try:
                if candidate.read_text(encoding="utf-8") == lrc_text:
                    return candidate
            except OSError:
                pass
            slug = "netease" if result.provider == "网易云音乐" else "lrclib"
            candidate = directory / f"{base}.{slug}.lrc"
        tmp_path = candidate.with_name(candidate.name + ".tmp")
        tmp_path.write_text(lrc_text, encoding="utf-8")
        tmp_path.replace(candidate)
        return candidate
