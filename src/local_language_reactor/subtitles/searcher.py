"""Multi-provider online subtitle search and download (Xunlei, Shooter, OpenSubtitles, YTS-Subs, ASSRT, SubDL)."""

from __future__ import annotations

import base64
import gzip
import hashlib
import html
import io
import json
import re
import shutil
import struct
import subprocess
import tempfile
import threading
import zipfile
from concurrent.futures import CancelledError, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, unquote, urljoin

import httpx

from local_language_reactor.subtitles.models import SubtitleSearchResult
from local_language_reactor.subtitles.parser import (
    SUBTITLE_EXTENSIONS,
    bilingual_cue_ratio,
    decode_subtitle_bytes,
    parse_subtitle_text,
)

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"
OS_LEGACY_HEADERS = {"X-User-Agent": "TemporaryUserAgent", "User-Agent": "TemporaryUserAgent"}

NOISE_TOKENS_RE = re.compile(
    r"\b(1080p|2160p|4k|720p|480p|bluray|bdrip|brrip|webrip|web-dl|webdl|hdrip|dvdrip|"
    r"x264|x265|h264|h265|hevc|avc|aac|ac3|dts|ddp5\.1|atmos|10bit|8bit|hdr|dv|remux|"
    r"proper|repack|extended|uncut|unrated|internal|subbed|dubbed)\b",
    re.IGNORECASE,
)
BRACKET_GROUP_RE = re.compile(r"[\(\[][^()\[\]]+[\)\]]")
TRAILING_YEAR_RE = re.compile(r"\s+(19\d{2}|20\d{2})$")

EN_LANG_RE = re.compile(r"\b(en|eng|english|bilingual)\b", re.IGNORECASE)
EN_TITLE_RE = re.compile(r"(?:^|[._\-\s\[(])(en|eng|english|bilingual)(?:$|[._\-\s\])])", re.IGNORECASE)
ZH_LANG_RE = re.compile(r"\b(zh|zht|zhs|zho|chi|chs|cht|cn|chinese|bilingual)\b", re.IGNORECASE)
ZH_TITLE_RE = re.compile(
    r"(?:^|[._\-\s\[(])(zh|zht|zhs|zho|chi|chs|cht|chs&eng|cht&eng|bilingual)(?:$|[._\-\s\])])",
    re.IGNORECASE,
)
JA_LANG_RE = re.compile(r"\b(ja|jpn|japanese)\b", re.IGNORECASE)
JA_TITLE_RE = re.compile(
    r"(?:^|[._\-\s\[(])(ja|jpn|japanese)(?:$|[._\-\s\])])",
    re.IGNORECASE,
)

# Strong evidence that a release/title names a Chinese-English dual-language subtitle.
BILINGUAL_TAG_RE = re.compile(
    r"(双语|中英|英中|简英|繁英|英简|英繁|双字|中英对照|双语字幕|内封双语|内嵌双语|"
    r"(简体|繁体|中文|中字)\s*[&+/、]\s*(英文|英语)|"
    r"(英文|英语)\s*[&+/、]\s*(简体|繁体|中文|中字)|"
    r"\b(chs|cht|chi|zho|zh|cn|sc|tc|zh-cn|zh-tw)\s*[&+_./\-]\s*(eng|en|english)\b|"
    r"\b(eng|en|english)\s*[&+_./\-]\s*(chs|cht|chi|zho|zh|cn|sc|tc)\b|"
    r"\b(?:eng|en)(?:chs|cht)\b|\b(?:chs|cht)(?:eng|en)\b|"
    r"bilingual|dual[\s._-]?(language|sub(?:title)?s?)|"
    r"english\s*[&/+]?\s*(and\s*)?chinese|chinese\s*[&/+]?\s*(and\s*)?english)",
    re.IGNORECASE,
)
CHINESE_TOKEN_RE = re.compile(
    r"(中文|简体|繁体|简中|繁中|中字|中文字幕|chinese|\bchs\b|\bcht\b|\bchi\b|\bzho\b|\bzh\b|\bcn\b)",
    re.IGNORECASE,
)
ENGLISH_TOKEN_RE = re.compile(r"(英文|英语|英文字幕|英字|english|\beng\b|\ben\b)", re.IGNORECASE)


BILINGUAL_VERIFY_LIMIT = 10  # Max candidates whose actual content is inspected per search
BILINGUAL_MIN_RATIO = 0.45  # Fraction of cues that must carry ZH+EN to count as bilingual
BILINGUAL_MIN_CUES = 3


def bilingual_metadata_score(*texts: str) -> int:
    """Score how strongly metadata (title/language/release) claims a ZH-EN bilingual subtitle.

    ``2`` = explicit bilingual marker (``双语`` / ``中英`` / ``chs&eng`` / ``bilingual``),
    ``1`` = Chinese and English both mentioned separately, ``0`` = no evidence.
    """
    blob = " ".join(str(t) for t in texts if t)
    if not blob:
        return 0
    if BILINGUAL_TAG_RE.search(blob):
        return 2
    if CHINESE_TOKEN_RE.search(blob) and ENGLISH_TOKEN_RE.search(blob):
        return 1
    return 0


def _assrt_lang_is_bilingual(desc: str, langlist: dict[str, Any] | None) -> bool:
    """Detect ASSRT's 中英双语 flag from `lang.desc` + `lang.langlist`."""
    langlist = langlist or {}
    has_en = "英" in desc or bool(langlist.get("langeng"))
    has_cn = any(k in desc for k in ("中", "简", "繁")) or bool(
        langlist.get("langchs") or langlist.get("langcht")
    )
    if "双语" in desc or langlist.get("langdou"):
        # langdou + langeng is how ASSRT tags 中英双语; guard against 韩双语 / 日双语
        return has_en and (has_cn or bool(langlist.get("langdou") and langlist.get("langeng")))
    return has_cn and has_en


def _assrt_web_language_label(title: str) -> str:
    """Derive a language label from an ASSRT web-search result title."""
    low = title.lower()
    if re.search(
        r"双语|中英|英中|简英|繁英|chs\s*[&+]?\s*eng|eng\s*[&+]?\s*chs|engcht|chteng",
        low,
    ):
        return "中英双语"
    if re.search(r"\bjpn\b|japanese|日文|日语|日字|日本語", low):
        return "日语"
    has_en = bool(re.search(r"\beng\b|english|英文|英字", low))
    has_zh = bool(re.search(r"\bchs\b|\bcht\b|\bchi\b|chinese|中文|简体|繁体|中字", low))
    if has_en and has_zh:
        return "中英(未标注)"
    if has_en:
        return "英文"
    if has_zh:
        return "中文"
    return "未知"


def suggest_search_query(video_path: str | Path) -> str:
    """Clean a media filename into a movie/episode query string."""
    stem = Path(video_path).stem
    # Drop parenthesized/bracketed release metadata groups that contain technical tags
    stripped = BRACKET_GROUP_RE.sub(
        lambda m: " " if NOISE_TOKENS_RE.search(m.group(0)) else m.group(0),
        stem,
    )
    cleaned = re.sub(r"[._\[\]()]+", " ", stripped)
    cleaned = NOISE_TOKENS_RE.sub(" ", cleaned)
    # Trim trailing release group tag after hyphen if present
    cleaned = re.sub(r"\s*-[A-Za-z0-9]+$", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned or stem


def compute_shooter_hash(video_path: str | Path) -> str:
    """Compute Shooter.cn 4-offset MD5 signature (`md5_1;md5_2;md5_3;md5_4`)."""
    vp = Path(video_path)
    size = vp.stat().st_size
    if size < 8192:
        return ""
    offsets = (4096, size // 3 * 2, size // 3, size - 8192)
    hashes: list[str] = []
    with vp.open("rb") as f:
        for off in offsets:
            f.seek(max(0, off))
            chunk = f.read(4096)
            hashes.append(hashlib.md5(chunk).hexdigest())
    return ";".join(hashes)


def compute_xunlei_cid(video_path: str | Path) -> str:
    """Compute Xunlei/Thunder content ID (SHA1 of head/mid/tail 20KB blocks)."""
    vp = Path(video_path)
    size = vp.stat().st_size
    if size <= 0:
        return ""
    sha1 = hashlib.sha1()
    with vp.open("rb") as f:
        if size < 0xF000:
            sha1.update(f.read())
        else:
            sha1.update(f.read(0x5000))
            f.seek(size // 3)
            sha1.update(f.read(0x5000))
            f.seek(size - 0x5000)
            sha1.update(f.read(0x5000))
    return sha1.hexdigest().upper()


def compute_opensubtitles_hash(video_path: str | Path) -> tuple[str, int]:
    """Compute standard 64-bit OpenSubtitles moviehash + file size."""
    vp = Path(video_path)
    size = vp.stat().st_size
    if size < 65536:
        return "", size
    block_size = 65536
    fmt = f"<{block_size // 8}Q"
    total = size
    with vp.open("rb") as f:
        head = f.read(block_size)
        f.seek(max(0, size - block_size))
        tail = f.read(block_size)
    for chunk in (head, tail):
        for val in struct.unpack(fmt, chunk):
            total = (total + val) & 0xFFFFFFFFFFFFFFFF
    return f"{total:016x}", size


def _decode_json_bytes(raw: bytes, content_type: str = "") -> Any:
    """Decode JSON payload robustly even when servers mix UTF-8/GB18030 or emit broken bytes."""
    ct = content_type.lower()
    if "gb" in ct:
        for enc in ("gb18030", "utf-8"):
            try:
                return json.loads(raw.decode(enc), strict=False)
            except (UnicodeDecodeError, json.JSONDecodeError):
                pass
    else:
        try:
            return json.loads(raw.decode("utf-8"), strict=False)
        except (UnicodeDecodeError, json.JSONDecodeError):
            pass

    text_utf8 = raw.decode("utf-8", errors="replace")
    repl_utf8 = text_utf8.count("\ufffd")
    # If UTF-8 is explicitly declared and only isolated bytes are malformed (e.g. Xunlei), keep UTF-8
    if "utf-8" in ct or "utf8" in ct:
        if repl_utf8 <= max(4, len(raw) // 80):
            try:
                return json.loads(text_utf8, strict=False)
            except json.JSONDecodeError:
                pass

    try:
        return json.loads(raw.decode("gb18030"), strict=False)
    except (UnicodeDecodeError, json.JSONDecodeError):
        pass

    try:
        return json.loads(text_utf8, strict=False)
    except json.JSONDecodeError:
        return json.loads(raw.decode("gb18030", errors="replace"), strict=False)


class SubtitleSearcher:
    """Searches and downloads subtitles from hash-matched and keyword-searchable providers."""

    def __init__(
        self,
        opensubtitles_api_key: str = "",
        assrt_token: str = "",
        subdl_api_key: str = "",
    ) -> None:
        self.opensubtitles_api_key = opensubtitles_api_key.strip()
        self.assrt_token = assrt_token.strip()
        self.subdl_api_key = subdl_api_key.strip()
        self._client = httpx.Client(
            timeout=12.0,
            follow_redirects=True,
            headers={"User-Agent": USER_AGENT},
        )
        self._main_thread_id = threading.get_ident()
        self._clients_lock = threading.Lock()
        self._thread_clients: dict[int, httpx.Client] = {}

    def close(self) -> None:
        """Close underlying HTTP client pools."""
        try:
            self._client.close()
        except Exception:
            pass
        with self._clients_lock:
            for cli in self._thread_clients.values():
                try:
                    cli.close()
                except Exception:
                    pass
            self._thread_clients.clear()

    def _http(self) -> httpx.Client:
        """Return a thread-safe client while preserving monkeypatched `self._client` in tests."""
        if (
            not isinstance(self._client, httpx.Client)
            or "get" in self._client.__dict__
            or "post" in self._client.__dict__
        ):
            return self._client
        tid = threading.get_ident()
        if tid == self._main_thread_id:
            return self._client
        with self._clients_lock:
            cli = self._thread_clients.get(tid)
            if cli is None:
                cli = httpx.Client(
                    timeout=self._client.timeout,
                    follow_redirects=True,
                    headers=dict(self._client.headers),
                )
                self._thread_clients[tid] = cli
            return cli

    def search(
        self,
        query: str,
        video_path: str | Path | None = None,
        language: str = "all",
    ) -> tuple[list[SubtitleSearchResult], list[str]]:
        """Run hash + keyword searches concurrently across available providers.

        Returns `(results, status_notes)`.
        """
        tasks: list[tuple[str, str, Callable[[], list[SubtitleSearchResult]]]] = []

        vp: Path | None = None
        if video_path and Path(video_path).is_file():
            vp = Path(video_path)
            tasks.append(("迅雷指纹", "hit_only", lambda v=vp: self._search_xunlei_cid(v)))
            tasks.append(("射手指纹", "hit_only", lambda v=vp: self._search_shooter_hash(v)))
            if not self.opensubtitles_api_key:
                tasks.append(
                    ("OpenSubtitles指纹", "hit_only", lambda v=vp: self._search_opensubtitles_legacy_hash(v, language))
                )

        clean_query = query.strip()
        if clean_query:
            if self.opensubtitles_api_key:
                tasks.append(
                    (
                        "OpenSubtitles",
                        "search",
                        lambda q=clean_query, v=vp: self._search_opensubtitles(q, v, language),
                    )
                )
            else:
                tasks.append(
                    (
                        "OpenSubtitles",
                        "search",
                        lambda q=clean_query: self._search_opensubtitles_legacy(q, language),
                    )
                )

            tasks.append(("YTS-Subs", "search", lambda q=clean_query: self._search_yts_subs(q, language)))

            if self.assrt_token:
                tasks.append(("ASSRT API", "search", lambda q=clean_query: self._search_assrt_api(q)))
            else:
                tasks.append(("ASSRT", "search", lambda q=clean_query: self._search_assrt_web(q)))

            if self.subdl_api_key:
                tasks.append(("SubDL", "search", lambda q=clean_query: self._search_subdl(q, language)))

        if not tasks:
            return [], []

        outcomes: list[tuple[list[SubtitleSearchResult], str | None, str | None]] = [
            ([], None, None) for _ in tasks
        ]
        with ThreadPoolExecutor(max_workers=min(6, len(tasks))) as pool:
            future_map = {pool.submit(fn): idx for idx, (_label, _mode, fn) in enumerate(tasks)}
            for fut, idx in future_map.items():
                label, _mode, _fn = tasks[idx]
                try:
                    items = fut.result()
                    hit_note = f"{label} {len(items)} 条" if items else None
                    outcomes[idx] = (items, hit_note, None)
                except Exception as exc:
                    outcomes[idx] = ([], None, f"{label}失败: {exc}")

        results: list[SubtitleSearchResult] = []
        hit_notes: list[str] = []
        err_notes: list[str] = []
        for items, hit_note, err_note in outcomes:
            results.extend(items)
            if hit_note:
                hit_notes.append(hit_note)
            if err_note:
                err_notes.append(err_note)

        verification_notes: list[str] = []
        if language == "bilingual":
            results, verification_notes = self._refine_bilingual(results)
        elif language != "all":
            results = self._filter_by_language(results, language)

        def _result_tier(item: SubtitleSearchResult) -> int:
            if "精确" in item.release:
                return 0
            if "文件名匹配" in item.release:
                return 2
            return 1

        if language != "bilingual":
            results.sort(key=_result_tier)
        notes = hit_notes if results and hit_notes else (hit_notes + err_notes)
        notes = notes + verification_notes
        return results, notes

    @staticmethod
    def _filter_by_language(items: list[SubtitleSearchResult], language: str) -> list[SubtitleSearchResult]:
        if language == "bilingual":
            return [it for it in items if bilingual_metadata_score(it.title, it.language, it.release) >= 2]

        want_en = language == "en"
        want_ja = language == "ja"
        filtered: list[SubtitleSearchResult] = []
        for item in items:
            lang_low = item.language.lower()
            title_low = item.title.lower()
            if want_en:
                if (
                    EN_LANG_RE.search(lang_low)
                    or EN_TITLE_RE.search(title_low)
                    or any(k in lang_low or k in title_low for k in ("英", "双语"))
                ):
                    filtered.append(item)
            elif want_ja:
                if (
                    JA_LANG_RE.search(lang_low)
                    or JA_TITLE_RE.search(title_low)
                    or any(k in lang_low or k in title_low for k in ("日", "日本語"))
                ):
                    filtered.append(item)
            else:
                if (
                    ZH_LANG_RE.search(lang_low)
                    or ZH_TITLE_RE.search(title_low)
                    or any(k in lang_low or k in title_low for k in ("中", "简", "繁", "双语"))
                ):
                    filtered.append(item)
        if filtered:
            return filtered
        # Keep hash-matched items with unknown language metadata rather than hiding exact matches
        return [it for it in items if "未知" in it.language or "unknown" in it.language.lower()]

    # -------------------- Bilingual (中英双语) search & verification --------------------
    def _refine_bilingual(
        self, items: list[SubtitleSearchResult]
    ) -> tuple[list[SubtitleSearchResult], list[str]]:
        """Rank candidates, download the top few and keep only genuinely bilingual subtitles."""
        if not items:
            return [], []

        scored: list[tuple[int, SubtitleSearchResult]] = []
        for item in items:
            if item.extra.get("bilingual") == "1":
                score = 2
            else:
                score = bilingual_metadata_score(item.title, item.language, item.release)
            if score:
                item.extra["bilingual_hint"] = str(score)
            scored.append((score, item))

        scored.sort(
            key=lambda pair: (
                pair[0],
                1 if "精确" in pair[1].release else 0,
                1 if "文件名匹配" in pair[1].release else 0,
                pair[1].downloads,
            ),
            reverse=True,
        )

        targets = [item for _score, item in scored[:BILINGUAL_VERIFY_LIMIT]]
        verdicts: dict[int, float | None] = {}
        if targets:
            with ThreadPoolExecutor(max_workers=min(3, len(targets))) as pool:
                future_map = {pool.submit(self._verify_bilingual, item): idx for idx, item in enumerate(targets)}
                fail_streak = 0
                for fut in as_completed(future_map):
                    idx = future_map[fut]
                    try:
                        verdicts[idx] = fut.result()
                        fail_streak = 0
                    except (Exception, CancelledError):
                        verdicts[idx] = None
                        fail_streak += 1
                        if fail_streak >= 4:  # Provider unreachable/flooded: stop burning time
                            for queued in future_map:
                                queued.cancel()

        verified: list[SubtitleSearchResult] = []
        pending: list[SubtitleSearchResult] = []
        rejected = 0
        for idx, (score, item) in enumerate(scored):
            ratio = verdicts.get(idx) if idx < len(targets) else None
            if ratio is None:
                # Content could not be inspected (RAR, network, unknown format) - keep metadata hints
                if score >= 1:
                    pending.append(item)
                continue
            if ratio >= BILINGUAL_MIN_RATIO:
                item.extra["bilingual_verified"] = f"{ratio:.0%}"
                item.extra["bilingual_ratio"] = f"{ratio:.3f}"
                verified.append(item)
            else:
                rejected += 1

        verified.sort(key=lambda it: float(it.extra.get("bilingual_ratio", "0")), reverse=True)

        if not verified and not pending:
            if rejected:
                return [], [f"未找到中英双语字幕（已排除 {rejected} 条纯中文/纯英文）"]
            # Verification failed across the board; surface metadata hints instead of an empty list
            fallback = [item for score, item in scored if score >= 1][:15]
            notes = ["双语内容校验未完成（网络或压缩格式限制）"]
            if fallback:
                notes.append(f"返回 {len(fallback)} 条疑似双语（未校验）")
            return fallback, notes

        notes = [f"双语内容校验通过 {len(verified)} 条"]
        if pending:
            notes.append(f"{len(pending)} 条未能校验")
        if rejected:
            notes.append(f"已排除 {rejected} 条纯中文/纯英文")
        return verified + pending, notes

    def _verify_bilingual(self, item: SubtitleSearchResult) -> float | None:
        """Download one candidate and return its bilingual cue ratio (None when unverifiable)."""
        payload = self._fetch_subtitle_payload(item)
        if payload is None:
            return None
        filename, raw = payload
        try:
            text = decode_subtitle_bytes(raw)
        except Exception:
            return None
        ext = Path(filename).suffix.lower().lstrip(".")
        fmt = ext if ext in {"srt", "ass", "ssa", "vtt", "sub"} else None
        try:
            cues = parse_subtitle_text(text, fmt=fmt)
        except Exception:
            try:
                cues = parse_subtitle_text(text, fmt=None)
            except Exception:
                return None
        if len(cues) < BILINGUAL_MIN_CUES:
            return 0.0
        return bilingual_cue_ratio(cues)

    def _fetch_subtitle_payload(self, item: SubtitleSearchResult) -> tuple[str, bytes] | None:
        """Resolve + download a candidate into memory for content inspection."""
        url = self.resolve_download_url(item)
        url_path = url.split("?", 1)[0].lower()
        if url_path.endswith((".rar", ".7z")):
            return None  # Cannot inspect archived subtitles in memory
        resp = self._http().get(url, timeout=8.0)
        if resp.status_code != 200 or not resp.content:
            return None
        content = resp.content
        filename = _guess_filename_from_response(resp, url, item.title, item.fmt)

        if content[:2] == b"\x1f\x8b" or filename.lower().endswith(".gz"):
            try:
                content = gzip.decompress(content)
            except Exception:
                return None
            if filename.lower().endswith(".gz"):
                filename = filename[:-3] or "subtitle.srt"

        lower_name = filename.lower()
        if content[:4] in (b"PK\x03\x04", b"PK\x05\x06") or lower_name.endswith(".zip"):
            return _pick_subtitle_from_zip(content)
        if lower_name.endswith((".rar", ".7z")) or content[:4] in (b"Rar!", b"7z\xbc\xaf"):
            return None

        head = content[:512].lstrip().lower()
        if head.startswith((b"<!doctype html", b"<html", b"<head")):
            return None
        return filename, content

    def _search_xunlei_cid(self, video_path: Path) -> list[SubtitleSearchResult]:
        cid = compute_xunlei_cid(video_path)
        if not cid:
            return []
        url = f"http://sub.xmp.sandai.net:8000/subxl/{cid}.json"
        resp = self._http().get(url)
        if resp.status_code != 200 or not resp.content:
            return []
        data = _decode_json_bytes(resp.content, resp.headers.get("content-type", ""))
        sublist = data.get("sublist") if isinstance(data, dict) else None
        if not isinstance(sublist, list):
            return []
        out: list[SubtitleSearchResult] = []
        for entry in sublist:
            if not isinstance(entry, dict):
                continue
            surl = str(entry.get("surl", "")).strip()
            if not surl:
                continue
            raw_sname = unquote(str(entry.get("sname", "")).strip())
            sname = raw_sname.replace("\\", "/").rsplit("/", 1)[-1].strip()
            ext = (
                Path(sname).suffix.lstrip(".").lower()
                or Path(surl.split("?", 1)[0]).suffix.lstrip(".").lower()
                or "srt"
            )
            lang = str(entry.get("language", "未知")).replace("\ufffd", "").strip() or "未知"
            out.append(
                SubtitleSearchResult(
                    provider="迅雷字幕库",
                    title=sname or f"{video_path.stem}.{ext}",
                    language=lang,
                    fmt=ext,
                    download_url=surl,
                    rating=str(entry.get("rate", "")),
                    release="精确视频指纹匹配",
                )
            )
        return out

    def _search_shooter_hash(self, video_path: Path) -> list[SubtitleSearchResult]:
        filehash = compute_shooter_hash(video_path)
        if not filehash:
            return []

        clean_stem = suggest_search_query(video_path)
        clean_name = f"{clean_stem}{video_path.suffix}" if clean_stem else video_path.name
        candidates = [(video_path.name, "精确视频指纹匹配")]
        if clean_name.lower() != video_path.name.lower():
            candidates.append((clean_name, "文件名匹配(射手)"))

        for pathinfo, release_label in candidates:
            out: list[SubtitleSearchResult] = []
            seen_links: set[str] = set()
            for lang_param, lang_label in (("Eng", "English"), ("Chn", "中文")):
                resp = self._http().post(
                    "https://www.shooter.cn/api/subapi.php",
                    data={
                        "filehash": filehash,
                        "pathinfo": pathinfo,
                        "format": "json",
                        "lang": lang_param,
                    },
                )
                if resp.status_code != 200 or len(resp.content) < 5:
                    continue
                try:
                    data = resp.json()
                except Exception:
                    continue
                if not isinstance(data, list):
                    continue
                for group in data:
                    if not isinstance(group, dict):
                        continue
                    files = group.get("Files", [])
                    if not isinstance(files, list):
                        continue
                    group_exts = {str(f.get("Ext", "")).strip().lower() for f in files if isinstance(f, dict)}
                    desc = str(group.get("Desc", "")).strip()
                    for f_item in files:
                        if not isinstance(f_item, dict):
                            continue
                        link = str(f_item.get("Link", "")).strip()
                        ext = str(f_item.get("Ext", "srt")).strip().lower()
                        # Skip DVD VobSub bitmap pairs (.idx + binary .sub)
                        if ext == "idx" or (ext == "sub" and "idx" in group_exts):
                            continue
                        if not link or link in seen_links:
                            continue
                        seen_links.add(link)
                        out.append(
                            SubtitleSearchResult(
                                provider="Shooter指纹",
                                title=desc or f"{clean_stem or video_path.stem}.{ext}",
                                language=lang_label,
                                fmt=ext,
                                download_url=link,
                                release=release_label,
                            )
                        )
            if out:
                return out
        return []

    def _search_opensubtitles_legacy_hash(self, video_path: Path, language: str) -> list[SubtitleSearchResult]:
        mhash, fsize = compute_opensubtitles_hash(video_path)
        if not mhash:
            return []
        url = f"https://rest.opensubtitles.org/search/moviebytesize-{fsize}/moviehash-{mhash}"
        if language == "en":
            url += "/sublanguageid-eng"
        elif language == "ja":
            url += "/sublanguageid-jpn"
        elif language == "zh":
            url += "/sublanguageid-chi"
        elif language == "bilingual":
            # OpenSubtitles `zhe` = Chinese bilingual (中英双语)
            url += "/sublanguageid-zhe"
        resp = self._http().get(url, headers=OS_LEGACY_HEADERS)
        if resp.status_code != 200:
            return []
        items = resp.json()
        return self._parse_opensubtitles_legacy_items(items, video_path.stem, language, limit=15)

    def _search_opensubtitles_legacy(self, query: str, language: str) -> list[SubtitleSearchResult]:
        clean = re.sub(r"\s+", " ", query.strip())
        if not clean:
            return []
        q_seg = quote(clean, safe="")
        urls: list[str]
        if language == "en":
            urls = [f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-eng"]
        elif language == "ja":
            urls = [f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-jpn"]
        elif language == "zh":
            urls = [
                f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-chi",
                f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-zht",
            ]
        elif language == "bilingual":
            # `zhe` is the official bilingual tag; chi/zht are included because many
            # bilingual releases are mis-tagged as plain Chinese and get content-verified later.
            urls = [
                f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-zhe",
                f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-chi",
                f"https://rest.opensubtitles.org/search/query-{q_seg}/sublanguageid-zht",
            ]
        else:
            urls = [f"https://rest.opensubtitles.org/search/query-{q_seg}"]

        raw_items: list[dict[str, Any]] = []
        seen_ids: set[str] = set()
        for idx, url in enumerate(urls):
            if idx > 0 and len(raw_items) >= 8:
                break
            resp = self._http().get(url, headers=OS_LEGACY_HEADERS)
            if resp.status_code != 200:
                continue
            try:
                data = resp.json()
            except Exception:
                continue
            if not isinstance(data, list):
                continue
            for it in data:
                if not isinstance(it, dict):
                    continue
                sid = str(it.get("IDSubtitleFile") or it.get("SubDownloadLink") or "")
                if sid and sid in seen_ids:
                    continue
                if sid:
                    seen_ids.add(sid)
                raw_items.append(it)
        return self._parse_opensubtitles_legacy_items(raw_items, clean, language, limit=25)

    @staticmethod
    def _parse_opensubtitles_legacy_items(
        items: Any, fallback_name: str, language: str, limit: int = 25
    ) -> list[SubtitleSearchResult]:
        if not isinstance(items, list):
            return []

        def _sort_key(it: dict[str, Any]) -> tuple[int, int, int]:
            matched_hash = 1 if it.get("MatchedBy") == "moviehash" else 0
            iso = str(it.get("ISO639", "")).lower()
            if language == "all":
                lang_prio = 2 if iso == "en" else (1 if iso in ("zh", "zt", "ze", "ja") else 0)
            else:
                lang_prio = 1
            try:
                dl_cnt = int(it.get("SubDownloadsCnt") or 0)
            except (TypeError, ValueError):
                dl_cnt = 0
            return (matched_hash, lang_prio, dl_cnt)

        sorted_items = sorted(
            (it for it in items if isinstance(it, dict)),
            key=_sort_key,
            reverse=True,
        )
        out: list[SubtitleSearchResult] = []
        for it in sorted_items:
            dl_link = str(it.get("SubDownloadLink", "")).strip()
            fmt = str(it.get("SubFormat", "srt")).strip().lower() or "srt"
            if not dl_link or fmt not in {"srt", "ass", "ssa", "vtt", "sub", "txt"}:
                continue
            title = html.unescape(str(it.get("SubFileName") or it.get("MovieReleaseName") or fallback_name)).strip()
            lang_name = html.unescape(str(it.get("LanguageName") or it.get("ISO639") or "en")).strip()
            matched_by = str(it.get("MatchedBy") or "").strip()
            rel = html.unescape(str(it.get("MovieReleaseName") or "")).strip()
            try:
                dl_cnt = int(it.get("SubDownloadsCnt") or 0)
            except (TypeError, ValueError):
                dl_cnt = 0
            if matched_by == "moviehash":
                release_note = "精确指纹匹配"
            elif rel and dl_cnt:
                release_note = f"{rel[:28]} (↓{dl_cnt})"
            elif dl_cnt:
                release_note = f"↓{dl_cnt}"
            else:
                release_note = rel
            extra: dict[str, str] = {}
            iso = str(it.get("ISO639", "")).lower()
            if iso in ("ze", "zhe") or "bilingual" in lang_name.lower():
                extra["bilingual"] = "1"
            out.append(
                SubtitleSearchResult(
                    provider="OpenSubtitles",
                    title=title,
                    language=lang_name,
                    fmt=fmt,
                    download_url=dl_link,
                    downloads=dl_cnt,
                    rating=str(it.get("SubRating") or ""),
                    release=release_note,
                    extra=extra,
                )
            )
            if len(out) >= limit:
                break
        return out

    def _search_yts_subs(self, query: str, language: str) -> list[SubtitleSearchResult]:
        if re.search(r"\bS\d{1,2}E\d{1,2}\b", query, re.IGNORECASE):
            return []
        year_m = TRAILING_YEAR_RE.search(query.strip())
        target_year = year_m.group(1) if year_m else ""
        base_title = query.strip()[: year_m.start()].strip() if year_m else query.strip()
        if not base_title:
            return []

        search_resp = self._http().get(f"https://yts-subs.com/search/{quote(base_title)}")
        if search_resp.status_code != 200:
            return []

        cards = re.findall(r'<li class="media media-movie-clickable">.*?</li>', search_resp.text, re.S)
        movie_href = ""
        for card in cards:
            href_m = re.search(r'href="(/movie-imdb/[^"]+)"', card)
            if not href_m:
                continue
            if not movie_href:
                movie_href = href_m.group(1)
            if target_year and target_year in card:
                movie_href = href_m.group(1)
                break
        if not movie_href:
            href_m = re.search(r'href="(/movie-imdb/[^"]+)"', search_resp.text)
            if href_m:
                movie_href = href_m.group(1)
        if not movie_href:
            return []

        movie_resp = self._http().get(urljoin("https://yts-subs.com", movie_href))
        if movie_resp.status_code != 200:
            return []

        rows = re.findall(r"<tr[^>]*data-id=.*?</tr>", movie_resp.text, re.S)
        candidates: list[tuple[int, int, SubtitleSearchResult]] = []
        for row in rows:
            lang_m = re.search(r'<span class="sub-lang">([^<]+)</span>', row)
            link_m = re.search(r'<a[^>]+href="(/subtitles/[^"]+)"[^>]*>(.*?)</a>', row, re.S)
            if not lang_m or not link_m:
                continue
            lang_name = html.unescape(lang_m.group(1)).strip()
            lang_low = lang_name.lower()
            if language == "en" and "english" not in lang_low:
                continue
            if language == "ja" and "japanese" not in lang_low:
                continue
            if language in ("zh", "bilingual") and "chinese" not in lang_low:
                continue

            raw_title = re.sub(r"<span[^>]*>subtitle</span>", "", link_m.group(2), flags=re.IGNORECASE)
            raw_title = re.sub(r"<[^>]+>", " ", raw_title)
            title = html.unescape(re.sub(r"\s+", " ", raw_title)).strip()
            rating_m = re.search(r'<span class="label[^"]*">(-?\d+)</span>', row)
            rating_val = int(rating_m.group(1)) if rating_m else 0
            lang_prio = 2 if ("english" in lang_low or "japanese" in lang_low) else (1 if "chinese" in lang_low else 0)
            item = SubtitleSearchResult(
                provider="YTS-Subs",
                title=title or base_title,
                language=lang_name,
                fmt="zip",
                detail_id=urljoin("https://yts-subs.com", link_m.group(1)),
                rating=str(rating_val) if rating_m else "",
                release=f"评分 {rating_val}" if rating_m else "",
            )
            candidates.append((lang_prio, rating_val, item))

        candidates.sort(key=lambda t: (t[0], t[1]), reverse=True)
        return [t[2] for t in candidates[:15]]

    def _search_assrt_web(self, query: str) -> list[SubtitleSearchResult]:
        raw_html = ""
        base_host = "https://secure.assrt.net"
        last_exc: Exception | None = None
        for host in ("https://secure.assrt.net", "https://assrt.net"):
            try:
                resp = self._http().get(f"{host}/sub/?searchword={quote(query)}", timeout=4.0)
                if resp.status_code == 200 and resp.text:
                    raw_html = resp.text
                    base_host = host
                    break
            except Exception as exc:
                last_exc = exc
        if not raw_html:
            if last_exc is not None:
                raise last_exc
            return []

        out: list[SubtitleSearchResult] = []
        seen: set[str] = set()
        for m in re.finditer(r'<a\b([^>]*href="(/xml/sub/\d+/\d+\.xml)"[^>]*)>(.*?)</a>', raw_html, re.S):
            attrs, href, inner_html = m.group(1), m.group(2), m.group(3)
            if href in seen:
                continue
            seen.add(href)
            title_m = re.search(r'\btitle="([^"]+)"', attrs)
            raw_title = title_m.group(1) if title_m else re.sub(r"<[^>]+>", "", inner_html)
            clean_title = html.unescape(re.sub(r"\s+", " ", raw_title)).strip()
            if not clean_title:
                continue
            lang = _assrt_web_language_label(clean_title)
            extra = {}
            if bilingual_metadata_score(clean_title) >= 2:
                extra["bilingual"] = "1"
            out.append(
                SubtitleSearchResult(
                    provider="ASSRT(伪射手)",
                    title=clean_title,
                    language=lang,
                    fmt="zip/srt",
                    detail_id=urljoin(base_host, href),
                    extra=extra,
                )
            )
            if len(out) >= 20:
                break
        return out

    def _search_assrt_api(self, query: str) -> list[SubtitleSearchResult]:
        resp = self._http().get(
            "https://api.assrt.net/v1/sub/search",
            params={"token": self.assrt_token, "q": query, "cnt": 15, "filelist": 1},
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        if isinstance(data, dict) and data.get("status", 0) != 0 and data.get("errmsg"):
            raise RuntimeError(str(data["errmsg"]))
        subs = data.get("sub", {}).get("subs", []) if isinstance(data, dict) else []
        out: list[SubtitleSearchResult] = []
        for s in subs:
            sub_id = s.get("id")
            if not sub_id:
                continue
            lang_obj = s.get("lang") or {}
            lang_desc = str(lang_obj.get("desc", "") or "")
            langlist = lang_obj.get("langlist") or {}
            extra: dict[str, str] = {"api_mode": "1"}
            if _assrt_lang_is_bilingual(lang_desc, langlist):
                extra["bilingual"] = "1"
            out.append(
                SubtitleSearchResult(
                    provider="ASSRT API",
                    title=str(s.get("native_name") or s.get("videoname") or f"Subtitle #{sub_id}"),
                    language=lang_desc or "未知",
                    fmt=str(s.get("subtype", "srt")).lower(),
                    detail_id=str(sub_id),
                    release=str(s.get("release_site", "")),
                    extra=extra,
                )
            )
        return out

    def _search_opensubtitles(
        self, query: str, video_path: str | Path | None, language: str
    ) -> list[SubtitleSearchResult]:
        headers = {"Api-Key": self.opensubtitles_api_key, "User-Agent": "LocalLanguageReactor v1.0"}
        params: dict[str, str | int] = {"query": query}
        if language == "en":
            params["languages"] = "en"
        elif language == "ja":
            params["languages"] = "ja"
        elif language == "zh":
            params["languages"] = "zh-cn,zh-tw"
        elif language == "bilingual":
            # `ze` = Chinese bilingual in the OpenSubtitles.com v1 API
            params["languages"] = "ze"
        if video_path and Path(video_path).is_file():
            mhash, _ = compute_opensubtitles_hash(video_path)
            if mhash:
                params["moviehash"] = mhash

        resp = self._http().get("https://api.opensubtitles.com/api/v1/subtitles", params=params, headers=headers)
        if resp.status_code != 200:
            return []
        items = resp.json().get("data", [])
        out: list[SubtitleSearchResult] = []
        for item in items[:20]:
            attrs = item.get("attributes", {})
            files = attrs.get("files", [])
            if not files:
                continue
            file_id = files[0].get("file_id")
            if not file_id:
                continue
            out.append(
                SubtitleSearchResult(
                    provider="OpenSubtitles",
                    title=str(attrs.get("release") or files[0].get("file_name") or query),
                    language=str(attrs.get("language", "en")),
                    fmt="srt",
                    detail_id=str(file_id),
                    downloads=int(attrs.get("download_count", 0) or 0),
                    rating=str(attrs.get("ratings", "")),
                    extra={"bilingual": "1"} if str(attrs.get("language", "")).lower() in ("ze", "zhe") else {},
                )
            )
        return out

    def _search_subdl(self, query: str, language: str) -> list[SubtitleSearchResult]:
        params: dict[str, str] = {"api_key": self.subdl_api_key, "film_name": query}
        if language == "en":
            params["languages"] = "EN"
        elif language == "ja":
            params["languages"] = "JA"
        elif language in ("zh", "bilingual"):
            # SubDL has no bilingual tag; Chinese releases are content-verified later.
            params["languages"] = "ZH"
        resp = self._http().get("https://api.subdl.com/api/v1/subtitles", params=params)
        if resp.status_code != 200:
            return []
        subs = resp.json().get("subtitles", [])
        out: list[SubtitleSearchResult] = []
        for s in subs[:20]:
            url_part = str(s.get("url", ""))
            if not url_part:
                continue
            out.append(
                SubtitleSearchResult(
                    provider="SubDL",
                    title=str(s.get("release_name") or s.get("name") or query),
                    language=str(s.get("lang", "en")),
                    fmt="zip",
                    download_url=f"https://dl.subdl.com{url_part}",
                )
            )
        return out

    def resolve_download_url(self, item: SubtitleSearchResult) -> str:
        """Resolve final direct file/archive URL for items requiring a detail lookup."""
        if item.download_url:
            return item.download_url

        if item.provider == "YTS-Subs" and item.detail_id:
            resp = self._http().get(item.detail_id)
            resp.raise_for_status()
            m_b64 = re.search(r'data-link="([A-Za-z0-9+/=]+)"', resp.text)
            if m_b64:
                decoded = base64.b64decode(m_b64.group(1)).decode("utf-8", errors="ignore").strip()
                if decoded.startswith(("http://", "https://")):
                    return decoded
            m_href = re.search(r'href="(https?://[^"]+\.zip[^"]*)"', resp.text, re.IGNORECASE)
            if m_href:
                return m_href.group(1)

        if item.provider == "ASSRT API" and self.assrt_token:
            resp = self._http().get(
                "https://api.assrt.net/v1/sub/detail",
                params={"token": self.assrt_token, "id": item.detail_id},
            )
            resp.raise_for_status()
            subs = resp.json().get("sub", {}).get("subs", [])
            if subs:
                if subs[0].get("url"):
                    return str(subs[0]["url"])
                filelist = subs[0].get("filelist") or []
                if filelist and isinstance(filelist[0], dict) and filelist[0].get("url"):
                    return str(filelist[0]["url"])

        if item.provider == "ASSRT(伪射手)" and item.detail_id:
            candidates = [item.detail_id]
            if "://assrt.net/" in item.detail_id:
                candidates.append(item.detail_id.replace("://assrt.net/", "://secure.assrt.net/"))
            elif "://secure.assrt.net/" in item.detail_id:
                candidates.append(item.detail_id.replace("://secure.assrt.net/", "://assrt.net/"))
            last_exc: Exception | None = None
            for det_url in candidates:
                try:
                    resp = self._http().get(det_url)
                    resp.raise_for_status()
                    m = re.search(r'href="(/download/[^"]+)"', resp.text)
                    if m:
                        return urljoin(det_url, m.group(1))
                except Exception as exc:
                    last_exc = exc
            if last_exc is not None:
                raise last_exc

        if item.provider == "OpenSubtitles" and self.opensubtitles_api_key and item.detail_id:
            resp = self._http().post(
                "https://api.opensubtitles.com/api/v1/download",
                headers={
                    "Api-Key": self.opensubtitles_api_key,
                    "Content-Type": "application/json",
                    "User-Agent": "LocalLanguageReactor v1.0",
                },
                json={"file_id": int(item.detail_id)},
            )
            resp.raise_for_status()
            link = resp.json().get("link", "")
            if link:
                return str(link)

        raise RuntimeError("未能解析到可下载的字幕直链")

    def download_to_directory(
        self,
        item: SubtitleSearchResult,
        target_dir: Path,
        preferred_stem: str = "",
    ) -> list[Path]:
        """Download subtitle (or zip/gz/rar/7z archive) and return extracted subtitle file paths."""
        target_dir.mkdir(parents=True, exist_ok=True)
        url = self.resolve_download_url(item)
        resp = self._http().get(url)
        resp.raise_for_status()
        content = resp.content
        if not content:
            raise RuntimeError("下载的字幕内容为空")

        filename = _guess_filename_from_response(resp, url, item.title, item.fmt)

        # Transparently decompress gzip payloads (e.g. OpenSubtitles .srt.gz)
        if content[:2] == b"\x1f\x8b" or filename.lower().endswith(".gz"):
            try:
                content = gzip.decompress(content)
            except Exception as exc:
                raise RuntimeError(f"GZIP 解压失败: {exc}") from exc
            if not content:
                raise RuntimeError("解压后的字幕内容为空")
            if filename.lower().endswith(".gz"):
                filename = filename[:-3] or f"{_sanitize_filename(item.title)}.srt"

        lower_name = filename.lower()

        # Check ZIP magic bytes PK\x03\x04 / PK\x05\x06
        if content[:4] in (b"PK\x03\x04", b"PK\x05\x06") or lower_name.endswith(".zip"):
            return self._extract_zip_subtitles(content, target_dir, preferred_stem)

        # Check RAR / 7z archives and attempt extraction via system tar/7z if available
        if lower_name.endswith((".rar", ".7z")) or content[:4] in (b"Rar!", b"7z\xbc\xaf"):
            arc_suffix = ".7z" if (lower_name.endswith(".7z") or content[:4] == b"7z\xbc\xaf") else ".rar"
            extracted = self._try_extract_archive_with_cli(content, arc_suffix, target_dir, preferred_stem)
            if extracted:
                return extracted
            safe_arc_name = f"{_sanitize_filename(Path(filename).stem)}{arc_suffix}"
            raw_archive = _unique_path(target_dir / safe_arc_name)
            raw_archive.write_bytes(content)
            raise RuntimeError(
                f"该条字幕为 {raw_archive.suffix.upper()} 压缩包（已保存至 {raw_archive}），请选择 .zip 或 .srt/.ass 条目，或手动解压后加载。"
            )

        head_low = content[:512].lstrip().lower()
        if head_low.startswith((b"<!doctype html", b"<html", b"<head")):
            raise RuntimeError("下载链接返回了网页而非字幕文件，请尝试其他条目。")

        ext = Path(filename).suffix.lower()
        if ext not in SUBTITLE_EXTENSIONS:
            ext = f".{item.fmt}" if f".{item.fmt}" in SUBTITLE_EXTENSIONS else ".srt"
        if ext == ".sub" and _is_binary_vobsub(content):
            raise RuntimeError("该条字幕为图形 VobSub (.idx/.sub) 格式，不支持交互查词，请选择 .srt 或 .ass 条目。")

        safe_stem = _sanitize_filename(preferred_stem or Path(filename).stem or item.title)
        out_path = _unique_path(target_dir / f"{safe_stem}{ext}")
        out_path.write_bytes(content)
        return [out_path]

    @staticmethod
    def _extract_zip_subtitles(raw_zip: bytes, target_dir: Path, preferred_stem: str) -> list[Path]:
        extracted: list[Path] = []
        try:
            zf_ctx = zipfile.ZipFile(io.BytesIO(raw_zip))
        except zipfile.BadZipFile as exc:
            raise RuntimeError("下载的 ZIP 压缩包已损坏或格式无效") from exc

        with zf_ctx as zf:
            names_lower = {
                info.filename.replace("\\", "/").rsplit("/", 1)[-1].lower()
                for info in zf.infolist()
                if not info.is_dir()
            }
            has_idx = any(n.endswith(".idx") for n in names_lower)
            for info in zf.infolist():
                if info.is_dir():
                    continue
                raw_name = info.filename
                # Fix ZIP CP437 mojibake for Chinese filenames when UTF-8 flag isn't set
                if (info.flag_bits & 0x800) == 0:
                    try:
                        raw_name = info.filename.encode("cp437").decode("gb18030")
                    except Exception:
                        pass
                norm_path = raw_name.replace("\\", "/")
                if norm_path.startswith("__MACOSX/") or "/__MACOSX/" in norm_path:
                    continue
                inner_name = norm_path.rsplit("/", 1)[-1]
                payload = zf.read(info.filename)
                saved = _write_extracted_subtitle(inner_name, payload, target_dir, preferred_stem, has_idx)
                if saved is not None:
                    extracted.append(saved)
        if not extracted:
            raise RuntimeError("ZIP 压缩包内未找到有效的 .srt / .ass / .vtt 字幕文件")
        return extracted

    @staticmethod
    def _try_extract_archive_with_cli(
        raw_archive: bytes, arc_suffix: str, target_dir: Path, preferred_stem: str
    ) -> list[Path]:
        """Attempt extracting .rar/.7z archives using system `tar` (libarchive) or `7z`."""
        tar_bin = shutil.which("tar")
        seven_bin = shutil.which("7z") or shutil.which("7za")
        if not tar_bin and not seven_bin:
            return []

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            arc_path = tmp_path / f"sub{arc_suffix}"
            out_dir = tmp_path / "extracted"
            out_dir.mkdir(parents=True, exist_ok=True)
            arc_path.write_bytes(raw_archive)

            ok = False
            if tar_bin:
                try:
                    res = subprocess.run(
                        [tar_bin, "-xf", str(arc_path), "-C", str(out_dir)],
                        capture_output=True,
                        timeout=15,
                    )
                    ok = res.returncode == 0
                except Exception:
                    ok = False

            if not ok and seven_bin:
                try:
                    res = subprocess.run(
                        [seven_bin, "x", "-y", f"-o{out_dir}", str(arc_path)],
                        capture_output=True,
                        timeout=15,
                    )
                    ok = res.returncode == 0
                except Exception:
                    ok = False

            if not ok:
                return []

            all_files = [p for p in sorted(out_dir.rglob("*")) if p.is_file()]
            has_idx = any(p.suffix.lower() == ".idx" for p in all_files)
            extracted: list[Path] = []
            for p in all_files:
                if "__MACOSX" in p.parts:
                    continue
                saved = _write_extracted_subtitle(p.name, p.read_bytes(), target_dir, preferred_stem, has_idx)
                if saved is not None:
                    extracted.append(saved)
            return extracted


def _pick_subtitle_from_zip(raw_zip: bytes) -> tuple[str, bytes] | None:
    """Select the most plausible subtitle inside a ZIP archive for content inspection."""
    try:
        zf = zipfile.ZipFile(io.BytesIO(raw_zip))
    except zipfile.BadZipFile:
        return None

    with zf:
        infos = [info for info in zf.infolist() if not info.is_dir()]
        has_idx = any(info.filename.replace("\\", "/").rsplit("/", 1)[-1].lower().endswith(".idx") for info in infos)
        best: tuple[int, str, bytes] | None = None
        for info in infos:
            raw_name = info.filename
            if (info.flag_bits & 0x800) == 0:
                try:
                    raw_name = info.filename.encode("cp437").decode("gb18030")
                except Exception:
                    pass
            norm_path = raw_name.replace("\\", "/")
            if norm_path.startswith("__MACOSX/") or "/__MACOSX/" in norm_path:
                continue
            inner_name = norm_path.rsplit("/", 1)[-1]
            suffix = Path(inner_name).suffix.lower()
            if suffix not in SUBTITLE_EXTENSIONS:
                continue
            if suffix == ".sub" and has_idx:
                continue  # VobSub bitmap pair, not readable as text
            try:
                payload = zf.read(info.filename)
            except Exception:
                continue
            if not payload or inner_name.startswith("._"):
                continue

            low = inner_name.lower()
            score = 5 if suffix in {".srt", ".ass", ".ssa", ".vtt"} else 0
            score += bilingual_metadata_score(inner_name) * 5
            if any(tag in low for tag in ("eng", "english", ".en.", "_en")):
                score += 2
            if any(tag in low for tag in ("chs", "cht", "chi", "中", "简", "繁")):
                score += 1
            if best is None or score > best[0]:
                best = (score, inner_name, payload)
    return (best[1], best[2]) if best else None


def _write_extracted_subtitle(
    inner_name: str,
    payload: bytes,
    target_dir: Path,
    preferred_stem: str,
    has_idx: bool,
) -> Path | None:
    """Validate and save one subtitle file extracted from an archive."""
    if not inner_name or inner_name.startswith("._"):
        return None
    suffix = Path(inner_name).suffix.lower()
    if suffix not in SUBTITLE_EXTENSIONS:
        return None
    if not payload or (suffix == ".sub" and (has_idx or _is_binary_vobsub(payload))):
        return None
    clean_name = _sanitize_filename(Path(inner_name).stem) + suffix
    if preferred_stem:
        clean_name = f"{_sanitize_filename(preferred_stem)}.{clean_name}"
    dest = _unique_path(target_dir / clean_name)
    dest.write_bytes(payload)
    return dest


def _is_binary_vobsub(content: bytes) -> bool:
    head = content[:64]
    return b"\x00\x00\x01\xba" in head or b"\x00\x00\x01\xbd" in head


def _guess_filename_from_response(resp: httpx.Response, url: str, fallback_title: str, fmt: str) -> str:
    cd = resp.headers.get("content-disposition", "")
    m_star = re.search(r"filename\*\s*=\s*(?:UTF-8'')?\"?([^;\r\n\"]+)\"?", cd, re.IGNORECASE)
    if m_star:
        name = unquote(m_star.group(1)).strip()
        if name:
            return Path(name).name
    m = re.search(r'filename\s*=\s*"?([^";\r\n]+)"?', cd, re.IGNORECASE)
    if m:
        name = unquote(m.group(1)).strip()
        if name:
            return Path(name).name
    url_name = unquote(Path(url.split("?", 1)[0]).name)
    if url_name and "." in url_name:
        return url_name
    ext = fmt.split("/")[-1] if fmt else "srt"
    return f"{_sanitize_filename(fallback_title)}.{ext}"


def _sanitize_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", name).strip(" ._")
    return cleaned[:100] or "subtitle"


def _unique_path(path: Path) -> Path:
    if not path.exists():
        return path
    stem = path.stem
    suffix = path.suffix
    for i in range(1, 500):
        candidate = path.with_name(f"{stem}_{i}{suffix}")
        if not candidate.exists():
            return candidate
    return path
