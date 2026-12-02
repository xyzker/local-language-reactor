"""Multi-provider online subtitle search and download (Shooter hash, Xunlei CID, ASSRT, OpenSubtitles, SubDL)."""

from __future__ import annotations

import hashlib
import html
import io
import os
import re
import struct
import zipfile
from pathlib import Path
from urllib.parse import quote, urljoin

import httpx

from local_language_reactor.subtitles.models import SubtitleSearchResult
from local_language_reactor.subtitles.parser import SUBTITLE_EXTENSIONS

USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131.0.0.0 Safari/537.36"

NOISE_TOKENS_RE = re.compile(
    r"\b(1080p|2160p|4k|720p|480p|bluray|bdrip|brrip|webrip|web-dl|webdl|hdrip|dvdrip|"
    r"x264|x265|h264|h265|hevc|avc|aac|ac3|dts|ddp5\.1|atmos|10bit|8bit|hdr|dv|remux|"
    r"proper|repack|extended|uncut|unrated|internal|subbed|dubbed)\b",
    re.IGNORECASE,
)


def suggest_search_query(video_path: str | Path) -> str:
    """Clean a media filename into a movie/episode query string."""
    stem = Path(video_path).stem
    cleaned = re.sub(r"[._\[\]()]+", " ", stem)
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

    def search(
        self,
        query: str,
        video_path: str | Path | None = None,
        language: str = "all",
    ) -> tuple[list[SubtitleSearchResult], list[str]]:
        """Run hash + keyword searches across available providers.

        Returns `(results, status_notes)`.
        """
        results: list[SubtitleSearchResult] = []
        notes: list[str] = []

        # 1. File-hash providers when a local video is selected
        if video_path and Path(video_path).is_file():
            vp = Path(video_path)
            try:
                xl_items = self._search_xunlei_cid(vp)
                results.extend(xl_items)
                if xl_items:
                    notes.append(f"迅雷指纹命中 {len(xl_items)} 条")
            except Exception as exc:
                notes.append(f"迅雷指纹失败: {exc}")

            try:
                sh_items = self._search_shooter_hash(vp)
                results.extend(sh_items)
                if sh_items:
                    notes.append(f"射手指纹命中 {len(sh_items)} 条")
            except Exception as exc:
                notes.append(f"射手指纹失败: {exc}")

        clean_query = query.strip()
        if clean_query:
            # 2. ASSRT (API if token configured, otherwise clean HTML web search)
            try:
                if self.assrt_token:
                    assrt_items = self._search_assrt_api(clean_query)
                else:
                    assrt_items = self._search_assrt_web(clean_query)
                results.extend(assrt_items)
                if assrt_items:
                    notes.append(f"ASSRT 搜索 {len(assrt_items)} 条")
            except Exception as exc:
                notes.append(f"ASSRT 搜索失败: {exc}")

            # 3. Optional OpenSubtitles REST v1 (if API key provided)
            if self.opensubtitles_api_key:
                try:
                    os_items = self._search_opensubtitles(clean_query, video_path, language)
                    results.extend(os_items)
                    if os_items:
                        notes.append(f"OpenSubtitles 搜索 {len(os_items)} 条")
                except Exception as exc:
                    notes.append(f"OpenSubtitles 失败: {exc}")

            # 4. Optional SubDL API (if API key provided)
            if self.subdl_api_key:
                try:
                    sd_items = self._search_subdl(clean_query, language)
                    results.extend(sd_items)
                    if sd_items:
                        notes.append(f"SubDL 搜索 {len(sd_items)} 条")
                except Exception as exc:
                    notes.append(f"SubDL 失败: {exc}")

        if language != "all":
            results = self._filter_by_language(results, language)

        return results, notes

    @staticmethod
    def _filter_by_language(items: list[SubtitleSearchResult], language: str) -> list[SubtitleSearchResult]:
        want_en = language == "en"
        filtered: list[SubtitleSearchResult] = []
        for item in items:
            hay = f"{item.language} {item.title}".lower()
            if want_en:
                if any(k in hay for k in ("en", "eng", "英", "双语", "bilingual")):
                    filtered.append(item)
            else:
                if any(k in hay for k in ("zh", "cn", "ch", "中", "双语", "简", "繁")):
                    filtered.append(item)
        return filtered or items

    def _search_xunlei_cid(self, video_path: Path) -> list[SubtitleSearchResult]:
        cid = compute_xunlei_cid(video_path)
        if not cid:
            return []
        url = f"http://sub.xmp.sandai.net:8000/subxl/{cid}.json"
        resp = self._client.get(url)
        if resp.status_code != 200:
            return []
        data = resp.json()
        sublist = data.get("sublist") if isinstance(data, dict) else None
        if not isinstance(sublist, list):
            return []
        out: list[SubtitleSearchResult] = []
        for entry in sublist:
            if not isinstance(entry, dict):
                continue
            surl = str(entry.get("surl", "")).strip()
            sname = str(entry.get("sname", "")).strip()
            if not surl:
                continue
            ext = Path(sname).suffix.lstrip(".").lower() or "srt"
            out.append(
                SubtitleSearchResult(
                    provider="迅雷字幕库",
                    title=sname or f"{video_path.stem}.{ext}",
                    language=str(entry.get("language", "未知")),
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
        out: list[SubtitleSearchResult] = []
        seen_links: set[str] = set()
        for lang_param, lang_label in (("Eng", "English"), ("Chn", "中文/双语")):
            resp = self._client.post(
                "https://www.shooter.cn/api/subapi.php",
                data={
                    "filehash": filehash,
                    "pathinfo": str(video_path.name),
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
                desc = str(group.get("Desc", "")).strip()
                for f_item in group.get("Files", []):
                    link = str(f_item.get("Link", "")).strip()
                    ext = str(f_item.get("Ext", "srt")).strip().lower()
                    if not link or link in seen_links:
                        continue
                    seen_links.add(link)
                    out.append(
                        SubtitleSearchResult(
                            provider="Shooter指纹",
                            title=desc or f"{video_path.stem}.{ext}",
                            language=lang_label,
                            fmt=ext,
                            download_url=link,
                            release="精确视频指纹匹配",
                        )
                    )
        return out

    def _search_assrt_web(self, query: str) -> list[SubtitleSearchResult]:
        resp = self._client.get(f"https://assrt.net/sub/?searchword={quote(query)}")
        if resp.status_code != 200:
            return []
        raw_html = resp.text
        blocks = re.findall(
            r'<a[^>]+class="introtitle"[^>]+href="(/xml/sub/\d+/\d+\.xml)"[^>]*title="([^"]*)"',
            raw_html,
        )
        if not blocks:
            # Simpler fallback regex
            links = re.findall(r'href="(/xml/sub/\d+/\d+\.xml)"[^>]*>([^<]+)<', raw_html)
            blocks = [(href, html.unescape(txt).strip()) for href, txt in links]

        out: list[SubtitleSearchResult] = []
        seen: set[str] = set()
        for href, title in blocks:
            if href in seen:
                continue
            seen.add(href)
            clean_title = html.unescape(title).strip()
            if not clean_title:
                continue
            lang = "双语/英文" if any(k in clean_title.lower() for k in ("eng", "英", "双语")) else "中文/未知"
            out.append(
                SubtitleSearchResult(
                    provider="ASSRT(伪射手)",
                    title=clean_title,
                    language=lang,
                    fmt="zip/srt",
                    detail_id=urljoin("https://assrt.net", href),
                )
            )
            if len(out) >= 20:
                break
        return out

    def _search_assrt_api(self, query: str) -> list[SubtitleSearchResult]:
        resp = self._client.get(
            "https://api.assrt.net/v1/sub/search",
            params={"token": self.assrt_token, "q": query, "cnt": 15, "filelist": 1},
        )
        if resp.status_code != 200:
            return []
        data = resp.json()
        subs = data.get("sub", {}).get("subs", []) if isinstance(data, dict) else []
        out: list[SubtitleSearchResult] = []
        for s in subs:
            sub_id = s.get("id")
            if not sub_id:
                continue
            out.append(
                SubtitleSearchResult(
                    provider="ASSRT API",
                    title=str(s.get("native_name") or s.get("videoname") or f"Subtitle #{sub_id}"),
                    language=str(s.get("lang", {}).get("desc", "双语/未知")),
                    fmt=str(s.get("subtype", "srt")).lower(),
                    detail_id=str(sub_id),
                    release=str(s.get("release_site", "")),
                    extra={"api_mode": "1"},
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
        elif language == "zh":
            params["languages"] = "zh-cn,zh-tw"
        if video_path and Path(video_path).is_file():
            mhash, _ = compute_opensubtitles_hash(video_path)
            if mhash:
                params["moviehash"] = mhash

        resp = self._client.get("https://api.opensubtitles.com/api/v1/subtitles", params=params, headers=headers)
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
                )
            )
        return out

    def _search_subdl(self, query: str, language: str) -> list[SubtitleSearchResult]:
        params: dict[str, str] = {"api_key": self.subdl_api_key, "film_name": query}
        if language == "en":
            params["languages"] = "EN"
        elif language == "zh":
            params["languages"] = "ZH"
        resp = self._client.get("https://api.subdl.com/api/v1/subtitles", params=params)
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

        if item.provider == "ASSRT API" and self.assrt_token:
            resp = self._client.get(
                "https://api.assrt.net/v1/sub/detail",
                params={"token": self.assrt_token, "id": item.detail_id},
            )
            resp.raise_for_status()
            subs = resp.json().get("sub", {}).get("subs", [])
            if subs and subs[0].get("url"):
                return str(subs[0]["url"])

        if item.provider == "ASSRT(伪射手)" and item.detail_id:
            resp = self._client.get(item.detail_id)
            resp.raise_for_status()
            m = re.search(r'href="(/download/[^"]+)"', resp.text)
            if m:
                return urljoin("https://assrt.net", m.group(1))

        if item.provider == "OpenSubtitles" and self.opensubtitles_api_key and item.detail_id:
            resp = self._client.post(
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
        """Download subtitle (or zip archive) and return extracted subtitle file paths."""
        target_dir.mkdir(parents=True, exist_ok=True)
        url = self.resolve_download_url(item)
        resp = self._client.get(url)
        resp.raise_for_status()
        content = resp.content
        if not content:
            raise RuntimeError("下载的字幕内容为空")

        filename = _guess_filename_from_response(resp, url, item.title, item.fmt)
        lower_name = filename.lower()

        # Check ZIP magic bytes PK\x03\x04
        if content[:4] == b"PK\x03\x04" or lower_name.endswith(".zip"):
            return self._extract_zip_subtitles(content, target_dir, preferred_stem)

        if lower_name.endswith((".rar", ".7z")) or content[:4] in (b"Rar!", b"7z\xbc\xaf"):
            raw_archive = target_dir / filename
            raw_archive.write_bytes(content)
            raise RuntimeError(
                f"该条字幕为 {raw_archive.suffix.upper()} 压缩包（已保存至 {raw_archive}），请选择 .zip 或 .srt/.ass 条目，或手动解压后加载。"
            )

        ext = Path(filename).suffix.lower()
        if ext not in SUBTITLE_EXTENSIONS:
            ext = f".{item.fmt}" if f".{item.fmt}" in SUBTITLE_EXTENSIONS else ".srt"
        safe_stem = _sanitize_filename(preferred_stem or Path(filename).stem or item.title)
        out_path = _unique_path(target_dir / f"{safe_stem}{ext}")
        out_path.write_bytes(content)
        return [out_path]

    @staticmethod
    def _extract_zip_subtitles(raw_zip: bytes, target_dir: Path, preferred_stem: str) -> list[Path]:
        extracted: list[Path] = []
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            for info in zf.infolist():
                if info.is_dir():
                    continue
                inner_name = Path(info.filename).name
                if not inner_name or Path(inner_name).suffix.lower() not in SUBTITLE_EXTENSIONS:
                    continue
                # Fix ZIP CP437 mojibake for Chinese filenames when UTF-8 flag isn't set
                if (info.flag_bits & 0x800) == 0:
                    try:
                        inner_name = Path(info.filename.encode("cp437").decode("gb18030")).name
                    except Exception:
                        pass
                clean_name = _sanitize_filename(Path(inner_name).stem) + Path(inner_name).suffix.lower()
                if preferred_stem:
                    clean_name = f"{_sanitize_filename(preferred_stem)}.{clean_name}"
                dest = _unique_path(target_dir / clean_name)
                dest.write_bytes(zf.read(info.filename))
                extracted.append(dest)
        if not extracted:
            raise RuntimeError("ZIP 压缩包内未找到 .srt / .ass / .vtt 字幕文件")
        return extracted


def _guess_filename_from_response(resp: httpx.Response, url: str, fallback_title: str, fmt: str) -> str:
    cd = resp.headers.get("content-disposition", "")
    m = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', cd, re.IGNORECASE)
    if m:
        return Path(m.group(1)).name
    url_name = Path(url.split("?", 1)[0]).name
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
