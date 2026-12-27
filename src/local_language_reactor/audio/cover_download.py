"""Search and download album cover art from public cover sources.

Sources:
* NetEase Cloud Music public search API (album ``picUrl``) — broad Chinese/Japanese/Western
  catalog and reachable from mainland China without an API key.
* iTunes Search API (artwork URL upgraded to 600x600) — fallback when NetEase has no match.

Results are ranked by normalized title / artist / album similarity so a query for
``柴田淳 - 夢`` prefers the album ``ため息`` entry instead of an unrelated song whose album
title happens to contain ``夢``.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import httpx
from PySide6.QtGui import QImage

from local_language_reactor.audio.cover import sanitize_cover_stem

USER_AGENT = "LocalLanguageReactor/1.1.0 (local desktop player)"
NETEASE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
    ),
    "Referer": "https://music.163.com/",
    "Accept": "application/json, text/plain, */*",
}
_ITUNES_ARTWORK_RE = re.compile(r"/\d+x\d+bb(?:-\d+)?\.(jpg|jpeg|png|webp)$", re.IGNORECASE)


class CoverDownloadError(RuntimeError):
    """Raised when no usable album cover can be found or saved."""


@dataclass(slots=True)
class CoverDownloadResult:
    path: Path
    source: str
    image_url: str = ""


@dataclass(slots=True)
class _CoverCandidate:
    title: str
    artist: str
    album: str
    url: str
    source: str
    score: int = 0


def _normalize(text: object) -> str:
    value = unicodedata.normalize("NFKC", str(text or "")).casefold()
    return re.sub(r"[\W_]+", "", value, flags=re.UNICODE)


def _similarity(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return 0.8
    sa, sb = set(a), set(b)
    union = len(sa | sb)
    return len(sa & sb) / union if union else 0.0


def _score_candidate(
    title: str,
    artist: str,
    album: str,
    cand_title: str,
    cand_artist: str,
    cand_album: str,
) -> int:
    title_n, cand_title_n = _normalize(title), _normalize(cand_title)
    artist_n, cand_artist_n = _normalize(artist), _normalize(cand_artist)
    album_n, cand_album_n = _normalize(album), _normalize(cand_album)

    score = 0
    if title_n and cand_title_n:
        ts = _similarity(title_n, cand_title_n)
        if ts >= 1.0:
            score += 100
        elif ts >= 0.8:
            score += 65
        else:
            score += int(35 * ts)
    if artist_n and cand_artist_n:
        ars = _similarity(artist_n, cand_artist_n)
        if ars >= 1.0:
            score += 50
        elif ars >= 0.8:
            score += 35
        else:
            score += int(25 * ars)
    if album_n and cand_album_n:
        als = _similarity(album_n, cand_album_n)
        if als >= 1.0:
            score += 40
        elif als >= 0.8:
            score += 20
    return score


def _client(timeout: float) -> httpx.Client:
    return httpx.Client(
        timeout=float(timeout),
        follow_redirects=True,
        headers={"User-Agent": USER_AGENT},
    )


def _netease_image_url(pic_url: str) -> str:
    url = str(pic_url or "").strip()
    if not url:
        return ""
    if url.startswith("http://"):
        url = "https://" + url[len("http://") :]
    url = url.split("?", 1)[0]
    return url + "?param=600y600"


def _netease_search(client: httpx.Client, query: str) -> list[dict]:
    if not query.strip():
        return []
    for url, params in (
        (
            "https://music.163.com/api/cloudsearch/pc",
            {"s": query, "type": 1, "limit": 15, "offset": 0},
        ),
        (
            "https://music.163.com/api/search/get/web",
            {"s": query, "type": 1, "limit": 15, "offset": 0},
        ),
    ):
        try:
            resp = client.get(url, params=params, headers=NETEASE_HEADERS)
            if resp.status_code >= 400:
                continue
            data = resp.json()
        except Exception:
            continue
        result = data.get("result") if isinstance(data, dict) else None
        songs = (result or {}).get("songs") if isinstance(result, dict) else None
        if isinstance(songs, list) and songs:
            return songs
    return []


def _netease_candidates(
    client: httpx.Client, title: str, artist: str, album: str
) -> list[_CoverCandidate]:
    queries: list[str] = []
    if artist and title and album:
        queries.append(f"{artist} {title} {album}")
    if artist and title:
        queries.append(f"{artist} {title}")
    if title:
        queries.append(title)
    elif artist:
        queries.append(artist)

    candidates: list[_CoverCandidate] = []
    seen_urls: set[str] = set()
    seen_queries: set[str] = set()
    for query in queries:
        if query in seen_queries:
            continue
        seen_queries.add(query)
        songs = _netease_search(client, query)
        for song in songs:
            if not isinstance(song, dict):
                continue
            album_obj = song.get("al") or song.get("album") or {}
            if not isinstance(album_obj, dict):
                continue
            pic_url = _netease_image_url(str(album_obj.get("picUrl") or ""))
            if not pic_url or pic_url in seen_urls:
                continue
            seen_urls.add(pic_url)
            artists_raw = song.get("ar") or song.get("artists") or []
            artist_names = [
                str(item.get("name") or "").strip()
                for item in (artists_raw if isinstance(artists_raw, list) else [])
                if isinstance(item, dict) and str(item.get("name") or "").strip()
            ]
            cand = _CoverCandidate(
                title=str(song.get("name") or "").strip(),
                artist=" / ".join(artist_names),
                album=str(album_obj.get("name") or "").strip(),
                url=pic_url,
                source="网易云音乐",
            )
            cand.score = _score_candidate(title, artist, album, cand.title, cand.artist, cand.album)
            candidates.append(cand)
        candidates.sort(key=lambda item: item.score, reverse=True)
        if candidates and candidates[0].score >= 120:
            break
    return candidates


def _itunes_artwork_url(url: str) -> str:
    raw = str(url or "").strip()
    if not raw:
        return ""
    upgraded, count = _ITUNES_ARTWORK_RE.subn(r"/600x600bb.\1", raw)
    if count:
        return upgraded
    # Common artworkUrl100 form ending in /100x100bb.jpg without a leading slash case.
    return raw.replace("100x100bb", "600x600bb")


def _itunes_candidates(
    client: httpx.Client, title: str, artist: str, album: str
) -> list[_CoverCandidate]:
    term = " ".join(part for part in (artist, title) if part).strip() or title
    if not term:
        return []
    candidates: list[_CoverCandidate] = []
    seen_urls: set[str] = set()
    for country in ("JP", "US"):
        try:
            resp = client.get(
                "https://itunes.apple.com/search",
                params={"term": term, "entity": "song", "limit": 10, "country": country},
                headers={"User-Agent": USER_AGENT},
            )
            if resp.status_code >= 400:
                continue
            data = resp.json()
        except Exception:
            continue
        for item in (data.get("results") if isinstance(data, dict) else []) or []:
            if not isinstance(item, dict):
                continue
            art_url = _itunes_artwork_url(str(item.get("artworkUrl100") or ""))
            if not art_url or art_url in seen_urls:
                continue
            seen_urls.add(art_url)
            cand = _CoverCandidate(
                title=str(item.get("trackName") or "").strip(),
                artist=str(item.get("artistName") or "").strip(),
                album=str(item.get("collectionName") or "").strip(),
                url=art_url,
                source="iTunes",
            )
            cand.score = _score_candidate(title, artist, album, cand.title, cand.artist, cand.album)
            candidates.append(cand)
        candidates.sort(key=lambda item: item.score, reverse=True)
        if candidates and candidates[0].score >= 120:
            break
    return candidates


def _fetch_image(client: httpx.Client, url: str) -> tuple[bytes, QImage]:
    resp = client.get(url, headers={"User-Agent": USER_AGENT})
    if resp.status_code >= 400:
        raise CoverDownloadError(f"图片下载失败 (HTTP {resp.status_code})")
    data = bytes(resp.content or b"")
    if len(data) < 64:
        raise CoverDownloadError("图片内容为空")
    image = QImage.fromData(data)
    if image.isNull():
        raise CoverDownloadError("下载的内容不是有效图片")
    return data, image


def _detect_extension(data: bytes) -> str:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return "webp"
    if data.startswith(b"\xff\xd8\xff"):
        return "jpg"
    return ""


def _target_cover_path(directory: Path, preferred_stem: str, album: str, ext: str) -> Path:
    # Album-named covers (e.g. ため息.jpg) are shared by every track in the folder, even
    # when the folder itself carries a prefix/suffix such as "[2003] ため息".
    album_stem = sanitize_cover_stem(album)
    if album_stem:
        return directory / f"{album_stem}.{ext}"
    stem = sanitize_cover_stem(preferred_stem) or "cover"
    return directory / f"{stem}.{ext}"


def _write_cover(data: bytes, image: QImage, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    ext = _detect_extension(data)
    if ext and path.suffix.lower().lstrip(".") in (ext, "jpeg" if ext == "jpg" else ext):
        tmp_path.write_bytes(data)
    else:
        # Re-encode unusual formats (GIF/BMP/etc.) to PNG so QImage and sidecar loading agree.
        if not image.save(str(tmp_path), "PNG"):
            raise CoverDownloadError("保存封面图片失败")
    tmp_path.replace(path)


def download_album_cover(
    title: str,
    artist: str = "",
    album: str = "",
    *,
    dest_dir: str | Path,
    preferred_stem: str = "",
    timeout: float = 12.0,
) -> CoverDownloadResult:
    """Search and save an album cover next to the music file.

    The returned path is named after the album (``<album>.<ext>``, e.g. ``ため息.jpg``)
    when album metadata is available so every track in the same folder shares it;
    otherwise it falls back to ``<preferred_stem>.<ext>``.  Both album-named and
    song-named covers are auto-discovered by
    :func:`local_language_reactor.audio.cover.extract_album_art`.
    """
    title = str(title or "").strip()
    artist = str(artist or "").strip()
    album = str(album or "").strip()
    if not title and not artist:
        raise CoverDownloadError("缺少歌曲名称，无法搜索专辑封面")
    directory = Path(dest_dir)

    client = _client(timeout)
    try:
        sources = [
            lambda: _netease_candidates(client, title, artist, album),
            lambda: _itunes_candidates(client, title, artist, album),
        ]
        last_error = ""
        title_n = _normalize(title)
        for source_fn in sources:
            try:
                candidates = source_fn()
            except Exception as exc:
                last_error = str(exc)
                continue
            candidates.sort(key=lambda item: item.score, reverse=True)
            for candidate in candidates:
                # Require at least a meaningful title match so an unrelated album whose
                # name contains the song title (e.g. "あなたと見た夢...") is not chosen.
                if candidate.score < 60:
                    break
                if title_n and _similarity(title_n, _normalize(candidate.title)) < 0.5:
                    continue
                try:
                    data, image = _fetch_image(client, candidate.url)
                except Exception as exc:
                    last_error = str(exc)
                    continue
                ext = _detect_extension(data)
                if not ext:
                    # Normalize GIF/BMP/etc. to PNG.
                    tmp = directory / f".cover_download_{candidate.source}.png"
                    directory.mkdir(parents=True, exist_ok=True)
                    try:
                        if not image.save(str(tmp), "PNG"):
                            continue
                        data = tmp.read_bytes()
                    finally:
                        tmp.unlink(missing_ok=True)
                    ext = "png"
                target = _target_cover_path(directory, preferred_stem, album, ext)
                try:
                    _write_cover(data, image, target)
                except Exception as exc:
                    last_error = str(exc)
                    continue
                return CoverDownloadResult(path=target, source=candidate.source, image_url=candidate.url)
        if last_error:
            raise CoverDownloadError(f"未找到匹配的专辑封面（{last_error}）")
        raise CoverDownloadError("未找到匹配的专辑封面")
    finally:
        client.close()
