"""Tests for subtitle search helpers, providers, archive extraction, and MKV EBML extraction."""

import base64
import gzip
import io
import json
import struct
import zipfile

import pytest

from local_language_reactor.subtitles.extract import extract_mkv_text_subtitles
from local_language_reactor.subtitles.models import SubtitleSearchResult
from local_language_reactor.subtitles.searcher import (
    SubtitleSearcher,
    compute_opensubtitles_hash,
    compute_shooter_hash,
    compute_xunlei_cid,
    suggest_search_query,
)


def test_suggest_search_query():
    assert suggest_search_query("Inception.2010.1080p.BluRay.x264-SPARKS.mkv") == "Inception 2010"
    assert suggest_search_query("Breaking.Bad.S01E01.720p.WEB-DL.mp4") == "Breaking Bad S01E01"
    assert suggest_search_query("Batman Begins 2005 (2160p x265 10bit FS97 Joy).mkv") == "Batman Begins 2005"
    assert suggest_search_query("The.Matrix.(1999).[1080p.x265-RARBG].mkv") == "The Matrix 1999"


def test_video_hashes_deterministic(tmp_path):
    vid = tmp_path / "sample.mkv"
    vid.write_bytes(bytes(range(256)) * 600)  # 153,600 bytes > 64KB
    sh = compute_shooter_hash(vid)
    assert len(sh.split(";")) == 4
    cid = compute_xunlei_cid(vid)
    assert len(cid) == 40
    osh, sz = compute_opensubtitles_hash(vid)
    assert len(osh) == 16 and sz == 153600


class _MockResp:
    def __init__(self, content: bytes = b"", status_code: int = 200, headers: dict | None = None):
        self.content = content
        self.status_code = status_code
        self.headers = headers or {}

    @property
    def text(self) -> str:
        return self.content.decode("utf-8", errors="replace")

    def json(self):
        return json.loads(self.content.decode("utf-8"))

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")


def test_xunlei_malformed_utf8_and_gbk_json(tmp_path, monkeypatch):
    vid = tmp_path / "Batman.Begins.2005.mkv"
    vid.write_bytes(b"0" * 1024)

    # Simulate Xunlei response with UTF-8 header + corrupted byte sequence + URL-encoded Windows path
    malformed_payload = (
        b'{"sublist":[{"scid":"ABC","sname":"I%3A%5CSubs%5C%E8%9D%99%E8%9D%A0%E4%BE%A0.chs.srt",'
        b'"language":"\xe7\xb9?\xe4\xbd\x93","rate":"5","surl":"http://example.com/1.srt"}]}'
    )
    searcher = SubtitleSearcher()
    monkeypatch.setattr(
        searcher._client,
        "get",
        lambda _url, **_kw: _MockResp(malformed_payload, headers={"content-type": "application/json;charset=utf-8"}),
    )
    items = searcher._search_xunlei_cid(vid)
    assert len(items) == 1
    assert items[0].title == "蝙蝠侠.chs.srt"
    assert items[0].fmt == "srt"

    # Pure GB18030 payload without charset header
    gbk_payload = (
        '{"sublist":[{"scid":"DEF","sname":"电影字幕.ass","language":"简体中文","surl":"http://example.com/2.ass"}]}'
    ).encode("gb18030")
    monkeypatch.setattr(searcher._client, "get", lambda _url, **_kw: _MockResp(gbk_payload))
    items_gbk = searcher._search_xunlei_cid(vid)
    assert len(items_gbk) == 1
    assert items_gbk[0].title == "电影字幕.ass"
    assert items_gbk[0].language == "简体中文"
    searcher.close()


def test_shooter_cleaned_filename_fallback_and_vobsub_skip(tmp_path, monkeypatch):
    vid = tmp_path / "Batman Begins 2005 (2160p x265 10bit FS97 Joy).mkv"
    vid.write_bytes(b"A" * 16384)

    seen_pathinfos: list[str] = []

    def fake_post(_url, data=None, **_kw):
        seen_pathinfos.append(data["pathinfo"])
        if "FS97" in data["pathinfo"]:
            return _MockResp(b"\xff")
        if data["lang"] == "Eng":
            return _MockResp(
                json.dumps(
                    [
                        {
                            "Desc": "",
                            "Files": [
                                {"Ext": "sub", "Link": "https://shooter.cn/vob.sub"},
                                {"Ext": "idx", "Link": "https://shooter.cn/vob.idx"},
                            ],
                        },
                        {
                            "Desc": "Batman.Begins.2005.Eng",
                            "Files": [{"Ext": "srt", "Link": "https://shooter.cn/ok.srt"}],
                        },
                    ]
                ).encode("utf-8")
            )
        return _MockResp(b"\xff")

    searcher = SubtitleSearcher()
    monkeypatch.setattr(searcher._client, "post", fake_post)
    items = searcher._search_shooter_hash(vid)
    assert any(p == "Batman Begins 2005.mkv" for p in seen_pathinfos)
    assert len(items) == 1
    assert items[0].fmt == "srt"
    assert items[0].download_url == "https://shooter.cn/ok.srt"
    assert items[0].release == "文件名匹配(射手)"
    searcher.close()


def test_opensubtitles_legacy_search_and_gzip_download(tmp_path, monkeypatch):
    srt_bytes = b"1\r\n00:00:01,000 --> 00:00:03,000\r\nHello Gotham\r\n"
    gz_bytes = gzip.compress(srt_bytes)

    os_json = [
        {
            "IDSubtitleFile": "101",
            "SubFileName": "Batman.Begins.2005.EN.srt",
            "LanguageName": "English",
            "ISO639": "en",
            "SubFormat": "srt",
            "SubDownloadsCnt": "5000",
            "SubRating": "9.5",
            "MovieReleaseName": "Batman.Begins.2005.BluRay",
            "SubDownloadLink": "https://dl.opensubtitles.org/en/download/filead/101.gz",
            "MatchedBy": "fulltext",
        },
        {
            "IDSubtitleFile": "102",
            "SubFileName": "Batman.Begins.2005.FR.srt",
            "LanguageName": "French",
            "ISO639": "fr",
            "SubFormat": "srt",
            "SubDownloadsCnt": "9999",
            "SubDownloadLink": "https://dl.opensubtitles.org/en/download/filead/102.gz",
        },
    ]

    def fake_get(url, **_kw):
        if "rest.opensubtitles.org" in url:
            return _MockResp(json.dumps(os_json).encode("utf-8"))
        if "dl.opensubtitles.org" in url:
            return _MockResp(
                gz_bytes,
                headers={"content-disposition": 'attachment; filename="Batman.Begins.2005.EN.srt.gz"'},
            )
        return _MockResp(status_code=404)

    searcher = SubtitleSearcher()
    monkeypatch.setattr(searcher._client, "get", fake_get)
    items = searcher._search_opensubtitles_legacy("Batman Begins 2005", "en")
    filtered = searcher._filter_by_language(items, "en")
    assert len(filtered) == 1
    assert filtered[0].title == "Batman.Begins.2005.EN.srt"

    paths = searcher.download_to_directory(filtered[0], tmp_path, preferred_stem="Batman Begins")
    assert len(paths) == 1
    assert paths[0].name == "Batman Begins.srt"
    assert "Hello Gotham" in paths[0].read_text(encoding="utf-8")
    searcher.close()


def test_yts_subs_search_and_resolve_base64(tmp_path, monkeypatch):
    search_html = """
    <ul class="media-list">
      <li class="media media-movie-clickable">
        <a href="/movie-imdb/tt0372784"><h3 class="media-heading">Batman Begins</h3></a>
        <span>2005</span>
      </li>
    </ul>
    """
    movie_html = """
    <table>
      <tr data-id="1">
        <td class="rating-cell"><span class="label">14</span></td>
        <td class="flag-cell"><span class="sub-lang">English</span></td>
        <td><a href="/subtitles/batman-begins-en-1"><span class="text-muted">subtitle</span> Batman.Begins.2005.BluRay</a></td>
      </tr>
      <tr data-id="2">
        <td class="rating-cell"><span class="label">5</span></td>
        <td class="flag-cell"><span class="sub-lang">French</span></td>
        <td><a href="/subtitles/batman-begins-fr-2">Batman.Begins.FR</a></td>
      </tr>
    </table>
    """
    zip_url = "https://subtitles.yts-subs.com/subtitles/batman-begins-en-1.zip"
    b64_url = base64.b64encode(zip_url.encode("utf-8")).decode("ascii")
    detail_html = f'<a class="download-subtitle" data-link="{b64_url}">Download</a>'

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("Batman.Begins.2005.eng.srt", "1\n00:00:01,000 --> 00:00:02,000\nWhy do we fall?\n")
    raw_zip = buf.getvalue()

    requested_urls: list[str] = []

    def fake_get(url, **_kw):
        requested_urls.append(url)
        if "/search/" in url:
            return _MockResp(search_html.encode("utf-8"))
        if "/movie-imdb/tt0372784" in url:
            return _MockResp(movie_html.encode("utf-8"))
        if "/subtitles/batman-begins-en-1.zip" in url:
            return _MockResp(raw_zip)
        if "/subtitles/batman-begins-en-1" in url:
            return _MockResp(detail_html.encode("utf-8"))
        return _MockResp(status_code=404)

    searcher = SubtitleSearcher()
    monkeypatch.setattr(searcher._client, "get", fake_get)
    items = searcher._search_yts_subs("Batman Begins 2005", "en")
    assert any("/search/Batman%20Begins" in u for u in requested_urls)
    assert len(items) == 1
    assert items[0].provider == "YTS-Subs"
    assert "Batman.Begins.2005.BluRay" in items[0].title

    paths = searcher.download_to_directory(items[0], tmp_path, preferred_stem="Batman")
    assert len(paths) == 1
    assert "Why do we fall?" in paths[0].read_text(encoding="utf-8")
    searcher.close()


def test_assrt_web_nested_span_title_parsing(monkeypatch):
    html_body = """
    <div class="resultcard">
      <a class="introtitle" href="/xml/sub/616/616653.xml" title="蝙蝠侠：侠影之谜 Batman.Begins.2005.BluRay 双语">
        蝙蝠侠：侠影之谜 <span class="hilight">Batman</span>.Begins.2005
      </a>
    </div>
    """
    detail_html = '<a class="btn" href="/download/616653/batman.zip">Download</a>'

    def fake_get(url, **_kw):
        if "/sub/?" in url:
            return _MockResp(html_body.encode("utf-8"))
        if "/xml/sub/616/616653.xml" in url:
            return _MockResp(detail_html.encode("utf-8"))
        return _MockResp(status_code=404)

    searcher = SubtitleSearcher()
    monkeypatch.setattr(searcher._client, "get", fake_get)
    items = searcher._search_assrt_web("Batman Begins 2005")
    assert len(items) == 1
    assert "Batman.Begins.2005.BluRay" in items[0].title
    assert searcher.resolve_download_url(items[0]) == "https://secure.assrt.net/download/616653/batman.zip"
    searcher.close()


def test_filter_by_language_avoids_false_substring_matches():
    items = [
        SubtitleSearchResult(provider="P", title="Movie.French.srt", language="French"),
        SubtitleSearchResult(provider="P", title="Movie.Dutch.srt", language="Dutch"),
        SubtitleSearchResult(provider="P", title="Movie.Bengali.srt", language="Bengali"),
        SubtitleSearchResult(provider="P", title="Movie.English.srt", language="English"),
        SubtitleSearchResult(provider="P", title="Movie.中英双语.ass", language="中文/双语"),
    ]
    en_res = SubtitleSearcher._filter_by_language(items, "en")
    assert [it.language for it in en_res] == ["English", "中文/双语"]
    zh_res = SubtitleSearcher._filter_by_language(items, "zh")
    assert [it.language for it in zh_res] == ["中文/双语"]


def test_zip_subtitle_extraction(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "ignore me")
        zf.writestr("__MACOSX/._Movie.en.srt", b"\x00\x05\x16\x07mac-appledouble")
        zf.writestr("Movie.en.srt", "1\n00:00:01,000 --> 00:00:02,000\nHello from zip\n")
    raw_zip = buf.getvalue()

    class DummyResp:
        status_code = 200
        content = raw_zip
        headers = {"content-disposition": 'attachment; filename="subs.zip"'}

        def raise_for_status(self):
            pass

    searcher = SubtitleSearcher()
    monkeypatch.setattr(searcher._client, "get", lambda _url: DummyResp())
    item = SubtitleSearchResult(provider="Test", title="Movie", language="en", fmt="zip", download_url="https://x/s.zip")
    out_paths = searcher.download_to_directory(item, tmp_path, preferred_stem="Movie")
    assert len(out_paths) == 1
    assert out_paths[0].name == "Movie.Movie.en.srt"
    assert "Hello from zip" in out_paths[0].read_text(encoding="utf-8")


def test_download_rejects_html_and_binary_vobsub(tmp_path, monkeypatch):
    searcher = SubtitleSearcher()

    monkeypatch.setattr(searcher._client, "get", lambda _url: _MockResp(b"<!DOCTYPE html><html><body>Error</body></html>"))
    item_html = SubtitleSearchResult(provider="Test", title="Movie", language="en", fmt="srt", download_url="https://x/1.srt")
    with pytest.raises(RuntimeError, match="网页"):
        searcher.download_to_directory(item_html, tmp_path)

    monkeypatch.setattr(searcher._client, "get", lambda _url: _MockResp(b"\x01\x89\xc3\xf8\x00\x00\x01\xbd" + b"\x00" * 64))
    item_vob = SubtitleSearchResult(provider="Test", title="Movie", language="en", fmt="sub", download_url="https://x/1.sub")
    with pytest.raises(RuntimeError, match="VobSub"):
        searcher.download_to_directory(item_vob, tmp_path)
    searcher.close()


def test_subtitle_dialog_preserves_custom_query_on_refresh(tmp_path):
    from PySide6.QtWidgets import QApplication

    from local_language_reactor.config import AppSettings
    from local_language_reactor.ui.subtitle_dialog import SubtitleStudioDialog

    app = QApplication.instance() or QApplication([])
    vid = tmp_path / "Batman Begins 2005 (2160p x265 10bit FS97 Joy).mkv"
    vid.write_bytes(b"0")

    dlg = SubtitleStudioDialog(
        settings=AppSettings(),
        download_fallback_dir=tmp_path,
        get_video_path=lambda: str(vid),
        get_video_time_ms=lambda: 0,
        get_tracks=lambda: ([], -1),
        get_cues=lambda: ([], []),
    )
    assert dlg._search_input.text() == "Batman Begins 2005"
    dlg._search_input.setText("Batman Begins")
    dlg.refresh_state()
    assert dlg._search_input.text() == "Batman Begins"

    item = SubtitleSearchResult(provider="OpenSubtitles", title="Batman.srt", language="English", fmt="srt")
    dlg._on_search_finished(dlg._search_seq, [item], ["OpenSubtitles 1 条"], "")
    assert dlg._res_table.rowCount() == 1
    dlg.close()
    app.processEvents()


def _ebml_elem(elem_id: int, payload: bytes) -> bytes:
    id_len = (elem_id.bit_length() + 7) // 8
    id_bytes = elem_id.to_bytes(id_len, "big")
    sz = len(payload)
    if sz < 0x7F:
        sz_bytes = bytes([0x80 | sz])
    elif sz < 0x3FFF:
        sz_bytes = (0x4000 | sz).to_bytes(2, "big")
    else:
        sz_bytes = (0x20000000 | sz).to_bytes(4, "big")
    return id_bytes + sz_bytes + payload


def test_extract_mkv_text_subtitles(tmp_path):
    # Construct a minimal valid Matroska EBML file with 1 S_TEXT/UTF8 subtitle track and 1 Cluster
    track_entry = (
        _ebml_elem(0xD7, b"\x02")  # TrackNumber = 2
        + _ebml_elem(0x83, b"\x11")  # TrackType = 0x11 (subtitle)
        + _ebml_elem(0x86, b"S_TEXT/UTF8")
        + _ebml_elem(0x22B59C, b"eng")
        + _ebml_elem(0x536E, b"English")
    )
    tracks = _ebml_elem(0xAE, track_entry)
    tracks_elem = _ebml_elem(0x1654AE6B, tracks)

    # BlockGroup inside Cluster at timestamp 1000ms: track 2 (vint 0x82), rel_ts=500, flags=0, dur=2200ms
    block_payload = bytes([0x82]) + struct.pack(">hB", 500, 0) + b"Hello MKV\n\xe4\xbd\xa0\xe5\xa5\xbd"
    block_group = _ebml_elem(0xA1, block_payload) + _ebml_elem(0x9B, (2200).to_bytes(2, "big"))
    cluster = _ebml_elem(0xE7, (1000).to_bytes(2, "big")) + _ebml_elem(0xA0, block_group)
    cluster_elem = _ebml_elem(0x1F43B675, cluster)

    segment = _ebml_elem(0x18538067, tracks_elem + cluster_elem)
    ebml_header = _ebml_elem(0x1A45DFA3, b"\x42\x86\x81\x01")
    mkv_path = tmp_path / "sample.mkv"
    mkv_path.write_bytes(ebml_header + segment)

    extracted = extract_mkv_text_subtitles(mkv_path)
    assert len(extracted) == 1
    tr = extracted[0]
    assert tr.language == "eng"
    assert len(tr.cues) == 1
    assert tr.cues[0].start_ms == 1500
    assert tr.cues[0].end_ms == 3700
    assert tr.cues[0].text == "Hello MKV"
    assert tr.cues[0].secondary_text == "你好"
