"""Tests for subtitle search helpers, ZIP extraction, and MKV EBML subtitle extraction."""

import io
import struct
import zipfile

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


def test_video_hashes_deterministic(tmp_path):
    vid = tmp_path / "sample.mkv"
    vid.write_bytes(bytes(range(256)) * 600)  # 153,600 bytes > 64KB
    sh = compute_shooter_hash(vid)
    assert len(sh.split(";")) == 4
    cid = compute_xunlei_cid(vid)
    assert len(cid) == 40
    osh, sz = compute_opensubtitles_hash(vid)
    assert len(osh) == 16 and sz == 153600


def test_zip_subtitle_extraction(tmp_path, monkeypatch):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("readme.txt", "ignore me")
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
