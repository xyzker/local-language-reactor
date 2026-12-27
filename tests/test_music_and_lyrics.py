"""Tests for music playback mode, LRC parsing, and online lyric download."""

from __future__ import annotations

import time
from pathlib import Path

import httpx
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QImage
from PySide6.QtWidgets import QApplication

from local_language_reactor.config import APP_NAME, AUDIO_EXTENSIONS, MEDIA_EXTENSIONS, VIDEO_EXTENSIONS, is_audio_path, is_media_path
from local_language_reactor.subtitles.lyrics import (
    LyricSearcher,
    LyricSearchResult,
    guess_lyric_query,
    merge_lrc_translation,
    parse_lrc_metadata,
    parse_lrc_text,
)
from local_language_reactor.subtitles.parser import discover_local_subtitles, load_subtitle_file


def _ensure_qt_app() -> QApplication:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    return QApplication.instance() or QApplication([])


SAMPLE_LRC = """[ti:Lemon]
[ar:米津玄師]
[al:STRAY SHEEP]
[offset:100]
[00:00.000]作词 : 米津玄師
[00:01.000]<00:01.000>夢ならば<00:01.500>どれほどよかったでしょう
[00:07.000]未だにあなたのことを夢にみる
[00:07.000]至今仍能与你在梦中相遇
[00:12.500][02:00.000]巡り会えた
"""


def test_audio_extensions_are_distinct_from_video_and_media_includes_both():
    assert ".mp3" in AUDIO_EXTENSIONS and ".flac" in AUDIO_EXTENSIONS
    assert not (set(AUDIO_EXTENSIONS) & set(VIDEO_EXTENSIONS))
    assert len(set(MEDIA_EXTENSIONS)) == len(MEDIA_EXTENSIONS)
    assert set(MEDIA_EXTENSIONS) == set(VIDEO_EXTENSIONS) | set(AUDIO_EXTENSIONS)
    assert is_audio_path("song.MP3")
    assert is_media_path("movie.mkv") and is_media_path("song.flac")
    assert not is_audio_path("movie.mp4") and not is_media_path("note.txt")


def test_parse_lrc_handles_offset_multiple_timestamps_word_tags_and_translation():
    cues = parse_lrc_text(SAMPLE_LRC, duration_ms=180_000)
    assert len(cues) == 5
    # offset:100 shifts timestamps 100ms earlier and is clamped at zero
    assert cues[0].start_ms == 0
    assert cues[1].start_ms == 900
    assert cues[1].text == "夢ならばどれほどよかったでしょう"
    assert cues[1].secondary_text == ""
    # Translation before or after the original at the same timestamp pairs cleanly.
    assert cues[2].start_ms == 6_900
    assert cues[2].text == "未だにあなたのことを夢にみる"
    assert cues[2].secondary_text == "至今仍能与你在梦中相遇"
    assert cues[3].start_ms == 12_400
    assert cues[3].text == "巡り会えた"
    assert cues[4].start_ms == 119_900
    # Each cue ends before the next starts and never lingers forever.
    for cue, nxt in zip(cues, cues[1:]):
        assert cue.end_ms < nxt.start_ms
        assert cue.end_ms - cue.start_ms <= 25_000
    assert cues[-1].end_ms <= 180_000
    assert parse_lrc_metadata(SAMPLE_LRC)["ti"] == "Lemon"
    assert parse_lrc_metadata(SAMPLE_LRC)["ar"] == "米津玄師"


def test_merge_lrc_translation_pairs_lines_and_rejects_untimed_text():
    lrc = "[00:01.00]Hello world\n[00:05.00]Second line\n"
    trans = "[00:01.02]你好，世界\n[00:05.00]第二行\n[00:09.00]不匹配\n"
    merged = merge_lrc_translation(lrc, trans)
    cues = parse_lrc_text(merged)
    assert [(c.text, c.secondary_text) for c in cues] == [
        ("Hello world", "你好，世界"),
        ("Second line", "第二行"),
    ]
    assert parse_lrc_text("just plain text\nno timestamps") == []


def test_guess_lyric_query_prefers_metadata_and_cleans_filenames():
    assert guess_lyric_query("x.mp3", {"title": "Lemon", "artist": "Kenshi Yonezu"}) == "Kenshi Yonezu Lemon"
    assert guess_lyric_query("x.mp3", {"title": "Kenshi Yonezu - Lemon"}) == "Kenshi Yonezu - Lemon"
    cleaned = guess_lyric_query("01. Kenshi Yonezu - Lemon (Official Video) [1080p].flac")
    assert cleaned == "Kenshi Yonezu - Lemon"
    assert guess_lyric_query("demo_2024_remix.mp3") == "demo 2024 remix"
    assert guess_lyric_query(None) == ""


def test_load_and_discover_sidecar_lrc_for_music(tmp_path):
    song = tmp_path / "Kenshi Yonezu - Lemon.mp3"
    song.write_bytes(b"not-real-audio")
    lrc = tmp_path / "Kenshi Yonezu - Lemon.lrc"
    lrc.write_bytes(SAMPLE_LRC.encode("utf-8"))

    cues = load_subtitle_file(lrc)
    assert cues[2].secondary_text == "至今仍能与你在梦中相遇"

    tracks = discover_local_subtitles(song)
    assert len(tracks) == 1
    track = tracks[0]
    assert track.source == "lyrics"
    assert track.title.startswith("歌词 · ")
    assert track.language == "ja"
    assert len(track.cues) == 5

    # A downloaded provider-suffixed sidecar (song.netease.lrc) is also discovered.
    extra = tmp_path / "Kenshi Yonezu - Lemon.netease.lrc"
    extra.write_text("[00:01.00]Hello world\n", encoding="utf-8")
    tracks = discover_local_subtitles(song)
    assert {t.source for t in tracks} == {"lyrics"}
    assert len(tracks) == 2


def _mock_lyric_transport(request: httpx.Request) -> httpx.Response:
    url = str(request.url)
    if "music.163.com/api/cloudsearch/pc" in url or "music.163.com/api/search/get/web" in url:
        return httpx.Response(
            200,
            json={
                "result": {
                    "songs": [
                        {
                            "id": 123456,
                            "name": "Lemon",
                            "ar": [{"name": "米津玄師"}],
                            "al": {"name": "STRAY SHEEP"},
                            "dt": 256000,
                        }
                    ]
                }
            },
        )
    if "music.163.com/api/song/lyric" in url:
        return httpx.Response(
            200,
            json={
                "lrc": {"lyric": "[00:01.00]夢ならばどれほどよかったでしょう\n[00:07.00]未だにあなたのことを夢にみる\n"},
                "tlyric": {"lyric": "[00:01.00]如果这一切都是梦境该有多好\n[00:07.00]至今仍能与你在梦中相遇\n"},
            },
        )
    if "lrclib.net/api/search" in url:
        return httpx.Response(
            200,
            json=[
                {
                    "id": 5394410,
                    "trackName": "Lemon",
                    "artistName": "Kenshi Yonezu",
                    "albumName": "STRAY SHEEP",
                    "duration": 256.0,
                    "syncedLyrics": "[00:00.72]夢ならばどれほどよかったでしょう\n",
                    "plainLyrics": "夢ならばどれほどよかったでしょう\n",
                },
                {
                    "id": 999,
                    "trackName": "Plain Only",
                    "artistName": "Nobody",
                    "duration": 10.0,
                    "syncedLyrics": "",
                    "plainLyrics": "no timestamps",
                },
            ],
        )
    if "lrclib.net/api/get/5394410" in url:
        return httpx.Response(
            200,
            json={
                "id": 5394410,
                "trackName": "Lemon",
                "artistName": "Kenshi Yonezu",
                "albumName": "STRAY SHEEP",
                "duration": 256.0,
                "syncedLyrics": "[00:00.72]夢ならばどれほどよかったでしょう\n",
            },
        )
    return httpx.Response(404)


def test_lyric_searcher_search_fetch_merge_and_save(tmp_path):
    searcher = LyricSearcher()
    searcher._client = httpx.Client(transport=httpx.MockTransport(_mock_lyric_transport))
    try:
        results, notes = searcher.search("Lemon", provider="auto")
        providers = [r.provider for r in results]
        assert "网易云音乐" in providers and "LRCLIB" in providers
        assert all(r.has_synced for r in results)
        assert "Plain Only" not in [r.title for r in results]
        assert any("网易云音乐" in n for n in notes) and any("LRCLIB" in n for n in notes)

        netease = next(r for r in results if r.provider == "网易云音乐")
        text = searcher.fetch_lyrics(netease)
        assert "[ti:Lemon]" in text and "[ar:米津玄師]" in text
        cues = parse_lrc_text(text)
        assert cues[0].text == "夢ならばどれほどよかったでしょう"
        assert cues[0].secondary_text == "如果这一切都是梦境该有多好"

        saved = searcher.save_lyrics(netease, text, tmp_path, preferred_stem="Lemon")
        assert saved == tmp_path / "Lemon.lrc"
        assert saved.read_text(encoding="utf-8") == text

        # Never clobber a different existing Lemon.lrc; use a provider-suffixed sidecar.
        changed = text + "\n[00:20.00]Changed line\n"
        saved2 = searcher.save_lyrics(netease, changed, tmp_path, preferred_stem="Lemon")
        assert saved2 == tmp_path / "Lemon.netease.lrc"
        assert saved.read_text(encoding="utf-8") == text

        lrclib = next(r for r in results if r.provider == "LRCLIB")
        text2 = searcher.fetch_lyrics(lrclib)
        assert parse_lrc_text(text2)[0].text == "夢ならばどれほどよかったでしょう"

        only_lrclib, _ = searcher.search("Lemon", provider="lrclib")
        assert only_lrclib and all(r.provider == "LRCLIB" for r in only_lrclib)
    finally:
        searcher.close()


def test_gui_music_mode_backdrop_sidecar_lyrics_and_switch_back(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    from local_language_reactor.ui.main_window import MainWindow

    song = tmp_path / "Kenshi Yonezu - Lemon.mp3"
    song.write_bytes(b"0")
    (tmp_path / "Kenshi Yonezu - Lemon.lrc").write_text(
        "[00:01.00]夢ならばどれほどよかったでしょう\n"
        "[00:01.00]如果这一切都是梦境该有多好\n"
        "[00:07.00]未だにあなたのことを夢にみる\n"
        "[00:07.00]至今仍能与你在梦中相遇\n",
        encoding="utf-8",
    )

    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    app.processEvents()
    try:
        calls: list[tuple[tuple, dict]] = []
        monkeypatch.setattr(win._video_widget, "load_video", lambda *a, **kw: calls.append((a, kw)))
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        monkeypatch.setattr(win._video_widget, "get_metadata", lambda: {"title": "Lemon", "artist": "Kenshi Yonezu"})

        win.open_video_file(song)
        app.processEvents()

        assert win._is_audio_only
        assert win.windowTitle().startswith("♪ ")
        assert win.windowTitle().endswith(APP_NAME)
        assert calls and calls[0][1].get("audio_only") is True
        assert win._stage.video_widget.isHidden()
        assert not win._stage._music_backdrop.isHidden()
        assert win._stage._music_backdrop._title.text() == "Lemon"
        assert win._stage._music_backdrop._artist.text() == "Kenshi Yonezu"
        assert not win._btn_brightness.isEnabled()

        assert win._tracks and win._tracks[0].source == "lyrics"
        assert len(win._cues) == 2
        assert win._cues[0].secondary_text == "如果这一切都是梦境该有多好"
        assert win.settings.show_line_translation is True
        win._on_video_position(1500)
        assert win._active_cue_idx == 0
        assert win._overlay.isVisible()
        assert win._overlay._cn_lbl.text() == "如果这一切都是梦境该有多好"

        win.open_subtitle_studio(4)
        dlg = win._sub_dialog
        assert dlg is not None and dlg._tabs.currentIndex() == 4
        assert dlg._lyric_search_input.text() == "Kenshi Yonezu Lemon"
        dlg.close()

        video = tmp_path / "movie.mp4"
        video.write_bytes(b"0")
        win.open_video_file(video)
        app.processEvents()
        assert not win._is_audio_only
        assert not win._stage.video_widget.isHidden()
        assert win._stage._music_backdrop.isHidden()
        assert win._btn_brightness.isEnabled()
        assert calls[-1][1].get("audio_only", False) is False
    finally:
        win.close()
        app.processEvents()


def test_dialog_lyric_search_and_download_signals(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    from local_language_reactor.ui import subtitle_dialog as dialog_mod
    from local_language_reactor.ui.main_window import MainWindow

    lrc_text = (
        "[ti:Lemon]\n[ar:米津玄師]\n"
        "[00:01.00]夢ならばどれほどよかったでしょう\n"
        "[00:01.00]如果这一切都是梦境该有多好\n"
    )

    class FakeSearcher:
        def search(self, query, provider="auto"):
            return (
                [
                    LyricSearchResult(
                        provider="网易云音乐",
                        title="Lemon",
                        artist="米津玄師",
                        album="STRAY SHEEP",
                        duration_ms=256000,
                        lyric_id="1",
                    )
                ],
                ["网易云音乐 1 条"],
            )

        def fetch_lyrics(self, item):
            assert item.title == "Lemon"
            return lrc_text

        def save_lyrics(self, item, text, target_dir, preferred_stem=""):
            target = Path(target_dir) / f"{preferred_stem or item.title}.lrc"
            target.write_text(text, encoding="utf-8")
            return target

        def close(self):
            pass

    monkeypatch.setattr(dialog_mod, "LyricSearcher", FakeSearcher)

    song = tmp_path / "song.mp3"
    song.write_bytes(b"0")
    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        monkeypatch.setattr(win._video_widget, "load_video", lambda *a, **kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        monkeypatch.setattr(win._video_widget, "get_metadata", lambda: {})
        win.open_video_file(song)
        win.open_subtitle_studio(4)
        dlg = win._sub_dialog
        assert dlg is not None
        dlg._lyric_search_input.setText("Lemon")
        dlg._start_lyric_search()

        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and dlg._lyric_table.rowCount() == 0:
            app.processEvents()
            time.sleep(0.01)
        assert dlg._lyric_table.rowCount() == 1
        assert dlg._lyric_table.item(0, 0).text() == "网易云音乐"
        assert dlg._lyric_table.item(0, 1).text() == "Lemon"
        assert "同步 LRC" in dlg._lyric_table.item(0, 5).text()
        assert "找到 1 条" in dlg._lyric_status_lbl.text()

        dlg._lyric_table.selectRow(0)
        dlg._download_lyric_selected()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not win._tracks:
            app.processEvents()
            time.sleep(0.01)
        assert win._tracks and win._tracks[-1].source == "lyrics"
        assert win._tracks[-1].file_path == str((tmp_path / "song.lrc").resolve())
        assert len(win._cues) == 1
        assert win._cues[0].text == "夢ならばどれほどよかったでしょう"
        assert win._cues[0].secondary_text == "如果这一切都是梦境该有多好"
        assert win.settings.show_line_translation is True
        dlg.close()
    finally:
        win.close()
        app.processEvents()


def _build_riff_wav_with_info(title: bytes, artist: bytes, album: bytes) -> bytes:
    import struct

    def info_chunk(cid: bytes, value: bytes) -> bytes:
        payload = value + b"\x00"
        return cid + struct.pack("<I", len(payload)) + payload + (b"\x00" if len(payload) & 1 else b"")

    info = info_chunk(b"IART", artist) + info_chunk(b"INAM", title) + info_chunk(b"IPRD", album)
    list_payload = b"INFO" + info
    list_chunk = b"LIST" + struct.pack("<I", len(list_payload)) + list_payload
    fmt = b"fmt " + struct.pack("<IHHIIHH", 16, 1, 1, 8000, 16000, 2, 16)
    data = b"data" + struct.pack("<I", 4) + b"\x00\x00\x00\x00"
    body = b"WAVE" + list_chunk + fmt + data
    return b"RIFF" + struct.pack("<I", len(body)) + body


def _build_mp3_with_cover(path: Path, image: QImage) -> None:
    import struct

    import av

    png_path = path.with_suffix(".cover.png")
    assert image.save(str(png_path), "PNG")
    png = png_path.read_bytes()
    png_path.unlink()

    raw = path.with_suffix(".raw.mp3")
    with av.open(str(raw), "w", format="mp3") as out:
        stream = out.add_stream("libmp3lame", rate=44100)
        samples = 4410
        frame = av.AudioFrame(format="s16", layout="stereo", samples=samples)
        frame.planes[0].update(b"\x00" * (samples * 2 * 2))
        frame.sample_rate = 44100
        for packet in stream.encode(frame):
            out.mux(packet)
        for packet in stream.encode(None):
            out.mux(packet)
    raw_bytes = raw.read_bytes()
    raw.unlink()

    def syncsafe(n: int) -> bytes:
        return bytes([(n >> 21) & 0x7F, (n >> 14) & 0x7F, (n >> 7) & 0x7F, n & 0x7F])

    def text_frame(fid: bytes, text: str) -> bytes:
        payload = b"\x03" + text.encode("utf-8")
        return fid + struct.pack(">I", len(payload)) + b"\x00\x00" + payload

    def apic_frame(data: bytes, mime: str = "image/png") -> bytes:
        payload = b"\x00" + mime.encode() + b"\x00\x03cover\x00" + data
        return b"APIC" + struct.pack(">I", len(payload)) + b"\x00\x00" + payload

    frames = text_frame(b"TIT2", "Lemon") + text_frame(b"TPE1", "Kenshi Yonezu") + apic_frame(png)
    tag = b"ID3\x03\x00\x00" + syncsafe(len(frames)) + frames
    path.write_bytes(tag + raw_bytes)


def test_read_wav_riff_info_decodes_gbk_tags(tmp_path):
    from local_language_reactor.audio.tags import read_audio_tags

    wav = tmp_path / "柴田淳" / "专辑" / "ため息" / "01 夢.wav"
    wav.parent.mkdir(parents=True)
    wav.write_bytes(
        _build_riff_wav_with_info(
            title=b"\x89\xf4",  # GBK: 夢
            artist=b"\xb2\xf1\xcc\xef\xb4\xbe",  # GBK: 柴田淳
            album=b"\xa4\xbf\xa4\xe1\xcf\xa2",  # GBK: ため息
        )
    )
    tags = read_audio_tags(wav)
    assert tags["title"] == "夢"
    assert tags["artist"] == "柴田淳"
    assert tags["album"] == "ため息"


def test_extract_album_art_embedded_and_sidecar(tmp_path):
    from PySide6.QtGui import QColor, QImage

    from local_language_reactor.audio.cover import extract_album_art

    image = QImage(64, 48, QImage.Format.Format_RGB32)
    image.fill(QColor(220, 40, 40))
    mp3 = tmp_path / "song.mp3"
    _build_mp3_with_cover(mp3, image)

    cover = extract_album_art(mp3)
    assert cover is not None and not cover.isNull()
    assert (cover.width(), cover.height()) == (64, 48)
    assert cover.pixelColor(10, 10).red() > 180

    # No embedded art: fall back to a same-folder cover.jpg / cover.png.
    wav = tmp_path / "no_cover.wav"
    wav.write_bytes(_build_riff_wav_with_info(b"Title", b"Artist", b"Album"))
    assert extract_album_art(wav) is None
    sidecar = tmp_path / "cover.png"
    assert image.save(str(sidecar))
    cover2 = extract_album_art(wav)
    assert cover2 is not None and (cover2.width(), cover2.height()) == (64, 48)

    # Album-named sidecar images are shared by every track in the folder, even when
    # the folder name carries a prefix such as "[2003] ため息".
    album_dir = tmp_path / "柴田淳" / "专辑" / "[2003] ため息"
    album_dir.mkdir(parents=True)
    track = album_dir / "01 夢.wav"
    track.write_bytes(
        _build_riff_wav_with_info(
            title=b"\x89\xf4",
            artist=b"\xb2\xf1\xcc\xef\xb4\xbe",
            album=b"\xa4\xbf\xa4\xe1\xcf\xa2",
        )
    )
    assert extract_album_art(track) is None
    assert image.save(str(album_dir / "ため息.png"))
    shared = extract_album_art(track)
    assert shared is not None and (shared.width(), shared.height()) == (64, 48)
    # An explicit album hint resolves album-named covers for tagless tracks too.
    other = album_dir / "02 隣の部屋.mp3"
    other.write_bytes(b"not-real-audio")
    assert extract_album_art(other) is None
    shared2 = extract_album_art(other, album="ため息")
    assert shared2 is not None and (shared2.width(), shared2.height()) == (64, 48)


def test_gui_wav_tags_override_garbled_mpv_metadata_and_cover_art_displays(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    from PySide6.QtGui import QColor, QImage

    from local_language_reactor.ui.main_window import MainWindow

    music_dir = tmp_path / "柴田淳" / "专辑" / "ため息"
    music_dir.mkdir(parents=True)
    wav = music_dir / "01 夢.wav"
    wav.write_bytes(
        _build_riff_wav_with_info(
            title=b"\x89\xf4",
            artist=b"\xb2\xf1\xcc\xef\xb4\xbe",
            album=b"\xa4\xbf\xa4\xe1\xcf\xa2",
        )
    )

    cover_image = QImage(80, 80, QImage.Format.Format_RGB32)
    cover_image.fill(QColor(20, 160, 220))
    from local_language_reactor.ui import main_window as main_window_mod

    seen_albums: list[str] = []

    def fake_extract(_path, **kwargs):
        seen_albums.append(str(kwargs.get("album") or ""))
        return cover_image

    monkeypatch.setattr(main_window_mod, "extract_album_art", fake_extract)

    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    app.processEvents()
    try:
        monkeypatch.setattr(win._video_widget, "load_video", lambda *a, **kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        # Simulate libmpv's Big5/Latin-1 mis-decoding of the WAV INFO bytes.
        monkeypatch.setattr(
            win._video_widget,
            "get_metadata",
            lambda: {"title": "\x89ô", "artist": "莘泬晷", "album": "凶戶洘"},
        )

        win.open_video_file(wav)
        backdrop = win._stage._music_backdrop
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not backdrop.has_cover():
            app.processEvents()
            time.sleep(0.01)
        assert win._is_audio_only
        assert backdrop._title.text() == "夢"
        assert backdrop._artist.text() == "柴田淳"
        assert seen_albums == ["ため息"]

        win.open_subtitle_studio(4)
        dlg = win._sub_dialog
        assert dlg is not None
        assert dlg._lyric_search_input.text() == "柴田淳 夢"
        dlg.close()

        assert backdrop.has_cover()
        assert not backdrop._cover_widget.isHidden()
        assert backdrop._icon.isHidden()
        assert backdrop._cover_widget.width() >= 120

        # Switching back to a video clears the cover and hides the music backdrop.
        video = tmp_path / "movie.mp4"
        video.write_bytes(b"0")
        win.open_video_file(video)
        app.processEvents()
        assert not win._is_audio_only
        assert not backdrop.has_cover()
        assert backdrop.isHidden()
    finally:
        win.close()
        app.processEvents()


def test_gui_mp3_embedded_cover_is_extracted_and_shown(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    from PySide6.QtGui import QColor, QImage

    from local_language_reactor.ui.main_window import MainWindow

    image = QImage(72, 72, QImage.Format.Format_RGB32)
    image.fill(QColor(200, 60, 30))
    mp3 = tmp_path / "Kenshi Yonezu - Lemon.mp3"
    _build_mp3_with_cover(mp3, image)

    win = MainWindow()
    win.show()
    app.processEvents()
    try:
        monkeypatch.setattr(win._video_widget, "load_video", lambda *a, **kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        monkeypatch.setattr(win._video_widget, "get_metadata", lambda: {"title": "Lemon", "artist": "Kenshi Yonezu"})
        win.open_video_file(mp3)

        backdrop = win._stage._music_backdrop
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not backdrop.has_cover():
            app.processEvents()
            time.sleep(0.02)
        assert backdrop.has_cover()
        assert not backdrop._cover_widget.isHidden()
        assert backdrop._title.text() == "Lemon"
        assert backdrop._artist.text() == "Kenshi Yonezu"
    finally:
        win.close()
        app.processEvents()


def _jpeg_bytes(tmp_path: Path, color: QColor) -> bytes:
    from PySide6.QtGui import QImage

    image = QImage(48, 48, QImage.Format.Format_RGB32)
    image.fill(color)
    path = tmp_path / "tmp_cover.jpg"
    assert image.save(str(path), "JPEG")
    data = path.read_bytes()
    path.unlink()
    return data


def test_cover_download_ranks_exact_match_and_saves_album_named_cover(tmp_path, monkeypatch):
    from local_language_reactor.audio import cover_download as cd

    app = _ensure_qt_app()
    image_data = _jpeg_bytes(tmp_path, QColor(40, 120, 200))
    requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests.append(url)
        if "music.163.com/api/cloudsearch/pc" in url or "music.163.com/api/search/get/web" in url:
            return httpx.Response(
                200,
                json={
                    "result": {
                        "songs": [
                            {
                                "id": 1,
                                "name": "冷めたスープ",
                                "ar": [{"name": "柴田淳"}],
                                "al": {
                                    "name": "あなたと見た夢 君のいない朝",
                                    "picUrl": "http://img.example/wrong.jpg",
                                },
                            },
                            {
                                "id": 2,
                                "name": "夢",
                                "ar": [{"name": "柴田淳"}],
                                "al": {
                                    "name": "The Early Days Selection",
                                    "picUrl": "http://img.example/early.jpg",
                                },
                            },
                            {
                                "id": 3,
                                "name": "夢",
                                "ar": [{"name": "柴田淳"}],
                                "al": {
                                    "name": "ため息",
                                    "picUrl": "http://img.example/album.jpg",
                                },
                            },
                        ]
                    }
                },
            )
        if "img.example/album.jpg" in url:
            return httpx.Response(200, content=image_data, headers={"content-type": "image/jpeg"})
        if "img.example" in url:
            return httpx.Response(500)
        return httpx.Response(404)

    monkeypatch.setattr(cd, "_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(handler)))
    album_dir = tmp_path / "柴田淳" / "专辑" / "[2003] ため息"
    album_dir.mkdir(parents=True)
    result = cd.download_album_cover(
        "夢", "柴田淳", "ため息", dest_dir=album_dir, preferred_stem="01 夢"
    )
    assert result.source == "网易云音乐"
    assert result.path == album_dir / "ため息.jpg"
    assert result.path.is_file()
    assert "album.jpg" in result.image_url
    loaded = QImage(str(result.path))
    assert not loaded.isNull() and loaded.width() == 48


def test_cover_download_falls_back_to_itunes_and_uses_album_name(tmp_path, monkeypatch):
    from local_language_reactor.audio import cover_download as cd

    app = _ensure_qt_app()
    image_data = _jpeg_bytes(tmp_path, QColor(200, 80, 40))
    seen_urls: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        seen_urls.append(url)
        if "music.163.com" in url:
            return httpx.Response(200, json={"result": {"songs": []}})
        if "itunes.apple.com/search" in url:
            return httpx.Response(
                200,
                json={
                    "results": [
                        {
                            "trackName": "Lemon",
                            "artistName": "Kenshi Yonezu",
                            "collectionName": "STRAY SHEEP",
                            "artworkUrl100": "https://art.example/100x100bb.jpg",
                        }
                    ]
                },
            )
        if "art.example" in url:
            return httpx.Response(200, content=image_data, headers={"content-type": "image/jpeg"})
        return httpx.Response(404)

    monkeypatch.setattr(cd, "_client", lambda timeout: httpx.Client(transport=httpx.MockTransport(handler)))
    out_dir = tmp_path / "Downloads"
    out_dir.mkdir()
    result = cd.download_album_cover(
        "Lemon", "Kenshi Yonezu", "STRAY SHEEP", dest_dir=out_dir, preferred_stem="Kenshi Yonezu - Lemon"
    )
    assert result.source == "iTunes"
    assert result.path == out_dir / "STRAY SHEEP.jpg"
    assert result.path.is_file()
    assert any("600x600bb.jpg" in url for url in seen_urls)
    assert not (out_dir / "cover.jpg").exists()


def test_gui_download_album_cover_button_shows_cover(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    from types import SimpleNamespace

    from PySide6.QtGui import QColor, QImage

    from local_language_reactor.ui import main_window as main_window_mod
    from local_language_reactor.ui.main_window import MainWindow

    music_dir = tmp_path / "柴田淳" / "专辑" / "[2003] ため息"
    music_dir.mkdir(parents=True)
    wav = music_dir / "01 夢.wav"
    wav.write_bytes(
        _build_riff_wav_with_info(
            title=b"\x89\xf4",
            artist=b"\xb2\xf1\xcc\xef\xb4\xbe",
            album=b"\xa4\xbf\xa4\xe1\xcf\xa2",
        )
    )

    monkeypatch.setattr(main_window_mod, "extract_album_art", lambda _path, *a, **kw: None)
    calls: list[dict] = []

    def fake_download(title, artist="", album="", *, dest_dir, preferred_stem="", timeout=12.0):
        calls.append(
            {
                "title": title,
                "artist": artist,
                "album": album,
                "dest_dir": Path(dest_dir),
                "preferred_stem": preferred_stem,
            }
        )
        image = QImage(96, 96, QImage.Format.Format_RGB32)
        image.fill(QColor(30, 180, 120))
        out = Path(dest_dir) / "ため息.jpg"
        assert image.save(str(out), "JPEG")
        return SimpleNamespace(path=out, source="test")

    monkeypatch.setattr(main_window_mod, "download_album_cover", fake_download)

    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    app.processEvents()
    try:
        monkeypatch.setattr(win._video_widget, "load_video", lambda *a, **kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        monkeypatch.setattr(win._video_widget, "get_metadata", lambda: {})
        win.open_video_file(wav)
        app.processEvents()

        backdrop = win._stage._music_backdrop
        assert win._is_audio_only
        assert win._act_download_cover.isEnabled()
        assert not backdrop.has_cover()
        assert not backdrop._btn_download_cover.isHidden()
        assert backdrop._btn_download_cover.isEnabled()

        backdrop._btn_download_cover.click()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline and not backdrop.has_cover():
            app.processEvents()
            time.sleep(0.01)

        assert calls == [
            {
                "title": "夢",
                "artist": "柴田淳",
                "album": "ため息",
                "dest_dir": music_dir,
                "preferred_stem": "01 夢",
            }
        ]
        assert backdrop.has_cover()
        assert backdrop._btn_download_cover.isHidden()
        assert (music_dir / "ため息.jpg").is_file()

        video = tmp_path / "movie.mp4"
        video.write_bytes(b"0")
        win.open_video_file(video)
        app.processEvents()
        assert not win._act_download_cover.isEnabled()
    finally:
        win.close()
        app.processEvents()


def test_gui_music_backdrop_background_click_toggles_play_pause(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    from PySide6.QtCore import QPoint
    from PySide6.QtTest import QTest

    from local_language_reactor.ui import main_window as main_window_mod
    from local_language_reactor.ui.main_window import MainWindow

    song = tmp_path / "song.mp3"
    song.write_bytes(b"0")
    monkeypatch.setattr(main_window_mod, "extract_album_art", lambda _path, *a, **kw: None)
    monkeypatch.setattr(main_window_mod, "download_album_cover", lambda *a, **kw: None)

    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    app.processEvents()
    try:
        paused = [False]
        monkeypatch.setattr(win._video_widget, "load_video", lambda *a, **kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        monkeypatch.setattr(win._video_widget, "get_metadata", lambda: {})
        monkeypatch.setattr(win._video_widget, "is_paused", lambda: paused[0])
        monkeypatch.setattr(win._video_widget, "set_paused", lambda v: paused.__setitem__(0, bool(v)))
        monkeypatch.setattr(
            win._video_widget,
            "toggle_pause",
            lambda: (paused.__setitem__(0, not paused[0]) or paused[0]),
        )
        win.open_video_file(song)
        app.processEvents()

        backdrop = win._stage._music_backdrop
        assert not backdrop.isHidden()
        # Click an empty corner of the backdrop (away from the download button/labels).
        QTest.mouseClick(backdrop, Qt.MouseButton.LeftButton, pos=QPoint(12, 12))
        app.processEvents()
        assert paused[0] is True
    finally:
        win.close()
        app.processEvents()
