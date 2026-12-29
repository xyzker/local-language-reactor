"""Tests for click-to-seek progress bar, playback progress/subtitle persistence, and fullscreen control bar auto-hide."""

from __future__ import annotations

import time
import wave
from pathlib import Path

from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QMessageBox, QWidget

from local_language_reactor.config import LocalStore, VideoPlaybackState, normalize_video_key
from local_language_reactor.player.engine import MpvVideoWidget
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleTrack
from local_language_reactor.ui.main_window import FULLSCREEN_TOP_BAR_HEIGHT, MainWindow


def _ensure_qt_app() -> QApplication:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    return QApplication.instance() or QApplication([])


def _write_srt(path: Path, lines: list[tuple[str, str, str]]) -> Path:
    blocks = []
    for idx, (start, end, text) in enumerate(lines, start=1):
        blocks.append(f"{idx}\n{start} --> {end}\n{text}\n")
    path.write_text("\n".join(blocks), encoding="utf-8")
    return path


def test_playback_history_store_roundtrip_and_eviction(tmp_path):
    store = LocalStore(data_dir=tmp_path)
    video_a = tmp_path / "MovieA.mp4"
    video_a.write_bytes(b"")

    state_a = VideoPlaybackState(
        video_path=str(video_a),
        position_ms=42_500,
        duration_ms=120_000,
        subtitle_track_id="file:D:\\subs\\a.srt",
        subtitle_file_path="D:\\subs\\a.srt",
        subtitle_source="external",
        audio_track_id="2",
        updated_at=100.0,
    )
    store.upsert_video_state(state_a)

    loaded = store.get_video_state(str(video_a).lower())
    assert loaded is not None
    assert loaded.position_ms == 42_500
    assert loaded.duration_ms == 120_000
    assert loaded.subtitle_file_path == "D:\\subs\\a.srt"
    assert loaded.subtitle_source == "external"
    assert loaded.audio_track_id == "2"

    # Eviction keeps newest updated_at entries
    history = {}
    for i in range(5):
        vp = tmp_path / f"v{i}.mp4"
        history[normalize_video_key(vp)] = VideoPlaybackState(
            video_path=str(vp),
            position_ms=i * 1000,
            updated_at=float(i),
        )
    store.save_playback_history(history, max_entries=3)
    reloaded = store.load_playback_history()
    assert len(reloaded) == 3
    assert normalize_video_key(tmp_path / "v0.mp4") not in reloaded
    assert normalize_video_key(tmp_path / "v4.mp4") in reloaded

    # Corrupt entries do not crash loader
    store.history_path.write_text('{"bad": "not-a-dict", "good": {"position_ms": "bad"}}', encoding="utf-8")
    safe = store.load_playback_history()
    assert safe[normalize_video_key("good")].position_ms == 0


def test_seek_slider_click_and_drag_to_jump(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    video = tmp_path / "demo.mp4"
    video.write_bytes(b"")
    srt = _write_srt(
        tmp_path / "demo.srt",
        [
            ("00:00:01,000", "00:00:03,000", "First line."),
            ("00:00:58,000", "00:01:05,000", "Middle line."),
        ],
    )

    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    QApplication.processEvents()

    sought: list[tuple[int, bool]] = []
    monkeypatch.setattr(win._video_widget, "load_video", lambda *_a, **_kw: None)
    monkeypatch.setattr(win._video_widget, "seek_ms", lambda ms, exact=True: sought.append((ms, exact)))
    monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)

    win.open_video_file(video)
    win._on_video_duration(120_000)
    QApplication.processEvents()

    slider = win._seek_slider
    assert slider.maximum() == 120_000

    # Click directly at 50% of the progress bar (far from handle at 0%)
    mid_pt = QPoint(slider.width() // 2, slider.height() // 2)
    QTest.mouseClick(slider, Qt.MouseButton.LeftButton, pos=mid_pt)
    QApplication.processEvents()

    assert len(sought) == 1
    target_ms, is_exact = sought[-1]
    assert is_exact is True
    assert 54_000 <= target_ms <= 66_000
    assert win._video_pos_ms == target_ms
    assert win._active_cue_idx == 1
    assert "01:" in win._time_lbl.text() or "00:5" in win._time_lbl.text()

    # Click at 25% and drag to 75% before releasing
    p25 = QPoint(slider.width() // 4, slider.height() // 2)
    p75 = QPoint((slider.width() * 3) // 4, slider.height() // 2)
    QTest.mousePress(slider, Qt.MouseButton.LeftButton, pos=p25)
    assert win._slider_dragging is True
    move_evt = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(p75),
        QPointF(slider.mapToGlobal(p75)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(slider, move_evt)
    assert 82_000 <= slider.value() <= 98_000
    QTest.mouseRelease(slider, Qt.MouseButton.LeftButton, pos=p75)
    QApplication.processEvents()

    assert win._slider_dragging is False
    assert 82_000 <= sought[-1][0] <= 98_000
    saved = win.store.get_video_state(video)
    assert saved is not None
    assert saved.position_ms == sought[-1][0]

    assert srt.exists()
    win.close()


def test_reopen_video_restores_progress_and_last_subtitle(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    video_a = tmp_path / "episode1.mp4"
    video_b = tmp_path / "episode2.mp4"
    video_a.write_bytes(b"")
    video_b.write_bytes(b"")

    sidecar_en = _write_srt(
        tmp_path / "episode1.en.srt",
        [("00:00:01,000", "00:00:04,000", "English sidecar")],
    )
    external_dir = tmp_path / "downloads"
    external_dir.mkdir()
    custom_sub = _write_srt(
        external_dir / "custom_sub_name.srt",
        [
            ("00:00:01,000", "00:00:04,000", "Custom intro"),
            ("00:00:44,000", "00:00:48,000", "Resumed subtitle line"),
        ],
    )

    # Session 1: open video A, load non-matching external subtitle, play to 45s, switch to B, then close
    win1 = MainWindow()
    monkeypatch.setattr(win1._video_widget, "load_video", lambda *_a, **_kw: None)
    monkeypatch.setattr(win1._video_widget, "get_duration_ms", lambda: 0)

    win1.open_video_file(video_a)
    assert len(win1._tracks) == 1
    assert Path(win1._tracks[0].file_path) == sidecar_en.resolve()

    assert win1.load_external_subtitle(custom_sub, source="external") is True
    win1._on_video_duration(120_000)
    win1._on_video_position(45_000)

    # Switching to video B saves video A at 45s with custom_sub
    win1.open_video_file(video_b)
    win1._on_video_duration(100_000)
    win1._on_video_position(99_000)  # Near EOF (within 2s of 100s)
    win1.close()

    # Session 2: reopen video A -> should jump to 45s and auto-load custom_sub
    win2 = MainWindow()
    load_calls: list[tuple[str, int]] = []
    seek_calls: list[tuple[int, bool]] = []
    monkeypatch.setattr(
        win2._video_widget,
        "load_video",
        lambda path, start_ms=0: load_calls.append((str(path), start_ms)),
    )
    monkeypatch.setattr(win2._video_widget, "seek_ms", lambda ms, exact=True: seek_calls.append((ms, exact)))
    monkeypatch.setattr(win2._video_widget, "get_duration_ms", lambda: 0)
    monkeypatch.setattr(win2._video_widget, "get_position_ms", lambda: 0)

    win2.open_video_file(video_a)
    assert load_calls[-1] == (str(video_a.resolve()), 45_000)
    assert win2._video_pos_ms == 45_000
    assert Path(win2._tracks[win2._current_track_idx].file_path) == custom_sub.resolve()
    assert win2._active_cue_idx == 1
    assert win2._overlay._current_en_text == "Resumed subtitle line"

    # Transient 0ms tick before file-loaded must NOT clobber 45_000ms
    win2._on_video_position(0)
    assert win2._video_pos_ms == 45_000
    assert win2.store.get_video_state(video_a).position_ms == 45_000

    # Fallback seek on file_loaded if mpv hadn't jumped yet
    win2._on_video_file_loaded(str(video_a.resolve()))
    assert seek_calls[-1] == (45_000, True)

    # Opening video B (saved near EOF) resets to 0
    win2.open_video_file(video_b)
    assert load_calls[-1] == (str(video_b.resolve()), 0)

    # If external subtitle is deleted before reopen, reopen falls back cleanly without dialog
    custom_sub.unlink()
    warned: list[str] = []
    monkeypatch.setattr(QMessageBox, "warning", lambda *args: warned.append(str(args)))
    win2.open_video_file(video_a)
    assert not warned
    assert Path(win2._tracks[win2._current_track_idx].file_path) == sidecar_en.resolve()
    win2.close()


def test_startup_auto_opens_last_video_with_progress_and_subtitle(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    video = tmp_path / "lord_of_rings.mkv"
    video.write_bytes(b"")
    sub = _write_srt(
        tmp_path / "mismatch_sub_name.srt",
        [
            ("00:00:01,000", "00:00:04,000", "Intro line"),
            ("00:02:00,000", "00:02:06,000", "Auto opened line"),
        ],
    )

    win1 = MainWindow()
    monkeypatch.setattr(win1._video_widget, "load_video", lambda *_a, **_kw: None)
    monkeypatch.setattr(win1._video_widget, "get_duration_ms", lambda: 0)
    win1.open_video_file(video)
    assert win1.load_external_subtitle(sub, source="external") is True
    win1._on_video_duration(300_000)
    win1._on_video_position(122_000)
    win1.close()

    # Reopen app with NO initial_video argument -> startup timer auto-opens last video + progress + subtitle
    win2 = MainWindow()
    load_calls: list[tuple[str, int]] = []
    monkeypatch.setattr(
        win2._video_widget,
        "load_video",
        lambda path, start_ms=0: load_calls.append((str(path), start_ms)),
    )
    monkeypatch.setattr(win2._video_widget, "get_duration_ms", lambda: 0)

    deadline = time.monotonic() + 1.5
    while time.monotonic() < deadline and not win2._video_path:
        QApplication.processEvents()
        time.sleep(0.02)

    assert win2._video_path == str(video.resolve())
    assert load_calls == [(str(video.resolve()), 122_000)]
    assert win2._video_pos_ms == 122_000
    assert Path(win2._tracks[win2._current_track_idx].file_path) == sub.resolve()
    assert win2._overlay._current_en_text == "Auto opened line"
    win2.close()


def test_reopen_video_restores_embedded_mkv_track_async(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    mkv = tmp_path / "movie.mkv"
    mkv.write_bytes(b"")
    _write_srt(tmp_path / "movie.en.srt", [("00:00:01,000", "00:00:02,000", "Local track")])

    embedded_tracks = [
        SubtitleTrack(
            track_id="mkv:2",
            title="内嵌 · Track 2 (eng)",
            language="eng",
            source="embedded",
            file_path=str(mkv),
            mpv_sid=1,
            cues=[SubtitleCue(1000, 3000, "Embedded line 1")],
        ),
        SubtitleTrack(
            track_id="mkv:3",
            title="内嵌 · Track 3 (eng)",
            language="eng",
            source="embedded",
            file_path=str(mkv),
            mpv_sid=2,
            cues=[SubtitleCue(1000, 3000, "Embedded line 2")],
        ),
    ]

    win1 = MainWindow()
    monkeypatch.setattr(win1._video_widget, "load_video", lambda *_a, **_kw: None)
    win1.open_video_file(mkv)
    win1._on_embedded_scan_done(str(mkv.resolve()), embedded_tracks)
    # Switch to mkv:3
    mkv3_idx = next(i for i, t in enumerate(win1._tracks) if t.track_id == "mkv:3")
    win1._activate_track_index(mkv3_idx)
    win1._on_video_duration(60_000)
    win1._on_video_position(22_000)
    win1.close()

    # Reopen and deliver embedded scan asynchronously
    win2 = MainWindow()
    monkeypatch.setattr(win2._video_widget, "load_video", lambda *_a, **_kw: None)
    win2.open_video_file(mkv)
    assert win2._pending_restore_track_id == "mkv:3"
    # Even before embedded scan returns, saving does not clobber mkv:3
    win2._save_current_video_state(force=True)
    assert win2.store.get_video_state(mkv).subtitle_track_id == "mkv:3"

    win2._on_embedded_scan_done(str(mkv.resolve()), embedded_tracks)
    assert win2._tracks[win2._current_track_idx].track_id == "mkv:3"
    assert win2._cues[0].text == "Embedded line 2"
    win2.close()


AUDIO_TRACK_LIST = [
    {"id": 1, "type": "video", "codec": "hevc", "selected": True},
    {"id": 2, "type": "audio", "codec": "aac", "lang": "jpn", "channels": 2, "selected": True},
    {"id": 3, "type": "audio", "codec": "ac3", "lang": "eng", "title": "Commentary", "channels": 6},
    {"id": 4, "type": "sub", "codec": "subrip", "lang": "eng"},
]


def test_audio_track_selection_ui_and_restore(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    from local_language_reactor.ui import main_window as main_window_mod

    class FakeMpvWidget(QWidget):
        """Minimal mpv surface so this UI test never spawns a real libmpv instance."""

        position_changed = Signal(int)
        duration_changed = Signal(int)
        pause_changed = Signal(bool)
        file_loaded = Signal(str)
        tracks_changed = Signal(list)
        mpv_sub_text_changed = Signal(str)

        def __init__(self, parent=None) -> None:
            super().__init__(parent)
            self.current_aid = 2
            self.selected: list[int] = []

        def load_video(self, *_args, **_kwargs) -> None:
            pass

        def set_volume(self, _volume: int) -> None:
            pass

        def set_brightness(self, _brightness: int) -> None:
            pass

        def set_speed(self, _speed: float) -> None:
            pass

        def get_duration_ms(self) -> int:
            return 0

        def get_position_ms(self) -> int:
            return 0

        def seek_ms(self, _target_ms: int, exact: bool = True) -> None:
            pass

        def is_paused(self) -> bool:
            return True

        def set_paused(self, _paused: bool) -> None:
            pass

        def toggle_pause(self) -> bool:
            return False

        def restart_audio_output(self) -> None:
            pass

        def set_native_subtitle_visible(self, _visible: bool, sid: int | None = None) -> None:
            pass

        def cleanup(self) -> None:
            pass

        def set_audio_track(self, aid) -> None:
            self.selected.append(aid)
            if isinstance(aid, int):
                self.current_aid = aid

        def get_audio_track_id(self) -> int | None:
            return self.current_aid

    monkeypatch.setattr(main_window_mod, "MpvVideoWidget", FakeMpvWidget)

    video = tmp_path / "multi_audio.mkv"
    video.write_bytes(b"")

    win = MainWindow()
    win.resize(1100, 700)
    win.show()
    QApplication.processEvents()
    try:
        widget = win._video_widget
        win.open_video_file(video)
        win._on_tracks_changed(AUDIO_TRACK_LIST)
        QApplication.processEvents()

        # Only audio tracks are listed, labelled with friendly language names
        actions = [a for a in win._audio_menu.actions() if a.isCheckable()]
        assert [a.data() for a in actions] == [2, 3]
        assert "日语" in actions[0].text()
        assert "英语" in actions[1].text()
        assert actions[0].isChecked() is True
        assert actions[1].isChecked() is False

        # The selector lives in the bottom toolbar, not next to the progress bar
        assert win._btn_audio.parentWidget() is win._btn_row_widget
        assert win._btn_audio.isEnabled() is True
        assert "1 · 日语" in win._btn_audio.toolTip()

        # Choosing from the toolbar menu switches the track and persists the choice
        actions[1].trigger()
        QApplication.processEvents()
        assert widget.selected[-1] == 3
        assert widget.current_aid == 3
        assert win.store.get_video_state(video).audio_track_id == "3"
        refreshed_actions = [a for a in win._audio_menu.actions() if a.isCheckable()]
        assert refreshed_actions[1].isChecked() is True

        # Choosing another track from the menu works too
        refreshed_actions[0].trigger()
        QApplication.processEvents()
        assert widget.selected[-1] == 2
        assert win.store.get_video_state(video).audio_track_id == "2"

        # Reopening the video restores the stored track once its track list arrives
        other = tmp_path / "other.mkv"
        other.write_bytes(b"")
        win.open_video_file(other)  # saves video's audio choice before leaving it
        widget.current_aid = 3  # simulate libmpv auto-selecting a different track
        win.open_video_file(video)
        assert win._pending_audio_restore_id == "2"
        win._on_tracks_changed(AUDIO_TRACK_LIST)
        QApplication.processEvents()
        assert widget.selected[-1] == 2
        assert widget.current_aid == 2
        assert win._pending_audio_restore_id == ""
        checked_actions = [a for a in win._audio_menu.actions() if a.isCheckable() and a.isChecked()]
        assert [a.data() for a in checked_actions] == [2]

        # A stale saved id that no longer exists is dropped after the file fully loads
        remuxed = tmp_path / "remuxed.mkv"
        remuxed.write_bytes(b"")
        stale_state = VideoPlaybackState(video_path=str(remuxed), audio_track_id="9")
        win._playback_history[normalize_video_key(remuxed)] = stale_state
        win.store.upsert_video_state(stale_state)
        widget.current_aid = 2
        win.open_video_file(remuxed)
        assert win._pending_audio_restore_id == "9"
        win._on_tracks_changed(AUDIO_TRACK_LIST)
        assert win._pending_audio_restore_id == "9"
        before = len(widget.selected)
        win._finalize_audio_restore()
        assert win._pending_audio_restore_id == ""
        assert len(widget.selected) == before
    finally:
        win.close()


def test_mpv_engine_load_video_start_ms(tmp_path):
    _ensure_qt_app()
    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 8000 * 10)

    widget = MpvVideoWidget()
    loaded_paths: list[str] = []
    widget.file_loaded.connect(loaded_paths.append)
    widget.load_video(wav_path, start_ms=4500)

    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not loaded_paths:
        QApplication.processEvents()
        time.sleep(0.02)

    assert loaded_paths == [str(wav_path.resolve())]
    assert widget.get_position_ms() >= 4200
    widget.cleanup()


def test_mpv_engine_audio_track_switch(tmp_path):
    _ensure_qt_app()
    wav_path = tmp_path / "tone.wav"
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(8000)
        wf.writeframes(b"\x00\x00" * 8000 * 3)

    widget = MpvVideoWidget()
    try:
        track_lists: list[list] = []
        widget.tracks_changed.connect(track_lists.append)
        widget.load_video(wav_path)

        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline and not any(
            isinstance(t, dict) and t.get("type") == "audio" for tracks in track_lists for t in tracks
        ):
            QApplication.processEvents()
            time.sleep(0.02)

        audio_tracks = [
            t for tracks in track_lists for t in tracks if isinstance(t, dict) and t.get("type") == "audio"
        ]
        assert audio_tracks
        assert widget.get_audio_track_id() == audio_tracks[0]["id"]
        widget.set_audio_track(audio_tracks[0]["id"])
        assert widget.get_audio_track_id() == audio_tracks[0]["id"]
    finally:
        widget.cleanup()


def test_mpv_engine_brightness_clamped_to_valid_range():
    _ensure_qt_app()
    widget = MpvVideoWidget()
    try:
        widget.set_brightness(35)
        assert widget.get_brightness() == 35
        widget.set_brightness(500)
        assert widget.get_brightness() == 100
        widget.set_brightness(-500)
        assert widget.get_brightness() == -100
        widget.set_brightness(0)
        assert widget.get_brightness() == 0
    finally:
        widget.cleanup()


def test_fullscreen_control_bar_auto_hide_and_mouse_move_reveal(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()

    class _BlockSpontaneousMouse(QObject):
        def eventFilter(self, _obj, event):
            if event.spontaneous() and event.type() in (QEvent.Type.MouseMove, QEvent.Type.Enter, QEvent.Type.Leave):
                return True
            return False

    blocker = _BlockSpontaneousMouse()
    app.installEventFilter(blocker)
    win = MainWindow()
    try:
        win.resize(1280, 720)
        win.show()
        QApplication.processEvents()

        central = win.centralWidget()
        assert central is not None
        outside_pt = QPoint(-500, -500)
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: outside_pt)

        # Entering fullscreen shows only the slim seek bar overlaid at bottom without moving video or subtitles
        normal_bar_h = win._ctrl_bar.height()
        win._overlay.set_subtitle("Hello world", "")
        QApplication.processEvents()

        win.toggle_fullscreen()
        QApplication.processEvents()
        assert win._is_fullscreen is True
        assert win._ctrl_bar.isVisible() is True
        assert win._btn_row_widget.isVisible() is False
        assert win._ctrl_bar.height() < normal_bar_h
        assert win._ctrl_bar.height() <= 28
        assert win._ctrl_bar.geometry().bottom() == central.rect().bottom()
        assert win._fs_ctrl_hide_timer.isActive() is True

        fs_video_size = win._video_widget.size()
        fs_overlay_geom = win._overlay.geometry()

        # Timeout hides control bar; video and subtitle geometry must NOT change
        bottom_global = central.mapToGlobal(QPoint(central.width() // 2, central.height() - 6))
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: bottom_global)
        win._on_fs_ctrl_hide_timeout()
        QApplication.processEvents()
        assert win._ctrl_bar.isVisible() is False
        assert win._video_widget.size() == fs_video_size
        assert win._overlay.geometry() == fs_overlay_geom

        # Any mouse movement inside the window reveals the slim seek bar, even in the middle of the video
        center_stage = QPoint(win._video_widget.width() // 2, win._video_widget.height() // 2)
        center_global = win._video_widget.mapToGlobal(center_stage)
        move_mid = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(center_stage),
            QPointF(center_global),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(win._video_widget, move_mid)
        QApplication.processEvents()
        assert win._ctrl_bar.isVisible() is True
        assert win._btn_row_widget.isVisible() is False
        assert win._video_widget.size() == fs_video_size
        assert win._overlay.geometry() == fs_overlay_geom
        assert win._fs_ctrl_hide_timer.isActive() is True

        # Idle timeout hides it again, and a further move over the subtitle overlay reveals it once more
        win._on_fs_ctrl_hide_timeout()
        QApplication.processEvents()
        assert win._ctrl_bar.isVisible() is False
        near_bottom_sub_pt = central.mapToGlobal(QPoint(central.width() // 2, central.height() - 28))
        win._handle_fullscreen_mouse_move(near_bottom_sub_pt)
        QApplication.processEvents()
        assert win._ctrl_bar.isVisible() is True
        assert win._video_widget.size() == fs_video_size
        assert win._overlay.geometry() == fs_overlay_geom

        # Slider drag prevents hiding on timeout
        win._slider_dragging = True
        win._on_fs_ctrl_hide_timeout()
        assert win._ctrl_bar.isVisible() is True
        win._slider_dragging = False

        # Idle timeout hides control bar again
        win._on_fs_ctrl_hide_timeout()
        QApplication.processEvents()
        assert win._ctrl_bar.isVisible() is False

        # Exiting fullscreen stops timer and immediately restores full control bar with buttons
        win.toggle_fullscreen()
        QApplication.processEvents()
        assert win._is_fullscreen is False
        assert win._fs_ctrl_hide_timer.isActive() is False
        assert win._ctrl_bar.isVisible() is True
        assert win._btn_row_widget.isVisible() is True
        assert win.isMaximized() is False
    finally:
        app.removeEventFilter(blocker)
        win.close()


def test_fullscreen_top_bar_close_button_near_top_edge(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()
    win = MainWindow()
    try:
        win.resize(1280, 720)
        win.show()
        QApplication.processEvents()

        central = win.centralWidget()
        assert central is not None
        outside_pt = QPoint(-500, -500)
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: outside_pt)

        # The floating title bar only exists in fullscreen and starts hidden
        assert win._fs_top_bar.isVisible() is False
        win.toggle_fullscreen()
        QApplication.processEvents()
        assert win._is_fullscreen is True
        assert win._fs_top_bar.isVisible() is False

        # Moving the mouse near the top edge reveals the bar with its window buttons
        top_global = central.mapToGlobal(QPoint(central.width() // 2, 20))
        win._handle_fullscreen_mouse_move(top_global)
        QApplication.processEvents()
        assert win._fs_top_bar.isVisible() is True
        assert win._fs_top_bar.geometry().top() == 0
        assert win._fs_top_bar.width() == central.width()
        assert win._fs_top_bar.height() == FULLSCREEN_TOP_BAR_HEIGHT
        assert win._fs_top_minimize.isVisible() is True
        assert win._fs_top_minimize.toolTip() == "最小化"
        assert win._fs_top_restore.isVisible() is True
        assert "退出全屏" in win._fs_top_restore.toolTip()
        assert win._fs_top_close.isVisible() is True
        assert win._fs_top_close.text() == "✕"
        assert win._fs_top_hide_timer.isActive() is True

        # Minimize hides the bar and minimizes the window, staying in fullscreen mode
        minimized: list[bool] = []
        monkeypatch.setattr(win, "showMinimized", lambda: minimized.append(True))
        win._fs_top_minimize.click()
        assert minimized == [True]
        assert win._fs_top_bar.isVisible() is False
        assert win._is_fullscreen is True

        # Restore button leaves fullscreen and returns to the normal window frame
        win._show_fullscreen_top_bar()
        assert win._fs_top_bar.isVisible() is True
        win._fs_top_restore.click()
        QApplication.processEvents()
        assert win._is_fullscreen is False
        assert win._fs_top_bar.isVisible() is False

        # Hovering the bar keeps it visible so its buttons stay clickable
        win.toggle_fullscreen()
        QApplication.processEvents()
        win._handle_fullscreen_mouse_move(top_global)
        assert win._fs_top_bar.isVisible() is True
        inside_pt = win._fs_top_bar.mapToGlobal(QPoint(win._fs_top_bar.width() // 2, 20))
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: inside_pt)
        win._on_fs_top_hide_timeout()
        assert win._fs_top_bar.isVisible() is True
        assert win._fs_top_hide_timer.isActive() is True

        # Moving away from the top edge schedules a quick hide; idle timeout hides it
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: outside_pt)
        center_global = central.mapToGlobal(QPoint(central.width() // 2, central.height() // 2))
        win._handle_fullscreen_mouse_move(center_global)
        assert win._fs_top_hide_timer.isActive() is True
        win._on_fs_top_hide_timeout()
        assert win._fs_top_bar.isVisible() is False

        # Exiting fullscreen hides and disarms the bar
        win._handle_fullscreen_mouse_move(top_global)
        assert win._fs_top_bar.isVisible() is True
        win.toggle_fullscreen()
        QApplication.processEvents()
        assert win._fs_top_bar.isVisible() is False
        assert win._fs_top_hide_timer.isActive() is False

        # The close button actually closes the app window
        win.toggle_fullscreen()
        QApplication.processEvents()
        win._handle_fullscreen_mouse_move(top_global)
        assert win._fs_top_bar.isVisible() is True
        win._fs_top_close.click()
        QApplication.processEvents()
        assert win._is_closing is True
        assert win.isVisible() is False
    finally:
        if not win._is_closing:
            win.close()


def test_fullscreen_windows_non_exclusive_rect_and_restore(tmp_path, monkeypatch):
    import ctypes
    import sys
    from ctypes import wintypes

    if sys.platform != "win32":
        return
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    user32 = ctypes.windll.user32

    class _MI(ctypes.Structure):
        _fields_ = [
            ("cbSize", wintypes.DWORD),
            ("rcMonitor", wintypes.RECT),
            ("rcWork", wintypes.RECT),
            ("dwFlags", wintypes.DWORD),
        ]

    win = MainWindow()
    win.showMaximized()
    QApplication.processEvents()
    initial_geom = win.geometry()
    assert win.isMaximized() is True

    win.toggle_fullscreen()
    QApplication.processEvents()
    hwnd = int(win.winId())
    rect = wintypes.RECT()
    user32.GetWindowRect(hwnd, ctypes.byref(rect))
    mi = _MI()
    mi.cbSize = ctypes.sizeof(_MI)
    hmon = user32.MonitorFromWindow(hwnd, 2)
    assert user32.GetMonitorInfoW(hmon, ctypes.byref(mi))
    mon = mi.rcMonitor
    assert (rect.left, rect.top, rect.right, rect.bottom) == (mon.left, mon.top, mon.right, mon.bottom + 1)

    win.toggle_fullscreen()
    QApplication.processEvents()
    assert win.isMaximized() is True
    assert win.geometry() == initial_geom
    win.close()


def test_speaker_falls_back_to_tts_on_media_player_error(tmp_path, monkeypatch):
    from PySide6.QtMultimedia import QMediaPlayer
    from local_language_reactor.audio.speaker import PronunciationPlayer

    _ensure_qt_app()
    spk = PronunciationPlayer(tmp_path)
    spoken: list[tuple[str, str, float]] = []
    monkeypatch.setattr(spk, "_speak_tts", lambda text, accent, rate: spoken.append((text, accent, rate)))
    monkeypatch.setattr(spk._player, "play", lambda: None)

    seq = spk._play_seq + 1
    spk._play_seq = seq
    spk._current_tts_fallback = (seq, "hello", "us", 1.0)
    spk._on_player_error(QMediaPlayer.Error.ResourceError, "audio error")
    assert spoken == [("hello", "us", 1.0)]
    spk.stop()


def test_fullscreen_cursor_auto_hide_and_wake(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    app = _ensure_qt_app()

    class _BlockSpontaneousMouse(QObject):
        def eventFilter(self, _obj, event):
            if event.spontaneous() and event.type() in (
                QEvent.Type.MouseMove,
                QEvent.Type.HoverMove,
                QEvent.Type.Enter,
                QEvent.Type.Leave,
            ):
                return True
            return False

    blocker = _BlockSpontaneousMouse()
    app.installEventFilter(blocker)
    win = MainWindow()
    try:
        win.resize(1280, 720)
        win.show()
        win.activateWindow()
        QApplication.processEvents()

        win._toggle_setting("show_line_translation")
        win._overlay.set_subtitle("Hello world!", "你好世界")
        QApplication.processEvents()

        center_local = QPoint(win._video_widget.width() // 2, win._video_widget.height() // 2)
        center_global = win._video_widget.mapToGlobal(center_local)
        cursor_pos = [center_global]
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: cursor_pos[0])

        # Entering fullscreen keeps cursor visible initially and arms cursor idle timer
        win.toggle_fullscreen()
        win.activateWindow()
        QApplication.processEvents()
        assert win._is_fullscreen is True
        assert win._fs_cursor_hidden is False
        assert win._fs_cursor_hide_timer.isActive() is True
        assert QApplication.overrideCursor() is None

        # Idle timeout hides cursor everywhere via BlankCursor
        win._on_fs_cursor_hide_timeout()
        QApplication.processEvents()
        assert win._fs_cursor_hidden is True
        assert QApplication.overrideCursor() is not None
        assert QApplication.overrideCursor().shape() == Qt.CursorShape.BlankCursor
        assert win.cursor().shape() == Qt.CursorShape.BlankCursor

        # Same-coordinate synthetic MouseMove must NOT wake hidden cursor
        same_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(win._video_widget.mapFromGlobal(cursor_pos[0])),
            QPointF(cursor_pos[0]),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(win._video_widget, same_move)
        QApplication.processEvents()
        assert win._fs_cursor_hidden is True

        # Keyboard playback shortcuts must NOT wake hidden cursor
        space_evt = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Space, Qt.KeyboardModifier.NoModifier)
        win.eventFilter(win, space_evt)
        assert win._fs_cursor_hidden is True

        # Moving mouse to a new position immediately restores cursor and restarts timer
        moved_global = center_global + QPoint(14, 10)
        cursor_pos[0] = moved_global
        real_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(win._video_widget.mapFromGlobal(moved_global)),
            QPointF(moved_global),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(win._video_widget, real_move)
        QApplication.processEvents()
        assert win._fs_cursor_hidden is False
        assert QApplication.overrideCursor() is None
        assert win.cursor().shape() == Qt.CursorShape.ArrowCursor
        assert win._fs_cursor_hide_timer.isActive() is True

        # Moving mouse over subtitle overlay child label also wakes hidden cursor
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is True
        assert win._overlay._cn_lbl.hasMouseTracking() is True
        sub_local = QPoint(max(1, win._overlay._cn_lbl.width() // 2), max(1, win._overlay._cn_lbl.height() // 2))
        sub_global = win._overlay._cn_lbl.mapToGlobal(sub_local)
        cursor_pos[0] = sub_global
        sub_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(sub_local),
            QPointF(sub_global),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(win._overlay._cn_lbl, sub_move)
        QApplication.processEvents()
        assert win._fs_cursor_hidden is False
        assert QApplication.overrideCursor() is None

        # Wheel activity while cursor is hidden wakes cursor
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is True
        wheel_pos = QPointF(win._video_widget.mapFromGlobal(cursor_pos[0]))
        wheel_evt = QWheelEvent(
            wheel_pos,
            QPointF(cursor_pos[0]),
            QPoint(0, 0),
            QPoint(0, 120),
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(win._video_widget, wheel_evt)
        QApplication.processEvents()
        assert win._fs_cursor_hidden is False
        assert QApplication.overrideCursor() is None

        # Slider or subtitle drag prevents cursor hiding and restarts timer
        win._slider_dragging = True
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is False
        assert win._fs_cursor_hide_timer.isActive() is True
        win._slider_dragging = False

        win._overlay._dragging = True
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is False
        assert win._fs_cursor_hide_timer.isActive() is True
        win._overlay._dragging = False

        # Cursor outside fullscreen window (e.g. second monitor) must NOT hide
        cursor_pos[0] = QPoint(-500, -500)
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is False

        # Window deactivation restores cursor; reactivation re-arms timer
        cursor_pos[0] = center_global
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is True
        QApplication.sendEvent(win, QEvent(QEvent.Type.WindowDeactivate))
        QApplication.processEvents()
        assert win._fs_cursor_hidden is False
        assert QApplication.overrideCursor() is None
        assert win._fs_cursor_hide_timer.isActive() is False

        QApplication.sendEvent(win, QEvent(QEvent.Type.WindowActivate))
        QApplication.processEvents()
        assert win._fs_cursor_hide_timer.isActive() is True

        # Exiting fullscreen while cursor is hidden restores cursor and stops timer
        win._on_fs_cursor_hide_timeout()
        assert win._fs_cursor_hidden is True
        win.toggle_fullscreen()
        QApplication.processEvents()
        assert win._is_fullscreen is False
        assert win._fs_cursor_hidden is False
        assert win._fs_cursor_hide_timer.isActive() is False
        assert QApplication.overrideCursor() is None
        assert win.cursor().shape() == Qt.CursorShape.ArrowCursor
    finally:
        app.removeEventFilter(blocker)
        win.close()


def test_fullscreen_cursor_real_timer_and_close_cleanup(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    monkeypatch.setattr("local_language_reactor.ui.main_window.FULLSCREEN_CURSOR_HIDE_DELAY_MS", 40)
    app = _ensure_qt_app()

    class _BlockSpontaneousMouse(QObject):
        def eventFilter(self, _obj, event):
            if event.spontaneous() and event.type() in (
                QEvent.Type.MouseMove,
                QEvent.Type.HoverMove,
                QEvent.Type.Enter,
                QEvent.Type.Leave,
            ):
                return True
            return False

    blocker = _BlockSpontaneousMouse()
    app.installEventFilter(blocker)
    win = MainWindow()
    try:
        win.resize(1280, 720)
        win.show()
        win.activateWindow()
        QApplication.processEvents()

        center_global = win._video_widget.mapToGlobal(
            QPoint(win._video_widget.width() // 2, win._video_widget.height() // 2)
        )
        monkeypatch.setattr("local_language_reactor.ui.main_window.QCursor.pos", lambda: center_global)

        win.toggle_fullscreen()
        win.activateWindow()
        QApplication.processEvents()
        assert win._fs_cursor_hidden is False

        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline and not win._fs_cursor_hidden:
            QApplication.processEvents()
            time.sleep(0.01)

        assert win._fs_cursor_hidden is True
        assert QApplication.overrideCursor() is not None
        assert QApplication.overrideCursor().shape() == Qt.CursorShape.BlankCursor

        # Closing while hidden must restore application override cursor
        win.close()
        QApplication.processEvents()
        assert win._fs_cursor_hidden is False
        assert QApplication.overrideCursor() is None
    finally:
        app.removeEventFilter(blocker)
        win.close()


def test_blank_stage_left_click_toggles_play_pause_and_guards_interactions(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    _ensure_qt_app()

    video = tmp_path / "click_demo.mp4"
    video.write_bytes(b"")
    _write_srt(
        tmp_path / "click_demo.srt",
        [("00:00:01,000", "00:00:05,000", "Hello interactive world.")],
    )

    win = MainWindow()
    try:
        win.resize(1200, 720)
        win.show()
        QApplication.processEvents()

        paused = [False]
        monkeypatch.setattr(win._video_widget, "load_video", lambda *_a, **_kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        monkeypatch.setattr(win._video_widget, "is_paused", lambda: paused[0])

        def _set_paused(val: bool) -> None:
            paused[0] = bool(val)
            win._on_video_pause_changed(paused[0])

        def _toggle_pause() -> bool:
            _set_paused(not paused[0])
            return paused[0]

        monkeypatch.setattr(win._video_widget, "set_paused", _set_paused)
        monkeypatch.setattr(win._video_widget, "toggle_pause", _toggle_pause)
        monkeypatch.setattr(win.dict_service, "_fetch_json", lambda _url: None)

        # Before a video is loaded, clicking blank stage does nothing
        blank_pt = QPoint(win._video_widget.width() // 2, 120)
        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        QApplication.processEvents()
        assert paused[0] is False

        win.open_video_file(video)
        win._on_video_position(2000)
        QApplication.processEvents()

        # Left-click blank area pauses then resumes
        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        QApplication.processEvents()
        assert paused[0] is True
        assert win._btn_play.text() == "▶ 播放"

        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        QApplication.processEvents()
        assert paused[0] is False
        assert win._btn_play.text() == "⏸ 暂停"

        # Right-click blank area does NOT toggle play/pause
        QTest.mouseClick(win._video_widget, Qt.MouseButton.RightButton, pos=blank_pt)
        QApplication.processEvents()
        assert paused[0] is False

        # Dragging on blank area does NOT toggle play/pause
        drag_end = blank_pt + QPoint(40, 20)
        QTest.mousePress(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        drag_move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(drag_end),
            QPointF(win._video_widget.mapToGlobal(drag_end)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(win._video_widget, drag_move)
        QTest.mouseRelease(win._video_widget, Qt.MouseButton.LeftButton, pos=drag_end)
        QApplication.processEvents()
        assert paused[0] is False

        # Clicking subtitle overlay box (drag area) or toolbar button does NOT toggle play/pause
        assert win._overlay.isVisible()
        box_pt = QPoint(6, 6)
        QTest.mouseClick(win._overlay._box, Qt.MouseButton.LeftButton, pos=box_pt)
        QApplication.processEvents()
        assert paused[0] is False

        win._overlay._toolbar.show()
        QApplication.processEvents()
        QTest.mouseClick(win._overlay._btn_cn, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert paused[0] is False
        assert win.settings.show_line_translation is True

        # Clicking a word token triggers dictionary lookup & auto-pause; blank-area click dismisses tooltip and resumes
        word_lbl = win._overlay._word_widgets[0]
        QTest.mouseClick(word_lbl, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert win._tooltip_visible is True
        assert win._paused_by_click is True
        assert paused[0] is True

        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        QApplication.processEvents()
        assert win._tooltip_visible is False
        assert paused[0] is False

        # If user manually paused first, clicking blank area while tooltip is open only closes tooltip (stays paused)
        _set_paused(True)
        QTest.mouseClick(word_lbl, Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert win._tooltip_visible is True
        assert win._paused_by_click is False
        assert paused[0] is True

        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        QApplication.processEvents()
        assert win._tooltip_visible is False
        assert paused[0] is True

        # Next blank-area click resumes playback
        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=blank_pt)
        QApplication.processEvents()
        assert paused[0] is False

        # Double-clicking blank area toggles fullscreen and preserves play/pause state (playing -> playing)
        dclick_pt = blank_pt + QPoint(80, 30)
        QTest.mousePress(win._video_widget, Qt.MouseButton.LeftButton, pos=dclick_pt)
        QTest.mouseRelease(win._video_widget, Qt.MouseButton.LeftButton, pos=dclick_pt)
        QTest.mouseDClick(win._video_widget, Qt.MouseButton.LeftButton, pos=dclick_pt)
        QTest.mouseRelease(win._video_widget, Qt.MouseButton.LeftButton, pos=dclick_pt)
        QApplication.processEvents()
        assert win._is_fullscreen is True
        assert paused[0] is False

        # Clicking blank area in fullscreen toggles pause
        fs_blank_pt = QPoint(win._video_widget.width() // 2, 120)
        QTest.mouseClick(win._video_widget, Qt.MouseButton.LeftButton, pos=fs_blank_pt)
        QApplication.processEvents()
        assert paused[0] is True

        # Double-clicking blank area while paused exits fullscreen and preserves paused state (paused -> paused)
        fs_dclick_pt = fs_blank_pt + QPoint(80, 30)
        QTest.mousePress(win._video_widget, Qt.MouseButton.LeftButton, pos=fs_dclick_pt)
        QTest.mouseRelease(win._video_widget, Qt.MouseButton.LeftButton, pos=fs_dclick_pt)
        QTest.mouseDClick(win._video_widget, Qt.MouseButton.LeftButton, pos=fs_dclick_pt)
        QTest.mouseRelease(win._video_widget, Qt.MouseButton.LeftButton, pos=fs_dclick_pt)
        QApplication.processEvents()
        assert win._is_fullscreen is False
        assert paused[0] is True
    finally:
        win.close()


def test_folder_next_video_button_wraps_and_auto_advances(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    _ensure_qt_app()

    folder = tmp_path / "series"
    folder.mkdir()
    ep1 = folder / "ep1.mp4"
    ep2 = folder / "ep2.mp4"
    ep10 = folder / "ep10.mp4"
    for media in (ep1, ep2, ep10):
        media.write_bytes(b"")
    # Non-media files, subfolders, and audio files must not enter the video playlist.
    (folder / "ep1.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nhi\n", encoding="utf-8")
    (folder / "song.mp3").write_bytes(b"")
    (folder / "extras").mkdir()
    (folder / "extras" / "ep3.mp4").write_bytes(b"")

    win = MainWindow()
    try:
        loaded: list[str] = []
        monkeypatch.setattr(
            win._video_widget,
            "load_video",
            lambda path, start_ms=0, audio_only=False: loaded.append(str(path)),
        )
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)
        assert win._btn_next_video.isEnabled() is False
        assert win._btn_prev_video.isEnabled() is False

        win.open_video_file(ep1)
        assert win._btn_next_video.isEnabled() is True
        assert win._btn_prev_video.isEnabled() is True
        assert win._btn_next_video.parentWidget() is win._btn_row_widget
        assert win._btn_prev_video.parentWidget() is win._btn_row_widget

        win._btn_next_video.click()
        assert Path(win._video_path) == ep2.resolve()
        win._btn_next_video.click()
        assert Path(win._video_path) == ep10.resolve()  # natural order: ep2 before ep10
        win._btn_next_video.click()
        assert Path(win._video_path) == ep1.resolve()  # wraps last -> first

        # Natural EOF automatically advances to the next video and wraps at the end.
        win._on_video_playback_ended(str(ep1.resolve()))
        assert Path(win._video_path) == ep2.resolve()
        win.open_video_file(ep10)
        win._on_video_playback_ended(str(ep10.resolve()))
        assert Path(win._video_path) == ep1.resolve()

        # Stale EOF from a file already left must not skip another video.
        win._on_video_playback_ended(str(ep10.resolve()))
        assert Path(win._video_path) == ep1.resolve()
        assert loaded[-1] == str(ep1.resolve())
    finally:
        win.close()


def test_folder_previous_video_button_wraps_backward(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    _ensure_qt_app()

    folder = tmp_path / "series"
    folder.mkdir()
    ep1 = folder / "ep1.mp4"
    ep2 = folder / "ep2.mp4"
    ep10 = folder / "ep10.mp4"
    for media in (ep1, ep2, ep10):
        media.write_bytes(b"")
    (folder / "song.mp3").write_bytes(b"")

    win = MainWindow()
    try:
        loaded: list[str] = []
        monkeypatch.setattr(
            win._video_widget,
            "load_video",
            lambda path, start_ms=0, audio_only=False: loaded.append(str(path)),
        )
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)

        win.open_video_file(ep1)
        win._btn_prev_video.click()
        assert Path(win._video_path) == ep10.resolve()  # wraps first -> last
        win._btn_prev_video.click()
        assert Path(win._video_path) == ep2.resolve()  # natural order: ep10 before ep2
        win._btn_prev_video.click()
        assert Path(win._video_path) == ep1.resolve()
        assert loaded[-1] == str(ep1.resolve())
    finally:
        win.close()


def test_folder_next_video_keeps_audio_playlist_separate(tmp_path, monkeypatch):
    monkeypatch.setenv("APPDATA", str(tmp_path / "appdata"))
    _ensure_qt_app()

    folder = tmp_path / "music"
    folder.mkdir()
    song1 = folder / "01 - First.mp3"
    song2 = folder / "02 - Second.mp3"
    video = folder / "movie.mp4"
    for media in (song1, song2, video):
        media.write_bytes(b"")

    win = MainWindow()
    try:
        monkeypatch.setattr(win._video_widget, "load_video", lambda *_a, **_kw: None)
        monkeypatch.setattr(win._video_widget, "get_duration_ms", lambda: 0)

        win.open_video_file(song1)
        win._btn_next_video.click()
        assert Path(win._video_path) == song2.resolve()
        win._btn_prev_video.click()
        assert Path(win._video_path) == song1.resolve()  # skips movie.mp4
        win.open_video_file(song2)
        win._on_video_playback_ended(str(song2.resolve()))
        assert Path(win._video_path) == song1.resolve()
    finally:
        win.close()
