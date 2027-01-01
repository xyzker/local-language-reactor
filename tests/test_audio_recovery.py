"""Tests for the WASAPI audio-session recovery used after long pauses."""

from __future__ import annotations

import time

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from local_language_reactor.player import engine as engine_mod
from local_language_reactor.player.engine import MpvVideoWidget


def _ensure_qt_app() -> QApplication:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    return QApplication.instance() or QApplication([])


class _FakeMpv:
    """Minimal stand-in exposing the libmpv properties used by the recovery logic."""

    handle = object()

    def __init__(self, **_kwargs) -> None:
        object.__setattr__(self, "aid_writes", [])
        self.init_kwargs: dict[str, object] = {}
        self.aid = 1
        self.current_ao = "wasapi"
        self.audio_out_params = {"samplerate": 48000, "format": "float"}
        self.audio_device_list = [{"name": "auto"}, {"name": "wasapi/{device}"}]
        self.pause = False
        self.eof_reached = False
        self.commands: list[tuple] = []
        self.property_handlers: dict[str, list] = {}
        self.event_handlers: dict[str, list] = {}
        self.terminated = False

    def __setattr__(self, name, value) -> None:
        if name == "aid":
            object.__getattribute__(self, "aid_writes").append(value)
        object.__setattr__(self, name, value)

    def property_observer(self, name: str):
        def register(handler):
            self.property_handlers.setdefault(name, []).append(handler)
            return handler

        return register

    def event_callback(self, name: str):
        def register(handler):
            self.event_handlers.setdefault(name, []).append(handler)
            return handler

        return register

    def emit_property(self, name: str, value) -> None:
        for handler in self.property_handlers.get(name, []):
            handler(name, value)

    def terminate(self) -> None:
        self.terminated = True
        # Mirror python-mpv: the handle becomes invalid after termination.
        object.__setattr__(self, "handle", None)

    def play(self, _filename: str) -> None:
        pass

    def loadfile(self, _filename: str, **_kwargs) -> None:
        pass

    def command(self, *args) -> None:
        self.commands.append(args)


class _WidgetHarness:
    def __init__(self, monkeypatch) -> None:
        self.fake = _FakeMpv()
        self.fake.aid_writes.clear()

        def fake_mpv_factory(**kwargs):
            self.fake.init_kwargs = kwargs
            return self.fake

        monkeypatch.setattr(engine_mod.mpv, "MPV", fake_mpv_factory)
        _ensure_qt_app()
        self.widget = MpvVideoWidget()
        self.widget._current_path = "C:/video/demo.mkv"
        self.widget._has_audio_track = True
        self.widget._last_audio_reinit_ts = 0.0

    def wait_for_aid(self, expected: object, timeout: float = 2.0) -> bool:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.widget.mpv.aid == expected:
                return True
            QApplication.processEvents()
            time.sleep(0.01)
        return self.widget.mpv.aid == expected

    def close(self) -> None:
        self.widget.cleanup()
        self.widget.deleteLater()
        QApplication.processEvents()


def test_engine_configures_audio_fallback_and_watchers(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    try:
        assert harness.fake.init_kwargs.get("audio_fallback_to_null") == "yes"
        assert "audio-device-list" in harness.fake.property_handlers
        assert "pause" in harness.fake.property_handlers
        assert "track-list" in harness.fake.property_handlers
        assert "file-loaded" in harness.fake.event_handlers
    finally:
        harness.close()


def test_pause_duration_selects_health_check_or_forced_reinit(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    events: list[tuple[int, bool]] = []
    harness.widget._audio_check_requested.connect(
        lambda delay, force: events.append((delay, force)),
        Qt.ConnectionType.DirectConnection,
    )
    try:
        harness.widget._handle_pause_property(True, now=100.0)
        assert events == []

        # Short pause: cheap health check only.
        harness.widget._handle_pause_property(False, now=110.0)
        assert events == [(engine_mod.AUDIO_RESUME_CHECK_DELAY_MS, False)]

        # A pause long enough for the WASAPI session to expire forces a fresh AO.
        harness.widget._handle_pause_property(True, now=200.0)
        harness.widget._handle_pause_property(False, now=200.0 + engine_mod.AUDIO_RESUME_REINIT_SEC)
        assert events[-1] == (engine_mod.AUDIO_RESUME_REINIT_DELAY_MS, True)
    finally:
        harness.close()


def test_pause_observer_tracks_real_mpv_property(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    forced: list[bool] = []
    harness.widget._audio_check_requested.connect(
        lambda _delay, force: forced.append(force),
        Qt.ConnectionType.DirectConnection,
    )
    try:
        harness.fake.emit_property("pause", True)
        harness.widget._paused_since = 0.0  # pretend this pause started long ago
        harness.fake.emit_property("pause", False)
        assert forced == [True]
    finally:
        harness.close()


def test_audio_health_detects_dead_output(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    try:
        assert harness.widget._audio_output_healthy() is True

        fake.audio_out_params = None  # ${audio-format} == unavailable
        assert harness.widget._audio_output_healthy() is False

        fake.audio_out_params = {"format": "float"}
        fake.current_ao = "null"  # fallback-to-null after losing the endpoint
        assert harness.widget._audio_output_healthy() is False

        fake.current_ao = "wasapi"
        fake.aid = "no"  # mpv disabled the track instead of falling back
        assert harness.widget._audio_output_healthy() is False

        fake.aid = 1
        assert harness.widget._audio_output_healthy() is True
    finally:
        harness.close()


def test_check_reinitializes_dead_audio_and_restores_track(monkeypatch) -> None:
    monkeypatch.setattr(engine_mod, "AUDIO_AID_RESTORE_DELAY_MS", 10)
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    try:
        fake.audio_out_params = None
        harness.widget._check_audio_output()

        assert fake.aid_writes == ["no"]
        assert harness.wait_for_aid(1) is True
        assert fake.aid_writes == ["no", 1]
    finally:
        harness.close()


def test_check_skips_while_paused_or_without_audio_track(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    try:
        fake.audio_out_params = None
        fake.pause = True
        harness.widget._audio_force_next = True
        harness.widget._check_audio_output()
        assert fake.aid_writes == []

        fake.pause = False
        harness.widget._has_audio_track = False
        harness.widget._audio_force_next = True
        harness.widget._check_audio_output()
        assert fake.aid_writes == []

        # No output device at all: wait for the device-list observer instead of reloading blindly.
        harness.widget._has_audio_track = True
        fake.audio_device_list = [{"name": "auto"}]
        harness.widget._audio_force_next = True
        harness.widget._check_audio_output()
        assert fake.aid_writes == []
    finally:
        harness.close()


def test_load_video_restores_track_before_switching_files(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    try:
        # A lost endpoint may have disabled the track outside our control.
        fake.aid = "no"
        harness.widget.load_video("C:/video/next.mkv")
        assert fake.aid == "auto"

        # Also un-mute the track when a re-init is still in flight during the file switch.
        fake.aid = "no"
        harness.widget._reopen_aid_target = "auto"
        harness.widget._audio_restore_timer.start(5000)

        harness.widget.load_video("C:/video/next.mkv")

        assert fake.aid == "auto"
        assert harness.widget._reopen_aid_target is None
        assert harness.widget._audio_restore_timer.isActive() is False
    finally:
        harness.close()


def test_manual_restart_forces_reinit(monkeypatch) -> None:
    monkeypatch.setattr(engine_mod, "AUDIO_AID_RESTORE_DELAY_MS", 10)
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    try:
        # Healthy output is still recycled on demand.
        harness.widget.restart_audio_output()
        assert fake.aid_writes == ["no"]
        assert harness.wait_for_aid(1) is True

        harness.widget._current_path = ""
        fake.aid_writes.clear()
        harness.widget.restart_audio_output()
        assert fake.aid_writes == []
    finally:
        harness.close()


def test_audio_only_reinit_uses_ao_reload_without_touching_tracks(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    ended: list[str] = []
    harness.widget.playback_ended.connect(ended.append, Qt.ConnectionType.DirectConnection)
    try:
        harness.widget.load_video("C:/music/song.mp3", audio_only=True)
        fake.aid_writes.clear()
        fake.commands.clear()

        harness.widget.restart_audio_output()

        assert fake.commands == [("ao-reload",)]
        assert fake.aid_writes == []
        assert harness.widget._reopen_aid_target is None
        assert ended == []
    finally:
        harness.close()


def test_audio_only_aid_fallback_ignores_artificial_eof(monkeypatch) -> None:
    monkeypatch.setattr(engine_mod, "AUDIO_AID_RESTORE_DELAY_MS", 10)
    harness = _WidgetHarness(monkeypatch)
    fake = harness.fake
    ended: list[str] = []
    harness.widget.playback_ended.connect(ended.append, Qt.ConnectionType.DirectConnection)
    try:
        harness.widget.load_video("C:/music/song.mp3", audio_only=True)
        fake.aid_writes.clear()
        fake.command = None  # simulate libmpv without ao-reload
        fake.eof_reached = False

        harness.widget.restart_audio_output()
        assert fake.aid_writes == ["no"]

        # Disabling the only selected track makes mpv report EOF immediately.
        fake.eof_reached = True
        fake.emit_property("eof-reached", True)
        assert ended == []

        assert harness.wait_for_aid("auto") is True
        # Restoring the track clears the artificial EOF; the playlist must not advance.
        fake.eof_reached = False
        fake.emit_property("eof-reached", False)
        assert ended == []

        # A real EOF after the re-init still advances the playlist.
        fake.eof_reached = True
        fake.emit_property("eof-reached", True)
        assert ended == [harness.widget._current_path]
    finally:
        harness.close()


def test_eof_reached_emits_playback_ended_once(monkeypatch) -> None:
    harness = _WidgetHarness(monkeypatch)
    try:
        ended: list[str] = []
        harness.widget.playback_ended.connect(ended.append, Qt.ConnectionType.DirectConnection)

        harness.fake.emit_property("eof-reached", False)
        assert ended == []
        harness.fake.emit_property("eof-reached", True)
        assert ended == ["C:/video/demo.mkv"]
        # Repeated notifications for the same EOF do not advance the folder twice.
        harness.fake.emit_property("eof-reached", True)
        assert ended == ["C:/video/demo.mkv"]

        harness.widget._current_path = "C:/video/next.mkv"
        harness.fake.emit_property("eof-reached", False)
        harness.fake.emit_property("eof-reached", True)
        assert ended == ["C:/video/demo.mkv", "C:/video/next.mkv"]
    finally:
        harness.close()
