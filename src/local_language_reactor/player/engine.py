"""Embedded libmpv video widget rendered inside QOpenGLWidget for alpha-composited Qt overlays."""

from __future__ import annotations

import os
import time
from pathlib import Path

from PySide6.QtCore import QTimer, Qt, Signal
from PySide6.QtGui import QOpenGLContext
from PySide6.QtOpenGLWidgets import QOpenGLWidget

from local_language_reactor.config import BIN_DIR


def _ensure_mpv_dll_path() -> None:
    bin_str = str(BIN_DIR)
    if bin_str not in os.environ.get("PATH", ""):
        os.environ["PATH"] = bin_str + os.pathsep + os.environ.get("PATH", "")
    if hasattr(os, "add_dll_directory") and BIN_DIR.is_dir():
        try:
            os.add_dll_directory(bin_str)
        except OSError:
            pass


_ensure_mpv_dll_path()
import mpv  # noqa: E402


def _get_gl_proc_address(_ctx: object, name: bytes) -> int:
    gl_ctx = QOpenGLContext.currentContext()
    if gl_ctx is None:
        return 0
    addr = gl_ctx.getProcAddress(name)
    return int(addr) if addr else 0


# libmpv's WASAPI output calls IAudioClient_Stop() when playback is paused and only
# IAudioClient_Start() when it resumes (audio/out/ao_wasapi.c). Windows may expire or
# invalidate that audio session during a long pause; Start() then fails, mpv only logs
# the error, and playback resumes silently. Toggling the audio track forces libmpv to
# tear down the old AO and open a fresh WASAPI session.
AUDIO_RESUME_REINIT_SEC = 30.0
AUDIO_RESUME_CHECK_DELAY_MS = 700
AUDIO_RESUME_REINIT_DELAY_MS = 200
AUDIO_DEVICE_CHECK_DELAY_MS = 900
AUDIO_AID_RESTORE_DELAY_MS = 150
AUDIO_REINIT_COOLDOWN_SEC = 2.0


class MpvVideoWidget(QOpenGLWidget):
    """Hardware-accelerated libmpv video surface compatible with translucent Qt overlays."""

    _frame_ready = Signal()
    position_changed = Signal(int)  # milliseconds
    duration_changed = Signal(int)  # milliseconds
    pause_changed = Signal(bool)
    file_loaded = Signal(str)
    playback_ended = Signal(str)  # current media path when playback reaches EOF
    tracks_changed = Signal(list)
    mpv_sub_text_changed = Signal(str)
    _audio_check_requested = Signal(int, bool)  # delay_ms, force_reinit

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._render_ctx: mpv.MpvRenderContext | None = None
        self._gl_proc_fn = None
        self._is_shutting_down = False
        self._current_path = ""
        self._eof_notified = False
        self._audio_only = False

        # Audio self-healing state (long-pause WASAPI session recovery).
        self._has_audio_track = False
        self._paused_since: float | None = None
        self._reopen_aid_target: object | None = None
        self._audio_force_next = False
        self._last_audio_reinit_ts = 0.0
        self._audio_check_timer = QTimer(self)
        self._audio_check_timer.setSingleShot(True)
        self._audio_check_timer.timeout.connect(self._check_audio_output)
        self._audio_restore_timer = QTimer(self)
        self._audio_restore_timer.setSingleShot(True)
        self._audio_restore_timer.timeout.connect(self._restore_audio_track)

        self.mpv = mpv.MPV(
            vo="libmpv",
            hwdec="auto-safe",
            keep_open="yes",
            idle="yes",
            osc="no",
            osd_level=0,
            load_scripts="no",
            ytdl="no",
            input_default_bindings="no",
            input_vo_keyboard="no",
            sub_auto="no",  # We manage subtitles via our interactive overlay & explicit track selection
            sub_visibility="no",
            # Never disable the audio track when the endpoint briefly disappears (e.g. the
            # monitor sleeps). Keeping it on ao/null lets us reopen it once the device is back.
            audio_fallback_to_null="yes",
        )

        self._frame_ready.connect(self._schedule_gl_update, Qt.ConnectionType.QueuedConnection)
        self._audio_check_requested.connect(self._schedule_audio_check, Qt.ConnectionType.QueuedConnection)
        self._bind_observers()

    def _bind_observers(self) -> None:
        @self.mpv.property_observer("time-pos")
        def _on_time_pos(_name, val) -> None:
            if not self._is_shutting_down and val is not None:
                self.position_changed.emit(max(0, int(float(val) * 1000)))

        @self.mpv.property_observer("duration")
        def _on_duration(_name, val) -> None:
            if not self._is_shutting_down and val is not None:
                self.duration_changed.emit(max(0, int(float(val) * 1000)))

        @self.mpv.property_observer("pause")
        def _on_pause(_name, val) -> None:
            self._handle_pause_property(val)

        @self.mpv.property_observer("track-list")
        def _on_tracks(_name, val) -> None:
            if self._is_shutting_down or not isinstance(val, list):
                return
            had_audio_track = self._has_audio_track
            self._has_audio_track = any(
                isinstance(track, dict) and str(track.get("type") or "") == "audio" for track in val
            )
            if self._has_audio_track and not had_audio_track:
                self._audio_check_requested.emit(AUDIO_DEVICE_CHECK_DELAY_MS, False)
            self.tracks_changed.emit(val)

        @self.mpv.property_observer("audio-device-list")
        def _on_audio_devices(_name, _val) -> None:
            if not self._is_shutting_down:
                self._audio_check_requested.emit(AUDIO_DEVICE_CHECK_DELAY_MS, False)

        @self.mpv.property_observer("sub-text")
        def _on_sub_text(_name, val) -> None:
            if not self._is_shutting_down:
                self.mpv_sub_text_changed.emit(str(val or "").strip())

        @self.mpv.event_callback("file-loaded")
        def _on_file_loaded(_event) -> None:
            if not self._is_shutting_down:
                self._audio_check_requested.emit(AUDIO_DEVICE_CHECK_DELAY_MS, False)
                self.file_loaded.emit(self._current_path)

        @self.mpv.property_observer("eof-reached")
        def _on_eof_reached(_name, val) -> None:
            # With keep-open=yes libmpv pauses at EOF instead of unloading the file, so
            # end-file is not emitted; eof-reached going true is the reliable signal.
            if self._is_shutting_down:
                return
            if not bool(val):
                self._eof_notified = False
                return
            # Audio-only files have vid=no, so temporarily setting aid=no (the fallback
            # re-init path) leaves no selected track and makes mpv report EOF instantly.
            # Once the track is restored mpv reports eof-reached=false again; ignore the
            # artificial EOF so it cannot advance to the next song.
            if self._audio_only and self._reopen_aid_target is not None:
                return
            if self._current_path and not self._eof_notified:
                self._eof_notified = True
                self.playback_ended.emit(self._current_path)

    def initializeGL(self) -> None:
        self._gl_proc_fn = mpv.MpvGlGetProcAddressFn(_get_gl_proc_address)
        self._render_ctx = mpv.MpvRenderContext(
            self.mpv,
            "opengl",
            opengl_init_params={"get_proc_address": self._gl_proc_fn},
        )
        self._render_ctx.update_cb = self._on_mpv_render_update

    def _on_mpv_render_update(self) -> None:
        if not self._is_shutting_down:
            self._frame_ready.emit()

    def _schedule_gl_update(self) -> None:
        if not self._is_shutting_down and self.isVisible():
            self.update()

    def paintGL(self) -> None:
        if self._render_ctx is None or self._is_shutting_down:
            return
        dpr = self.devicePixelRatioF()
        w = max(1, int(self.width() * dpr))
        h = max(1, int(self.height() * dpr))
        self._render_ctx.render(
            flip_y=True,
            opengl_fbo={
                "fbo": self.defaultFramebufferObject(),
                "w": w,
                "h": h,
                "internal_format": 0,
            },
        )

    def _mpv_ready(self) -> bool:
        return not self._is_shutting_down and getattr(self.mpv, "handle", None) is not None

    def load_video(self, path: str | Path, start_ms: int = 0, audio_only: bool = False) -> None:
        if not self._mpv_ready():
            return
        resolved = str(Path(path).resolve())
        self._current_path = resolved
        self._audio_only = bool(audio_only)
        # Always start the new file with automatic audio-track selection: a lost endpoint or
        # an in-flight re-init may have left aid=no behind (libmpv keeps it across loadfile).
        self._audio_restore_timer.stop()
        self._reopen_aid_target = None
        try:
            self.mpv.aid = "auto"
        except Exception:
            pass
        # Music files skip libmpv's video pipeline entirely (cover art is not needed: the
        # Qt music backdrop renders instead). Reset to auto before every video load because
        # track selection properties persist across loadfile.
        try:
            self.mpv.vid = "no" if audio_only else "auto"
        except Exception:
            pass
        self._has_audio_track = False
        self._paused_since = None
        self._audio_force_next = False
        self._last_audio_reinit_ts = 0.0
        self._audio_check_timer.stop()
        if start_ms > 0:
            self.mpv.loadfile(resolved, start=f"{start_ms / 1000.0:.3f}")
        else:
            self.mpv.play(resolved)
        self.mpv.pause = False

    def is_paused(self) -> bool:
        if not self._mpv_ready():
            return True
        try:
            return bool(self.mpv.pause)
        except Exception:
            return True

    def set_paused(self, paused: bool) -> None:
        if not self._mpv_ready():
            return
        try:
            self.mpv.pause = bool(paused)
        except Exception:
            pass

    def toggle_pause(self) -> bool:
        next_state = not self.is_paused()
        self.set_paused(next_state)
        return next_state

    # -------------------- Audio output self-healing --------------------
    def _handle_pause_property(self, val, now: float | None = None) -> None:
        """Track pause duration and re-validate the audio session on resume."""
        if self._is_shutting_down or val is None:
            return
        paused = bool(val)
        now = time.monotonic() if now is None else now
        if paused:
            self._paused_since = now
        else:
            since = self._paused_since
            self._paused_since = None
            paused_for = (now - since) if since is not None else 0.0
            force = paused_for >= AUDIO_RESUME_REINIT_SEC
            delay = AUDIO_RESUME_REINIT_DELAY_MS if force else AUDIO_RESUME_CHECK_DELAY_MS
            self._audio_check_requested.emit(delay, force)
        self.pause_changed.emit(paused)

    def _schedule_audio_check(self, delay_ms: int, force: bool = False) -> None:
        if self._is_shutting_down:
            return
        self._audio_force_next = self._audio_force_next or force
        if force or not self._audio_check_timer.isActive():
            self._audio_check_timer.start(max(100, int(delay_ms)))

    def _audio_output_healthy(self) -> bool:
        if not self._mpv_ready():
            return True
        try:
            aid = self.mpv.aid
            if aid in (None, False, "no"):
                return False
            current_ao = self.mpv.current_ao
            out_params = self.mpv.audio_out_params
        except Exception:
            return True
        return bool(current_ao) and current_ao != "null" and bool(out_params)

    def _has_audio_output_device(self) -> bool:
        try:
            devices = self.mpv.audio_device_list
        except Exception:
            return True
        if not isinstance(devices, list):
            return True
        for device in devices:
            name = str((device or {}).get("name") or "")
            if name and name != "auto":
                return True
        return False

    def _check_audio_output(self) -> None:
        if self._is_shutting_down:
            return
        if not self._current_path or not self._has_audio_track:
            self._audio_force_next = False
            return
        if not self._mpv_ready() or self.is_paused():
            # Keep a pending forced re-init: the audio session is only re-opened on resume.
            return
        try:
            if self.mpv.eof_reached:
                self._audio_force_next = False
                return
        except Exception:
            pass
        force = self._audio_force_next
        if not force and self._audio_output_healthy():
            return
        if not self._has_audio_output_device():
            return
        now = time.monotonic()
        if now - self._last_audio_reinit_ts < AUDIO_REINIT_COOLDOWN_SEC:
            self._audio_force_next = False
            return
        self._audio_force_next = False
        self._last_audio_reinit_ts = now
        self._reinit_audio_output()

    def _reinit_audio_output(self) -> None:
        """Recreate the audio chain so libmpv opens a fresh WASAPI session."""
        if self._is_shutting_down or self._reopen_aid_target is not None or not self._mpv_ready():
            return
        if self._audio_only and self._reload_audio_output():
            # ao-reload rebuilds the AO in place; no track switching is needed. This is
            # important for music: with vid=no, setting aid=no would trigger an instant EOF.
            return
        try:
            current_aid = self.mpv.aid
        except Exception:
            return
        restore_to = "auto" if current_aid in (None, False, "no") else current_aid
        self._reopen_aid_target = restore_to
        if current_aid not in (None, False, "no"):
            try:
                self.mpv.aid = "no"
            except Exception:
                self._reopen_aid_target = None
                return
        self._audio_restore_timer.start(AUDIO_AID_RESTORE_DELAY_MS)

    def _reload_audio_output(self) -> bool:
        """Ask libmpv to rebuild its audio output without touching the track list."""
        command = getattr(self.mpv, "command", None)
        if not callable(command):
            return False
        try:
            command("ao-reload")
            return True
        except Exception:
            return False

    def _restore_audio_track(self) -> None:
        target = self._reopen_aid_target
        self._reopen_aid_target = None
        if target is None or self._is_shutting_down or not self._mpv_ready():
            return
        try:
            self.mpv.aid = target
        except Exception:
            pass

    def restart_audio_output(self) -> None:
        """Force a fresh audio session (manual fix when sound is lost after a long pause)."""
        if self._is_shutting_down or not self._current_path or not self._mpv_ready():
            return
        self._audio_check_timer.stop()
        self._audio_force_next = False
        self._last_audio_reinit_ts = 0.0
        self._reinit_audio_output()

    def get_position_ms(self) -> int:
        if not self._mpv_ready():
            return 0
        try:
            val = self.mpv.time_pos
            return max(0, int(float(val) * 1000)) if val is not None else 0
        except Exception:
            return 0

    def get_duration_ms(self) -> int:
        if not self._mpv_ready():
            return 0
        try:
            val = self.mpv.duration
            return max(0, int(float(val) * 1000)) if val is not None else 0
        except Exception:
            return 0

    def get_metadata(self) -> dict[str, str]:
        """Return normalized media tags (title/artist/album/...) exposed by libmpv."""
        if not self._mpv_ready():
            return {}
        try:
            raw = self.mpv.metadata
        except Exception:
            return {}
        if not isinstance(raw, dict):
            return {}
        out: dict[str, str] = {}
        for key, value in raw.items():
            name = str(key or "").split("/")[-1].strip().lower()
            text = str(value or "").strip()
            if name and text and name not in out:
                out[name] = text
        return out

    def seek_ms(self, target_ms: int, exact: bool = True) -> None:
        if not self._mpv_ready():
            return
        sec = max(0.0, float(target_ms) / 1000.0)
        precision = "absolute+exact" if exact else "absolute"
        try:
            self.mpv.seek(sec, precision)
        except Exception:
            pass

    def seek_relative_sec(self, delta_sec: float) -> None:
        if not self._mpv_ready():
            return
        try:
            self.mpv.seek(float(delta_sec), "relative")
        except Exception:
            pass

    def set_volume(self, volume: int) -> None:
        if not self._mpv_ready():
            return
        try:
            self.mpv.volume = max(0, min(130, int(volume)))
        except Exception:
            pass

    def set_speed(self, speed: float) -> None:
        if not self._mpv_ready():
            return
        try:
            self.mpv.speed = max(0.25, min(3.0, float(speed)))
        except Exception:
            pass

    def set_brightness(self, brightness: int) -> None:
        """Adjust the video equalizer brightness (mpv range: -100..100, 0 = neutral)."""
        if not self._mpv_ready():
            return
        try:
            self.mpv.brightness = max(-100, min(100, int(brightness)))
        except Exception:
            pass

    def get_brightness(self) -> int:
        if not self._mpv_ready():
            return 0
        try:
            return int(round(float(self.mpv.brightness)))
        except Exception:
            return 0

    def set_audio_track(self, aid: int | str) -> None:
        """Select an audio track by mpv track id ('auto' / 'no' are also accepted)."""
        if not self._mpv_ready():
            return
        try:
            value: int | str = aid if isinstance(aid, str) else max(1, int(aid))
        except (TypeError, ValueError):
            return
        # Cancel an in-flight self-heal restore so it cannot overwrite the user's choice.
        self._audio_restore_timer.stop()
        self._reopen_aid_target = None
        try:
            self.mpv.aid = value
        except Exception:
            pass

    def get_audio_track_id(self) -> int | None:
        """Return the active mpv audio track id, or None when audio is unavailable/disabled."""
        if not self._mpv_ready():
            return None
        try:
            aid = self.mpv.aid
        except Exception:
            return None
        if isinstance(aid, bool) or aid is None:
            return None
        try:
            value = int(aid)
        except (TypeError, ValueError):
            return None
        return value if value > 0 else None

    def set_native_subtitle_visible(self, visible: bool, sid: int | None = None) -> None:
        if not self._mpv_ready():
            return
        try:
            if sid is not None:
                self.mpv.sid = sid
            self.mpv.sub_visibility = "yes" if visible else "no"
        except Exception:
            pass

    def cleanup(self) -> None:
        if self._is_shutting_down:
            return
        self._is_shutting_down = True
        self._audio_check_timer.stop()
        self._audio_restore_timer.stop()
        self._reopen_aid_target = None
        if self._render_ctx is not None:
            try:
                self.makeCurrent()
                self._render_ctx.update_cb = None
                self._render_ctx.free()
                self.doneCurrent()
            except Exception:
                pass
            self._render_ctx = None
        if getattr(self.mpv, "handle", None) is not None:
            try:
                self.mpv.terminate()
            except Exception:
                pass
