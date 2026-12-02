"""Embedded libmpv video widget rendered inside QOpenGLWidget for alpha-composited Qt overlays."""

from __future__ import annotations

import os
from pathlib import Path

from PySide6.QtCore import Qt, Signal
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


class MpvVideoWidget(QOpenGLWidget):
    """Hardware-accelerated libmpv video surface compatible with translucent Qt overlays."""

    _frame_ready = Signal()
    position_changed = Signal(int)  # milliseconds
    duration_changed = Signal(int)  # milliseconds
    pause_changed = Signal(bool)
    file_loaded = Signal(str)
    tracks_changed = Signal(list)
    mpv_sub_text_changed = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._render_ctx: mpv.MpvRenderContext | None = None
        self._gl_proc_fn = None
        self._is_shutting_down = False
        self._current_path = ""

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
        )

        self._frame_ready.connect(self._schedule_gl_update, Qt.ConnectionType.QueuedConnection)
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
            if not self._is_shutting_down and val is not None:
                self.pause_changed.emit(bool(val))

        @self.mpv.property_observer("track-list")
        def _on_tracks(_name, val) -> None:
            if not self._is_shutting_down and isinstance(val, list):
                self.tracks_changed.emit(val)

        @self.mpv.property_observer("sub-text")
        def _on_sub_text(_name, val) -> None:
            if not self._is_shutting_down:
                self.mpv_sub_text_changed.emit(str(val or "").strip())

        @self.mpv.event_callback("file-loaded")
        def _on_file_loaded(_event) -> None:
            if not self._is_shutting_down:
                self.file_loaded.emit(self._current_path)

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

    def load_video(self, path: str | Path, start_ms: int = 0) -> None:
        if not self._mpv_ready():
            return
        resolved = str(Path(path).resolve())
        self._current_path = resolved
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
