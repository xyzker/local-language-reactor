"""Main application window combining libmpv video, interactive overlay, dictionary card, and sidebar."""

from __future__ import annotations

import ctypes
import re
import sys
import threading
import time
from ctypes import wintypes
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QAction,
    QActionGroup,
    QColor,
    QCursor,
    QDragEnterEvent,
    QDropEvent,
    QHoverEvent,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
)
from PySide6.QtWidgets import (
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSplitter,
    QStyle,
    QStyleOptionSlider,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor import file_association, taskbar
from local_language_reactor.audio.cover import extract_album_art
from local_language_reactor.audio.cover_download import download_album_cover
from local_language_reactor.audio.speaker import PronunciationPlayer
from local_language_reactor.audio.tags import read_audio_tags
from local_language_reactor.config import (
    APP_NAME,
    AUDIO_EXTENSIONS,
    MEDIA_EXTENSIONS,
    VIDEO_EXTENSIONS,
    AppSettings,
    LocalStore,
    VideoPlaybackState,
    get_font_family,
    is_audio_path,
    is_media_path,
    normalize_video_key,
)
from local_language_reactor.dictionary.japanese import detect_text_language
from local_language_reactor.dictionary.service import DictionaryService, WordEntry
from local_language_reactor.dictionary.tokenizer import count_phrase_words
from local_language_reactor.player.controller import (
    find_cue_index_at,
    find_navigation_target,
    find_next_media_file,
    find_previous_media_file,
)
from local_language_reactor.player.engine import MpvVideoWidget
from local_language_reactor.subtitles.calibrator import align_cue_to_time, clone_cues, shift_cues
from local_language_reactor.subtitles.extract import extract_mkv_text_subtitles
from local_language_reactor.subtitles.lyrics import load_lrc_metadata
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleTrack
from local_language_reactor.subtitles.parser import (
    LYRIC_EXTENSIONS,
    SUBTITLE_EXTENSIONS,
    bilingual_cue_ratio,
    detect_language_from_cues,
    discover_local_subtitles,
    load_subtitle_file,
)
from local_language_reactor.ui import enable_mouse_tracking, load_app_icon
from local_language_reactor.ui.overlay import SubtitleOverlay
from local_language_reactor.ui.seek_hint import SeekTimeHint
from local_language_reactor.ui.settings_dialog import SettingsVocabDialog
from local_language_reactor.ui.sidebar import TranscriptSidebar, format_timestamp
from local_language_reactor.ui.subtitle_dialog import SubtitleStudioDialog
from local_language_reactor.ui.tooltip import DictionaryTooltip

FULLSCREEN_CTRL_HIDE_DELAY_MS = 3000
FULLSCREEN_CURSOR_HIDE_DELAY_MS = 3000
FULLSCREEN_TOP_BAR_HEIGHT = 40
FULLSCREEN_TOP_REVEAL_MARGIN = 96
FULLSCREEN_TOP_LEAVE_HIDE_DELAY_MS = 350
PLAYBACK_SAVE_INTERVAL_SEC = 5.0
# 「中文译文」取译文的节奏控制：同一句最短重试间隔 + 最大并行句数。
LINE_TX_MIN_INTERVAL_SEC = 4.0
LINE_TX_MAX_INFLIGHT = 8
LINE_TX_PREFETCH = 3  # 除当前句外，额外预取后面几句（批量一次请求）

# Audio track labels use friendly Chinese names for common mpv/ISO-639 language codes.
AUDIO_LANG_NAMES = {
    "eng": "英语",
    "en": "英语",
    "jpn": "日语",
    "ja": "日语",
    "chi": "中文",
    "zho": "中文",
    "zh": "中文",
    "kor": "韩语",
    "ko": "韩语",
    "fra": "法语",
    "fre": "法语",
    "fr": "法语",
    "deu": "德语",
    "ger": "德语",
    "de": "德语",
    "spa": "西班牙语",
    "es": "西班牙语",
    "rus": "俄语",
    "ru": "俄语",
    "ita": "意大利语",
    "it": "意大利语",
    "por": "葡萄牙语",
    "pt": "葡萄牙语",
    "tha": "泰语",
    "th": "泰语",
    "hin": "印地语",
    "hi": "印地语",
    "ara": "阿拉伯语",
    "ar": "阿拉伯语",
}


def _audio_track_id(track: object) -> int | None:
    """Extract a usable mpv audio track id from a track-list dict."""
    if not isinstance(track, dict):
        return None
    try:
        aid = int(track.get("id"))
    except (TypeError, ValueError):
        return None
    return aid if aid > 0 else None


def format_audio_track_label(track: dict, index: int) -> str:
    """Build a compact human-readable label such as `2 · 日语 · AC3 6ch`."""
    parts: list[str] = [str(index)]
    title = str(track.get("title") or "").strip()
    lang = str(track.get("lang") or "").strip()
    lang_name = AUDIO_LANG_NAMES.get(lang.lower(), lang)
    if title and lang_name and title.lower() != lang_name.lower():
        parts.append(f"{lang_name} · {title}")
    elif title:
        parts.append(title)
    elif lang_name:
        parts.append(lang_name)
    else:
        parts.append("音轨")

    extras: list[str] = []
    codec = str(track.get("codec") or "").strip().upper()
    if codec:
        extras.append(codec)
    channels = track.get("channels")
    if isinstance(channels, int) and channels > 0:
        extras.append(f"{channels}ch")
    if extras:
        parts.append(" ".join(extras))
    return " · ".join(parts)


class SeekSlider(QSlider):
    """Playback progress slider supporting click-to-jump anywhere along the bar and dragging."""

    hover_position_changed = Signal(int, QPoint)  # hovered milliseconds, cursor in slider coords
    hover_left = Signal()

    def __init__(self, orientation: Qt.Orientation = Qt.Orientation.Horizontal, parent: QWidget | None = None) -> None:
        super().__init__(orientation, parent)
        self._click_seeking = False
        self.setMouseTracking(True)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def _value_from_pos(self, pos: QPoint) -> int:
        opt = QStyleOptionSlider()
        self.initStyleOption(opt)
        groove = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderGroove, self
        )
        handle = self.style().subControlRect(
            QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self
        )
        is_horiz = self.orientation() == Qt.Orientation.Horizontal
        groove_len = groove.width() if is_horiz else groove.height()
        handle_len = handle.width() if is_horiz else handle.height()
        coord = pos.x() if is_horiz else pos.y()
        if groove.isValid() and groove_len > handle_len:
            slider_min = groove.x() if is_horiz else groove.y()
            slider_max = (groove.right() if is_horiz else groove.bottom()) - handle_len + 1
            handle_half = handle_len // 2
        else:
            slider_min = 0
            slider_max = max(1, (self.width() if is_horiz else self.height()) - 1)
            handle_half = 0
        span = max(1, slider_max - slider_min)
        pixel_pos = coord - handle_half - slider_min
        return QStyle.sliderValueFromPosition(
            self.minimum(), self.maximum(), pixel_pos, span, opt.upsideDown
        )

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self.maximum() > self.minimum():
            pos = event.position().toPoint()
            opt = QStyleOptionSlider()
            self.initStyleOption(opt)
            handle = self.style().subControlRect(
                QStyle.ComplexControl.CC_Slider, opt, QStyle.SubControl.SC_SliderHandle, self
            )
            if not handle.contains(pos):
                self._click_seeking = True
                target = self._value_from_pos(pos)
                prev = self.value()
                self.setSliderDown(True)
                self.setValue(target)
                if target == prev:
                    self.sliderMoved.emit(target)
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self.maximum() > self.minimum():
            pos = event.position().toPoint()
            self.hover_position_changed.emit(self._value_from_pos(pos), pos)
        if self._click_seeking:
            target = self._value_from_pos(event.position().toPoint())
            self.setValue(target)
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._click_seeking and event.button() == Qt.MouseButton.LeftButton:
            self._click_seeking = False
            target = self._value_from_pos(event.position().toPoint())
            self.setValue(target)
            self.setSliderDown(False)
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self.hover_left.emit()
        super().leaveEvent(event)


class BrightnessSlider(QSlider):
    """Picture-brightness slider; double-clicking the handle restores neutral (0)."""

    def __init__(self, orientation: Qt.Orientation = Qt.Orientation.Horizontal, parent: QWidget | None = None) -> None:
        super().__init__(orientation, parent)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setTracking(True)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.setValue(0)
            event.accept()
            return
        super().mouseDoubleClickEvent(event)


class BrightnessPopup(QFrame):
    """Floating picture-brightness panel opened from the compact ☀ toolbar button."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup | Qt.WindowType.FramelessWindowHint)
        self.setObjectName("brightnessPopup")
        self.setStyleSheet(
            "QFrame#brightnessPopup { background-color: #101522;"
            " border: 1px solid rgba(148, 163, 184, 0.35); border-radius: 8px; }"
            "QFrame#brightnessPopup QLabel { background: transparent; }"
        )
        lay = QHBoxLayout(self)
        lay.setContentsMargins(10, 8, 10, 8)
        lay.setSpacing(8)
        lay.addWidget(QLabel("☀ 亮度"))

        self.slider = BrightnessSlider()
        self.slider.setRange(-100, 100)
        self.slider.setFixedWidth(170)
        lay.addWidget(self.slider)

        self._value_lbl = QLabel("0")
        self._value_lbl.setFixedWidth(32)
        self._value_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._value_lbl.setStyleSheet("color: #7dd3fc; font-family: Consolas; font-size: 12px;")
        lay.addWidget(self._value_lbl)

        btn_reset = QPushButton("复位")
        btn_reset.setToolTip("恢复原始亮度 (0)")
        lay.addWidget(btn_reset)

        self.slider.valueChanged.connect(self._on_slider_changed)
        btn_reset.clicked.connect(lambda _checked=False: self.slider.setValue(0))
        self.last_hide_ts = 0.0
        self.adjustSize()

    def hideEvent(self, event) -> None:
        # Clicking the toolbar ☀ while the popup is open closes it first; remembering when
        # it hid lets that same click avoid immediately reopening the panel.
        self.last_hide_ts = time.monotonic()
        super().hideEvent(event)

    def _on_slider_changed(self, value: int) -> None:
        self._value_lbl.setText(f"{value:+d}" if value else "0")

    def set_value(self, value: int) -> None:
        """Sync the panel without re-emitting (used when settings change elsewhere)."""
        clamped = max(-100, min(100, int(value)))
        previous = self.slider.blockSignals(True)
        self.slider.setValue(clamped)
        self.slider.blockSignals(previous)
        self._value_lbl.setText(f"{clamped:+d}" if clamped else "0")


class AlbumCoverWidget(QWidget):
    """Rounded, aspect-preserving album cover painter for the music backdrop."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._pixmap = QPixmap()
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setFixedSize(280, 280)
        self.hide()

    def has_image(self) -> bool:
        return not self._pixmap.isNull()

    def set_image(self, image: QImage | None) -> None:
        if image is None or image.isNull():
            self._pixmap = QPixmap()
            self.hide()
            self.update()
            return
        self._pixmap = QPixmap.fromImage(image)
        self.show()
        self.update()

    def paintEvent(self, event) -> None:
        if self._pixmap.isNull():
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
        rect = QRectF(self.rect().adjusted(1, 1, -1, -1))
        clip = QPainterPath()
        clip.addRoundedRect(rect, 18, 18)
        painter.setClipPath(clip)
        painter.fillRect(self.rect(), QColor(15, 23, 42, 190))

        scaled = self._pixmap.scaled(
            self.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        x = (self.width() - scaled.width()) // 2
        y = (self.height() - scaled.height()) // 2
        painter.drawPixmap(x, y, scaled)

        painter.setClipping(False)
        painter.setPen(QPen(QColor(255, 255, 255, 52), 1.2))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(rect, 18, 18)
        painter.end()


class MusicBackdrop(QFrame):
    """Ambient music-only stage background shown while playing audio files."""

    cover_download_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("musicBackdrop")
        self.setStyleSheet(
            "QFrame#musicBackdrop {"
            " background: qlineargradient(x1:0, y1:0, x2:1, y2:1,"
            " stop:0 #0f172a, stop:0.48 #111827, stop:1 #042f2e);"
            " border: none; }"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(32, 32, 32, 32)
        lay.setSpacing(10)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._cover_widget = AlbumCoverWidget(self)

        self._icon = QLabel("♪", self)
        self._icon.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._icon.setStyleSheet("color: rgba(56, 189, 248, 0.72); font-size: 86px; font-weight: 700; background: transparent;")

        self._title = QLabel("音乐模式", self)
        self._title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._title.setWordWrap(True)
        self._title.setStyleSheet("color: #f8fafc; font-size: 24px; font-weight: 700; background: transparent;")

        self._artist = QLabel("", self)
        self._artist.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._artist.setWordWrap(True)
        self._artist.setStyleSheet("color: #7dd3fc; font-size: 15px; background: transparent;")
        self._artist.hide()

        self._hint = QLabel("歌词会以可交互字幕显示 · 可按 A / S / D 切换歌词句，或点击「🎵 歌词」联网下载同步歌词", self)
        self._hint.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint.setWordWrap(True)
        self._hint.setStyleSheet("color: #94a3b8; font-size: 12px; background: transparent;")

        for lbl in (self._icon, self._title, self._artist, self._hint):
            lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)

        self._btn_download_cover = QPushButton("⬇ 下载专辑封面", self)
        self._btn_download_cover.setCursor(Qt.CursorShape.PointingHandCursor)
        self._btn_download_cover.setToolTip("从网易云音乐 / iTunes 搜索专辑封面并保存到歌曲目录")
        self._btn_download_cover.setStyleSheet(
            "QPushButton {"
            " background-color: rgba(56, 189, 248, 0.14);"
            " border: 1px solid rgba(56, 189, 248, 0.48);"
            " border-radius: 8px; color: #bae6fd; font-size: 12.5px; padding: 6px 16px; }"
            "QPushButton:hover { background-color: rgba(56, 189, 248, 0.26); color: #ffffff; }"
            "QPushButton:pressed { background-color: rgba(14, 165, 233, 0.36); }"
            "QPushButton:disabled { color: #94a3b8; border-color: rgba(148, 163, 184, 0.35);"
            " background-color: rgba(148, 163, 184, 0.10); }"
        )
        self._btn_download_cover.clicked.connect(self.cover_download_requested.emit)

        lay.addWidget(self._cover_widget, 0, Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(self._icon)
        lay.addWidget(self._title)
        lay.addWidget(self._artist)
        lay.addSpacing(8)
        lay.addWidget(self._hint)
        lay.addSpacing(4)
        lay.addWidget(self._btn_download_cover, 0, Qt.AlignmentFlag.AlignCenter)

    def set_track(self, title: str, artist: str = "") -> None:
        self._title.setText(title or "音乐模式")
        self._artist.setText(artist or "")
        self._artist.setVisible(bool(artist))

    def set_cover_image(self, image: QImage | None) -> None:
        has_cover = image is not None and not image.isNull()
        self._cover_widget.set_image(image if has_cover else None)
        self._icon.setVisible(not has_cover)
        self._btn_download_cover.setVisible(not has_cover)
        if not has_cover:
            self.set_downloading(False)
        else:
            self._update_cover_size()

    def set_downloading(self, downloading: bool) -> None:
        self._btn_download_cover.setEnabled(not downloading)
        self._btn_download_cover.setText("正在搜索专辑封面..." if downloading else "⬇ 下载专辑封面")

    def has_cover(self) -> bool:
        return self._cover_widget.has_image()

    def _update_cover_size(self) -> None:
        if not self._cover_widget.has_image():
            return
        w = max(1, self.width())
        h = max(1, self.height())
        if w <= 80 or h <= 80:
            target = 280
        else:
            target = int(min(360, max(120, min(h * 0.42, w * 0.5))))
        self._cover_widget.setFixedSize(target, target)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_cover_size()


class VideoStage(QWidget):
    """Container holding MpvVideoWidget/MusicBackdrop and the floating SubtitleOverlay."""

    resized = Signal()
    clicked = Signal(QPoint)
    double_clicked = Signal(QPoint)
    cover_download_requested = Signal()

    def __init__(self, video_widget: MpvVideoWidget, overlay: SubtitleOverlay, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMouseTracking(True)
        self.video_widget = video_widget
        self.overlay = overlay
        self._audio_only = False
        self._left_press_pos: QPoint | None = None
        self._ignore_next_release = False
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(video_widget)
        self._music_backdrop = MusicBackdrop(self)
        self._music_backdrop.hide()
        self._music_backdrop.cover_download_requested.connect(self.cover_download_requested.emit)
        lay.addWidget(self._music_backdrop)
        overlay.setParent(self)
        overlay.raise_()

        self._empty_banner = QLabel(
            "拖入本地视频 / 音乐文件（MP4 / MKV / MP3 / FLAC 等）开始播放\n"
            "也可直接拖入 .srt / .ass / .vtt 字幕或 .lrc 歌词，或使用菜单「字幕 → 搜索下载字幕 / 歌词」",
            self,
        )
        self._empty_banner.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_banner.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._empty_banner.setStyleSheet(
            "background: rgba(15, 23, 42, 0.72); color: #cbd5e1; font-size: 14px; "
            "border: 1px dashed rgba(56, 189, 248, 0.45); border-radius: 14px; padding: 26px 34px;"
        )
        self._empty_banner.adjustSize()

    def set_has_video(self, has_video: bool) -> None:
        self.set_has_media(has_video)

    def set_has_media(self, has_media: bool) -> None:
        self._empty_banner.setVisible(not has_media)
        self._center_empty_banner()

    def set_media_mode(self, audio_only: bool, title: str = "", artist: str = "") -> None:
        """Switch the stage between libmpv video rendering and the music backdrop."""
        self._audio_only = bool(audio_only)
        self._music_backdrop.set_track(title, artist)
        self._music_backdrop.setVisible(self._audio_only)
        self.video_widget.setVisible(not self._audio_only)
        if not self._audio_only:
            self.video_widget.update()
        self.overlay.reposition()

    def set_track_info(self, title: str, artist: str = "") -> None:
        self._music_backdrop.set_track(title, artist)

    def set_cover_image(self, image: QImage | None) -> None:
        self._music_backdrop.set_cover_image(image)

    def set_cover_downloading(self, downloading: bool) -> None:
        self._music_backdrop.set_downloading(downloading)

    def has_cover(self) -> bool:
        return self._music_backdrop.has_cover()

    def is_audio_mode(self) -> bool:
        return self._audio_only

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._center_empty_banner()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._center_empty_banner()
        self.overlay.reposition()
        self.resized.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._ignore_next_release = False
            self._left_press_pos = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            if self._ignore_next_release:
                self._ignore_next_release = False
                self._left_press_pos = None
                event.accept()
                return
            press_pos = self._left_press_pos
            self._left_press_pos = None
            if press_pos is not None:
                release_pos = event.position().toPoint()
                if (
                    self.rect().contains(release_pos)
                    and (release_pos - press_pos).manhattanLength() <= QApplication.startDragDistance()
                ):
                    self.clicked.emit(release_pos)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._ignore_next_release = True
            self._left_press_pos = None
            self.double_clicked.emit(event.position().toPoint())
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def _center_empty_banner(self) -> None:
        if not self._empty_banner.isVisible():
            return
        self._empty_banner.adjustSize()
        w = min(self.width() - 40, self._empty_banner.sizeHint().width())
        h = self._empty_banner.sizeHint().height()
        self._empty_banner.resize(max(200, w), h)
        self._empty_banner.move((self.width() - self._empty_banner.width()) // 2, (self.height() - h) // 2)


class MainWindow(QMainWindow):
    """Main Language Reactor local player window."""

    _dict_lookup_done = Signal(int, str, str, object)  # seq, word, display_word, WordEntry|None
    _line_tx_batch_done = Signal(list, dict)  # en_texts, {en_text: cn_text}
    _embedded_scan_done = Signal(str, list)  # video_path, list[SubtitleTrack]
    _cover_art_ready = Signal(str, object)  # media_path, QImage|None
    _cover_download_finished = Signal(str, object)  # media_path, result dict

    def __init__(self, initial_video: str = "") -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        app_icon = load_app_icon()
        if not app_icon.isNull():
            self.setWindowIcon(app_icon)
            inst = QApplication.instance()
            if inst is not None and inst.windowIcon().isNull():
                inst.setWindowIcon(app_icon)
        self.resize(1320, 780)
        self.setAcceptDrops(True)

        self.store = LocalStore()
        self.settings: AppSettings = self.store.load_settings()
        self._playback_history: dict[str, VideoPlaybackState] = self.store.load_playback_history()
        self.vocab_list: list[dict] = self.store.load_vocab()
        self.saved_words: set[str] = {str(v.get("word", "")).lower() for v in self.vocab_list if v.get("word")}

        self.dict_service = DictionaryService(self.store)
        self.speaker = PronunciationPlayer(self.store.data_dir, self)

        # Playback & subtitle state
        self._video_path = ""
        self._is_audio_only = False
        self._cover_download_inflight = ""
        self._video_duration_ms = 0
        self._video_pos_ms = 0
        self._pending_resume_pos_ms = 0
        self._pending_restore_track_id = ""
        self._pending_audio_restore_id = ""
        self._audio_tracks: list[dict] = []
        self._audio_action_group: QActionGroup | None = None
        self._last_state_save_ts = 0.0
        self._suppress_state_save = False
        self._tracks: list[SubtitleTrack] = []
        self._current_track_idx = -1
        self._orig_cues: list[SubtitleCue] = []
        self._cues: list[SubtitleCue] = []
        self._start_times: list[int] = []
        self._active_cue_idx = -1
        self._mpv_sub_fallback = ""
        self._subtitle_lang = "en"
        self._line_translations: dict[str, str] = {}
        self._pending_line_tx: set[str] = set()
        self._line_tx_attempt: dict[str, float] = {}

        # Tooltip & auto-pause state
        self._tooltip_visible = False
        self._tooltip_pinned = False
        self._paused_by_hover = False
        self._paused_by_click = False
        self._tooltip_dismissed_on_press = False
        self._tooltip_dismissed_was_auto_paused = False
        self._last_stage_click_ts = 0.0
        self._last_stage_click_pos = QPoint()
        self._last_stage_click_prev_paused: bool | None = None
        self._lookup_seq = 0
        self._tooltip_anchor_rect = QRect()
        self._hover_word_args: tuple[str, str, str, QRect] | None = None
        self._is_closing = False
        self._slider_dragging = False
        self._is_fullscreen = False
        # Seek-bar hover timestamp hint (pure UI, no media decoding).
        self._seek_hint_pos = QPoint()
        self._was_maximized_before_fs = False
        self._fs_sidebar_visible = False
        self._fs_cursor_hidden = False
        self._last_fs_mouse_global_pos: QPoint | None = None
        self._fs_pre_win32_style: int | None = None
        self._fs_pre_normal_geom: QRect | None = None
        self._sub_dialog: SubtitleStudioDialog | None = None
        self._settings_dialog: SettingsVocabDialog | None = None

        self._hover_intent_timer = QTimer(self)
        self._hover_intent_timer.setSingleShot(True)
        self._hover_intent_timer.timeout.connect(self._fire_hover_lookup)

        self._hide_tooltip_timer = QTimer(self)
        self._hide_tooltip_timer.setSingleShot(True)
        self._hide_tooltip_timer.timeout.connect(self._on_hide_timer_timeout)

        self._fs_ctrl_hide_timer = QTimer(self)
        self._fs_ctrl_hide_timer.setSingleShot(True)
        self._fs_ctrl_hide_timer.timeout.connect(self._on_fs_ctrl_hide_timeout)

        self._fs_cursor_hide_timer = QTimer(self)
        self._fs_cursor_hide_timer.setSingleShot(True)
        self._fs_cursor_hide_timer.timeout.connect(self._on_fs_cursor_hide_timeout)

        self._fs_top_hide_timer = QTimer(self)
        self._fs_top_hide_timer.setSingleShot(True)
        self._fs_top_hide_timer.timeout.connect(self._on_fs_top_hide_timeout)

        self._fs_clock_timer = QTimer(self)
        self._fs_clock_timer.setInterval(1000)
        self._fs_clock_timer.timeout.connect(self._update_fs_clock)

        self._build_ui()
        self._build_menu()
        self._connect_signals()
        self._apply_settings()

        self._startup_video_timer = QTimer(self)
        self._startup_video_timer.setSingleShot(True)

        QApplication.instance().installEventFilter(self)

        startup_video = self._find_startup_video(initial_video)
        if startup_video:
            self._startup_video_timer.timeout.connect(lambda p=startup_video: self._open_startup_video(p))
            self._startup_video_timer.start(120)

    def _find_startup_video(self, initial_video: str) -> str:
        if initial_video and Path(initial_video).is_file():
            return initial_video
        for recent_path in self.settings.recent_files:
            if Path(recent_path).is_file():
                return recent_path
        if self._playback_history:
            ordered = sorted(self._playback_history.values(), key=lambda s: s.updated_at, reverse=True)
            for st in ordered:
                if st.video_path and Path(st.video_path).is_file():
                    return st.video_path
        return ""

    def _open_startup_video(self, path: str) -> None:
        if not self._is_closing and not self._video_path and Path(path).is_file():
            self.open_video_file(path)

    # -------------------- Music / Media Info --------------------
    @staticmethod
    def _split_media_stem(stem: str) -> tuple[str, str]:
        """Best-effort ``(title, artist)`` split for filenames like ``Artist - Title``."""
        clean = re.sub(r"^\s*\d{1,3}[\s._-]+", "", str(stem or "")).replace("_", " ").strip()
        if " - " in clean:
            artist, title = clean.split(" - ", 1)
            if artist.strip() and title.strip():
                return title.strip(), artist.strip()
        return clean or str(stem or ""), ""

    def _resolve_music_info(
        self,
        path: str | Path,
        mpv_tags: dict[str, str] | None = None,
    ) -> tuple[str, str, str]:
        """Resolve ``(title, artist, album)`` from embedded tags, LRC tags, mpv, or filename."""
        p = Path(path)
        embedded = read_audio_tags(p)
        lrc_meta: dict[str, str] = {}
        lrc_path = p.with_suffix(".lrc")
        if lrc_path.is_file():
            lrc_meta = load_lrc_metadata(lrc_path)
        stem_title, stem_artist = self._split_media_stem(p.stem)

        title = embedded.get("title") or lrc_meta.get("ti") or lrc_meta.get("title") or ""
        artist = embedded.get("artist") or lrc_meta.get("ar") or lrc_meta.get("artist") or ""
        album = embedded.get("album") or lrc_meta.get("al") or lrc_meta.get("album") or ""

        # libmpv/FFmpeg may mis-decode legacy-codepage WAV INFO tags as Big5/Latin-1.
        # For WAV files our own RIFF parser (or filename fallback) is authoritative.
        is_wav = p.suffix.lower() in (".wav", ".wave")
        if not is_wav and isinstance(mpv_tags, dict):
            title = title or str(mpv_tags.get("title") or "").strip()
            artist = artist or str(
                mpv_tags.get("artist") or mpv_tags.get("album_artist") or ""
            ).strip()
            album = album or str(mpv_tags.get("album") or "").strip()
        return title or stem_title, artist or stem_artist, album

    def _current_media_tags(self) -> dict[str, str]:
        """Merged metadata used to pre-fill lyric search (embedded tags + sidecar LRC tags)."""
        if not self._video_path:
            return {}
        mpv_tags: dict[str, str] = {}
        try:
            mpv_tags = self._video_widget.get_metadata()
        except Exception:
            pass
        title, artist, album = self._resolve_music_info(self._video_path, mpv_tags)
        tags: dict[str, str] = {}
        if title:
            tags["title"] = title
        if artist:
            tags["artist"] = artist
        if album:
            tags["album"] = album
        return tags

    def _update_music_stage_info(self, path: str | Path) -> None:
        if not self._is_audio_only:
            return
        mpv_tags: dict[str, str] = {}
        try:
            mpv_tags = self._video_widget.get_metadata()
        except Exception:
            pass
        title, artist, _album = self._resolve_music_info(path, mpv_tags)
        self._stage.set_track_info(title, artist)

    def _start_cover_art_load(self, path: str, album: str = "") -> None:
        """Extract embedded/sidecar album art in the background so opening music stays instant."""
        if not album:
            try:
                album = self._resolve_music_info(path, None)[2]
            except Exception:
                album = ""

        def _worker() -> None:
            image = None
            try:
                image = extract_album_art(path, album=album)
            except Exception:
                image = None
            self._cover_art_ready.emit(path, image)

        threading.Thread(target=_worker, name="cover-art", daemon=True).start()

    def _on_cover_art_ready(self, path: str, image: object) -> None:
        if not self._is_audio_only or not self._video_path:
            return
        if normalize_video_key(path) != normalize_video_key(self._video_path):
            return
        has_cover = isinstance(image, QImage) and not image.isNull()
        if not has_cover and (self._stage.has_cover() or self._cover_download_inflight == path):
            return
        self._stage.set_cover_image(image if has_cover else None)
        self._act_download_cover.setEnabled(self._is_audio_only and not has_cover)

    def _download_album_cover(self) -> None:
        if not self._is_audio_only or not self._video_path:
            return
        path = self._video_path
        if self._cover_download_inflight == path:
            return
        mpv_tags: dict[str, str] = {}
        try:
            mpv_tags = self._video_widget.get_metadata()
        except Exception:
            pass
        title, artist, album = self._resolve_music_info(path, mpv_tags)
        if not title and not artist:
            QMessageBox.information(self, "下载专辑封面", "无法识别当前歌曲名称，无法搜索专辑封面。")
            return

        self._cover_download_inflight = path
        self._stage.set_cover_downloading(True)

        def _worker() -> None:
            try:
                result = download_album_cover(
                    title,
                    artist,
                    album,
                    dest_dir=Path(path).parent,
                    preferred_stem=Path(path).stem,
                )
                self._cover_download_finished.emit(
                    path,
                    {"ok": True, "path": str(result.path), "source": result.source},
                )
            except Exception as exc:
                self._cover_download_finished.emit(path, {"ok": False, "error": str(exc)})

        threading.Thread(target=_worker, name="cover-download", daemon=True).start()

    def _on_cover_download_finished(self, path: str, info: object) -> None:
        if not self._is_audio_only or not self._video_path:
            return
        if normalize_video_key(path) != normalize_video_key(self._video_path):
            return
        self._cover_download_inflight = ""
        self._stage.set_cover_downloading(False)
        payload = info if isinstance(info, dict) else {}
        if not payload.get("ok"):
            QMessageBox.warning(
                self,
                "下载专辑封面失败",
                str(payload.get("error") or "未找到匹配的专辑封面"),
            )
            return
        cover_path = str(payload.get("path") or "")
        image = QImage(cover_path) if cover_path else QImage()
        if image.isNull():
            QMessageBox.warning(self, "下载专辑封面失败", "下载的封面图片无法读取。")
            return
        self._stage.set_cover_image(image)
        self._act_download_cover.setEnabled(False)

    # -------------------- UI Construction --------------------
    def _build_ui(self) -> None:
        central = QWidget()
        central.setMouseTracking(True)
        self.setCentralWidget(central)
        self._main_lay = QVBoxLayout(central)
        self._main_lay.setContentsMargins(0, 0, 0, 0)
        self._main_lay.setSpacing(0)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setMouseTracking(True)
        self._splitter.setHandleWidth(2)

        self._video_widget = MpvVideoWidget()
        self._overlay = SubtitleOverlay()
        self._stage = VideoStage(self._video_widget, self._overlay)
        self._stage.setMinimumWidth(480)

        self._sidebar = TranscriptSidebar()
        self._sidebar.setMouseTracking(True)

        self._splitter.addWidget(self._stage)
        self._splitter.addWidget(self._sidebar)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setSizes([940, 380])
        self._main_lay.addWidget(self._splitter, 1)

        # Control bar
        self._ctrl_bar = QFrame()
        self._ctrl_bar.setMouseTracking(True)
        self._ctrl_bar.setStyleSheet(
            "QFrame { background-color: #101522; border-top: 1px solid rgba(148, 163, 184, 0.18); }"
            "QPushButton { padding: 5px 8px; }"
        )
        self._ctrl_lay = QVBoxLayout(self._ctrl_bar)
        self._ctrl_lay.setContentsMargins(12, 6, 12, 8)
        self._ctrl_lay.setSpacing(6)

        # Seek row
        seek_row = QHBoxLayout()
        seek_row.setContentsMargins(0, 0, 0, 0)
        seek_row.setSpacing(10)
        self._time_lbl = QLabel("00:00 / 00:00")
        self._time_lbl.setStyleSheet("font-family: Consolas; font-size: 12px; color: #cbd5e1;")
        self._seek_slider = SeekSlider(Qt.Orientation.Horizontal)
        self._seek_slider.setRange(0, 0)
        seek_row.addWidget(self._seek_slider, 1)
        seek_row.addWidget(self._time_lbl)
        self._ctrl_lay.addLayout(seek_row)

        # Floating timestamp bubble shown while hovering the seek bar.
        self._seek_hint = SeekTimeHint(self)

        # Buttons row
        self._btn_row_widget = QWidget()
        self._btn_row_widget.setMouseTracking(True)
        btn_row = QHBoxLayout(self._btn_row_widget)
        btn_row.setContentsMargins(0, 0, 0, 0)
        btn_row.setSpacing(2)
        # Slightly denser buttons keep the growing toolbar within the default 1320px window.
        self._btn_row_widget.setStyleSheet("QPushButton { padding: 5px 5px; }")

        self._btn_play = QPushButton("▶ 播放")
        self._btn_play.setObjectName("primaryBtn")
        self._btn_prev_cue = QPushButton("⏮ 上一句 (A)")
        self._btn_rep_cue = QPushButton("↺ 重播 (S)")
        self._btn_next_cue = QPushButton("下一句 (D) ⏭")
        self._btn_prev_video = QPushButton("⏮ 上一视频")
        self._btn_prev_video.setToolTip("播放文件夹中的上一个视频（第一个再往前回到最后一个）")
        self._btn_prev_video.setEnabled(False)
        self._btn_next_video = QPushButton("⏭ 下一视频")
        self._btn_next_video.setToolTip("播放文件夹中的下一个视频（最后一个播完后回到第一个，播放结束会自动继续）")
        self._btn_next_video.setEnabled(False)

        btn_row.addWidget(self._btn_play)
        btn_row.addWidget(self._btn_prev_cue)
        btn_row.addWidget(self._btn_rep_cue)
        btn_row.addWidget(self._btn_next_cue)
        btn_row.addWidget(self._btn_prev_video)
        btn_row.addWidget(self._btn_next_video)

        btn_row.addSpacing(8)
        self._speed_combo = QComboBox()
        for spd in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            self._speed_combo.addItem(f"{spd:g}x", spd)
        self._speed_combo.setCurrentIndex(2)
        btn_row.addWidget(QLabel("倍速"))
        btn_row.addWidget(self._speed_combo)

        btn_row.addSpacing(8)
        btn_row.addWidget(QLabel("🔊"))
        self._vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._vol_slider.setRange(0, 130)
        self._vol_slider.setFixedWidth(70)
        self._vol_slider.setValue(self.settings.volume)
        self._vol_slider.setToolTip("音量（↑ / ↓ 微调）")
        btn_row.addWidget(self._vol_slider)

        btn_row.addSpacing(4)
        self._btn_brightness = QPushButton("☀")
        self._btn_brightness.setFixedWidth(34)
        self._btn_brightness.setToolTip("画面亮度（Shift+↑ / Shift+↓ 微调）")
        btn_row.addWidget(self._btn_brightness)

        self._brightness_popup = BrightnessPopup(self)
        self._brightness_slider = self._brightness_popup.slider
        self._brightness_popup.set_value(self.settings.brightness)
        self._btn_brightness.clicked.connect(self._toggle_brightness_popup)
        self._update_brightness_tooltip()

        btn_row.addSpacing(8)
        self._btn_audio = QPushButton("音轨 ▾")
        self._btn_audio.setToolTip("切换音轨（多音轨视频可切换配音 / 语言）")
        self._btn_audio.setEnabled(False)
        btn_row.addWidget(self._btn_audio)

        btn_row.addStretch(1)

        self._btn_open = QPushButton("📂 打开")
        self._btn_open.setToolTip("打开本地视频或音乐文件 (Ctrl+O)")
        self._btn_sub_search = QPushButton("🔍 字幕")
        self._btn_sub_search.setToolTip("搜索并下载在线字幕 (Ctrl+F)")
        self._btn_lyrics = QPushButton("🎵 歌词")
        self._btn_lyrics.setToolTip("搜索并下载同步歌词，直接作为字幕加载 (Ctrl+Shift+L)")
        self._btn_sub_cal = QPushButton("⏱ 校准")
        self._btn_sub_cal.setToolTip("字幕 / 歌词时间轴校准 (Ctrl+K)")
        self._btn_lr_toggle = QPushButton("LR 字幕: 开")
        self._btn_sidebar = QPushButton("◫ 侧边栏: 开")
        self._btn_sidebar.setToolTip("打开 / 关闭右侧字幕侧边栏 (快捷键: T)")
        self._btn_vocab = QPushButton("★ 生词本")
        self._btn_settings = QPushButton("⚙ 设置")
        self._btn_fs = QPushButton("⛶ 全屏")

        for b in (
            self._btn_open,
            self._btn_sub_search,
            self._btn_lyrics,
            self._btn_sub_cal,
            self._btn_lr_toggle,
            self._btn_sidebar,
            self._btn_vocab,
            self._btn_settings,
            self._btn_fs,
        ):
            btn_row.addWidget(b)

        self._ctrl_lay.addWidget(self._btn_row_widget)
        self._main_lay.addWidget(self._ctrl_bar)

        # Floating dictionary tooltip mounted on MainWindow so it never clips between stage and sidebar
        self._tooltip = DictionaryTooltip(self)
        self.setMouseTracking(True)
        self._build_fullscreen_top_bar()
        enable_mouse_tracking(central)

    def _build_fullscreen_top_bar(self) -> None:
        """Floating title-bar style strip shown at the top edge while in fullscreen."""
        central = self.centralWidget()
        if central is None:
            return
        bar = QFrame(central)
        bar.setObjectName("fsTopBar")
        bar.setFixedHeight(FULLSCREEN_TOP_BAR_HEIGHT)
        self._fs_top_bar = bar
        bar.setStyleSheet(
            "QFrame#fsTopBar { background-color: rgba(16, 21, 34, 0.9); "
            "border-bottom: 1px solid rgba(148, 163, 184, 0.24); }"
            "QLabel#fsTopTitle { color: #e2e8f0; font-size: 13px; font-weight: 600; background: transparent; }"
            "QLabel#fsTopClock { color: #cbd5e1; font-size: 13px; font-weight: 500; background: transparent; }"
            "QPushButton#fsTopWinBtn { background: transparent; border: none; border-radius: 0; "
            "color: #e2e8f0; font-size: 13px; padding: 0; }"
            "QPushButton#fsTopWinBtn:hover { background-color: rgba(148, 163, 184, 0.24); color: #ffffff; }"
            "QPushButton#fsTopWinBtn:pressed { background-color: rgba(148, 163, 184, 0.36); }"
            "QPushButton#fsTopCloseBtn { background: transparent; border: none; border-radius: 0; "
            "color: #e2e8f0; font-size: 15px; padding: 0; }"
            "QPushButton#fsTopCloseBtn:hover { background-color: #d13438; color: #ffffff; }"
            "QPushButton#fsTopCloseBtn:pressed { background-color: #a4262c; color: #ffffff; }"
        )
        lay = QHBoxLayout(bar)
        lay.setContentsMargins(14, 0, 0, 0)
        lay.setSpacing(0)

        self._fs_top_title = QLabel(APP_NAME, bar)
        self._fs_top_title.setObjectName("fsTopTitle")
        self._fs_top_title.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lay.addWidget(self._fs_top_title, 1)

        self._fs_top_clock = QLabel("--:--", bar)
        self._fs_top_clock.setObjectName("fsTopClock")
        self._fs_top_clock.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self._fs_top_clock.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._fs_top_clock.setToolTip("当前时间")
        lay.addWidget(self._fs_top_clock)
        lay.addSpacing(12)

        self._fs_top_minimize = self._make_fs_top_button("—", "最小化")
        self._fs_top_minimize.clicked.connect(self._minimize_from_fullscreen)
        lay.addWidget(self._fs_top_minimize)

        self._fs_top_restore = self._make_fs_top_button("⧉", "退出全屏 (Esc)")
        self._fs_top_restore.clicked.connect(self.toggle_fullscreen)
        lay.addWidget(self._fs_top_restore)

        self._fs_top_close = self._make_fs_top_button("✕", "关闭应用 (Alt+F4)", is_close=True)
        self._fs_top_close.clicked.connect(self.close)
        lay.addWidget(self._fs_top_close)

        bar.hide()

    def _make_fs_top_button(self, text: str, tooltip: str, is_close: bool = False) -> QPushButton:
        btn = QPushButton(text, self._fs_top_bar)
        btn.setObjectName("fsTopCloseBtn" if is_close else "fsTopWinBtn")
        btn.setFixedSize(48 if is_close else 46, FULLSCREEN_TOP_BAR_HEIGHT)
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        btn.setToolTip(tooltip)
        return btn

    def _update_fs_clock(self) -> None:
        """Keep the fullscreen top-bar clock in sync with the current wall-clock time."""
        text = time.strftime("%H:%M")
        if self._fs_top_clock.text() != text:
            self._fs_top_clock.setText(text)

    def _minimize_from_fullscreen(self) -> None:
        self._fs_top_hide_timer.stop()
        self._fs_top_bar.hide()
        self._fs_cursor_hide_timer.stop()
        self._set_fullscreen_cursor_hidden(False)
        self.showMinimized()

    def _build_menu(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("文件(&F)")
        act_open = QAction("打开视频 / 音乐文件...", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._browse_open_video)
        file_menu.addAction(act_open)

        self._recent_menu = file_menu.addMenu("最近播放")
        self._rebuild_recent_menu()

        act_load_sub = QAction("加载本地字幕 / 歌词文件...", self)
        act_load_sub.setShortcut("Ctrl+L")
        act_load_sub.triggered.connect(self._browse_open_subtitle)
        file_menu.addAction(act_load_sub)
        file_menu.addSeparator()
        act_default_player = QAction("设为默认播放器（文件关联）...", self)
        act_default_player.setToolTip("注册为视频 / 音乐文件的打开方式与右键菜单项，并打开 Windows 默认应用设置")
        act_default_player.triggered.connect(self._set_default_player)
        file_menu.addAction(act_default_player)
        act_pin = QAction("固定到任务栏...", self)
        act_pin.setToolTip("注册带完整启动参数的任务栏快捷方式，避免固定成无参数的 pythonw.exe")
        act_pin.triggered.connect(self._pin_to_taskbar)
        file_menu.addAction(act_pin)
        file_menu.addSeparator()
        act_exit = QAction("退出", self)
        act_exit.triggered.connect(self.close)
        file_menu.addAction(act_exit)

        sub_menu = mb.addMenu("字幕(&S)")
        act_sub_search = QAction("搜索并下载在线字幕...", self)
        act_sub_search.setShortcut("Ctrl+F")
        act_sub_search.triggered.connect(lambda: self.open_subtitle_studio(0))
        sub_menu.addAction(act_sub_search)

        act_sub_tracks = QAction("本地与内嵌字幕轨道...", self)
        act_sub_tracks.triggered.connect(lambda: self.open_subtitle_studio(1))
        sub_menu.addAction(act_sub_tracks)

        act_sub_cal = QAction("时间轴校准工具...", self)
        act_sub_cal.setShortcut("Ctrl+K")
        act_sub_cal.triggered.connect(lambda: self.open_subtitle_studio(2))
        sub_menu.addAction(act_sub_cal)

        act_sub_generate = QAction("🎙 生成字幕（Whisper：英语 / 日语）...", self)
        act_sub_generate.setShortcut("Ctrl+G")
        act_sub_generate.setToolTip("从视频音轨本地识别并生成英语或日语字幕（无需上传视频）")
        act_sub_generate.triggered.connect(lambda: self.open_subtitle_studio(3))
        sub_menu.addAction(act_sub_generate)

        act_sub_lyrics = QAction("🎵 搜索并下载歌词（LRC）...", self)
        act_sub_lyrics.setShortcut("Ctrl+Shift+L")
        act_sub_lyrics.setToolTip("搜索同步歌词（网易云音乐 / LRCLIB），下载 .lrc 并直接作为字幕加载")
        act_sub_lyrics.triggered.connect(lambda: self.open_subtitle_studio(4))
        sub_menu.addAction(act_sub_lyrics)

        play_menu = mb.addMenu("播放(&P)")
        act_fix_audio = QAction("重新连接音频输出", self)
        act_fix_audio.setShortcut("Ctrl+Alt+A")
        act_fix_audio.setToolTip("暂停很久后恢复播放没有声音时，重新初始化音频输出")
        act_fix_audio.triggered.connect(lambda _checked=False: self._video_widget.restart_audio_output())
        play_menu.addAction(act_fix_audio)

        act_reset_brightness = QAction("恢复默认画面亮度 (0)", self)
        act_reset_brightness.setToolTip("将画面亮度重置为 0，等同亮度面板中的「复位」")
        act_reset_brightness.triggered.connect(lambda _checked=False: self._brightness_slider.setValue(0))
        play_menu.addAction(act_reset_brightness)

        self._act_download_cover = QAction("下载当前歌曲专辑封面...", self)
        self._act_download_cover.setToolTip("从网易云音乐 / iTunes 搜索专辑封面并保存到歌曲目录")
        self._act_download_cover.setEnabled(False)
        self._act_download_cover.triggered.connect(self._download_album_cover)
        play_menu.addAction(self._act_download_cover)

        play_menu.addSeparator()
        self._audio_menu = play_menu.addMenu("音轨")
        self._audio_menu.setToolTipsVisible(True)
        self._rebuild_audio_menu(None)

        learn_menu = mb.addMenu("学习(&L)")
        act_vocab = QAction("生词本与导出 CSV...", self)
        act_vocab.setShortcut("Ctrl+B")
        act_vocab.triggered.connect(lambda: self.open_settings_dialog(1))
        learn_menu.addAction(act_vocab)

        act_settings = QAction("设置与快捷键...", self)
        act_settings.setShortcut("Ctrl+,")
        act_settings.triggered.connect(lambda: self.open_settings_dialog(0))
        learn_menu.addAction(act_settings)

    def _rebuild_recent_menu(self) -> None:
        self._recent_menu.clear()
        if not self.settings.recent_files:
            empty = self._recent_menu.addAction("（暂无记录）")
            empty.setEnabled(False)
            return
        for path in self.settings.recent_files:
            act = self._recent_menu.addAction(Path(path).name)
            act.setToolTip(path)
            act.triggered.connect(lambda _chk=False, p=path: self.open_video_file(p))

    def _set_default_player(self) -> None:
        """Register file associations and guide the user through Windows' default-app UI."""
        if sys.platform != "win32":
            QMessageBox.information(self, "设为默认播放器", "该功能仅支持 Windows。")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            state = file_association.ensure_file_associations(force=True)
        finally:
            QApplication.restoreOverrideCursor()

        if state not in (file_association.STATE_OK, file_association.STATE_REGISTERED):
            QMessageBox.warning(
                self,
                "设为默认播放器",
                "注册文件关联失败（可能被安全策略拦截）。\n\n"
                "可在项目目录手动执行：\n"
                ".venv\\Scripts\\python.exe -m local_language_reactor.file_association --force",
            )
            return

        statuses = file_association.default_status()
        default_count = sum(1 for ok in statuses.values() if ok)
        total = len(statuses)
        exts_text = " ".join(statuses.keys())
        box = QMessageBox(self)
        box.setWindowTitle("设为默认播放器")
        box.setIcon(QMessageBox.Icon.Information)
        box.setText("已注册为媒体播放器（右键菜单与「打开方式」均已可用）。")
        if default_count == total:
            informative = (
                f"当前 {total} 个视频 / 音频格式均已由 Local Language Reactor 默认打开。\n"
                "现在可以在文件夹中直接双击视频或音乐文件播放。"
            )
        else:
            informative = (
                f"当前已设为默认：{default_count}/{total} 个视频 / 音频格式。\n\n"
                "受 Windows 11 安全限制，程序不能静默修改默认播放器，需要在系统设置中确认：\n"
                "1. 点击下方「打开默认应用设置」，进入 Local Language Reactor 的默认应用页面；\n"
                "2. 在页面中点击「设为默认」（若没有该按钮，请逐个点击视频 / 音频格式 → 选择 Local Language Reactor → 设为默认）；\n"
                "3. 返回播放器，即可在文件夹中直接双击媒体文件播放。\n\n"
                "也可以不设默认：在文件夹中右键文件 →「打开方式」或「显示更多选项」→「用 Local Language Reactor 打开」。"
            )
        box.setInformativeText(informative)
        box.setDetailedText(f"支持的扩展名：{exts_text}\n注册表 ProgID：{file_association.PROGID}")
        box.setMinimumWidth(560)
        open_btn = None
        if default_count < total:
            open_btn = box.addButton("打开默认应用设置", QMessageBox.ButtonRole.ActionRole)
            if isinstance(open_btn, QPushButton):
                box.setDefaultButton(open_btn)
        box.addButton("知道了", QMessageBox.ButtonRole.AcceptRole)
        box.exec()
        if open_btn is not None and box.clickedButton() is open_btn:
            if not file_association.open_default_apps_settings():
                QMessageBox.warning(
                    self,
                    "设为默认播放器",
                    "无法打开 Windows 默认应用设置，请手动打开：\n"
                    "设置 → 应用 → 默认应用 → Local Language Reactor",
                )

    def _pin_to_taskbar(self) -> None:
        """Make the taskbar pin use our Start Menu shortcut instead of bare pythonw.exe."""
        if sys.platform != "win32":
            QMessageBox.information(self, "固定到任务栏", "该功能仅支持 Windows。")
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            state = taskbar.ensure_taskbar_shortcut(force=True)
        finally:
            QApplication.restoreOverrideCursor()

        if state in (taskbar.STATE_OK, taskbar.STATE_CREATED):
            lnk = taskbar.shortcut_path()
            spec = taskbar.launch_spec()
            box = QMessageBox(self)
            box.setWindowTitle("固定到任务栏")
            box.setIcon(QMessageBox.Icon.Information)
            box.setText("已注册本应用的任务栏快捷方式。")
            box.setInformativeText(
                "接下来：右键任务栏上正在运行的「Local Language Reactor」按钮 →「固定到任务栏」。\n"
                "Windows 会固定本应用（完整启动参数与图标），而不是无参数的 pythonw.exe。\n\n"
                "如果任务栏上还留着之前固定失败的 Python 图标，请先右键它 →「从任务栏取消固定」。\n"
                "若仍固定成 Python：请在开始菜单搜索「Local Language Reactor」，右键 →「固定到任务栏」。"
            )
            box.setDetailedText(f"快捷方式：{lnk}\n启动命令：{spec.target} {spec.arguments}")
            box.setMinimumWidth(520)
            reveal_btn = box.addButton("打开快捷方式位置", QMessageBox.ButtonRole.ActionRole)
            box.addButton("知道了", QMessageBox.ButtonRole.AcceptRole)
            box.exec()
            if box.clickedButton() is reveal_btn:
                taskbar.reveal_shortcut(lnk)
            return

        if state == taskbar.STATE_UNAVAILABLE:
            reason = "找不到安装脚本或当前解释器路径，无法注册快捷方式。"
        else:
            reason = "创建快捷方式失败（可能被安全策略拦截）。"
        QMessageBox.warning(
            self,
            "固定到任务栏",
            f"{reason}\n\n可在项目目录手动执行：\n"
            ".venv\\Scripts\\python.exe -m local_language_reactor.taskbar --force",
        )

    def _connect_signals(self) -> None:
        # Video engine
        self._video_widget.position_changed.connect(self._on_video_position)
        self._video_widget.duration_changed.connect(self._on_video_duration)
        self._video_widget.pause_changed.connect(self._on_video_pause_changed)
        self._video_widget.file_loaded.connect(self._on_video_file_loaded)
        playback_ended = getattr(self._video_widget, "playback_ended", None)
        if playback_ended is not None:
            playback_ended.connect(self._on_video_playback_ended)
        self._video_widget.tracks_changed.connect(self._on_tracks_changed)
        self._video_widget.mpv_sub_text_changed.connect(self._on_mpv_sub_fallback)
        self._stage.clicked.connect(self._on_stage_clicked)
        self._stage.double_clicked.connect(self._on_stage_double_clicked)
        self._stage.cover_download_requested.connect(self._download_album_cover)
        self._cover_art_ready.connect(self._on_cover_art_ready)
        self._cover_download_finished.connect(self._on_cover_download_finished)

        # Control bar
        self._btn_play.clicked.connect(self._toggle_play_pause)
        self._btn_prev_cue.clicked.connect(lambda: self.jump_cue("a"))
        self._btn_rep_cue.clicked.connect(lambda: self.jump_cue("s"))
        self._btn_next_cue.clicked.connect(lambda: self.jump_cue("d"))
        self._btn_prev_video.clicked.connect(self.play_previous_video)
        self._btn_next_video.clicked.connect(self.play_next_video)
        self._speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self._vol_slider.valueChanged.connect(self._on_volume_changed)
        self._brightness_slider.valueChanged.connect(self._on_brightness_changed)
        self._btn_audio.clicked.connect(self._show_audio_menu)
        self._seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self._seek_slider.sliderReleased.connect(self._on_seek_released)
        self._seek_slider.sliderMoved.connect(self._on_seek_moved)
        self._seek_slider.hover_position_changed.connect(self._on_seek_hover)
        self._seek_slider.hover_left.connect(self._on_seek_hover_left)

        self._btn_open.clicked.connect(self._browse_open_video)
        self._btn_sub_search.clicked.connect(lambda: self.open_subtitle_studio(0))
        self._btn_lyrics.clicked.connect(lambda: self.open_subtitle_studio(4))
        self._btn_sub_cal.clicked.connect(lambda: self.open_subtitle_studio(2))
        self._btn_lr_toggle.clicked.connect(lambda: self._toggle_setting("enabled"))
        self._btn_sidebar.clicked.connect(self.toggle_sidebar)
        self._btn_vocab.clicked.connect(lambda: self.open_settings_dialog(1))
        self._btn_settings.clicked.connect(lambda: self.open_settings_dialog(0))
        self._btn_fs.clicked.connect(self.toggle_fullscreen)

        # Overlay
        self._overlay.word_hovered.connect(lambda w, d, c, r, _obj: self._on_word_hovered(w, d, c, r))
        self._overlay.word_left.connect(self._on_word_left)
        self._overlay.word_clicked.connect(lambda w, d, c, r, _obj: self._on_word_clicked(w, d, c, r))
        self._overlay.phrase_drag_started.connect(self._on_phrase_drag_started)
        self._overlay.phrase_selected.connect(self._on_phrase_selected)
        self._overlay.toggle_setting_requested.connect(self._toggle_setting)
        self._overlay.calibrate_requested.connect(lambda: self.open_subtitle_studio(2))
        self._overlay.position_changed.connect(self._on_overlay_position_saved)

        # Sidebar
        self._sidebar.track_selected.connect(self._activate_track_index)
        self._sidebar.load_local_sub_requested.connect(self._browse_open_subtitle)
        self._sidebar.open_sub_studio_requested.connect(self.open_subtitle_studio)
        self._sidebar.cue_seek_requested.connect(self._seek_to_cue_and_play)
        self._sidebar.toggle_setting_requested.connect(self._toggle_setting)
        self._sidebar.quick_shift_requested.connect(self._quick_shift_cues)
        self._sidebar.align_current_requested.connect(self._align_nearest_cue_to_now)
        self._sidebar.word_hovered.connect(self._on_word_hovered)
        self._sidebar.word_hover_left.connect(self._on_word_left)
        self._sidebar.word_clicked.connect(self._on_word_clicked)
        self._sidebar.phrase_selected.connect(self._on_phrase_selected)
        self._sidebar.close_requested.connect(self.toggle_sidebar)

        # Tooltip
        self._tooltip.hovered_changed.connect(self._on_tooltip_hover_changed)
        self._tooltip.pronounce_requested.connect(self._pronounce_text)
        self._tooltip.toggle_save_requested.connect(self._toggle_save_word)
        self._tooltip.close_requested.connect(lambda: self._hide_tooltip(resume=True))

        # Background workers
        self._dict_lookup_done.connect(self._on_dict_lookup_done)
        self._line_tx_batch_done.connect(self._on_line_tx_batch_done)
        self._embedded_scan_done.connect(self._on_embedded_scan_done)

    # -------------------- Video & Subtitle Loading --------------------
    def _browse_open_video(self) -> None:
        media_patterns = " ".join(f"*{ext}" for ext in MEDIA_EXTENSIONS)
        video_patterns = " ".join(f"*{ext}" for ext in VIDEO_EXTENSIONS)
        audio_patterns = " ".join(f"*{ext}" for ext in AUDIO_EXTENSIONS)
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开本地视频 / 音乐文件",
            self.settings.last_open_dir or "",
            f"视频与音乐 ({media_patterns});;视频文件 ({video_patterns});;音乐文件 ({audio_patterns});;所有文件 (*.*)",
        )
        if path:
            self.open_video_file(path)

    def _browse_open_subtitle(self) -> None:
        start_dir = str(Path(self._video_path).parent) if self._video_path else (self.settings.last_open_dir or "")
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开本地字幕 / 歌词文件",
            start_dir,
            "字幕 / 歌词 (*.srt *.ass *.ssa *.vtt *.sub *.lrc);;所有文件 (*.*)",
        )
        if path:
            self.load_external_subtitle(path)
        else:
            # Restore combo selection if user cancelled "<打开本地字幕文件...>"
            self._sidebar.set_tracks(self._tracks, self._current_track_idx)

    def play_previous_video(self) -> None:
        """Play the previous media file in the current folder, wrapping first back to last."""
        if self._is_closing or not self._video_path:
            return
        prev_path = find_previous_media_file(self._video_path)
        if prev_path is None:
            return
        self.open_video_file(prev_path)

    def play_next_video(self) -> None:
        """Play the next media file in the current folder, wrapping last back to first."""
        if self._is_closing or not self._video_path:
            return
        next_path = find_next_media_file(self._video_path)
        if next_path is None:
            return
        self.open_video_file(next_path)

    def _on_video_playback_ended(self, ended_path: str) -> None:
        if self._is_closing or not self._video_path or not ended_path:
            return
        # Ignore stale EOF signals from a file we have already switched away from.
        if normalize_video_key(ended_path) != normalize_video_key(self._video_path):
            return
        self.play_next_video()

    def open_video_file(self, path: str | Path) -> None:
        vp = Path(path)
        if not vp.is_file():
            QMessageBox.warning(self, "文件不存在", f"找不到媒体文件:\n{vp}")
            return

        if self._video_path:
            self._save_current_video_state(force=True)

        resolved = str(vp.resolve())
        audio_only = is_audio_path(resolved)
        self._is_audio_only = audio_only
        self._cover_download_inflight = ""
        saved_state = self._playback_history.get(normalize_video_key(resolved))
        resume_pos_ms = self._compute_resume_position_ms(saved_state)

        self._video_path = resolved
        self._btn_prev_video.setEnabled(True)
        self._btn_next_video.setEnabled(True)
        self.settings.last_open_dir = str(vp.parent)
        recent = [resolved] + [p for p in self.settings.recent_files if p != resolved]
        self.settings.recent_files = recent[:12]
        self.store.save_settings(self.settings)
        self._rebuild_recent_menu()

        title_prefix = "♪ " if audio_only else ""
        self.setWindowTitle(f"{title_prefix}{vp.name} - {APP_NAME}")
        self._stage.set_has_media(True)
        self._stage.set_cover_image(None)
        stage_title, stage_artist, stage_album = self._resolve_music_info(vp, None)
        self._stage.set_media_mode(audio_only, stage_title, stage_artist)
        if audio_only:
            self._brightness_popup.hide()
            self._start_cover_art_load(resolved, stage_album)
        self._btn_brightness.setEnabled(not audio_only)
        self._act_download_cover.setEnabled(audio_only)
        self._hide_tooltip(resume=False)

        # Hide any hover timestamp from the previous video.
        self._seek_hint.hide()

        self._tracks = []
        self._current_track_idx = -1
        self._orig_cues = []
        self._cues = []
        self._start_times = []
        self._active_cue_idx = -1
        self._mpv_sub_fallback = ""
        self._line_translations.clear()
        self._line_tx_attempt.clear()
        self._pending_line_tx.clear()

        self._pending_resume_pos_ms = resume_pos_ms
        self._pending_restore_track_id = ""
        self._audio_tracks = []
        self._pending_audio_restore_id = str(saved_state.audio_track_id if saved_state else "").strip()
        self._sync_audio_track_ui(None)
        self._video_pos_ms = resume_pos_ms
        self._video_duration_ms = saved_state.duration_ms if saved_state else 0
        self._seek_slider.blockSignals(True)
        self._seek_slider.setRange(0, self._video_duration_ms)
        self._seek_slider.setValue(
            min(self._video_pos_ms, self._video_duration_ms) if self._video_duration_ms > 0 else 0
        )
        self._seek_slider.blockSignals(False)
        self._time_lbl.setText(
            f"{format_timestamp(self._video_pos_ms)} / {format_timestamp(self._video_duration_ms)}"
        )

        if audio_only:
            if resume_pos_ms > 0:
                self._video_widget.load_video(resolved, start_ms=resume_pos_ms, audio_only=True)
            else:
                self._video_widget.load_video(resolved, audio_only=True)
        elif resume_pos_ms > 0:
            self._video_widget.load_video(resolved, start_ms=resume_pos_ms)
        else:
            self._video_widget.load_video(resolved)
        self._video_widget.set_volume(self.settings.volume)
        self._video_widget.set_speed(self.settings.playback_speed)
        self._video_widget.set_brightness(self.settings.brightness)

        # Load matching local sidecar subtitles/lyrics immediately and restore previous selection
        self._tracks = discover_local_subtitles(resolved)
        self._suppress_state_save = True
        try:
            self._restore_or_select_track(saved_state)
        finally:
            self._suppress_state_save = False
        if not self._pending_restore_track_id:
            self._save_current_video_state(force=True, position_ms=resume_pos_ms)

        # Scan embedded MKV/WebM text tracks asynchronously (video containers only)
        if not audio_only:
            def _scan_embedded() -> None:
                embedded = extract_mkv_text_subtitles(resolved)
                self._embedded_scan_done.emit(resolved, embedded)

            threading.Thread(target=_scan_embedded, daemon=True).start()

    @staticmethod
    def _compute_resume_position_ms(saved: VideoPlaybackState | None) -> int:
        if saved is None or saved.position_ms <= 0:
            return 0
        dur = saved.duration_ms
        pos = saved.position_ms
        if dur > 0:
            if pos >= dur - 300:
                return 0
            if dur > 15_000 and pos >= dur - 2_000:
                return 0
        return pos

    def _restore_or_select_track(self, saved: VideoPlaybackState | None) -> None:
        self._pending_restore_track_id = ""
        if saved is not None:
            if saved.subtitle_track_id:
                for i, tr in enumerate(self._tracks):
                    if tr.track_id == saved.subtitle_track_id:
                        self._activate_track_index(i)
                        return

            if saved.subtitle_file_path and saved.subtitle_source != "embedded":
                sub_path = Path(saved.subtitle_file_path)
                if sub_path.is_file():
                    if self.load_external_subtitle(
                        sub_path,
                        source=saved.subtitle_source or "external",
                        quiet=True,
                    ):
                        return

        self._select_best_track()
        if saved is not None and saved.subtitle_source == "embedded" and saved.subtitle_track_id:
            self._pending_restore_track_id = saved.subtitle_track_id

    def _on_embedded_scan_done(self, video_path: str, embedded: list[SubtitleTrack]) -> None:
        if video_path != self._video_path:
            return
        if not embedded:
            if self._pending_restore_track_id:
                self._pending_restore_track_id = ""
                self._save_current_video_state(force=True)
            return

        existing_ids = {t.track_id for t in self._tracks}
        for tr in embedded:
            if tr.track_id not in existing_ids:
                self._tracks.append(tr)

        restored = False
        if self._pending_restore_track_id:
            target_id = self._pending_restore_track_id
            self._pending_restore_track_id = ""
            for i, tr in enumerate(self._tracks):
                if tr.track_id == target_id:
                    self._activate_track_index(i)
                    restored = True
                    break

        if not restored:
            if self._current_track_idx < 0:
                self._select_best_track()
            else:
                self._sidebar.set_tracks(self._tracks, self._current_track_idx)
                self._save_current_video_state(force=True)
        if self._sub_dialog and self._sub_dialog.isVisible():
            self._sub_dialog.refresh_state()

    def _track_lang_matches(self, track: SubtitleTrack, wanted: str) -> bool:
        """True when a track's language tag or subtitle text matches 'en'/'ja'."""
        lang = str(track.language or "").strip().lower()
        if wanted == "ja":
            if lang in ("ja", "jpn", "jp", "japanese"):
                return True
            if lang in ("und", "unknown", "", "bilingual"):
                return detect_language_from_cues(track.cues) == "ja"
            return False
        if lang in ("en", "eng", "english", "bilingual"):
            return True
        if lang in ("und", "unknown", ""):
            return detect_language_from_cues(track.cues) != "ja"
        return False

    def _resolve_subtitle_language(self, cues: list[SubtitleCue] | None = None) -> str:
        pref = str(getattr(self.settings, "learning_language", "auto") or "auto").lower()
        if pref in ("en", "ja"):
            return pref
        use_cues = self._cues if cues is None else cues
        return detect_language_from_cues(use_cues)

    def _select_best_track(self) -> None:
        if not self._tracks:
            self._current_track_idx = -1
            empty_hint = (
                "未找到歌词（可点击「🎵 歌词」联网搜索下载 .lrc，或拖入歌词文件）"
                if self._is_audio_only
                else "未找到字幕（可点击「🔍 字幕」或菜单「字幕 → 生成字幕」）"
            )
            self._apply_cue_list([], status_text=empty_hint)
            self._sidebar.set_tracks([], -1)
            return

        pref = str(getattr(self.settings, "learning_language", "auto") or "auto").lower()
        best_idx = 0
        if pref in ("en", "ja"):
            for i, tr in enumerate(self._tracks):
                if self._track_lang_matches(tr, pref):
                    best_idx = i
                    break
        else:
            for i, tr in enumerate(self._tracks):
                lang = str(tr.language or "").strip().lower()
                if lang in ("en", "eng", "ja", "jpn", "jp", "bilingual"):
                    best_idx = i
                    break
        self._activate_track_index(best_idx)

    def _activate_track_index(self, idx: int) -> None:
        if not (0 <= idx < len(self._tracks)):
            return
        self._pending_restore_track_id = ""
        self._current_track_idx = idx
        tr = self._tracks[idx]
        self._orig_cues = clone_cues(tr.cues)
        self._apply_cue_list(clone_cues(tr.cues), status_text=f"已加载 {len(tr.cues)} 句 · {tr.title}")
        self._sidebar.set_tracks(self._tracks, idx)
        self._save_current_video_state(force=True)
        if tr.source == "lyrics":
            self._maybe_enable_bilingual_cn()

    def load_external_subtitle(
        self,
        path: str | Path,
        source: str = "external",
        quiet: bool = False,
        language: str = "",
    ) -> bool:
        p = Path(path)
        try:
            cues = load_subtitle_file(p)
        except Exception as exc:
            if not quiet:
                QMessageBox.warning(self, "字幕解析失败", f"无法解析字幕文件 {p.name}:\n{exc}")
            return False
        if not cues:
            if not quiet:
                QMessageBox.information(self, "提示", f"字幕文件 {p.name} 中未解析到有效台词。")
            return False

        # Resolve the subtitle language from an explicit hint, the filename, or the cue text.
        resolved_lang = str(language or "").strip().lower()
        if resolved_lang not in ("en", "ja"):
            from local_language_reactor.subtitles.parser import _guess_language_from_name

            guessed = _guess_language_from_name(p.name)
            if guessed in ("en", "ja"):
                resolved_lang = guessed
            else:
                resolved_lang = detect_language_from_cues(cues)

        prefix = {
            "downloaded": "在线 · ",
            "generated": "Whisper · ",
            "lyrics": "歌词 · ",
        }.get(source, "本地 · ")
        track = SubtitleTrack(
            track_id=f"file:{p.resolve()}",
            title=f"{prefix}{p.name}",
            language=resolved_lang,
            source=source,
            file_path=str(p.resolve()),
            cues=cues,
        )
        # Replace existing track with same path or append
        for i, existing in enumerate(self._tracks):
            if existing.track_id == track.track_id:
                self._tracks[i] = track
                self._activate_track_index(i)
                return True
        self._tracks.append(track)
        self._activate_track_index(len(self._tracks) - 1)
        return True

    def _apply_cue_list(self, cues: list[SubtitleCue], status_text: str | None = None) -> None:
        self._cues = cues
        self._start_times = [c.start_ms for c in cues]
        self._active_cue_idx = -1
        self._subtitle_lang = self._resolve_subtitle_language(cues)
        if status_text is None:
            status_text = f"已加载 {len(cues)} 句"
        self._sidebar.set_cues(cues, status_text)
        self._update_offset_indicator()
        self._sync_subtitle()

    def _update_offset_indicator(self) -> None:
        if self._cues and self._orig_cues:
            delta = self._cues[0].start_ms - self._orig_cues[0].start_ms
        else:
            delta = 0
        self._sidebar.set_offset_display(delta)

    # -------------------- Calibration Actions --------------------
    def _quick_shift_cues(self, delta_ms: int) -> None:
        if not self._cues:
            return
        self._cues = shift_cues(self._cues, delta_ms)
        self._apply_cue_list(self._cues, status_text=f"已加载 {len(self._cues)} 句（已校准）")

    def _align_nearest_cue_to_now(self) -> None:
        if not self._cues:
            return
        now_ms = self._video_widget.get_position_ms()
        idx = self._active_cue_idx
        if idx < 0:
            idx = find_navigation_target(self._cues, self._start_times, now_ms, "s")
        if idx < 0:
            idx = 0
        self._cues, delta = align_cue_to_time(self._cues, idx, now_ms)
        self._apply_cue_list(self._cues, status_text=f"第 {idx + 1} 句已对齐当前时间 ({delta:+d}ms)")

    def _on_calibrated_cues_applied(self, new_cues: list[SubtitleCue]) -> None:
        self._apply_cue_list(new_cues, status_text=f"已加载 {len(new_cues)} 句（自定义校准）")

    # -------------------- Playback Sync & A/S/D Shortcuts --------------------
    def _current_playback_pos_ms(self) -> int:
        if self._video_widget.get_duration_ms() > 0:
            return self._video_widget.get_position_ms()
        return self._video_pos_ms

    def _save_current_video_state(self, force: bool = False, position_ms: int | None = None) -> None:
        if self._suppress_state_save or not self._video_path:
            return
        now = time.monotonic()
        if not force and (now - self._last_state_save_ts) < PLAYBACK_SAVE_INTERVAL_SEC:
            return

        key = normalize_video_key(self._video_path)
        prev = self._playback_history.get(key)

        if self._pending_resume_pos_ms > 0 and prev is not None and position_ms is None:
            pos_ms = prev.position_ms
            dur_ms = max(self._video_duration_ms, prev.duration_ms)
        else:
            pos_ms = max(0, self._current_playback_pos_ms() if position_ms is None else position_ms)
            dur_ms = max(0, self._video_duration_ms)

        if self._pending_restore_track_id and prev is not None:
            sub_track_id = prev.subtitle_track_id
            sub_file_path = prev.subtitle_file_path
            sub_source = prev.subtitle_source
        elif 0 <= self._current_track_idx < len(self._tracks):
            tr = self._tracks[self._current_track_idx]
            sub_track_id = tr.track_id
            sub_file_path = tr.file_path
            sub_source = tr.source
        else:
            sub_track_id = ""
            sub_file_path = ""
            sub_source = ""

        if self._pending_audio_restore_id and prev is not None:
            audio_track_id = prev.audio_track_id
        else:
            current_aid = self._video_widget.get_audio_track_id()
            audio_track_id = str(current_aid) if current_aid is not None else ""

        state = VideoPlaybackState(
            video_path=self._video_path,
            position_ms=pos_ms,
            duration_ms=dur_ms,
            subtitle_track_id=sub_track_id,
            subtitle_file_path=sub_file_path,
            subtitle_source=sub_source,
            audio_track_id=audio_track_id,
            updated_at=time.time(),
        )
        self._playback_history[key] = state
        self._last_state_save_ts = now
        self.store.save_playback_history(self._playback_history)

    def _on_video_file_loaded(self, loaded_path: str) -> None:
        if not self._video_path or normalize_video_key(loaded_path) != normalize_video_key(self._video_path):
            return
        self._update_music_stage_info(loaded_path)
        self._finalize_audio_restore()
        target_ms = self._pending_resume_pos_ms
        if target_ms <= 0:
            return
        dur_ms = self._video_widget.get_duration_ms() or self._video_duration_ms
        if dur_ms > 0 and (target_ms >= dur_ms - 300 or (dur_ms > 15_000 and target_ms >= dur_ms - 2_000)):
            self._pending_resume_pos_ms = 0
            self._video_pos_ms = 0
            self._seek_slider.blockSignals(True)
            self._seek_slider.setValue(0)
            self._seek_slider.blockSignals(False)
            self._time_lbl.setText(f"00:00 / {format_timestamp(self._video_duration_ms)}")
            self._sync_subtitle()
            self._video_widget.seek_ms(0, exact=True)
            self._save_current_video_state(force=True, position_ms=0)
            return
        actual_ms = self._video_widget.get_position_ms()
        if abs(actual_ms - target_ms) > 2_500:
            self._video_widget.seek_ms(target_ms, exact=True)
        else:
            self._pending_resume_pos_ms = 0

    def _on_video_position(self, pos_ms: int) -> None:
        if self._pending_resume_pos_ms > 0:
            if pos_ms > 0 and abs(pos_ms - self._pending_resume_pos_ms) <= 2_500:
                self._pending_resume_pos_ms = 0
            else:
                return

        self._video_pos_ms = pos_ms
        if not self._slider_dragging:
            self._seek_slider.blockSignals(True)
            self._seek_slider.setValue(pos_ms)
            self._seek_slider.blockSignals(False)
        self._time_lbl.setText(f"{format_timestamp(pos_ms)} / {format_timestamp(self._video_duration_ms)}")
        self._sync_subtitle()
        self._save_current_video_state(force=False, position_ms=pos_ms)

    def _on_video_duration(self, dur_ms: int) -> None:
        self._video_duration_ms = max(0, dur_ms)
        self._seek_slider.setRange(0, self._video_duration_ms)
        if not self._slider_dragging and self._video_duration_ms > 0:
            self._seek_slider.blockSignals(True)
            self._seek_slider.setValue(min(self._video_pos_ms, self._video_duration_ms))
            self._seek_slider.blockSignals(False)
        self._time_lbl.setText(f"{format_timestamp(self._video_pos_ms)} / {format_timestamp(self._video_duration_ms)}")

    def _on_video_pause_changed(self, paused: bool) -> None:
        self._btn_play.setText("▶ 播放" if paused else "⏸ 暂停")
        if not paused:
            self._paused_by_hover = False
            self._paused_by_click = False
        elif self._video_path:
            self._save_current_video_state(force=True)

    def _on_mpv_sub_fallback(self, text: str) -> None:
        self._mpv_sub_fallback = text
        if not self._cues:
            self._sync_subtitle()

    # -------------------- Audio track selection --------------------
    def _on_tracks_changed(self, tracks: list) -> None:
        """Refresh audio-track choices from libmpv's track-list property."""
        self._audio_tracks = [
            track
            for track in (tracks or [])
            if isinstance(track, dict)
            and str(track.get("type") or "") == "audio"
            and _audio_track_id(track) is not None
        ]
        self._maybe_restore_audio_track()
        self._sync_audio_track_ui(self._video_widget.get_audio_track_id())

    def _sync_audio_track_ui(self, current_aid: int | None) -> None:
        current_label = ""
        for i, track in enumerate(self._audio_tracks):
            if _audio_track_id(track) == current_aid:
                current_label = format_audio_track_label(track, i + 1)
                break

        self._btn_audio.setEnabled(bool(self._audio_tracks))
        if current_label:
            self._btn_audio.setToolTip(f"当前音轨：{current_label}\n点击切换音轨（选择会按视频自动记住）")
        elif self._audio_tracks:
            self._btn_audio.setToolTip("点击切换音轨（选择会按视频自动记住）")
        else:
            self._btn_audio.setToolTip("当前视频没有可切换的音轨")
        self._rebuild_audio_menu(current_aid)

    def _show_audio_menu(self) -> None:
        if not self._video_path or not self._audio_tracks:
            return
        pos = self._btn_audio.mapToGlobal(QPoint(0, 0))
        pos.setY(max(0, pos.y() - self._audio_menu.sizeHint().height()))
        self._audio_menu.popup(pos)

    def _on_audio_action_triggered(self, aid: int) -> None:
        # Switching rebuilds the menu and deletes the action that is firing right now;
        # defer it until Qt has finished dispatching the trigger.
        QTimer.singleShot(0, lambda: self._select_audio_track(aid))

    def _rebuild_audio_menu(self, current_aid: int | None) -> None:
        self._audio_menu.clear()
        if self._audio_action_group is None:
            self._audio_action_group = QActionGroup(self)
            self._audio_action_group.setExclusive(True)
        if not self._audio_tracks:
            empty = self._audio_menu.addAction("（当前视频没有音轨）")
            empty.setEnabled(False)
            return
        for i, track in enumerate(self._audio_tracks):
            aid = _audio_track_id(track)
            if aid is None:
                continue
            act = QAction(format_audio_track_label(track, i + 1), self._audio_menu)
            act.setData(aid)
            act.setCheckable(True)
            act.setChecked(aid == current_aid)
            act.triggered.connect(
                lambda _checked=False, target=aid: self._on_audio_action_triggered(target)
            )
            self._audio_action_group.addAction(act)
            self._audio_menu.addAction(act)

    def _select_audio_track(self, aid: int, save: bool = True) -> None:
        if not self._video_path or not isinstance(aid, int) or aid <= 0:
            return
        if not any(_audio_track_id(track) == aid for track in self._audio_tracks):
            return
        self._pending_audio_restore_id = ""
        self._video_widget.set_audio_track(aid)
        self._sync_audio_track_ui(aid)
        if save:
            self._save_current_video_state(force=True)

    def _maybe_restore_audio_track(self) -> None:
        raw = self._pending_audio_restore_id
        if not raw:
            return
        try:
            target = int(raw)
        except (TypeError, ValueError):
            self._pending_audio_restore_id = ""
            return
        if not any(_audio_track_id(track) == target for track in self._audio_tracks):
            return
        if self._video_widget.get_audio_track_id() == target:
            # libmpv already auto-selected this track; nothing to do.
            self._pending_audio_restore_id = ""
            return
        self._select_audio_track(target, save=False)

    def _finalize_audio_restore(self) -> None:
        """Apply the saved audio track once the new file's track list is available."""
        if not self._pending_audio_restore_id:
            return
        self._maybe_restore_audio_track()
        if self._pending_audio_restore_id and self._audio_tracks:
            # Saved id no longer exists (e.g. remuxed file): keep libmpv's automatic pick.
            self._pending_audio_restore_id = ""
            self._sync_audio_track_ui(self._video_widget.get_audio_track_id())

    def _toggle_play_pause(self) -> None:
        self._last_stage_click_prev_paused = None
        if not self._video_path:
            return
        self._paused_by_hover = False
        self._paused_by_click = False
        self._video_widget.toggle_pause()

    def _on_stage_clicked(self, pos: QPoint) -> None:
        if not self._video_path:
            self._tooltip_dismissed_on_press = False
            self._tooltip_dismissed_was_auto_paused = False
            return

        if self._tooltip_dismissed_on_press:
            was_auto_paused = self._tooltip_dismissed_was_auto_paused
            self._tooltip_dismissed_on_press = False
            self._tooltip_dismissed_was_auto_paused = False
            if was_auto_paused:
                prev_paused = self._video_widget.is_paused()
                self._paused_by_hover = False
                self._paused_by_click = False
                self._video_widget.set_paused(False)
                self._last_stage_click_ts = time.monotonic()
                self._last_stage_click_pos = QPoint(pos)
                self._last_stage_click_prev_paused = prev_paused
                return
            if self._video_widget.is_paused():
                self._last_stage_click_prev_paused = None
                return

        prev_paused = self._video_widget.is_paused()
        self._toggle_play_pause()
        self._last_stage_click_ts = time.monotonic()
        self._last_stage_click_pos = QPoint(pos)
        self._last_stage_click_prev_paused = prev_paused

    def _on_stage_double_clicked(self, pos: QPoint) -> None:
        if (
            self._video_path
            and self._last_stage_click_prev_paused is not None
            and (time.monotonic() - self._last_stage_click_ts) * 1000.0 <= QApplication.doubleClickInterval()
            and (pos - self._last_stage_click_pos).manhattanLength() <= QApplication.startDragDistance()
        ):
            self._paused_by_hover = False
            self._paused_by_click = False
            self._video_widget.set_paused(self._last_stage_click_prev_paused)
        self._last_stage_click_prev_paused = None
        self.toggle_fullscreen()

    def _on_seek_pressed(self) -> None:
        self._slider_dragging = True
        if self._is_fullscreen:
            self._fs_ctrl_hide_timer.stop()

    def _on_seek_moved(self, val: int) -> None:
        self._time_lbl.setText(f"{format_timestamp(val)} / {format_timestamp(self._video_duration_ms)}")

    def _on_seek_released(self) -> None:
        self._slider_dragging = False
        if self._video_path:
            self._pending_resume_pos_ms = 0
            target_ms = self._seek_slider.value()
            self._video_pos_ms = target_ms
            self._time_lbl.setText(f"{format_timestamp(target_ms)} / {format_timestamp(self._video_duration_ms)}")
            self._sync_subtitle()
            self._video_widget.seek_ms(target_ms, exact=True)
            self._save_current_video_state(force=True, position_ms=target_ms)
        if self._is_fullscreen:
            self._fs_ctrl_hide_timer.start(FULLSCREEN_CTRL_HIDE_DELAY_MS)
            self._reset_fs_cursor_hide_timer()

    # -------------------- Seek-bar hover timestamp --------------------
    def _seek_hint_screen_bounds(self) -> QRect:
        screen = self._seek_slider.screen() or QApplication.primaryScreen()
        if screen is None:
            return QRect(0, 0, 1280, 720)
        return screen.availableGeometry()

    def _on_seek_hover(self, ms: int, pos: QPoint) -> None:
        if not self._video_path or self._video_duration_ms <= 0:
            self._seek_hint.hide()
            return
        ms = max(0, min(int(ms), self._video_duration_ms))
        self._seek_hint_pos = QPoint(pos)
        self._seek_hint.update_time(format_timestamp(ms))
        self._seek_hint.show_near(
            self._seek_slider.mapToGlobal(self._seek_hint_pos), self._seek_hint_screen_bounds()
        )

    def _on_seek_hover_left(self) -> None:
        self._seek_hint.hide()

    def _on_speed_changed(self) -> None:
        spd = float(self._speed_combo.currentData() or 1.0)
        self.settings.playback_speed = spd
        self._video_widget.set_speed(spd)
        self.store.save_settings(self.settings)

    def _on_volume_changed(self, vol: int) -> None:
        self.settings.volume = vol
        self._video_widget.set_volume(vol)
        self.store.save_settings(self.settings)

    def _on_brightness_changed(self, brightness: int) -> None:
        self.settings.brightness = max(-100, min(100, int(brightness)))
        self._video_widget.set_brightness(self.settings.brightness)
        self._update_brightness_tooltip()
        self.store.save_settings(self.settings)

    def _update_brightness_tooltip(self) -> None:
        val = self._brightness_slider.value()
        tip = f"画面亮度：{val:+d}（0 为原始亮度；Shift+↑ / Shift+↓ 微调）"
        self._btn_brightness.setToolTip(f"{tip}\n点击打开亮度调节面板")
        self._brightness_slider.setToolTip(f"{tip}\n双击滑块复位为 0")

    def _toggle_brightness_popup(self) -> None:
        popup = self._brightness_popup
        if popup.isVisible():
            popup.hide()
            return
        if time.monotonic() - popup.last_hide_ts < 0.25:
            return
        popup.adjustSize()
        btn_pos = self._btn_brightness.mapToGlobal(QPoint(0, 0))
        x = btn_pos.x() + self._btn_brightness.width() - popup.width()
        y = btn_pos.y() - popup.height() - 6
        screen = self._btn_brightness.screen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = max(avail.left() + 4, min(x, avail.right() - popup.width() - 4))
            if y < avail.top() + 4:
                y = btn_pos.y() + self._btn_brightness.height() + 6
        popup.move(x, y)
        popup.show()
        popup.raise_()

    def _seek_to_cue_and_play(self, cue_idx: int) -> None:
        if 0 <= cue_idx < len(self._cues):
            self._pending_resume_pos_ms = 0
            target_ms = self._cues[cue_idx].start_ms + 10
            self._video_widget.seek_ms(target_ms, exact=True)
            self._video_widget.set_paused(False)
            self._save_current_video_state(force=True, position_ms=target_ms)

    def jump_cue(self, action: str) -> None:
        """Jump to previous ('a'), repeat current ('s'), or next ('d') cue."""
        if not self._video_path or not self._cues:
            return
        self._pending_resume_pos_ms = 0
        now_ms = self._video_widget.get_position_ms()
        target_idx = find_navigation_target(self._cues, self._start_times, now_ms, action)
        if 0 <= target_idx < len(self._cues):
            target_ms = self._cues[target_idx].start_ms + 10
            self._video_widget.seek_ms(target_ms, exact=True)
            self._save_current_video_state(force=True, position_ms=target_ms)

    def _sync_subtitle(self) -> None:
        if not self.settings.enabled:
            self._overlay.set_subtitle("", "")
            return

        if self._cues:
            idx = find_cue_index_at(self._cues, self._start_times, self._video_pos_ms)
            if idx != self._active_cue_idx:
                self._active_cue_idx = idx
                self._sidebar.set_active_cue(idx)
            if idx >= 0:
                cue = self._cues[idx]
                cn = cue.secondary_text or self._line_translations.get(cue.text, "")
                if self.settings.show_line_translation:
                    # 当前句 + 后面几句一起批量请求，一次网络往返拿到多条译文。
                    wanted = [] if cue.secondary_text else [cue.text]
                    for k in range(1, LINE_TX_PREFETCH + 1):
                        if idx + k < len(self._cues):
                            nxt = self._cues[idx + k]
                            if not nxt.secondary_text:
                                wanted.append(nxt.text)
                    self._request_line_translations(wanted, lang=self._subtitle_lang)
                self._overlay.set_subtitle(cue.text, cn)
            else:
                self._overlay.set_subtitle("", "")
        elif self._mpv_sub_fallback:
            cn = self._line_translations.get(self._mpv_sub_fallback, "")
            if self.settings.show_line_translation and not cn:
                self._request_line_translations(
                    [self._mpv_sub_fallback], lang=detect_text_language(self._mpv_sub_fallback)
                )
            self._overlay.set_subtitle(self._mpv_sub_fallback, cn)
        else:
            self._overlay.set_subtitle("", "")

    def _request_line_translation(self, en_text: str) -> None:
        self._request_line_translations([en_text])

    def _request_line_translations(self, texts: list[str], lang: str = "en") -> None:
        if not texts:
            return
        lang_id = "ja" if str(lang or "").lower() == "ja" else "en"
        now = time.monotonic()
        todo: list[str] = []
        for raw in texts:
            en_text = str(raw or "").strip()
            if not en_text or en_text in self._line_translations or en_text in self._pending_line_tx:
                continue
            if now - self._line_tx_attempt.get(en_text, 0.0) < LINE_TX_MIN_INTERVAL_SEC:
                continue
            if en_text not in todo:
                todo.append(en_text)
        if not todo or len(self._pending_line_tx) >= LINE_TX_MAX_INFLIGHT:
            return
        room = max(1, LINE_TX_MAX_INFLIGHT - len(self._pending_line_tx))
        todo = todo[:room]
        if len(self._line_tx_attempt) > 600:
            self._line_tx_attempt.clear()
        for en_text in todo:
            self._line_tx_attempt[en_text] = now
            self._pending_line_tx.add(en_text)

        def _worker() -> None:
            # 同一个线程里批量取译文：微软端点一次 POST 就能返回整组句子。
            if lang_id == "ja":
                translations = self.dict_service.translate_lines(todo, lang="ja")
            else:
                translations = self.dict_service.translate_lines(todo)
            self._line_tx_batch_done.emit(todo, translations)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_line_tx_batch_done(self, covered: list, translations: dict) -> None:
        changed = False
        for en_text in covered or []:
            self._pending_line_tx.discard(en_text)
            cn_text = translations.get(en_text, "") if isinstance(translations, dict) else ""
            if cn_text and not self._line_translations.get(en_text):
                self._line_translations[en_text] = cn_text
                self._sidebar.set_line_translation(en_text, cn_text)
                changed = True
        if changed:
            self._sync_subtitle()

    # -------------------- Hover / Click Word Lookup & Tooltip --------------------
    def _phrase_card_covers(self, global_rect: QRect) -> bool:
        """Whether a hover rect belongs to the words of the phrase card on screen."""
        if not self._tooltip_visible or not self._tooltip.current_is_phrase():
            return False
        if global_rect.isNull() or self._tooltip_anchor_rect.isNull():
            return False
        return self._tooltip_anchor_rect.adjusted(-4, -4, 4, 4).contains(global_rect)

    def _on_word_hovered(self, word: str, display_word: str, context: str, global_rect: QRect) -> None:
        if not self.settings.enabled or self.settings.trigger_mode == "click":
            return
        # A phrase card must survive the hover that follows the release: the pointer is
        # still sitting on one of the selected words, and its hover lookup used to replace
        # the phrase card ~135 ms after it appeared. Hovering any *other* word behaves
        # like a normal word hover and replaces the card.
        if self._phrase_card_covers(global_rect):
            self._hover_intent_timer.stop()
            self._hide_tooltip_timer.stop()
            return
        self._hide_tooltip_timer.stop()
        self._hover_intent_timer.stop()
        if self._tooltip_pinned and self._tooltip.current_word() == word:
            return
        self._hover_word_args = (word, display_word, context, global_rect)
        self._hover_intent_timer.start(135)

    def _fire_hover_lookup(self) -> None:
        if not self._hover_word_args:
            return
        word, display_word, context, global_rect = self._hover_word_args
        if self._phrase_card_covers(global_rect):
            return
        self._show_word_tooltip(
            word,
            display_word,
            context,
            global_rect,
            pinned=False,
            pronounce=self.settings.auto_pronounce_on_hover,
        )

    def _on_word_left(self) -> None:
        self._hover_intent_timer.stop()
        # A word press starts a drag selection. The 220 ms hover-hide timer used to fire
        # mid-drag, clear the in-progress selection and resume playback, which made any
        # normal-speed multi-word drag collapse back to a single word. Never arm/kill the
        # hide timer while a selection is being dragged in the card or the transcript.
        if self._overlay.is_phrase_selecting() or self._sidebar.is_word_selecting():
            self._hide_tooltip_timer.stop()
            return
        if not self._tooltip_pinned:
            self._hide_tooltip_timer.start(220)

    def _on_phrase_drag_started(self) -> None:
        """Cancel pending hover work as soon as a word drag begins."""
        self._hover_intent_timer.stop()
        self._hide_tooltip_timer.stop()
        # Freeze the current cue so the tokens being dragged cannot be replaced mid-drag.
        if (
            self._video_path
            and not self._video_widget.is_paused()
            and self.settings.auto_pause_on_hover
        ):
            self._video_widget.set_paused(True)
            self._paused_by_click = True
            self._paused_by_hover = False

    def _on_word_clicked(self, word: str, display_word: str, context: str, global_rect: QRect) -> None:
        if not self.settings.enabled:
            return
        self._hover_intent_timer.stop()
        self._hide_tooltip_timer.stop()
        self._show_word_tooltip(word, display_word, context, global_rect, pinned=True, pronounce=True)

    def _on_phrase_selected(self, phrase: str, context: str, global_rect: QRect) -> None:
        """A multi-word drag selection was released in the overlay or transcript."""
        if not self.settings.enabled or not str(phrase or "").strip():
            return
        self._hover_intent_timer.stop()
        self._hide_tooltip_timer.stop()
        self._show_phrase_tooltip(phrase, context, global_rect)

    def _show_phrase_tooltip(self, phrase: str, context: str, anchor_global_rect: QRect) -> None:
        """Show an auto-pronounced card for a selected multi-word phrase.

        The card is not pinned: it dismisses as soon as the pointer leaves the selected
        words and the card, exactly like a hovered single-word card. Only hovers on the
        selected words themselves are ignored (see `_phrase_card_covers`).
        """
        self._hide_tooltip_timer.stop()

        if self._video_path and not self._video_widget.is_paused():
            if self.settings.auto_pause_on_hover:
                self._video_widget.set_paused(True)
                self._paused_by_click = True
                self._paused_by_hover = False
        elif self._paused_by_hover:
            self._paused_by_hover = False
            self._paused_by_click = True

        display_phrase = str(phrase or "").strip()
        self._tooltip_visible = True
        self._tooltip_pinned = False
        self._tooltip_dismissed_on_press = False
        self._tooltip_dismissed_was_auto_paused = False
        self._current_lookup_context = context
        self._tooltip_anchor_rect = anchor_global_rect
        self._lookup_seq += 1
        seq = self._lookup_seq

        is_saved = display_phrase.lower() in self.saved_words
        self._tooltip.show_loading(
            display_phrase,
            display_phrase,
            self.settings.accent,
            is_saved,
            pinned=False,
            is_phrase=True,
        )
        self._tooltip.position_near_global_rect(anchor_global_rect)

        if self.settings.auto_pronounce_on_hover:
            self._pronounce_text(display_phrase, "")

        accent = self.settings.accent
        word_count = max(1, count_phrase_words(display_phrase))

        def _worker() -> None:
            entry = self.dict_service.lookup_phrase(display_phrase, accent=accent)
            if entry is None:
                entry = WordEntry(
                    word=display_phrase,
                    chinese_summary="未查询到短语释义",
                    source="fallback",
                    is_phrase=True,
                    word_count=word_count,
                )
            self._dict_lookup_done.emit(seq, display_phrase, display_phrase, entry)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_tooltip_hover_changed(self, inside: bool) -> None:
        if inside:
            self._hide_tooltip_timer.stop()
        elif not self._tooltip_pinned:
            self._hide_tooltip_timer.start(220)

    def _on_hide_timer_timeout(self) -> None:
        if self._tooltip_pinned:
            return
        if self._overlay.is_phrase_selecting() or self._sidebar.is_word_selecting():
            return
        self._hide_tooltip(resume=True)

    def _show_word_tooltip(
        self,
        word: str,
        display_word: str,
        context: str,
        anchor_global_rect: QRect,
        pinned: bool,
        pronounce: bool,
    ) -> None:
        self._hide_tooltip_timer.stop()
        self._overlay.clear_phrase_selection()
        self._sidebar.clear_word_selection()

        # Auto-pause logic identical to youtube-language-reactor
        if self._video_path and not self._video_widget.is_paused():
            if pinned and self.settings.auto_pause_on_hover:
                self._video_widget.set_paused(True)
                self._paused_by_click = True
                self._paused_by_hover = False
            elif not pinned and self.settings.auto_pause_on_hover:
                self._video_widget.set_paused(True)
                self._paused_by_hover = True
        elif pinned and self._paused_by_hover:
            self._paused_by_hover = False
            self._paused_by_click = True

        self._tooltip_visible = True
        self._tooltip_pinned = pinned
        self._tooltip_dismissed_on_press = False
        self._tooltip_dismissed_was_auto_paused = False
        self._current_lookup_context = context
        self._tooltip_anchor_rect = anchor_global_rect
        self._lookup_seq += 1
        seq = self._lookup_seq

        is_saved = word.lower() in self.saved_words
        self._tooltip.show_loading(word, display_word, self.settings.accent, is_saved, pinned=pinned)
        self._tooltip.position_near_global_rect(anchor_global_rect)

        if pronounce:
            self._pronounce_text(word, "")

        accent = self.settings.accent

        def _worker() -> None:
            entry = self.dict_service.lookup_word(word, accent=accent)
            self._dict_lookup_done.emit(seq, word, display_word, entry)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_dict_lookup_done(self, seq: int, word: str, display_word: str, entry: WordEntry | None) -> None:
        if seq != self._lookup_seq or not self._tooltip_visible:
            return
        if entry is None:
            entry = WordEntry(word=word, chinese_summary="未查询到释义")
        self._tooltip.set_entry(
            entry,
            display_word,
            self.settings.accent,
            word.lower() in self.saved_words,
            pinned=self._tooltip_pinned,
        )
        if not self._tooltip_anchor_rect.isNull():
            self._tooltip.position_near_global_rect(self._tooltip_anchor_rect)

    def _hide_tooltip(self, resume: bool = False) -> None:
        self._hover_intent_timer.stop()
        self._hide_tooltip_timer.stop()
        was_hover = self._paused_by_hover
        was_click = self._paused_by_click

        self._tooltip_visible = False
        self._tooltip_pinned = False
        self._paused_by_hover = False
        self._paused_by_click = False
        self._lookup_seq += 1
        self._tooltip.hide()
        # Keep an active drag selection intact; it is cleared when the drag finishes or
        # when the next deliberate lookup replaces it.
        overlay_selecting = self._overlay.is_phrase_selecting()
        sidebar_selecting = self._sidebar.is_word_selecting()
        self._overlay.clear_active_word(include_phrase=not overlay_selecting)
        if not sidebar_selecting:
            self._sidebar.clear_word_selection()

        if resume and self._video_path and self._video_widget.is_paused() and (was_hover or was_click):
            if not overlay_selecting and not sidebar_selecting:
                self._video_widget.set_paused(False)

    def _pronounce_text(self, text: str, audio_url: str = "") -> None:
        self.speaker.pronounce(
            text=text,
            audio_url=audio_url,
            accent=self.settings.accent,
            rate=self.settings.speech_rate,
            engine=self.settings.audio_engine,
        )

    # -------------------- Vocabulary Book --------------------
    def _toggle_save_word(self, raw_word: str) -> None:
        word = raw_word.strip().lower()
        if not word:
            return
        if word in self.saved_words:
            self.saved_words.remove(word)
            self.vocab_list = [v for v in self.vocab_list if str(v.get("word", "")).lower() != word]
            saved = False
        else:
            self.saved_words.add(word)
            entry = self._tooltip.current_entry()
            item = {
                "word": word,
                "phonetic": entry.phonetic if entry else "",
                "chineseSummary": entry.chinese_summary if entry else "",
                "context": getattr(self, "_current_lookup_context", ""),
            }
            self.vocab_list = [item] + [v for v in self.vocab_list if str(v.get("word", "")).lower() != word]
            saved = True

        self.store.save_vocab(self.vocab_list)
        if self._tooltip_visible and self._tooltip.current_word() == word:
            self._tooltip.set_saved(saved)
        self._refresh_saved_marks()
        if self._settings_dialog and self._settings_dialog.isVisible():
            self._settings_dialog.refresh_vocab()

    def _remove_vocab_word(self, word: str) -> None:
        w = word.lower()
        self.saved_words.discard(w)
        self.vocab_list = [v for v in self.vocab_list if str(v.get("word", "")).lower() != w]
        self.store.save_vocab(self.vocab_list)
        if self._tooltip_visible and self._tooltip.current_word() == w:
            self._tooltip.set_saved(False)
        self._refresh_saved_marks()

    def _refresh_saved_marks(self) -> None:
        self._overlay.set_saved_words(self.saved_words)
        self._sidebar.apply_settings(
            enabled=self.settings.enabled,
            font_family=get_font_family(self.settings.font_family),
            show_cn=self.settings.show_line_translation,
            auto_pause=self.settings.auto_pause_on_hover,
            auto_pronounce=self.settings.auto_pronounce_on_hover,
            auto_scroll=self.settings.auto_scroll_sidebar,
            saved_words=self.saved_words,
            language=self.settings.learning_language,
        )

    # -------------------- Settings & Dialogs --------------------
    def _effective_sidebar_visible(self) -> bool:
        return self._fs_sidebar_visible if self._is_fullscreen else self.settings.show_sidebar

    def toggle_sidebar(self) -> None:
        """Toggle transcript sidebar visibility (persisting preference outside fullscreen)."""
        if self._is_fullscreen:
            self._fs_sidebar_visible = not self._fs_sidebar_visible
            self._apply_settings()
            return
        self._toggle_setting("show_sidebar")

    @staticmethod
    def _set_toggle_button_state(btn: QPushButton, text: str, active: bool) -> None:
        btn.setText(text)
        btn.setProperty("active", "true" if active else "false")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def _toggle_setting(self, key: str) -> None:
        if key == "show_sidebar" and self._is_fullscreen:
            self.toggle_sidebar()
            return
        if hasattr(self.settings, key):
            setattr(self.settings, key, not bool(getattr(self.settings, key)))
            self.store.save_settings(self.settings)
            self._apply_settings()
            if self._settings_dialog is not None:
                self._settings_dialog.sync_settings(self.settings)

    def _on_overlay_position_saved(self, pos) -> None:
        self.settings.subtitle_position = pos
        self.store.save_settings(self.settings)

    def _on_settings_dialog_changed(self, updated: AppSettings) -> None:
        self.settings = updated
        self.store.save_settings(self.settings)
        self._apply_settings()
        sub_dialog = getattr(self, "_sub_dialog", None)
        if sub_dialog is not None:
            sub_dialog.sync_generation_settings()

    def _apply_settings(self) -> None:
        s = self.settings
        self.dict_service.set_translation_provider(s.translation_provider)
        font_family = get_font_family(s.font_family)
        sidebar_visible = self._effective_sidebar_visible()
        self._subtitle_lang = self._resolve_subtitle_language()

        self._brightness_popup.set_value(s.brightness)
        self._update_brightness_tooltip()
        self._video_widget.set_brightness(s.brightness)

        self._set_toggle_button_state(
            self._btn_lr_toggle,
            "LR 字幕: 开" if s.enabled else "LR 字幕: 关",
            s.enabled,
        )
        self._set_toggle_button_state(
            self._btn_sidebar,
            "◫ 侧边栏: 开" if sidebar_visible else "◫ 侧边栏: 关",
            sidebar_visible,
        )

        self._sidebar.setVisible(sidebar_visible)
        self._sidebar.apply_settings(
            enabled=s.enabled,
            font_family=font_family,
            show_cn=s.show_line_translation,
            auto_pause=s.auto_pause_on_hover,
            auto_pronounce=s.auto_pronounce_on_hover,
            auto_scroll=s.auto_scroll_sidebar,
            saved_words=self.saved_words,
            language=s.learning_language,
        )

        self._overlay.set_saved_words(self.saved_words)
        self._overlay.apply_settings(
            font_family=font_family,
            font_size=s.font_size,
            show_cn=s.show_line_translation,
            auto_pause=s.auto_pause_on_hover,
            show_sidebar=sidebar_visible,
            custom_pos=s.subtitle_position,
            language=s.learning_language,
        )
        self._sync_subtitle()

    def open_subtitle_studio(self, tab_idx: int = 0) -> None:
        if self._sub_dialog is None:
            self._sub_dialog = SubtitleStudioDialog(
                settings=self.settings,
                download_fallback_dir=self.store.sub_download_dir,
                get_video_path=lambda: self._video_path,
                get_video_time_ms=self._video_widget.get_position_ms,
                get_tracks=lambda: (self._tracks, self._current_track_idx),
                get_cues=lambda: (self._orig_cues, self._cues),
                initial_tab=tab_idx,
                get_song_metadata=self._current_media_tags,
                parent=self,
            )
            self._sub_dialog.subtitle_files_downloaded.connect(self._on_subtitle_files_downloaded)
            self._sub_dialog.lyric_files_downloaded.connect(self._on_lyric_files_downloaded)
            self._sub_dialog.local_file_requested.connect(lambda p: self.load_external_subtitle(p, source="external"))
            self._sub_dialog.track_activate_requested.connect(self._activate_track_index)
            self._sub_dialog.rescan_tracks_requested.connect(self._rescan_all_tracks)
            self._sub_dialog.calibrated_cues_applied.connect(self._on_calibrated_cues_applied)
            self._sub_dialog.seek_video_ms_requested.connect(self._seek_from_studio)
            self._sub_dialog.generated_subtitle_ready.connect(self._on_generated_subtitle_ready)
            self._sub_dialog.generation_settings_changed.connect(self._on_generation_settings_changed)
            self._sub_dialog.search_language_changed.connect(self._on_search_language_changed)
            self._sub_dialog.open_ai_settings_requested.connect(
                lambda: self.open_settings_dialog(3)
            )
        else:
            self._sub_dialog._tabs.setCurrentIndex(tab_idx)
            self._sub_dialog.refresh_state()

        self._sub_dialog.show()
        self._sub_dialog.raise_()
        self._sub_dialog.activateWindow()

    def _on_lyric_files_downloaded(self, paths: list[Path]) -> None:
        if not paths:
            return
        best = paths[0]
        if self.load_external_subtitle(best, source="lyrics"):
            self._maybe_enable_bilingual_cn()
            self._sidebar.set_cues(self._cues, f"已加载 {len(self._cues)} 句歌词 · {best.name}")
            self._sync_subtitle()

    def _on_generated_subtitle_ready(self, path: str, language: str = "") -> None:
        """Load a freshly generated Whisper subtitle track and select it."""
        if not path or not Path(path).is_file():
            return
        self.load_external_subtitle(path, source="generated", language=language)
        self._maybe_enable_bilingual_cn()

    def _on_search_language_changed(self, language: str) -> None:
        """Persist the subtitle search language filter chosen in the studio dialog."""
        lang = str(language or "all").strip().lower()
        if lang not in ("all", "en", "ja", "zh", "bilingual"):
            lang = "all"
        self.settings.subtitle_search_language = lang
        self.store.save_settings(self.settings)

    def _on_generation_settings_changed(self, updated) -> None:
        language = getattr(updated, "whisper_language", "") or ""
        model = getattr(updated, "whisper_model", "") or ""
        device = getattr(updated, "whisper_device", "") or ""
        if language:
            self.settings.whisper_language = language
        if model:
            self.settings.whisper_model = model
        if device:
            self.settings.whisper_device = device
        if hasattr(updated, "ai_optimize_enabled"):
            self.settings.ai_optimize_enabled = bool(updated.ai_optimize_enabled)
            self.settings.ai_optimize_provider = getattr(
                updated, "ai_optimize_provider", self.settings.ai_optimize_provider
            )
            self.settings.ai_optimize_api_key = getattr(
                updated, "ai_optimize_api_key", self.settings.ai_optimize_api_key
            )
            self.settings.ai_optimize_model = getattr(
                updated, "ai_optimize_model", self.settings.ai_optimize_model
            )
        self.store.save_settings(self.settings)
        if self._settings_dialog is not None:
            self._settings_dialog.sync_settings(self.settings)

    def _on_subtitle_files_downloaded(self, paths: list[Path]) -> None:
        if not paths:
            return
        # Prefer the learning language's SRT/ASS first when multiple files came from a ZIP.
        pref = str(getattr(self.settings, "learning_language", "auto") or "auto").lower()
        preferred_tags = (
            ("ja", "jpn", "japanese", "日语", "日字", "日本語")
            if pref == "ja"
            else ("en", "eng", "english", "英", "双语", "bilingual")
        )
        best = paths[0]
        for p in paths:
            low = p.name.lower()
            if any(f".{tag}." in low or f".{tag}" in low or f"_{tag}" in low for tag in preferred_tags):
                best = p
                break
            if any(tag in low for tag in preferred_tags):
                best = p
                break
        for p in paths:
            if p != best:
                try:
                    cues = load_subtitle_file(p)
                    if cues:
                        self._tracks.append(
                            SubtitleTrack(
                                track_id=f"file:{p.resolve()}",
                                title=f"在线 · {p.name}",
                                language=detect_language_from_cues(cues),
                                source="downloaded",
                                file_path=str(p.resolve()),
                                cues=cues,
                            )
                        )
                except Exception:
                    pass
        if self.load_external_subtitle(best, source="downloaded"):
            self._maybe_enable_bilingual_cn()

    def _maybe_enable_bilingual_cn(self) -> None:
        """Auto-show the Chinese line when a downloaded subtitle is genuinely bilingual."""
        if not self._cues or self.settings.show_line_translation:
            return
        if bilingual_cue_ratio(self._cues) < 0.45:
            return
        self.settings.show_line_translation = True
        self._apply_settings()
        if self._settings_dialog is not None:
            self._settings_dialog.sync_settings(self.settings)
        lang_label = "中日双语" if self._subtitle_lang == "ja" else "中英双语"
        self._sidebar.set_cues(self._cues, f"已加载 {len(self._cues)} 句 · {lang_label}（已自动开启中文）")
        self._sync_subtitle()

    def _rescan_all_tracks(self) -> None:
        if not self._video_path:
            return
        local = discover_local_subtitles(self._video_path)
        embedded = extract_mkv_text_subtitles(self._video_path)
        existing_ids = {t.track_id for t in self._tracks}
        for tr in local + embedded:
            if tr.track_id not in existing_ids:
                self._tracks.append(tr)
                existing_ids.add(tr.track_id)
        if self._current_track_idx < 0:
            self._select_best_track()
        else:
            self._sidebar.set_tracks(self._tracks, self._current_track_idx)

    def _seek_from_studio(self, ms: int) -> None:
        self._pending_resume_pos_ms = 0
        self._video_widget.seek_ms(ms, exact=True)
        self._save_current_video_state(force=True, position_ms=ms)

    def open_settings_dialog(self, tab_idx: int = 0) -> None:
        if self._settings_dialog is None:
            self._settings_dialog = SettingsVocabDialog(
                settings=self.settings,
                get_vocab=lambda: self.vocab_list,
                initial_tab=tab_idx,
                parent=self,
                probe_translations=self.dict_service.probe_translation_providers,
            )
            self._settings_dialog.settings_changed.connect(self._on_settings_dialog_changed)
            self._settings_dialog.reset_sub_pos_requested.connect(self._overlay.reset_position)
            self._settings_dialog.pronounce_word_requested.connect(lambda w: self._pronounce_text(w, ""))
            self._settings_dialog.vocab_removed.connect(self._remove_vocab_word)
        else:
            self._settings_dialog.sync_settings(self.settings)
            self._settings_dialog._tabs.setCurrentIndex(tab_idx)
            self._settings_dialog.refresh_vocab()

        self._settings_dialog.show()
        self._settings_dialog.raise_()
        self._settings_dialog.activateWindow()

    # -------------------- Fullscreen, Drag&Drop, Keyboard Events --------------------
    def _set_fullscreen_ctrl_bar_compact(self, compact: bool) -> None:
        self._btn_row_widget.setVisible(not compact)
        if compact:
            self._ctrl_bar.setStyleSheet(
                "QFrame { background-color: rgba(16, 21, 34, 0.84); border-top: 1px solid rgba(148, 163, 184, 0.22); }"
            )
            self._ctrl_lay.setContentsMargins(14, 2, 14, 2)
            self._ctrl_lay.setSpacing(0)
            self._seek_slider.setFixedHeight(14)
            self._seek_slider.setStyleSheet(
                "QSlider::groove:horizontal { height: 3px; background: rgba(148, 163, 184, 0.28); border-radius: 1px; }"
                "QSlider::sub-page:horizontal { background: #38bdf8; border-radius: 1px; }"
                "QSlider::handle:horizontal { background: #f8fafc; border: 1.5px solid #38bdf8; "
                "width: 10px; height: 10px; margin: -4px 0; border-radius: 5px; }"
            )
            self._time_lbl.setStyleSheet("font-family: Consolas; font-size: 11px; color: #cbd5e1; background: transparent;")
        else:
            self._ctrl_bar.setStyleSheet(
                "QFrame { background-color: #101522; border-top: 1px solid rgba(148, 163, 184, 0.18); }"
                "QPushButton { padding: 5px 8px; }"
            )
            self._ctrl_lay.setContentsMargins(12, 6, 12, 8)
            self._ctrl_lay.setSpacing(6)
            self._seek_slider.setMinimumHeight(0)
            self._seek_slider.setMaximumHeight(16777215)
            self._seek_slider.setStyleSheet("")
            self._time_lbl.setStyleSheet("font-family: Consolas; font-size: 12px; color: #cbd5e1;")

    def _position_fullscreen_ctrl_bar(self) -> None:
        if not self._is_fullscreen:
            return
        central = self.centralWidget()
        if central is None or central.width() <= 0 or central.height() <= 0:
            return
        bar_h = max(18, self._ctrl_bar.sizeHint().height())
        self._ctrl_bar.setGeometry(0, central.height() - bar_h, central.width(), bar_h)
        self._ctrl_bar.raise_()
        if self._tooltip_visible:
            self._tooltip.raise_()

    def _position_fullscreen_top_bar(self) -> None:
        if not self._is_fullscreen:
            return
        central = self.centralWidget()
        if central is None or central.width() <= 0 or central.height() <= 0:
            return
        self._fs_top_bar.setGeometry(0, 0, central.width(), FULLSCREEN_TOP_BAR_HEIGHT)
        self._fs_top_bar.raise_()
        if self._tooltip_visible:
            self._tooltip.raise_()

    def _show_fullscreen_top_bar(self) -> None:
        """Reveal the floating fullscreen title bar and restart its auto-hide timer."""
        if not self._is_fullscreen or self._is_closing:
            return
        if not self._fs_top_bar.isVisible():
            self._fs_top_bar.show()
        self._position_fullscreen_top_bar()
        self._update_fs_clock()
        title = self.windowTitle()
        buttons_w = self._fs_top_minimize.width() + self._fs_top_restore.width() + self._fs_top_close.width()
        clock_w = self._fs_top_clock.sizeHint().width() + 12
        avail_w = max(0, self._fs_top_bar.width() - buttons_w - clock_w - 28)
        self._fs_top_title.setText(self._fs_top_title.fontMetrics().elidedText(title, Qt.TextElideMode.ElideRight, avail_w))
        self._fs_top_title.setToolTip(title)
        self._fs_top_hide_timer.start(FULLSCREEN_CTRL_HIDE_DELAY_MS)

    def _cursor_is_near_top_edge(self, global_pos: QPoint) -> bool:
        if not self.isVisible():
            return False
        local = self.mapFromGlobal(global_pos)
        return self.rect().contains(local) and local.y() <= FULLSCREEN_TOP_REVEAL_MARGIN

    def _cursor_is_over_fullscreen_top_bar(self) -> bool:
        if not self._fs_top_bar.isVisible():
            return False
        return self._fs_top_bar.rect().contains(self._fs_top_bar.mapFromGlobal(QCursor.pos()))

    def _on_fs_top_hide_timeout(self) -> None:
        if not self._is_fullscreen or self._is_closing:
            return
        # Keep the bar up while the pointer rests on it so the close button stays clickable.
        if self._cursor_is_over_fullscreen_top_bar():
            self._fs_top_hide_timer.start(FULLSCREEN_CTRL_HIDE_DELAY_MS)
            return
        self._fs_top_bar.hide()

    def _apply_windows_non_exclusive_fullscreen(self) -> None:
        """Prevent Windows DWM/OpenGL exclusive fullscreen flip black flashes on tooltip/overlay updates."""
        if sys.platform != "win32" or not self._is_fullscreen:
            return
        try:
            hwnd = int(self.winId())
            if not hwnd:
                return
            user32 = ctypes.windll.user32

            class _MONITORINFO(ctypes.Structure):
                _fields_ = [
                    ("cbSize", wintypes.DWORD),
                    ("rcMonitor", wintypes.RECT),
                    ("rcWork", wintypes.RECT),
                    ("dwFlags", wintypes.DWORD),
                ]

            rect = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                return
            mi = _MONITORINFO()
            mi.cbSize = ctypes.sizeof(_MONITORINFO)
            hmon = user32.MonitorFromWindow(hwnd, 2)  # MONITOR_DEFAULTTONEAREST
            if not hmon or not user32.GetMonitorInfoW(hmon, ctypes.byref(mi)):
                return
            mon = mi.rcMonitor
            if (rect.left, rect.top, rect.right, rect.bottom) == (mon.left, mon.top, mon.right, mon.bottom):
                user32.SetWindowPos(
                    hwnd,
                    0,
                    mon.left,
                    mon.top,
                    mon.right - mon.left,
                    (mon.bottom - mon.top) + 1,
                    0x0004 | 0x0010,  # SWP_NOZORDER | SWP_NOACTIVATE
                )
        except Exception:
            pass

    def _capture_win32_style(self) -> int | None:
        if sys.platform != "win32":
            return None
        try:
            hwnd = int(self.winId())
            return int(ctypes.windll.user32.GetWindowLongW(hwnd, -16)) if hwnd else None
        except Exception:
            return None

    def _restore_win32_style(self, style: int | None) -> None:
        if sys.platform != "win32" or style is None:
            return
        try:
            hwnd = int(self.winId())
            if not hwnd:
                return
            user32 = ctypes.windll.user32
            user32.SetWindowLongW(hwnd, -16, style)
            user32.SetWindowPos(hwnd, 0, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
        except Exception:
            pass

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._is_fullscreen:
            self._apply_windows_non_exclusive_fullscreen()
            self._position_fullscreen_ctrl_bar()
            self._position_fullscreen_top_bar()

    def _show_fullscreen_ctrl_bar(self) -> None:
        """Reveal the floating playback progress bar in fullscreen and restart its auto-hide timer."""
        if not self._is_fullscreen or self._is_closing:
            return
        if not self._ctrl_bar.isVisible():
            self._position_fullscreen_ctrl_bar()
            self._ctrl_bar.show()
        self._position_fullscreen_ctrl_bar()
        if self._tooltip_visible:
            self._tooltip.raise_()
        self._reset_fs_ctrl_hide_timer()

    def _is_cursor_inside_window(self, global_pos: QPoint) -> bool:
        if not self.isVisible():
            return False
        return self.rect().contains(self.mapFromGlobal(global_pos))

    def _set_fullscreen_cursor_hidden(self, hidden: bool) -> None:
        if hidden:
            if self._fs_cursor_hidden:
                return
            self._fs_cursor_hidden = True
            self.setCursor(Qt.CursorShape.BlankCursor)
            app = QApplication.instance()
            if app is not None:
                app.setOverrideCursor(Qt.CursorShape.BlankCursor)
        else:
            if not self._fs_cursor_hidden:
                return
            self._fs_cursor_hidden = False
            app = QApplication.instance()
            if app is not None and app.overrideCursor() is not None:
                app.restoreOverrideCursor()
            self.unsetCursor()

    def _reset_fs_cursor_hide_timer(self) -> None:
        if self._is_fullscreen and not self._is_closing:
            self._fs_cursor_hide_timer.start(FULLSCREEN_CURSOR_HIDE_DELAY_MS)

    def _wake_fullscreen_cursor(self) -> None:
        self._set_fullscreen_cursor_hidden(False)
        self._reset_fs_cursor_hide_timer()

    def _has_blocking_fullscreen_interaction(self) -> bool:
        return bool(
            self._slider_dragging
            or self._speed_combo.view().isVisible()
            or self._overlay.is_dragging()
            or self._cursor_is_over_fullscreen_top_bar()
            or QApplication.activePopupWidget() is not None
            or QApplication.activeModalWidget() is not None
        )

    def _reset_fs_ctrl_hide_timer(self) -> None:
        if self._is_fullscreen:
            self._fs_ctrl_hide_timer.start(FULLSCREEN_CTRL_HIDE_DELAY_MS)

    def _schedule_fs_ctrl_hide_if_idle(self) -> None:
        if (
            self._ctrl_bar.isVisible()
            and not self._slider_dragging
            and not self._speed_combo.view().isVisible()
            and not self._fs_ctrl_hide_timer.isActive()
        ):
            self._reset_fs_ctrl_hide_timer()

    def _handle_fullscreen_mouse_move(self, global_pos: QPoint) -> None:
        if not self._is_fullscreen:
            return
        if self._last_fs_mouse_global_pos == global_pos:
            return
        self._last_fs_mouse_global_pos = global_pos
        self._wake_fullscreen_cursor()
        # Any mouse movement in fullscreen reveals the playback progress bar; it auto-hides after idling.
        self._show_fullscreen_ctrl_bar()
        # The floating title bar (with the close button) only drops in near the top edge.
        if self._cursor_is_near_top_edge(global_pos):
            self._show_fullscreen_top_bar()
        elif self._fs_top_bar.isVisible():
            self._fs_top_hide_timer.start(FULLSCREEN_TOP_LEAVE_HIDE_DELAY_MS)

    def _on_fs_ctrl_hide_timeout(self) -> None:
        if not self._is_fullscreen:
            return
        if self._slider_dragging or self._speed_combo.view().isVisible():
            self._reset_fs_ctrl_hide_timer()
            return
        self._last_fs_mouse_global_pos = QCursor.pos()
        self._ctrl_bar.hide()
        self._seek_hint.hide()

    def _on_fs_cursor_hide_timeout(self) -> None:
        if not self._is_fullscreen or self._is_closing or not self.isActiveWindow():
            return
        if self._has_blocking_fullscreen_interaction():
            self._reset_fs_cursor_hide_timer()
            return
        global_pos = QCursor.pos()
        if not self._is_cursor_inside_window(global_pos):
            return
        self._last_fs_mouse_global_pos = global_pos
        self._set_fullscreen_cursor_hidden(True)

    def toggle_fullscreen(self) -> None:
        self._brightness_popup.hide()
        if not self._is_fullscreen:
            self._was_maximized_before_fs = self.isMaximized()
            self._fs_pre_normal_geom = None if self._was_maximized_before_fs else QRect(self.geometry())
            self._fs_pre_win32_style = self._capture_win32_style()
            self._is_fullscreen = True
            self._fs_sidebar_visible = False
            self._last_fs_mouse_global_pos = QCursor.pos()
            self._set_fullscreen_cursor_hidden(False)
            self._fs_top_hide_timer.stop()
            self._fs_top_bar.hide()
            self.menuBar().hide()
            self._btn_fs.setText("⛶ 退出全屏")
            self._main_lay.removeWidget(self._ctrl_bar)
            self._set_fullscreen_ctrl_bar_compact(True)
            self._ctrl_bar.show()
            self._apply_settings()
            self.showFullScreen()
            self._apply_windows_non_exclusive_fullscreen()
            self._position_fullscreen_ctrl_bar()
            self._position_fullscreen_top_bar()
            self._reset_fs_ctrl_hide_timer()
            self._reset_fs_cursor_hide_timer()
            self._update_fs_clock()
            self._fs_clock_timer.start()
        else:
            self._is_fullscreen = False
            self._fs_ctrl_hide_timer.stop()
            self._fs_cursor_hide_timer.stop()
            self._fs_top_hide_timer.stop()
            self._fs_clock_timer.stop()
            self._fs_top_bar.hide()
            self._set_fullscreen_cursor_hidden(False)
            self._last_fs_mouse_global_pos = None
            self.menuBar().show()
            self._btn_fs.setText("⛶ 全屏")
            self._set_fullscreen_ctrl_bar_compact(False)
            if self._main_lay.indexOf(self._ctrl_bar) < 0:
                self._main_lay.addWidget(self._ctrl_bar)
            self._ctrl_bar.show()
            self._apply_settings()
            self._restore_win32_style(self._fs_pre_win32_style)
            self._fs_pre_win32_style = None
            if self._was_maximized_before_fs:
                self.showMaximized()
            else:
                self.showNormal()
                if self._fs_pre_normal_geom is not None:
                    self.setGeometry(self._fs_pre_normal_geom)
            self._fs_pre_normal_geom = None
        self._overlay.reposition()

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()

    def dropEvent(self, event: QDropEvent) -> None:
        urls = event.mimeData().urls()
        if not urls:
            return
        for url in urls:
            local_path = Path(url.toLocalFile())
            if not local_path.is_file():
                continue
            ext = local_path.suffix.lower()
            if is_media_path(local_path):
                self.open_video_file(local_path)
            elif ext in SUBTITLE_EXTENSIONS or ext in LYRIC_EXTENSIONS:
                self.load_external_subtitle(local_path)

    def eventFilter(self, obj, event: QEvent) -> bool:
        if self._is_closing:
            return False
        if self._fs_cursor_hidden and isinstance(obj, QWidget) and obj.window() is not self:
            if event.type() in (
                QEvent.Type.MouseMove,
                QEvent.Type.HoverMove,
                QEvent.Type.Enter,
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
                QEvent.Type.Wheel,
            ):
                self._set_fullscreen_cursor_hidden(False)
                self._fs_cursor_hide_timer.stop()
        if self._is_fullscreen:
            if (
                (event.type() == QEvent.Type.MouseMove and isinstance(event, QMouseEvent))
                or (event.type() == QEvent.Type.HoverMove and isinstance(event, QHoverEvent))
            ):
                if isinstance(obj, QWidget) and obj.window() is self:
                    self._handle_fullscreen_mouse_move(event.globalPosition().toPoint())
            elif event.type() in (
                QEvent.Type.MouseButtonPress,
                QEvent.Type.MouseButtonDblClick,
                QEvent.Type.Wheel,
            ):
                if isinstance(obj, QWidget) and obj.window() is self:
                    self._wake_fullscreen_cursor()
                    self._show_fullscreen_ctrl_bar()
            elif event.type() == QEvent.Type.MouseButtonRelease:
                if isinstance(obj, QWidget) and obj.window() is self:
                    self._reset_fs_cursor_hide_timer()
            elif event.type() == QEvent.Type.WindowDeactivate and obj is self:
                self._set_fullscreen_cursor_hidden(False)
                self._fs_cursor_hide_timer.stop()
                self._last_fs_mouse_global_pos = None
            elif event.type() == QEvent.Type.WindowActivate and obj is self:
                self._last_fs_mouse_global_pos = QCursor.pos()
                self._reset_fs_cursor_hide_timer()
            elif event.type() == QEvent.Type.Leave and obj is self:
                self._schedule_fs_ctrl_hide_if_idle()
                if not self._is_cursor_inside_window(QCursor.pos()):
                    self._set_fullscreen_cursor_hidden(False)
                    self._fs_cursor_hide_timer.stop()
                    self._fs_top_hide_timer.stop()
                    self._fs_top_bar.hide()
                    self._last_fs_mouse_global_pos = None

        if event.type() == QEvent.Type.MouseButtonPress:
            me = event
            if isinstance(me, QMouseEvent):
                if self._tooltip_visible:
                    gp = me.globalPosition().toPoint()
                    local_tt = self._tooltip.mapFromGlobal(gp)
                    if not self._tooltip.rect().contains(local_tt):
                        w = QApplication.widgetAt(gp)
                        is_sidebar_viewport = w is self._sidebar._list_view.viewport()
                        is_word_label = bool(getattr(w, "word", ""))
                        if not is_sidebar_viewport and not is_word_label:
                            stage_hit = (
                                me.button() == Qt.MouseButton.LeftButton
                                and isinstance(obj, QWidget)
                                and (obj is self._stage or self._stage.isAncestorOf(obj))
                            )
                            self._tooltip_dismissed_on_press = stage_hit
                            self._tooltip_dismissed_was_auto_paused = bool(
                                stage_hit and (self._paused_by_hover or self._paused_by_click)
                            )
                            self._hide_tooltip(resume=False)
                elif obj is not self._stage or me.button() != Qt.MouseButton.LeftButton:
                    self._tooltip_dismissed_on_press = False
                    self._tooltip_dismissed_was_auto_paused = False

        if event.type() == QEvent.Type.KeyPress and self.isActiveWindow():
            ke = event
            if isinstance(ke, QKeyEvent):
                focus_w = QApplication.focusWidget()
                if isinstance(focus_w, (QLineEdit, QTextEdit, QPlainTextEdit, QAbstractSpinBox)):
                    return super().eventFilter(obj, event)
                if ke.modifiers() & (
                    Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.AltModifier
                    | Qt.KeyboardModifier.MetaModifier
                ):
                    return super().eventFilter(obj, event)

                key = ke.key()
                if key == Qt.Key.Key_Escape:
                    if self._tooltip_visible:
                        self._hide_tooltip(resume=True)
                        return True
                    if self._is_fullscreen:
                        self.toggle_fullscreen()
                        return True
                elif key == Qt.Key.Key_R and self._tooltip_visible:
                    self._toggle_save_word(self._tooltip.current_word())
                    return True
                elif key == Qt.Key.Key_Space:
                    self._toggle_play_pause()
                    return True
                elif key == Qt.Key.Key_F:
                    self.toggle_fullscreen()
                    return True
                elif key == Qt.Key.Key_T:
                    self.toggle_sidebar()
                    return True
                elif key == Qt.Key.Key_Left:
                    self._pending_resume_pos_ms = 0
                    self._video_widget.seek_relative_sec(-5.0)
                    self._save_current_video_state(force=True)
                    return True
                elif key == Qt.Key.Key_Right:
                    self._pending_resume_pos_ms = 0
                    self._video_widget.seek_relative_sec(5.0)
                    self._save_current_video_state(force=True)
                    return True
                elif key == Qt.Key.Key_Up:
                    if ke.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        if not self._is_audio_only:
                            self._brightness_slider.setValue(min(100, self._brightness_slider.value() + 5))
                    else:
                        self._vol_slider.setValue(min(130, self._vol_slider.value() + 5))
                    return True
                elif key == Qt.Key.Key_Down:
                    if ke.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                        if not self._is_audio_only:
                            self._brightness_slider.setValue(max(-100, self._brightness_slider.value() - 5))
                    else:
                        self._vol_slider.setValue(max(0, self._vol_slider.value() - 5))
                    return True
                elif key == Qt.Key.Key_BracketLeft:
                    self._quick_shift_cues(-100)
                    return True
                elif key == Qt.Key.Key_BracketRight:
                    self._quick_shift_cues(100)
                    return True
                elif self.settings.enabled and self.settings.keyboard_shortcuts:
                    if key == Qt.Key.Key_A:
                        self.jump_cue("a")
                        return True
                    if key == Qt.Key.Key_S:
                        self.jump_cue("s")
                        return True
                    if key == Qt.Key.Key_D:
                        self.jump_cue("d")
                        return True

        return super().eventFilter(obj, event)

    def changeEvent(self, event) -> None:
        # A custom ToolTip window is not auto-hidden by Qt when the app loses focus.
        if event.type() == QEvent.Type.ActivationChange and not self.isActiveWindow():
            self._hide_seek_hint_safely()
        super().changeEvent(event)

    def hideEvent(self, event) -> None:
        self._hide_seek_hint_safely()
        super().hideEvent(event)

    def _hide_seek_hint_safely(self) -> None:
        hint = getattr(self, "_seek_hint", None)
        if hint is None:
            return
        try:
            hint.hide()
        except RuntimeError:
            # Qt may already have deleted the tooltip during window teardown.
            pass

    def closeEvent(self, event) -> None:
        self._is_closing = True
        self._brightness_popup.hide()
        self._hide_seek_hint_safely()
        self._startup_video_timer.stop()
        self._hover_intent_timer.stop()
        self._hide_tooltip_timer.stop()
        self._fs_ctrl_hide_timer.stop()
        self._fs_cursor_hide_timer.stop()
        self._fs_top_hide_timer.stop()
        self._fs_top_bar.hide()
        self._set_fullscreen_cursor_hidden(False)
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._save_current_video_state(force=True)
        sub_dialog = getattr(self, "_sub_dialog", None)
        if sub_dialog is not None:
            sub_dialog.shutdown()
        self.speaker.stop()
        self._video_widget.cleanup()
        super().closeEvent(event)
