"""Main application window combining libmpv video, interactive overlay, dictionary card, and sidebar."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QDragEnterEvent, QDropEvent, QKeyEvent, QMouseEvent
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
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor.audio.speaker import PronunciationPlayer
from local_language_reactor.config import APP_NAME, AppSettings, LocalStore, get_font_family
from local_language_reactor.dictionary.service import DictionaryService, WordEntry
from local_language_reactor.player.controller import find_cue_index_at, find_navigation_target
from local_language_reactor.player.engine import MpvVideoWidget
from local_language_reactor.subtitles.calibrator import align_cue_to_time, clone_cues, shift_cues
from local_language_reactor.subtitles.extract import extract_mkv_text_subtitles
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleTrack
from local_language_reactor.subtitles.parser import SUBTITLE_EXTENSIONS, discover_local_subtitles, load_subtitle_file
from local_language_reactor.ui.overlay import SubtitleOverlay
from local_language_reactor.ui.settings_dialog import SettingsVocabDialog
from local_language_reactor.ui.sidebar import TranscriptSidebar, format_timestamp
from local_language_reactor.ui.subtitle_dialog import SubtitleStudioDialog
from local_language_reactor.ui.tooltip import DictionaryTooltip

VIDEO_EXTENSIONS = {
    ".mp4",
    ".mkv",
    ".avi",
    ".mov",
    ".webm",
    ".flv",
    ".wmv",
    ".m4v",
    ".ts",
    ".mts",
    ".mpg",
    ".mpeg",
    ".rmvb",
}


class VideoStage(QWidget):
    """Container holding MpvVideoWidget and the floating SubtitleOverlay."""

    resized = Signal()
    double_clicked = Signal()

    def __init__(self, video_widget: MpvVideoWidget, overlay: SubtitleOverlay, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.video_widget = video_widget
        self.overlay = overlay
        lay = QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        lay.addWidget(video_widget)
        overlay.setParent(self)
        overlay.raise_()

        self._empty_banner = QLabel(
            "拖入本地视频文件（MP4 / MKV / AVI / MOV 等）开始播放\n"
            "也可直接拖入 .srt / .ass / .vtt 字幕，或使用菜单「字幕 → 搜索并下载字幕」",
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
        self._empty_banner.setVisible(not has_video)
        self._center_empty_banner()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        self._center_empty_banner()

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._center_empty_banner()
        self.overlay.reposition()
        self.resized.emit()

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self.double_clicked.emit()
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
    _line_tx_done = Signal(str, str)  # en_text, cn_text
    _embedded_scan_done = Signal(str, list)  # video_path, list[SubtitleTrack]

    def __init__(self, initial_video: str = "") -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1320, 780)
        self.setAcceptDrops(True)

        self.store = LocalStore()
        self.settings: AppSettings = self.store.load_settings()
        self.vocab_list: list[dict] = self.store.load_vocab()
        self.saved_words: set[str] = {str(v.get("word", "")).lower() for v in self.vocab_list if v.get("word")}

        self.dict_service = DictionaryService(self.store)
        self.speaker = PronunciationPlayer(self.store.data_dir, self)

        # Playback & subtitle state
        self._video_path = ""
        self._video_duration_ms = 0
        self._video_pos_ms = 0
        self._tracks: list[SubtitleTrack] = []
        self._current_track_idx = -1
        self._orig_cues: list[SubtitleCue] = []
        self._cues: list[SubtitleCue] = []
        self._start_times: list[int] = []
        self._active_cue_idx = -1
        self._mpv_sub_fallback = ""
        self._line_translations: dict[str, str] = {}
        self._pending_line_tx: set[str] = set()

        # Tooltip & auto-pause state
        self._tooltip_visible = False
        self._tooltip_pinned = False
        self._paused_by_hover = False
        self._paused_by_click = False
        self._lookup_seq = 0
        self._tooltip_anchor_rect = QRect()
        self._hover_word_args: tuple[str, str, str, QRect] | None = None
        self._slider_dragging = False
        self._is_fullscreen = False
        self._was_maximized_before_fs = False
        self._fs_sidebar_visible = False
        self._sub_dialog: SubtitleStudioDialog | None = None
        self._settings_dialog: SettingsVocabDialog | None = None

        self._hover_intent_timer = QTimer(self)
        self._hover_intent_timer.setSingleShot(True)
        self._hover_intent_timer.timeout.connect(self._fire_hover_lookup)

        self._hide_tooltip_timer = QTimer(self)
        self._hide_tooltip_timer.setSingleShot(True)
        self._hide_tooltip_timer.timeout.connect(self._on_hide_timer_timeout)

        self._build_ui()
        self._build_menu()
        self._connect_signals()
        self._apply_settings()

        QApplication.instance().installEventFilter(self)

        if initial_video and Path(initial_video).is_file():
            QTimer.singleShot(120, lambda: self.open_video_file(initial_video))

    # -------------------- UI Construction --------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(0, 0, 0, 0)
        main_lay.setSpacing(0)

        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setHandleWidth(2)

        self._video_widget = MpvVideoWidget()
        self._overlay = SubtitleOverlay()
        self._stage = VideoStage(self._video_widget, self._overlay)
        self._stage.setMinimumWidth(480)

        self._sidebar = TranscriptSidebar()

        self._splitter.addWidget(self._stage)
        self._splitter.addWidget(self._sidebar)
        self._splitter.setStretchFactor(0, 1)
        self._splitter.setStretchFactor(1, 0)
        self._splitter.setSizes([940, 380])
        main_lay.addWidget(self._splitter, 1)

        # Control bar
        self._ctrl_bar = QFrame()
        self._ctrl_bar.setStyleSheet(
            "QFrame { background-color: #101522; border-top: 1px solid rgba(148, 163, 184, 0.18); }"
            "QPushButton { padding: 5px 8px; }"
        )
        ctrl_lay = QVBoxLayout(self._ctrl_bar)
        ctrl_lay.setContentsMargins(12, 6, 12, 8)
        ctrl_lay.setSpacing(6)

        # Seek row
        seek_row = QHBoxLayout()
        seek_row.setSpacing(10)
        self._time_lbl = QLabel("00:00 / 00:00")
        self._time_lbl.setStyleSheet("font-family: Consolas; font-size: 12px; color: #cbd5e1;")
        self._seek_slider = QSlider(Qt.Orientation.Horizontal)
        self._seek_slider.setRange(0, 0)
        seek_row.addWidget(self._seek_slider, 1)
        seek_row.addWidget(self._time_lbl)
        ctrl_lay.addLayout(seek_row)

        # Buttons row
        btn_row = QHBoxLayout()
        btn_row.setSpacing(5)

        self._btn_play = QPushButton("▶ 播放")
        self._btn_play.setObjectName("primaryBtn")
        self._btn_prev_cue = QPushButton("⏮ 上一句 (A)")
        self._btn_rep_cue = QPushButton("↺ 重播 (S)")
        self._btn_next_cue = QPushButton("下一句 (D) ⏭")

        btn_row.addWidget(self._btn_play)
        btn_row.addWidget(self._btn_prev_cue)
        btn_row.addWidget(self._btn_rep_cue)
        btn_row.addWidget(self._btn_next_cue)

        btn_row.addSpacing(8)
        self._speed_combo = QComboBox()
        for spd in (0.5, 0.75, 1.0, 1.25, 1.5, 2.0):
            self._speed_combo.addItem(f"{spd:g}x", spd)
        self._speed_combo.setCurrentIndex(2)
        btn_row.addWidget(QLabel("倍速"))
        btn_row.addWidget(self._speed_combo)

        btn_row.addSpacing(8)
        btn_row.addWidget(QLabel("音量"))
        self._vol_slider = QSlider(Qt.Orientation.Horizontal)
        self._vol_slider.setRange(0, 130)
        self._vol_slider.setFixedWidth(90)
        self._vol_slider.setValue(self.settings.volume)
        btn_row.addWidget(self._vol_slider)

        btn_row.addStretch(1)

        self._btn_open = QPushButton("📂 打开视频")
        self._btn_sub_search = QPushButton("🔍 搜索/加载字幕")
        self._btn_sub_cal = QPushButton("⏱ 校准字幕")
        self._btn_lr_toggle = QPushButton("LR 字幕: 开")
        self._btn_sidebar = QPushButton("◫ 侧边栏: 开")
        self._btn_sidebar.setToolTip("打开 / 关闭右侧字幕侧边栏 (快捷键: T)")
        self._btn_vocab = QPushButton("★ 生词本")
        self._btn_settings = QPushButton("⚙ 设置")
        self._btn_fs = QPushButton("⛶ 全屏")

        for b in (
            self._btn_open,
            self._btn_sub_search,
            self._btn_sub_cal,
            self._btn_lr_toggle,
            self._btn_sidebar,
            self._btn_vocab,
            self._btn_settings,
            self._btn_fs,
        ):
            btn_row.addWidget(b)

        ctrl_lay.addLayout(btn_row)
        main_lay.addWidget(self._ctrl_bar)

        # Floating dictionary tooltip mounted on MainWindow so it never clips between stage and sidebar
        self._tooltip = DictionaryTooltip(self)

    def _build_menu(self) -> None:
        mb = self.menuBar()

        file_menu = mb.addMenu("文件(&F)")
        act_open = QAction("打开视频文件...", self)
        act_open.setShortcut("Ctrl+O")
        act_open.triggered.connect(self._browse_open_video)
        file_menu.addAction(act_open)

        self._recent_menu = file_menu.addMenu("最近播放")
        self._rebuild_recent_menu()

        act_load_sub = QAction("加载本地字幕文件...", self)
        act_load_sub.setShortcut("Ctrl+L")
        act_load_sub.triggered.connect(self._browse_open_subtitle)
        file_menu.addAction(act_load_sub)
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

    def _connect_signals(self) -> None:
        # Video engine
        self._video_widget.position_changed.connect(self._on_video_position)
        self._video_widget.duration_changed.connect(self._on_video_duration)
        self._video_widget.pause_changed.connect(self._on_video_pause_changed)
        self._video_widget.mpv_sub_text_changed.connect(self._on_mpv_sub_fallback)
        self._stage.double_clicked.connect(self.toggle_fullscreen)

        # Control bar
        self._btn_play.clicked.connect(self._toggle_play_pause)
        self._btn_prev_cue.clicked.connect(lambda: self.jump_cue("a"))
        self._btn_rep_cue.clicked.connect(lambda: self.jump_cue("s"))
        self._btn_next_cue.clicked.connect(lambda: self.jump_cue("d"))
        self._speed_combo.currentIndexChanged.connect(self._on_speed_changed)
        self._vol_slider.valueChanged.connect(self._on_volume_changed)
        self._seek_slider.sliderPressed.connect(self._on_seek_pressed)
        self._seek_slider.sliderReleased.connect(self._on_seek_released)
        self._seek_slider.sliderMoved.connect(self._on_seek_moved)

        self._btn_open.clicked.connect(self._browse_open_video)
        self._btn_sub_search.clicked.connect(lambda: self.open_subtitle_studio(0))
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
        self._sidebar.close_requested.connect(self.toggle_sidebar)

        # Tooltip
        self._tooltip.hovered_changed.connect(self._on_tooltip_hover_changed)
        self._tooltip.pronounce_requested.connect(self._pronounce_text)
        self._tooltip.toggle_save_requested.connect(self._toggle_save_word)
        self._tooltip.close_requested.connect(lambda: self._hide_tooltip(resume=True))

        # Background workers
        self._dict_lookup_done.connect(self._on_dict_lookup_done)
        self._line_tx_done.connect(self._on_line_tx_done)
        self._embedded_scan_done.connect(self._on_embedded_scan_done)

    # -------------------- Video & Subtitle Loading --------------------
    def _browse_open_video(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开本地视频文件",
            self.settings.last_open_dir or "",
            "视频文件 (*.mp4 *.mkv *.avi *.mov *.webm *.flv *.wmv *.m4v *.ts *.rmvb);;所有文件 (*.*)",
        )
        if path:
            self.open_video_file(path)

    def _browse_open_subtitle(self) -> None:
        start_dir = str(Path(self._video_path).parent) if self._video_path else (self.settings.last_open_dir or "")
        path, _ = QFileDialog.getOpenFileName(
            self,
            "打开本地字幕文件",
            start_dir,
            "字幕文件 (*.srt *.ass *.ssa *.vtt *.sub);;所有文件 (*.*)",
        )
        if path:
            self.load_external_subtitle(path)
        else:
            # Restore combo selection if user cancelled "<打开本地字幕文件...>"
            self._sidebar.set_tracks(self._tracks, self._current_track_idx)

    def open_video_file(self, path: str | Path) -> None:
        vp = Path(path)
        if not vp.is_file():
            QMessageBox.warning(self, "文件不存在", f"找不到视频文件:\n{vp}")
            return

        resolved = str(vp.resolve())
        self._video_path = resolved
        self.settings.last_open_dir = str(vp.parent)
        recent = [resolved] + [p for p in self.settings.recent_files if p != resolved]
        self.settings.recent_files = recent[:12]
        self.store.save_settings(self.settings)
        self._rebuild_recent_menu()

        self.setWindowTitle(f"{vp.name} - {APP_NAME}")
        self._stage.set_has_video(True)
        self._hide_tooltip(resume=False)

        self._tracks = []
        self._current_track_idx = -1
        self._orig_cues = []
        self._cues = []
        self._start_times = []
        self._active_cue_idx = -1
        self._mpv_sub_fallback = ""
        self._line_translations.clear()

        self._video_widget.load_video(resolved)
        self._video_widget.set_volume(self.settings.volume)
        self._video_widget.set_speed(self.settings.playback_speed)

        # Load matching local sidecar subtitles immediately
        self._tracks = discover_local_subtitles(resolved)
        self._select_best_track()

        # Scan embedded MKV/WebM text tracks asynchronously
        def _scan_embedded() -> None:
            embedded = extract_mkv_text_subtitles(resolved)
            self._embedded_scan_done.emit(resolved, embedded)

        threading.Thread(target=_scan_embedded, daemon=True).start()

    def _on_embedded_scan_done(self, video_path: str, embedded: list[SubtitleTrack]) -> None:
        if video_path != self._video_path or not embedded:
            return
        existing_ids = {t.track_id for t in self._tracks}
        for tr in embedded:
            if tr.track_id not in existing_ids:
                self._tracks.append(tr)
        if self._current_track_idx < 0:
            self._select_best_track()
        else:
            self._sidebar.set_tracks(self._tracks, self._current_track_idx)
        if self._sub_dialog and self._sub_dialog.isVisible():
            self._sub_dialog.refresh_state()

    def _select_best_track(self) -> None:
        if not self._tracks:
            self._current_track_idx = -1
            self._apply_cue_list([], status_text="未找到字幕（可点击「搜/下字幕」或拖入 .srt）")
            self._sidebar.set_tracks([], -1)
            return

        best_idx = 0
        for i, tr in enumerate(self._tracks):
            if tr.language in ("en", "eng", "bilingual"):
                best_idx = i
                break
        self._activate_track_index(best_idx)

    def _activate_track_index(self, idx: int) -> None:
        if not (0 <= idx < len(self._tracks)):
            return
        self._current_track_idx = idx
        tr = self._tracks[idx]
        self._orig_cues = clone_cues(tr.cues)
        self._apply_cue_list(clone_cues(tr.cues), status_text=f"已加载 {len(tr.cues)} 句 · {tr.title}")
        self._sidebar.set_tracks(self._tracks, idx)

    def load_external_subtitle(self, path: str | Path, source: str = "external") -> None:
        p = Path(path)
        try:
            cues = load_subtitle_file(p)
        except Exception as exc:
            QMessageBox.warning(self, "字幕解析失败", f"无法解析字幕文件 {p.name}:\n{exc}")
            return
        if not cues:
            QMessageBox.information(self, "提示", f"字幕文件 {p.name} 中未解析到有效台词。")
            return

        prefix = "在线 · " if source == "downloaded" else "本地 · "
        track = SubtitleTrack(
            track_id=f"file:{p.resolve()}",
            title=f"{prefix}{p.name}",
            language="en",
            source=source,
            file_path=str(p.resolve()),
            cues=cues,
        )
        # Replace existing track with same path or append
        for i, existing in enumerate(self._tracks):
            if existing.track_id == track.track_id:
                self._tracks[i] = track
                self._activate_track_index(i)
                return
        self._tracks.append(track)
        self._activate_track_index(len(self._tracks) - 1)

    def _apply_cue_list(self, cues: list[SubtitleCue], status_text: str | None = None) -> None:
        self._cues = cues
        self._start_times = [c.start_ms for c in cues]
        self._active_cue_idx = -1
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
    def _on_video_position(self, pos_ms: int) -> None:
        self._video_pos_ms = pos_ms
        if not self._slider_dragging:
            self._seek_slider.blockSignals(True)
            self._seek_slider.setValue(pos_ms)
            self._seek_slider.blockSignals(False)
        self._time_lbl.setText(f"{format_timestamp(pos_ms)} / {format_timestamp(self._video_duration_ms)}")
        self._sync_subtitle()

    def _on_video_duration(self, dur_ms: int) -> None:
        self._video_duration_ms = max(0, dur_ms)
        self._seek_slider.setRange(0, self._video_duration_ms)
        self._time_lbl.setText(f"{format_timestamp(self._video_pos_ms)} / {format_timestamp(self._video_duration_ms)}")

    def _on_video_pause_changed(self, paused: bool) -> None:
        self._btn_play.setText("▶ 播放" if paused else "⏸ 暂停")
        if not paused:
            self._paused_by_hover = False
            self._paused_by_click = False

    def _on_mpv_sub_fallback(self, text: str) -> None:
        self._mpv_sub_fallback = text
        if not self._cues:
            self._sync_subtitle()

    def _toggle_play_pause(self) -> None:
        if not self._video_path:
            return
        self._paused_by_hover = False
        self._paused_by_click = False
        self._video_widget.toggle_pause()

    def _on_seek_pressed(self) -> None:
        self._slider_dragging = True

    def _on_seek_moved(self, val: int) -> None:
        self._time_lbl.setText(f"{format_timestamp(val)} / {format_timestamp(self._video_duration_ms)}")

    def _on_seek_released(self) -> None:
        self._slider_dragging = False
        self._video_widget.seek_ms(self._seek_slider.value(), exact=False)

    def _on_speed_changed(self) -> None:
        spd = float(self._speed_combo.currentData() or 1.0)
        self.settings.playback_speed = spd
        self._video_widget.set_speed(spd)
        self.store.save_settings(self.settings)

    def _on_volume_changed(self, vol: int) -> None:
        self.settings.volume = vol
        self._video_widget.set_volume(vol)
        self.store.save_settings(self.settings)

    def _seek_to_cue_and_play(self, cue_idx: int) -> None:
        if 0 <= cue_idx < len(self._cues):
            self._video_widget.seek_ms(self._cues[cue_idx].start_ms + 10, exact=True)
            self._video_widget.set_paused(False)

    def jump_cue(self, action: str) -> None:
        """Jump to previous ('a'), repeat current ('s'), or next ('d') cue."""
        if not self._video_path or not self._cues:
            return
        now_ms = self._video_widget.get_position_ms()
        target_idx = find_navigation_target(self._cues, self._start_times, now_ms, action)
        if 0 <= target_idx < len(self._cues):
            self._video_widget.seek_ms(self._cues[target_idx].start_ms + 10, exact=True)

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
                if self.settings.show_line_translation and not cn:
                    self._request_line_translation(cue.text)
                if self.settings.show_line_translation:
                    for k in (1, 2):
                        if idx + k < len(self._cues):
                            nxt = self._cues[idx + k]
                            if not nxt.secondary_text and nxt.text not in self._line_translations:
                                self._request_line_translation(nxt.text)
                self._overlay.set_subtitle(cue.text, cn)
            else:
                self._overlay.set_subtitle("", "")
        elif self._mpv_sub_fallback:
            cn = self._line_translations.get(self._mpv_sub_fallback, "")
            if self.settings.show_line_translation and not cn:
                self._request_line_translation(self._mpv_sub_fallback)
            self._overlay.set_subtitle(self._mpv_sub_fallback, cn)
        else:
            self._overlay.set_subtitle("", "")

    def _request_line_translation(self, en_text: str) -> None:
        if not en_text or en_text in self._line_translations or en_text in self._pending_line_tx:
            return
        self._pending_line_tx.add(en_text)

        def _worker() -> None:
            tx = self.dict_service.translate_line(en_text)
            self._line_tx_done.emit(en_text, tx)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_line_tx_done(self, en_text: str, cn_text: str) -> None:
        self._pending_line_tx.discard(en_text)
        if cn_text:
            self._line_translations[en_text] = cn_text
            self._sidebar.set_line_translation(en_text, cn_text)
            self._sync_subtitle()

    # -------------------- Hover / Click Word Lookup & Tooltip --------------------
    def _on_word_hovered(self, word: str, display_word: str, context: str, global_rect: QRect) -> None:
        if not self.settings.enabled or self.settings.trigger_mode == "click":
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
        if not self._tooltip_pinned:
            self._hide_tooltip_timer.start(220)

    def _on_word_clicked(self, word: str, display_word: str, context: str, global_rect: QRect) -> None:
        if not self.settings.enabled:
            return
        self._hover_intent_timer.stop()
        self._hide_tooltip_timer.stop()
        self._show_word_tooltip(word, display_word, context, global_rect, pinned=True, pronounce=True)

    def _on_tooltip_hover_changed(self, inside: bool) -> None:
        if inside:
            self._hide_tooltip_timer.stop()
        elif not self._tooltip_pinned:
            self._hide_tooltip_timer.start(220)

    def _on_hide_timer_timeout(self) -> None:
        if not self._tooltip_pinned:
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
        self._overlay.clear_active_word()

        if resume and self._video_path and self._video_widget.is_paused() and (was_hover or was_click):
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

    def _apply_settings(self) -> None:
        s = self.settings
        font_family = get_font_family(s.font_family)
        sidebar_visible = self._effective_sidebar_visible()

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
        )

        self._overlay.set_saved_words(self.saved_words)
        self._overlay.apply_settings(
            font_family=font_family,
            font_size=s.font_size,
            show_cn=s.show_line_translation,
            auto_pause=s.auto_pause_on_hover,
            show_sidebar=sidebar_visible,
            custom_pos=s.subtitle_position,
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
                parent=self,
            )
            self._sub_dialog.subtitle_files_downloaded.connect(self._on_subtitle_files_downloaded)
            self._sub_dialog.local_file_requested.connect(lambda p: self.load_external_subtitle(p, source="external"))
            self._sub_dialog.track_activate_requested.connect(self._activate_track_index)
            self._sub_dialog.rescan_tracks_requested.connect(self._rescan_all_tracks)
            self._sub_dialog.calibrated_cues_applied.connect(self._on_calibrated_cues_applied)
            self._sub_dialog.seek_video_ms_requested.connect(lambda ms: self._video_widget.seek_ms(ms, exact=True))
        else:
            self._sub_dialog._tabs.setCurrentIndex(tab_idx)
            self._sub_dialog.refresh_state()

        self._sub_dialog.show()
        self._sub_dialog.raise_()
        self._sub_dialog.activateWindow()

    def _on_subtitle_files_downloaded(self, paths: list[Path]) -> None:
        if not paths:
            return
        # Prefer English / bilingual SRT/ASS first when multiple files came from ZIP
        best = paths[0]
        for p in paths:
            low = p.name.lower()
            if any(tag in low for tag in ("en", "eng", "双语", "bilingual")):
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
                                language="unknown",
                                source="downloaded",
                                file_path=str(p.resolve()),
                                cues=cues,
                            )
                        )
                except Exception:
                    pass
        self.load_external_subtitle(best, source="downloaded")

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

    def open_settings_dialog(self, tab_idx: int = 0) -> None:
        if self._settings_dialog is None:
            self._settings_dialog = SettingsVocabDialog(
                settings=self.settings,
                get_vocab=lambda: self.vocab_list,
                initial_tab=tab_idx,
                parent=self,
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
    def toggle_fullscreen(self) -> None:
        if not self._is_fullscreen:
            self._was_maximized_before_fs = self.isMaximized()
            self._is_fullscreen = True
            self._fs_sidebar_visible = False
            self.menuBar().hide()
            self._btn_fs.setText("⛶ 退出全屏")
            self._apply_settings()
            self.showFullScreen()
        else:
            self._is_fullscreen = False
            self.menuBar().show()
            self._btn_fs.setText("⛶ 全屏")
            self._apply_settings()
            if self._was_maximized_before_fs:
                self.showMaximized()
            else:
                self.showNormal()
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
            if ext in VIDEO_EXTENSIONS:
                self.open_video_file(local_path)
            elif ext in SUBTITLE_EXTENSIONS:
                self.load_external_subtitle(local_path)

    def eventFilter(self, obj, event: QEvent) -> bool:
        if event.type() == QEvent.Type.MouseButtonPress and self._tooltip_visible:
            me = event
            if isinstance(me, QMouseEvent):
                gp = me.globalPosition().toPoint()
                local_tt = self._tooltip.mapFromGlobal(gp)
                if not self._tooltip.rect().contains(local_tt):
                    w = QApplication.widgetAt(gp)
                    is_sidebar_viewport = w is self._sidebar._list_view.viewport()
                    is_word_label = bool(getattr(w, "word", ""))
                    if not is_sidebar_viewport and not is_word_label:
                        self._hide_tooltip(resume=False)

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
                    self._video_widget.seek_relative_sec(-5.0)
                    return True
                elif key == Qt.Key.Key_Right:
                    self._video_widget.seek_relative_sec(5.0)
                    return True
                elif key == Qt.Key.Key_Up:
                    self._vol_slider.setValue(min(130, self._vol_slider.value() + 5))
                    return True
                elif key == Qt.Key.Key_Down:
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

    def closeEvent(self, event) -> None:
        self.speaker.stop()
        self._video_widget.cleanup()
        super().closeEvent(event)
