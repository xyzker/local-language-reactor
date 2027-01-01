"""Subtitle Studio Dialog: Search, Download, Load Local/Embedded Tracks, and Calibrate Timing."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor.config import AppSettings
from local_language_reactor.subtitles.ai_optimizer import (
    DEFAULT_OPENCODE_GO_MODEL,
    OPENCODE_GO_PROVIDER,
    AiOptimizationConfig,
)
from local_language_reactor.subtitles.calibrator import (
    FPS_PRESETS,
    align_cue_to_time,
    apply_linear_transform,
    clone_cues,
    format_ms,
    shift_cues,
    two_point_calibrate,
)
from local_language_reactor.subtitles.generator import (
    DEFAULT_WHISPER_MODEL,
    WHISPER_DEVICE_CHOICES,
    WHISPER_MODEL_CHOICES,
    SubtitleGenerationCancelled,
    generate_subtitles_for_video,
    is_faster_whisper_available,
    language_label,
)
from local_language_reactor.subtitles.lyrics import (
    LyricSearcher,
    LyricSearchResult,
    guess_lyric_query,
)
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleSearchResult, SubtitleTrack
from local_language_reactor.subtitles.parser import save_subtitle_file
from local_language_reactor.subtitles.searcher import SubtitleSearcher, suggest_search_query


def _format_duration(ms: int) -> str:
    total_sec = max(0, int(ms) // 1000)
    minutes, seconds = divmod(total_sec, 60)
    return f"{minutes}:{seconds:02d}"


class SubtitleStudioDialog(QDialog):
    """Unified dialog for searching, downloading, loading, generating, and calibrating subtitles."""

    SEARCH_HINT = (
        "支持：OpenSubtitles(免Key) + 迅雷/射手指纹 + YTS-Subs + ASSRT（英语 / 日语 / 中文 / 中英双语），"
        "在设置中填 Key 可解锁 OpenSubtitles v1 / SubDL"
    )
    BILINGUAL_HINT = (
        "中英双语模式：只保留同一条字幕中同时含英文与中文的条目。"
        "搜索会下载排名前 10 的候选并逐句校验内容（约 5-30 秒，取决于网络），纯中文/纯英文将被排除。"
    )
    _search_finished = Signal(int, list, list, str)  # seq, results, notes, error
    _download_finished = Signal(list, str)  # downloaded_paths, error
    _gen_progress = Signal(object)  # dict: status / fraction / text
    _gen_finished = Signal(object)  # dict: ok / path / language / cues / cancelled / error
    _lyric_search_finished = Signal(int, list, list, str)  # seq, results, notes, error
    _lyric_download_finished = Signal(list, str)  # downloaded_paths, error

    subtitle_files_downloaded = Signal(list)  # list[Path]
    lyric_files_downloaded = Signal(list)  # list[Path]
    generated_subtitle_ready = Signal(str, str)  # path, language
    generation_settings_changed = Signal(object)  # AppSettings
    search_language_changed = Signal(str)  # 上次选择的字幕搜索语种
    local_file_requested = Signal(str)
    track_activate_requested = Signal(int)
    rescan_tracks_requested = Signal()
    calibrated_cues_applied = Signal(list)  # list[SubtitleCue]
    seek_video_ms_requested = Signal(int)
    open_ai_settings_requested = Signal()

    def __init__(
        self,
        settings: AppSettings,
        download_fallback_dir: Path,
        get_video_path: Callable[[], str],
        get_video_time_ms: Callable[[], int],
        get_tracks: Callable[[], tuple[list[SubtitleTrack], int]],
        get_cues: Callable[[], tuple[list[SubtitleCue], list[SubtitleCue]]],
        initial_tab: int = 0,
        parent: QWidget | None = None,
        get_song_metadata: Callable[[], dict] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("字幕中心 · 搜索 / 下载 / 加载 / 校准 / 歌词")
        self.resize(880, 620)

        self._settings = settings
        self._download_fallback_dir = download_fallback_dir
        self._get_video_path = get_video_path
        self._get_video_time_ms = get_video_time_ms
        self._get_tracks = get_tracks
        self._get_cues = get_cues
        self._get_song_metadata = get_song_metadata or (lambda: {})

        self._search_results: list[SubtitleSearchResult] = []
        self._last_video_path: str = ""
        self._search_seq: int = 0
        self._search_lang: str = str(
            getattr(self._settings, "subtitle_search_language", "all") or "all"
        )
        self._lyric_results: list[LyricSearchResult] = []
        self._lyric_search_seq: int = 0
        self._orig_cues: list[SubtitleCue] = []
        self._work_cues: list[SubtitleCue] = []
        self._anchor1: tuple[int, int] | None = None  # (cue_idx, target_video_ms)
        self._anchor2: tuple[int, int] | None = None
        self._gen_cancel_event = None
        self._gen_running = False

        self._search_finished.connect(self._on_search_finished)
        self._download_finished.connect(self._on_download_finished)
        self._gen_progress.connect(self._on_gen_progress)
        self._gen_finished.connect(self._on_gen_finished)
        self._lyric_search_finished.connect(self._on_lyric_search_finished)
        self._lyric_download_finished.connect(self._on_lyric_download_finished)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(10)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_search_tab(), "🔍 搜索与下载")
        self._tabs.addTab(self._build_local_tab(), "📂 本地与内嵌轨道")
        self._tabs.addTab(self._build_calibrate_tab(), "⏱ 字幕校准")
        self._tabs.addTab(self._build_generate_tab(), "🎙 生成字幕 (Whisper)")
        self._tabs.addTab(self._build_lyrics_tab(), "🎵 歌词搜索与下载")
        self._tabs.setCurrentIndex(max(0, min(4, initial_tab)))
        root.addWidget(self._tabs, 1)

        self._time_timer = QTimer(self)
        self._time_timer.setInterval(200)
        self._time_timer.timeout.connect(self._update_live_time)
        self._time_timer.start()

        self.refresh_state()

    def refresh_state(self) -> None:
        vp = self._get_video_path()
        previous_video_path = self._last_video_path
        if vp:
            if vp != self._last_video_path or not self._search_input.text().strip():
                self._search_input.setText(suggest_search_query(vp))
            self._last_video_path = vp
            self._video_hint_lbl.setText(f"当前媒体: {Path(vp).name}（支持指纹精确匹配）")
            self._save_next_to_video_chk.setEnabled(True)
        else:
            self._last_video_path = ""
            self._video_hint_lbl.setText("未加载视频（可输入电影/剧集名称搜索下载字幕）")
            self._save_next_to_video_chk.setEnabled(False)

        if vp:
            if vp != previous_video_path or not self._lyric_search_input.text().strip():
                self._lyric_search_input.setText(guess_lyric_query(vp, self._get_song_metadata()))
            self._lyric_video_hint_lbl.setText(
                f"当前媒体: {Path(vp).name}（歌词搜索词已根据歌名/歌手自动预填，可修改）"
            )
            self._lyric_save_next_chk.setEnabled(True)
        else:
            self._lyric_video_hint_lbl.setText(
                "未加载媒体（可输入「歌手 歌名」搜索同步歌词，下载后直接作为字幕加载）"
            )
            self._lyric_save_next_chk.setEnabled(False)

        self._refresh_tracks_table()
        orig, curr = self._get_cues()
        self._orig_cues = clone_cues(orig)
        self._work_cues = clone_cues(curr)
        self._refresh_cal_table()
        self._update_gen_output_hint()
        self._update_gen_ai_hint()

    # -------------------- Tab 1: Search & Download --------------------
    def _build_search_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        self._video_hint_lbl = QLabel()
        self._video_hint_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        lay.addWidget(self._video_hint_lbl)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self._search_input = QLineEdit()
        self._search_input.setPlaceholderText("输入影片英文名 / 剧集 S01E01，或直接点击搜索（自动匹配视频指纹）")
        self._search_input.returnPressed.connect(self._start_search)

        self._lang_combo = QComboBox()
        self._lang_combo.addItem("全部语言", "all")
        self._lang_combo.addItem("英文 (EN)", "en")
        self._lang_combo.addItem("日语 (JA)", "ja")
        self._lang_combo.addItem("中文 / 双语", "zh")
        self._lang_combo.addItem("中英双语 (已验证)", "bilingual")
        saved_lang_idx = self._lang_combo.findData(self._search_lang)
        self._lang_combo.setCurrentIndex(saved_lang_idx if saved_lang_idx >= 0 else 0)
        self._search_lang = str(self._lang_combo.currentData() or "all")
        self._lang_combo.currentIndexChanged.connect(self._on_lang_changed)

        self._btn_search = QPushButton("搜索字幕")
        self._btn_search.setObjectName("primaryBtn")
        self._btn_search.clicked.connect(self._start_search)

        bar.addWidget(self._search_input, 1)
        bar.addWidget(self._lang_combo)
        bar.addWidget(self._btn_search)
        lay.addLayout(bar)

        self._search_status_lbl = QLabel(self.SEARCH_HINT)
        self._search_status_lbl.setStyleSheet("color: #7dd3fc; font-size: 11.5px;")
        self._search_status_lbl.setWordWrap(True)
        lay.addWidget(self._search_status_lbl)

        self._res_table = QTableWidget(0, 6)
        self._res_table.setHorizontalHeaderLabels(["来源", "字幕名称", "语言", "格式", "匹配/说明", "双语校验"])
        self._res_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._res_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._res_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._res_table.verticalHeader().setVisible(False)
        hdr = self._res_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._res_table.setColumnHidden(5, True)
        self._res_table.doubleClicked.connect(lambda _idx: self._download_selected())
        lay.addWidget(self._res_table, 1)
        self._on_lang_changed()

        footer = QHBoxLayout()
        self._save_next_to_video_chk = QCheckBox("保存到视频同目录（下次自动加载）")
        self._save_next_to_video_chk.setChecked(True)
        footer.addWidget(self._save_next_to_video_chk)
        footer.addStretch(1)

        self._btn_download = QPushButton("下载并立即加载")
        self._btn_download.setObjectName("primaryBtn")
        self._btn_download.clicked.connect(self._download_selected)
        footer.addWidget(self._btn_download)
        lay.addLayout(footer)
        return tab

    def _start_search(self) -> None:
        query = self._search_input.text().strip()
        vp = self._get_video_path()
        if not query and not vp:
            QMessageBox.information(self, "提示", "请先输入影片关键词，或先打开本地视频文件。")
            return
        lang = str(self._lang_combo.currentData() or "all")
        self._search_lang = lang
        self._btn_search.setEnabled(False)
        self._btn_search.setText("搜索中...")
        if lang == "bilingual":
            self._search_status_lbl.setText("正在检索并下载校验候选字幕，纯中文/纯英文会被自动排除，请稍候...")
        else:
            self._search_status_lbl.setText("正在并发检索指纹库与字幕站，请稍候...")

        searcher = SubtitleSearcher(
            opensubtitles_api_key=self._settings.opensubtitles_api_key,
            assrt_token=self._settings.assrt_token,
            subdl_api_key=self._settings.subdl_api_key,
        )

        self._search_seq += 1
        seq = self._search_seq

        def _worker() -> None:
            try:
                results, notes = searcher.search(query=query, video_path=vp or None, language=lang)
                self._search_finished.emit(seq, results, notes, "")
            except Exception as exc:
                self._search_finished.emit(seq, [], [], str(exc))
            finally:
                searcher.close()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_lang_changed(self) -> None:
        is_bilingual = self._is_bilingual_mode()
        lang = str(self._lang_combo.currentData() or "all")
        if lang != self._search_lang:
            self._search_lang = lang
            self._settings.subtitle_search_language = lang
            self.search_language_changed.emit(lang)
        table = getattr(self, "_res_table", None)
        if table is not None:
            table.setColumnHidden(5, not is_bilingual)
        self._search_status_lbl.setText(self.BILINGUAL_HINT if is_bilingual else self.SEARCH_HINT)

    def _is_bilingual_mode(self) -> bool:
        return str(self._lang_combo.currentData() or "all") == "bilingual"

    def _on_search_finished(self, seq: int, results: list, notes: list, error: str) -> None:
        if seq != self._search_seq:
            return
        self._btn_search.setEnabled(True)
        self._btn_search.setText("搜索字幕")
        self._search_results = results
        bilingual_mode = self._search_lang == "bilingual"
        self._res_table.setColumnHidden(5, not (bilingual_mode or self._is_bilingual_mode()))

        self._res_table.setRowCount(0)
        for item in results:
            row = self._res_table.rowCount()
            self._res_table.insertRow(row)
            self._res_table.setItem(row, 0, QTableWidgetItem(item.provider))
            self._res_table.setItem(row, 1, QTableWidgetItem(item.title))
            lang_item = QTableWidgetItem(item.language)
            lang_item.setToolTip(item.language)
            self._res_table.setItem(row, 2, lang_item)
            self._res_table.setItem(row, 3, QTableWidgetItem(item.fmt.upper()))
            note = item.release or (f"★ {item.rating}" if item.rating else "")
            self._res_table.setItem(row, 4, QTableWidgetItem(note))
            badge = ""
            tooltip = ""
            if item.extra.get("bilingual_verified"):
                badge = f"✅ 双语 {item.extra['bilingual_verified']}"
                tooltip = "已下载并逐句校验：句中同时含英文与中文"
            elif item.extra.get("bilingual_hint"):
                badge = "⏳ 未校验"
                tooltip = "标题/语言标记疑似双语，但内容尚未校验"
            badge_item = QTableWidgetItem(badge)
            badge_item.setToolTip(tooltip)
            self._res_table.setItem(row, 5, badge_item)

        if error:
            self._search_status_lbl.setText(f"搜索出错: {error}")
        elif not results:
            detail = "；".join(notes) if notes else "无匹配结果"
            if bilingual_mode:
                self._search_status_lbl.setText(
                    f"未搜到可确认的中英双语字幕（{detail}）。可尝试精简片名、填写 ASSRT Token，"
                    "或切换「全部语言」后手动挑选。"
                )
            else:
                self._search_status_lbl.setText(
                    f"未搜到匹配字幕（{detail}）。建议尝试精简英文片名或切换“全部语言”。"
                )
        else:
            suffix = f"（{' · '.join(notes)}）" if notes else ""
            if bilingual_mode:
                verified_n = sum(1 for it in results if it.extra.get("bilingual_verified"))
                self._search_status_lbl.setText(
                    f"找到 {len(results)} 条中英双语字幕，其中内容校验通过 {verified_n} 条{suffix}，"
                    "双击或点击「下载并加载」。"
                )
            else:
                self._search_status_lbl.setText(f"找到 {len(results)} 条字幕{suffix}，双击或点击「下载并加载」。")

    def _download_selected(self) -> None:
        row = self._res_table.currentRow()
        if not (0 <= row < len(self._search_results)):
            QMessageBox.information(self, "提示", "请先在列表中选中一条字幕。")
            return
        item = self._search_results[row]
        vp = self._get_video_path()
        if vp and self._save_next_to_video_chk.isChecked():
            target_dir = Path(vp).parent
            preferred_stem = Path(vp).stem
        else:
            target_dir = self._download_fallback_dir
            preferred_stem = ""

        self._btn_download.setEnabled(False)
        self._btn_download.setText("下载中...")
        self._search_status_lbl.setText(f"正在从 {item.provider} 下载：{item.title} ...")

        searcher = SubtitleSearcher(
            opensubtitles_api_key=self._settings.opensubtitles_api_key,
            assrt_token=self._settings.assrt_token,
            subdl_api_key=self._settings.subdl_api_key,
        )

        def _worker() -> None:
            try:
                paths = searcher.download_to_directory(item, target_dir, preferred_stem=preferred_stem)
                self._download_finished.emit(paths, "")
            except Exception as exc:
                self._download_finished.emit([], str(exc))
            finally:
                searcher.close()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_download_finished(self, paths: list, error: str) -> None:
        self._btn_download.setEnabled(True)
        self._btn_download.setText("下载并立即加载")
        if error:
            self._search_status_lbl.setText(f"下载失败: {error}")
            QMessageBox.warning(self, "下载失败", error)
            return
        names = ", ".join(p.name for p in paths)
        self._search_status_lbl.setText(f"下载成功并已加载: {names}")
        self.subtitle_files_downloaded.emit(paths)
        self.refresh_state()

    # -------------------- Tab 2: Local & Embedded Tracks --------------------
    def _build_local_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        btn_row = QHBoxLayout()
        btn_open = QPushButton("📂 选择并加载本地字幕 (.srt / .ass / .vtt / .sub)")
        btn_open.setObjectName("primaryBtn")
        btn_open.clicked.connect(self._browse_local_subtitle)

        btn_rescan = QPushButton("↻ 重新扫描同目录与 MKV 内嵌字幕")
        btn_rescan.clicked.connect(self._on_rescan_clicked)

        btn_export = QPushButton("💾 导出当前字幕为 .srt")
        btn_export.clicked.connect(self._export_current_srt)

        btn_row.addWidget(btn_open)
        btn_row.addWidget(btn_rescan)
        btn_row.addWidget(btn_export)
        lay.addLayout(btn_row)

        self._tracks_table = QTableWidget(0, 5)
        self._tracks_table.setHorizontalHeaderLabels(["状态", "轨道名称", "来源", "句数", "路径 / 轨道"])
        self._tracks_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._tracks_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._tracks_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._tracks_table.verticalHeader().setVisible(False)
        hdr = self._tracks_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self._tracks_table.doubleClicked.connect(lambda _idx: self._activate_selected_track())
        lay.addWidget(self._tracks_table, 1)

        act_row = QHBoxLayout()
        act_row.addStretch(1)
        btn_activate = QPushButton("切换到选中字幕轨")
        btn_activate.setObjectName("primaryBtn")
        btn_activate.clicked.connect(self._activate_selected_track)
        act_row.addWidget(btn_activate)
        lay.addLayout(act_row)
        return tab

    def _browse_local_subtitle(self) -> None:
        start_dir = str(Path(self._get_video_path()).parent) if self._get_video_path() else (self._settings.last_open_dir or "")
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "选择字幕文件",
            start_dir,
            "字幕 / 歌词 (*.srt *.ass *.ssa *.vtt *.sub *.lrc);;所有文件 (*.*)",
        )
        if file_path:
            self.local_file_requested.emit(file_path)
            self.refresh_state()

    def _on_rescan_clicked(self) -> None:
        self.rescan_tracks_requested.emit()
        self.refresh_state()

    def _activate_selected_track(self) -> None:
        row = self._tracks_table.currentRow()
        tracks, _ = self._get_tracks()
        if 0 <= row < len(tracks):
            self.track_activate_requested.emit(row)
            self.refresh_state()

    def _refresh_tracks_table(self) -> None:
        tracks, current_idx = self._get_tracks()
        self._tracks_table.setRowCount(0)
        for i, tr in enumerate(tracks):
            row = self._tracks_table.rowCount()
            self._tracks_table.insertRow(row)
            self._tracks_table.setItem(row, 0, QTableWidgetItem("✔ 当前" if i == current_idx else ""))
            self._tracks_table.setItem(row, 1, QTableWidgetItem(tr.title))
            src_label = {
                "external": "本地文件",
                "embedded": "内嵌轨道",
                "downloaded": "在线下载",
                "generated": "Whisper 生成",
                "lyrics": "歌词 (LRC)",
            }.get(tr.source, tr.source)
            self._tracks_table.setItem(row, 2, QTableWidgetItem(src_label))
            self._tracks_table.setItem(row, 3, QTableWidgetItem(str(len(tr.cues))))
            self._tracks_table.setItem(row, 4, QTableWidgetItem(tr.file_path or tr.track_id))

    def _export_current_srt(self) -> None:
        if not self._work_cues:
            QMessageBox.information(self, "提示", "当前没有可导出的字幕。")
            return
        vp = self._get_video_path()
        default_name = str(Path(vp).with_suffix(".srt")) if vp else "subtitle_calibrated.srt"
        out_path, _ = QFileDialog.getSaveFileName(self, "导出字幕文件", default_name, "SRT 字幕 (*.srt);;ASS 字幕 (*.ass);;WebVTT (*.vtt)")
        if not out_path:
            return
        save_subtitle_file(self._work_cues, out_path)
        QMessageBox.information(self, "保存成功", f"已导出 {len(self._work_cues)} 条字幕至:\n{out_path}")

    # -------------------- Tab 3: Subtitle Calibration --------------------
    def _build_calibrate_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        # Live video time header
        top_bar = QHBoxLayout()
        self._live_time_lbl = QLabel("当前视频播放时间: 00:00.000")
        self._live_time_lbl.setStyleSheet("color: #38bdf8; font-weight: 700; font-size: 13px;")
        self._cal_summary_lbl = QLabel("待校准")
        self._cal_summary_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        top_bar.addWidget(self._live_time_lbl)
        top_bar.addStretch(1)
        top_bar.addWidget(self._cal_summary_lbl)
        lay.addLayout(top_bar)

        # Tools grid
        grid = QGridLayout()
        grid.setSpacing(8)

        # Box 1: Constant shift + 1-point anchor
        g1 = QGroupBox("1. 整体平移 / 单点一键对齐")
        g1_lay = QVBoxLayout(g1)
        g1_lay.setSpacing(6)

        nudge_row = QHBoxLayout()
        for label, ms in (("-5s", -5000), ("-1s", -1000), ("-0.5s", -500), ("-0.1s", -100), ("+0.1s", 100), ("+0.5s", 500), ("+1s", 1000), ("+5s", 5000)):
            b = QPushButton(label)
            b.clicked.connect(lambda _chk=False, d=ms: self._shift_work_cues(d))
            nudge_row.addWidget(b)
        g1_lay.addLayout(nudge_row)

        custom_row = QHBoxLayout()
        self._shift_spin = QSpinBox()
        self._shift_spin.setRange(-600000, 600000)
        self._shift_spin.setSingleStep(100)
        self._shift_spin.setSuffix(" ms")
        btn_apply_shift = QPushButton("应用平移量")
        btn_apply_shift.clicked.connect(lambda: self._shift_work_cues(self._shift_spin.value()))

        btn_align_one = QPushButton("🎯 将选中句对齐到当前播放时间")
        btn_align_one.setObjectName("primaryBtn")
        btn_align_one.clicked.connect(self._align_selected_to_video)

        custom_row.addWidget(self._shift_spin)
        custom_row.addWidget(btn_apply_shift)
        custom_row.addWidget(btn_align_one, 1)
        g1_lay.addLayout(custom_row)
        grid.addWidget(g1, 0, 0)

        # Box 2: Two-point linear stretch / FPS conversion
        g2 = QGroupBox("2. 双点线性校准 / 帧率拉伸 (解决越往后越不同步)")
        g2_lay = QVBoxLayout(g2)
        g2_lay.setSpacing(6)

        a_row = QHBoxLayout()
        self._a1_lbl = QLabel("点1(片头): 未设")
        self._a1_lbl.setStyleSheet("font-size: 11.5px; color: #cbd5e1;")
        btn_set_a1 = QPushButton("选中句+当前时间设为点1")
        btn_set_a1.clicked.connect(lambda: self._set_anchor(1))
        a_row.addWidget(self._a1_lbl, 1)
        a_row.addWidget(btn_set_a1)
        g2_lay.addLayout(a_row)

        b_row = QHBoxLayout()
        self._a2_lbl = QLabel("点2(片尾): 未设")
        self._a2_lbl.setStyleSheet("font-size: 11.5px; color: #cbd5e1;")
        btn_set_a2 = QPushButton("选中句+当前时间设为点2")
        btn_set_a2.clicked.connect(lambda: self._set_anchor(2))
        b_row.addWidget(self._a2_lbl, 1)
        b_row.addWidget(btn_set_a2)
        g2_lay.addLayout(b_row)

        fps_row = QHBoxLayout()
        self._fps_combo = QComboBox()
        for label, ratio in FPS_PRESETS:
            self._fps_combo.addItem(label, ratio)
        btn_fps = QPushButton("应用帧率")
        btn_fps.clicked.connect(self._apply_fps_preset)
        btn_two_pt = QPushButton("计算并应用双点拉伸")
        btn_two_pt.setObjectName("primaryBtn")
        btn_two_pt.clicked.connect(self._apply_two_point)
        fps_row.addWidget(self._fps_combo, 1)
        fps_row.addWidget(btn_fps)
        fps_row.addWidget(btn_two_pt)
        g2_lay.addLayout(fps_row)
        grid.addWidget(g2, 0, 1)

        lay.addLayout(grid)

        # Preview table + search filter
        filter_row = QHBoxLayout()
        self._cal_filter = QLineEdit()
        self._cal_filter.setPlaceholderText("筛选台词以快速定位校准句（双击某行可跳转视频到该句）...")
        self._cal_filter.textChanged.connect(self._refresh_cal_table)
        filter_row.addWidget(self._cal_filter)
        lay.addLayout(filter_row)

        self._cal_table = QTableWidget(0, 5)
        self._cal_table.setHorizontalHeaderLabels(["#", "原时间", "校准后时间", "偏移", "字幕文本"])
        self._cal_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._cal_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._cal_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._cal_table.verticalHeader().setVisible(False)
        hdr = self._cal_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        self._cal_table.doubleClicked.connect(self._on_cal_row_dblclick)
        lay.addWidget(self._cal_table, 1)

        # Bottom action buttons
        bot = QHBoxLayout()
        btn_reset = QPushButton("↺ 重置为原始时间轴")
        btn_reset.clicked.connect(self._reset_calibration)
        btn_save_srt = QPushButton("💾 保存校准后字幕 (.srt)")
        btn_save_srt.clicked.connect(self._export_current_srt)
        btn_apply_live = QPushButton("✔ 应用到当前播放器")
        btn_apply_live.setObjectName("primaryBtn")
        btn_apply_live.clicked.connect(self._apply_to_player)

        bot.addWidget(btn_reset)
        bot.addStretch(1)
        bot.addWidget(btn_save_srt)
        bot.addWidget(btn_apply_live)
        lay.addLayout(bot)
        return tab

    def _update_live_time(self) -> None:
        ms = self._get_video_time_ms()
        self._live_time_lbl.setText(f"当前视频播放时间: {format_ms(ms)} ({ms} ms)")

    def _selected_cue_index(self) -> int:
        row = self._cal_table.currentRow()
        if row < 0:
            return -1
        item = self._cal_table.item(row, 0)
        if item is None:
            return -1
        try:
            return int(item.data(Qt.ItemDataRole.UserRole))
        except Exception:
            return -1

    def _on_cal_row_dblclick(self) -> None:
        idx = self._selected_cue_index()
        if 0 <= idx < len(self._work_cues):
            self.seek_video_ms_requested.emit(self._work_cues[idx].start_ms)

    def _shift_work_cues(self, delta_ms: int) -> None:
        if not self._work_cues or delta_ms == 0:
            return
        self._work_cues = shift_cues(self._work_cues, delta_ms)
        self._refresh_cal_table()
        self.calibrated_cues_applied.emit(clone_cues(self._work_cues))

    def _align_selected_to_video(self) -> None:
        idx = self._selected_cue_index()
        if idx < 0:
            QMessageBox.information(self, "提示", "请先在下表选中需要对齐的那句台词。")
            return
        now_ms = self._get_video_time_ms()
        self._work_cues, delta = align_cue_to_time(self._work_cues, idx, now_ms)
        self._cal_summary_lbl.setText(f"已单点对齐第 {idx + 1} 句（整体偏移 {delta:+d} ms）")
        self._refresh_cal_table()
        self.calibrated_cues_applied.emit(clone_cues(self._work_cues))

    def _set_anchor(self, which: int) -> None:
        idx = self._selected_cue_index()
        if idx < 0:
            QMessageBox.information(self, "提示", "请先在下方字幕表中选中对应台词，再点击设置锚点。")
            return
        vid_ms = self._get_video_time_ms()
        if which == 1:
            self._anchor1 = (idx, vid_ms)
            self._a1_lbl.setText(f"点1: #{idx + 1} → {format_ms(vid_ms)}")
        else:
            self._anchor2 = (idx, vid_ms)
            self._a2_lbl.setText(f"点2: #{idx + 1} → {format_ms(vid_ms)}")

    def _apply_two_point(self) -> None:
        if not self._anchor1 or not self._anchor2:
            QMessageBox.information(self, "提示", "请先分别在片头和片尾附近设置点1和点2。")
            return
        try:
            new_cues, scale, offset_ms = two_point_calibrate(
                self._work_cues,
                self._anchor1[0],
                self._anchor1[1],
                self._anchor2[0],
                self._anchor2[1],
            )
        except Exception as exc:
            QMessageBox.warning(self, "无法计算双点拉伸", str(exc))
            return
        self._work_cues = new_cues
        self._cal_summary_lbl.setText(f"双点拉伸已应用: 倍率 {scale:.5f}, 偏移 {offset_ms:+d} ms")
        self._refresh_cal_table()
        self.calibrated_cues_applied.emit(clone_cues(self._work_cues))

    def _apply_fps_preset(self) -> None:
        if not self._work_cues:
            return
        ratio = float(self._fps_combo.currentData() or 1.0)
        self._work_cues = apply_linear_transform(self._work_cues, offset_ms=0, scale=ratio)
        self._cal_summary_lbl.setText(f"已应用帧率缩放 ({ratio:.5f})")
        self._refresh_cal_table()
        self.calibrated_cues_applied.emit(clone_cues(self._work_cues))

    def _reset_calibration(self) -> None:
        self._work_cues = clone_cues(self._orig_cues)
        self._anchor1 = None
        self._anchor2 = None
        self._a1_lbl.setText("点1(片头): 未设")
        self._a2_lbl.setText("点2(片尾): 未设")
        self._cal_summary_lbl.setText("已恢复原始时间轴")
        self._refresh_cal_table()
        self.calibrated_cues_applied.emit(clone_cues(self._work_cues))

    def _apply_to_player(self) -> None:
        self.calibrated_cues_applied.emit(clone_cues(self._work_cues))
        self._cal_summary_lbl.setText("已实时同步到播放器")

    def _refresh_cal_table(self) -> None:
        query = self._cal_filter.text().strip().lower()
        self._cal_table.setRowCount(0)
        shown = 0
        for idx, cue in enumerate(self._work_cues):
            if query and query not in cue.text.lower():
                continue
            orig_start = self._orig_cues[idx].start_ms if idx < len(self._orig_cues) else cue.start_ms
            diff = cue.start_ms - orig_start
            row = self._cal_table.rowCount()
            self._cal_table.insertRow(row)

            num_item = QTableWidgetItem(str(idx + 1))
            num_item.setData(Qt.ItemDataRole.UserRole, idx)
            self._cal_table.setItem(row, 0, num_item)
            self._cal_table.setItem(row, 1, QTableWidgetItem(format_ms(orig_start)))
            self._cal_table.setItem(row, 2, QTableWidgetItem(format_ms(cue.start_ms)))
            self._cal_table.setItem(row, 3, QTableWidgetItem(f"{diff:+d} ms"))
            self._cal_table.setItem(row, 4, QTableWidgetItem(cue.text))
            shown += 1
            if shown >= 500 and not query:
                # Keep table fast on full 3000-line movies; searching reveals any cue
                break

        if self._work_cues and self._orig_cues:
            d0 = self._work_cues[0].start_ms - self._orig_cues[0].start_ms
            self._cal_summary_lbl.setText(f"共 {len(self._work_cues)} 句（首句相对原轴 {d0:+d} ms）")

    # -------------------- Tab 4: Synchronized Lyrics Download --------------------
    def _build_lyrics_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        self._lyric_video_hint_lbl = QLabel()
        self._lyric_video_hint_lbl.setStyleSheet("color: #94a3b8; font-size: 12px;")
        self._lyric_video_hint_lbl.setWordWrap(True)
        lay.addWidget(self._lyric_video_hint_lbl)

        bar = QHBoxLayout()
        bar.setSpacing(8)
        self._lyric_search_input = QLineEdit()
        self._lyric_search_input.setPlaceholderText("输入「歌手 歌名」或歌曲名搜索同步歌词（回车搜索）...")
        self._lyric_search_input.returnPressed.connect(self._start_lyric_search)

        self._lyric_provider_combo = QComboBox()
        self._lyric_provider_combo.addItem("自动（网易云 + LRCLIB）", "auto")
        self._lyric_provider_combo.addItem("网易云音乐（含中文翻译）", "netease")
        self._lyric_provider_combo.addItem("LRCLIB（开放歌词库）", "lrclib")

        self._btn_lyric_search = QPushButton("搜索歌词")
        self._btn_lyric_search.setObjectName("primaryBtn")
        self._btn_lyric_search.clicked.connect(self._start_lyric_search)

        bar.addWidget(self._lyric_search_input, 1)
        bar.addWidget(self._lyric_provider_combo)
        bar.addWidget(self._btn_lyric_search)
        lay.addLayout(bar)

        self._lyric_status_lbl = QLabel(
            "歌词来源：网易云音乐（公开搜索与歌词接口，通常含中文翻译）与 LRCLIB（开放同步歌词库，免 Key）。"
            "下载的同步歌词保存为 .lrc 并直接加载为字幕轨。"
        )
        self._lyric_status_lbl.setStyleSheet("color: #7dd3fc; font-size: 11.5px;")
        self._lyric_status_lbl.setWordWrap(True)
        lay.addWidget(self._lyric_status_lbl)

        self._lyric_table = QTableWidget(0, 6)
        self._lyric_table.setHorizontalHeaderLabels(["来源", "歌曲", "歌手", "专辑", "时长", "歌词类型"])
        self._lyric_table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self._lyric_table.setSelectionMode(QTableWidget.SelectionMode.SingleSelection)
        self._lyric_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._lyric_table.verticalHeader().setVisible(False)
        hdr = self._lyric_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(5, QHeaderView.ResizeMode.ResizeToContents)
        self._lyric_table.doubleClicked.connect(lambda _idx: self._download_lyric_selected())
        lay.addWidget(self._lyric_table, 1)

        note = QLabel(
            "提示：中英 / 中日双语歌词会与原句配对并自动开启中文翻译行；"
            "加载后可直接悬停查词、拖选短语、按 A / S / D 逐句跳转，"
            "也可在「⏱ 字幕校准」中整体平移或导出为 .srt。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #64748b; font-size: 11px;")
        lay.addWidget(note)

        footer = QHBoxLayout()
        self._lyric_save_next_chk = QCheckBox("保存到歌曲 / 媒体同目录（下次自动加载）")
        self._lyric_save_next_chk.setChecked(True)
        footer.addWidget(self._lyric_save_next_chk)
        footer.addStretch(1)

        self._btn_lyric_download = QPushButton("下载歌词并作为字幕加载")
        self._btn_lyric_download.setObjectName("primaryBtn")
        self._btn_lyric_download.clicked.connect(self._download_lyric_selected)
        footer.addWidget(self._btn_lyric_download)
        lay.addLayout(footer)
        return tab

    def _start_lyric_search(self) -> None:
        query = self._lyric_search_input.text().strip()
        if not query:
            vp = self._get_video_path()
            if vp:
                query = guess_lyric_query(vp, self._get_song_metadata())
                self._lyric_search_input.setText(query)
        if not query:
            QMessageBox.information(self, "提示", "请先输入「歌手 歌名」或歌曲名，或打开一个音乐文件。")
            return

        provider = str(self._lyric_provider_combo.currentData() or "auto")
        self._btn_lyric_search.setEnabled(False)
        self._btn_lyric_search.setText("搜索中...")
        self._lyric_status_lbl.setText("正在并发检索网易云音乐 / LRCLIB 的同步歌词，请稍候...")
        self._lyric_search_seq += 1
        seq = self._lyric_search_seq
        searcher = LyricSearcher()

        def _worker() -> None:
            try:
                results, notes = searcher.search(query, provider=provider)
                self._lyric_search_finished.emit(seq, results, notes, "")
            except Exception as exc:
                self._lyric_search_finished.emit(seq, [], [], str(exc))
            finally:
                searcher.close()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_lyric_search_finished(self, seq: int, results: list, notes: list, error: str) -> None:
        if seq != self._lyric_search_seq:
            return
        self._btn_lyric_search.setEnabled(True)
        self._btn_lyric_search.setText("搜索歌词")
        self._lyric_results = list(results or [])
        self._lyric_table.setRowCount(0)
        for item in self._lyric_results:
            if not isinstance(item, LyricSearchResult):
                continue
            row = self._lyric_table.rowCount()
            self._lyric_table.insertRow(row)
            self._lyric_table.setItem(row, 0, QTableWidgetItem(item.provider))
            self._lyric_table.setItem(row, 1, QTableWidgetItem(item.title))
            self._lyric_table.setItem(row, 2, QTableWidgetItem(item.artist))
            self._lyric_table.setItem(row, 3, QTableWidgetItem(item.album))
            self._lyric_table.setItem(row, 4, QTableWidgetItem(_format_duration(item.duration_ms)))
            kind = "同步 LRC" if item.has_synced else "无时间轴"
            if item.has_translation:
                kind += " · 含翻译"
            self._lyric_table.setItem(row, 5, QTableWidgetItem(kind))
        if self._lyric_table.rowCount() > 0:
            self._lyric_table.selectRow(0)

        detail = " · ".join(str(n) for n in (notes or []) if str(n).strip())
        if error:
            self._lyric_status_lbl.setText(f"歌词搜索失败: {error}")
        elif not self._lyric_results:
            self._lyric_status_lbl.setText(
                f"未找到同步歌词（{detail or '无匹配结果'}）。可尝试仅输入歌名、补充歌手名或切换歌词来源。"
            )
        else:
            suffix = f"（{detail}）" if detail else ""
            self._lyric_status_lbl.setText(
                f"找到 {len(self._lyric_results)} 条同步歌词{suffix}，双击或点击「下载歌词并作为字幕加载」。"
            )

    def _download_lyric_selected(self) -> None:
        row = self._lyric_table.currentRow()
        if not (0 <= row < len(self._lyric_results)):
            QMessageBox.information(self, "提示", "请先在列表中选择一条同步歌词。")
            return
        item = self._lyric_results[row]
        if not item.has_synced:
            QMessageBox.information(self, "提示", "该条歌词没有时间轴，无法作为同步字幕使用。")
            return
        vp = self._get_video_path()
        if vp and self._lyric_save_next_chk.isChecked():
            target_dir = Path(vp).parent
            preferred_stem = Path(vp).stem
        else:
            target_dir = self._download_fallback_dir
            preferred_stem = ""

        self._btn_lyric_download.setEnabled(False)
        self._btn_lyric_download.setText("下载中...")
        who = f"{item.artist} - {item.title}" if item.artist else item.title
        self._lyric_status_lbl.setText(f"正在从 {item.provider} 下载歌词：{who} ...")
        searcher = LyricSearcher()

        def _worker() -> None:
            try:
                lrc_text = searcher.fetch_lyrics(item)
                path = searcher.save_lyrics(item, lrc_text, target_dir, preferred_stem=preferred_stem)
                self._lyric_download_finished.emit([path], "")
            except Exception as exc:
                self._lyric_download_finished.emit([], str(exc))
            finally:
                searcher.close()

        threading.Thread(target=_worker, daemon=True).start()

    def _on_lyric_download_finished(self, paths: list, error: str) -> None:
        self._btn_lyric_download.setEnabled(True)
        self._btn_lyric_download.setText("下载歌词并作为字幕加载")
        if error:
            self._lyric_status_lbl.setText(f"歌词下载失败: {error}")
            QMessageBox.warning(self, "歌词下载失败", error)
            return
        if not paths:
            self._lyric_status_lbl.setText("未下载到可用的同步歌词。")
            return
        names = ", ".join(Path(p).name for p in paths)
        self._lyric_status_lbl.setText(f"下载成功并已加载为字幕: {names}")
        self.lyric_files_downloaded.emit(paths)
        self.refresh_state()

    # -------------------- Tab 5: Local Subtitle Generation (Whisper) --------------------
    def _build_generate_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        intro = QLabel(
            "使用本地 faster-whisper 从视频音轨自动生成字幕，支持日语与英语（可自动检测）。"
            "首次使用某个模型会自动下载（small 约 460MB，large-v3 约 3GB），之后可离线使用；"
            "无需另装 ffmpeg。生成的字幕会保存为同目录 <视频名>.whisper.<语言>.srt 并自动加载。"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        lay.addWidget(intro)

        self._gen_avail_lbl = QLabel()
        self._gen_avail_lbl.setWordWrap(True)
        if is_faster_whisper_available():
            self._gen_avail_lbl.setText("✅ 已安装 faster-whisper（本地语音识别可用）")
            self._gen_avail_lbl.setStyleSheet("color: #4ade80; font-size: 11.5px;")
        else:
            self._gen_avail_lbl.setText(
                "⚠ 未检测到 faster-whisper：请在项目目录执行  "
                "uv pip install --python .venv\\Scripts\\python.exe faster-whisper"
            )
            self._gen_avail_lbl.setStyleSheet("color: #fbbf24; font-size: 11.5px;")
        lay.addWidget(self._gen_avail_lbl)

        form = QGridLayout()
        form.setHorizontalSpacing(10)
        form.setVerticalSpacing(8)

        self._gen_lang_combo = QComboBox()
        self._gen_lang_combo.addItem("自动检测（英语 / 日语）", "auto")
        self._gen_lang_combo.addItem("日语 (日本語)", "ja")
        self._gen_lang_combo.addItem("英语 (English)", "en")
        current_lang = self._settings.whisper_language or "auto"
        lang_idx = self._gen_lang_combo.findData(current_lang)
        self._gen_lang_combo.setCurrentIndex(
            lang_idx if lang_idx >= 0 else self._gen_lang_combo.findData("auto")
        )
        self._gen_lang_combo.currentIndexChanged.connect(self._on_gen_language_changed)

        self._gen_model_combo = QComboBox()
        model_labels = {
            "tiny": "tiny（最快，质量一般，约 75MB）",
            "base": "base（较快，约 140MB）",
            "small": "small（推荐默认，约 460MB）",
            "medium": "medium（质量高，约 1.5GB）",
            "large-v3": "large-v3（日语最佳，约 3GB）",
            "large-v3-turbo": "large-v3-turbo（更快更省显存，约 1.6GB）",
        }
        for model_name in WHISPER_MODEL_CHOICES:
            self._gen_model_combo.addItem(model_labels.get(model_name, model_name), model_name)
        current_model = self._settings.whisper_model or DEFAULT_WHISPER_MODEL
        idx = self._gen_model_combo.findData(current_model)
        self._gen_model_combo.setCurrentIndex(idx if idx >= 0 else self._gen_model_combo.findData(DEFAULT_WHISPER_MODEL))

        self._gen_device_combo = QComboBox()
        for dev_value, dev_label in WHISPER_DEVICE_CHOICES:
            self._gen_device_combo.addItem(dev_label, dev_value)
        dev_idx = self._gen_device_combo.findData(self._settings.whisper_device or "auto")
        self._gen_device_combo.setCurrentIndex(dev_idx if dev_idx >= 0 else 0)

        self._gen_save_next_chk = QCheckBox("保存到视频同目录（否则保存到应用数据目录）")
        self._gen_save_next_chk.setChecked(True)
        self._gen_save_next_chk.toggled.connect(lambda _v: self._update_gen_output_hint())

        self._gen_output_hint = QLabel()
        self._gen_output_hint.setStyleSheet("color: #94a3b8; font-size: 11.5px;")
        self._gen_output_hint.setWordWrap(True)

        self._gen_ai_optimize_chk = QCheckBox("启用 AI 字幕优化（OpenCode Go）")
        self._gen_ai_optimize_chk.setChecked(bool(self._settings.ai_optimize_enabled))
        self._gen_ai_optimize_chk.toggled.connect(self._on_gen_ai_optimize_toggled)
        self._btn_gen_ai_settings = QPushButton("AI 设置...")
        self._btn_gen_ai_settings.clicked.connect(self.open_ai_settings_requested.emit)
        ai_row = QHBoxLayout()
        ai_row.setContentsMargins(0, 0, 0, 0)
        ai_row.setSpacing(8)
        ai_row.addWidget(self._gen_ai_optimize_chk)
        ai_row.addWidget(self._btn_gen_ai_settings)
        ai_row.addStretch(1)

        form.addWidget(QLabel("识别语言："), 0, 0)
        form.addWidget(self._gen_lang_combo, 0, 1)
        form.addWidget(QLabel("Whisper 模型："), 1, 0)
        form.addWidget(self._gen_model_combo, 1, 1)
        form.addWidget(QLabel("计算设备："), 2, 0)
        form.addWidget(self._gen_device_combo, 2, 1)
        form.addWidget(QLabel("输出位置："), 3, 0)
        form.addWidget(self._gen_save_next_chk, 3, 1)
        form.addWidget(QLabel("AI 优化："), 4, 0)
        form.addLayout(ai_row, 4, 1)
        form.setColumnStretch(1, 1)
        lay.addLayout(form)
        lay.addWidget(self._gen_output_hint)

        self._gen_ai_hint = QLabel("")
        self._gen_ai_hint.setWordWrap(True)
        self._gen_ai_hint.setStyleSheet("color: #94a3b8; font-size: 11.5px;")
        lay.addWidget(self._gen_ai_hint)
        self._update_gen_ai_hint()

        action_row = QHBoxLayout()
        self._btn_gen_start = QPushButton("🎙 开始生成字幕")
        self._btn_gen_start.setObjectName("primaryBtn")
        self._btn_gen_start.clicked.connect(self._start_generation)
        self._btn_gen_cancel = QPushButton("取消")
        self._btn_gen_cancel.setEnabled(False)
        self._btn_gen_cancel.clicked.connect(self._cancel_generation)
        action_row.addWidget(self._btn_gen_start)
        action_row.addWidget(self._btn_gen_cancel)
        action_row.addStretch(1)
        lay.addLayout(action_row)

        self._gen_progress_bar = QProgressBar()
        self._gen_progress_bar.setRange(0, 100)
        self._gen_progress_bar.setValue(0)
        self._gen_progress_bar.setTextVisible(True)
        lay.addWidget(self._gen_progress_bar)

        self._gen_status_lbl = QLabel("选择语言与模型后点击「开始生成字幕」。")
        self._gen_status_lbl.setWordWrap(True)
        self._gen_status_lbl.setStyleSheet("color: #7dd3fc; font-size: 12px;")
        lay.addWidget(self._gen_status_lbl)

        self._gen_preview_lbl = QLabel("")
        self._gen_preview_lbl.setWordWrap(True)
        self._gen_preview_lbl.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        lay.addWidget(self._gen_preview_lbl)

        note = QLabel(
            "提示：日语准确率建议使用 medium / large-v3 / large-v3-turbo；"
            "有 NVIDIA 显卡时可在「计算设备」选 GPU（需系统安装 CUDA/cuDNN，失败会自动回退 CPU）。"
            "生成期间可关闭本窗口，任务会在后台继续，重新打开仍可查看进度或取消。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #64748b; font-size: 11px;")
        lay.addWidget(note)
        lay.addStretch(1)
        return tab

    def _on_gen_language_changed(self, _index: int) -> None:
        """Remember the recognition language as soon as the user changes it."""
        language = str(self._gen_lang_combo.currentData() or "auto")
        self._settings.whisper_language = language
        self._update_gen_output_hint()
        self.generation_settings_changed.emit(self._settings)

    def _update_gen_output_hint(self) -> None:
        hint = getattr(self, "_gen_output_hint", None)
        if hint is None:
            return
        vp = self._get_video_path()
        if not vp:
            hint.setText("尚未打开视频；生成的字幕文件名形如 视频名.whisper.ja.srt / 视频名.whisper.en.srt")
            return
        target_dir = Path(vp).parent if self._gen_save_next_chk.isChecked() else self._download_fallback_dir
        model = self._gen_model_combo.currentData() or DEFAULT_WHISPER_MODEL
        lang = self._gen_lang_combo.currentData() or "auto"
        lang_tag = "ja/en" if lang == "auto" else lang
        hint.setText(f"输出路径示例：{target_dir / (Path(vp).stem + '.whisper.' + lang_tag + '.srt')}（模型：{model}）")

    def _on_gen_ai_optimize_toggled(self, checked: bool) -> None:
        self._settings.ai_optimize_enabled = bool(checked)
        self._update_gen_ai_hint()
        self.generation_settings_changed.emit(self._settings)

    def _update_gen_ai_hint(self) -> None:
        hint = getattr(self, "_gen_ai_hint", None)
        chk = getattr(self, "_gen_ai_optimize_chk", None)
        if hint is None or chk is None:
            return
        model = str(getattr(self._settings, "ai_optimize_model", "") or "").strip()
        model = model or DEFAULT_OPENCODE_GO_MODEL
        if not chk.isChecked():
            hint.setText("AI 优化已关闭：只保存并加载 Whisper 初版字幕。")
            hint.setStyleSheet("color: #94a3b8; font-size: 11.5px;")
            return
        key = str(getattr(self._settings, "ai_optimize_api_key", "") or "").strip()
        if not key:
            hint.setText(
                "⚠ 尚未填写 OpenCode Go API Key，将跳过 AI 优化；"
                "点击「AI 设置...」填写后生效。"
            )
            hint.setStyleSheet("color: #fbbf24; font-size: 11.5px;")
            return
        hint.setText(
            f"✅ 初版字幕保存后，将由 OpenCode Go · {model} 根据标题与上下文校正错词、"
            "同音字、专有名词与标点（消耗 API 额度；失败时自动保留初版）。"
        )
        hint.setStyleSheet("color: #4ade80; font-size: 11.5px;")

    def sync_generation_settings(self) -> None:
        """Refresh AI controls after settings were changed in the settings dialog."""
        if self._gen_running:
            return
        chk = getattr(self, "_gen_ai_optimize_chk", None)
        if chk is not None:
            chk.blockSignals(True)
            chk.setChecked(bool(self._settings.ai_optimize_enabled))
            chk.blockSignals(False)
        self._update_gen_ai_hint()

    def _start_generation(self) -> None:
        if self._gen_running:
            return
        vp = self._get_video_path()
        if not vp:
            QMessageBox.information(self, "提示", "请先打开一个本地视频文件，再从视频音轨生成字幕。")
            return
        if not Path(vp).is_file():
            QMessageBox.warning(self, "提示", f"视频文件不存在：\n{vp}")
            return

        language = str(self._gen_lang_combo.currentData() or "auto")
        model_size = str(self._gen_model_combo.currentData() or DEFAULT_WHISPER_MODEL)
        device = str(self._gen_device_combo.currentData() or "auto")
        save_next = self._gen_save_next_chk.isChecked()
        output_dir = Path(vp).parent if save_next else self._download_fallback_dir

        # Remember last used generation choices in the shared AppSettings.
        self._settings.whisper_language = language
        self._settings.whisper_model = model_size
        self._settings.whisper_device = device
        optimize_enabled = bool(self._gen_ai_optimize_chk.isChecked())
        self._settings.ai_optimize_enabled = optimize_enabled
        self.generation_settings_changed.emit(self._settings)
        ai_config = AiOptimizationConfig(
            enabled=optimize_enabled,
            provider=str(
                getattr(self._settings, "ai_optimize_provider", "") or OPENCODE_GO_PROVIDER
            ),
            api_key=str(getattr(self._settings, "ai_optimize_api_key", "") or "").strip(),
            model=str(getattr(self._settings, "ai_optimize_model", "") or "").strip()
            or DEFAULT_OPENCODE_GO_MODEL,
        )
        optimize_active = ai_config.ready
        media_title = ""
        media_metadata: dict[str, str] = {}
        if optimize_active:
            raw_meta = self._get_song_metadata() or {}
            if isinstance(raw_meta, dict):
                media_metadata = {
                    str(k): str(v)
                    for k, v in raw_meta.items()
                    if k != "title" and str(v or "").strip()
                }
                media_title = str(raw_meta.get("title") or "").strip()
            if not media_title:
                media_title = Path(vp).stem

        self._gen_running = True
        self._gen_cancel_event = threading.Event()
        self._btn_gen_start.setEnabled(False)
        self._btn_gen_cancel.setEnabled(True)
        self._gen_ai_optimize_chk.setEnabled(False)
        self._btn_gen_ai_settings.setEnabled(False)
        self._gen_progress_bar.setValue(0)
        self._gen_preview_lbl.setText("")
        self._gen_status_lbl.setText("准备生成字幕（首次使用该模型会自动下载，请耐心等待）...")
        self._tabs.setCurrentIndex(3)

        cancel_event = self._gen_cancel_event

        def _worker() -> None:
            try:
                extra_kwargs: dict[str, object] = {}
                if optimize_active:
                    extra_kwargs = {
                        "optimize_config": ai_config,
                        "media_title": media_title,
                        "media_metadata": media_metadata,
                    }
                result = generate_subtitles_for_video(
                    vp,
                    language=language,
                    model_size=model_size,
                    device=device,
                    output_dir=output_dir,
                    progress_callback=lambda frac, text, dur: self._gen_progress.emit(
                        {"fraction": frac, "text": text, "duration_ms": dur}
                    ),
                    status_callback=lambda msg: self._gen_progress.emit({"status": msg}),
                    cancel_event=cancel_event,
                    **extra_kwargs,
                )
                ai_error = str(getattr(result, "ai_error", "") or "")
                self._gen_finished.emit(
                    {
                        "ok": True,
                        "path": str(result.output_path or ""),
                        "language": result.language,
                        "cues": len(result.cues),
                        "ai_optimized": bool(getattr(result, "ai_optimized", False)),
                        "ai_changed": int(getattr(result, "ai_changed_count", 0) or 0),
                        "ai_rechecked": int(getattr(result, "ai_rechecked_count", 0) or 0),
                        "ai_error": ai_error,
                    }
                )
            except SubtitleGenerationCancelled as exc:
                self._gen_finished.emit({"ok": False, "cancelled": True, "error": str(exc)})
            except Exception as exc:
                self._gen_finished.emit({"ok": False, "error": str(exc)})

        threading.Thread(target=_worker, daemon=True).start()

    def _cancel_generation(self) -> None:
        if self._gen_cancel_event is not None and self._gen_running:
            self._gen_cancel_event.set()
            self._btn_gen_cancel.setEnabled(False)
            self._gen_status_lbl.setText("正在取消字幕生成（等待当前片段处理结束）...")

    def _on_gen_progress(self, info: object) -> None:
        if not isinstance(info, dict):
            return
        status = str(info.get("status") or "")
        if status:
            self._gen_status_lbl.setText(status)
            self._gen_progress_bar.setRange(0, 0)  # indeterminate while loading model
        if "fraction" in info:
            frac = max(0.0, min(1.0, float(info.get("fraction") or 0.0)))
            if self._gen_progress_bar.maximum() == 0:
                self._gen_progress_bar.setRange(0, 100)
            self._gen_progress_bar.setValue(int(round(frac * 100)))
            text = str(info.get("text") or "").strip()
            if text:
                self._gen_preview_lbl.setText(f"最近识别：{text[-120:]}")
            if self._gen_progress_bar.maximum() == 0:
                self._gen_progress_bar.setValue(int(round(frac * 100)))

    def _on_gen_finished(self, info: object) -> None:
        self._gen_running = False
        self._gen_cancel_event = None
        self._btn_gen_start.setEnabled(True)
        self._btn_gen_cancel.setEnabled(False)
        self._gen_ai_optimize_chk.setEnabled(True)
        self._btn_gen_ai_settings.setEnabled(True)
        if self._gen_progress_bar.maximum() == 0:
            self._gen_progress_bar.setRange(0, 100)
        if not isinstance(info, dict):
            return
        if info.get("cancelled"):
            self._gen_progress_bar.setValue(0)
            self._gen_status_lbl.setText("已取消字幕生成。")
            return
        error = str(info.get("error") or "")
        if error:
            self._gen_progress_bar.setValue(0)
            self._gen_status_lbl.setText(f"生成失败：{error}")
            QMessageBox.warning(self, "字幕生成失败", error)
            return
        self._gen_progress_bar.setValue(100)
        path = str(info.get("path") or "")
        lang = str(info.get("language") or "")
        cues_n = int(info.get("cues") or 0)
        ai_optimized = bool(info.get("ai_optimized"))
        ai_changed = int(info.get("ai_changed") or 0)
        ai_rechecked = int(info.get("ai_rechecked") or 0)
        ai_error = str(info.get("ai_error") or "")
        base_status = f"✅ 已生成 {cues_n} 句{language_label(lang)}字幕并加载：{path}"
        if ai_optimized:
            if ai_changed:
                note = f" · AI 已优化 {ai_changed} 处"
            else:
                note = " · AI 已校验（无需修改）"
            if ai_rechecked:
                note += f" · 重新识别 {ai_rechecked} 处问题片段"
            if ai_error:
                note += f"（部分批次失败：{ai_error}）"
            self._gen_status_lbl.setText(base_status + note)
        elif ai_error:
            if ai_rechecked:
                base_status += f" · 已重新识别 {ai_rechecked} 处问题片段"
            self._gen_status_lbl.setText(
                base_status + f"\n⚠ AI 优化未应用：{ai_error}（已保留 Whisper 初版）"
            )
        else:
            self._gen_status_lbl.setText(base_status)
        if path and Path(path).is_file():
            self.generated_subtitle_ready.emit(path, lang)
            self.refresh_state()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        timer = getattr(self, "_time_timer", None)
        if timer is not None and not timer.isActive():
            timer.start()

    def shutdown(self) -> None:
        """Cancel an in-flight generation when the application is exiting."""
        cancel_event = self._gen_cancel_event
        if cancel_event is not None and self._gen_running:
            cancel_event.set()

    def closeEvent(self, event) -> None:
        timer = getattr(self, "_time_timer", None)
        if timer is not None:
            timer.stop()
        # Closing only hides the dialog: a running Whisper job keeps going in
        # the background, and reopening this dialog shows its live progress.
        super().closeEvent(event)
