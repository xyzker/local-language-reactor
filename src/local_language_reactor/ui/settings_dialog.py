"""Settings, Vocabulary Book, CSV Export, API Key Config, and Shortcuts Guide dialog."""

from __future__ import annotations

import csv
import threading
from datetime import date
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor.config import FONT_PRESETS, AppSettings
from local_language_reactor.dictionary.romaji import format_reading_with_romaji
from local_language_reactor.subtitles.ai_optimizer import (
    DEFAULT_OPENCODE_GO_MODEL,
    OPENCODE_GO_BASE_URL,
    OPENCODE_GO_MODEL_CHOICES,
    OPENCODE_GO_PROVIDER,
)


class SettingsVocabDialog(QDialog):
    """Mirrors youtube-language-reactor popup: Settings, Vocabulary Book, and Shortcuts."""

    settings_changed = Signal(object)  # AppSettings
    reset_sub_pos_requested = Signal()
    pronounce_word_requested = Signal(str)
    vocab_removed = Signal(str)
    _probe_done = Signal(object)  # list[dict]

    def __init__(
        self,
        settings: AppSettings,
        get_vocab: Callable[[], list[dict]],
        initial_tab: int = 0,
        parent: QWidget | None = None,
        probe_translations: Callable[[], list[dict]] | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("设置与生词本 · Local Language Reactor")
        self.resize(720, 600)
        self._fit_done = False
        self._settings = settings
        self._get_vocab = get_vocab
        self._probe_translations = probe_translations
        self._loading = True
        self._probe_done.connect(self._on_probe_done)

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)

        self._tabs = QTabWidget()
        self._tabs.addTab(self._build_settings_tab(), "⚙ 学习与字幕设置")
        self._tabs.addTab(self._build_vocab_tab(), "★ 生词本管理")
        self._tabs.addTab(self._build_shortcuts_tab(), "⌨ 快捷键说明")
        self._tabs.addTab(self._build_ai_tab(), "🤖 AI 字幕优化")
        self._tabs.setCurrentIndex(max(0, min(self._tabs.count() - 1, initial_tab)))
        root.addWidget(self._tabs)

        self._load_settings_into_ui()
        self._loading = False
        self.refresh_vocab()

    def showEvent(self, event) -> None:  # noqa: N802 (Qt naming)
        super().showEvent(event)
        if not self._fit_done:
            self._fit_done = True
            self._fit_and_center_on_screen()

    def _fit_and_center_on_screen(self) -> None:
        """Keep the whole dialog (including its bottom edge) inside the available screen area."""
        screen = self.screen() or QApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        margin = 16
        max_w = max(360, avail.width() - margin * 2)
        max_h = max(280, avail.height() - margin * 2)
        min_hint = self.minimumSizeHint()
        w = min(max(self.width(), min_hint.width()), max_w)
        h = min(max(self.height(), min_hint.height()), max_h)
        self.resize(w, h)

        parent = self.parentWidget()
        ref = parent.frameGeometry() if parent is not None and parent.isVisible() else avail
        x = max(avail.left(), min(ref.center().x() - w // 2, avail.right() - w + 1))
        y = max(avail.top(), min(ref.center().y() - h // 2, avail.bottom() - h + 1))
        self.move(x, y)

    def _wrap_scrollable(self, content: QWidget) -> QScrollArea:
        """Wrap tall tab content in a scroll area so the dialog never exceeds the screen height."""
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        scroll.viewport().setStyleSheet("background: transparent;")
        scroll.setWidget(content)
        return scroll

    def _build_settings_tab(self) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        g1 = QGroupBox("查词与发音")
        f1 = QFormLayout(g1)
        f1.setSpacing(8)

        self._chk_enabled = QCheckBox("开启互动字幕浮层（英语 / 日语）")
        self._combo_trigger = QComboBox()
        self._combo_trigger.addItem("悬停 + 点击", "hover")
        self._combo_trigger.addItem("仅点击查词", "click")

        self._combo_learning_lang = QComboBox()
        self._combo_learning_lang.addItem("自动检测（英语 / 日语）", "auto")
        self._combo_learning_lang.addItem("英语 (English)", "en")
        self._combo_learning_lang.addItem("日语 (日本語)", "ja")

        self._chk_auto_pron = QCheckBox("悬停单词时自动发音")
        self._chk_auto_pause = QCheckBox("查词自动暂停（悬停离开恢复，点击固定卡片）")

        self._combo_accent = QComboBox()
        self._combo_accent.addItem("美式 (US)", "us")
        self._combo_accent.addItem("英式 (UK)", "uk")

        self._combo_engine = QComboBox()
        self._combo_engine.addItem("词典真人语音优先（离线降级 TTS）", "auto")
        self._combo_engine.addItem("本地系统 TTS（零延迟）", "tts")

        self._spin_rate = QDoubleSpinBox()
        self._spin_rate.setRange(0.6, 1.5)
        self._spin_rate.setSingleStep(0.1)
        self._spin_rate.setSuffix(" x")

        f1.addRow("总开关：", self._chk_enabled)
        f1.addRow("学习语言：", self._combo_learning_lang)
        f1.addRow("查词触发：", self._combo_trigger)
        f1.addRow("自动发音：", self._chk_auto_pron)
        f1.addRow("自动暂停：", self._chk_auto_pause)
        f1.addRow("英语发音口音：", self._combo_accent)
        f1.addRow("发音引擎：", self._combo_engine)
        f1.addRow("朗读语速：", self._spin_rate)
        lay.addWidget(g1)

        g2 = QGroupBox("字幕样式与快捷键")
        f2 = QFormLayout(g2)
        f2.setSpacing(8)

        self._chk_cn = QCheckBox("显示双语整句中文翻译")
        self._combo_tx = QComboBox()
        self._combo_tx.addItem("自动（微软 → 谷歌 → MyMemory）", "auto")
        self._combo_tx.addItem("优先微软 Edge（免 Key，推荐）", "microsoft")
        self._combo_tx.addItem("优先 Google 翻译", "google")
        self._combo_tx.addItem("优先 MyMemory", "mymemory")

        self._btn_probe_tx = QPushButton("测试翻译源")
        self._btn_probe_tx.clicked.connect(self._start_probe)
        self._lbl_probe_tx = QLabel("未测试")
        self._lbl_probe_tx.setWordWrap(True)
        probe_row = QWidget()
        probe_lay = QHBoxLayout(probe_row)
        probe_lay.setContentsMargins(0, 0, 0, 0)
        probe_lay.addWidget(self._btn_probe_tx)
        probe_lay.addWidget(self._lbl_probe_tx, 1)

        self._chk_sb = QCheckBox("显示右侧字幕时间轴栏")
        self._chk_shortcuts = QCheckBox("开启 A / S / D 快捷切句（上一句 / 重播 / 下一句）")

        self._combo_font = QComboBox()
        for preset in FONT_PRESETS:
            self._combo_font.addItem(preset["label"], preset["id"])

        self._spin_font_size = QSpinBox()
        self._spin_font_size.setRange(16, 40)
        self._spin_font_size.setSuffix(" px")

        pos_row = QHBoxLayout()
        btn_reset_pos = QPushButton("恢复默认底部居中")
        btn_reset_pos.clicked.connect(self.reset_sub_pos_requested.emit)
        pos_row.addWidget(btn_reset_pos)
        pos_row.addStretch(1)

        f2.addRow("中文译文：", self._chk_cn)
        f2.addRow("翻译源：", self._combo_tx)
        f2.addRow("翻译源测试：", probe_row)
        f2.addRow("侧边字幕栏：", self._chk_sb)
        f2.addRow("字幕字体：", self._combo_font)
        f2.addRow("字幕字号：", self._spin_font_size)
        f2.addRow("字幕位置：", pos_row)
        f2.addRow("快捷切句：", self._chk_shortcuts)
        lay.addWidget(g2)

        g3 = QGroupBox("在线字幕搜索 API 密钥（可选，不填也可使用 OpenSubtitles / 迅雷 / 射手 / YTS / ASSRT）")
        f3 = QFormLayout(g3)
        f3.setSpacing(6)
        self._edit_os_key = QLineEdit()
        self._edit_os_key.setPlaceholderText("OpenSubtitles REST Api-Key (可选)")
        self._edit_assrt_token = QLineEdit()
        self._edit_assrt_token.setPlaceholderText("ASSRT API Token (可选)")
        self._edit_subdl_key = QLineEdit()
        self._edit_subdl_key.setPlaceholderText("SubDL API Key (可选)")
        f3.addRow("OpenSubtitles Key：", self._edit_os_key)
        f3.addRow("ASSRT Token：", self._edit_assrt_token)
        f3.addRow("SubDL Key：", self._edit_subdl_key)
        lay.addWidget(g3)

        ai_status_row = QHBoxLayout()
        self._lbl_ai_settings_status = QLabel()
        self._lbl_ai_settings_status.setWordWrap(True)
        self._lbl_ai_settings_status.setStyleSheet("color: #94a3b8; font-size: 11.5px;")
        btn_open_ai_settings = QPushButton("打开 AI 字幕优化设置")
        btn_open_ai_settings.clicked.connect(
            lambda: self._tabs.setCurrentIndex(self._tabs.indexOf(self._ai_tab))
        )
        ai_status_row.addWidget(self._lbl_ai_settings_status, 1)
        ai_status_row.addWidget(btn_open_ai_settings)
        lay.addLayout(ai_status_row)

        for w in (
            self._chk_enabled,
            self._chk_auto_pron,
            self._chk_auto_pause,
            self._chk_cn,
            self._chk_sb,
            self._chk_shortcuts,
        ):
            w.toggled.connect(self._emit_settings)
        for c in (self._combo_trigger, self._combo_accent, self._combo_engine, self._combo_font, self._combo_tx, self._combo_learning_lang):
            c.currentIndexChanged.connect(self._emit_settings)
        self._spin_rate.valueChanged.connect(self._emit_settings)
        self._spin_font_size.valueChanged.connect(self._emit_settings)
        for e in (self._edit_os_key, self._edit_assrt_token, self._edit_subdl_key):
            e.editingFinished.connect(self._emit_settings)

        lay.addStretch(1)
        tab = self._wrap_scrollable(content)
        self._settings_tab = tab
        return tab

    def _build_ai_tab(self) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(10)

        intro = QLabel(
            "Whisper 生成初版字幕后，可自动请求 OpenCode Go 的 deepseek-v4.1-flash 模型，"
            "根据视频标题、媒体信息（歌手/专辑）以及字幕前后文上下文校正错词、同音字、"
            "专有名词、标点与断句。请求只发送标题、媒体信息与字幕文本，不发送音频或视频文件；"
            "AI 请求失败时自动保留 Whisper 初版字幕。"
        )
        intro.setWordWrap(True)
        intro.setStyleSheet("color: #cbd5e1; font-size: 12px;")
        lay.addWidget(intro)

        group = QGroupBox("OpenCode Go API 设置")
        form = QFormLayout(group)
        form.setSpacing(8)

        self._chk_ai_optimize = QCheckBox("Whisper 生成初版字幕后，自动请求大模型优化字幕")
        self._combo_ai_provider = QComboBox()
        self._combo_ai_provider.addItem("OpenCode Go", OPENCODE_GO_PROVIDER)
        self._edit_ai_key = QLineEdit()
        self._edit_ai_key.setEchoMode(QLineEdit.EchoMode.PasswordEchoOnEdit)
        self._edit_ai_key.setPlaceholderText("粘贴 OpenCode Go API Key（在 opencode.ai/auth 获取）")
        self._combo_ai_model = QComboBox()
        self._combo_ai_model.setEditable(True)
        for model_name in OPENCODE_GO_MODEL_CHOICES:
            self._combo_ai_model.addItem(model_name)

        endpoint = QLabel(f"{OPENCODE_GO_BASE_URL}/chat/completions")
        endpoint.setWordWrap(True)
        endpoint.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        endpoint.setStyleSheet("color: #94a3b8; font-size: 11.5px;")

        form.addRow("启用：", self._chk_ai_optimize)
        form.addRow("API 服务：", self._combo_ai_provider)
        form.addRow("API Key：", self._edit_ai_key)
        form.addRow("模型：", self._combo_ai_model)
        form.addRow("请求地址：", endpoint)
        lay.addWidget(group)

        note = QLabel(
            "说明：请求头会携带 Authorization: Bearer <API Key>、User-Agent 与 OpenCode Go "
            "要求的 x-opencode-session（同一轮优化复用同一会话 ID）。模型列表可能随订阅变化，"
            "可手动输入模型名；默认 deepseek-v4.1-flash。"
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #64748b; font-size: 11px;")
        lay.addWidget(note)
        lay.addStretch(1)

        self._chk_ai_optimize.toggled.connect(self._emit_settings)
        self._combo_ai_provider.currentIndexChanged.connect(self._emit_settings)
        self._edit_ai_key.editingFinished.connect(self._emit_settings)
        self._combo_ai_model.currentIndexChanged.connect(self._emit_settings)
        if self._combo_ai_model.lineEdit() is not None:
            self._combo_ai_model.lineEdit().editingFinished.connect(self._emit_settings)
        tab = self._wrap_scrollable(content)
        self._ai_tab = tab
        return tab

    def _load_settings_into_ui(self) -> None:
        s = self._settings
        self._chk_enabled.setChecked(s.enabled)
        self._set_combo_data(self._combo_learning_lang, s.learning_language)
        self._set_combo_data(self._combo_trigger, s.trigger_mode)
        self._chk_auto_pron.setChecked(s.auto_pronounce_on_hover)
        self._chk_auto_pause.setChecked(s.auto_pause_on_hover)
        self._set_combo_data(self._combo_accent, s.accent)
        self._set_combo_data(self._combo_engine, s.audio_engine)
        self._spin_rate.setValue(s.speech_rate)
        self._chk_cn.setChecked(s.show_line_translation)
        self._set_combo_data(self._combo_tx, s.translation_provider)
        self._chk_sb.setChecked(s.show_sidebar)
        self._set_combo_data(self._combo_font, s.font_family)
        self._spin_font_size.setValue(s.font_size)
        self._chk_shortcuts.setChecked(s.keyboard_shortcuts)
        self._edit_os_key.setText(s.opensubtitles_api_key)
        self._edit_assrt_token.setText(s.assrt_token)
        self._edit_subdl_key.setText(s.subdl_api_key)
        self._chk_ai_optimize.setChecked(bool(s.ai_optimize_enabled))
        self._set_combo_data(
            self._combo_ai_provider, s.ai_optimize_provider or OPENCODE_GO_PROVIDER
        )
        self._edit_ai_key.setText(s.ai_optimize_api_key or "")
        ai_model = (s.ai_optimize_model or DEFAULT_OPENCODE_GO_MODEL).strip()
        ai_model = ai_model or DEFAULT_OPENCODE_GO_MODEL
        idx = self._combo_ai_model.findText(ai_model)
        if idx >= 0:
            self._combo_ai_model.setCurrentIndex(idx)
        else:
            self._combo_ai_model.setEditText(ai_model)
        self._refresh_ai_settings_status()

    # -------------------- Translation provider probe --------------------
    def _start_probe(self) -> None:
        if self._probe_translations is None:
            self._lbl_probe_tx.setText("当前环境不支持测试")
            return
        self._btn_probe_tx.setEnabled(False)
        self._lbl_probe_tx.setText("测试中…")
        probe = self._probe_translations

        def _worker() -> None:
            try:
                results = probe()
            except Exception:
                results = []
            self._probe_done.emit(results)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_probe_done(self, results: object) -> None:
        self._btn_probe_tx.setEnabled(True)
        names = {"microsoft": "微软", "google": "谷歌", "mymemory": "MyMemory"}
        parts: list[str] = []
        if isinstance(results, list):
            for row in results:
                if not isinstance(row, dict):
                    continue
                provider = str(row.get("provider", ""))
                label = names.get(provider, provider or "未知")
                if row.get("ok"):
                    parts.append(f"✅ {label} {int(row.get('latency_ms', 0))}ms")
                else:
                    parts.append(f"❌ {label} 不可用")
        self._lbl_probe_tx.setText(" · ".join(parts) if parts else "测试失败：无法连接任何翻译源")

    def sync_settings(self, settings: AppSettings) -> None:
        """Refresh UI controls from updated AppSettings without emitting change signals."""
        self._settings = settings
        self._loading = True
        try:
            self._load_settings_into_ui()
        finally:
            self._loading = False

    @staticmethod
    def _set_combo_data(combo: QComboBox, value: str) -> None:
        idx = combo.findData(value)
        if idx >= 0:
            combo.setCurrentIndex(idx)

    def _emit_settings(self) -> None:
        if self._loading:
            return
        s = self._settings
        s.enabled = self._chk_enabled.isChecked()
        s.learning_language = str(self._combo_learning_lang.currentData() or "auto")
        s.trigger_mode = str(self._combo_trigger.currentData() or "hover")
        s.auto_pronounce_on_hover = self._chk_auto_pron.isChecked()
        s.auto_pause_on_hover = self._chk_auto_pause.isChecked()
        s.accent = str(self._combo_accent.currentData() or "us")
        s.audio_engine = str(self._combo_engine.currentData() or "auto")
        s.speech_rate = round(self._spin_rate.value(), 2)
        s.show_line_translation = self._chk_cn.isChecked()
        s.translation_provider = str(self._combo_tx.currentData() or "auto")
        s.show_sidebar = self._chk_sb.isChecked()
        s.font_family = str(self._combo_font.currentData() or "default")
        s.font_size = self._spin_font_size.value()
        s.keyboard_shortcuts = self._chk_shortcuts.isChecked()
        s.opensubtitles_api_key = self._edit_os_key.text().strip()
        s.assrt_token = self._edit_assrt_token.text().strip()
        s.subdl_api_key = self._edit_subdl_key.text().strip()
        s.ai_optimize_enabled = self._chk_ai_optimize.isChecked()
        provider = str(self._combo_ai_provider.currentData() or OPENCODE_GO_PROVIDER).strip().lower()
        s.ai_optimize_provider = provider if provider == OPENCODE_GO_PROVIDER else OPENCODE_GO_PROVIDER
        s.ai_optimize_api_key = self._edit_ai_key.text().strip()
        s.ai_optimize_model = (
            self._combo_ai_model.currentText().strip() or DEFAULT_OPENCODE_GO_MODEL
        )
        self._refresh_ai_settings_status()
        self.settings_changed.emit(s)

    def _refresh_ai_settings_status(self) -> None:
        label = getattr(self, "_lbl_ai_settings_status", None)
        if label is None:
            return
        enabled = self._chk_ai_optimize.isChecked()
        has_key = bool(self._edit_ai_key.text().strip())
        model = (self._combo_ai_model.currentText().strip() or DEFAULT_OPENCODE_GO_MODEL)
        if not enabled:
            label.setText("AI 字幕优化已关闭：Whisper 仅保存并加载初版字幕。")
        elif not has_key:
            label.setText("AI 字幕优化已开启，但尚未填写 OpenCode Go API Key（生成时会跳过 AI 优化）。")
            label.setStyleSheet("color: #fbbf24; font-size: 11.5px;")
            return
        else:
            label.setText(f"AI 字幕优化已开启：OpenCode Go · {model}。")
            label.setStyleSheet("color: #4ade80; font-size: 11.5px;")
            return
        label.setStyleSheet("color: #94a3b8; font-size: 11.5px;")

    # -------------------- Tab 2: Vocabulary --------------------
    def _build_vocab_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setContentsMargins(12, 12, 12, 12)
        lay.setSpacing(8)

        bar = QHBoxLayout()
        self._vocab_search = QLineEdit()
        self._vocab_search.setPlaceholderText("搜索生词、中文释义或例句上下文...")
        self._vocab_search.textChanged.connect(self.refresh_vocab)

        self._vocab_count_lbl = QLabel("共 0 词")
        self._vocab_count_lbl.setStyleSheet("color: #7dd3fc; font-weight: 600;")

        btn_export = QPushButton("导出 CSV (Excel / Anki)")
        btn_export.setObjectName("primaryBtn")
        btn_export.clicked.connect(self._export_csv)

        bar.addWidget(self._vocab_search, 1)
        bar.addWidget(self._vocab_count_lbl)
        bar.addWidget(btn_export)
        lay.addLayout(bar)

        self._vocab_table = QTableWidget(0, 5)
        self._vocab_table.setHorizontalHeaderLabels(["单词", "音标", "中文释义", "字幕原句", "操作"])
        self._vocab_table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        self._vocab_table.verticalHeader().setVisible(False)
        hdr = self._vocab_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(4, QHeaderView.ResizeMode.ResizeToContents)
        lay.addWidget(self._vocab_table, 1)
        return tab

    def refresh_vocab(self) -> None:
        items = self._get_vocab()
        q = self._vocab_search.text().strip().lower()
        filtered = [
            it
            for it in items
            if not q
            or q in str(it.get("word", "")).lower()
            or q in str(it.get("chineseSummary", "")).lower()
            or q in str(it.get("context", "")).lower()
        ]
        self._vocab_count_lbl.setText(f"共 {len(items)} 词")
        self._vocab_table.setRowCount(0)
        for it in filtered:
            row = self._vocab_table.rowCount()
            self._vocab_table.insertRow(row)
            w = str(it.get("word", ""))
            self._vocab_table.setItem(row, 0, QTableWidgetItem(w))
            phonetic = format_reading_with_romaji(str(it.get("phonetic", "")), w)
            self._vocab_table.setItem(row, 1, QTableWidgetItem(phonetic))
            self._vocab_table.setItem(row, 2, QTableWidgetItem(str(it.get("chineseSummary", ""))))
            self._vocab_table.setItem(row, 3, QTableWidgetItem(str(it.get("context", ""))))

            op_widget = QWidget()
            op_lay = QHBoxLayout(op_widget)
            op_lay.setContentsMargins(4, 2, 4, 2)
            op_lay.setSpacing(4)
            spk = QPushButton("🔊")
            spk.clicked.connect(lambda _chk=False, word=w: self.pronounce_word_requested.emit(word))
            rm = QPushButton("删除")
            rm.clicked.connect(lambda _chk=False, word=w: self._remove_vocab_word(word))
            op_lay.addWidget(spk)
            op_lay.addWidget(rm)
            self._vocab_table.setCellWidget(row, 4, op_widget)

    def _remove_vocab_word(self, word: str) -> None:
        self.vocab_removed.emit(word)
        self.refresh_vocab()

    def _export_csv(self) -> None:
        items = self._get_vocab()
        if not items:
            QMessageBox.information(self, "提示", "生词本为空，先在字幕上点击或按 R 收藏单词吧。")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "导出 CSV 生词本",
            f"local-vocab-{date.today().isoformat()}.csv",
            "CSV 文件 (*.csv)",
        )
        if not path:
            return
        with open(path, "w", encoding="utf-8-sig", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Word", "Phonetic", "Chinese", "Context"])
            for it in items:
                word = str(it.get("word", ""))
                writer.writerow(
                    [
                        word,
                        format_reading_with_romaji(str(it.get("phonetic", "")), word),
                        it.get("chineseSummary", ""),
                        it.get("context", ""),
                    ]
                )
        QMessageBox.information(self, "导出成功", f"已导出 {len(items)} 个生词到:\n{path}")

    # -------------------- Tab 3: Shortcuts --------------------
    def _build_shortcuts_tab(self) -> QWidget:
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setContentsMargins(12, 12, 12, 12)

        table = QTableWidget(0, 2)
        table.setHorizontalHeaderLabels(["按键", "功能说明"])
        table.setEditTriggers(QTableWidget.EditTrigger.NoEditTriggers)
        table.verticalHeader().setVisible(False)
        table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
        table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)

        rows = [
            ("A", "上一句字幕（精确跳转到上一条原文字幕开头）"),
            ("S", "重播当前句（从头播放当前原文字幕）"),
            ("D", "下一句字幕（精确跳转到下一条原文字幕开头）"),
            ("Space", "播放 / 暂停视频"),
            ("← / →", "快退 5 秒 / 快进 5 秒"),
            ("↑ / ↓", "音量增加 / 减小"),
            ("Shift + ↑ / ↓", "画面亮度增加 / 减小（点击控制栏 ☀ 打开亮度面板）"),
            ("R", "打开单词释义卡片时，收藏 / 移出生词本"),
            ("Esc", "关闭释义卡片（若因查词暂停则自动恢复播放）；或退出全屏"),
            ("F / 双击画面", "进入 / 退出全屏播放"),
            ("T", "打开 / 关闭右侧字幕侧边栏"),
            ("[ / ]", "快速微调字幕时间轴提前 0.1s / 延后 0.1s"),
        ]
        for k, desc in rows:
            r = table.rowCount()
            table.insertRow(r)
            ki = QTableWidgetItem(k)
            ki.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            table.setItem(r, 0, ki)
            table.setItem(r, 1, QTableWidgetItem(desc))

        lay.addWidget(table)
        return self._wrap_scrollable(content)
