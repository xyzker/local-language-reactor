"""Floating Language Reactor-style dictionary card widget."""

from __future__ import annotations

import html

from PySide6.QtCore import QEvent, QPoint, QRect, Qt, Signal
from PySide6.QtGui import QFontMetrics
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor.dictionary.japanese import is_japanese_text
from local_language_reactor.dictionary.romaji import format_reading_with_romaji
from local_language_reactor.dictionary.service import WordEntry
from local_language_reactor.dictionary.tokenizer import count_phrase_words
from local_language_reactor.ui import enable_mouse_tracking

MAX_TOOLTIP_EXAMPLES = 2
CARD_WIDTH = 400
MAX_CARD_HEIGHT = 500


class DictionaryTooltip(QFrame):
    """Floating dark dictionary card showing IPA, Chinese meanings, examples, and audio controls."""

    hovered_changed = Signal(bool)
    pronounce_requested = Signal(str, str)  # (text, audio_url)
    toggle_save_requested = Signal(str)  # normalized word
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("dictTooltip")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setFixedWidth(CARD_WIDTH)
        self.setMaximumHeight(MAX_CARD_HEIGHT)
        self.hide()

        self._word = ""
        self._display_word = ""
        self._entry: WordEntry | None = None
        self._accent = "us"
        self._is_saved = False
        self._is_pinned = False
        self._is_phrase = False

        self.setStyleSheet("""
            QFrame#dictTooltip {
                background-color: #131722;
                border: 1px solid rgba(148, 163, 184, 0.34);
                border-radius: 14px;
            }
            QLabel#ttWord {
                font-size: 21px;
                font-weight: 700;
                color: #ffffff;
            }
            QLabel#ttWord[phrase="true"] {
                font-size: 16.5px;
            }
            QLabel#ttLemma {
                font-size: 11px;
                color: #94a3b8;
                background-color: rgba(148, 163, 184, 0.16);
                border-radius: 9px;
                padding: 2px 8px;
            }
            QPushButton#ttIconBtn {
                min-width: 28px;
                max-width: 28px;
                min-height: 28px;
                max-height: 28px;
                border-radius: 8px;
                border: 1px solid rgba(148, 163, 184, 0.24);
                background-color: rgba(30, 41, 59, 0.78);
                color: #cbd5e1;
                font-size: 14px;
                padding: 0;
            }
            QPushButton#ttIconBtn:hover {
                border-color: rgba(56, 189, 248, 0.6);
                background-color: rgba(56, 189, 248, 0.24);
                color: #ffffff;
            }
            QPushButton#ttIconBtn[saved="true"] {
                color: #facc15;
                border-color: rgba(250, 204, 21, 0.55);
                background-color: rgba(250, 204, 21, 0.16);
            }
            QPushButton#ttSpeakBtn {
                border: 1px solid rgba(56, 189, 248, 0.4);
                background-color: rgba(56, 189, 248, 0.15);
                color: #7dd3fc;
                border-radius: 14px;
                padding: 4px 12px;
                font-size: 12.5px;
            }
            QPushButton#ttSpeakBtn:hover {
                background-color: rgba(56, 189, 248, 0.3);
                color: #ffffff;
            }
            QLabel#ttAltIpa {
                font-size: 11.5px;
                color: #94a3b8;
                background-color: rgba(148, 163, 184, 0.12);
                border-radius: 8px;
                padding: 2px 8px;
            }
            QFrame#ttDivider {
                background-color: rgba(148, 163, 184, 0.18);
                max-height: 1px;
                min-height: 1px;
            }
            QScrollArea#ttScroll {
                background: transparent;
                border: none;
            }
            QWidget#ttScrollBody {
                background: transparent;
            }
            QLabel#ttPos {
                font-size: 11px;
                font-weight: 700;
                color: #38bdf8;
                background-color: rgba(56, 189, 248, 0.15);
                border-radius: 5px;
                padding: 2px 6px;
            }
            QLabel#ttMeaning {
                font-size: 13px;
                color: #f1f5f9;
            }
            QLabel#ttContraction {
                font-size: 12px;
                color: #94a3b8;
            }
            QLabel#ttSecTitle {
                font-size: 11px;
                font-weight: 700;
                color: #38bdf8;
            }
            QFrame#ttExCard {
                background-color: rgba(30, 41, 59, 0.55);
                border: 1px solid rgba(148, 163, 184, 0.14);
                border-radius: 8px;
            }
            QPushButton#ttExSpeak {
                border: none;
                background: transparent;
                color: #7dd3fc;
                padding: 1px 3px;
                font-size: 12px;
            }
            QPushButton#ttExSpeak:hover {
                background-color: rgba(56, 189, 248, 0.22);
                border-radius: 4px;
            }
            QLabel#ttExEn {
                font-size: 12.5px;
                color: #e2e8f0;
            }
            QLabel#ttExCn {
                font-size: 12px;
                color: #94a3b8;
            }
            QLabel#ttFooter {
                font-size: 11px;
                color: #64748b;
            }
        """)

        self._root_layout = QVBoxLayout(self)
        self._root_layout.setContentsMargins(15, 13, 15, 12)
        self._root_layout.setSpacing(8)

        # Header
        self._header_widget = QWidget()
        header_row = QHBoxLayout(self._header_widget)
        header_row.setContentsMargins(0, 0, 0, 0)
        header_row.setSpacing(8)
        self._word_lbl = QLabel()
        self._word_lbl.setObjectName("ttWord")
        self._word_lbl.setWordWrap(True)
        self._word_lbl.setMaximumWidth(CARD_WIDTH - 110)
        self._word_lbl.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        self._lemma_lbl = QLabel()
        self._lemma_lbl.setObjectName("ttLemma")
        self._lemma_lbl.hide()

        header_row.addWidget(self._word_lbl)
        header_row.addWidget(self._lemma_lbl)
        header_row.addStretch(1)

        self._save_btn = QPushButton("☆")
        self._save_btn.setObjectName("ttIconBtn")
        self._save_btn.setToolTip("加入 / 移出生词本 (R)")
        self._save_btn.clicked.connect(lambda: self.toggle_save_requested.emit(self._word))

        self._close_btn = QPushButton("×")
        self._close_btn.setObjectName("ttIconBtn")
        self._close_btn.setToolTip("关闭 (Esc)")
        self._close_btn.clicked.connect(self.close_requested.emit)

        header_row.addWidget(self._save_btn)
        header_row.addWidget(self._close_btn)
        self._root_layout.addWidget(self._header_widget)

        # Phonetic row
        self._phonetic_widget = QWidget()
        phonetic_row = QHBoxLayout(self._phonetic_widget)
        phonetic_row.setContentsMargins(0, 0, 0, 0)
        phonetic_row.setSpacing(8)
        self._speak_btn = QPushButton("🔊 点击朗读")
        self._speak_btn.setObjectName("ttSpeakBtn")
        self._speak_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._speak_btn.clicked.connect(self._on_speak_clicked)

        self._alt_ipa_lbl = QLabel()
        self._alt_ipa_lbl.setObjectName("ttAltIpa")
        self._alt_ipa_lbl.hide()

        phonetic_row.addWidget(self._speak_btn)
        phonetic_row.addWidget(self._alt_ipa_lbl)
        phonetic_row.addStretch(1)
        self._root_layout.addWidget(self._phonetic_widget)

        self._divider = QFrame()
        self._divider.setObjectName("ttDivider")
        self._root_layout.addWidget(self._divider)

        # Scrollable meanings + examples body
        self._scroll = QScrollArea()
        self._scroll.setObjectName("ttScroll")
        self._scroll.setWidgetResizable(True)
        self._scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._scroll.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._body_container = QWidget()
        self._body_container.setObjectName("ttScrollBody")
        self._body_layout = QVBoxLayout(self._body_container)
        self._body_layout.setContentsMargins(0, 0, 6, 0)
        self._body_layout.setSpacing(6)
        self._scroll.setWidget(self._body_container)
        self._root_layout.addWidget(self._scroll, 1)

        # Footer
        self._footer_widget = QWidget()
        footer_row = QHBoxLayout(self._footer_widget)
        footer_row.setContentsMargins(0, 0, 0, 0)
        self._source_lbl = QLabel()
        self._source_lbl.setObjectName("ttFooter")
        self._hint_lbl = QLabel("按 R 加入生词本")
        self._hint_lbl.setObjectName("ttFooter")
        footer_row.addWidget(self._source_lbl)
        footer_row.addStretch(1)
        footer_row.addWidget(self._hint_lbl)
        self._root_layout.addWidget(self._footer_widget)
        enable_mouse_tracking(self)

    def enterEvent(self, event: QEvent) -> None:
        self.hovered_changed.emit(True)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.hovered_changed.emit(False)
        super().leaveEvent(event)

    def current_word(self) -> str:
        return self._word

    def current_entry(self) -> WordEntry | None:
        return self._entry

    def current_is_phrase(self) -> bool:
        return self._is_phrase

    def set_saved(self, saved: bool) -> None:
        self._is_saved = saved
        self._save_btn.setText("★" if saved else "☆")
        self._save_btn.setProperty("saved", "true" if saved else "false")
        self._save_btn.style().unpolish(self._save_btn)
        self._save_btn.style().polish(self._save_btn)
        self._update_footer_labels()

    def show_loading(
        self,
        word: str,
        display_word: str,
        accent: str,
        is_saved: bool,
        pinned: bool = False,
        is_phrase: bool = False,
    ) -> None:
        self._word = word
        self._display_word = display_word or word
        self._entry = None
        self._accent = accent
        self._is_pinned = pinned
        self._is_phrase = is_phrase
        self.set_saved(is_saved)
        self._render(loading=True)

    def set_entry(
        self,
        entry: WordEntry,
        display_word: str,
        accent: str,
        is_saved: bool,
        pinned: bool = False,
    ) -> None:
        self._word = entry.word
        self._display_word = display_word or entry.word
        self._entry = entry
        self._accent = accent
        self._is_pinned = pinned
        self._is_phrase = bool(entry.is_phrase)
        self.set_saved(is_saved)
        self._render(loading=False)

    def _compute_body_height(self, body_w: int) -> int:
        self._body_container.setFixedWidth(body_w)
        self._body_container.ensurePolished()
        self._body_layout.invalidate()
        self._body_layout.activate()
        if self._body_layout.hasHeightForWidth():
            h = self._body_layout.totalHeightForWidth(body_w)
            if h > 0:
                return h
        return max(36, self._body_container.sizeHint().height())

    def _compute_chrome_height(self) -> int:
        m = self._root_layout.contentsMargins()
        sp = self._root_layout.spacing()
        widgets = (
            self._header_widget,
            self._phonetic_widget,
            self._divider,
            self._footer_widget,
        )
        items_h = sum(max(1, w.sizeHint().height()) for w in widgets)
        return m.top() + m.bottom() + items_h + sp * 4

    def position_near_global_rect(self, anchor_global_rect: QRect) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        top_left = parent.mapFromGlobal(anchor_global_rect.topLeft())
        anchor_rect = QRect(top_left, anchor_global_rect.size())

        margin = 12
        gap = 10
        w = CARD_WIDTH
        inner_body_w = w - 30 - 10
        body_h = self._compute_body_height(inner_body_w)
        chrome_h = self._compute_chrome_height()
        desired_h = chrome_h + body_h

        max_cap = min(MAX_CARD_HEIGHT, max(220, parent.height() - 2 * margin))
        space_above = max(0, anchor_rect.top() - margin - gap)
        space_below = max(0, parent.height() - anchor_rect.bottom() - margin - gap)

        if desired_h <= space_above and desired_h <= max_cap:
            target_h = desired_h
            y = anchor_rect.top() - target_h - gap
        elif desired_h <= space_below and desired_h <= max_cap:
            target_h = desired_h
            y = anchor_rect.bottom() + gap
        else:
            place_above = space_above >= space_below
            avail = max(180, min(max_cap, space_above if place_above else space_below))
            target_h = min(desired_h, avail)
            if place_above:
                y = max(margin, anchor_rect.top() - target_h - gap)
            else:
                y = min(parent.height() - target_h - margin, anchor_rect.bottom() + gap)

        scroll_h = max(40, target_h - chrome_h)
        self._scroll.setMinimumHeight(scroll_h)
        self._scroll.setMaximumHeight(scroll_h)
        self.setFixedSize(w, target_h)

        x = anchor_rect.center().x() - w // 2
        x = max(margin, min(parent.width() - w - margin, x))

        self.move(QPoint(x, y))
        self.raise_()
        self.show()

    def _on_speak_clicked(self) -> None:
        if not self._word:
            return
        url = self._entry.audio_url if self._entry else ""
        self.pronounce_requested.emit(self._word, url)

    def _clear_body(self) -> None:
        while self._body_layout.count():
            item = self._body_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                self._clear_layout(item.layout())

    @staticmethod
    def _clear_layout(layout) -> None:
        while layout.count():
            item = layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                DictionaryTooltip._clear_layout(item.layout())

    def _update_footer_labels(self) -> None:
        if self._entry is None:
            self._source_lbl.setText("短语查询中..." if self._is_phrase else "词典查询中...")
        else:
            src_map = {
                "online": "在线词典",
                "local": "离线核心词库",
                "cache": "本地缓存",
                "fallback": "基础释义",
                "phrase": "短语翻译",
                "ja": "日语词典",
                "ja-grammar": "日语语法词条",
                "ja-phrase": "日语短语翻译",
            }
            if self._is_phrase:
                state_hint = "移开自动关闭"
            else:
                state_hint = "已固定 · Esc 关闭" if self._is_pinned else "点击单词可固定卡片"
            src_label = src_map.get(self._entry.source, "词典")
            self._source_lbl.setText(f"{src_label} · {state_hint}")
        if self._is_saved:
            self._hint_lbl.setText("已收藏 · 按 R 移出")
        else:
            self._hint_lbl.setText("按 R 收藏短语" if self._is_phrase else "按 R 加入生词本")

    @staticmethod
    def _configure_wrapped_label(lbl: QLabel, max_w: int, rich_text: str = "") -> None:
        """Give wrapped QLabel a tight exact height for `max_w` so rows never bloat vertically."""
        lbl.setWordWrap(True)
        lbl.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        lbl.setFixedWidth(max_w)
        lbl.ensurePolished()
        if rich_text:
            lbl.setTextFormat(Qt.TextFormat.RichText)
            lbl.setText(rich_text)
        h = lbl.heightForWidth(max_w)
        if h <= 0:
            fm = QFontMetrics(lbl.font())
            h = fm.boundingRect(0, 0, max_w, 2000, Qt.TextFlag.TextWordWrap, lbl.text()).height() + 4
        lbl.setMinimumHeight(h)
        lbl.setMaximumHeight(h)
        lbl.show()

    def _configure_header_word(self) -> None:
        """Keep a long selected phrase wrapped inside the fixed-width header row."""
        self._word_lbl.ensurePolished()
        if self._is_phrase:
            width = CARD_WIDTH - 200
            self._word_lbl.setMinimumWidth(width)
            self._word_lbl.setMaximumWidth(width)
            height = self._word_lbl.heightForWidth(width)
            if height > 0:
                self._word_lbl.setMinimumHeight(height)
                self._word_lbl.setMaximumHeight(height)
        else:
            self._word_lbl.setMinimumWidth(0)
            self._word_lbl.setMaximumWidth(CARD_WIDTH - 110)
            self._word_lbl.setMinimumHeight(0)
            self._word_lbl.setMaximumHeight(16777215)

    def _render(self, loading: bool) -> None:
        self._word_lbl.setText(self._display_word or self._word)
        self._word_lbl.setProperty("phrase", "true" if self._is_phrase else "false")
        self._word_lbl.style().unpolish(self._word_lbl)
        self._word_lbl.style().polish(self._word_lbl)
        self._configure_header_word()
        entry = self._entry
        is_ja = bool(entry and entry.lang == "ja") or is_japanese_text(
            self._word or self._display_word
        )

        if self._is_phrase:
            phrase_count = (entry.word_count if entry else 0) or max(
                1, count_phrase_words(self._display_word or self._word)
            )
            self._lemma_lbl.setText(f"短语 · {phrase_count} 词")
            self._lemma_lbl.show()
        elif entry and entry.lemma:
            self._lemma_lbl.setText(f"原形: {entry.lemma}")
            self._lemma_lbl.show()
        else:
            self._lemma_lbl.hide()

        accent_tag = "日" if is_ja else ("英" if self._accent == "uk" else "美")
        if self._is_phrase:
            ipa_txt = "查询短语释义中..." if loading else "朗读短语"
        elif entry and (entry.reading or entry.phonetic):
            reading_text = entry.reading or entry.phonetic
            if is_ja:
                reading_text = format_reading_with_romaji(reading_text, entry.word or self._word)
            ipa_txt = reading_text
        else:
            ipa_txt = ("查询读音中..." if is_ja else "查询音标中...") if loading else "点击朗读"
        self._speak_btn.setText(f"🔊 {accent_tag}  {ipa_txt}")

        if (
            not self._is_phrase
            and not is_ja
            and entry
            and entry.phonetic_us
            and entry.phonetic_uk
            and entry.phonetic_us != entry.phonetic_uk
        ):
            alt_text = f"美 {entry.phonetic_us}" if self._accent == "uk" else f"英 {entry.phonetic_uk}"
            self._alt_ipa_lbl.setText(alt_text)
            self._alt_ipa_lbl.show()
        else:
            self._alt_ipa_lbl.hide()

        self._clear_body()

        inner_body_w = CARD_WIDTH - 30 - 16  # body_w minus right scroll padding

        if loading and entry is None:
            if self._is_phrase:
                loading_txt = "正在查询短语释义与双语例句..."
            elif is_ja:
                loading_txt = "正在查询中文释义、读音与例句..."
            else:
                loading_txt = "正在查询完整中文释义、音标与例句..."
            lbl = QLabel(loading_txt)
            lbl.setStyleSheet("color: #94a3b8; font-size: 12.5px; padding: 6px 0;")
            lbl.show()
            self._body_layout.addWidget(lbl)
            enable_mouse_tracking(self._body_container)
            self._update_footer_labels()
            return

        if entry and entry.chinese_meanings:
            for m in entry.chinese_meanings:
                row_w = QWidget(self._body_container)
                row = QHBoxLayout(row_w)
                row.setContentsMargins(0, 0, 0, 0)
                row.setSpacing(7)

                pos_w = 0
                if m.pos:
                    pos_lbl = QLabel(m.pos, row_w)
                    pos_lbl.setObjectName("ttPos")
                    pos_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
                    pos_lbl.ensurePolished()
                    pos_lbl.adjustSize()
                    pos_w = pos_lbl.sizeHint().width() + 7
                    pos_lbl.show()
                    row.addWidget(pos_lbl, 0, Qt.AlignmentFlag.AlignTop)

                txt_lbl = QLabel("；".join(m.meanings), row_w)
                txt_lbl.setObjectName("ttMeaning")
                self._configure_wrapped_label(txt_lbl, max(120, inner_body_w - pos_w))
                row.addWidget(txt_lbl, 1, Qt.AlignmentFlag.AlignTop)
                row_w.show()
                self._body_layout.addWidget(row_w)
        else:
            fb = QLabel(entry.chinese_summary if entry else "未找到中文释义", self._body_container)
            fb.setObjectName("ttMeaning")
            self._configure_wrapped_label(fb, inner_body_w)
            self._body_layout.addWidget(fb)

        if not self._is_phrase and entry and entry.contraction_note:
            note = QLabel(f"完整形式: {entry.contraction_note}", self._body_container)
            note.setObjectName("ttContraction")
            self._configure_wrapped_label(note, inner_body_w)
            self._body_layout.addWidget(note)

        if entry and entry.examples:
            sec_title = QLabel("例句", self._body_container)
            sec_title.setObjectName("ttSecTitle")
            sec_title.setContentsMargins(0, 4, 0, 0)
            sec_title.show()
            self._body_layout.addWidget(sec_title)

            for ex in entry.examples[:MAX_TOOLTIP_EXAMPLES]:
                card = QFrame(self._body_container)
                card.setObjectName("ttExCard")
                c_lay = QVBoxLayout(card)
                c_lay.setContentsMargins(8, 7, 8, 7)
                c_lay.setSpacing(4)

                en_row = QHBoxLayout()
                en_row.setContentsMargins(0, 0, 0, 0)
                en_row.setSpacing(6)
                ex_btn = QPushButton("🔊", card)
                ex_btn.setObjectName("ttExSpeak")
                ex_btn.setCursor(Qt.CursorShape.PointingHandCursor)
                ex_btn.setToolTip("朗读例句")
                ex_btn.setFixedWidth(20)
                ex_sentence = ex.en
                ex_btn.clicked.connect(lambda _chk=False, s=ex_sentence: self.pronounce_requested.emit(s, ""))
                ex_btn.show()

                en_lbl = QLabel(card)
                en_lbl.setObjectName("ttExEn")
                en_avail_w = max(120, inner_body_w - 16 - 26)
                self._configure_wrapped_label(en_lbl, en_avail_w, rich_text=_rich_to_qt_html(ex.en_rich or ex.en))

                en_row.addWidget(ex_btn, 0, Qt.AlignmentFlag.AlignTop)
                en_row.addWidget(en_lbl, 1, Qt.AlignmentFlag.AlignTop)
                c_lay.addLayout(en_row)

                if ex.cn:
                    cn_lbl = QLabel(ex.cn, card)
                    cn_lbl.setObjectName("ttExCn")
                    cn_lbl.setContentsMargins(26, 0, 0, 0)
                    self._configure_wrapped_label(cn_lbl, max(120, inner_body_w - 16))
                    c_lay.addWidget(cn_lbl)

                card.show()
                self._body_layout.addWidget(card)

        enable_mouse_tracking(self._body_container)
        self._update_footer_labels()


def _rich_to_qt_html(raw_rich: str) -> str:
    """Convert `<b>...</b>` markers into safe sky-blue highlighted Qt rich text."""
    escaped = html.escape(raw_rich)
    return escaped.replace("&lt;b&gt;", '<span style="color:#7dd3fc;font-weight:600;">').replace("&lt;/b&gt;", "</span>")
