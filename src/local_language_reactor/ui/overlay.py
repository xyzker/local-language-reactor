"""Draggable translucent interactive subtitle overlay rendered over the video viewport."""

from __future__ import annotations

import re

from PySide6.QtCore import QEvent, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLayout,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor.dictionary.tokenizer import (
    phrase_span_runs,
    resolve_text_language,
    saved_phrase_parts,
    tokenize_text,
)
from local_language_reactor.ui import enable_mouse_tracking


class FlowLayout(QLayout):
    """Centered multi-line wrapping flow layout for interactive word tokens."""

    def __init__(self, parent: QWidget | None = None, h_spacing: int = 6, v_spacing: int = 4) -> None:
        super().__init__(parent)
        self._items = []
        self._h_spacing = h_spacing
        self._v_spacing = v_spacing

    def addItem(self, item) -> None:
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int):
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int):
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, width: int) -> int:
        return self._do_layout(QRect(0, 0, max(1, width), 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def single_line_width(self) -> int:
        """Compute total preferred width if all items sit on one horizontal line."""
        m = self.contentsMargins()
        if not self._items:
            return m.left() + m.right()
        total = sum(item.sizeHint().width() for item in self._items)
        total += self._h_spacing * max(0, len(self._items) - 1)
        return total + m.left() + m.right()

    def sizeHint(self) -> QSize:
        m = self.contentsMargins()
        max_h = max((item.sizeHint().height() for item in self._items), default=24)
        return QSize(self.single_line_width(), max_h + m.top() + m.bottom())

    def minimumSize(self) -> QSize:
        size = QSize()
        for item in self._items:
            size = size.expandedTo(item.minimumSize())
        m = self.contentsMargins()
        size += QSize(m.left() + m.right(), m.top() + m.bottom())
        return size

    def _do_layout(self, rect: QRect, test_only: bool) -> int:
        m = self.contentsMargins()
        effective = rect.adjusted(m.left(), m.top(), -m.right(), -m.bottom())
        lines: list[list[tuple[object, QSize]]] = []
        current_line: list[tuple[object, QSize]] = []
        line_w = 0

        for item in self._items:
            sz = item.sizeHint()
            next_w = line_w + (self._h_spacing if current_line else 0) + sz.width()
            if current_line and next_w > effective.width():
                lines.append(current_line)
                current_line = [(item, sz)]
                line_w = sz.width()
            else:
                current_line.append((item, sz))
                line_w = next_w
        if current_line:
            lines.append(current_line)

        y = effective.y()
        for line in lines:
            total_w = sum(sz.width() for _, sz in line) + self._h_spacing * max(0, len(line) - 1)
            line_h = max((sz.height() for _, sz in line), default=0)
            x = effective.x() + max(0, (effective.width() - total_w) // 2)
            for item, sz in line:
                if not test_only:
                    item.setGeometry(QRect(QPoint(x, y + (line_h - sz.height()) // 2), sz))
                x += sz.width() + self._h_spacing
            y += line_h + self._v_spacing

        total_h = (y - self._v_spacing - effective.y()) if lines else 0
        return total_h + m.top() + m.bottom()


class WordTokenLabel(QLabel):
    """Clickable, hoverable English word token inside the subtitle overlay."""

    hovered = Signal(object)
    left = Signal(object)
    clicked = Signal(object)
    pressed = Signal(object)
    dragged = Signal(object, QPoint)
    released = Signal(object)

    def __init__(self, text: str, normalized: str, context: str, parent: QWidget | None = None) -> None:
        super().__init__(text, parent)
        self.word = normalized
        self.display_word = text
        self.context = context
        self._active = False
        self._selected = False
        self._saved = False
        self._pressed = False
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMouseTracking(True)
        self._apply_style()

    def set_saved(self, saved: bool) -> None:
        if self._saved != saved:
            self._saved = saved
            self._apply_style()

    def set_active(self, active: bool) -> None:
        if self._active != active:
            self._active = active
            self._apply_style()

    def set_selected(self, selected: bool) -> None:
        if self._selected != selected:
            self._selected = selected
            self._apply_style()

    def _apply_style(self) -> None:
        if self._selected:
            bg = "rgba(56, 189, 248, 0.42)"
            color = "#7dd3fc"
        elif self._active:
            bg = "rgba(56, 189, 248, 0.34)"
            color = "#7dd3fc"
        else:
            bg = "transparent"
            color = "#ffffff"
        # The saved underline itself is painted by PhraseUnderlineLayer, which sits on top
        # of the tokens and can span the gaps/punctuation between a phrase's words. No
        # border is reserved here, so toggling a saved word never changes its size hint.
        self.setStyleSheet(
            "QLabel { background-color: %s; color: %s; border-radius: 4px; padding: 0px 1px; margin: 0px; }"
            % (bg, color)
        )

    def enterEvent(self, event: QEvent) -> None:
        self.hovered.emit(self)
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self.left.emit(self)
        super().leaveEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._pressed = True
            self.pressed.emit(self)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._pressed and event.buttons() & Qt.MouseButton.LeftButton:
            self.dragged.emit(self, event.globalPosition().toPoint())
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._pressed:
            self._pressed = False
            self.released.emit(self)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class PhraseUnderlineLayer(QWidget):
    """Transparent layer that paints connected underlines above the subtitle tokens.

    Drawing in a sibling layer (instead of a per-token border) is what keeps a saved
    phrase's underline continuous across word gaps, punctuation, and wrapped lines.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self._segments: list[tuple[int, int, int]] = []

    def set_segments(self, segments: list[tuple[int, int, int]]) -> None:
        self._segments = segments
        self.update()

    def paintEvent(self, event) -> None:
        if not self._segments:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        pen = QPen(QColor(250, 204, 21, 220), 2)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        for x1, x2, y in self._segments:
            painter.drawLine(x1, y, x2, y)


class SubtitleOverlay(QFrame):
    """Draggable floating subtitle card centered over video with hover action bar and tokenized words."""

    word_hovered = Signal(str, str, str, QRect, object)  # word, display, context, global_rect, token_widget
    word_left = Signal()
    word_clicked = Signal(str, str, str, QRect, object)
    phrase_selected = Signal(str, str, QRect)  # phrase, context, global_rect
    phrase_drag_started = Signal()  # a word was pressed; a multi-word drag may follow
    toggle_setting_requested = Signal(str)
    calibrate_requested = Signal()
    position_changed = Signal(object)  # [x_ratio, y_ratio] or None

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("subtitleOverlay")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        self.setMouseTracking(True)
        self.hide()

        self._saved_words: set[str] = set()
        self._saved_phrase_parts: list[tuple[str, ...]] = []
        self._active_word_widget: WordTokenLabel | None = None
        self._word_widgets: list[WordTokenLabel] = []
        self._punct_widgets: list[QLabel] = []
        self._phrase_selecting = False
        self._phrase_anchor_idx = -1
        self._phrase_current_idx = -1
        self._phrase_selected_widgets: list[WordTokenLabel] = []
        self._pending_subtitle: tuple[str, str] | None = None
        self._selection_hosts: set[QWidget] = set()
        self._current_en_text: str | None = None
        self._custom_pos: list[float] | None = None
        self._font_family = "Segoe UI"
        self._font_size = 24
        self._language = "auto"
        self._show_cn = False
        self._controls_visible_offset = 24

        self._dragging = False
        self._drag_start_global = QPoint()
        self._drag_start_pos = QPoint()

        self.setStyleSheet("""
            QFrame#subtitleOverlay {
                background: transparent;
            }
            QFrame#overlayToolbar {
                background-color: rgba(16, 20, 30, 0.92);
                border: 1px solid rgba(255, 255, 255, 0.16);
                border-radius: 8px;
            }
            QPushButton#miniBtn {
                background: transparent;
                border: 1px solid transparent;
                color: #cbd5e1;
                font-size: 11px;
                padding: 3px 8px;
                border-radius: 5px;
            }
            QPushButton#miniBtn:hover {
                background-color: rgba(56, 189, 248, 0.22);
                border-color: rgba(56, 189, 248, 0.5);
                color: #ffffff;
            }
            QPushButton#miniBtn[active="true"] {
                background-color: rgba(14, 165, 233, 0.28);
                border-color: #38bdf8;
                color: #7dd3fc;
            }
            QFrame#overlayBox {
                background-color: rgba(12, 14, 20, 0.84);
                border: 1px solid rgba(255, 255, 255, 0.16);
                border-radius: 12px;
            }
            QLabel#subCn {
                color: #cbd5e1;
            }
        """)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)
        outer.setSpacing(4)
        outer.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # Mini action bar
        self._toolbar = QFrame()
        self._toolbar.setObjectName("overlayToolbar")
        tb_lay = QHBoxLayout(self._toolbar)
        tb_lay.setContentsMargins(6, 3, 6, 3)
        tb_lay.setSpacing(4)

        self._drag_lbl = QPushButton("⋮⋮ 拖动")
        self._drag_lbl.setObjectName("miniBtn")
        self._drag_lbl.setCursor(Qt.CursorShape.OpenHandCursor)
        self._drag_lbl.setToolTip("按住拖动字幕位置（双击复位）；在单词上拖选多个单词可查短语")

        self._btn_cn = QPushButton("中译")
        self._btn_cn.setObjectName("miniBtn")
        self._btn_cn.clicked.connect(lambda: self.toggle_setting_requested.emit("show_line_translation"))

        self._btn_pause = QPushButton("悬停暂停")
        self._btn_pause.setObjectName("miniBtn")
        self._btn_pause.clicked.connect(lambda: self.toggle_setting_requested.emit("auto_pause_on_hover"))

        self._btn_sb = QPushButton("字幕栏")
        self._btn_sb.setObjectName("miniBtn")
        self._btn_sb.clicked.connect(lambda: self.toggle_setting_requested.emit("show_sidebar"))

        self._btn_cal = QPushButton("校准")
        self._btn_cal.setObjectName("miniBtn")
        self._btn_cal.clicked.connect(self.calibrate_requested.emit)

        self._btn_reset = QPushButton("复位")
        self._btn_reset.setObjectName("miniBtn")
        self._btn_reset.clicked.connect(self.reset_position)
        self._btn_reset.hide()

        for b in (self._drag_lbl, self._btn_cn, self._btn_pause, self._btn_sb, self._btn_cal, self._btn_reset):
            tb_lay.addWidget(b)

        self._toolbar.hide()
        outer.addWidget(self._toolbar, 0, Qt.AlignmentFlag.AlignCenter)

        # Main subtitle card
        self._box = QFrame()
        self._box.setObjectName("overlayBox")
        self._box.setCursor(Qt.CursorShape.OpenHandCursor)
        self._box.installEventFilter(self)
        self._drag_lbl.installEventFilter(self)

        box_lay = QVBoxLayout(self._box)
        box_lay.setContentsMargins(18, 10, 18, 10)
        box_lay.setSpacing(5)

        self._en_container = QWidget()
        self._en_container.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._en_container.installEventFilter(self)
        self._selection_hosts.add(self._en_container)
        self._flow = FlowLayout(self._en_container, h_spacing=5, v_spacing=4)
        self._flow.setContentsMargins(0, 0, 0, 0)
        box_lay.addWidget(self._en_container, 0, Qt.AlignmentFlag.AlignCenter)

        self._underline_layer = PhraseUnderlineLayer(self._en_container)
        self._underline_layer.show()

        self._cn_lbl = QLabel()
        self._cn_lbl.setObjectName("subCn")
        self._cn_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._cn_lbl.setWordWrap(True)
        self._cn_lbl.hide()
        box_lay.addWidget(self._cn_lbl)

        outer.addWidget(self._box, 0, Qt.AlignmentFlag.AlignCenter)
        enable_mouse_tracking(self)

    def is_dragging(self) -> bool:
        """Return whether the subtitle overlay is currently being dragged."""
        return self._dragging

    def is_phrase_selecting(self) -> bool:
        """Return whether a word press/drag selection is currently in progress."""
        return self._phrase_selecting

    def _make_fonts(self) -> tuple[QFont, QFont]:
        en_font = QFont(self._font_family)
        en_font.setPixelSize(max(14, int(self._font_size)))
        en_font.setWeight(QFont.Weight.DemiBold)
        cn_font = QFont(self._font_family)
        cn_font.setPixelSize(max(12, round(self._font_size * 0.68)))
        return en_font, cn_font

    def enterEvent(self, event: QEvent) -> None:
        self._toolbar.show()
        self.reposition()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        if not self._dragging:
            self._toolbar.hide()
            self.reposition()
        super().leaveEvent(event)

    def eventFilter(self, obj, event: QEvent) -> bool:
        if obj in self._selection_hosts and self._handle_selection_host_event(event):
            return True
        box = getattr(self, "_box", None)
        drag_lbl = getattr(self, "_drag_lbl", None)
        if obj in (box, drag_lbl):
            if event.type() == QEvent.Type.MouseButtonDblClick and obj == drag_lbl:
                self.reset_position()
                return True
            if event.type() == QEvent.Type.MouseButtonPress:
                me = event
                if isinstance(me, QMouseEvent) and me.button() == Qt.MouseButton.LeftButton:
                    self._dragging = True
                    self._drag_start_global = me.globalPosition().toPoint()
                    self._drag_start_pos = self.pos()
                    self._box.setCursor(Qt.CursorShape.ClosedHandCursor)
                    return True
            if event.type() == QEvent.Type.MouseMove and self._dragging:
                me = event
                if isinstance(me, QMouseEvent):
                    delta = me.globalPosition().toPoint() - self._drag_start_global
                    self._move_clamped(self._drag_start_pos + delta)
                    return True
            if event.type() == QEvent.Type.MouseButtonRelease and self._dragging:
                self._dragging = False
                self._box.setCursor(Qt.CursorShape.OpenHandCursor)
                self._commit_drag_position()
                return True
        return super().eventFilter(obj, event)

    def apply_settings(
        self,
        font_family: str,
        font_size: int,
        show_cn: bool,
        auto_pause: bool,
        show_sidebar: bool,
        custom_pos: list[float] | None,
        language: str = "auto",
    ) -> None:
        lang_changed = language != self._language
        self._font_family = font_family
        self._font_size = font_size
        self._language = language or "auto"
        self._show_cn = show_cn
        self._custom_pos = custom_pos

        self._set_btn_active(self._btn_cn, show_cn)
        self._set_btn_active(self._btn_pause, auto_pause)
        self._set_btn_active(self._btn_sb, show_sidebar)
        self._btn_reset.setVisible(custom_pos is not None)

        en_font, cn_font = self._make_fonts()
        for lbl in self._word_widgets:
            lbl.setFont(en_font)
        for p_lbl in self._punct_widgets:
            p_lbl.setFont(en_font)
        self._cn_lbl.setFont(cn_font)
        if not show_cn:
            self._cn_lbl.hide()
        if lang_changed and self._current_en_text:
            self._rebuild_tokens(self._current_en_text)

        self.reposition()

    @staticmethod
    def _set_btn_active(btn: QPushButton, active: bool) -> None:
        btn.setProperty("active", "true" if active else "false")
        btn.style().unpolish(btn)
        btn.style().polish(btn)

    def set_saved_words(self, words: set[str]) -> None:
        self._saved_words = words
        self._saved_phrase_parts = saved_phrase_parts(words)
        self._apply_saved_marks()

    def _apply_saved_marks(self) -> None:
        """Underline saved words and every word covered by a saved phrase.

        Vocabulary keys can be multi-word phrases (e.g. "a little bit"). Those keys
        never equal a single token's normalized form, so phrase matches are resolved
        against the rendered word sequence and all covered tokens are marked.
        """
        runs = phrase_span_runs([lbl.word for lbl in self._word_widgets], self._saved_phrase_parts)
        phrase_marks = {idx for run in runs for idx in run}
        for idx, lbl in enumerate(self._word_widgets):
            try:
                lbl.set_saved(lbl.word in self._saved_words or idx in phrase_marks)
            except RuntimeError:
                pass
        self._refresh_saved_underlines()

    def _refresh_saved_underlines(self) -> None:
        """Recompute underline segments, connecting all words of a saved phrase."""
        layer = getattr(self, "_underline_layer", None)
        if layer is None:
            return
        container = self._en_container
        runs = phrase_span_runs([lbl.word for lbl in self._word_widgets], self._saved_phrase_parts)
        phrase_marks = {idx for run in runs for idx in run}
        segments: list[tuple[int, int, int]] = []

        for run in runs:
            # A phrase may wrap over several flow lines: draw one joined segment per line.
            lines: dict[int, list[int]] = {}
            for idx in run:
                lbl = self._word_widgets[idx]
                origin = lbl.mapTo(container, QPoint(0, 0))
                bottom = origin.y() + lbl.height()
                left, right = origin.x(), origin.x() + lbl.width()
                bounds = lines.get(bottom)
                if bounds is None:
                    lines[bottom] = [left, right]
                else:
                    bounds[0] = min(bounds[0], left)
                    bounds[1] = max(bounds[1], right)
            segments.extend((left, right, bottom - 1) for bottom, (left, right) in lines.items())

        for idx, lbl in enumerate(self._word_widgets):
            if idx in phrase_marks or lbl.word not in self._saved_words:
                continue
            origin = lbl.mapTo(container, QPoint(0, 0))
            segments.append(
                (origin.x() + 1, origin.x() + lbl.width() - 1, origin.y() + lbl.height() - 1)
            )

        layer.setGeometry(container.rect())
        layer.raise_()
        layer.set_segments(segments)

    def clear_active_word(self, include_phrase: bool = True) -> None:
        if self._active_word_widget is not None:
            try:
                self._active_word_widget.set_active(False)
            except RuntimeError:
                pass
            self._active_word_widget = None
        if include_phrase:
            self.clear_phrase_selection()

    def clear_phrase_selection(self) -> None:
        """Clear multi-word selection state and visuals."""
        self._phrase_selecting = False
        self._phrase_anchor_idx = -1
        self._phrase_current_idx = -1
        for widget in self._phrase_selected_widgets:
            try:
                widget.set_selected(False)
            except RuntimeError:
                pass
        self._phrase_selected_widgets = []

    def set_subtitle(self, en_text: str, cn_text: str = "") -> None:
        """Render one cue.

        The Chinese line is only shown once a translation is actually available: while a
        translation is still in flight the row stays hidden instead of showing a placeholder
        such as "翻译中...", which made the card grow/shrink and the subtitle visibly jump.
        """
        if self._phrase_selecting:
            # Do not replace the tokens while the user is dragging across them; a cue
            # boundary in the middle of a slow selection used to destroy the drag.
            self._pending_subtitle = (en_text, cn_text)
            return
        self._pending_subtitle = None
        if not en_text:
            self._current_en_text = None
            self.hide()
            return

        if en_text != self._current_en_text:
            self._current_en_text = en_text
            self._rebuild_tokens(en_text)

        if self._show_cn and cn_text:
            self._cn_lbl.setText(cn_text)
            self._cn_lbl.show()
        else:
            self._cn_lbl.hide()

        self.show()
        self.raise_()
        self.reposition()

    def _make_punct_label(self, txt: str, font: QFont, parent: QWidget) -> QLabel:
        lbl = QLabel(txt, parent)
        lbl.setFont(font)
        lbl.setContentsMargins(0, 0, 0, 0)
        # Punctuation is part of the selectable text line: let presses fall through to the
        # surrounding text host so they start a word selection instead of dragging the card.
        lbl.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        lbl.setStyleSheet("color: #e2e8f0; background: transparent; padding: 0px; margin: 0px;")
        self._punct_widgets.append(lbl)
        return lbl

    def _add_flow_widget(self, widget: QWidget) -> None:
        widget.show()
        self._flow.addWidget(widget)

    def _rebuild_tokens(self, text: str) -> None:
        self._active_word_widget = None
        self._phrase_selecting = False
        self._phrase_anchor_idx = -1
        self._phrase_current_idx = -1
        self._phrase_selected_widgets.clear()
        self._selection_hosts = {self._en_container}
        self._word_widgets.clear()
        self._punct_widgets.clear()
        while self._flow.count():
            item = self._flow.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

        en_font, _ = self._make_fonts()
        tokens = tokenize_text(text, self._language)
        pending_leading = ""
        idx = 0

        while idx < len(tokens):
            tok = tokens[idx]
            if tok.kind == "text":
                stripped = tok.value.strip()
                if stripped and idx + 1 < len(tokens) and tokens[idx + 1].kind == "word":
                    m = re.match(r"^(.*?)\s+([^\s]+)$", tok.value)
                    if m:
                        mid_txt = m.group(1).strip()
                        if mid_txt:
                            self._add_flow_widget(self._make_punct_label(mid_txt, en_font, self._en_container))
                        pending_leading = m.group(2)
                    elif not tok.value.endswith(" "):
                        pending_leading += stripped
                    else:
                        self._add_flow_widget(self._make_punct_label(stripped, en_font, self._en_container))
                elif stripped:
                    self._add_flow_widget(self._make_punct_label(stripped, en_font, self._en_container))
                idx += 1
                continue

            # Word token: inspect immediately following text token for attached trailing punctuation
            trailing = ""
            extra_mid = ""
            consumed_next_ends_space = False
            if idx + 1 < len(tokens) and tokens[idx + 1].kind == "text":
                next_raw = tokens[idx + 1].value
                m_trail = re.match(r"^([^\s]+)(?:\s+(.*))?$", next_raw)
                if m_trail:
                    trailing = m_trail.group(1)
                    extra_mid = (m_trail.group(2) or "").strip()
                    consumed_next_ends_space = next_raw.endswith(" ")
                    idx += 1
                elif next_raw.isspace():
                    idx += 1

            word_lbl = WordTokenLabel(tok.value, tok.normalized, text, self._en_container)
            word_lbl.setFont(en_font)
            word_lbl.hovered.connect(self._on_word_hovered)
            word_lbl.left.connect(self._on_word_left)
            word_lbl.pressed.connect(self._on_word_pressed)
            word_lbl.dragged.connect(self._on_word_dragged)
            word_lbl.released.connect(self._on_word_released)
            self._word_widgets.append(word_lbl)

            if pending_leading or trailing:
                grp = QWidget(self._en_container)
                grp_lay = QHBoxLayout(grp)
                grp_lay.setContentsMargins(0, 0, 0, 0)
                grp_lay.setSpacing(0)
                # Presses on the attached punctuation (transparent labels) land here and
                # still begin a word drag instead of moving the whole subtitle card.
                grp.installEventFilter(self)
                self._selection_hosts.add(grp)
                if pending_leading:
                    p_lead = self._make_punct_label(pending_leading, en_font, grp)
                    p_lead.show()
                    grp_lay.addWidget(p_lead)
                    pending_leading = ""
                word_lbl.show()
                grp_lay.addWidget(word_lbl)
                if trailing:
                    p_trail = self._make_punct_label(trailing, en_font, grp)
                    p_trail.show()
                    grp_lay.addWidget(p_trail)
                self._add_flow_widget(grp)
            else:
                self._add_flow_widget(word_lbl)

            if extra_mid:
                if idx + 1 < len(tokens) and tokens[idx + 1].kind == "word" and not consumed_next_ends_space:
                    pending_leading = extra_mid
                else:
                    self._add_flow_widget(self._make_punct_label(extra_mid, en_font, self._en_container))

            idx += 1

        enable_mouse_tracking(self._en_container)
        self._flow.invalidate()
        # Apply saved-word/phrase underlines once every token of the cue exists.
        self._apply_saved_marks()

    def _on_word_hovered(self, lbl: WordTokenLabel) -> None:
        if self._phrase_selecting:
            return
        self.clear_active_word(include_phrase=False)
        self._active_word_widget = lbl
        lbl.set_active(True)
        g_rect = QRect(lbl.mapToGlobal(QPoint(0, 0)), lbl.size())
        self.word_hovered.emit(lbl.word, lbl.display_word, lbl.context, g_rect, lbl)

    def _on_word_left(self, lbl: WordTokenLabel) -> None:
        if self._phrase_selecting:
            return
        self.word_left.emit()

    def _start_phrase_selection(self, index: int) -> None:
        """Begin a drag selection anchored at ``index`` (word label or text host press)."""
        if not 0 <= index < len(self._word_widgets):
            return
        self.clear_active_word()
        self._phrase_selecting = True
        self._phrase_anchor_idx = index
        self._phrase_current_idx = index
        word = self._word_widgets[index]
        self._phrase_selected_widgets = [word]
        word.set_selected(True)
        # Let the window cancel pending hover timers before they can wipe this selection.
        self.phrase_drag_started.emit()
        # Cancel any pending hover lookup so a drag does not pop up a word card.
        self.word_left.emit()

    def _handle_selection_host_event(self, event: QEvent) -> bool:
        """Route presses/moves on the text container (gaps, punctuation) into word selection."""
        if event.type() == QEvent.Type.MouseButtonPress:
            me = event
            if isinstance(me, QMouseEvent) and me.button() == Qt.MouseButton.LeftButton:
                index = self._word_index_at_global(me.globalPosition().toPoint())
                if index >= 0:
                    self._start_phrase_selection(index)
                    event.accept()
                    return True
            return False
        if not self._phrase_selecting:
            return False
        if event.type() == QEvent.Type.MouseMove:
            me = event
            if isinstance(me, QMouseEvent) and me.buttons() & Qt.MouseButton.LeftButton:
                self._drag_phrase_to_global(me.globalPosition().toPoint())
                event.accept()
                return True
        elif event.type() == QEvent.Type.MouseButtonRelease:
            me = event
            if isinstance(me, QMouseEvent) and me.button() == Qt.MouseButton.LeftButton:
                self._drag_phrase_to_global(me.globalPosition().toPoint())
                self._finish_phrase_selection(None)
                event.accept()
                return True
        return False

    def _on_word_pressed(self, lbl: WordTokenLabel) -> None:
        index = self._word_index(lbl)
        if index < 0:
            return
        self._start_phrase_selection(index)

    def _drag_phrase_to_global(self, global_pos: QPoint) -> None:
        if not self._phrase_selecting:
            return
        target = self._word_index_at_global(global_pos)
        if target >= 0 and target != self._phrase_current_idx:
            self._update_phrase_selection(target)

    def _on_word_dragged(self, lbl: WordTokenLabel, global_pos: QPoint) -> None:
        self._drag_phrase_to_global(global_pos)

    def _on_word_released(self, lbl: WordTokenLabel) -> None:
        if not self._phrase_selecting:
            return
        self._finish_phrase_selection(lbl)

    def _finish_phrase_selection(self, fallback_lbl: WordTokenLabel | None) -> None:
        if not self._phrase_selecting:
            return
        self._phrase_selecting = False
        selected = list(self._phrase_selected_widgets)
        self._phrase_current_idx = -1

        if len(selected) >= 2:
            self._phrase_anchor_idx = -1
            context = selected[0].context
            if resolve_text_language(context, self._language) == "ja":
                phrase = "".join(widget.display_word for widget in selected)
            else:
                phrase = " ".join(widget.display_word for widget in selected)
            phrase_rect = QRect()
            for widget in selected:
                rect = QRect(widget.mapToGlobal(QPoint(0, 0)), widget.size())
                phrase_rect = rect if phrase_rect.isNull() else phrase_rect.united(rect)
            self.phrase_selected.emit(phrase, context, phrase_rect)
            self._flush_pending_subtitle()
            return

        anchor_lbl = selected[0] if selected else fallback_lbl
        self.clear_phrase_selection()
        if anchor_lbl is not None:
            self._on_word_clicked(anchor_lbl)
        self._flush_pending_subtitle()

    def _flush_pending_subtitle(self) -> None:
        """Apply a cue that arrived while the user was still dragging words."""
        pending = self._pending_subtitle
        if pending is None or self._phrase_selecting:
            return
        self._pending_subtitle = None
        self.set_subtitle(*pending)

    def _word_index(self, lbl: WordTokenLabel) -> int:
        try:
            return self._word_widgets.index(lbl)
        except ValueError:
            return -1

    def _word_index_at_global(self, global_pos: QPoint) -> int:
        """Return the word under the cursor, falling back to the nearest word.

        Requiring an exact hit made drag-selection almost unusable: crossing the few
        pixels of spacing between words (or drifting slightly above/below the text
        line) produced no update, so a slow drag frequently ended up selecting a
        single word. Pick the closest word box within a small tolerance instead.
        """
        best_idx = -1
        best_dist: int | None = None
        for idx, lbl in enumerate(self._word_widgets):
            if not lbl.isVisible():
                continue
            rect = QRect(lbl.mapToGlobal(QPoint(0, 0)), lbl.size())
            if rect.contains(global_pos):
                return idx
            dx = max(rect.left() - global_pos.x(), 0, global_pos.x() - rect.right())
            dy = max(rect.top() - global_pos.y(), 0, global_pos.y() - rect.bottom())
            dist = dx * dx + dy * dy
            if best_dist is None or dist < best_dist:
                best_idx, best_dist = idx, dist
        if best_idx >= 0 and best_dist is not None and best_dist <= 48 * 48:
            return best_idx
        return -1

    def _update_phrase_selection(self, current_idx: int) -> None:
        if self._phrase_anchor_idx < 0:
            return
        start, end = sorted((self._phrase_anchor_idx, current_idx))
        for widget in self._phrase_selected_widgets:
            try:
                widget.set_selected(False)
            except RuntimeError:
                pass
        selected: list[WordTokenLabel] = []
        for widget in self._word_widgets[start : end + 1]:
            widget.set_selected(True)
            selected.append(widget)
        self._phrase_selected_widgets = selected
        self._phrase_current_idx = current_idx

    def _on_word_clicked(self, lbl: WordTokenLabel) -> None:
        self.clear_active_word()
        self._active_word_widget = lbl
        lbl.set_active(True)
        g_rect = QRect(lbl.mapToGlobal(QPoint(0, 0)), lbl.size())
        self.word_clicked.emit(lbl.word, lbl.display_word, lbl.context, g_rect, lbl)

    def reposition(self) -> None:
        parent = self.parentWidget()
        if parent is None or not self.isVisible():
            return

        max_w = min(1200, max(320, int(parent.width() * 0.88)))
        box_pad_h = 36
        max_inner_w = max(220, max_w - box_pad_h)

        single_w = self._flow.single_line_width()
        cn_w = self._cn_lbl.sizeHint().width() if self._cn_lbl.isVisible() else 0

        desired_inner_w = min(max_inner_w, max(120, single_w, cn_w))
        en_h = max(20, self._flow.heightForWidth(desired_inner_w))
        self._en_container.setFixedSize(desired_inner_w, en_h)
        self._flow.activate()
        self._refresh_saved_underlines()

        if self._cn_lbl.isVisible():
            self._cn_lbl.setMaximumWidth(desired_inner_w)

        self._box.setMaximumWidth(max_w)
        self._box.adjustSize()

        # Anchor the CARD itself (never the outer overlay frame). The hover toolbar lives in the
        # extra strip above the card and must not affect where the card is placed, otherwise the
        # subtitle visibly drops/rises every time the mouse enters or leaves the overlay.
        box_w = min(max_w, max(self._box.sizeHint().width(), desired_inner_w + box_pad_h))
        box_h = self._box.sizeHint().height()

        toolbar_visible = self._toolbar.isVisible()
        toolbar_w = self._toolbar.sizeHint().width() if toolbar_visible else 0
        toolbar_h = self._toolbar.sizeHint().height() + self.layout().spacing() if toolbar_visible else 0

        w = min(max_w, max(box_w, toolbar_w))
        h = box_h + toolbar_h
        self.resize(w, h)

        margin = 14
        min_x = margin
        max_x = max(min_x, parent.width() - box_w - margin)
        min_y = margin
        max_y = max(min_y, parent.height() - box_h - margin)

        if self._custom_pos is not None:
            tx = round(min_x + self._custom_pos[0] * (max_x - min_x))
            ty = round(min_y + self._custom_pos[1] * (max_y - min_y))
            tx = max(min_x, min(max_x, tx))
            ty = max(min_y, min(max_y, ty))
        else:
            tx = max(min_x, min(max_x, (parent.width() - box_w) // 2))
            ty = max(min_y, parent.height() - box_h - self._controls_visible_offset)

        # The box is centered horizontally and sits directly below the toolbar strip, so offset
        # the overlay accordingly to keep the card's on-screen position fixed across hover states.
        x = tx - (w - box_w) // 2
        y = ty - toolbar_h
        x = max(margin, min(max(margin, parent.width() - w - margin), x))
        y = max(margin, min(max(margin, parent.height() - h - margin), y))
        self.move(x, y)

    def _move_clamped(self, target: QPoint) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        margin = 12
        max_x = max(margin, parent.width() - self.width() - margin)
        max_y = max(margin, parent.height() - self.height() - margin)
        self.move(max(margin, min(max_x, target.x())), max(margin, min(max_y, target.y())))

    def _commit_drag_position(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        # Use the card rect (not the overlay frame, which also holds the hover toolbar) so the
        # stored ratios round-trip through reposition() without the card creeping on hover.
        box_x = self.x() + self._box.x()
        box_y = self.y() + self._box.y()
        box_w = self._box.width()
        box_h = self._box.height()
        margin = 14
        min_x, max_x = margin, max(margin, parent.width() - box_w - margin)
        min_y, max_y = margin, max(margin, parent.height() - box_h - margin)
        avail_w = max_x - min_x
        avail_h = max_y - min_y
        clamped_x = max(min_x, min(max_x, box_x))
        clamped_y = max(min_y, min(max_y, box_y))
        xr = (clamped_x - min_x) / avail_w if avail_w > 0 else 0.5
        yr = (clamped_y - min_y) / avail_h if avail_h > 0 else 1.0
        pos = [round(min(1.0, max(0.0, xr)), 4), round(min(1.0, max(0.0, yr)), 4)]
        self._custom_pos = pos
        self._btn_reset.show()
        self.position_changed.emit(pos)

    def reset_position(self) -> None:
        self._custom_pos = None
        self._btn_reset.hide()
        self.reposition()
        self.position_changed.emit(None)
