"""Collapsible virtualized right-side transcript panel with search, track switching, quick calibration, and word hover."""

from __future__ import annotations

import time
from dataclasses import dataclass

from PySide6.QtCore import QAbstractListModel, QEvent, QModelIndex, QPoint, QRect, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QPushButton,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QVBoxLayout,
    QWidget,
)

from local_language_reactor.dictionary.tokenizer import (
    phrase_span_runs,
    resolve_text_language,
    saved_phrase_parts,
    tokenize_text,
)
from local_language_reactor.subtitles.models import SubtitleCue, SubtitleTrack


def format_timestamp(ms: int) -> str:
    total_sec = max(0, int(ms) // 1000)
    h, rem = divmod(total_sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h > 0 else f"{m:02d}:{s:02d}"


@dataclass(slots=True)
class WordBox:
    rect: QRect
    text: str
    normalized: str
    is_word: bool


@dataclass(slots=True)
class RowLayout:
    width: int
    total_height: int
    time_rect: QRect
    word_boxes: list[WordBox]
    cn_rect: QRect
    cn_text: str


class CueListModel(QAbstractListModel):
    """Stores filtered cue indices without duplicating SubtitleCue data."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._cues: list[SubtitleCue] = []
        self._filtered_indices: list[int] = []
        self._line_translations: dict[str, str] = {}
        self._active_cue_index: int = -1
        self._query: str = ""

    def set_cues(self, cues: list[SubtitleCue]) -> None:
        self.beginResetModel()
        self._cues = cues
        self._rebuild_filter()
        self.endResetModel()

    def set_filter(self, query: str) -> None:
        clean = query.strip().lower()
        if clean == self._query:
            return
        self.beginResetModel()
        self._query = clean
        self._rebuild_filter()
        self.endResetModel()

    def _rebuild_filter(self) -> None:
        if not self._query:
            self._filtered_indices = list(range(len(self._cues)))
        else:
            q = self._query
            self._filtered_indices = [
                i
                for i, c in enumerate(self._cues)
                if q in c.text.lower() or (c.secondary_text and q in c.secondary_text.lower())
            ]

    def set_line_translation(self, en_text: str, cn_text: str) -> None:
        self._line_translations[en_text] = cn_text
        # Refresh matching visible rows
        for row, cue_idx in enumerate(self._filtered_indices):
            if self._cues[cue_idx].text == en_text:
                idx = self.index(row, 0)
                self.dataChanged.emit(idx, idx)

    def set_active_cue_index(self, cue_idx: int) -> int | None:
        """Update highlighted cue index and return matching filtered row (or None)."""
        prev_idx = self._active_cue_index
        self._active_cue_index = cue_idx
        target_row = None
        for row, orig_idx in enumerate(self._filtered_indices):
            if orig_idx == prev_idx or orig_idx == cue_idx:
                mi = self.index(row, 0)
                self.dataChanged.emit(mi, mi)
            if orig_idx == cue_idx:
                target_row = row
        return target_row

    def rowCount(self, parent: QModelIndex = QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._filtered_indices)

    def data(self, index: QModelIndex, role: int = Qt.ItemDataRole.DisplayRole):
        if not index.isValid() or not (0 <= index.row() < len(self._filtered_indices)):
            return None
        cue_idx = self._filtered_indices[index.row()]
        cue = self._cues[cue_idx]
        if role == Qt.ItemDataRole.UserRole:
            cn = cue.secondary_text or self._line_translations.get(cue.text, "")
            return (cue_idx, cue, cn, cue_idx == self._active_cue_index)
        return cue.text


class CueItemDelegate(QStyledItemDelegate):
    """High-speed painter and word-box hit-tester for virtualized transcript rows."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._font_family = "Segoe UI"
        self._show_cn = False
        self._language = "auto"
        self._saved_words: set[str] = set()
        self._saved_phrase_parts: list[tuple[str, ...]] = []
        self._hovered_row = -1
        self._hovered_word_idx = -1
        self._selection_row = -1
        self._selection_range: tuple[int, int] | None = None
        self._layout_cache: dict[tuple[int, int, bool, str, str], RowLayout] = {}

    def invalidate_cache(self) -> None:
        self._layout_cache.clear()

    def set_options(
        self, font_family: str, show_cn: bool, saved_words: set[str], language: str = "auto"
    ) -> None:
        if (
            font_family != self._font_family
            or show_cn != self._show_cn
            or language != self._language
        ):
            self._layout_cache.clear()
        self._font_family = font_family
        self._show_cn = show_cn
        self._language = language or "auto"
        self._saved_words = saved_words
        self._saved_phrase_parts = saved_phrase_parts(saved_words)

    def set_hovered_token(self, row: int, word_idx: int) -> None:
        self._hovered_row = row
        self._hovered_word_idx = word_idx

    def set_selected_range(self, row: int, start: int, end: int) -> None:
        self._selection_row = row
        self._selection_range = (min(start, end), max(start, end))

    def clear_selection(self) -> None:
        self._selection_row = -1
        self._selection_range = None

    def _compute_layout(self, cue_idx: int, cue: SubtitleCue, cn_text: str, width: int) -> RowLayout:
        key = (cue_idx, width, self._show_cn, self._font_family, cn_text if self._show_cn else "")
        cached = self._layout_cache.get(key)
        if cached is not None:
            return cached

        en_font = QFont(self._font_family, 10)
        fm_en = QFontMetrics(en_font)
        cn_font = QFont(self._font_family, 9)
        fm_cn = QFontMetrics(cn_font)
        time_font = QFont("Consolas", 9)
        fm_time = QFontMetrics(time_font)

        pad_x = 10
        pad_y = 7
        ts_str = format_timestamp(cue.start_ms)
        ts_w = max(46, fm_time.horizontalAdvance(ts_str) + 12)
        ts_h = fm_time.height() + 6
        time_rect = QRect(pad_x, pad_y + 2, ts_w, ts_h)

        text_left = pad_x + ts_w + 10
        text_right = max(text_left + 80, width - pad_x)
        x = text_left
        y = pad_y
        line_h = fm_en.height() + 4

        boxes: list[WordBox] = []
        for tok in tokenize_text(cue.text, self._language):
            if tok.kind == "text":
                # Keep spaces lightweight without painting hover boxes
                adv = fm_en.horizontalAdvance(tok.value)
                if tok.value.strip():
                    if x + adv > text_right and x > text_left:
                        x = text_left
                        y += line_h
                    boxes.append(WordBox(QRect(x, y, adv, fm_en.height() + 2), tok.value, "", False))
                x += adv
            else:
                adv = fm_en.horizontalAdvance(tok.value) + 4
                if x + adv > text_right and x > text_left:
                    x = text_left
                    y += line_h
                boxes.append(WordBox(QRect(x, y, adv, fm_en.height() + 2), tok.value, tok.normalized, True))
                x += adv + 1

        bottom_y = max(y + fm_en.height() + 2, time_rect.bottom())
        cn_rect = QRect()
        shown_cn = cn_text if self._show_cn else ""
        if shown_cn:
            avail_w = text_right - text_left
            br = fm_cn.boundingRect(0, 0, avail_w, 1000, Qt.TextFlag.TextWordWrap, shown_cn)
            cn_rect = QRect(text_left, bottom_y + 4, avail_w, br.height() + 2)
            bottom_y = cn_rect.bottom()

        layout = RowLayout(
            width=width,
            total_height=bottom_y + pad_y,
            time_rect=time_rect,
            word_boxes=boxes,
            cn_rect=cn_rect,
            cn_text=shown_cn,
        )
        if len(self._layout_cache) > 4000:
            self._layout_cache.clear()
        self._layout_cache[key] = layout
        return layout

    def get_layout_for_index(self, index: QModelIndex, width: int) -> RowLayout | None:
        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            return None
        cue_idx, cue, cn_text, _ = data
        return self._compute_layout(cue_idx, cue, cn_text, width)

    def saved_underline_segments(self, layout: RowLayout) -> list[tuple[int, int, int]]:
        """Return ``(x1, x2, y)`` underline runs for saved words and phrases.

        All words of a saved phrase on the same visual line are joined into a single
        run so the underline is continuous across spaces and punctuation instead of
        being drawn separately under each word.
        """
        word_box_indices = [i for i, wb in enumerate(layout.word_boxes) if wb.is_word]
        runs = phrase_span_runs(
            [layout.word_boxes[i].normalized for i in word_box_indices],
            self._saved_phrase_parts,
        )
        segments: list[tuple[int, int, int]] = []
        phrase_box_indices: set[int] = set()

        for run in runs:
            boxes = [layout.word_boxes[word_box_indices[i]] for i in run]
            phrase_box_indices.update(word_box_indices[i] for i in run)
            # A phrase may wrap: keep one joined segment per visual text line.
            lines: dict[int, list[int]] = {}
            for wb in boxes:
                rect = wb.rect
                bounds = lines.get(rect.top())
                if bounds is None:
                    lines[rect.top()] = [rect.left(), rect.right(), rect.bottom() - 1]
                else:
                    bounds[0] = min(bounds[0], rect.left())
                    bounds[1] = max(bounds[1], rect.right())
            segments.extend((left, right, y) for left, right, y in lines.values())

        for idx, wb in enumerate(layout.word_boxes):
            if not wb.is_word or idx in phrase_box_indices:
                continue
            if wb.normalized in self._saved_words:
                segments.append((wb.rect.left() + 1, wb.rect.right() - 1, wb.rect.bottom() - 1))
        return segments

    def sizeHint(self, option: QStyleOptionViewItem, index: QModelIndex) -> QSize:
        width = max(220, option.rect.width() or 320)
        layout = self.get_layout_for_index(index, width)
        return QSize(width, layout.total_height if layout else 36)

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        data = index.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        cue_idx, cue, cn_text, is_active = data
        width = max(220, option.rect.width())
        layout = self._compute_layout(cue_idx, cue, cn_text, width)

        painter.save()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        origin = option.rect.topLeft()
        row_rect = option.rect.adjusted(3, 2, -3, -2)

        if is_active:
            painter.setBrush(QColor(56, 189, 248, 36))
            painter.setPen(QPen(QColor(56, 189, 248, 120), 1))
            painter.drawRoundedRect(row_rect, 8, 8)
        elif index.row() == self._hovered_row:
            painter.setBrush(QColor(148, 163, 184, 22))
            painter.setPen(Qt.PenStyle.NoPen)
            painter.drawRoundedRect(row_rect, 8, 8)

        # Timestamp pill
        ts_rect = layout.time_rect.translated(origin)
        painter.setBrush(QColor(56, 189, 248, 32))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(ts_rect, 5, 5)
        painter.setFont(QFont("Consolas", 9))
        painter.setPen(QColor("#38bdf8"))
        painter.drawText(ts_rect, Qt.AlignmentFlag.AlignCenter, format_timestamp(cue.start_ms))

        # English tokenized words
        en_font = QFont(self._font_family, 10)
        painter.setFont(en_font)
        for idx_box, wb in enumerate(layout.word_boxes):
            r = wb.rect.translated(origin)
            is_hov_word = wb.is_word and index.row() == self._hovered_row and idx_box == self._hovered_word_idx
            is_selected_word = (
                wb.is_word
                and index.row() == self._selection_row
                and self._selection_range is not None
                and self._selection_range[0] <= idx_box <= self._selection_range[1]
            )
            if is_selected_word:
                painter.setBrush(QColor(56, 189, 248, 105))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(r, 4, 4)
            elif is_hov_word:
                painter.setBrush(QColor(56, 189, 248, 85))
                painter.setPen(Qt.PenStyle.NoPen)
                painter.drawRoundedRect(r, 4, 4)

            painter.setPen(QColor("#7dd3fc") if (is_selected_word or is_hov_word) else QColor("#f1f5f9"))
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter if wb.is_word else Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, wb.text)

        # Saved-vocabulary underlines are painted last, as continuous runs, so a saved
        # phrase reads as one line and hover/selection backgrounds cannot cover it.
        underline_segments = self.saved_underline_segments(layout)
        if underline_segments:
            painter.setPen(QPen(QColor(250, 204, 21, 200), 1.5))
            for x1, x2, y in underline_segments:
                painter.drawLine(
                    origin.x() + x1, origin.y() + y, origin.x() + x2, origin.y() + y
                )

        # Chinese translation line
        if layout.cn_text and not layout.cn_rect.isEmpty():
            cn_r = layout.cn_rect.translated(origin)
            painter.setFont(QFont(self._font_family, 9))
            painter.setPen(QColor("#94a3b8"))
            painter.drawText(cn_r, Qt.TextFlag.TextWordWrap | Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop, layout.cn_text)

        painter.restore()


class TranscriptListView(QListView):
    """ListView supporting per-word hover/click and timestamp-pill seeking."""

    cue_seek_requested = Signal(int)
    word_hovered = Signal(str, str, str, QRect)
    word_hover_left = Signal()
    word_clicked = Signal(str, str, str, QRect)
    phrase_selected = Signal(str, str, QRect)
    close_requested = Signal()
    user_scrolled = Signal()

    def __init__(self, delegate: CueItemDelegate, parent=None) -> None:
        super().__init__(parent)
        self._delegate = delegate
        self.setItemDelegate(delegate)
        self.setMouseTracking(True)
        self.setVerticalScrollMode(QAbstractItemView.ScrollMode.ScrollPerPixel)
        self.setUniformItemSizes(False)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.setStyleSheet("QListView { background: transparent; border: none; }")
        self._last_hover_key: tuple[int, int] | None = None
        self._selecting = False
        self._sel_row = -1
        self._sel_anchor_idx = -1
        self._sel_current_idx = -1

    def resizeEvent(self, event) -> None:
        self._delegate.invalidate_cache()
        self.doItemsLayout()
        super().resizeEvent(event)

    def wheelEvent(self, event) -> None:
        self.user_scrolled.emit()
        super().wheelEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        self._clear_hover()
        super().leaveEvent(event)

    def clear_selection(self) -> None:
        self._selecting = False
        self._sel_row = -1
        self._sel_anchor_idx = -1
        self._sel_current_idx = -1
        self._delegate.clear_selection()
        self.viewport().update()

    def is_word_selecting(self) -> bool:
        """Return whether a multi-word drag selection is currently in progress."""
        return self._selecting

    @staticmethod
    def _nearest_word_box_index(layout: RowLayout, local_pos: QPoint, max_dist: int = 48) -> int | None:
        """Find the closest word box, tolerating gaps and punctuation between words."""
        best_idx: int | None = None
        best_dist: int | None = None
        for box_idx, wb in enumerate(layout.word_boxes):
            if not wb.is_word:
                continue
            rect = wb.rect
            if rect.contains(local_pos):
                return box_idx
            dx = max(rect.left() - local_pos.x(), 0, local_pos.x() - rect.right())
            dy = max(rect.top() - local_pos.y(), 0, local_pos.y() - rect.bottom())
            dist = dx * dx + dy * dy
            if best_dist is None or dist < best_dist:
                best_idx, best_dist = box_idx, dist
        if best_idx is not None and best_dist is not None and best_dist <= max_dist * max_dist:
            return best_idx
        return None

    def _word_index_for_drag(self, pos: QPoint) -> int | None:
        """Map a drag position to a word index inside the row where the drag started."""
        model = self.model()
        if model is None or self._sel_row < 0:
            return None
        row_idx = model.index(self._sel_row, 0)
        if not row_idx.isValid():
            return None
        row_rect = self.visualRect(row_idx)
        if not row_rect.isValid():
            return None
        layout = self._delegate.get_layout_for_index(row_idx, max(220, row_rect.width()))
        if layout is None:
            return None
        local = pos - row_rect.topLeft()
        # Let a slightly wobbly horizontal drag keep extending the selection instead of
        # dying the moment the pointer drifts off the row's text line.
        if local.y() < -32 or local.y() > row_rect.height() + 32:
            return None
        return self._nearest_word_box_index(layout, local)

    def _row_word_index_at(self, idx, row_rect: QRect, viewport_pos: QPoint) -> int | None:
        """Find the word nearest to a press in the row's text area (gaps/punctuation)."""
        layout = self._delegate.get_layout_for_index(idx, max(220, row_rect.width()))
        if layout is None:
            return None
        local = viewport_pos - row_rect.topLeft()
        text_rect = QRect()
        for wb in layout.word_boxes:
            if not wb.text.strip():
                continue
            text_rect = wb.rect if text_rect.isNull() else text_rect.united(wb.rect)
        # Only treat presses on the rendered text line (plus a small margin) as selection; a
        # click on the empty part of the row keeps its original seek behaviour.
        if text_rect.isNull() or not text_rect.adjusted(-8, -6, 8, 6).contains(local):
            return None
        return self._nearest_word_box_index(layout, local)

    def _clear_hover(self) -> None:
        if self._last_hover_key is not None:
            self._last_hover_key = None
            self._delegate.set_hovered_token(-1, -1)
            self.viewport().update()
            self.word_hover_left.emit()
        self.setCursor(Qt.CursorShape.ArrowCursor)

    def _hit_test(self, pos: QPoint):
        idx = self.indexAt(pos)
        if not idx.isValid():
            return None, None, None, None
        rect = self.visualRect(idx)
        layout = self._delegate.get_layout_for_index(idx, max(220, rect.width()))
        if layout is None:
            return None, None, None, None
        local_pos = pos - rect.topLeft()
        if layout.time_rect.contains(local_pos):
            return idx, "time", None, rect
        for w_idx, wb in enumerate(layout.word_boxes):
            if wb.is_word and wb.rect.contains(local_pos):
                return idx, "word", (w_idx, wb), rect
        return idx, "row", None, rect

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._selecting:
            if event.buttons() & Qt.MouseButton.LeftButton:
                target = self._word_index_for_drag(event.pos())
                if target is not None and target != self._sel_current_idx and self._sel_anchor_idx >= 0:
                    self._sel_current_idx = target
                    self._delegate.set_selected_range(self._sel_row, self._sel_anchor_idx, target)
                    self.viewport().update()
                event.accept()
                return
            # The button was released without us seeing the release event.
            self._finish_word_selection()
            return

        idx, kind, payload, row_rect = self._hit_test(event.pos())
        if idx is None:
            self._clear_hover()
            return

        if kind == "time":
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            if self._last_hover_key is not None:
                self._last_hover_key = None
                self.word_hover_left.emit()
            self._delegate.set_hovered_token(idx.row(), -1)
            self.viewport().update()
            return

        if kind == "word" and payload is not None and row_rect is not None:
            w_idx, wb = payload
            self.setCursor(Qt.CursorShape.PointingHandCursor)
            key = (idx.row(), w_idx)
            if key != self._last_hover_key:
                self._last_hover_key = key
                self._delegate.set_hovered_token(idx.row(), w_idx)
                self.viewport().update()
                data = idx.data(Qt.ItemDataRole.UserRole)
                context = data[1].text if data else ""
                word_rect = wb.rect.translated(row_rect.topLeft())
                global_rect = QRect(self.viewport().mapToGlobal(word_rect.topLeft()), word_rect.size())
                self.word_hovered.emit(wb.normalized, wb.text, context, global_rect)
            return

        self.setCursor(Qt.CursorShape.ArrowCursor)
        if self._last_hover_key is not None:
            self._last_hover_key = None
            self.word_hover_left.emit()
        self._delegate.set_hovered_token(idx.row(), -1)
        self.viewport().update()

    def _begin_word_selection(self, row: int, w_idx: int) -> None:
        self._selecting = True
        self._sel_row = row
        self._sel_anchor_idx = w_idx
        self._sel_current_idx = w_idx
        self._last_hover_key = None
        self._delegate.set_hovered_token(-1, -1)
        self._delegate.set_selected_range(row, w_idx, w_idx)
        self.viewport().update()
        self.word_hover_left.emit()

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            return
        idx, kind, payload, row_rect = self._hit_test(event.pos())
        if idx is None:
            return
        data = idx.data(Qt.ItemDataRole.UserRole)
        if not data:
            return
        cue_idx, cue, _, _ = data
        if kind == "time":
            self.cue_seek_requested.emit(cue_idx)
            return
        if kind == "word" and payload is not None and row_rect is not None:
            w_idx, _wb = payload
            self._begin_word_selection(idx.row(), w_idx)
            event.accept()
            return
        if kind == "row" and row_rect is not None:
            # Like selecting text: a press in the spaces/punctuation between words starts a
            # word drag instead of being ignored (it used to seek the cue).
            w_idx = self._row_word_index_at(idx, row_rect, event.pos())
            if w_idx is not None:
                self._begin_word_selection(idx.row(), w_idx)
                event.accept()
                return
        self.cue_seek_requested.emit(cue_idx)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton and self._selecting:
            self._finish_word_selection()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def _finish_word_selection(self) -> None:
        if not self._selecting:
            return
        row = self._sel_row
        anchor = self._sel_anchor_idx
        current = self._sel_current_idx
        self._selecting = False
        self._sel_row = -1
        self._sel_anchor_idx = -1
        self._sel_current_idx = -1

        if row < 0 or anchor < 0:
            self.clear_selection()
            return
        model = self.model()
        idx = model.index(row, 0) if model is not None else QModelIndex()
        data = idx.data(Qt.ItemDataRole.UserRole) if idx.isValid() else None
        if not data:
            self.clear_selection()
            return
        _cue_idx, cue, _, _ = data
        row_rect = self.visualRect(idx)
        layout = self._delegate.get_layout_for_index(idx, max(220, row_rect.width()))
        if layout is None:
            self.clear_selection()
            return

        selected_boxes = [
            (box_idx, wb)
            for box_idx, wb in enumerate(layout.word_boxes)
            if wb.is_word and min(anchor, current) <= box_idx <= max(anchor, current)
        ]

        if len(selected_boxes) >= 2:
            context_text = cue.text
            if resolve_text_language(context_text, self._delegate._language) == "ja":
                phrase = "".join(wb.text for _, wb in selected_boxes)
            else:
                phrase = " ".join(wb.text for _, wb in selected_boxes)
            phrase_rect = QRect()
            for _box_idx, wb in selected_boxes:
                word_rect = wb.rect.translated(row_rect.topLeft())
                global_rect = QRect(self.viewport().mapToGlobal(word_rect.topLeft()), word_rect.size())
                phrase_rect = global_rect if phrase_rect.isNull() else phrase_rect.united(global_rect)
            self._delegate.set_selected_range(row, anchor, current)
            self.viewport().update()
            self.phrase_selected.emit(phrase, cue.text, phrase_rect)
            return

        self._delegate.clear_selection()
        self.viewport().update()
        if selected_boxes:
            _box_idx, wb = selected_boxes[0]
            word_rect = wb.rect.translated(row_rect.topLeft())
            global_rect = QRect(self.viewport().mapToGlobal(word_rect.topLeft()), word_rect.size())
            self.word_clicked.emit(wb.normalized, wb.text, cue.text, global_rect)


class TranscriptSidebar(QFrame):
    """Collapsible Language Reactor transcript sidebar with search, track selector, and calibration bar."""

    track_selected = Signal(int)
    load_local_sub_requested = Signal()
    open_sub_studio_requested = Signal(int)  # tab index: 0=search, 1=local, 2=calibrate
    cue_seek_requested = Signal(int)
    toggle_setting_requested = Signal(str)
    quick_shift_requested = Signal(int)  # delta_ms
    align_current_requested = Signal()
    word_hovered = Signal(str, str, str, QRect)
    word_hover_left = Signal()
    word_clicked = Signal(str, str, str, QRect)
    phrase_selected = Signal(str, str, QRect)
    close_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("transcriptSidebar")
        self.setMinimumWidth(330)
        self.setMaximumWidth(460)
        self._manual_scroll_until = 0.0
        self._auto_scroll = True

        self.setStyleSheet("""
            QFrame#transcriptSidebar {
                background-color: #11151f;
                border-left: 1px solid rgba(148, 163, 184, 0.2);
            }
            QFrame#sbHeader {
                background-color: #151b29;
                border-bottom: 1px solid rgba(148, 163, 184, 0.16);
            }
            QLabel#sbLogo {
                background-color: #0ea5e9;
                color: #ffffff;
                font-size: 11px;
                font-weight: 800;
                border-radius: 6px;
                padding: 3px 6px;
            }
            QLabel#sbTitle {
                font-size: 13px;
                font-weight: 700;
                color: #f8fafc;
            }
            QLabel#sbStatus {
                font-size: 11px;
                color: #94a3b8;
            }
            QFrame#sbControls {
                background-color: #0f141e;
                border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            }
            QPushButton#sbSmallBtn {
                background-color: rgba(30, 41, 59, 0.85);
                color: #cbd5e1;
                border: 1px solid rgba(148, 163, 184, 0.24);
                padding: 4px 8px;
                font-size: 11px;
                border-radius: 6px;
            }
            QPushButton#sbSmallBtn:hover {
                border-color: rgba(56, 189, 248, 0.6);
                background-color: rgba(56, 189, 248, 0.22);
                color: #ffffff;
            }
            QPushButton#sbSmallBtn[active="true"] {
                background-color: rgba(14, 165, 233, 0.28);
                border-color: #38bdf8;
                color: #7dd3fc;
            }
            QPushButton#sbCloseBtn {
                background-color: rgba(30, 41, 59, 0.85);
                color: #94a3b8;
                border: 1px solid rgba(148, 163, 184, 0.24);
                padding: 4px 7px;
                font-size: 11px;
                border-radius: 6px;
                min-width: 0px;
            }
            QPushButton#sbCloseBtn:hover {
                border-color: rgba(248, 113, 113, 0.65);
                background-color: rgba(239, 68, 68, 0.22);
                color: #ffffff;
            }
            QPushButton#sbCalBtn {
                background-color: rgba(30, 41, 59, 0.85);
                color: #cbd5e1;
                border: 1px solid rgba(148, 163, 184, 0.24);
                padding: 3px 6px;
                font-size: 11px;
                border-radius: 5px;
            }
            QPushButton#sbCalBtn:hover {
                border-color: rgba(56, 189, 248, 0.6);
                background-color: rgba(56, 189, 248, 0.22);
                color: #ffffff;
            }
            QFrame#calStrip {
                background-color: rgba(30, 41, 59, 0.45);
                border: 1px solid rgba(148, 163, 184, 0.16);
                border-radius: 7px;
            }
            QLabel#calLabel {
                font-size: 11px;
                color: #7dd3fc;
                font-weight: 600;
            }
        """)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Header
        header = QFrame()
        header.setObjectName("sbHeader")
        h_lay = QHBoxLayout(header)
        h_lay.setContentsMargins(12, 10, 12, 10)
        h_lay.setSpacing(6)

        logo = QLabel("LR")
        logo.setObjectName("sbLogo")
        h_lay.addWidget(logo, 0, Qt.AlignmentFlag.AlignTop)

        title_col = QVBoxLayout()
        title_col.setSpacing(1)
        title_lbl = QLabel("Local Language Reactor")
        title_lbl.setObjectName("sbTitle")
        self._status_lbl = QLabel("请打开视频或拖入字幕")
        self._status_lbl.setObjectName("sbStatus")
        title_col.addWidget(title_lbl)
        title_col.addWidget(self._status_lbl)
        h_lay.addLayout(title_col, 1)

        btn_search_sub = QPushButton("搜/下字幕")
        btn_search_sub.setObjectName("sbSmallBtn")
        btn_search_sub.clicked.connect(lambda: self.open_sub_studio_requested.emit(0))
        h_lay.addWidget(btn_search_sub)

        self._btn_enabled = QPushButton("已开启")
        self._btn_enabled.setObjectName("sbSmallBtn")
        self._btn_enabled.clicked.connect(lambda: self.toggle_setting_requested.emit("enabled"))
        h_lay.addWidget(self._btn_enabled)

        self._btn_close = QPushButton("✕")
        self._btn_close.setObjectName("sbCloseBtn")
        self._btn_close.setToolTip("关闭侧边栏 (快捷键: T)")
        self._btn_close.clicked.connect(self.close_requested.emit)
        h_lay.addWidget(self._btn_close)

        root.addWidget(header)

        # Controls block
        controls = QFrame()
        controls.setObjectName("sbControls")
        c_lay = QVBoxLayout(controls)
        c_lay.setContentsMargins(10, 8, 10, 8)
        c_lay.setSpacing(7)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        self._track_combo = QComboBox()
        self._track_combo.setMinimumWidth(140)
        self._track_combo.currentIndexChanged.connect(self._on_track_combo_changed)

        self._search_edit = QLineEdit()
        self._search_edit.setPlaceholderText("搜索字幕词句...")
        self._search_edit.setClearButtonEnabled(True)
        self._search_edit.textChanged.connect(self._on_search_changed)

        row1.addWidget(self._track_combo, 1)
        row1.addWidget(self._search_edit, 1)
        c_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(5)
        self._btn_cn = QPushButton("中文译文")
        self._btn_pause = QPushButton("悬停暂停")
        self._btn_pron = QPushButton("悬停发音")
        self._btn_scroll = QPushButton("自动跟随")
        for b, key in (
            (self._btn_cn, "show_line_translation"),
            (self._btn_pause, "auto_pause_on_hover"),
            (self._btn_pron, "auto_pronounce_on_hover"),
            (self._btn_scroll, "auto_scroll_sidebar"),
        ):
            b.setObjectName("sbSmallBtn")
            b.clicked.connect(lambda _chk=False, k=key: self.toggle_setting_requested.emit(k))
            row2.addWidget(b)
        c_lay.addLayout(row2)

        # Inline calibration micro-bar
        cal_strip = QFrame()
        cal_strip.setObjectName("calStrip")
        cal_lay = QHBoxLayout(cal_strip)
        cal_lay.setContentsMargins(7, 4, 7, 4)
        cal_lay.setSpacing(4)

        self._offset_lbl = QLabel("偏移 +0.0s")
        self._offset_lbl.setObjectName("calLabel")
        cal_lay.addWidget(self._offset_lbl)
        cal_lay.addStretch(1)

        for label, delta in (("-0.5s", -500), ("-0.1s", -100)):
            b = QPushButton(label)
            b.setObjectName("sbCalBtn")
            b.clicked.connect(lambda _chk=False, d=delta: self.quick_shift_requested.emit(d))
            cal_lay.addWidget(b)

        btn_align = QPushButton("对齐")
        btn_align.setObjectName("sbCalBtn")
        btn_align.setToolTip("将高亮/邻近这句字幕直接对齐到当前视频播放时间")
        btn_align.clicked.connect(self.align_current_requested.emit)
        cal_lay.addWidget(btn_align)

        for label, delta in (("+0.1s", 100), ("+0.5s", 500)):
            b = QPushButton(label)
            b.setObjectName("sbCalBtn")
            b.clicked.connect(lambda _chk=False, d=delta: self.quick_shift_requested.emit(d))
            cal_lay.addWidget(b)

        btn_adv_cal = QPushButton("校准")
        btn_adv_cal.setObjectName("sbCalBtn")
        btn_adv_cal.setToolTip("打开完整时间轴校准（双点拉伸 / 帧率 / 保存）")
        btn_adv_cal.clicked.connect(lambda: self.open_sub_studio_requested.emit(2))
        cal_lay.addWidget(btn_adv_cal)

        c_lay.addWidget(cal_strip)
        root.addWidget(controls)

        # Virtualized cue list
        self._model = CueListModel(self)
        self._delegate = CueItemDelegate(self)
        self._list_view = TranscriptListView(self._delegate, self)
        self._list_view.setModel(self._model)
        self._list_view.cue_seek_requested.connect(self.cue_seek_requested.emit)
        self._list_view.word_hovered.connect(self.word_hovered.emit)
        self._list_view.word_hover_left.connect(self.word_hover_left.emit)
        self._list_view.word_clicked.connect(self.word_clicked.emit)
        self._list_view.phrase_selected.connect(self.phrase_selected.emit)
        self._list_view.user_scrolled.connect(self._mark_manual_scroll)

        self._empty_lbl = QLabel("暂未加载字幕 / 歌词。\n可拖入视频、音乐或 .srt/.ass/.vtt/.lrc 字幕歌词文件，\n或点击上方「🔍 字幕」「🎵 歌词」联网搜索下载。")
        self._empty_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._empty_lbl.setStyleSheet("color: #94a3b8; font-size: 12.5px; padding: 28px; line-height: 1.5;")

        root.addWidget(self._empty_lbl, 1)
        root.addWidget(self._list_view, 1)
        self._list_view.hide()

        self._updating_combo = False

    def _mark_manual_scroll(self) -> None:
        self._manual_scroll_until = time.monotonic() + 4.5

    def _on_search_changed(self, text: str) -> None:
        self._list_view.clear_selection()
        self._model.set_filter(text)

    def clear_word_selection(self) -> None:
        """Clear the multi-word drag selection highlight."""
        self._list_view.clear_selection()

    def is_word_selecting(self) -> bool:
        """Return whether a multi-word drag selection is in progress in the transcript."""
        return self._list_view.is_word_selecting()

    def _on_track_combo_changed(self, idx: int) -> None:
        if self._updating_combo or idx < 0:
            return
        data = self._track_combo.itemData(idx)
        if data == "__OPEN_LOCAL__":
            self.load_local_sub_requested.emit()
            return
        if isinstance(data, int):
            self.track_selected.emit(data)

    def set_tracks(self, tracks: list[SubtitleTrack], current_idx: int) -> None:
        self._updating_combo = True
        self._track_combo.clear()
        if not tracks:
            self._track_combo.addItem("暂无字幕轨", -1)
        else:
            for i, tr in enumerate(tracks):
                self._track_combo.addItem(tr.title, i)
            if 0 <= current_idx < len(tracks):
                self._track_combo.setCurrentIndex(current_idx)
        self._track_combo.addItem("📂 打开本地字幕文件...", "__OPEN_LOCAL__")
        self._updating_combo = False

    def set_cues(self, cues: list[SubtitleCue], status_text: str) -> None:
        self._status_lbl.setText(status_text)
        self._list_view.clear_selection()
        self._delegate.invalidate_cache()
        self._model.set_cues(cues)
        has_cues = len(cues) > 0
        self._empty_lbl.setVisible(not has_cues)
        self._list_view.setVisible(has_cues)

    def set_offset_display(self, total_shift_ms: int) -> None:
        sec = total_shift_ms / 1000.0
        sign = "+" if sec >= 0 else ""
        self._offset_lbl.setText(f"偏移 {sign}{sec:.1f}s")

    def set_active_cue(self, cue_idx: int) -> None:
        row = self._model.set_active_cue_index(cue_idx)
        if row is not None and self._auto_scroll and time.monotonic() >= self._manual_scroll_until:
            mi = self._model.index(row, 0)
            self._list_view.scrollTo(mi, QAbstractItemView.ScrollHint.PositionAtCenter)

    def set_line_translation(self, en_text: str, cn_text: str) -> None:
        self._model.set_line_translation(en_text, cn_text)

    def apply_settings(
        self,
        enabled: bool,
        font_family: str,
        show_cn: bool,
        auto_pause: bool,
        auto_pronounce: bool,
        auto_scroll: bool,
        saved_words: set[str],
        language: str = "auto",
    ) -> None:
        self._auto_scroll = auto_scroll
        self._btn_enabled.setText("已开启" if enabled else "已关闭")
        for btn, active in (
            (self._btn_enabled, enabled),
            (self._btn_cn, show_cn),
            (self._btn_pause, auto_pause),
            (self._btn_pron, auto_pronounce),
            (self._btn_scroll, auto_scroll),
        ):
            btn.setProperty("active", "true" if active else "false")
            btn.style().unpolish(btn)
            btn.style().polish(btn)

        self._delegate.set_options(font_family, show_cn, saved_words, language=language)
        self._list_view.doItemsLayout()
        self._list_view.viewport().update()
