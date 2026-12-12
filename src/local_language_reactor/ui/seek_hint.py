"""Compact timestamp bubble shown while hovering the seek bar."""

from __future__ import annotations

from PySide6.QtCore import QPoint, QRect, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

PADDING_H = 10
PADDING_V = 4
CORNER_RADIUS = 7


class SeekTimeHint(QWidget):
    """Small, input-transparent tooltip showing the seek position under the cursor."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(
            parent,
            Qt.WindowType.ToolTip
            | Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.NoDropShadowWindowHint,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self._text = ""
        self._resize_to_text()

    # -------------------- Content --------------------
    def update_time(self, text: str) -> None:
        if text == self._text:
            return
        self._text = text
        self._resize_to_text()
        self.update()

    def time_text(self) -> str:
        return self._text

    def _hint_font(self) -> QFont:
        font = QFont(self.font())
        font.setBold(True)
        font.setPointSizeF(max(9.0, font.pointSizeF()))
        return font

    def _resize_to_text(self) -> None:
        metrics = QFontMetrics(self._hint_font())
        width = metrics.horizontalAdvance(self._text or "00:00") + PADDING_H * 2
        height = metrics.height() + PADDING_V * 2
        self.setFixedSize(max(46, width), height)

    # -------------------- Geometry --------------------
    def show_near(self, anchor: QPoint, bounds: QRect) -> None:
        """Place the bubble above ``anchor`` (a global point on the seek bar), clamped to screen."""
        width, height = self.width(), self.height()
        x = anchor.x() - width // 2
        x = max(bounds.left() + 6, min(x, bounds.right() - width - 6))
        y = anchor.y() - height - 10
        if y < bounds.top() + 6:
            y = anchor.y() + 34
        self.move(x, y)
        self.show()
        self.raise_()

    # -------------------- Painting --------------------
    def paintEvent(self, _event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        bubble = QPainterPath()
        bubble.addRoundedRect(
            0.5, 0.5, self.width() - 1, self.height() - 1, CORNER_RADIUS, CORNER_RADIUS
        )
        painter.fillPath(bubble, QColor(11, 16, 32, 238))
        painter.setPen(QPen(QColor(148, 163, 184, 120), 1))
        painter.drawPath(bubble)

        painter.setFont(self._hint_font())
        painter.setPen(QColor(125, 211, 252))
        painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, self._text)
        painter.end()
