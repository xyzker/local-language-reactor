"""Tests for the seek-bar hover timestamp hint and the slider's hover signal."""

from __future__ import annotations

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from local_language_reactor.ui.main_window import SeekSlider
from local_language_reactor.ui.seek_hint import SeekTimeHint


def _ensure_qt_app() -> QApplication:
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
    return QApplication.instance() or QApplication([])


def test_seek_slider_emits_hover_time_and_leave():
    _ensure_qt_app()
    slider = SeekSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100_000)
    slider.resize(400, 24)
    slider.show()
    QApplication.processEvents()
    try:
        events: list[tuple[int, QPoint]] = []
        left: list[bool] = []
        slider.hover_position_changed.connect(lambda ms, pos: events.append((ms, pos)))
        slider.hover_left.connect(lambda: left.append(True))

        move = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(200, 12),
            QPointF(400, 600),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        slider.mouseMoveEvent(move)
        assert events
        ms, pos = events[-1]
        assert 25_000 <= ms <= 75_000  # midpoint of 0..100s, style-dependent tolerance
        assert pos == QPoint(200, 12)

        slider.leaveEvent(QEvent(QEvent.Type.Leave))
        assert left == [True]
    finally:
        slider.hide()


def test_seek_time_hint_text_and_screen_clamping():
    _ensure_qt_app()
    hint = SeekTimeHint()
    try:
        hint.update_time("01:23")
        assert hint.time_text() == "01:23"
        assert hint.width() >= 46
        assert hint.width() > hint.height()

        bounds = QRect(0, 0, 1280, 800)
        hint.show_near(QPoint(640, 700), bounds)
        assert hint.isVisible()
        assert hint.y() + hint.height() < 700
        assert 6 <= hint.x() <= 1279 - hint.width() - 6

        hint.show_near(QPoint(2, 700), bounds)
        assert hint.x() >= 6
        hint.show_near(QPoint(1278, 700), bounds)
        assert hint.x() + hint.width() <= 1279 - 6

        hint.update_time("1:23:45")
        assert hint.time_text() == "1:23:45"
        assert hint.width() > 46
    finally:
        hint.hide()
