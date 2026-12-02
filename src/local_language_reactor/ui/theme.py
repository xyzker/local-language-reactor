"""Dark Language Reactor theme tokens and application stylesheet."""

from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import QApplication

APP_QSS = """
QMainWindow, QDialog {
    background-color: #0b0e17;
    color: #f1f5f9;
    font-family: "Segoe UI", "Microsoft YaHei", sans-serif;
}

QWidget {
    color: #f1f5f9;
}

QMenuBar {
    background-color: #101522;
    color: #e2e8f0;
    border-bottom: 1px solid rgba(148, 163, 184, 0.16);
}

QMenuBar::item {
    padding: 5px 10px;
    background: transparent;
}

QMenuBar::item:selected {
    background: rgba(56, 189, 248, 0.2);
    border-radius: 4px;
}

QMenu {
    background-color: #131927;
    border: 1px solid rgba(148, 163, 184, 0.25);
    border-radius: 8px;
    padding: 4px;
}

QMenu::item {
    padding: 6px 20px;
    border-radius: 5px;
}

QMenu::item:selected {
    background-color: rgba(56, 189, 248, 0.24);
    color: #ffffff;
}

QPushButton {
    background-color: rgba(30, 41, 59, 0.88);
    color: #e2e8f0;
    border: 1px solid rgba(148, 163, 184, 0.26);
    border-radius: 7px;
    padding: 5px 11px;
    font-size: 12px;
}

QPushButton:hover {
    border-color: rgba(56, 189, 248, 0.6);
    background-color: rgba(56, 189, 248, 0.2);
    color: #ffffff;
}

QPushButton:checked, QPushButton[active="true"] {
    background-color: rgba(14, 165, 233, 0.28);
    border-color: #38bdf8;
    color: #7dd3fc;
}

QPushButton#primaryBtn {
    background-color: #0284c7;
    border-color: #38bdf8;
    color: #ffffff;
    font-weight: 600;
}

QPushButton#primaryBtn:hover {
    background-color: #0ea5e9;
}

QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #182032;
    color: #f1f5f9;
    border: 1px solid rgba(148, 163, 184, 0.26);
    border-radius: 7px;
    padding: 5px 9px;
    font-size: 12px;
    selection-background-color: #0284c7;
}

QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #38bdf8;
}

QComboBox::drop-down {
    border: none;
    width: 22px;
}

QComboBox QAbstractItemView {
    background-color: #131927;
    color: #f1f5f9;
    border: 1px solid rgba(148, 163, 184, 0.28);
    selection-background-color: rgba(56, 189, 248, 0.26);
}

QSlider::groove:horizontal {
    height: 5px;
    background: rgba(148, 163, 184, 0.25);
    border-radius: 3px;
}

QSlider::sub-page:horizontal {
    background: #38bdf8;
    border-radius: 3px;
}

QSlider::handle:horizontal {
    background: #f8fafc;
    border: 2px solid #38bdf8;
    width: 13px;
    height: 13px;
    margin: -5px 0;
    border-radius: 8px;
}

QTabWidget::pane {
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 10px;
    background-color: #111623;
    top: -1px;
}

QTabBar::tab {
    background: rgba(30, 41, 59, 0.5);
    color: #94a3b8;
    padding: 7px 15px;
    margin-right: 4px;
    border-top-left-radius: 8px;
    border-top-right-radius: 8px;
}

QTabBar::tab:selected {
    background: #111623;
    color: #38bdf8;
    font-weight: 600;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-bottom: none;
}

QTableWidget, QListWidget {
    background-color: #0f1420;
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 8px;
    gridline-color: rgba(148, 163, 184, 0.12);
    outline: 0;
}

QHeaderView::section {
    background-color: #171f30;
    color: #cbd5e1;
    border: none;
    border-bottom: 1px solid rgba(148, 163, 184, 0.2);
    padding: 6px 8px;
    font-weight: 600;
}

QScrollBar:vertical {
    background: transparent;
    width: 7px;
    margin: 2px;
}

QScrollBar::handle:vertical {
    background: rgba(148, 163, 184, 0.3);
    border-radius: 3px;
    min-height: 24px;
}

QScrollBar::handle:vertical:hover {
    background: rgba(148, 163, 184, 0.5);
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
"""


def apply_dark_theme(app: QApplication) -> None:
    """Apply Fusion dark palette + APP_QSS consistently across all windows and dialogs."""
    app.setStyle("Fusion")
    pal = QPalette()
    pal.setColor(QPalette.ColorRole.Window, QColor("#0b0e17"))
    pal.setColor(QPalette.ColorRole.WindowText, QColor("#f1f5f9"))
    pal.setColor(QPalette.ColorRole.Base, QColor("#111623"))
    pal.setColor(QPalette.ColorRole.AlternateBase, QColor("#171f30"))
    pal.setColor(QPalette.ColorRole.ToolTipBase, QColor("#131722"))
    pal.setColor(QPalette.ColorRole.ToolTipText, QColor("#f1f5f9"))
    pal.setColor(QPalette.ColorRole.Text, QColor("#f1f5f9"))
    pal.setColor(QPalette.ColorRole.Button, QColor("#1e293b"))
    pal.setColor(QPalette.ColorRole.ButtonText, QColor("#e2e8f0"))
    pal.setColor(QPalette.ColorRole.Highlight, QColor("#0284c7"))
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor("#ffffff"))
    pal.setColor(QPalette.ColorRole.PlaceholderText, QColor("#64748b"))
    app.setPalette(pal)
    app.setStyleSheet(APP_QSS)

