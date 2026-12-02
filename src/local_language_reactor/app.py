"""Application entry point for Local Language Reactor."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from local_language_reactor.config import APP_NAME
from local_language_reactor.ui.main_window import MainWindow
from local_language_reactor.ui.theme import apply_dark_theme


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv
    app = QApplication.instance()
    if app is None:
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        app = QApplication(args)
    app.setApplicationName(APP_NAME)
    apply_dark_theme(app)

    initial_video = args[1] if len(args) > 1 else ""
    win = MainWindow(initial_video=initial_video)
    win.showMaximized()
    return app.exec()
