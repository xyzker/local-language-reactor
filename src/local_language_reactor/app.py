"""Application entry point for Local Language Reactor."""

from __future__ import annotations

import ctypes
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from local_language_reactor.config import APP_ID, APP_NAME
from local_language_reactor.ui import load_app_icon
from local_language_reactor.ui.main_window import MainWindow
from local_language_reactor.ui.theme import apply_dark_theme


def _set_windows_app_user_model_id() -> None:
    """Assign an explicit Windows AppUserModelID so the taskbar displays the app icon."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(APP_ID)
    except Exception:
        pass


def main(argv: list[str] | None = None) -> int:
    _set_windows_app_user_model_id()
    args = argv if argv is not None else sys.argv
    app = QApplication.instance()
    if app is None:
        QApplication.setAttribute(Qt.ApplicationAttribute.AA_UseDesktopOpenGL)
        app = QApplication(args)
    app.setApplicationName(APP_NAME)
    icon = load_app_icon()
    if not icon.isNull():
        app.setWindowIcon(icon)
    apply_dark_theme(app)

    initial_video = args[1] if len(args) > 1 else ""
    win = MainWindow(initial_video=initial_video)
    win.showMaximized()
    return app.exec()
