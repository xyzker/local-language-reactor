"""Application entry point for Local Language Reactor."""

from __future__ import annotations

import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from local_language_reactor.config import APP_NAME
from local_language_reactor.file_association import ensure_file_associations_async
from local_language_reactor.taskbar import ensure_taskbar_shortcut_async, set_app_user_model_id
from local_language_reactor.ui import load_app_icon
from local_language_reactor.ui.main_window import MainWindow
from local_language_reactor.ui.theme import apply_dark_theme


def main(argv: list[str] | None = None) -> int:
    # Must happen before the first window exists so the taskbar uses our identity.
    set_app_user_model_id()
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
    # Keep the Start Menu shortcut (and therefore "Pin to taskbar") in sync with the
    # interpreter/icon we are actually running from.
    ensure_taskbar_shortcut_async()
    # Register as a candidate video handler (right-click menu, "Open with", and the
    # Windows Default Apps list). Windows itself still asks the user to confirm the
    # default via Settings; this never writes the protected UserChoice key.
    ensure_file_associations_async()
    return app.exec()
