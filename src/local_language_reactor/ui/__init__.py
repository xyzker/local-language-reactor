"""UI components package."""

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QWidget

from local_language_reactor.config import APP_ICON_PATH


def load_app_icon() -> QIcon:
    """Load the bundled application icon when available."""
    if APP_ICON_PATH.is_file():
        return QIcon(str(APP_ICON_PATH))
    return QIcon()


def enable_mouse_tracking(root: QWidget) -> None:
    """Enable mouse tracking on a widget and all its current child widgets."""
    root.setMouseTracking(True)
    for child in root.findChildren(QWidget):
        child.setMouseTracking(True)
