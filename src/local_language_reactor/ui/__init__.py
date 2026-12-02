"""UI components package."""

from PySide6.QtWidgets import QWidget


def enable_mouse_tracking(root: QWidget) -> None:
    """Enable mouse tracking on a widget and all its current child widgets."""
    root.setMouseTracking(True)
    for child in root.findChildren(QWidget):
        child.setMouseTracking(True)
