# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Small widgets that several pages use; labels are in :mod:`.labels`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QProgressBar,
    QPushButton,
    QScrollArea,
    QWidget,
)


def button(text: str, do: Callable[[], Any]) -> QPushButton:
    made = QPushButton(text)
    made.clicked.connect(lambda _=False: do())
    return made


def link(text: str, do: Callable[[], Any]) -> QPushButton:
    """A button that looks like a link, for what is not the work of the page."""
    made = button(text, do)
    made.setProperty("role", "link")
    return made


def _restyle(widget: QWidget) -> None:
    """Qt reads the properties of the theme only when polishing."""
    widget.style().unpolish(widget)
    widget.style().polish(widget)


def fill(button: QPushButton, on: bool) -> None:
    """Make it the filled button of the page, or a plain one again."""
    button.setProperty("primary", "true" if on else "false")
    _restyle(button)


def progress_bar(width: int = 0) -> QProgressBar:
    """A thin line without text, as wide as there is room or ``width``."""
    line = QProgressBar()
    line.setTextVisible(False)
    line.setFixedHeight(6)
    if width:
        line.setFixedWidth(width)
    return line


def scrolling(widget: QWidget, *, sideways: bool = True) -> QScrollArea:
    """``widget``, scrolled where the window is too small for it."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if not sideways:
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area
