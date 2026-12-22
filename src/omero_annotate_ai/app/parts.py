# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Small widgets that several pages use; labels are in :mod:`.labels`."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLayout,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QWidget,
)

from .labels import plain, wrapped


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


def bar(role: str, *margins: int) -> tuple[QFrame, QHBoxLayout]:
    """The bar at the top (``bar-top``) or bottom of a page, and where its parts go."""
    frame = QFrame()
    frame.setProperty("role", role)
    layout = QHBoxLayout(frame)
    layout.setContentsMargins(*margins)
    return frame, layout


def heading(text: str) -> QHBoxLayout:
    """A heading, with room for a choice beside it."""
    layout = QHBoxLayout()
    layout.setSpacing(12)
    layout.addWidget(plain(text, "strong"))
    return layout


def scrolling(widget: QWidget, *, sideways: bool = True) -> QScrollArea:
    """``widget``, scrolled where the window is too small for it."""
    area = QScrollArea()
    area.setWidgetResizable(True)
    area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    if not sideways:
        area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    area.setWidget(widget)
    return area


def clear(layout: QLayout) -> None:
    """Remove the widgets in ``layout``."""
    while (item := layout.takeAt(0)) is not None:
        if (widget := item.widget()) is not None:
            widget.hide()  # at once; it is deleted when Qt gets to it
            widget.deleteLater()


class Note(QLabel):
    """A sentence that takes no room when there is nothing to say."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setMinimumWidth(1)  # a long name in it does not widen the window
        self.hide()

    def say(self, text: str, *, muted: bool = True) -> None:
        self.setProperty("role", "muted" if muted else "")
        _restyle(self)
        self.setText(text)
        self.setVisible(bool(text))


class Table(QFrame):
    """Rows of labels in a panel; a note can span the row below."""

    def __init__(self, stretch: Sequence[int]) -> None:
        super().__init__()
        self.setProperty("role", "float")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(16, 12, 16, 12)
        self.grid.setHorizontalSpacing(24)
        self.grid.setVerticalSpacing(10)
        self.used = 0  # the grid's own rowCount never shrinks
        for column, share in enumerate(stretch):
            self.grid.setColumnStretch(column, share)

    def clear(self) -> None:
        clear(self.grid)
        self.used = 0

    def add(self, *cells: QWidget) -> None:
        for column, cell in enumerate(cells):
            self.grid.addWidget(cell, self.used, column)
        self.used += 1

    def add_note(self, text: str, button: QPushButton | None) -> None:
        self.grid.addWidget(wrapped(text, "muted"), self.used, 0, 1, 4)
        if button is not None:
            self.grid.addWidget(button, self.used, 4, Qt.AlignmentFlag.AlignRight)
        self.used += 1
