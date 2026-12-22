# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Small widgets that several pages use; labels are in :mod:`.labels`."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import look
from .labels import plain, wrapped


def button(text: str, do: Callable[[], Any], icon: str = "") -> QPushButton:
    """A button; ``icon``: the name of one of napari's icons."""
    made = QPushButton(text)
    made.clicked.connect(lambda _=False: do())
    if icon:
        look.set_icon(made, icon)
    return made


def choice() -> QComboBox:
    """A list to choose from that is as wide as the panel lets it be, not as its
    longest choice; opened, every choice can be read whole."""
    box = QComboBox()
    box.setSizeAdjustPolicy(
        QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    )
    box.setMinimumContentsLength(6)
    wide = box.view()
    assert wide is not None
    wide.setTextElideMode(Qt.TextElideMode.ElideNone)
    wide.setSizeAdjustPolicy(wide.SizeAdjustPolicy.AdjustToContents)
    return box


def tool(text: str, icon: str, do: Callable[[], Any]) -> QToolButton:
    """One of several tools of which one is chosen: an icon with its name below."""
    made = QToolButton()
    made.setText(text)
    made.setProperty("role", "tool")
    made.setCheckable(True)
    made.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
    made.clicked.connect(lambda _=False: do())
    made.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
    look.set_icon(made, icon, "tool")
    return made


class Hint(QFrame):
    """What to do here, in the colour of the step; and the keys that help, if any."""

    def __init__(self, text: str = "") -> None:
        super().__init__()
        self.setProperty("role", "hint")
        self._text = wrapped(text)
        self._keys = QGridLayout()
        self._keys.setContentsMargins(0, 0, 0, 0)
        self._keys.setHorizontalSpacing(6)
        self._keys.setVerticalSpacing(3)
        self._keys.setColumnStretch(1, 1)
        self._keys.setColumnStretch(3, 1)
        column = QVBoxLayout(self)
        column.setContentsMargins(9, 6, 6, 6)
        column.setSpacing(5)
        column.addWidget(self._text)
        column.addLayout(self._keys)

    def text(self) -> str:
        return self._text.text()

    def setText(self, text: str) -> None:  # noqa: N802 - as a label
        """An empty one is not shown; one that was hidden with words in it stays so."""
        was_empty = not self._text.text()
        self._text.setText(text)
        if not text or was_empty:
            self.setVisible(bool(text))

    def set_keys(self, keys: tuple[tuple[str, str], ...]) -> None:
        """Show keys with what each does, two beside each other: ``("Shift+click",
        "add")``."""
        while (item := self._keys.takeAt(0)) is not None:
            if (widget := item.widget()) is not None:
                widget.deleteLater()
        for i, (key, does) in enumerate(keys):
            cap = plain(key, "key")
            cap.setAlignment(Qt.AlignmentFlag.AlignCenter)
            self._keys.addWidget(cap, i // 2, 2 * (i % 2))
            self._keys.addWidget(plain(does, "key-does"), i // 2, 2 * (i % 2) + 1)


def chips(*words: tuple[str, str]) -> QWidget:
    """A few words, each on a coloured ground: ``("Found", "good")``, with "warn" and
    "bad" as the other kinds."""
    made = QWidget()
    row = QHBoxLayout(made)
    row.setContentsMargins(0, 0, 0, 0)
    row.setSpacing(6)
    for text, kind in words:
        chip = plain(text, "chip")
        chip.setProperty("kind", kind)
        row.addWidget(chip)
    row.addStretch(1)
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
    look.paint(button)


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
