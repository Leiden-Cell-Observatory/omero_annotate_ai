# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Labels for text somebody else wrote: names of sets, conditions and people."""

from __future__ import annotations

import html
from typing import Any

from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QPainter
from qtpy.QtWidgets import QLabel

MAX_WIDTH = 420
"""A longer name asks for no more room than this; it gets more if there is some."""


class NameLabel(QLabel):
    """A name on one line, exactly as typed: never read as HTML, and cut with "…"
    (the whole name in the tooltip) where it does not fit."""

    def __init__(self, text: str, role: str = "strong") -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setProperty("role", role)
        self.setText(text)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        hint = super().sizeHint()
        return QSize(min(hint.width(), MAX_WIDTH), hint.height())

    def minimumSizeHint(self) -> QSize:  # noqa: N802
        return QSize(
            min(self.sizeHint().width(), 48), super().minimumSizeHint().height()
        )

    def _shown(self) -> str:
        room = self.contentsRect().width()
        mode = Qt.TextElideMode.ElideRight
        return self.fontMetrics().elidedText(self.text(), mode, room)

    def resizeEvent(self, event: Any) -> None:  # noqa: N802
        super().resizeEvent(event)
        whole = self._shown() == self.text()
        self.setToolTip("" if whole else tip(self.text()))

    def paintEvent(self, _: Any) -> None:  # noqa: N802
        with QPainter(self) as painter:
            self.style().drawItemText(
                painter,
                self.contentsRect(),
                int(self.alignment()),
                self.palette(),
                self.isEnabled(),
                self._shown(),
                self.foregroundRole(),
            )


def tip(text: str) -> str:
    """``text`` for a tooltip: a name in it is not read as HTML, and it is wrapped."""
    return "<p>" + html.escape(text).replace("\n", "<br>") + "</p>"


def plain(text: str = "", role: str = "") -> QLabel:
    """A line that may hold such a name: not read as HTML."""
    label = QLabel()
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setText(text)
    label.setProperty("role", role)
    return label


def wrapped(text: str = "", role: str = "") -> QLabel:
    """A sentence that may hold such a name; one without a space in it does not widen
    the window."""
    label = plain(text, role)
    label.setWordWrap(True)
    label.setMinimumWidth(1)
    return label


def on_button(text: str, most: int = 60) -> str:
    """``text`` for a button or menu: at most ``most`` characters, and with "&"
    doubled, as a single one would underline the next letter."""
    if len(text) > most:
        text = text[: most - 1] + "…"
    return text.replace("&", "&&")
