# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Who drew, changed and checked the image on screen, and the way back to outlines it
had before, or that were accepted on this computer and never saved."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from functools import partial

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QFrame, QGridLayout, QPushButton, QWidget

from ..history import Event, in_words
from . import parts
from .labels import wrapped

MOST = 5
"""So many earlier outlines are offered, the newest."""


def earlier(events: Sequence[Event]) -> list[Event]:
    """Of a unit's events, oldest first, those that made outlines it no longer has; the
    newest first."""
    made: dict[str, Event] = {}
    for event in events:
        made.setdefault(event.mask, event)
    now = events[-1].mask if events else ""
    return [e for e in reversed(made.values()) if e.mask not in ("", now)]


class HistoryPanel(QFrame):
    """Opens over the page; a click outside or Esc closes it."""

    chosen = Signal(object)
    """The :class:`Event` whose outlines are wanted back."""

    def __init__(
        self,
        events: Sequence[Event],
        unsaved: Sequence[Event],
        names: Mapping[str, str],
        parent: QWidget,
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setProperty("role", "float")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        grid = QGridLayout(self)
        grid.setContentsMargins(16, 14, 16, 14)
        grid.setHorizontalSpacing(20)
        grid.setColumnStretch(0, 1)
        self.text = wrapped(
            in_words(events, names) or "Nobody outlined this image yet."
        )
        self.text.setFixedWidth(420)
        grid.addWidget(self.text, 0, 0, 1, 2)
        self.buttons: list[QPushButton] = []
        offered = [*reversed(unsaved), *earlier(events)][:MOST]
        for row, event in enumerate(offered, start=1):
            button = parts.link("Go back to these", partial(self._choose, event))
            grid.addWidget(wrapped(in_words([event], names), "muted"), row, 0)
            grid.addWidget(button, row, 1)
            self.buttons.append(button)

    def _choose(self, event: Event) -> None:
        self.close()
        self.chosen.emit(event)
