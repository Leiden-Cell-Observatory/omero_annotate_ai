# pyright: reportGeneralTypeIssues=false
# (conda's PyQt6 ships no type stubs, so Qt classes are unknown to pyright.)
"""What the panel (:mod:`.panel`) asks of the step it shows."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtWidgets import QVBoxLayout, QWidget

from ..rows import Row
from .viewer import read_labels, read_pixels

if TYPE_CHECKING:
    from .panel import Panel

Others = Mapping[str, tuple[np.ndarray, str]]


class Part(QWidget):
    """Widgets below each other."""

    def __init__(self) -> None:
        super().__init__()
        self.column = QVBoxLayout(self)
        self.column.setContentsMargins(0, 0, 0, 0)
        self.column.setSpacing(8)

    def add(self, *widgets: QWidget, grows: QWidget | None = None) -> None:
        """Put the widgets below each other, from the top; ``grows`` takes the room that
        is left, while it is shown."""
        for widget in widgets:
            self.column.addWidget(widget, 100 if widget is grows else 0)
        self.column.addStretch(1)


class Step(Part):
    """What is under the name of a step while it is open. The defaults are for a step
    to which it does not matter."""

    first = ""
    """The annotation ID of the image to show first, in a step with a list of them."""
    job: Any = None
    """The background work this step shows itself: the panel's line about it is hidden."""

    def __init__(self, panel: Panel) -> None:
        super().__init__()
        self.panel, self.viewer = panel, panel.viewer
        self.closed = False
        self._looked = ""

    def look_at(
        self,
        ts: Any,
        row: Row,
        others: Callable[[np.ndarray | None], Others] | None = None,
    ) -> None:
        """Show an image of ``ts`` with its saved labels, to look at; or with
        what ``others`` makes of them, for :meth:`.viewer.Viewer.show`."""
        self._looked = row.annotation_id

        def read() -> tuple[np.ndarray, np.ndarray | None, Others]:
            labels = read_labels(ts, row)
            pixels = read_pixels(ts, row)
            return (
                (pixels, labels, {})
                if others is None
                else (pixels, None, others(labels))
            )

        def show(found: tuple[np.ndarray, np.ndarray | None, Others]) -> None:
            if not self.closed and self._looked == row.annotation_id:
                pixels, labels, more = found
                self.viewer.show(pixels, labels, others=more)

        self.panel.run_io(read, show, "open the image")

    def refresh(self) -> None:
        """Read what it shows; called once it is on screen."""

    def busy_reason(self) -> str:
        """What closing the window stops, in a sentence; empty for nothing."""
        return ""

    def may_leave(self, closing: bool = False) -> bool:
        """The user wants to go elsewhere, or closes the window (``closing``): ask what
        is needed first. False to stay."""
        return True

    def connection_changed(self) -> None:
        """Another user or another OMERO group was chosen."""

    def close_step(self) -> None:
        """The step goes away: stop what it does, and take no more answers."""
        self.closed = True
