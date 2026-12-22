# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*Compare models*: several models on the image on screen, each as a layer of its own.

Nothing they find becomes a label before the user takes the labels of one of them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QHBoxLayout, QHeaderView, QTreeWidget, QTreeWidgetItem

from ..processing.scoring import match_objects
from . import look, parts, viewer
from .model_choice import ModelChoice
from .step import Part

if TYPE_CHECKING:
    from .step_label import LabelStep

MODEL, OBJECTS, FOUND = range(3)


class Compare(Part):
    """A list of the models: tick, run, and click on one to see what it found."""

    taken = Signal(str, object, str)
    """Take these labels: the model's title, the labels, and by what they were made."""
    closed = Signal()

    def __init__(self, step: LabelStep, models: list[tuple[str, ModelChoice]]) -> None:
        super().__init__()
        self.step, self.viewer = step, step.viewer
        self._models = dict(models)
        self._found: dict[str, tuple[np.ndarray, str]] = {}
        self._waiting = 0
        self.about = parts.Hint(
            "Each model labels this image in a layer of its own, in its colour. Click "
            "on a model to see what it found, or use the eyes in the layer list to see "
            "more than one."
        )
        self.list = QTreeWidget()
        self.list.setRootIsDecorated(False)
        self.list.setHeaderLabels(["Model", "Objects", "Of yours"])
        self.list.headerItem().setToolTip(FOUND, "Objects you labelled that it found")
        header = self.list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(MODEL, QHeaderView.ResizeMode.Stretch)
        self._colours = {
            title: viewer.found_colour(i) for i, title in enumerate(self._models)
        }
        for title in self._models:
            item = QTreeWidgetItem([title])
            item.setToolTip(MODEL, title)
            item.setIcon(MODEL, look.dot(self._colours[title]))
            item.setCheckState(MODEL, Qt.CheckState.Checked)
            self.list.addTopLevelItem(item)
        self.list.currentItemChanged.connect(lambda *_: self._look())
        self.run = parts.button("Run", self.run_ticked, "right_arrow")
        self.take = parts.button("Use these labels", self._take, "check")
        self.close_button = parts.button("Close", self.closed.emit)
        row = QHBoxLayout()
        for button in (self.run, self.take, self.close_button):
            row.addWidget(button, 1)
        self.add(self.about, self.list, grows=self.list)
        self.column.addLayout(row)
        self.new_image()

    def _items(self) -> list[QTreeWidgetItem]:
        return [self.list.topLevelItem(i) for i in range(self.list.topLevelItemCount())]

    def new_image(self) -> None:
        """Another image is on screen: what was found is not of that one."""
        self._found.clear()
        self._waiting = 0
        for item in self._items():
            for column in (OBJECTS, FOUND):
                item.setText(column, "")
        self._show_buttons()

    def _show_buttons(self) -> None:
        self.run.setEnabled(not self._waiting and self.step.image is not None)
        self.take.setEnabled(self._current() in self._found)
        parts.fill(self.run, not self._found)
        parts.fill(self.take, bool(self._found))

    def _current(self) -> str:
        item = self.list.currentItem()
        return "" if item is None else item.text(MODEL)

    def run_ticked(self) -> None:
        for item in self._items():
            if item.checkState(MODEL) == Qt.CheckState.Checked:
                self._run(item)
        self._show_buttons()

    def _run(self, item: QTreeWidgetItem) -> None:
        title = item.text(MODEL)
        self._waiting += 1
        item.setText(OBJECTS, "waiting")

        def done(result: tuple[np.ndarray, str]) -> None:
            found = self._found[title] = result
            self.viewer.show_found(title, found[0], self._colours[title])
            item.setText(OBJECTS, f"{viewer.count(found[0]):,}")
            mine: Any = self.viewer.labels
            if mine is not None and np.any(mine.data):
                score = match_objects(np.asarray(mine.data), found[0])
                item.setText(FOUND, f"{score.matched:,} of {score.truth:,}")
            if self._current() in ("", title):
                self.list.setCurrentItem(item)
            self._look()
            ended()

        def failed() -> None:
            item.setText(OBJECTS, "failed")
            ended()

        def ended() -> None:
            self._waiting -= 1
            self._show_buttons()

        self.step.find_with(
            self._models[title], done, failed, lambda: self.step.compare is self
        )

    def _look(self) -> None:
        self.viewer.only_found(self._current())
        self._show_buttons()

    def _take(self) -> None:
        title = self._current()
        self.taken.emit(title, *self._found[title])
