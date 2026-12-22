# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The images of a step as a list: click on one to see it in napari."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core.annotation_config import AnnotationConfig
from ..rows import Row

DONE, NAME, CONDITION, LABELS = range(4)


def condition_of(row: Row, config: AnnotationConfig) -> str:
    """What was done to the cells of an image, by the keys the images are spread over."""
    chosen = [k for k in config.split.stratify_by or () if k != "well"]
    keys = chosen or list(row.well_metadata)
    return ", ".join(row.well_metadata[k] for k in keys if k in row.well_metadata)


class ImageList(QTreeWidget):
    """One line per image; a click on a heading sorts, by number of labels for example."""

    chosen = Signal(str)
    """The annotation ID of the image the user wants to see."""

    def __init__(self) -> None:
        super().__init__()
        self.setHeaderLabels(["", "Image", "Condition", "Labels"])
        self.setRootIsDecorated(False)
        self.setUniformRowHeights(True)
        self.setMinimumHeight(120)
        header = self.header()
        for column in (DONE, NAME, LABELS):
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(CONDITION, QHeaderView.ResizeMode.Stretch)
        header.setStretchLastSection(False)
        header.setMinimumSectionSize(20)
        header.setSortIndicator(-1, Qt.SortOrder.AscendingOrder)  # as they are given
        self.setSortingEnabled(True)
        self._items: dict[str, QTreeWidgetItem] = {}
        # Also with the arrow keys, as in a list of files.
        self.currentItemChanged.connect(self._changed)
        self.itemClicked.connect(self._clicked)
        self._quiet = False
        self._told = ""

    def show_rows(
        self,
        rows: Sequence[Row],
        config: AnnotationConfig,
        done: Collection[str] = (),
    ) -> None:
        """Show these images; ``done`` are saved a moment ago, before the table says so."""
        ids = [r.annotation_id for r in rows]
        if ids != list(self._items):
            self._quiet = True
            self.setSortingEnabled(False)  # or they come in upside down
            self.clear()
            self._items = {}
            for row in rows:
                item = QTreeWidgetItem()
                item.setData(DONE, Qt.ItemDataRole.UserRole, row.annotation_id)
                self._items[row.annotation_id] = item
            self.addTopLevelItems(list(self._items.values()))
            self.setSortingEnabled(True)
            self._quiet = False
        conditions = False
        for row in rows:
            item = self._items[row.annotation_id]
            place = row.well or row.image_name
            if row.is_patch or row.timepoint > 0:  # more than one of an image
                place = f"{place} {row.annotation_id.rpartition('_')[2]}"
            condition = condition_of(row, config)
            conditions |= bool(condition)
            excluded = row.excluded
            item.setText(
                DONE, "✓" if row.processed or row.annotation_id in done else ""
            )
            item.setText(NAME, place)
            item.setToolTip(NAME, row.image_name)
            item.setText(CONDITION, "excluded" if excluded else condition)
            if row.n_objects is not None and not excluded:
                self.set_labels(row.annotation_id, row.n_objects)
        self.setColumnHidden(CONDITION, not conditions)
        stretch = CONDITION if conditions else NAME
        mode = QHeaderView.ResizeMode
        self.header().setSectionResizeMode(
            NAME, mode.Stretch if stretch == NAME else mode.ResizeToContents
        )

    def set_labels(self, annotation_id: str, number: int) -> None:
        item = self._items.get(annotation_id)
        if item is not None:  # as a number: 9 comes before 10
            item.setData(LABELS, Qt.ItemDataRole.DisplayRole, number)

    def mark(self, annotation_id: str) -> None:
        """This image is on screen."""
        item = self._items.get(annotation_id)
        self._told = annotation_id
        self._quiet = True
        if item is None:
            self.clearSelection()
        else:
            self.setCurrentItem(item)
            self.scrollToItem(item)
        self._quiet = False

    def _changed(self, item: Any, _: Any = None) -> None:
        if not self._quiet:
            self._tell(item)

    def _clicked(self, item: Any, _: int = 0) -> None:
        self._tell(item)

    def _tell(self, item: Any) -> None:
        if item is None:
            return
        annotation_id = str(item.data(DONE, Qt.ItemDataRole.UserRole))
        if annotation_id != self._told:
            self._told = annotation_id
            self.chosen.emit(annotation_id)
