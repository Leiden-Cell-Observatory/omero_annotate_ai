# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 5, Export: labels and measurements, or a copy to share with others."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

from ..core.annotation_config import AnnotationConfig
from ..rows import Row, natural
from ..trainingset import needs_omero
from ..words import count
from . import parts
from .image_list import condition_of
from .labels import tip, wrapped
from .publish import PublishDialog
from .run_job import run_of
from .run_model import find, forget_plan, make_plan
from .save_results import save_results
from .step import Step

if TYPE_CHECKING:
    from .panel import Panel


_RIGHT = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
MOST_LINES = 8
"""Conditions in the table before it scrolls."""


def per_condition(
    rows: Iterable[Row], config: AnnotationConfig
) -> list[tuple[str, int, int | None]]:
    """The conditions with their number of labelled images and of objects in them; None
    when not all are counted, as for images a colleague labelled."""
    counts: dict[str, list[int | None]] = {}
    for row in rows:
        if row.processed and not row.excluded:
            counts.setdefault(condition_of(row, config), []).append(row.n_objects)
    return [
        (name, len(found), None if None in found else sum(n or 0 for n in found))
        for name, found in sorted(counts.items(), key=lambda item: natural(item[0]))
    ]


class ExportStep(Step):
    def __init__(self, panel: Panel) -> None:
        super().__init__(panel)
        self.ts = panel.ts
        self.about = parts.Hint("Looking for labels")
        self.table = QTreeWidget()
        self.table.setHeaderLabels(["Condition", "Images", "Objects", "Per image"])
        self.table.setRootIsDecorated(False)
        self.table.setSelectionMode(QTreeWidget.SelectionMode.NoSelection)
        self.table.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        header = self.table.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for column in range(1, 4):
            self.table.headerItem().setTextAlignment(column, _RIGHT)
        self.table.hide()
        self.not_counted = wrapped(
            "– is not counted yet. Saving counts all objects.", "muted"
        )
        self.not_counted.hide()
        self.save = parts.button("Save labels and measurements", self._save)
        parts.fill(self.save, True)
        self.save_words = wrapped(
            "Label images, and tables with the area and intensity of every object.",
            "muted",
        )
        self.share = parts.button("Make a copy to share", self._share)
        self.share_words = wrapped(
            "The images and labels of the training set in one folder, with a description "
            "that archives such as Zenodo and the BioImage Archive can read.",
            "muted",
        )
        self.add(
            self.about,
            self.table,
            self.not_counted,
            self.save,
            self.save_words,
            self.share,
            self.share_words,
        )
        self._enable(False)

    def refresh(self) -> None:
        run = run_of(self.panel, self.ts)
        if run is not None:
            self.panel.all_images = run.target
        if self.panel.all_images is not None:
            self._show(None)
            return

        def read() -> Any:
            found = find(self.ts)
            for model in found.models:  # the newest that labelled them
                plan = make_plan(self.ts, found, model)
                if not plan.planned:
                    return plan.target
                forget_plan(plan.target)
            return None

        self.panel.run_io(
            read, self._show, "look for labels", lambda _: self._show(None)
        )

    def _show(self, all_images: Any) -> None:
        if self.closed:
            return
        if all_images is not None:
            self.panel.all_images = all_images
        ts = self.panel.all_images or self.ts
        found = per_condition(ts.units(), ts.config)
        labelled = sum(images for _, images, _ in found)
        whose = (
            "all images, labelled by the model and by you"
            if ts is not self.ts
            else "the images you labelled. Run the model first to have them all"
        )
        self.about.setText(
            f"{count(labelled, 'image')} with labels: {whose}."
            if labelled
            else "There are no labels yet."
        )
        self._fill(found)
        self._enable(bool(labelled))

    def _fill(self, found: list[tuple[str, int, int | None]]) -> None:
        self.table.clear()
        for name, images, objects in found:
            name = name or ("Other images" if len(found) > 1 else "Labelled images")
            numbers = ("–", "–")
            if objects is not None:
                numbers = (f"{objects:,}", f"{objects / images:,.1f}")
            item = QTreeWidgetItem([name, f"{images:,}", *numbers])
            item.setToolTip(0, tip(name))
            for column in range(1, 4):
                item.setTextAlignment(column, _RIGHT)
            self.table.addTopLevelItem(item)
        lines = min(len(found), MOST_LINES) * self.table.sizeHintForRow(0)
        frame = 2 * self.table.frameWidth()
        self.table.setFixedHeight(
            self.table.header().sizeHint().height() + lines + frame
        )
        self.table.setVisible(bool(found))
        self.not_counted.setVisible(any(objects is None for *_, objects in found))

    def _enable(self, on: bool) -> None:
        self.save.setEnabled(on)
        self.share.setEnabled(on)

    def _save(self) -> None:
        save_results(self.panel, self.panel.all_images or self.ts)
        if self.panel.job is not None:  # it counts what is not counted yet
            self.panel.job.ended.connect(lambda: self._show(None))

    def _share(self) -> None:
        PublishDialog(self.panel, self.ts).open()

    def connection_changed(self) -> None:
        if needs_omero(self.ts.config):
            self.panel.go_home()
