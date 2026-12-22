# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 5, Export: the labels for CellProfiler, or as a copy to share with others."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from ..trainingset import needs_omero
from ..words import count
from . import parts
from .labels import wrapped
from .publish import PublishDialog
from .run_job import run_of
from .run_model import find, forget_plan, make_plan
from .save_cellprofiler import save_for_cellprofiler
from .step import Step

if TYPE_CHECKING:
    from .panel import Panel


class ExportStep(Step):
    def __init__(self, panel: Panel) -> None:
        super().__init__(panel)
        self.ts = panel.ts
        self.about = wrapped("Looking for labels")
        self.cellprofiler = parts.button(
            "Save for CellProfiler",
            lambda: save_for_cellprofiler(panel, panel.all_images or self.ts),
        )
        parts.fill(self.cellprofiler, True)
        self.cellprofiler_words = wrapped(
            "A folder with the images, their labels and a table. In CellProfiler, open "
            "the table with the module LoadData.",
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
            self.cellprofiler,
            self.cellprofiler_words,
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
            if not found.models:
                return None
            plan = make_plan(self.ts, found, found.models[0])
            if plan.planned:
                forget_plan(plan.target)
                return None
            return plan.target

        self.panel.run_io(
            read, self._show, "look for labels", lambda _: self._show(None)
        )

    def _show(self, all_images: Any) -> None:
        if self.closed:
            return
        if all_images is not None:
            self.panel.all_images = all_images
        ts = self.panel.all_images or self.ts
        labelled = sum(r.processed and not r.excluded for r in ts.units())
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
        self._enable(bool(labelled))

    def _enable(self, on: bool) -> None:
        self.cellprofiler.setEnabled(on)
        self.share.setEnabled(on)

    def _share(self) -> None:
        PublishDialog(self.panel, self.ts).open()

    def connection_changed(self) -> None:
        if needs_omero(self.ts.config):
            self.panel.go_home()
