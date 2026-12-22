# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 4, Run on all images: the trained model labels the whole dataset or plate.

What a run does is in :mod:`.run_model`, when it does it in :mod:`.run_job`. It goes on
while the user works in another step.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Signal

from ..rows import Row, checked_by_person, natural
from ..trainingset import needs_omero
from ..words import are, count
from . import envs, parts
from .image_list import ImageList
from .labels import wrapped
from .models_dialog import show_models
from .run_job import RunJob, run_of
from .run_model import Found, Plan, Run, fetch_model, find, forget_plan, make_plan
from .step import Step

if TYPE_CHECKING:
    from .panel import Panel


class RunStep(Step):
    told = Signal(int, int)
    """Bytes of the model downloaded, of how many; from the IO worker."""

    def __init__(self, panel: Panel, *, go_on: bool = False) -> None:
        super().__init__(panel)
        self.ts = panel.ts
        self.plan: Plan | None = None
        self._found: Found | None = None
        self._go_on = go_on
        self._starting = False
        self._chosen = ""
        self.about = wrapped("Reading the training set")
        self.note = wrapped()
        self.start = parts.button("Run on all images", self.start_run)
        self.install = parts.button("Add Cellpose 4", self._add_model)
        self.bar = parts.progress_bar()
        self.how_far = wrapped(role="muted")
        self.stop = parts.button("Stop", self.stop_run)
        self.list = ImageList()
        self.list.chosen.connect(self._look)
        self.correct = parts.button("Correct this image", self._correct)
        self.export = parts.button("Go on: export", lambda: panel.go_to("export"))
        widgets = (
            self.note,
            self.install,
            self.start,
            self.bar,
            self.how_far,
            self.stop,
            self.list,
            self.correct,
            self.export,
        )
        self.add(self.about, *widgets, grows=self.list)
        for widget in widgets:
            widget.hide()
        self.told.connect(self._show_download)
        self._bind()

    def _bind(self) -> None:
        """Follow a run of this training set that goes on already."""
        job = run_of(self.panel, self.ts)
        if job is None:
            return
        self.job = job
        job.changed.connect(self._show)
        job.ended.connect(self._ended)

    # --- what there is ------------------------------------------------------------------

    def refresh(self) -> None:
        """Find the newest model and what it has labelled already."""
        if self.job is not None:
            self.panel.all_images = self.job.target
            self._show()
            return

        def read() -> tuple[Found, Plan | None]:
            found = find(self.ts)
            if not found.models:
                return found, None
            return found, make_plan(self.ts, found, found.models[0])

        def done(result: tuple[Found, Plan | None]) -> None:
            if self.closed:
                return
            self._found, self.plan = result
            plan = self.plan
            self.panel.all_images = plan.target if plan and not plan.planned else None
            self._show()
            first = self.list.topLevelItem(0)
            if self.first:
                self.list.mark(self.first)
                self._look(self.first)
                self.first = ""
            elif first is not None and not self._chosen:
                self.list.setCurrentItem(first)
            if self._go_on and plan is not None and plan.left:
                self._go_on = False
                self.start_run()

        def failed(_: BaseException) -> None:
            if not self.closed:
                self.about.setText("The model of this training set cannot run here.")

        self.panel.run_io(read, done, "read the models", failed)

    @property
    def target(self) -> Any:
        """The training set the labels of the model are in; None before there is one."""
        if self.job is not None:
            return self.job.target
        return self.plan.target if self.plan and not self.plan.planned else None

    def _show(self) -> None:
        job, plan, target = self.job, self.plan, self.target
        running, found = job is not None, self._found
        for widget in (self.bar, self.how_far, self.stop):
            widget.setVisible(running or (self._starting and widget is not self.stop))
        rows = target.units() if target is not None else []
        rows = sorted(rows, key=lambda r: natural(r.well or r.image_name))
        done = sum(r.processed for r in rows)
        self.list.setVisible(bool(rows))
        if rows:
            assert target is not None
            by_person = checked_by_person(target.config, ())
            seen = [r.annotation_id for r in rows if r.processed and by_person(r)]
            self.list.show_rows(rows, target.config, seen)
            self.list.mark(self._chosen)
        self.correct.setVisible(bool(rows) and self.ts.may_write and not running)
        self.correct.setEnabled(self._row(self._chosen) is not None)
        self.export.setVisible(bool(done) and not running)
        self.start.hide()
        self.install.hide()
        self.note.hide()
        if job is not None:
            self._show_running(job)
        elif plan is not None:
            self._show_plan(plan, rows, done)
        elif found is not None:
            self.about.setText(
                "There is no model yet. Train one first, in step 3."
                if self.ts.may_write
                else "There is no model with this training set."
            )

    def _show_running(self, job: RunJob) -> None:
        self.about.setText(f"The model is labelling {count(job.total, 'image')}.")
        self.bar.setMaximum(max(job.total, 1))
        self.bar.setValue(job.done)
        words = [f"{job.done:,} of {job.total:,}", job.waiting or job.left_words()]
        if job.stopping:
            words = ["Stopping after the image the model is working on"]
        self.how_far.setText(
            ". ".join(w for w in words if w) + ". You can go on working meanwhile."
        )
        self.stop.setEnabled(not job.stopping)

    def _show_plan(self, plan: Plan, rows: Sequence[Row], done: int) -> None:
        left = plan.left
        total = len(plan.target.units())
        if not left:
            text = (
                f"All {count(total, 'image')} are labelled. Click on one to see it. "
                "✓: labelled or corrected by a person."
            )
        elif done:
            text = f"{done:,} of {count(total, 'image')} are labelled."
        else:
            hand = len(plan.cover.by_hand)
            text = f"The model labels {count(left - hand, 'image')}."
            if hand:
                text += f" The {hand:,} you labelled stay as they are."
        self.about.setText(text)
        said = [plan.verdict if not plan.usable else "", plan.old if left else ""]
        if rows and (empty := sum(r.n_objects == 0 and not r.excluded for r in rows)):
            said.append(
                f"{are(empty, 'image')} without any label: click on Labels to see "
                "them first."
            )
        family = plan.settings["family"]
        missing = envs.prefix(family) is None
        if left and missing:
            said.append(f"{envs.NAMES[family]} is not on this computer yet.")
        if not self.ts.may_write:
            said.append("You can look at these labels, but not add any.")
        self.note.setText("\n\n".join(s for s in said if s))
        self.note.setVisible(bool(self.note.text()))
        may = bool(left) and self.ts.may_write
        self.install.setText(f"Add {envs.NAMES[family]}")
        self.install.setVisible(may and missing)
        self.start.setVisible(may and not missing)
        self.start.setEnabled(plan.usable and not self._starting)
        self.start.setText(f"Go on with {left:,}" if done else "Run on all images")
        parts.fill(self.start, may)
        parts.fill(self.export, not may)

    def _add_model(self) -> None:
        dialog = show_models(self.panel)
        dialog.finished.connect(lambda _: None if self.closed else self._show())

    # --- running ---------------------------------------------------------------------------

    def start_run(self) -> None:
        plan, found = self.plan, self._found
        if plan is None or plan.info is None or found is None or self._starting:
            return
        if self.panel.busy_with_job():
            return
        info, self._starting = plan.info, True
        self._show()
        self.how_far.setText("Getting the model")

        def there(path: Path) -> None:
            self._starting = False
            if self.closed:
                return
            run = Run(plan.target, found.source, plan.settings, path, self.panel.models)
            job = RunJob(self.panel, run)
            self.panel.start_job(job)
            self._bind()
            self.panel._show_job()  # noqa: SLF001 - this step shows it now
            self._show()

        def failed(_: BaseException) -> None:
            self._starting = False
            if not self.closed:
                self._show()

        self.panel.run_io(
            lambda: fetch_model(self.ts, info, self.told.emit),
            there,
            "get the model",
            failed,
        )

    def _show_download(self, done: int, size: int) -> None:
        self.bar.setMaximum(max(size // 1024, 1))
        self.bar.setValue(done // 1024)

    def stop_run(self) -> None:
        if self.job is not None:
            self.job.stop()

    def _ended(self) -> None:
        job, self.job = self.job, None
        if job is not None and not self.closed:
            failures = len(job.run.failed)
            if job.trouble:
                self.panel.say(job.trouble)
            elif failures:
                self.panel.say(
                    f"{are(failures, 'image')} not labelled, because of an error. Run "
                    "again to try once more.",
                    "\n".join(f"{k}: {v}" for k, v in job.run.failed.items()),
                )
            self.panel.alert()
            self.refresh()

    # --- looking and correcting ----------------------------------------------------------------

    def _row(self, annotation_id: str) -> Row | None:
        target = self.target
        rows = target.units() if target is not None else []
        found = (r for r in rows if r.annotation_id == annotation_id)
        return next((r for r in found if r.processed), None)

    def _look(self, annotation_id: str) -> None:
        self._chosen = annotation_id
        row = self._row(annotation_id)
        self.correct.setEnabled(row is not None)
        if row is None:
            self.viewer.clear()
        else:
            self.look_at(self.target, row)

    def _correct(self) -> None:
        if self._row(self._chosen) is not None:
            self.panel.label([self._chosen], of=self.target, back="run", check=True)

    # --- what the panel asks ---------------------------------------------------------------------

    def connection_changed(self) -> None:
        if needs_omero(self.ts.config):
            self.panel.go_home()

    def close_step(self) -> None:
        super().close_step()
        if self.job is not None:
            self.job.changed.disconnect(self._show)
            self.job.ended.disconnect(self._ended)
        elif self.plan is not None and not self._starting:
            plan = self.plan
            if plan.planned:
                self.panel.io.run(
                    lambda: forget_plan(plan.target), lambda _: None, lambda _: None
                )
