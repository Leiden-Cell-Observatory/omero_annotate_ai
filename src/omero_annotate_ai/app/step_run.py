# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 4, Run on all images: the trained model labels the whole dataset or plate.

All images are in a list from the start. The model can be tried on the one shown, which
keeps nothing; a run labels them all, and goes on while the user works in another step.
What a run does is in :mod:`.run_model`, when it does it in :mod:`.run_job`.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QCheckBox, QComboBox

from ..processing.model_record import ModelInfo
from ..rows import Row, checked_by_person, natural
from ..trainingset import needs_omero
from ..words import are, count
from . import envs, parts, training
from .image_list import ImageList
from .labels import tip, wrapped
from .models import ModelError
from .models_dialog import show_models
from .run_job import RunJob, run_of
from .run_model import (
    Cover,
    Found,
    Item,
    Plan,
    Run,
    fetch_model,
    find,
    forget_plan,
    make_plan,
    outline,
    read_for,
)
from .step import Step

if TYPE_CHECKING:
    from .panel import Panel

EVERY = 1.0
"""Seconds that an image the run finished stays on screen, at least."""
TRY = "Try on this image"


def in_short(info: ModelInfo) -> str:
    """A model in the list: "Drug screen 2, finds 93 of 100"."""
    if not info.score["images"]:
        return f"{info.name}, not tested"
    return f"{info.name}, finds {info.score['matched']:,} of {info.score['truth']:,}"


class RunStep(Step):
    told = Signal(int, int)
    """Bytes of the model downloaded, of how many; from the IO worker."""

    def __init__(self, panel: Panel, *, go_on: bool = False) -> None:
        super().__init__(panel)
        self.ts = panel.ts
        self.plan: Plan | None = None
        self._found: Found | None = None
        self._go_on = go_on
        self._getting = False  # the model's file
        self._digest = ""  # of the model that is chosen
        self._chosen = ""  # the image that is shown
        self._rows: dict[str, Row] = {}
        self._newest: Item | None = None  # what the run made last, if it is shown
        self._shown_at = 0.0
        self.about = parts.Hint("Reading the training set")
        self.models = QComboBox()
        self.models.setAccessibleName("Model")
        self.models.setSizeAdjustPolicy(
            QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
        )
        self.models.activated.connect(self._other_model)
        self.note = wrapped()
        self.start = parts.button("Run on all images", self.start_run, "right_arrow")
        self.install = parts.button("Add Cellpose 4", self._add_model)
        self.bar = parts.progress_bar()
        self.how_far = wrapped(role="muted")
        self.follow = QCheckBox("Show each image when it is done")
        self.follow.setChecked(True)
        self.follow.toggled.connect(self._follow)
        self.stop = parts.button("Stop", self.stop_run, "square")
        self.stop.setProperty("role", "stop")
        self.list = ImageList()
        self.list.chosen.connect(self._picked)
        self.trial = parts.button(TRY, self.try_it)
        self.tried = wrapped()
        self.correct = parts.button("Correct this image", self._correct)
        self.export = parts.button("Go on: export", lambda: panel.go_to("export"))
        widgets = (
            self.models,
            self.note,
            self.install,
            self.start,
            self.bar,
            self.how_far,
            self.stop,
            self.follow,
            self.list,
            self.tried,
            self.trial,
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
        self.job, self._digest = job, job.run.settings["digest"]
        job.changed.connect(self._show)
        job.ended.connect(self._ended)

    # --- what there is ------------------------------------------------------------------

    def refresh(self) -> None:
        """Find the models, and what the chosen one has labelled already."""
        if self.job is not None:
            self.panel.all_images = self.job.target
            self._show()
            if not self._chosen:
                self._show_image()
            return

        def done(found: Found) -> None:
            if self.closed:
                return
            self._found = found
            self.models.clear()
            for i, info in enumerate(found.models):
                self.models.addItem(in_short(info))
                words = training.sentence(info)
                self.models.setItemData(i, tip(words), Qt.ItemDataRole.ToolTipRole)
            if found.models:
                self._use(self._model_first(found.models))
            else:
                self._show()

        self.panel.run_io(lambda: find(self.ts), done, "read the models", self._cannot)

    def _model_first(self, models: list[ModelInfo]) -> ModelInfo:
        """The model of the labels the user worked with last, unless there is a newer
        one since; else the newest."""
        kept = self.panel.all_images
        digest = self._digest
        if not digest and kept is not None:
            newest = datetime.fromisoformat(models[0].created).astimezone()
            made = kept.config.created.astimezone()
            if self.first or self._go_on or made > newest:
                digest = kept.config.own_extension()["run"]["digest"]
        return next((m for m in models if m.digest == digest), models[0])

    def _use(self, info: ModelInfo) -> None:
        """See what ``info`` has labelled already, and what a run with it would do."""
        found = self._found
        assert found is not None
        if self._digest != info.digest:  # nothing of another model stays on screen
            self.list.show_rows((), self.ts.config, ())
        self._digest = info.digest
        self.models.setCurrentIndex(found.models.index(info))
        for widget in (self.models, self.start, self.trial):
            widget.setEnabled(False)

        def done(plan: Plan) -> None:
            self._forget()
            self.plan = plan
            if self.closed:
                self._forget()
                return
            self.panel.all_images = None if plan.planned else plan.target
            self._show()
            self._show_image()
            if self._go_on and plan.left:
                self.start_run()
            self._go_on = False

        self.panel.run_io(
            lambda: make_plan(self.ts, found, info),
            done,
            "read the model",
            self._cannot,
        )

    def _other_model(self, index: int) -> None:
        if self._found is not None:
            info = self._found.models[index]
            if info.digest != self._digest:
                self._use(info)

    def _cannot(self, error: BaseException) -> None:
        if not self.closed:
            self._forget()
            self._show()
            self._show_image()
            self.about.setText(
                "This model cannot run on these images."
                if isinstance(error, ModelError)
                else "The models could not be read. Open this step again to try again."
            )

    def _forget(self) -> None:
        """Remove what planning a run left on disk, if nothing came of it."""
        plan, self.plan = self.plan, None
        if plan is not None and plan.planned:
            self.panel.io.run(
                lambda: forget_plan(plan.target), lambda _: None, lambda _: None
            )

    @property
    def target(self) -> Any:
        """The training set the labels of the model are in, or will be; None before it
        is known."""
        if self.job is not None:
            return self.job.target
        return self.plan.target if self.plan is not None else None

    @property
    def _cover(self) -> Cover:
        if self.job is not None:
            return self.job.run.cover
        return self.plan.cover if self.plan is not None else Cover()

    # --- what is on screen ---------------------------------------------------------------

    def _show(self) -> None:
        job, plan, target, found = self.job, self.plan, self.target, self._found
        running = job is not None
        for widget in (self.bar, self.how_far):
            widget.setVisible(running or self._getting)
        self.stop.setVisible(running)
        self.follow.setVisible(running)
        rows = target.units() if target is not None else ()
        self._rows = {}
        if target is not None:
            self._show_rows(rows, target)
        self.list.setVisible(bool(rows))
        several = found is not None and len(found.models) > 1
        self.models.setVisible(several and not running)
        self.models.setEnabled(not self._getting)
        for widget in (self.note, self.install, self.start):
            widget.hide()
        done = sum(r.processed for r in rows)
        self.correct.setVisible(bool(done) and self.ts.may_write and not running)
        self.export.setVisible(bool(done) and not running)
        self._show_trial()
        if job is not None:
            self._show_running(job)
        elif plan is not None:
            self._show_plan(plan, done)
        elif found is not None:
            self.about.setText(
                "There is no model yet. Train one first, in step 3."
                if self.ts.may_write
                else "There is no model with this training set."
            )

    def _show_rows(self, rows: tuple[Row, ...], target: Any) -> None:
        """All images: a tick and the number of labels where a person labelled it, also
        before a run takes those over."""
        config, cover = target.config, self._cover
        by_person = checked_by_person(config, ())
        ticks: set[str] = set()
        for row in rows:
            first = None if row.processed else cover.by_hand.get(row.annotation_id)
            if first is not None:
                row.n_objects = first.n_objects
            if first is not None or (row.processed and by_person(row)):
                ticks.add(row.annotation_id)
        ordered = sorted(rows, key=lambda r: natural(r.well or r.image_name))
        self._rows = {r.annotation_id: r for r in ordered}
        self.list.show_rows(ordered, config, ticks, cover.left_out)

    def _show_running(self, job: RunJob) -> None:
        self.about.setText(f"The model is labelling {count(job.total, 'image')}.")
        self.bar.setMaximum(max(job.total, 1))
        self.bar.setValue(job.done)
        text = f"{job.done:,} of {job.total:,}"
        if job.stopping:
            text = "Stopping after the image the model is working on"
        elif job.waiting:
            text += f". {job.waiting}"
        elif left := job.left_words():
            text += f", {left}"
        self.how_far.setText(f"{text}. You can go on working meanwhile.")
        self.stop.setEnabled(not job.stopping)
        self._show_newest(job)

    def _show_plan(self, plan: Plan, done: int) -> None:
        left, total = plan.left, len(self._rows)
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
        rows = self._rows.values()
        if done and (empty := sum(r.n_objects == 0 and not r.excluded for r in rows)):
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
        self.install.setVisible(bool(left) and missing)
        self.start.setVisible(may and not missing)
        self.start.setEnabled(plan.usable and not self._getting)
        self.start.setText(f"Go on with {left:,}" if done else "Run on all images")
        parts.fill(self.start, may)
        parts.fill(self.export, not may)

    def _add_model(self) -> None:
        dialog = show_models(self.panel)
        dialog.finished.connect(lambda _: None if self.closed else self._show())

    # --- one image ------------------------------------------------------------------------

    def _show_image(self) -> None:
        """The image the user comes from or had chosen, else the first."""
        wanted = self.first or self._chosen
        self.first = ""
        if wanted not in self._rows:
            wanted = next(iter(self._rows), "")
        self.list.mark(wanted)
        self._look(wanted)

    def _picked(self, annotation_id: str) -> None:
        self.follow.setChecked(False)
        self._look(annotation_id)

    def _look(self, annotation_id: str) -> None:
        """Show an image, with its labels: those in the training set where a person made
        them there and a run did not take them over yet."""
        self._chosen, self._newest = annotation_id, None
        self.tried.setText("")
        self._show_trial()
        row = self._rows.get(annotation_id)
        if row is None:
            self.viewer.clear()
            return
        ts, first = self.target, self._cover.by_hand.get(annotation_id)
        if first is not None and not row.processed:
            ts, row = self.ts, first
        self.look_at(ts, row)

    def _correct(self) -> None:
        if self._chosen in self._rows:
            self.panel.label([self._chosen], of=self.target, back="run", check=True)

    # --- trying the model on it -------------------------------------------------------------

    def _show_trial(self) -> None:
        plan, row = self.plan, self._rows.get(self._chosen)
        may = plan is not None and self.job is None and bool(plan.left)
        installed = (
            plan is not None and envs.prefix(plan.settings["family"]) is not None
        )
        self.trial.setVisible(may and installed)
        self.tried.setVisible(may and bool(self.tried.text()))
        if not self.tried.text():
            self.trial.setText(TRY)
        done = row is None or row.processed
        self.trial.setEnabled(not done and not self._getting)
        self.correct.setEnabled(row is not None and row.processed)

    def try_it(self) -> None:
        """Show what the model makes of the image on screen; nothing is saved."""
        if self.trial.text() == TRY:
            self._with_model(self._try)
        else:
            self._look(self._chosen)

    def _try(self, path: Path) -> None:
        plan, key = self.plan, self._chosen
        row = self._rows.get(key)
        if plan is None or row is None:
            return
        models = self.panel.models

        def on_screen() -> bool:
            return not self.closed and self._chosen == key and self.plan is plan

        def read(item: Item) -> None:
            if on_screen():  # in the background: a run started next need not wait
                self.panel.compute.run(
                    lambda: look(item), show, failed, background=True
                )

        def look(item: Item) -> Item | None:
            """Not when the user went on to other images while this one waited."""
            if not on_screen():
                return None
            return outline(models, plan.settings, path, item)

        def show(item: Item | None) -> None:
            if item is None or item.labels is None or not on_screen() or self.job:
                return
            self.viewer.show_labels(item.labels)
            text = f"The model finds {count(item.n_objects, 'object')} here"
            back = "Take these labels away"
            if key in plan.cover.by_hand:
                text += f", you labelled {row.n_objects or 0:,}"
                back = "Show your labels again"
            self._say_tried(f"{text}. Nothing is saved.", back)

        def failed(error: BaseException) -> None:
            if on_screen():
                self.panel.problem(error, "try the model")
                self._say_tried("")

        self._say_tried(
            "The model is looking at this image."
            if models.device(plan.settings["family"])
            else "The model is starting, then it looks at this image."
        )
        self.trial.setEnabled(False)
        self.panel.run_io(
            lambda: read_for(plan.target, row, plan.settings),
            read,
            "read the image",
            lambda _: self._say_tried("") if on_screen() else None,
        )

    def _say_tried(self, text: str, button: str = TRY) -> None:
        self.tried.setText(text)
        self.trial.setText(button)
        self._show_trial()

    # --- running ---------------------------------------------------------------------------

    def _with_model(self, then: Callable[[Path], None]) -> None:
        """Call ``then`` with the model's file, once it is on this computer."""
        plan = self.plan
        if plan is None or plan.info is None or self._getting:
            return
        if plan.path is not None and plan.path.exists():
            then(plan.path)
            return
        info, self._getting = plan.info, True
        self._show()
        self.how_far.setText("Getting the model")

        def there(path: Path) -> None:
            self._getting, plan.path = False, path
            if not self.closed:
                self._show()
                then(path)

        def failed(_: BaseException) -> None:
            self._getting = False
            if not self.closed:
                self._show()

        self.panel.run_io(
            lambda: fetch_model(self.ts, info, self.told.emit),
            there,
            "get the model",
            failed,
        )

    def start_run(self) -> None:
        if not self.panel.busy_with_job():
            self._with_model(self._run)

    def _run(self, path: Path) -> None:
        plan, found = self.plan, self._found
        if plan is None or found is None or self.panel.busy_with_job():
            return
        run = Run(plan.target, found.source, plan.settings, path, self.panel.models)
        run.cover = plan.cover  # until it has looked itself
        self.follow.setChecked(True)
        self.panel.start_job(RunJob(self.panel, run))
        self._bind()
        self.panel._show_job()  # noqa: SLF001 - this step shows it now
        self._show()

    def _show_download(self, done: int, size: int) -> None:
        self.bar.setMaximum(max(size // 1024, 1))
        self.bar.setValue(done // 1024)

    def _show_newest(self, job: RunJob) -> None:
        """The image that was done last, while the user follows the run."""
        item, now = job.last, time.monotonic()
        if item is None or item is self._newest or not self.follow.isChecked():
            return
        if now - self._shown_at < EVERY or item.batch is None:
            return
        self._chosen = self._looked = item.id
        self._newest, self._shown_at = item, now
        self.list.mark(item.id)
        # The channel the labels belong to; the model may have looked at another.
        self.viewer.show(item.batch.items[0].pixels, item.labels)

    def _follow(self, on: bool) -> None:
        if on and self.job is not None:
            self._newest, self._shown_at = None, 0.0
            self._show_newest(self.job)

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

    # --- what the panel asks ---------------------------------------------------------------------

    def connection_changed(self) -> None:
        if needs_omero(self.ts.config):
            self.panel.go_home()

    def close_step(self) -> None:
        super().close_step()
        if self.job is not None:
            self.job.changed.disconnect(self._show)
            self.job.ended.disconnect(self._ended)
        else:
            self._forget()
