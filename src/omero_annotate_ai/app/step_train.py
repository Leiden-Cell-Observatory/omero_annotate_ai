# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 3, Train: Cellpose learns from the labels, and is tested on images it has not
seen. What each part of that does is in :mod:`.training`; here is when it happens."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from qtpy.QtCore import QTimer, Signal
from qtpy.QtWidgets import QMessageBox, QTreeWidget, QTreeWidgetItem

from ..bundle import pixel_digest
from ..trainingset import needs_omero
from ..words import count
from . import envs, parts, training
from .background import Awake, duration, ready_at
from .jobs import Job
from .labels import plain, wrapped
from .models_dialog import show_models
from .step import Others, Step
from .training import Facts, Mistakes, Model

if TYPE_CHECKING:
    from ..processing.model_record import ModelInfo
    from .panel import Panel

FOUND, MISSED, EXTRA = "Found", "Missed", "Extra"

MORE = 6
"""Images added to a training set in which all are labelled."""


class TrainStep(Step):
    told = Signal(str, int, int)
    """A part on a worker: what, how many done, of how many."""

    def __init__(self, panel: Panel) -> None:
        super().__init__(panel)
        self.ts = panel.ts
        self._server = panel.server  # as whom it was opened
        self.facts: Facts | None = None
        self.busy = ""  # what goes on, in a sentence
        self.training: Job | None = None
        self.reading = training.Reading()
        self.awake = Awake()
        self._stop = threading.Event()
        self._folder = training.folder_here(self.ts)
        self._since = self._read_at = 0.0
        self.told.connect(self._show_part)
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._show_how_far)

        self.about = wrapped("Reading the training set")
        self.note = wrapped()
        self.label = parts.button("", self._label_first)
        self.train_button = parts.button("Train", self.train)
        self.install = parts.button("Add Cellpose 4", self._add_cellpose)
        self.stage = wrapped()
        self.bar = parts.progress_bar()
        self.how_far = wrapped(role="muted")
        self.stop = parts.button("Stop", self._ask_to_stop)
        self.mistakes = QTreeWidget()
        self.mistakes.setHeaderLabels(["Test image", "Mistakes"])
        self.mistakes.setRootIsDecorated(False)
        self.mistakes.currentItemChanged.connect(lambda item, _: self._look(item))
        self.legend = plain("Green: found. Red: missed. Yellow: extra.", "muted")
        self.attach = parts.button("Save the model on OMERO", self._attach)
        self.run_all = parts.button(
            "Go on: run on all images", lambda: panel.go_to("run")
        )
        self.more = parts.button("Label more images", self._label_more)
        widgets = (
            self.note,
            self.label,
            self.install,
            self.stage,
            self.bar,
            self.how_far,
            self.stop,
            self.mistakes,
            self.legend,
            self.attach,
            self.run_all,
            self.more,
            self.train_button,
        )
        self.add(self.about, *widgets, grows=self.mistakes)
        for widget in widgets:
            widget.hide()

    # --- what there is -------------------------------------------------------------------

    def refresh(self) -> None:
        """Read the labels and the models again."""

        def done(facts: Facts) -> None:
            if not self.closed:
                self.facts = facts
                self._show()

        self.panel.run_io(lambda: training.read(self.ts), done, "read the training set")

    @property
    def model(self) -> Model | None:
        """The newest one."""
        return self.facts.models[0] if self.facts and self.facts.models else None

    def _show(self) -> None:
        facts, busy, model = self.facts, bool(self.busy), self.model
        for widget in (self.stage, self.bar, self.how_far, self.stop):
            widget.setVisible(busy)
        idle = not busy and facts is not None
        for widget in (self.note, self.label, self.install, self.train_button):
            widget.setVisible(idle)
        shown = model if idle else None
        for widget in (
            self.mistakes,
            self.legend,
            self.attach,
            self.run_all,
            self.more,
        ):
            widget.setVisible(shown is not None)
        self.about.setVisible(not busy)
        if busy or facts is None:
            return
        if shown is None:
            self._show_before(facts)
        else:
            self._show_result(shown, facts)
        self.label.setText(f"Label {count(len(facts.label), 'image')}")
        self.label.setVisible(bool(facts.label) and shown is None)
        ready = not facts.problem and facts.installed
        self.install.setVisible(not facts.installed)
        self.train_button.setVisible(ready or shown is None)
        self.train_button.setEnabled(ready)
        self.train_button.setText(
            "Test the trained model"
            if training.finished(self._folder)
            else "Train again"
            if shown is not None
            else "Train"
        )
        go_on = shown is not None and self.run_all.isEnabled()
        parts.fill(self.run_all, go_on)
        parts.fill(self.train_button, ready and not go_on)
        parts.fill(self.label, bool(facts.problem))

    def _show_before(self, facts: Facts) -> None:
        labelled = count(facts.learn + facts.check, "labelled image")
        self.about.setText(
            f"Cellpose 4 is trained with {labelled}, and then tested on {facts.test} "
            "that it has not seen."
        )
        said = [facts.problem or facts.warning]
        if not facts.installed:
            said.append("Cellpose 4 is not on this computer yet.")
        elif facts.no_gpu and not facts.problem:
            said.append(
                f"{facts.no_gpu} Training works, but takes hours."
                + (
                    ""
                    if self.ts.is_local
                    else " It is faster to open this training set on a computer that has "
                    "one, and train there."
                )
            )
        self.note.setText(" ".join(s for s in said if s))
        self.note.setVisible(bool(self.note.text()))

    def _show_result(self, model: Model, facts: Facts) -> None:
        info, advice = model.info, training.advice(model.info, facts.rows)
        self.about.setText(training.sentence(info))
        said = [advice.words, model.outdated]
        lost = not model.on_omero and not self.ts.is_local
        if lost:
            said.append("This model is only on this computer, not on OMERO yet.")
        self.note.setText("\n\n".join(s for s in said if s))
        self.note.setVisible(bool(self.note.text()))
        self.attach.setVisible(lost and self.ts.may_write)
        self.run_all.setEnabled(advice.usable)
        self.more.setVisible(self.ts.may_write)
        self._more = advice.label
        rows = {r.annotation_id: r for r in facts.rows}
        wrong = {m.annotation_id: m for m in training.mistakes_of(info)}
        self.mistakes.clear()
        self._wrong = wrong
        for image in info.record["images"]:
            row = rows.get(image["annotation_id"])
            if image["split"] != "test" or row is None:
                continue
            mistakes = wrong.get(row.annotation_id)
            item = QTreeWidgetItem(
                [row.well or row.image_name, mistakes.words if mistakes else "none"]
            )
            item.setToolTip(0, row.image_name)
            item.setData(0, 256, row.annotation_id)  # Qt.UserRole
            self.mistakes.addTopLevelItem(item)
        self.mistakes.resizeColumnToContents(0)
        tested = bool(self.mistakes.topLevelItemCount())
        self.mistakes.setVisible(tested)
        self.legend.setVisible(tested)
        self.mistakes.setCurrentItem(self.mistakes.topLevelItem(0))

    def _look(self, item: QTreeWidgetItem | None) -> None:
        """A test image with your labels and what the model did wrong."""
        if item is None or self.facts is None:
            return
        key = str(item.data(0, 256))
        row = next(r for r in self.facts.rows if r.annotation_id == key)
        mistakes = self._wrong.get(key)
        self.look_at(self.ts, row, lambda labels: draw(mistakes, labels))

    def _label_first(self) -> None:
        if self.facts is not None:
            self.panel.label(self.facts.label, back="train")

    def _label_more(self) -> None:
        """Images that are not labelled yet; after the last one, more of the same
        plates or datasets."""
        if self._more:
            self.panel.label(self._more, back="train")
            return
        ts, had = self.ts, {r.annotation_id for r in self.ts.units()}

        def added(number: int) -> None:
            self.more.setEnabled(True)
            if self.closed:
                return
            if number:
                new = [
                    r.annotation_id for r in ts.units() if r.annotation_id not in had
                ]
                self.panel.label(new, back="train")
            else:
                self.panel.say(
                    "All images are in this training set already. Correct the labels "
                    "you have, or make a new training set with more images."
                )

        def failed(_: BaseException) -> None:
            self.more.setEnabled(True)

        self.more.setEnabled(False)
        self.panel.run_io(
            lambda: ts.extend(train_n=ts.config.training.train_n + MORE),
            added,
            "add images to the training set",
            failed,
        )

    def _add_cellpose(self) -> None:
        dialog = show_models(self.panel)
        dialog.finished.connect(lambda _: None if self.closed else self.refresh())

    # --- training -----------------------------------------------------------------------

    def train(self) -> None:
        """Export the labels, train, test, keep."""
        if self.panel.busy_with_job():  # it needs the models a training puts away
            return
        folder = self._folder
        self._begin("A model is being trained, and closing stops that.")
        if training.finished(folder):  # testing or saving it went wrong before
            self._test()
            return
        used = len(self.facts.models) if self.facts else 0
        name = f"{self.ts.name} {used + 1}"[-60:]

        def make() -> int:
            training.remove(folder)  # left by a training that did not end well
            return training.make_folder(self.ts, folder, name)

        self._part("Getting the labelled images", make, self._made, "get the images")

    def _made(self, images: int) -> None:
        # The models the app keeps for clicking take memory the training needs.
        self._part(
            "Starting Cellpose",
            self.panel.models.release,
            lambda _: self._start(images),
            "start Cellpose",
            compute=True,
        )

    def _start(self, images: int) -> None:
        self.stage.setText(f"Training on {count(images, 'image')}")
        self.reading = training.Reading()
        self.training = job = Job(
            training.MODEL,
            training.arguments(self._folder),
            self.ts.bundle_dir / "training.log",
            prefix=envs.prefix,
            parent=self,
        )
        self._line("")
        job.line.connect(self._line)
        job.done.connect(self._test)
        job.failed.connect(self._failed)
        job.cancelled.connect(self._end)
        job.start()

    def _line(self, text: str) -> None:
        self.reading.line(text)
        self.bar.setMaximum(self.reading.rounds or 1)
        self.bar.setValue(self.reading.done)
        if text:
            self._read_at = time.monotonic()
        self._show_how_far()

    def _show_how_far(self) -> None:
        if self.training is None:
            return
        words = [self.reading.words]
        if self.reading.left is not None:
            left = max(self.reading.left - (time.monotonic() - self._read_at), 0)
            words.append(f"{duration(left).capitalize()} left, ready {ready_at(left)}")
        words.append("Keep the app open")
        self.how_far.setText(". ".join(words) + ".")

    def _test(self) -> None:
        self.training = None
        self._part(
            "Testing the model",
            lambda: training.score(self._folder, self.panel.models, self._tell),
            self._keep,
            "test the model",
            compute=True,
        )

    def _keep(self, tested: training.Tested) -> None:
        def keep() -> ModelInfo:
            info = training.keep(self.ts, self._folder, tested)
            training.remove(self._folder)
            return info

        def kept(info: ModelInfo) -> None:
            if self.ts.is_local:
                self._end()
            else:
                self._publish(info)

        self.panel.compute.run(self.panel.models.release, _ignore, _ignore)
        self._part("Saving the model", keep, kept, "save the model")

    def _publish(self, info: ModelInfo) -> None:
        self._part(
            "Saving the model on OMERO",
            lambda: training.publish(self.ts, info, self._tell),
            lambda _: self._end(),
            "save the model on OMERO",
        )

    def _attach(self) -> None:
        if self.model is not None:
            self._begin("A model is being saved on OMERO, and closing stops that.")
            self._publish(self.model.info)

    # --- one part after the other ----------------------------------------------------------

    def _begin(self, why: str) -> None:
        self.busy = why
        self._stop.clear()
        self.stop.setText("Stop")
        self.stop.setEnabled(True)
        self._since = time.monotonic()
        self.awake.start()
        self.clock.start()
        self.viewer.clear()
        self._show()

    def _part(
        self,
        stage: str,
        do: Callable[[], Any],
        then: Callable[[Any], None],
        doing: str,
        *,
        compute: bool = False,
    ) -> None:
        """Do one part on a worker; the next one follows unless the user stopped."""
        self.stage.setText(stage)
        self.how_far.setText("")
        self.bar.setMaximum(1)
        self.bar.setValue(0)

        def done(value: Any) -> None:
            if self.closed:
                return
            if self._stop.is_set():
                self._end()
            else:
                then(value)

        def failed(error: BaseException) -> None:
            if self.closed:
                return
            if not isinstance(error, training.Stopped):
                self.panel.problem(error, doing)
            self._end()

        worker = self.panel.compute if compute else self.panel.io
        worker.run(do, done, failed)

    def _tell(self, what: str, done: int, total: int) -> None:
        """From a worker: how far a part is, and whether to go on."""
        if self._stop.is_set():
            raise training.Stopped
        self.told.emit(what, done, total)

    def _show_part(self, what: str, done: int, total: int) -> None:
        self.stage.setText(what)
        size = total > 1000  # bytes of a file; else images
        self.bar.setMaximum(max(total // 1024 if size else total, 1))
        self.bar.setValue(done // 1024 if size else done)

    def _loss(self) -> str:
        """What stopping now throws away: a trained model that is not tested stays."""
        if self.training is None:
            return ""
        spent = training.lasting(time.monotonic() - self._since)
        return f"The {spent} of training so far are lost."

    def _ask_to_stop(self) -> None:
        if self._may_stop():
            self.cancel()

    def _may_stop(self) -> bool:
        loss = self._loss()
        if not loss:
            return True
        answer = QMessageBox.question(self, "Stop the training", f"{loss} Stop anyway?")
        return answer == QMessageBox.StandardButton.Yes

    def cancel(self) -> None:
        self._stop.set()
        self.stop.setText("Stopping")
        self.stop.setEnabled(False)
        if self.training is not None:
            self.training.cancel()

    def _failed(self, message: str, details: str) -> None:
        if not self.closed:
            self.panel.say(message, details)
            self._end()

    def _end(self) -> None:
        """The training is over: read the training set again and show what there is."""
        if self.closed:
            return
        self._quiet()
        self.panel.alert()
        self._show()
        self.refresh()

    def _quiet(self) -> None:
        self.busy, self.training = "", None
        self.clock.stop()
        self.awake.stop()

    # --- what the panel asks ------------------------------------------------------------------

    def may_leave(self, closing: bool = False) -> bool:
        return self._may_stop()

    def connection_changed(self) -> None:
        """Another user may not see this training set. A training goes on: its model is
        kept on this computer, and can be saved on OMERO later."""
        if not needs_omero(self.ts.config):
            return
        if not self.busy:
            self.panel.go_home()
        elif self.panel.server == self._server:
            conn = self.panel.conn
            self.panel.io.run(lambda: self.ts.use_connection(conn), _ignore, _ignore)

    def close_step(self) -> None:
        super().close_step()
        self._stop.set()
        if self.training is not None:
            self.training.cancel()
        self._quiet()


def _ignore(_: Any) -> None:
    return None


def draw(mistakes: Mistakes | None, labels: np.ndarray | None) -> Others:
    """Your labels of a test image by what the model did with them, and what it added.
    Missed objects are numbers in your labels: when those have changed since the test,
    all of them are shown as found."""
    if labels is None:
        return {}
    known = mistakes is not None and pixel_digest(labels) == mistakes.mask_digest
    missed = np.isin(labels, mistakes.missed if mistakes and known else ())
    layers: dict[str, tuple[np.ndarray, str]] = {
        FOUND: ((labels > 0) & ~missed, "green"),
        MISSED: (missed, "red"),
    }
    if mistakes is not None and mistakes.not_there:
        extra = np.zeros(labels.shape, np.uint8)
        for outline in mistakes.not_there:
            points = np.asarray(outline, dtype=np.int32)[:, ::-1]
            cv2.fillPoly(extra, [points], 1)
        layers[EXTRA] = extra, "yellow"
    return layers
