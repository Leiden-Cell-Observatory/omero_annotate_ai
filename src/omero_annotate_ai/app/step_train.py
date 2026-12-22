# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 3, Train: a model learns from the labels, and is tested on images it has not
seen. What each part of that does is in :mod:`.training`; here is when it happens.

There are three views: what to train on which images, the training that runs, and the
models there are, to compare them and use one in step 2 or 4.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from qtpy.QtCore import QTimer, Signal
from qtpy.QtWidgets import (
    QComboBox,
    QFormLayout,
    QHeaderView,
    QMessageBox,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QWidget,
)

from ..bundle import pixel_digest
from ..trainingset import needs_omero
from ..words import count
from . import envs, parts, training
from .background import Awake, duration, ready_at
from .curve import Curve
from .jobs import Job
from .labels import tip, wrapped
from .model_choice import ModelChoice, keep, remember
from .models import PARAMS
from .models_dialog import show_models
from .step import Others, Step
from .trained import Trained, fetch
from .training import Facts, Mistakes, Model, Recipe

if TYPE_CHECKING:
    from ..processing.model_record import ModelInfo
    from .panel import Panel

FOUND, MISSED, EXTRA = "Found", "Missed", "Extra"

HELP = (
    "1. The model learns from your labels.\n"
    "2. It is tested on images it has not seen.\n"
    "3. Use it in step 2 to label faster, or in step 4 on all images."
)
USED_FOR = {
    "training": "learning",
    "validation": "checking",
    "test": "testing",
}
WHAT_FOR = (
    "Learning: the model learns from these. Checking: used during the training, to keep "
    "the best round. Testing: only used afterwards, to count what the model finds."
)
KEY = 256  # Qt.UserRole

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
        self._another = False  # the user wants to train another model
        self.told.connect(self._show_part)
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._show_how_far)

        self.about = parts.Hint("Reading the training set")
        self.recipe = self._make_recipe()
        self.images = _table(["Image", "Used for", "Labels"], WHAT_FOR)
        self.images.currentItemChanged.connect(lambda item, _: self._look(item))
        self.note = wrapped()
        self.label = parts.button("", self._label_first)
        self.train_button = parts.button("Train", self.train, "right_arrow")
        self.install = parts.button("", self._add_model)
        self.back = parts.button(
            "Back to the models", lambda: self._start_another(False)
        )
        self.stage = wrapped()
        self.bar = parts.progress_bar()
        self.how_far = wrapped(role="muted")
        self.curve = Curve()
        self.stop = parts.button("Stop", self._ask_to_stop, "square")
        self.stop.setProperty("role", "stop")
        self.models = _table(
            ["Model", "Found", "Extra"],
            "Found: of the objects you labelled in the test images. Extra: what the model "
            "labelled there and you did not.",
        )
        self.models.setMaximumHeight(130)
        self.models.currentItemChanged.connect(lambda *_: self._show_result())
        self.said = wrapped()
        self.mistakes = _table(["Test image", "Mistakes"])
        self.mistakes.currentItemChanged.connect(lambda item, _: self._look(item))
        self.legend = parts.chips(  # as they are coloured in the viewer
            ("Found", "good"), ("Missed", "bad"), ("Extra", "warn")
        )
        self.attach = parts.button("Save the model on OMERO", self._attach)
        self.more = parts.button("", self._label_more)
        self.run_all = parts.button(
            "Go on: run on all images", lambda: panel.go_to("run")
        )
        self.other = parts.button("Train another model", self._start_another)
        self._before = (self.recipe, self.images, self.note)
        self._during = (self.stage, self.bar, self.how_far, self.curve, self.stop)
        self._after = (
            self.models,
            self.said,
            self.mistakes,
            self.legend,
            self.attach,
            self.more,
            self.run_all,
            self.other,
        )
        buttons = (self.label, self.install, self.train_button, self.back)
        self.column.addWidget(self.about)
        for widget in (*self._before, *buttons, *self._during, *self._after):
            grows = widget in (self.images, self.mistakes)
            self.column.addWidget(widget, 100 if grows else 0)
            widget.hide()
        self.column.addStretch(1)

    def _make_recipe(self) -> QWidget:
        """Which model, from which version of it, and for how long."""
        self.family, self.start_from = QComboBox(), QComboBox()
        self.rounds = QSpinBox()
        self.rounds.setRange(1, 5000)
        self.rounds.setToolTip(
            "How often the model goes over your images. More takes longer, and helps up "
            "to a point: the lower line of the curve stops going down."
        )
        self.start_from.setToolTip(
            "The model that is trained further: one that came with it, or one of yours"
        )
        for family in training.TRAINERS:
            self.family.addItem(envs.NAMES[family], family)
        self.family.currentIndexChanged.connect(lambda _: self._chose_family())
        box = QWidget()
        form = QFormLayout(box)
        form.setContentsMargins(0, 0, 0, 0)
        form.addRow("Model", self.family)
        form.addRow("Start from", self.start_from)
        form.addRow("Rounds", self.rounds)
        for combo in (self.family, self.start_from):
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
        return box

    # --- what there is -------------------------------------------------------------------

    def refresh(self) -> None:
        """Read the labels and the models again."""

        def done(facts: Facts) -> None:
            if not self.closed:
                self.facts = facts
                self._list_images(facts)
                self._list_models(facts)
                self._chose_family()

        self.panel.run_io(lambda: training.read(self.ts), done, "read the training set")

    @property
    def model(self) -> Model | None:
        """The one that is chosen in the list; the newest one at first."""
        at = self.models.indexOfTopLevelItem(self.models.currentItem())
        return self.facts.models[at] if self.facts and at >= 0 else None

    def _list_images(self, facts: Facts) -> None:
        self.images.clear()
        for row in facts.rows:
            if row.processed and not row.excluded and row.category in USED_FOR:
                number = "" if row.n_objects is None else f"{row.n_objects:,}"
                words = [row.well or row.image_name, USED_FOR[row.category], number]
                _add(self.images, words, row.annotation_id, row.image_name)

    def _list_models(self, facts: Facts) -> None:
        self.models.blockSignals(True)
        self.models.clear()
        for model in facts.models:
            score = model.info.score
            found = f"{score['matched']:,} of {score['truth']:,}"
            words = [model.info.name, found, f"{score['extra']:,}"]
            _add(self.models, words, "", training.about(model.info))
        self.models.setCurrentItem(self.models.topLevelItem(0))
        self.models.blockSignals(False)

    def _trained(self, model: Model) -> Trained | None:
        family = training.family_of(model.info)
        path = training.folder_of_models(self.ts) / model.info.file_name
        return Trained(model.info, family, path) if family else None

    def _chose_family(self) -> None:
        """Another model to train: from which version, and how long, is up to it."""
        family = str(self.family.currentData())
        self.start_from.clear()
        for variant in PARAMS[family]["variant"]:
            self.start_from.addItem(variant, variant)
        for model in self.facts.models if self.facts else ():
            mine = self._trained(model)
            if mine is not None and mine.family == family:
                self.start_from.addItem(model.info.name, str(mine.path))
        self.rounds.setValue(training.ROUNDS[family])
        self._show()

    def _start_another(self, another: bool = True) -> None:
        self._another = another
        self._show()

    def _show(self) -> None:
        """One of the three views."""
        facts, busy = self.facts, bool(self.busy)
        after = facts is not None and bool(facts.models) and not self._another
        before = facts is not None and not after
        for widgets, on in (
            (self._during, busy),
            (self._before, before and not busy),
            (self._after, after and not busy),
        ):
            for widget in widgets:
                widget.setVisible(on)
        for widget in (self.label, self.install, self.train_button):
            widget.setVisible(before and not busy)
        self.back.setVisible(self._another and not busy)
        self.about.setVisible(before and not busy)
        if busy or facts is None:
            return
        if after:
            self._show_result()
        else:
            self._show_before(facts)

    def _show_before(self, facts: Facts) -> None:
        family = str(self.family.currentData())
        name = envs.NAMES[family]
        self.about.setText(HELP)
        installed = family in facts.installed
        said = [facts.problem or facts.warning]
        if not installed:
            said.append(f"{name} is not on this computer yet.")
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
            if family == "microsam":
                said.append("Only a part of micro-SAM is trained then, to save memory.")
        self.note.setText(" ".join(s for s in said if s))
        self.note.setVisible(bool(self.note.text()))
        self.images.setVisible(bool(self.images.topLevelItemCount()))
        self.label.setText(f"Label {count(len(facts.label), 'image')}")
        self.label.setVisible(bool(facts.label))
        ready = not facts.problem and installed
        self.install.setText(f"Add {name}")
        self.install.setVisible(not installed)
        waiting = training.finished(self._folder)
        self.train_button.setText("Test the trained model" if waiting else "Train")
        self.train_button.setEnabled(ready)
        parts.fill(self.train_button, ready)
        parts.fill(self.label, bool(facts.problem))
        _select_first(self.images)

    def _show_result(self) -> None:
        model, facts = self.model, self.facts
        if model is None or facts is None:
            return
        info, advice = model.info, training.advice(model.info, facts.rows)
        said = [training.sentence(info), advice.words, model.outdated]
        lost = not model.on_omero and not self.ts.is_local
        if lost:
            said.append("This model is only on this computer, not on OMERO yet.")
        self.said.setText("\n\n".join(s for s in said if s))
        self.attach.setVisible(lost and self.ts.may_write)
        self.run_all.setEnabled(advice.usable)
        self.more.setVisible(self.ts.may_write)
        self.more.setText(
            "Label more images with this model"
            if self._helps(model, advice)
            else "Label more images"
        )
        self.other.setVisible(self.ts.may_write)
        parts.fill(self.run_all, advice.usable)
        self._more = advice.label
        rows = {r.annotation_id: r for r in facts.rows}
        self._wrong = {m.annotation_id: m for m in training.mistakes_of(info)}
        self.mistakes.clear()
        for image in info.record["images"]:
            row = rows.get(image["annotation_id"])
            if image["split"] != "test" or row is None:
                continue
            mistakes = self._wrong.get(row.annotation_id)
            words = [row.well or row.image_name, mistakes.words if mistakes else "none"]
            _add(self.mistakes, words, row.annotation_id, row.image_name)
        tested = bool(self.mistakes.topLevelItemCount())
        self.mistakes.setVisible(tested)
        self.legend.setVisible(tested)
        _select_first(self.mistakes)

    def _helps(self, model: Model, advice: training.Advice) -> bool:
        """Whether step 2 can label with it."""
        family = training.family_of(model.info)
        return advice.usable and self.panel.models.available(family)

    def _look(self, item: QTreeWidgetItem | None) -> None:
        """An image with your labels, and what the model did wrong in a test image."""
        if item is None or self.facts is None:
            return
        key = str(item.data(0, KEY))
        row = next(r for r in self.facts.rows if r.annotation_id == key)
        if item.treeWidget() is self.images:
            self.look_at(self.ts, row)
            return
        mistakes = self._wrong.get(key)
        self.look_at(self.ts, row, lambda labels: draw(mistakes, labels))

    def _label_first(self) -> None:
        if self.facts is not None:
            self.panel.label(self.facts.label, back="train")

    def _label_more(self) -> None:
        """Images that are not labelled yet, with this model chosen in step 2; after the
        last one, more of the same plates or datasets."""
        model = self.model
        if model is not None and self.facts is not None:
            mine = self._trained(model)
            if mine and self._helps(
                model, training.advice(model.info, self.facts.rows)
            ):
                remember(self.ts, ModelChoice(mine.family, mine.params))
                if mine.family == "microsam":
                    keep(self.ts, "sam", str(mine.path))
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

    def _add_model(self) -> None:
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
        recipe = Recipe(
            str(self.family.currentData()),
            str(self.start_from.currentData()),
            self.rounds.value(),
        )

        def make() -> int:
            training.remove(folder)  # left by a training that did not end well
            fetch(self.ts, recipe.start, self._tell)
            return training.make_folder(self.ts, folder, name, recipe)

        self._part("Getting the labelled images", make, self._made, "get the images")

    def _made(self, images: int) -> None:
        # The models the app keeps for clicking take memory the training needs.
        self._part(
            "Starting the training",
            self.panel.models.release,
            lambda _: self._start(images),
            "start the training",
            compute=True,
        )

    def _start(self, images: int) -> None:
        self.stage.setText(f"Training on {count(images, 'image')}")
        self.reading = training.Reading()
        self.training = job = Job(
            training.recipe_of(self._folder).family,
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
        self.curve.show_errors(self.reading.errors)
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
        self.curve.show_errors(())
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
        self.busy, self.training, self._another = "", None, False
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


def _table(columns: list[str], tip: str = "") -> QTreeWidget:
    table = QTreeWidget()
    table.setHeaderLabels(columns)
    table.setRootIsDecorated(False)
    table.setToolTip(tip)
    header = table.header()
    header.setStretchLastSection(False)
    for column in range(1, len(columns)):
        header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
    header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
    return table


def _add(table: QTreeWidget, words: list[str], key: str, tooltip: str) -> None:
    item = QTreeWidgetItem(words)
    item.setToolTip(0, tip(tooltip))
    item.setData(0, KEY, key)
    table.addTopLevelItem(item)


def _select_first(table: QTreeWidget) -> None:
    """Show an image right away, not a black window."""
    if table.currentItem() is None:
        table.setCurrentItem(table.topLevelItem(0))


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
