# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Train a model on a set, and see how well it does.

One page with three faces: what a training needs, a training that runs, and the model
it made with what to do next. The steps themselves are in
:mod:`omero_annotate_ai.app.training`. Without an NVIDIA graphics card the page makes a folder to
train with on another computer, and takes the model back from it.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt, QTimer, QUrl, Signal
from qtpy.QtGui import QDesktopServices, QFontDatabase
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..trainingset import needs_omero
from . import envs, theme, training
from .background import Awake, duration, ready_at
from .jobs import Job
from .labels import NameLabel, plain, tip, wrapped
from .mistakes import Gallery
from .models_dialog import show_models
from .overview import _bar, _button, count, when
from .training import Facts, Model

if TYPE_CHECKING:
    from ..processing.model_record import ModelInfo
    from .window import MainWindow


class TrainPage(QWidget):
    told = Signal(str, int, int)
    """A step on a worker: what, how many done, of how many."""

    def __init__(self, window: MainWindow, ts: Any) -> None:
        super().__init__()
        self.window_ = window
        self.ts = ts
        self.facts: Facts | None = None
        self.shown = ""  # the digest of the model whose result is shown
        self.busy = ""  # what would be lost by leaving
        self.job: Job | None = None
        self.reading = training.Reading()
        self._runs: list[training.Run] = []
        self._folder = Path()
        self._ours = False  # the folder was made for this training only
        self._stop = threading.Event()
        self._closed = False
        self._since = self._read_at = 0.0
        self.awake, self._awake_works = Awake(), False
        self._message, self._details = "", ""  # why the last training failed
        self._away_open = False
        self._again = False  # the form was asked for although there is a model
        self.told.connect(self._show_step)

        top = QFrame()
        top.setProperty("role", "bar-top")
        bar = QHBoxLayout(top)
        bar.setContentsMargins(8, 8, 12, 8)
        self.back = _button("Overview", self.leave, link=True)
        bar.addWidget(self.back)
        bar.addWidget(NameLabel(ts.name))
        bar.addStretch(1)

        self.title = _text("Train a model", "title")
        self.said = _text()  # why it cannot be trained, or why it stopped
        self.copy = _button("Copy details", self._copy_details, link=True)
        self.outline = _button("", self._outline)
        body = QWidget()
        body.setMaximumWidth(960)
        column = QVBoxLayout(body)
        column.setContentsMargins(48, 28, 48, 24)
        column.setSpacing(12)
        column.addWidget(self.title)
        column.addWidget(self.said)
        column.addLayout(_row(self.outline, self.copy))
        self.result = self._make_result()
        self.running = self._make_running()
        self.form = self._make_form()
        self.away = self._make_away()
        self.models = _Models()
        for widget in (self.result, self.running, self.form, self.away, self.models):
            column.addWidget(widget)
        column.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(body)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top)
        layout.addWidget(scroll, 1)
        self.setFocusProxy(self.back)
        self.clock = QTimer(self)
        self.clock.setInterval(1000)
        self.clock.timeout.connect(self._tick)
        self._show()

    # --- the parts of the page ------------------------------------------------------

    def _make_form(self) -> QWidget:
        self.about = _text()
        self.warning = _text()
        self.outline_tests = _button("Outline test images", self._outline)
        self.name = QLineEdit()
        self.name.setMaxLength(60)
        self.name.setMinimumWidth(320)
        self.name.setAccessibleName("Name of the model")
        self.halve = QCheckBox("Would more images help?")
        self.halve_words = _text(
            "Also trains on half of the images, to compare. Takes twice as long.",
            "muted",
            wrap=False,
        )
        self.train_button = _button("Train", self.train)
        self.elsewhere = _button("Train on another computer", self._open_away)
        self.make = _button("Make a training folder", self.make_folder)
        self.add = _button(f"Add {envs.NAMES[training.MODEL]}", self._add_cellpose)
        return _box(
            self.about,
            self.warning,
            _row(self.outline_tests),
            _row(_text("Name", "muted", wrap=False), self.name),
            _row(self.halve, self.halve_words),
            _row(self.add, self.make, self.train_button, self.elsewhere),
        )

    def _make_running(self) -> QWidget:
        self.stage = _text("", "strong")
        self.bar = _bar()
        self.bar.setAccessibleName("How far the training is")
        # Has the focus while it trains: the button that started it is gone, and Space
        # or Enter pressed once more must not stop it.
        self.bar.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.how_far = _text()
        self.clock_words = _text("", "muted")
        self.stop = _button("Stop", self._ask_to_stop)
        return _box(
            self.stage, self.bar, self.how_far, self.clock_words, _row(self.stop)
        )

    def _make_result(self) -> QWidget:
        self.scores = _Scores()
        self.words = _text()
        self.gallery = Gallery(self._look_closer)
        self.gallery_words = _text(
            "Filled pink: the model missed it. Thin pink: found. Dashes: drawn, but "
            "not there. Click an image to check it.",
            "muted",
        )
        self.run_all = _button("Run on all images", self._run_all)
        self.more = _button("", lambda: self._annotate(self._advice.outline))
        self.again = _button("Train again", self._train_again)
        self.attach = _button("Save it on OMERO", self._attach)
        self.only_here = _text(
            "This model is only on this computer, not on OMERO yet.", "strong"
        )
        self.changed = _text()
        return _box(
            self.scores,
            self.words,
            self.gallery_words,
            self.gallery,
            self.changed,
            self.only_here,
            _row(self.attach),
            _row(self.run_all, self.more, self.again),
        )

    def _make_away(self) -> QWidget:
        self.where = _text("", "strong")
        self.steps = QVBoxLayout()
        self.steps.setSpacing(6)
        self.arrived = _text()
        self.take = _button("Take the model back", self.take_back)
        self.open_folder = _button("Open the folder", self._open_folder)
        self.forget = _button("Forget this folder", self._forget, link=True)
        return _box(
            self.where,
            self.steps,
            self.arrived,
            _row(self.take, self.open_folder, self.forget),
        )

    # --- showing ----------------------------------------------------------------------

    def refresh(self) -> None:
        """Read the set and its models again."""

        def done(facts: Facts) -> None:
            if self._closed:
                return
            self.facts = facts
            found = {m.info.digest for m in facts.models}
            if self.shown not in found:
                self.shown = facts.models[0].info.digest if facts.models else ""
            if not self.name.text():
                self.name.setText(f"{self.ts.name} {len(found) + 1}"[-60:])
            self._show()

        self.window_.run_io(lambda: training.read(self.ts), done, "read the set")

    def _show(self) -> None:
        facts, busy = self.facts, bool(self.busy)
        self.running.setVisible(busy)
        ready = facts is not None and not busy
        model = self._model() if ready and not self._message else None
        for widget in (self.said, self.outline, self.copy, self.form, self.away):
            widget.hide()
        self.result.setVisible(model is not None)
        self.models.setVisible(ready and bool(facts and facts.models))
        if busy or facts is None:
            return
        self.models.show_models(facts.models, self.shown, self)
        self.title.setText(
            training.sentence(model.info)
            if model is not None
            else "This did not finish"
            if self._message
            else "Train a model"
        )
        if model is not None:
            self._show_result(model, facts)
        self.said.setText(self._message or facts.problem)
        self.said.setVisible(bool(self.said.text()))
        self.copy.setVisible(bool(self._message and self._details))
        if facts.problem:
            self.outline.setText(f"Outline {count(len(facts.outline), 'image')}")
            self.outline.setVisible(bool(facts.outline))
            _fill(self.outline, model is None)
        else:
            waiting = self._waiting()
            self.form.setVisible(waiting is None and (model is None or self._again))
            self._show_form(facts)
            self.away.setVisible(waiting is not None)
            if waiting is not None:
                self._show_away(waiting)

    def _model(self) -> Model | None:
        models = self.facts.models if self.facts else ()
        return next((m for m in models if m.info.digest == self.shown), None)

    def _show_form(self, facts: Facts) -> None:
        text = (
            f"Cellpose 4 learns from {count(facts.learn, 'outlined image')}. "
            f"{training.set_aside(facts.check, facts.test)}"
        )
        here = facts.installed
        if not here:
            text += (
                "\n\nCellpose 4 is not installed on this computer. Add it to train and "
                "to test a model here. To train on a Linux computer or a cluster, make "
                "a training folder; the model is still tested here."
            )
        elif facts.no_gpu:
            text += f"\n\n{facts.no_gpu} "
            if not self.ts.is_local:
                text += (
                    "On a computer with an NVIDIA card, open this set in OMERO Annotate and "
                    "press Train there: the outlines are on OMERO, and the model will "
                    "be too. "
                )
            text += (
                "For a Linux computer or a cluster without OMERO Annotate, make a "
                "training folder here."
            )
        self.about.setText(text)
        self.warning.setText(facts.warning)
        self.warning.setVisible(bool(facts.warning))
        self.outline_tests.setVisible(bool(facts.warning and facts.outline))
        for widget in (self.halve, self.halve_words):
            widget.setVisible(facts.can_halve and bool(facts.test))
        direct = here and not facts.no_gpu
        self.train_button.setText("Train" if direct else "Train here anyway, slowly")
        self.train_button.setVisible(here)
        _fill(self.train_button, direct)
        self.make.setVisible(not direct or self._away_open)
        self.add.setVisible(not here)
        _fill(self.add, not here)
        _fill(self.make, here and not direct)
        self.elsewhere.setVisible(direct and not self._away_open)

    def _show_away(self, folder: Path) -> None:
        _empty(self.steps)
        if training.finished(folder):
            self.where.setText(f"There is a trained model in {folder}")
            self.arrived.setText("It still has to be tested and saved with the set.")
            self.take.setText("Test and save the model")
        else:
            self.where.setText(
                f"Training on another computer, with the folder {folder}"
            )
            steps = training.steps(folder)
            for number, (words, command) in enumerate(steps, 1):
                self.steps.addWidget(_text(f"{number}. {words}"))
                self.steps.addWidget(_Command(command))
            self.arrived.setText(
                f"{len(steps) + 1}. Then take the model back here. It is tested on this "
                "computer first."
            )
            self.take.setText("Take the model back")
        _fill(self.take, True)

    def _show_result(self, model: Model, facts: Facts) -> None:
        info = model.info
        self.scores.show_scores(info)
        self._advice = advice = training.advice(info, facts.rows)
        self.words.setText("\n\n".join(w for w in advice.words if w))
        self.words.setVisible(bool(advice.words))
        wrong = self.gallery.show_mistakes(info, facts.rows, self._read, self.ts)
        self.gallery.setVisible(wrong)
        self.gallery_words.setVisible(wrong)
        self.changed.setText(model.outdated)
        self.changed.setVisible(bool(model.outdated))
        lost = not model.on_omero and not self.ts.is_local
        self.only_here.setVisible(lost)
        self.attach.setVisible(lost and self.ts.may_write)
        self.run_all.setVisible(advice.usable)
        self.more.setText(advice.outline_words)
        self.more.setVisible(bool(advice.outline) and self.ts.may_write)
        self.again.setVisible(
            not facts.problem and not self._again and self._waiting() is None
        )
        filled = not self._again and self._waiting() is None
        _fill(self.run_all, filled and advice.run)
        outline = not self.more.isHidden() and not advice.run
        _fill(self.more, filled and outline)
        _fill(self.again, filled and not outline and not advice.run)

    # --- training here ------------------------------------------------------------------

    def train(self) -> None:
        """Train on this computer: export, train, test, keep."""
        if self.window_.busy_with_job():  # it needs the models a training puts away
            return
        name, halve = self._name(), self.halve.isChecked() and not self.halve.isHidden()
        folder = training.folder_here(self.ts)
        self._begin(f"Training {name}", folder, ours=True)

        def make() -> None:
            training.remove(folder)  # left by a run that did not end well
            training.make_folder(self.ts, folder, name, halve=halve)

        self._step("Getting the outlined images", make, self._made, "get the images")

    def _name(self) -> str:
        return self.name.text().strip() or f"{self.ts.name} 1"

    def _made(self, _: Any) -> None:
        self._runs = training.runs(self._folder)
        # The models the app keeps for clicking take memory the training needs.
        self._step(
            "Starting Cellpose",
            self.window_.models.release,
            self._next_run,
            "start Cellpose",
            compute=True,
        )

    def _next_run(self, _: Any = None) -> None:
        if not self._runs:
            self._test()
            return
        run = self._runs.pop(0)
        self.stage.setText(
            f"Training on {count(run.images, 'image')}"
            + (", half of them, to compare" if run.name == "half" else "")
        )
        self.reading = training.Reading(after=len(self._runs))
        self._line("")  # nothing left of the training before
        self.job = Job(
            training.MODEL,
            training.args_here(self._folder, run),
            self.ts.bundle_dir / "training.log",
            prefix=envs.prefix,
            parent=self,
        )
        self.job.line.connect(self._line)
        self.job.done.connect(self._next_run)
        self.job.failed.connect(self._failed)
        self.job.cancelled.connect(self._stopped)
        self.job.start()

    def _line(self, text: str) -> None:
        self.reading.line(text)
        self.bar.setMaximum(self.reading.rounds or 1)
        self.bar.setValue(self.reading.done)
        if text:
            self._read_at = time.monotonic()
        self._show_how_far()

    def _show_how_far(self) -> None:
        words = [self.reading.words]
        if self.reading.left is not None:
            left = max(self.reading.left - (time.monotonic() - self._read_at), 0)
            words.append(
                f"{duration(left).capitalize()} left, ready {ready_at(left)}. The test "
                "comes after that"
            )
        elif self.reading.rounds:
            words.append("The time left shows in a moment")
        if self.reading.slow:
            words.append("It runs on the processor, which is slow")
        self.how_far.setText(". ".join(words) + ".")

    def _test(self) -> None:
        self.job = None
        self._step(
            "Testing",
            lambda: training.score(
                self._folder, self.window_.models.propose, self._tell
            ),
            self._keep,
            "test the model",
            compute=True,
        )

    def _keep(self, tested: tuple[training.Scores, training.Wrong]) -> None:
        def keep() -> ModelInfo:
            info = training.keep(self.ts, self._folder, *tested)
            if self._ours:
                training.remove(self._folder)
            return info

        def kept(info: ModelInfo) -> None:
            self.shown, self._again = info.digest, False
            self.name.clear()  # the next one gets the next number
            self._remember(None)
            if not self._ours:
                self.window_.say(
                    f"The model is with the set. You can delete the folder "
                    f"{self._folder}."
                )
            self._ours = False
            if self.ts.is_local:
                self._end()
            else:
                self._publish(info)

        self.window_.compute.run(self.window_.models.release, _ignore, _ignore)
        self._step("Saving the model", keep, kept, "save the model")

    def _publish(self, info: ModelInfo) -> None:
        self._step(
            "Saving the model on OMERO",
            lambda: training.publish(self.ts, info, self._tell),
            lambda _: self._end(),
            "save the model on OMERO",
        )

    # --- one step after the other -----------------------------------------------------

    def _begin(self, title: str, folder: Path, *, ours: bool) -> None:
        self.busy = "A model is being trained, and closing stops that."
        self._folder, self._ours = folder, ours
        self._stop.clear()
        self._message, self._details = "", ""
        self.title.setText(title)
        self.stop.setText("Stop")
        self.stop.setEnabled(True)
        self._since = time.monotonic()
        self._awake_works = self.awake.start()
        self.clock.start()
        self._tick()
        self._show()
        self.bar.setFocus()

    def _step(
        self,
        stage: str,
        do: Callable[[], Any],
        then: Callable[[Any], None],
        doing: str,
        *,
        compute: bool = False,
    ) -> None:
        """Run one step on a worker; the next one follows unless the user stopped."""
        self.stage.setText(stage)
        self.how_far.setText("")
        self.bar.setMaximum(1)
        self.bar.setValue(0)

        def done(value: Any) -> None:
            if self._closed:
                return
            if self._stop.is_set():
                self._stopped()
            else:
                then(value)

        def failed(error: BaseException) -> None:
            if self._closed:
                return
            if isinstance(error, training.Stopped):
                self._stopped()
            else:
                from .window import sentence

                self._failed(*sentence(error, doing))

        worker = self.window_.compute if compute else self.window_.io
        worker.run(do, done, failed)

    def _tell(self, what: str, done: int, total: int) -> None:
        """From a worker: how far a step is, and whether to go on."""
        if self._stop.is_set():
            raise training.Stopped
        self.told.emit(what, done, total)

    def _show_step(self, what: str, done: int, total: int) -> None:
        self.stage.setText(what)
        size = total > 1000  # bytes of a file; else images
        self.bar.setMaximum(max(total // 1024 if size else total, 1))
        self.bar.setValue(done // 1024 if size else done)
        self.how_far.setText(
            f"{done / 1e6:.0f} of {total / 1e6:.0f} MB"
            if size
            else f"{done + 1} of {total}: every model on the same images"
        )

    def _tick(self) -> None:
        open_ = "open" if self._awake_works else "open and the computer awake"
        self.clock_words.setText(
            f"{training.lasting(time.monotonic() - self._since)} so far. Keep the app "
            f"{open_}."
        )
        if self.job is not None:
            self._show_how_far()

    def _loss(self) -> str:
        """What stopping now throws away. Only the training itself: what comes before
        takes seconds, and a trained model that is not tested yet stays."""
        if self.job is None:
            return ""
        spent = training.lasting(time.monotonic() - self._since)
        return f"The {spent} of training so far are lost, and no model is kept."

    def _ask_to_stop(self) -> None:
        loss = self._loss()
        if loss:
            answer = QMessageBox.question(
                self,
                "Stop the training",
                f"{loss} Stop anyway?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            # It may have ended while the question was open.
            if answer != QMessageBox.StandardButton.Yes or not self.busy:
                return
        self.cancel()

    def cancel(self) -> None:
        """Stop: no model is kept with the set."""
        self._stop.set()
        self.stop.setText("Stopping")
        self.stop.setEnabled(False)
        if self.job is not None:
            self.job.cancel()

    def _stopped(self) -> None:
        if not self._closed:
            self._end(clean=True)

    def _failed(self, message: str, details: str) -> None:
        if self._closed:
            return
        if self._ours:
            self._message, self._details = message, details
        else:  # nothing is lost: the model, or its folder, is still there
            self.window_.say(message, details)
        self._end(clean=True)

    def _end(self, *, clean: bool = False) -> None:
        """The training is over: read the set again and show what there is."""
        self.busy = ""
        self.job = None
        self.clock.stop()
        self.awake.stop()
        if clean and self._ours:
            self._clean_up()
        QApplication.alert(self.window_)  # people do something else meanwhile
        self._show()
        self.refresh()

    def _clean_up(self) -> None:
        """No model was kept. When the training itself was done, its folder stays, to
        go on from: that was hours of work, and testing or saving can be repeated."""
        folder = self._folder
        if training.finished(folder):
            self._remember(folder)
        else:
            self.window_.io.run(lambda: training.remove(folder), _ignore, _ignore)

    # --- on another computer ----------------------------------------------------------------

    def _open_away(self) -> None:
        self._away_open = True
        self._show()

    def _key(self) -> str:
        return f"training/{self.ts.bundle_dir.name}"

    def _waiting(self) -> Path | None:
        """The folder of a training whose model is not with the set yet: made for
        another computer, or trained here and not tested."""
        text = str(theme.settings().value(self._key(), "") or "")
        return Path(text) if text else None

    def _remember(self, folder: Path | None) -> None:
        store = theme.settings()
        if folder is None:
            store.remove(self._key())
        else:
            store.setValue(self._key(), str(folder))
        store.sync()

    def make_folder(self) -> None:
        name, halve = self._name(), self.halve.isChecked() and not self.halve.isHidden()
        start = training.folder_here(self.ts).parent
        start.mkdir(parents=True, exist_ok=True)
        chosen = QFileDialog.getExistingDirectory(
            self, "Where to make the training folder", str(start)
        )
        if not chosen:
            return
        folder = Path(chosen) / training.folder_name(name)

        def make() -> None:
            training.make_folder(self.ts, folder, name, halve=halve)
            training.write_script(folder)

        def made(_: Any) -> None:
            self._remember(folder)
            self._end()

        self._begin("Making a training folder", folder, ours=True)
        self._step("Getting the outlined images", make, made, "make the folder")

    def take_back(self) -> None:
        """Test and keep the model another computer trained."""
        if self.window_.busy_with_job():
            return
        folder = self._waiting()
        if folder is None or not training.finished(folder):
            chosen = QFileDialog.getExistingDirectory(
                self, "Choose the training folder with the result", str(folder or "")
            )
            if not chosen:
                return
            folder = Path(chosen)

        def found(complete: Path) -> None:
            self._folder = complete
            self._test()

        ours = folder == training.folder_here(self.ts)
        self._begin("Testing the model", folder, ours=ours)
        chosen_folder = folder
        self._step(
            "Checking the folder",
            lambda: training.returned(self.ts, chosen_folder),
            found,
            "take the model back",
        )

    def _forget(self) -> None:
        folder = self._waiting()
        self._remember(None)
        if folder is not None and folder == training.folder_here(self.ts):
            self.window_.io.run(lambda: training.remove(folder), _ignore, _ignore)
        self._show()

    def _open_folder(self) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self._waiting())))

    # --- what to do with a model ---------------------------------------------------------------

    def show_model(self, model: Model) -> None:
        self.shown = model.info.digest
        self._show()

    def download(self, model: Model) -> None:
        def done(path: Path) -> None:
            self.window_.say(f"The model is on this computer: {path}")
            self._end()

        self._begin(f"Downloading {model.info.name}", Path(), ours=False)
        self.busy = "A model is being downloaded, and closing stops that."
        self._step(
            "Downloading the model",
            lambda: training.download(self.ts, model.info, self._tell),
            done,
            "download the model",
        )

    def delete(self, model: Model) -> None:
        where = " from OMERO, for everybody," if model.on_omero else ""
        answer = QMessageBox.question(
            self,
            "Delete a model",
            tip(
                f"Delete {model.info.name}{where} and from this computer? Outlines it "
                "made stay."
            ),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
        )
        if answer == QMessageBox.StandardButton.Yes:
            self.window_.run_io(
                lambda: training.delete(self.ts, model),
                lambda _: None if self._closed else self.refresh(),
                "delete the model",
            )

    def _attach(self) -> None:
        model = self._model()
        if model is not None:
            self._begin(f"Saving {model.info.name}", Path(), ours=False)
            self.busy = "A model is being saved on OMERO, and closing stops that."
            self._publish(model.info)

    def _run_all(self) -> None:
        self.window_.run_model(self.ts, model=self.shown)

    def _add_cellpose(self) -> None:
        dialog = show_models(self.window_)
        dialog.finished.connect(self.refresh)  # it may be there now

    def _train_again(self) -> None:
        self._again = True
        self._show()
        self.name.setFocus()

    def _outline(self) -> None:
        if self.facts is not None:
            self._annotate(self.facts.outline)

    def _annotate(self, ids: tuple[str, ...]) -> None:
        window, ts = self.window_, self.ts
        window.annotate(ts, ids=list(ids), back=lambda: window.train(ts))

    def _read(self, do: Callable[[], Any], then: Callable[[Any], None]) -> None:
        def done(result: Any) -> None:
            if not self._closed:
                then(result)

        self.window_.io.run(do, done, done)

    def _look_closer(self, annotation_id: str, at: tuple[int, int]) -> None:
        window, ts = self.window_, self.ts
        window.annotate(
            ts,
            review=True,
            ids=[annotation_id],
            at={annotation_id: at},
            back=lambda: window.train(ts),
        )

    def _copy_details(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(f"{self._message}\n\n{self._details}")

    # --- window hooks ---------------------------------------------------------------------------

    def leave(self) -> None:
        if self.busy:
            busy = self.busy.replace("closing", "leaving this page")
            answer = QMessageBox.question(
                self,
                "Leave this page",
                " ".join(filter(None, (busy, self._loss(), "Leave anyway?"))),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
                QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
        self.window_.overview(self.ts)

    def busy_reason(self) -> str:
        return " ".join(filter(None, (self.busy, self._loss())))

    def connection_changed(self) -> None:
        """Another user may not see this set, and its images are read with the old
        connection. A training goes on: its model is kept on this computer, and can be
        saved on OMERO later."""
        if needs_omero(self.ts.config) and not self.busy:
            self.window_.go_home()

    def close_page(self) -> None:
        self._closed = True
        self.clock.stop()
        self.awake.stop()
        self._stop.set()
        if self.job is not None:
            self.job.cancel()
        if self.busy and self._ours:
            self._clean_up()


# --- Small widgets -------------------------------------------------------------------------------


def _ignore(_: Any) -> None:
    return None


def _text(text: str = "", role: str = "", *, wrap: bool = True) -> QLabel:
    """Plain text, always: names and conditions can come from other people, and Qt
    would follow the links and images of a name written as HTML."""
    return wrapped(text, role) if wrap else plain(text, role)


def _row(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    row.setSpacing(8)
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch(1)
    return row


def _box(*parts: QWidget | QHBoxLayout | QVBoxLayout) -> QWidget:
    box = QWidget()
    column = QVBoxLayout(box)
    column.setContentsMargins(0, 0, 0, 12)
    column.setSpacing(12)
    for part in parts:
        if isinstance(part, QWidget):
            column.addWidget(part)
        else:
            column.addLayout(part)
    return box


def _empty(layout: Any) -> None:
    while (item := layout.takeAt(0)) is not None:
        widget = item.widget()
        if widget is not None:
            widget.hide()
            widget.deleteLater()


def _fill(button: Any, primary: bool) -> None:
    """Make a button the filled one of the page, or not."""
    button.setProperty("primary", "true" if primary else "false")
    button.style().unpolish(button)
    button.style().polish(button)


class _Command(QFrame):
    """A command to type elsewhere, with *Copy*."""

    def __init__(self, command: str) -> None:
        super().__init__()
        self.setProperty("role", "float")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 6, 8, 6)
        self.command = _text(command)
        self.command.setFont(
            QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        )
        self.command.setTextInteractionFlags(
            Qt.TextInteractionFlag.TextSelectableByMouse
        )
        layout.addWidget(self.command, 1)
        layout.addWidget(_button("Copy", self._copy, link=True))

    def _copy(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.command.text())


class _Scores(QWidget):
    """What each model found on the same test images, one bar each."""

    def __init__(self) -> None:
        super().__init__()
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setHorizontalSpacing(24)
        self.grid.setColumnStretch(1, 1)

    def show_scores(self, info: ModelInfo) -> None:
        _empty(self.grid)
        lines = [
            ("Before training", training.untrained(info)),
            ("With half of the images", info.score_half),
            (f"Trained on {count(info.trained_on, 'image')}", info.score),
        ]
        lines = [(name, counts) for name, counts in lines if counts is not None]
        if not info.score["images"]:
            lines = []
        for row, (name, counts) in enumerate(lines):
            bar = QProgressBar()
            bar.setTextVisible(False)
            bar.setFixedHeight(6)
            bar.setMaximum(max(counts["truth"], 1))
            bar.setValue(counts["matched"])
            ours = counts is info.score
            for column, widget in enumerate(
                (
                    _text(name, "strong" if ours else "", wrap=False),
                    bar,
                    _text(
                        f"{counts['matched']} of {counts['truth']} found", wrap=False
                    ),
                    _text(f"{counts['extra']} drawn, but not there", wrap=False),
                )
            ):
                self.grid.addWidget(widget, row, column)
        if lines:
            self.grid.addWidget(
                _text(
                    f"{training.learned_from(info)} Found: the outline overlaps the "
                    "one a person drew by at least half. Every model ran with the same "
                    "settings.",
                    "muted",
                ),
                len(lines),
                0,
                1,
                4,
            )


class _Models(QFrame):
    """The models of the set, newest first."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "float")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(16, 12, 16, 12)
        self.grid.setHorizontalSpacing(16)
        self.grid.setColumnStretch(1, 1)

    def show_models(
        self, models: tuple[Model, ...], shown: str, page: TrainPage
    ) -> None:
        from datetime import datetime

        _empty(self.grid)
        self.grid.addWidget(_text("Models of this set", "strong"), 0, 0, 1, 3)
        for row, model in enumerate(models, 1):
            info = model.info
            made = when(datetime.fromisoformat(info.created).astimezone())
            self.grid.addWidget(_text(info.name, wrap=False), row, 0)
            self.grid.addWidget(
                _text(
                    f"{made}, on {count(info.trained_on, 'image')}: "
                    f"{info.score['matched']} of {info.score['truth']} found",
                    "muted",
                ),
                row,
                1,
            )
            actions: list[tuple[str, Callable[[Model], None]]] = []
            if info.digest != shown:
                actions.append(("Show", page.show_model))
            if not model.here:
                actions.append(("Download", page.download))
            if page.ts.may_write:
                actions.append(("Delete", page.delete))
            buttons = QWidget()
            buttons.setProperty("role", "panel")
            layout = QHBoxLayout(buttons)
            layout.setContentsMargins(0, 0, 0, 0)
            layout.addStretch(1)
            for text, do in actions:
                button = _button(text, lambda do=do, model=model: do(model), link=True)
                button.setAccessibleName(f"{text} {info.name}")
                layout.addWidget(button)
            self.grid.addWidget(buttons, row, 2)
