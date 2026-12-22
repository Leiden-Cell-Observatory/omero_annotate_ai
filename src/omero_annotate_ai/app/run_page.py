# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*Run on all images*: a trained model on every image of the set's container.

Before the run the page says what it covers, how well the model did on its test
images and, after trying it on three images from different conditions, how long it
takes. The run itself (:class:`RunJob`) does not need the page. Afterwards the page
says which outlines need a human eye first, and which nobody has looked at.
"""

from __future__ import annotations

import logging
import re
import shutil
import statistics
from collections import deque
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QPixmap
from qtpy.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..errors import ConnectionFailed
from ..processing.model_record import (
    ModelInfo,
    Weakest,
    outdated,
    weakest_condition,
    weakest_kept,
)
from ..rows import Row, checked_by_person, condition, unchecked
from ..trainingset import TrainingSet, needs_omero
from . import run_model, theme, training
from .account import AccountButton
from .background import Background, duration, ready_at
from .explore_cache import count_objects
from .labels import NameLabel
from .overview import (
    _bar,
    _button,
    _heading,
    _muted,
    _strong,
    _Table,
    _words,
    clock,
    condition_keys,
    count,
)
from .run_model import TRY_FIRST, Cover, Item, Run, Sample
from .save_cellprofiler import gigabytes

if TYPE_CHECKING:
    from .window import MainWindow

logger = logging.getLogger(__name__)

AHEAD = 2
"""Images read before the model needs them; more would fill the memory."""
SLOW, QUIET = 2.0, 30.0
"""When the model needs more than SLOW seconds for an image, it waits until nobody has
used a model for QUIET seconds: somebody outlining would wait for it at every click."""
FAILURES = 3
"""Images in a row the model may fail on before the run stops by itself."""


# --- A run that was cut off -------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Interrupted:
    """A run that was still going when the app ended."""

    ref: int | Path
    server: str
    words: str


def remember_running(ts: TrainingSet, server: str) -> None:
    """Note in the settings that a run goes on, so the next start can offer it."""
    store = theme.settings()
    store.setValue("run/set", str(ts.table_id or ts.bundle_dir))
    store.setValue("run/server", server if needs_omero(ts.config) else "")
    store.setValue("run/name", ts.name)


def forget_interrupted() -> None:
    theme.settings().remove("run")


def interrupted() -> Interrupted | None:
    store = theme.settings()
    ref, server = str(store.value("run/set", "")), str(store.value("run/server", ""))
    if not ref:
        return None
    return Interrupted(
        int(ref) if ref.isdigit() else Path(ref),  # a set's folder is a full path
        server,
        f"The model was not done with {store.value('run/name', '')} when the app was "
        "closed.",
    )


# --- The run in the background ------------------------------------------------------------


class RunJob(Background):
    """Drives a :class:`Run`: reads and saves on the IO worker while the model works on
    the compute worker, at most :data:`AHEAD` images at a time in memory."""

    def __init__(self, window: MainWindow, run: Run) -> None:
        super().__init__(window, run.target.conn)
        self.run = run
        self.target = run.target
        self.last: deque[Item] = deque(maxlen=TRY_FIRST)
        self.waiting = ""  # why nothing happens now
        self.trouble = ""  # why it stopped by itself
        self._loaded: deque[Item] = deque()
        self._outlined: deque[tuple[Item, BaseException | None]] = deque()
        self._on_io = False
        self._on_model = False
        self._failures = 0
        self._waits = 0
        self._seconds = 0.0
        self.timer = QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self._go_on)

    def use(self, conn: Any) -> None:
        super().use(conn)
        for ts in (self.run.target, self.run.source):
            if ts is not None:
                ts.conn = ts.image_source.conn = conn
        self._go_on()

    def begin(self) -> None:
        def started(_: None) -> None:
            remember_running(self.target, self.window_.server)
            self.total = len(self.run.copying) + len(self.run.todo)
            self.changed.emit()
            self._go_on()

        self.io(self.run.start, started, self.failed)

    def failed(self, error: BaseException) -> None:
        self.window_.problem(error, "start the run")
        self.trouble = "The run could not start."
        self.finish()

    # --- the chain ---------------------------------------------------------------------

    def _go_on(self) -> None:
        """Give each worker its next step, if it is free and there is one."""
        if not self.running or self.timer.isActive():
            return
        if not self._on_model and self._loaded and not self.stopping:
            if self._seconds > SLOW and self.window_.compute.quiet_for() < QUIET:
                self._pause("Waiting while you outline", 5)
            else:
                self._outline(self._loaded.popleft())
        if self._on_io:
            return
        run = self.run
        if self._outlined:
            item, error = self._outlined[0]
            if error is None:
                self._step(lambda: run.save(item), lambda _: self._saved(item))
            else:
                self._step(
                    lambda: run.give_back(item, error), lambda _: self._given_back()
                )
        elif run.copying and not self.stopping:
            self._step(run.copy_next, lambda _: self._copied())
        elif run.todo and not self.stopping:
            if len(self._loaded) + self._on_model < AHEAD:
                self._step(run.load, self._read)
        elif not self._on_model and (self.stopping or not self._loaded):
            self._step(lambda: run.end(stopped=self.stopping), lambda _: self.finish())

    def _step(self, fn: Callable[[], Any], done: Callable[[Any], None]) -> None:
        self._on_io = True

        def did(value: Any) -> None:
            self._on_io, self._waits, self.waiting = False, 0, ""
            done(value)
            self._go_on()

        def failed(error: BaseException) -> None:
            self._on_io = False
            if isinstance(error, ConnectionFailed):
                # Overnight a server may restart: nothing is lost by waiting.
                self._waits += 1
                self._pause(
                    "OMERO does not answer; trying again. If this stays, log in again",
                    min(5 * 2**self._waits, 60),
                )
                return
            logger.error("The run stopped", exc_info=error)
            self.window_.problem(error, "go on with the run")
            self.trouble = "The run stopped because of an error."
            self.finish()

        self.io(fn, did, failed)

    def _pause(self, why: str, seconds: int) -> None:
        self.waiting = why
        self.timer.start(seconds * 1000)
        self.changed.emit()

    def _copied(self) -> None:
        self.total = self.done + 1 + len(self.run.copying) + len(self.run.todo)
        self.one_done()

    def _read(self, item: Item | None) -> None:
        if item is None:  # done elsewhere, or not readable (now)
            left = len(self.run.todo) + len(self._loaded) + len(self._outlined)
            self.total = self.done + left + self._on_model
            self.changed.emit()
        else:
            self._loaded.append(item)

    def _outline(self, item: Item) -> None:
        self._on_model, self.waiting = True, ""

        def did(_: None) -> None:
            self._on_model, self._failures = False, 0
            self._seconds = item.seconds
            self._outlined.append((item, None))
            self._go_on()

        def failed(error: BaseException) -> None:
            self._on_model = False
            self._failures += 1
            if self._failures == FAILURES:
                self.trouble = (
                    f"The run stopped: the model failed on {FAILURES} images in a row. "
                    f"{error}"
                )
                self.stopping = True
            self._outlined.append((item, error))
            self._go_on()

        self.window_.compute.run(
            lambda: self.run.outline(item), did, failed, background=True
        )

    def _saved(self, item: Item) -> None:
        self._outlined.popleft()
        self.last.append(item)
        self.one_done()

    def _given_back(self) -> None:
        self._outlined.popleft()
        self.total -= 1
        self.changed.emit()

    # --- stopping -----------------------------------------------------------------------

    def stop(self) -> None:
        """Stop after the image the model is working on."""
        super().stop()
        self.timer.stop()
        self._go_on()

    def close(self) -> None:
        if self.running and self.window_._closing:  # noqa: SLF001
            waiting = [item for item, error in self._outlined if error is None]

            def end() -> None:
                try:
                    for item in waiting:
                        self.run.save(item)
                finally:
                    self.run.end(stopped=True)

            self.io(end, lambda _: None, lambda _: None)
        elif self.running:
            forget_interrupted()
        self.timer.stop()
        super().close()

    # --- words ----------------------------------------------------------------------------

    def words(self) -> str:
        if self.stopping:
            return "Stopping after the image the model is working on"
        text = f"Running on {self.target.name}: {self.done:,} of {count(self.total, 'image')}"
        more = self.waiting or self.left_words()
        return f"{text}. {_sentence(more)}" if more else text

    def closing_words(self) -> str:
        return (
            f"The model has done {self.done:,} of {count(self.total, 'image')}. It can go on with "
            "the others when you open the app again."
        )

    def show_page(self) -> None:
        self.window_.run_model(self.target)


# --- What the page reads ------------------------------------------------------------------


@dataclass
class Found:
    """What there is to choose from: the first set, its models, earlier runs."""

    source: TrainingSet | None
    models: list[ModelInfo]
    earlier: list[run_model.Earlier]


@dataclass
class Plan:
    """One model and the set its outlines go into, planned or made already."""

    target: TrainingSet
    info: ModelInfo | None
    settings: dict[str, Any]
    cover: Cover
    learned: set[str]
    tested: set[str]
    weakest: Weakest = field(default_factory=Weakest)
    verdict: str = ""
    usable: bool = True
    old: str = ""
    tried: list[Item] = field(default_factory=list[Item])
    path: Path | None = None

    @property
    def planned(self) -> bool:
        return run_model.is_planned(self.target)

    @property
    def left(self) -> int:
        cover = self.cover
        return len(cover.for_model) + len(cover.by_hand) + len(cover.left_out)

    def __post_init__(self) -> None:
        self.trying = self.planned and bool(self.cover.for_model)


def find(ts: TrainingSet) -> Found:
    """Read what the page needs to know about ``ts``, either set (IO worker)."""
    ts.refresh(sessions=True)
    source: TrainingSet | None = ts
    if run_model.outlined_in(ts.config) is not None:
        try:
            source = run_model.open_first(ts)
        except Exception:  # noqa: BLE001 - deleted, or in another group: said on the page
            logger.warning("The first set of %s did not open", ts.name, exc_info=True)
            source = None
    models: list[ModelInfo] = []
    if source is not None:
        models = run_model.models_of(source)
    earlier = [] if source is not ts else run_model.earlier_runs(ts)
    return Found(source, models, earlier)


def make_plan(ts: TrainingSet, found: Found, info: ModelInfo | None) -> Plan:
    """What a run with ``info`` does; goes on with the set it has already (IO worker).

    Raises:
        ModelError: The app cannot run this model on these images.
    """
    source = found.source
    if run_model.outlined_in(ts.config) is not None:
        target = ts
    else:
        assert source is not None and info is not None
        earlier = next((e for e in found.earlier if e.digest == info.digest), None)
        if earlier is not None:
            target = run_model.open_like(ts, earlier.ref)
        else:
            settings = run_model.run_settings(info, ts.config)
            target = run_model.plan(
                ts, settings, [e.config.name for e in found.earlier]
            )
    settings = target.config.own_extension()["run"]
    plan = Plan(target, info, settings, run_model.cover(target, source), set(), set())
    plan.weakest = weakest_kept(target.config)
    if info is not None:
        plan.learned, plan.tested = run_model.used_by(info, target.rows)
        plan.weakest = weakest_condition(info)
        plan.verdict, plan.usable = training.verdict(info)
        plan.old = outdated(info, source.units()) if source is not None else ""
    return plan


# --- The page -----------------------------------------------------------------------------


class RunPage(QWidget):
    """See the module; ``ts`` is the first set or the one over all images, ``model``
    the digest of the model to choose."""

    def __init__(
        self, window: MainWindow, ts: Any, *, go_on: bool = False, model: str = ""
    ) -> None:
        super().__init__()
        self.window_ = window
        self.ts: TrainingSet = ts
        self.found: Found | None = None
        self.plan: Plan | None = None
        self.job: RunJob | None = None
        self._go_on = go_on
        self._wanted = model
        self._closed = False
        self._asked = 0  # answers about a model chosen earlier are dropped

        top = QFrame()
        top.setProperty("role", "bar-top")
        bar = QHBoxLayout(top)
        bar.setContentsMargins(8, 8, 12, 8)
        self.back = _button("Sets", window.go_home, link=True)
        self.name = NameLabel(ts.name)
        bar.addWidget(self.back)
        bar.addWidget(self.name, 1)
        self.account = AccountButton(window)
        bar.addWidget(self.account)

        self.summary = QLabel("Reading the set")
        self.summary.setProperty("role", "title")
        self.progress = _bar()
        self.progress.setAccessibleName("How far the run is")
        self.progress.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.news = _words()
        self.model = QComboBox()
        self.model.setAccessibleName("Model")
        self.model.currentIndexChanged.connect(self._model_chosen)
        self.model_name = _strong("Model")
        self.score = _muted("")
        model_line = QHBoxLayout()
        model_line.setSpacing(12)
        model_line.addWidget(self.model_name)
        model_line.addWidget(self.model)
        model_line.addWidget(self.score, 1)
        self.warning = _words()

        self.run = _button("", self.start_run)
        self.stop = _button("Stop", self.stop_run)
        self.check = _button("", self.check_all)
        self.one = _button("One by one", self.check_one_by_one)
        self.correct = _button("", self.correct_marked)
        self.save = _button("Save for CellProfiler", self._save)
        self.over = _button("Overview", self._overview)
        self.again = _button("Try again", self._try)
        self.train = _button("Train a model", lambda: window.train(self.ts))
        actions = QHBoxLayout()
        actions.setSpacing(8)
        for button in (
            self.run,
            self.again,
            self.train,
            self.stop,
            self.correct,
            self.check,
            self.one,
            self.save,
            self.over,
        ):
            button.hide()
            actions.addWidget(button)
        self.cost = _muted("")
        actions.addWidget(self.cost, 1)

        self.pictures = QWidget()
        self.shown = QHBoxLayout(self.pictures)
        self.shown.setContentsMargins(0, 0, 0, 0)
        self.shown.setSpacing(12)

        self.first = QWidget()
        first = QVBoxLayout(self.first)
        first.setContentsMargins(0, 8, 0, 0)
        first.setSpacing(12)
        first.addLayout(_heading("Look at first"))
        self.groups = _Table(stretch=(3, 1, 1, 0))
        first.addWidget(self.groups)
        self.sampled = _words()

        self.key = QComboBox()
        self.key.setAccessibleName("Compare the images by")
        self.key.currentIndexChanged.connect(lambda _: self._show())
        self.split = QWidget()
        split = QVBoxLayout(self.split)
        split.setContentsMargins(0, 8, 0, 0)
        split.setSpacing(12)
        head = QHBoxLayout()
        head.setSpacing(12)
        self.by = _strong("")
        head.addWidget(self.by)
        head.addWidget(self.key)
        head.addStretch(1)
        self.conditions = _Table(stretch=(1, 1, 1, 1, 1, 1))
        split.addLayout(head)
        self.weak = _words()  # right above the counts it is about
        split.addWidget(self.weak)
        split.addWidget(self.conditions)
        self.failures = _words()

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(48, 28, 48, 24)
        column.setSpacing(12)
        column.addWidget(self.summary)
        column.addWidget(self.progress)
        column.addWidget(self.news)
        column.addLayout(model_line)
        column.addWidget(self.warning)
        column.addLayout(actions)
        column.addWidget(self.failures)
        column.addSpacing(8)
        column.addWidget(self.pictures)
        column.addWidget(self.first)
        column.addWidget(self.sampled)
        column.addWidget(self.split)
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
        for widget in (
            self.progress,
            self.model_name,
            self.model,
            self.pictures,
            self.first,
            self.split,
        ):
            widget.hide()
        self._bind()

    # --- reading -------------------------------------------------------------------------

    def _bind(self) -> None:
        """Show the run that goes on now, if it is about this set."""
        job = self.window_.job
        if not isinstance(job, RunJob):
            return
        mine = run_model.set_id(self.ts.config)
        if job.target is self.ts or run_model.outlined_in(job.target.config) == mine:
            self.job = job
            job.changed.connect(self._show)
            job.ended.connect(self._ended)

    def refresh(self) -> None:
        """Read the set, its models and the earlier runs again."""
        if self.job is not None:
            self.ts = self.job.target
        self._asked += 1
        asked = self._asked

        def found(result: Found) -> None:
            if self._closed or asked != self._asked:
                return
            self.found = result
            self._fill_models(result)

        def failed(_: BaseException) -> None:
            if not self._closed:
                self.summary.setText("The set could not be read")

        if self.job is not None:
            self._show()
            return
        self.window_.run_io(lambda: find(self.ts), found, "read the set", failed)

    def _fill_models(self, found: Found) -> None:
        used = self.ts.config.own_extension().get("run", {}).get("digest")
        models = [m for m in found.models if used in (None, m.digest)]
        self.model.blockSignals(True)
        self.model.clear()
        for info in models:
            made = clock(datetime.fromisoformat(info.created).astimezone())
            self.model.addItem(f"{info.name}, {_found_words(info)}, {made}", info)
        # The one asked for, else the newest that can be used.
        digests = [m.digest for m in models]
        usable = [m.digest for m in models if training.verdict(m)[1]]
        chosen = next((d for d in (self._wanted, *usable) if d in digests), None)
        self.model.setCurrentIndex(0 if chosen is None else digests.index(chosen))
        self.model.blockSignals(False)
        self.model_name.setVisible(bool(models))
        self.model.setVisible(bool(models))
        self.model.setEnabled(len(models) > 1)
        if models or used is not None:
            self._model_chosen()
            return
        self.summary.setText("No model yet")
        self.news.say(
            "Train a model on this set first. It can then outline every image of the "
            "set's dataset or plate, also the ones nobody outlined by hand."
        )
        self.train.show()
        self._make_primary(self.train)
        self.over.show()

    def _model_chosen(self) -> None:
        """Plan the run with the chosen model, then try it."""
        found = self.found
        if found is None:
            return
        info: ModelInfo | None = self.model.currentData()
        self._drop_plan()
        self._asked += 1
        asked = self._asked
        self.summary.setText("Looking which images there are")
        for widget in (
            self.run,
            self.again,
            self.train,
            self.pictures,
            self.first,
            self.check,
        ):
            widget.hide()
        self.score.setText(training.sentence(info) if info is not None else "")
        self.cost.setText("")

        def planned(plan: Plan) -> None:
            if self._closed or asked != self._asked:
                run_model.forget_plan(plan.target)
                return
            self.plan = plan
            self._show()
            if plan.trying:
                self._try()
            elif self._go_on and plan.left:
                self._go_on = False
                self.start_run()
            else:
                self._count_objects(plan.target)
            if self._focus_next:  # the progress bar had it
                self._focus_next = False
                (self.run if self.check.isHidden() else self.check).setFocus()

        def failed(error: BaseException) -> None:
            if not self._closed and asked == self._asked:
                self.summary.setText("This model cannot be used here")

        self.window_.run_io(
            lambda: make_plan(self.ts, found, info),
            planned,
            "see which images there are",
            failed,
        )

    def _count_objects(self, target: TrainingSet) -> None:
        """Count what a colleague's run found, in short jobs."""
        rows = target.units()

        def counted(left: list[Row]) -> None:
            if left and not self._closed and self.job is None:
                count_some(left)
            elif not self._closed:
                self._show()

        def count_some(left: Sequence[Row]) -> None:
            self.window_.io.run(
                lambda: count_objects(target, left), counted, lambda _: None
            )

        if any(r.n_objects is None and r.processed for r in rows):
            count_some(rows)

    def _drop_plan(self) -> None:
        if self.plan is not None and self.job is None:
            run_model.forget_plan(self.plan.target)
        self.plan = None

    # --- trying the model -------------------------------------------------------------------

    def _try(self) -> None:
        """Download the model if needed, and outline three images with it."""
        plan = self.plan
        if plan is None or plan.info is None:
            return
        info, asked = plan.info, self._asked
        self.again.hide()
        self.cost.setText("Getting the model ready")
        keys = run_model.first_to_try(
            plan.target.rows,
            plan.cover.for_model,
            plan.target.config.split.seed or 0,
            plan.weakest.condition,
        )
        rows = {r.annotation_id: r for r in plan.target.rows}
        done = {i.id for i in plan.tried}
        left = deque(k for k in keys if k not in done)

        def gone() -> bool:
            return self._closed or asked != self._asked

        def failed(error: BaseException) -> None:
            if not gone():
                self.window_.problem(error, "try the model")
                self.cost.setText("The model could not be tried.")
                self.again.show()

        def next_one() -> None:
            if gone():
                return
            if not left:
                plan.trying = False
                self._show()
                (self.run if plan.usable else self.train).setFocus()
                return
            self.cost.setText(
                f"Trying the model on {TRYING[len(keys) - len(left)]} of {len(keys)} "
                "images"
            )
            row = rows[left[0]]
            self.window_.io.run(
                lambda: run_model.read_to_try(
                    plan.target, row, plan.settings["channel"]
                ),
                outline,
                failed,
            )

        def outline(item: Item) -> None:
            path = plan.path
            if gone() or path is None:
                return
            self.window_.compute.run(
                lambda: run_model.outline(
                    self.window_.models, plan.settings, path, item
                ),
                outlined,
                not_outlined,
                background=True,
            )

        def not_outlined(error: BaseException) -> None:
            left.popleft()
            if left or plan.tried:  # one odd image does not say much
                next_one()
            else:
                failed(error)

        def outlined(item: Item) -> None:
            if gone():
                return
            left.popleft()
            plan.tried.append(item)
            self._show_pictures(plan.tried, plan.target)
            next_one()

        self._get_model(plan, info, next_one, failed)

    def _get_model(
        self,
        plan: Plan,
        info: ModelInfo,
        then: Callable[[], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        """Have the model's file on this computer, then go on with ``then``."""

        def progress(done: int, size: int) -> None:  # on the IO worker
            if self._closed:
                raise ConnectionFailed("The page was closed")

        def there(path: Path) -> None:
            plan.path = path
            if not self._closed:
                then()

        source = self.found.source if self.found is not None else None
        self.window_.io.run(
            lambda: run_model.fetch_model(source or plan.target, info, progress),
            there,
            failed,
        )

    # --- running ----------------------------------------------------------------------------

    def start_run(self) -> None:
        plan, found = self.plan, self.found
        if plan is None or found is None or self.window_.busy_with_job():
            return
        if plan.info is None:
            return
        self.run.setEnabled(False)

        def ready() -> None:
            assert plan.path is not None
            job = RunJob(
                self.window_,
                Run(
                    plan.target,
                    found.source,
                    plan.settings,
                    plan.path,
                    self.window_.models,
                    plan.tried,
                ),
            )
            self.window_.start_job(job)
            self.ts = plan.target
            self._bind()
            self.window_._show_job()  # noqa: SLF001 - this page is about it
            self._show()
            self.progress.setFocus()  # not Stop: Space pressed once more would stop it

        def failed(error: BaseException) -> None:
            if not self._closed:
                self.run.setEnabled(True)
                self.window_.problem(error, "get the model")

        if plan.path is None:
            self._get_model(plan, plan.info, ready, failed)
        else:
            ready()

    def stop_run(self) -> None:
        if self.job is not None:
            self.job.stop()

    def _ended(self) -> None:
        job, self.job = self.job, None
        if job is None or self._closed:
            return
        self.ts = job.target
        self._focus_next = True
        self._failed_images = dict(job.run.failed)
        self._trouble = job.trouble
        self.refresh()

    _failed_images: dict[str, str] = {}
    _trouble = ""
    _focus_next = False

    # --- showing ------------------------------------------------------------------------------

    def _show(self) -> None:
        if self._closed:
            return
        plan, job = self.plan, self.job
        target = job.target if job is not None else plan.target if plan else None
        if target is None:
            return
        rows = target.units()
        if self.name.text() != target.name or not self.key.count():
            self.name.setText(target.name)
            self._fill_keys(condition_keys(rows, target.config))
        done = [r for r in rows if r.processed and not r.excluded]
        left = plan.left if plan is not None else 0
        planned = plan is not None and plan.planned and job is None
        self.run.hide()
        self.stop.setVisible(job is not None)
        self.stop.setEnabled(job is not None and not job.stopping)
        self.model.setEnabled(job is None and self.model.count() > 1)
        self.again.setVisible(False)
        self.train.setVisible(planned and plan is not None and not plan.usable)
        self.correct.hide()
        self.split.show()
        self.progress.setVisible(not planned)
        self.over.setVisible(not planned and job is None)
        self.save.setVisible(bool(done) and job is None)
        self._make_primary(None)
        if job is not None:
            self._show_running(job)
        elif plan is not None:
            may = not target.read_only
            open_ = unchecked(rows, target.config, run_model.looked_at(target))
            self.check.setText(f"Check at a glance ({len(open_):,})")
            for button in (self.check, self.one):
                button.setVisible(may and not planned and bool(open_))
            self.run.setVisible(may and bool(left) and plan.info is not None)
            self.run.setEnabled(not plan.trying)
            marked = run_model.marked(target) if may and not planned else []
            self.correct.setText(f"Correct {count(len(marked), 'marked image')}")
            self.correct.setVisible(bool(marked))
            if planned:
                self._show_before(plan)
            else:
                self._show_after(plan, rows, len(open_), len(marked))
            untried = left > len(self._failed_images)
            self._make_primary(
                self.train
                if planned and not plan.usable
                else self.run
                if untried and may and plan.usable
                else self.check
                if len(open_) > len(marked)
                else self.correct
            )
        if planned and plan is not None:
            self._show_cover(plan)
            self.weak.say("")
        else:
            self._show_conditions(target)
            self._show_weak(target, rows)
        self._show_first(target, planned)
        self._show_failures(rows, job)

    def _fill_keys(self, keys: list[str]) -> None:
        """The first set may have been drawn from one condition only, so the choice
        comes from the images of the run."""
        chosen = self.key.currentText()
        self.key.blockSignals(True)
        self.key.clear()
        self.key.addItems(keys)
        self.key.setCurrentIndex(max(self.key.findText(chosen), 0))
        self.key.blockSignals(False)
        self.key.setVisible(len(keys) > 1)
        self.by.setText("By" if len(keys) > 1 else f"By {keys[0]}" if keys else "")
        self.by.setVisible(bool(keys))

    def _make_primary(self, chosen: QWidget | None) -> None:
        for button in (self.run, self.correct, self.check, self.train):
            button.setProperty("primary", "true" if button is chosen else "false")
            button.style().unpolish(button)
            button.style().polish(button)

    def _show_before(self, plan: Plan) -> None:
        cover = plan.cover
        n = len(cover.for_model)
        self.summary.setText(f"{count(n, 'image')} to outline with this model")
        by_hand, out = len(cover.by_hand), len(cover.left_out)
        said: list[str] = []
        if by_hand:
            said.append(
                f"{count(by_hand, 'image')} outlined by a person "
                f"{'is' if by_hand == 1 else 'are'} copied as "
                f"{'it is' if by_hand == 1 else 'they are'}"
            )
        if out:
            said.append(f"{count(out, 'image')} left out by a person stay left out")
        text = _sentence("; ".join(said)) + ". " if said else ""
        self.news.say(
            f"{text}The outlines go into a new set, {plan.target.name}, so they never "
            "end up in the training data."
        )
        self._show_warnings(plan, plan.weakest.words)
        self.run.setText(f"Run on {count(n, 'image')}")
        if not plan.trying:
            self._show_cost(plan)

    def _show_weak(self, target: TrainingSet, rows: Sequence[Row]) -> None:
        """What the model does worse under one condition, for as long as nobody has
        checked its outlines there: it can pass for an effect of the condition."""
        weakest = weakest_kept(target.config)
        concerns = weakest.concerns(
            unchecked(rows, target.config, run_model.looked_at(target))
        )
        self.weak.say(weakest.words if concerns else "", muted=False)

    def _show_warnings(self, plan: Plan, weak: str = "") -> None:
        said = [plan.verdict, weak, plan.old]
        if plan.info is not None and not run_model.scored_with_settings(plan.info):
            said.append(
                "The record of this model does not say which settings it was tested "
                "with, so it runs with the standard ones."
            )
        self.warning.say(" ".join(s for s in said if s), muted=False)

    def _show_cost(self, plan: Plan) -> None:
        """Time and disk space, from the images tried."""
        tried = plan.tried
        n = len(plan.cover.for_model)
        if not tried:
            return
        # The first image also waited for the model to load.
        pace = statistics.fmean(i.seconds for i in tried[1:] or tried)
        seconds = pace * max(n - len(tried), 0)
        local = plan.target.is_local
        needed = run_model.space(tried, n + len(plan.cover.by_hand), local)
        free = shutil.disk_usage(plan.target.home).free
        text = f"{_sentence(duration(seconds))}, at {pace:.1f} seconds an image"
        if local:
            text += f", ready {ready_at(seconds)}."
        else:  # not measured: nothing is saved before the run
            text += (
                " for the model. Saving on OMERO takes longer than that when the model "
                "is fast; the time left shows after the first images."
            )
        text += (
            f" Takes {gigabytes(needed)} on this computer; {gigabytes(free)} is free."
        )
        if needed > free * 0.9:
            text += " Free some space first."
            self.run.setEnabled(False)
        self.cost.setText(text)

    def _show_running(self, job: RunJob) -> None:
        for widget in (self.check, self.save, self.over):
            widget.hide()
        self.warning.say("")
        self.news.say(
            "You can work on something else in the app meanwhile. "
            + (
                "The computer does not go to sleep."
                if job.stays_awake
                else "Keep the computer awake."
            )
        )
        self.summary.setText(f"{job.done:,} of {count(job.total, 'image')} so far")
        self.progress.setMaximum(max(job.total, 1))
        self.progress.setValue(job.done)
        self.cost.setText(
            "Stopping after the image the model is working on"
            if job.stopping
            else job.waiting or _sentence(job.left_words())
        )
        if job.last:
            self._show_pictures(job.last, job.target)

    def _show_after(
        self, plan: Plan, rows: Sequence[Row], open_: int, marked: int
    ) -> None:
        done = sum(r.processed for r in rows)
        out = sum(r.excluded for r in rows)
        self.summary.setText(
            f"{done - out:,} of {count(len(rows), 'image')} outlined"
            + (f", {out:,} left out by a person" if out else "")
        )
        self.progress.setMaximum(max(len(rows), 1))
        self.progress.setValue(done)
        said = [self._trouble] if self._trouble else []
        if marked:
            said.append(f"{count(marked, 'image')} you marked still to correct.")
        if plan.target.read_only:
            said.append("You can look at these outlines, but not change this set.")
        if open_:
            said.append(
                f"Nobody has checked the outlines of {count(open_, 'image')} yet."
            )
        elif done:
            said.append("A person has checked all outlines.")
        if plan.left and plan.info is None:
            said.append(
                "The model that outlined this set is no longer with the first set, so "
                "the other images stay open."
            )
        self.news.say(" ".join(said))
        self._show_warnings(plan)
        self.run.setText(f"Continue with {count(plan.left, 'image')}")
        self.cost.setText("")
        self.pictures.hide()

    def _show_cover(self, plan: Plan) -> None:
        """Before: what happens to the images of each condition."""
        key, cover = self.key.currentText(), plan.cover
        table = self.conditions
        table.clear()
        table.add(
            *(
                _muted(text)
                for text in (
                    "",
                    "Images",
                    "By the model",
                    "Copied from people",
                    "Model learned from",
                    "Model tested on",
                )
            )
        )
        for name, rows in _by_condition(plan.target.units(), key):
            ids = {r.annotation_id for r in rows}
            table.add(
                NameLabel(name),
                *(
                    QLabel(str(number)) if number else _muted("none")
                    for number in (
                        len(ids),
                        len(ids.intersection(cover.for_model)),
                        len(ids.intersection(cover.by_hand)),
                        len(ids & plan.learned),
                        len(ids & plan.tested),
                    )
                ),
            )

    def _show_conditions(self, target: TrainingSet) -> None:
        """During and after: what was found in each condition, and what is checked."""
        key = self.key.currentText()
        checked = checked_by_person(target.config, run_model.looked_at(target))
        table = self.conditions
        table.clear()
        table.add(
            *(
                _muted(text)
                for text in (
                    "",
                    "Outlined",
                    "Objects an image",
                    "No objects",
                    "Checked",
                )
            )
        )
        for name, rows in _by_condition(target.units(), key):
            done = [r for r in rows if r.processed and not r.excluded]
            counts = [r.n_objects for r in done if r.n_objects is not None]
            middle = f"{statistics.median(counts):g} (median)" if counts else ""
            table.add(
                NameLabel(name),
                QLabel(f"{len(done):,} of {len(rows):,}"),
                QLabel(middle),
                QLabel(str(counts.count(0)) if counts else ""),
                QLabel(
                    f"{sum(checked(r) for r in done)} of {len(done)}" if done else ""
                ),
            )

    def _show_first(self, target: TrainingSet, planned: bool) -> None:
        """The outlines that need a human eye most."""
        plan = self.plan
        groups = (
            []
            if planned
            else run_model.look_first(
                target.units(),
                target.config,
                self.key.currentText(),
                plan.weakest.condition if plan is not None else None,
            )
        )
        sample = (
            None if planned or self.job is not None else run_model.random_sample(target)
        )
        self.first.setVisible(bool(groups) or sample is not None)
        self.sampled.say(_sample_words(sample), muted=False)
        self.groups.clear()
        open_ = {
            r.annotation_id
            for r in unchecked(target.rows, target.config, run_model.looked_at(target))
        }
        for group in groups:
            left = [i for i in group.ids if i in open_]
            button = _button(
                "Check", lambda ids=left, why=group.why: self._glance(ids, why)
            )
            button.setAccessibleName(f"Check: {group.why}")
            button.setVisible(bool(left) and not target.read_only)
            self.groups.add(
                NameLabel(group.why),
                QLabel(count(len(group.ids), "image")),
                _muted(f"{len(left)} not checked" if left else "all checked"),
                button,
            )
        if sample is not None:
            self._show_sample(sample, may=not target.read_only)

    def _show_sample(self, sample: Sample, *, may: bool) -> None:
        """How good the outlines are on the whole, from images drawn at random."""
        why, left = "Drawn at random, to judge the whole run by", sample.unchecked
        button = _button("Check", lambda: self._glance(left, why))
        button.setAccessibleName(f"Check: {why}")
        button.setVisible(bool(left) and may)
        self.groups.add(
            _strong(why),
            QLabel(count(len(sample.ids), "image")),
            _muted(f"{len(left)} not checked" if left else "all checked"),
            button,
        )

    def _show_failures(self, rows: Sequence[Row], job: RunJob | None) -> None:
        failed = job.run.failed if job is not None else self._failed_images
        names = {r.annotation_id: r.image_name for r in rows}
        shown = [f"{names.get(k, k)}: {why}" for k, why in list(failed.items())[:5]]
        more = f"\nand {len(failed) - 5} more" if len(failed) > 5 else ""
        self.failures.say(
            f"{count(len(failed), 'image')} could not be outlined:\n"
            + "\n".join(shown)
            + more
            if failed
            else "",
            muted=False,
        )

    def _show_pictures(self, items: Iterable[Item], target: TrainingSet) -> None:
        while (old := self.shown.takeAt(0)) is not None:
            widget = old.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        rows = {r.annotation_id: r for r in target.rows}
        for item in items:
            words = [item.name, count(item.n_objects, "object")]
            if self.key.currentText():
                words.insert(1, condition(rows[item.id], self.key.currentText()))
            self.shown.addWidget(
                _picture(item.picture, ", ".join(w for w in words if w))
            )
        self.shown.addStretch(1)
        self.pictures.show()

    # --- going on -----------------------------------------------------------------------------

    def check_all(self) -> None:
        """Check what nobody has checked, many side by side."""
        self._glance(self._unchecked(), "Outlines nobody has checked")

    def check_one_by_one(self) -> None:
        self._open(self._unchecked())

    def correct_marked(self) -> None:
        """What was marked at a glance, now or another day."""
        self._open(run_model.marked(self._target()))

    def _open(self, ids: list[str]) -> None:
        target, window = self._target(), self.window_
        window.annotate(
            target,
            review=True,
            ids=ids,
            back=lambda: window.run_model(target),
        )

    def _target(self) -> TrainingSet:
        """The set over all images."""
        if self.job is not None:
            return self.job.target
        return self.ts if self.plan is None else self.plan.target

    def _unchecked(self) -> list[str]:
        """What needs a human eye most first, then condition by condition."""
        target, key = self._target(), self.key.currentText()
        weak = self.plan.weakest.condition if self.plan is not None else None
        rows = unchecked(target.rows, target.config, run_model.looked_at(target))
        rows.sort(
            key=lambda r: (condition(r, key) if key else "", _in_order(r.image_name))
        )
        ids = [r.annotation_id for r in rows]
        groups = run_model.look_first(target.units(), target.config, key, weak)
        first = [i for g in groups for i in g.ids if i in ids]
        return list(dict.fromkeys([*first, *ids]))

    def _glance(self, ids: Sequence[str], title: str) -> None:
        from .glance import GlancePage

        target, window = self._target(), self.window_
        page = GlancePage(
            window,
            target,
            ids,
            title=title,
            key=self.key.currentText(),
            back=lambda: window.run_model(target),
        )
        window.show_page(page)

    def _save(self) -> None:
        if self.plan is not None:
            self.window_.save_for_cellprofiler(self.plan.target)

    def _overview(self) -> None:
        self.window_.overview(self.ts if self.plan is None else self.plan.target)

    # --- window hooks ----------------------------------------------------------------------------

    def connection_changed(self) -> None:
        if not needs_omero(self.ts.config) or self.job is not None:
            self.account.refresh()
        else:
            self.window_.go_home()

    def close_page(self) -> None:
        self._drop_plan()
        self._closed = True


TRYING = ("the first", "the second", "the third")


def _sentence(text: str) -> str:
    return text[:1].upper() + text[1:]


def _sample_words(sample: Sample | None) -> str:
    if sample is None or sample.unchecked:
        return ""
    low, high = sample.of_100()
    return (
        f"Of {count(len(sample.ids), 'image')} drawn at random, a person corrected "
        f"{sample.corrected or 'none'}. Of every 100 images the model outlined, "
        f"between {low} and {high} are likely to need correcting (95% confidence)."
    )


def _in_order(name: str) -> list[tuple[int, str]]:
    """Sorts names as people do: image 2 before image 11."""
    return [
        (int(part), "") if part.isdecimal() else (-1, part)
        for part in re.split(r"(\d+)", name)
    ]


def _found_words(info: ModelInfo) -> str:
    score = info.score
    if not score["images"]:
        return "not tested"
    return f"{score['matched']} of {score['truth']} found"


def _by_condition(rows: Sequence[Row], key: str) -> list[tuple[str, list[Row]]]:
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(condition(row, key) if key else "All images", []).append(row)
    return sorted(groups.items())


def _picture(jpeg: bytes, caption: str) -> QWidget:
    """An outlined image with a line below it."""
    box = QWidget()
    column = QVBoxLayout(box)
    column.setContentsMargins(0, 0, 0, 0)
    column.setSpacing(4)
    image = QLabel()
    pixmap = QPixmap()
    pixmap.loadFromData(jpeg)
    image.setPixmap(
        pixmap.scaled(
            340,
            340,
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
    )
    image.setAccessibleName(caption)
    words = NameLabel(caption, "muted")
    words.setMaximumWidth(340)
    column.addWidget(image)
    column.addWidget(words)
    return box
