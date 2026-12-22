# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*Run on all images* in the background: when each step of a run happens.

What the steps are is in :mod:`.run_model`. A run that was going on when the app ended is
remembered, so that the next start can offer to go on.
"""

from __future__ import annotations

import logging
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QTimer

from ..errors import ConnectionFailed
from ..trainingset import TrainingSet, needs_omero
from ..words import count
from .background import Background
from .run_model import Item, Run
from .settings import settings

if TYPE_CHECKING:
    from .panel import Panel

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
    store = settings()
    store.setValue("run/set", str(ts.table_id or ts.bundle_dir))
    store.setValue("run/server", server if needs_omero(ts.config) else "")
    store.setValue("run/name", ts.name)


def forget_interrupted() -> None:
    settings().remove("run")


def interrupted() -> Interrupted | None:
    store = settings()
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

    def __init__(self, panel: Panel, run: Run) -> None:
        super().__init__(panel, run.target.conn)
        self.run = run
        self.target = run.target
        self.waiting = ""  # why nothing happens now
        self.trouble = ""  # why it stopped by itself
        self.last: Item | None = None
        """The image the model labelled last, to show it without reading it again."""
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
            remember_running(self.target, self.panel.server)
            self.total = len(self.run.copying) + len(self.run.todo)
            self.changed.emit()
            self._go_on()

        self.io(self.run.start, started, self.failed)

    def failed(self, error: BaseException) -> None:
        self.panel.problem(error, "start the run")
        self.trouble = "The run could not start."
        self.finish()

    # --- the chain ---------------------------------------------------------------------

    def _go_on(self) -> None:
        """Give each worker its next step, if it is free and there is one."""
        if not self.running or self.timer.isActive():
            return
        if not self._on_model and self._loaded and not self.stopping:
            if self._seconds > SLOW and self.panel.compute.quiet_for() < QUIET:
                self._pause("Waiting while you label", 5)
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
            self.panel.problem(error, "go on with the run")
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

        self.panel.compute.run(
            lambda: self.run.outline(item), did, failed, background=True
        )

    def _saved(self, item: Item) -> None:
        self._outlined.popleft()
        self.last = item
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
        if self.running and self.panel._closing:  # noqa: SLF001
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
        return f"{text}. {sentence(more)}" if more else text

    def closing_words(self) -> str:
        return (
            f"The model has done {self.done:,} of {count(self.total, 'image')}. It can go on with "
            "the others when you open the app again."
        )

    def show_page(self) -> None:
        self.show_step(self.run.source, "run")


def run_of(panel: Panel, ts: Any) -> RunJob | None:
    """The run of the training set ``ts`` that goes on now. What it labels must not be
    opened a second time: that ends the sessions an earlier run left open."""
    job = panel.job
    if not isinstance(job, RunJob) or job.run.source is None:
        return None
    return job if job.run.source.config.identity == ts.config.identity else None


def sentence(text: str) -> str:
    return text[:1].upper() + text[1:]
