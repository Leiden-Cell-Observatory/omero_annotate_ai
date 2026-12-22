# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Work that takes minutes or hours and goes on while other pages are shown.

A :class:`Background` is a chain of small steps on the window's workers, so whatever
the user does in between waits for one step at most. The window runs one at a time and
shows it as a line at the bottom of every page (:class:`JobLine`); the computer does
not go to sleep meanwhile (:class:`Awake`).
"""

from __future__ import annotations

import contextlib
import ctypes
import logging
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from collections.abc import Callable, Generator
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, TypeVar

from qtpy.QtCore import QObject, Signal
from qtpy.QtWidgets import QFrame, QHBoxLayout, QPushButton, QVBoxLayout

from ..words import count
from . import parts
from .labels import wrapped

if TYPE_CHECKING:
    from .panel import Panel

logger = logging.getLogger(__name__)
T = TypeVar("T")


@contextlib.contextmanager
def in_group(conn: Any, group_id: int | None) -> Generator[None]:
    """Work in the OMERO group of a set for a moment, whatever group the user looks at
    meanwhile (IO worker)."""
    if conn is None or group_id is None:
        yield
        return
    chosen, pinned = conn.getEventContext().groupId, conn.SERVICE_OPTS.getOmeroGroup()
    if chosen != group_id:
        conn.setGroupForSession(group_id)
        conn.SERVICE_OPTS.setOmeroGroup(str(group_id))
    try:
        yield
    finally:
        if chosen != group_id:
            conn.setGroupForSession(chosen)
        conn.SERVICE_OPTS.setOmeroGroup(pinned)


class Awake:
    """Keeps the computer from going to sleep between :meth:`start` and :meth:`stop`.
    The screen may turn off. Where that is not possible the work goes on without."""

    def __init__(self) -> None:
        self.process: subprocess.Popen[bytes] | None = None

    def command(self) -> list[str]:
        """The program that does it on macOS and Linux; it ends with this process."""
        pid = str(os.getpid())
        if sys.platform == "darwin":
            return ["caffeinate", "-i", "-w", pid]
        return [
            "systemd-inhibit",
            "--what=idle:sleep",
            "--who=OMERO Annotate",
            "--why=Working on images",
            *("tail", f"--pid={pid}", "-f", "/dev/null"),
        ]

    def start(self) -> bool:
        """Whether it can be done here."""
        if sys.platform == "win32":
            # ES_CONTINUOUS | ES_SYSTEM_REQUIRED, until this thread says otherwise
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000 | 0x00000001)
            return True
        command = self.command()
        if shutil.which(command[0]) is None:
            logger.info("%s not found: the computer may go to sleep", command[0])
            return False
        self.process = subprocess.Popen(
            command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        return True

    def stop(self) -> None:
        if sys.platform == "win32":
            ctypes.windll.kernel32.SetThreadExecutionState(0x80000000)
        if self.process is not None:
            self.process.terminate()
            self.process.wait()
            self.process = None


def duration(seconds: float) -> str:
    """'less than a minute', 'about 12 minutes', 'about 3 hours'."""
    minutes = round(seconds / 60)
    if minutes < 1:
        return "less than a minute"
    if minutes < 90:
        return f"about {count(minutes, 'minute')}"
    return f"about {round(minutes / 60)} hours"


def ready_at(seconds: float, now: datetime | None = None) -> str:
    """When something is done: '14:05', 'tomorrow 9:30', 'Friday 2:10'."""
    now = now or datetime.now()
    end = now + timedelta(seconds=seconds)
    days = (end.date() - now.date()).days
    day = {0: "", 1: "tomorrow "}.get(days, f"{end:%A} " if days < 7 else f"{end:%x} ")
    return f"{day}{end.hour}:{end.minute:02}"


class Background(QObject):
    """One piece of long work. Subclasses do it step by step and call :meth:`finish`.

    ``conn`` and the OMERO group it works in stay those of its set, also when the user
    looks at another group or logs in as somebody else.
    """

    changed = Signal()
    ended = Signal()

    def __init__(self, panel: Panel, conn: Any) -> None:
        super().__init__(panel)
        self.panel = panel
        self.conn = conn
        self.done = 0
        self.total = 0
        self.running = True
        self.stopping = False
        self.awake, self.stays_awake = Awake(), False
        self._group: int | None = None
        self._moments: deque[float] = deque(maxlen=20)

    def start(self) -> None:
        self.stays_awake = self.awake.start()

        def group() -> int | None:
            return None if self.conn is None else self.conn.getEventContext().groupId

        def entered(group_id: int | None) -> None:
            self._group = group_id
            self.begin()

        self.panel.io.run(group, entered, self.failed, background=True)

    def use(self, conn: Any) -> None:
        """Go on with a new connection of the same user."""
        self.conn = conn

    def begin(self) -> None:
        """Take the first step."""
        raise NotImplementedError

    def failed(self, error: BaseException) -> None:
        """A step failed that nothing can go on without."""
        raise NotImplementedError

    def words(self) -> str:
        """What it does, for the line under the other steps."""
        raise NotImplementedError

    def closing_words(self) -> str:
        """What closing the app now means."""
        raise NotImplementedError

    def show_page(self) -> None:
        """Show the page that belongs to it, if it has one."""
        raise NotImplementedError

    def show_step(self, ts: Any, name: str) -> None:
        """Go to a step of the training set ``ts``, whatever is open now."""
        panel = self.panel

        def go() -> None:
            if panel.ts is None or panel.ts.config.identity != ts.config.identity:
                panel.use_set(ts)
            panel.go_to(name)

        panel.leave_to(go)

    def stop(self) -> None:
        """Stop after the step that runs now."""
        self.stopping = True
        self.changed.emit()

    def close(self) -> None:
        """The window closes: queue what must still happen on the IO worker."""
        self.running = False
        self.awake.stop()

    def finish(self) -> None:
        self.close()
        self.ended.emit()

    def io(
        self,
        fn: Callable[[], T],
        done: Callable[[T], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        """One step on the IO worker, in the group of the set."""
        conn, group = self.conn, self._group

        def step() -> T:
            with in_group(conn, group):
                return fn()

        self.panel.io.run(step, done, failed, background=True)

    def one_done(self) -> None:
        self.done += 1
        self._moments.append(time.monotonic())
        self.changed.emit()

    def seconds_left(self) -> float | None:
        """From the pace of the last images; None before the third."""
        if len(self._moments) < 3:
            return None
        pace = (self._moments[-1] - self._moments[0]) / (len(self._moments) - 1)
        return pace * (self.total - self.done)

    def left_words(self) -> str:
        left = self.seconds_left()
        if left is None or self.done >= self.total:
            return ""
        return f"{duration(left)} left, ready {ready_at(left)}"


class JobLine(QFrame):
    """What runs in the background, in every step but its own; also offers to go on
    with something that was interrupted."""

    def __init__(self) -> None:
        super().__init__()
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        self.text = wrapped()
        self.bar = parts.progress_bar()
        self.go = parts.link("", lambda: self._do[self.go]())
        self.no = parts.link("", lambda: self._do[self.no]())
        layout.addWidget(self.text)
        layout.addWidget(self.bar)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        for button in (self.go, self.no):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self._do: dict[QPushButton, Callable[[], Any]] = {}
        self.hide()

    def show_job(self, job: Background) -> None:
        self.text.setText(job.words())
        self.bar.setMaximum(max(job.total, 1))
        self.bar.setValue(job.done)
        self.bar.show()
        self.go.setText("Show")
        self.no.setText("Stop")
        self.no.setEnabled(not job.stopping)
        self._do = {self.go: job.show_page, self.no: job.stop}
        self.show()

    def offer(self, text: str, go: Callable[[], Any], no: Callable[[], Any]) -> None:
        """Ask whether to go on with something that was interrupted."""
        self.text.setText(text)
        self.bar.hide()
        self.go.setText("Continue")
        self.no.setText("Not now")
        self.no.setEnabled(True)

        def answer(do: Callable[[], Any]) -> None:
            self.hide()
            do()

        self._do = {self.go: lambda: answer(go), self.no: lambda: answer(no)}
        self.show()
