# pyright: reportAttributeAccessIssue=false
"""A training as its own process, in the environment of the model it trains.

Unlike the model processes in :mod:`omero_annotate_ai.app.models`, which answer
questions, a :class:`Job` runs one command from start to end and shows its output.
"""

from __future__ import annotations

import re
import shlex
from collections import deque
from collections.abc import Callable, Sequence
from datetime import datetime
from pathlib import Path
from typing import TextIO

import psutil
from qtpy.QtCore import (
    QCoreApplication,
    QObject,
    QProcess,
    QProcessEnvironment,
    Signal,
)

from . import envs
from .models import worker_env

_REASONS = (
    (
        r"CUDA.*out of memory|MPS.*out of memory",
        "The graphics card ran out of memory. Close other programs that use it and "
        "train again.",
    ),
    (
        r"can't allocate memory|MemoryError|out of memory",
        "The computer ran out of memory. Close other programs and train again.",
    ),
    (
        r"urlopen error|HTTP Error",
        "The model to start from could not be downloaded. Check the internet "
        "connection and train again.",
    ),
)
"""What to tell the user when the output of a failed training holds a pattern."""


class Job(QObject):
    """Run Python with ``args`` in the environment of ``model``.

    ``line`` gives every line of output (and each step of a progress bar), then one of
    ``done``, ``failed`` (what to tell the user, the last lines for *Copy details*)
    or ``cancelled`` ends the job. The output is added to the file ``log``.
    """

    line = Signal(str)
    done = Signal()
    failed = Signal(str, str)
    cancelled = Signal()

    def __init__(
        self,
        model: str,
        args: Sequence[str],
        log: Path,
        *,
        prefix: Callable[[str], Path | None] = envs.prefix,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self._model = model
        self._args = list(args)
        self._log_path = log
        self._prefix = prefix
        self._log: TextIO | None = None
        self._buffer = b""
        self._tail: deque[str] = deque(maxlen=200)
        self._said = ""  # the command's own last error, which may be long
        self._cancelling = False
        self._process = QProcess(self)
        self._process.setProcessChannelMode(
            QProcess.ProcessChannelMode.MergedChannels  # in the order written
        )
        self._process.readyReadStandardOutput.connect(self._read)
        self._process.finished.connect(self._finished)
        self._process.errorOccurred.connect(self._error)
        app = QCoreApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(self.cancel)

    @property
    def running(self) -> bool:
        return self._process.state() != QProcess.ProcessState.NotRunning

    def start(self) -> None:
        """Start the command; a problem with starting it is told by ``failed``."""
        prefix = self._prefix(self._model)
        python = None if prefix is None else envs.python_in(prefix)
        if python is None:
            self.failed.emit(
                f"{envs.NAMES[self._model]} is not installed on this computer. Add it "
                "under Models on the start page.",
                "",
            )
            return
        env = QProcessEnvironment.systemEnvironment()
        for key, value in worker_env(self._model).items():
            if value is None:
                env.remove(key)
            else:
                env.insert(key, value)
        env.insert("PYTHONUNBUFFERED", "1")  # lines as they are written
        env.insert("PYTHONUTF8", "1")
        self._process.setProcessEnvironment(env)
        self._log_path.parent.mkdir(parents=True, exist_ok=True)
        self._log = self._log_path.open("a", encoding="utf-8")
        self._note(
            f"--- {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z} {self._model}: "
            f"{shlex.join([str(python), *self._args])}"
        )
        self._process.start(str(python), self._args)

    def cancel(self) -> None:
        """End the process and everything it started. Returns when it has ended."""
        if not self.running or self._cancelling:
            return
        self._cancelling = True
        try:
            process = psutil.Process(self._process.processId())
            family = [process, *process.children(recursive=True)]
        except psutil.NoSuchProcess:
            family = []
        # Nothing to finish neatly: a cancelled training leaves nothing worth keeping.
        for member in family:
            try:
                member.kill()
            except psutil.NoSuchProcess:
                continue
        self._process.waitForFinished(5000)

    # --- output -------------------------------------------------------------------

    def _read(self) -> None:
        self._buffer += bytes(self._process.readAllStandardOutput().data())
        # A progress bar redraws its line with \r: told, but only its last step is
        # logged. A \r at the very end may be half of \r\n, so it waits.
        *lines, self._buffer = re.split(rb"(?<=\n)|(?<=\r)(?=[^\n])", self._buffer)
        for raw in lines:
            self._tell(raw)

    def _tell(self, raw: bytes) -> None:
        text = raw.decode("utf-8", errors="replace").strip("\r\n")
        if not text.strip():
            return
        if not raw.endswith(b"\r"):
            self._note(text)
            self._tail.append(text)
            if text.startswith("Error: "):
                self._said = text.removeprefix("Error: ")
        self.line.emit(text)

    def _note(self, text: str) -> None:
        if self._log is not None:
            self._log.write(f"{text}\n")
            self._log.flush()

    # --- the end ------------------------------------------------------------------

    def _finished(self, code: int, status: QProcess.ExitStatus) -> None:
        self._read()
        self._tell(self._buffer)
        self._buffer = b""
        if self._cancelling:
            self._close_log("Cancelled")
            self.cancelled.emit()
        elif status == QProcess.ExitStatus.CrashExit:
            self._fail(
                "The training was stopped by the system, most likely because the "
                "computer ran out of memory. Close other programs and train again."
            )
        elif code != 0:
            self._fail(self._reason())
        else:
            self._close_log("Ready")
            self.done.emit()

    def _error(self, error: QProcess.ProcessError) -> None:
        if error == QProcess.ProcessError.FailedToStart:  # else `finished` follows
            self._tail.append(self._process.errorString())
            self._fail(
                f"{envs.NAMES[self._model]} could not be started. Add it again under "
                "Models on the start page."
            )

    def _reason(self) -> str:
        text = "\n".join(self._tail)
        for pattern, message in _REASONS:
            if re.search(pattern, text):
                return message
        if self._said:
            return f"The training stopped: {self._said}"
        return (
            "The training stopped with an error. Copy the details and send them to "
            "whoever looks after the app."
        )

    def _fail(self, message: str) -> None:
        self._close_log(message)
        self.failed.emit(message, "\n".join(self._tail))

    def _close_log(self, last: str) -> None:
        self._note(last)
        if self._log is not None:
            self._log.close()
            self._log = None
