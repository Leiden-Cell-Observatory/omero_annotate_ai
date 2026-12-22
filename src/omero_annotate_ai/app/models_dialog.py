# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*Models*: which segmentation models are installed, and adding or removing them.

The installer does the work (``setup/install.py`` in the install folder), as a process
of its own: it knows what this computer can run and says how far it is, one sentence
per line. Closing the window leaves it going; closing the app stops it. A copy that was
not made by the installer (a Python environment) only shows what it finds.
"""

from __future__ import annotations

import json
import logging
import re
import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QProcess, Qt
from qtpy.QtWidgets import (
    QApplication,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from . import envs
from .training import MODEL

if TYPE_CHECKING:
    from .window import MainWindow

logger = logging.getLogger(__name__)

PURPOSE = {
    "microsam": "Outlines the object you click.",
    "cellpose4": "Finds cells, nuclei and organoids, and can be trained on your outlines.",
    "cellpose3": "Finds cells and nuclei. Faster than Cellpose 4 without a graphics card.",
    "stardist": "Finds round nuclei.",
}


_PACKAGES = {
    "microsam": ("micro-sam", "torch"),
    "cellpose4": ("cellpose", "torch"),
    "cellpose3": ("cellpose", "torch"),
    "stardist": ("stardist", "tensorflow"),
}
"""The model's package, and what it computes with."""


def methods_text(status: dict[str, Any]) -> str:
    """The versions in words for a paper, from what the installer recorded."""
    app = status["app"]
    models = []
    for entry in status["models"]:
        record = entry["installed"]
        if record is None:
            continue
        package, library = _PACKAGES[entry["model"]]
        versions = record["packages"]
        engine = {"torch": "PyTorch", "tensorflow": "TensorFlow"}[library]
        number = versions.get(library) or versions.get(f"{library}-cpu", "")
        device = record["test"].get("device", "")
        where = {"cpu": "on the processor", "mps": "on the graphics chip of a Mac"}.get(
            device, f"on a graphics card, {record['build_name']}"
        )
        models.append(
            f"{envs.NAMES[entry['model']].split()[0]} {versions[package]} "
            f"({engine} {number.split('+')[0]}, {where})"
        )
    text = (
        f"Objects were outlined with OMERO Annotate "
        f"{app['packages']['omero-annotate-ai']} (Python {app['python']})"
    )
    if models:
        text += f", using {'; '.join(models)}"
    return f"{text}."


def installer_script() -> Path:
    """The installer that made this copy of the app (it need not exist)."""
    return envs.root().parent / "setup" / "install.py"


def state_words(entry: dict[str, Any]) -> str:
    """What the dialog says about one model of ``install.py --status``."""
    record = entry["installed"]
    if record is None:
        return entry["refusal"] or f"Not installed, about {entry['gb']:.1f} GB"
    test = record["test"]
    if not test["ok"]:
        return f"Installed, but it did not work when tried: {test['problem']}"
    place = {"cpu": "the processor", "mps": "the Mac's graphics chip"}.get(
        test["device"], "the graphics card"
    )
    return f"Installed. {test['seconds']:.1f} seconds for a small image on {place}."


class ModelRow(QFrame):
    """One model: what it does, its state, and the one thing to do with it."""

    def __init__(self, model: str) -> None:
        super().__init__()
        self.model = model
        self.setProperty("role", "float")
        self.state = QLabel()
        self.state.setWordWrap(True)
        self.state.setProperty("role", "muted")
        self.button = QPushButton()
        self.button.hide()
        self.gb = 0.0  # what adding it takes
        name = QLabel(envs.NAMES[model])
        name.setProperty("role", "strong")
        purpose = QLabel(PURPOSE[model])
        purpose.setWordWrap(True)
        text = QVBoxLayout()
        text.setSpacing(2)
        for label in (name, purpose, self.state):
            text.addWidget(label)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 12, 12, 12)
        layout.addLayout(text, 1)
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignVCenter)

    def show_state(self, words: str, action: str = "") -> None:
        self.state.setText(words)
        self.button.setText(action)
        self.button.setAccessibleName(f"{action} {envs.NAMES[self.model]}")
        self.button.setVisible(bool(action))


class ModelsDialog(QDialog):
    """Lists the models; one installer process at a time."""

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.window_ = window
        self.setWindowTitle("Models")
        self.setMinimumWidth(620)
        self._process: QProcess | None = None
        self._doing = ""
        self._stopped = False
        self._last_line = ""

        self.computer = QLabel()
        self.computer.setWordWrap(True)
        self.rows = {model: ModelRow(model) for model in envs.MODELS}
        for row in self.rows.values():
            row.button.clicked.connect(lambda _=False, r=row: self._act(r))
        self.progress = QProgressBar()
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(6)
        self.line = QLabel()
        self.line.setWordWrap(True)
        self.stop = QPushButton("Stop")
        self.stop.clicked.connect(self._stop)
        self.copy = QPushButton("Copy versions")
        self.copy.setToolTip(
            "A sentence for the methods section of a paper. Delete the models you did "
            "not use."
        )
        self.copy.clicked.connect(self._copy_versions)
        self.copy.hide()
        self._methods = ""
        close = QPushButton("Close")
        close.setDefault(True)
        close.clicked.connect(self.close)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 16)
        layout.setSpacing(12)
        layout.addWidget(self.computer)
        for row in self.rows.values():
            layout.addWidget(row)
        layout.addWidget(self.progress)
        bottom = QHBoxLayout()
        bottom.addWidget(self.line, 1)
        bottom.addWidget(self.stop)
        bottom.addWidget(self.copy)
        bottom.addWidget(close)
        layout.addLayout(bottom)
        self._busy("")

    # --- what is installed -----------------------------------------------------------

    def refresh(self) -> None:
        if self._process is not None:
            return
        if not installer_script().is_file():
            here = envs.installed()
            self.computer.setText(
                "This copy of the app was not made by its installer, so models are added "
                "to its Python environment."
            )
            for model, row in self.rows.items():
                row.show_state("Installed" if model in here else "Not installed")
            return
        self.computer.setText("Looking at this computer")
        self._start(["--status"], "")

    def show_status(self, status: dict[str, Any]) -> None:
        text = status["why"]
        if not status["writable"]:
            text += (
                " The app is in a shared folder that you cannot change: whoever "
                "installed it can add models."
            )
        self.computer.setText(text)
        self._methods = methods_text(status) if status["app"] else ""
        self.copy.setVisible(bool(self._methods))
        for entry in status["models"]:
            record = entry["installed"]
            action = "Add" if not entry["refusal"] else ""
            if record is not None:
                action = "Remove" if record["test"]["ok"] else "Try again"
            row = self.rows[entry["model"]]
            row.gb = entry["gb"]
            row.show_state(state_words(entry), action if status["writable"] else "")

    def _copy_versions(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self._methods)
        self.line.setText("Copied. Delete the models you did not use.")

    # --- adding and removing ------------------------------------------------------------

    def _act(self, row: ModelRow) -> None:
        name = envs.NAMES[row.model]
        if row.button.text() == "Remove":
            if not self._sure_to_remove(row, name):
                return
            arguments, doing = ["--remove", row.model], f"Removing {name}"
        else:
            arguments, doing = ["--models", row.model, "--attended"], f"Adding {name}"
        self._busy(doing)
        window = self.window_
        # A model that is running holds its files (on Windows they cannot be replaced).
        window.compute.run(
            window.models.close,
            lambda _: self._start(arguments, doing),
            lambda _: self._start(arguments, doing),
        )

    def _sure_to_remove(self, row: ModelRow, name: str) -> bool:
        without = (
            " Until then, models you trained do not run here; they are not deleted."
            if row.model == MODEL
            else ""
        )
        answer = QMessageBox.question(
            self,
            f"Remove {name}",
            f"Remove {name} from this computer? Adding it again takes about "
            f"{row.gb:.1f} GB and an internet connection.{without}",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Yes

    def _start(self, arguments: list[str], doing: str) -> None:
        self._doing, self._stopped, self._last_line = doing, False, ""
        process = self._process = QProcess(self)
        process.readyReadStandardOutput.connect(self._read)
        process.finished.connect(self._finished)
        process.errorOccurred.connect(self._not_started)
        script = installer_script()
        process.start(
            sys.executable,
            [str(script), "--target", str(script.parents[1]), *arguments],
        )

    def _read(self) -> None:
        assert self._process is not None
        while self._process.canReadLine():
            text = bytes(self._process.readLine().data()).decode("utf-8", "replace")
            self._last_line = text.strip()
            if self._doing:
                self.show_line(self._last_line)

    def show_line(self, text: str) -> None:
        """What the installer says; "0.6 of about 1.3 GB" moves the bar."""
        self.line.setText(text)
        sizes = re.search(r"([\d.]+) of about ([\d.]+) GB", text)
        done, total = (float(n) for n in sizes.groups()) if sizes else (0.0, 0.0)
        self.progress.setRange(0, round(total * 10))
        self.progress.setValue(round(done * 10))

    def _finished(self, code: int, *_: Any) -> None:
        self._read()
        process, doing = self._process, self._doing
        if process is None:
            return
        errors = bytes(process.readAllStandardError().data()).decode("utf-8", "replace")
        self._process = None
        process.deleteLater()
        self._busy("")
        if doing:
            if code == 0 or self._stopped:
                self.window_.say("" if self.isVisible() else self._last_line)
            else:
                logger.error("%s: %s\n%s", doing, self._last_line, errors)
                self.window_.say(self._last_line, self._log(errors))
            self.refresh()
            return
        try:
            self.show_status(json.loads(self._last_line))
        except (ValueError, KeyError, TypeError):
            logger.error("The installer did not answer: %s", errors)
            self.computer.setText(
                "The installer does not answer. Install the app again to add models."
            )

    def _log(self, errors: str) -> str:
        """The end of the installer's log, for *Copy details*."""
        try:
            log = (installer_script().parents[1] / "install.log").read_text("utf-8")
        except OSError:
            log = ""
        return f"{log[-4000:]}\n{errors}".strip()

    def _not_started(self, error: Any) -> None:
        if error == QProcess.ProcessError.FailedToStart:
            self._last_line = "The installer could not be started."
            self._finished(1)

    def _stop(self) -> None:
        if self._process is not None:
            self._stopped = True
            self.stop.setEnabled(False)
            self._process.closeWriteChannel()  # --attended: the installer cleans up

    def _busy(self, doing: str) -> None:
        for row in self.rows.values():
            row.button.setEnabled(not doing)
        self.progress.setVisible(bool(doing))
        self.stop.setVisible(doing.startswith("Adding"))
        self.stop.setEnabled(True)
        if doing:
            self.show_line(doing)


def show_models(window: MainWindow) -> ModelsDialog:
    """Show the window's one *Models* dialog (it may be adding a model still)."""
    dialog = window.findChild(ModelsDialog) or ModelsDialog(window)
    dialog.refresh()
    dialog.show()
    dialog.raise_()
    return dialog
