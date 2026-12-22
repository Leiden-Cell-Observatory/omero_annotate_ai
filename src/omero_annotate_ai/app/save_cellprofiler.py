# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*Save for CellProfiler*: choose a folder, save image by image in the background,
then say where it is."""

from __future__ import annotations

import shutil
from collections.abc import Generator
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QUrl
from qtpy.QtGui import QDesktopServices
from qtpy.QtWidgets import QFileDialog

from ..bundle import slug
from ..processing.cellprofiler import saving
from ..rows import unchecked
from . import theme
from .background import Background

if TYPE_CHECKING:
    from .window import MainWindow

MEASURE = 3
"""Images saved before it is known how much space all of them take."""


class NoSpace(ValueError):
    """The files do not fit on the disk."""


class SaveJob(Background):
    """Saves a set for CellProfiler into ``folder``, one image per step."""

    def __init__(self, window: MainWindow, ts: Any, folder: Path) -> None:
        super().__init__(window, ts.conn)
        self.ts, self.folder = ts, folder
        self._steps: Generator[tuple[int, int], None, Path] | None = None
        self._free = 0

    def begin(self) -> None:
        self._steps = saving(self.ts, self.folder)
        self.io(self._step, self._stepped, self.failed)

    def _step(self) -> tuple[int, int] | Path:
        """Save one image, or write the table at the end (IO worker)."""
        assert self._steps is not None
        if self._free == 0:
            self.folder.mkdir(parents=True, exist_ok=True)
            self._free = shutil.disk_usage(self.folder).free
        try:
            done, total = next(self._steps)
        except StopIteration as end:
            return end.value
        if done == MEASURE:
            used = sum(f.stat().st_size for f in self.folder.iterdir() if f.is_file())
            needed = used / done * total
            if needed > self._free:
                raise NoSpace(
                    f"The images and outlines take about {gigabytes(needed)}, and "
                    f"{gigabytes(self._free)} is free there. Choose a folder on another "
                    "disk."
                )
        return done, total

    def _stepped(self, result: tuple[int, int] | Path) -> None:
        window = self.window_
        if isinstance(result, Path):
            left = len(
                unchecked(self.ts.units(), self.ts.config, self.ts.history.checked())
            )
            window.say(
                f"Saved {self.total} images for CellProfiler in {self.folder}."
                + (
                    f" Nobody has checked the outlines of {left} of them: there "
                    "Metadata_Checked is no."
                    if left
                    else ""
                ),
                action=("Open folder", lambda: open_folder(self.folder)),
            )
            self.finish()
            return
        _, self.total = result
        self.one_done()
        if self.stopping:
            window.say(self.stopped_words())
            self.finish()
        else:
            self.io(self._step, self._stepped, self.failed)

    def failed(self, error: BaseException) -> None:
        self.window_.problem(error, "save for CellProfiler")
        self.finish()

    def words(self) -> str:
        if self.stopping:
            return "Stopping after this image"
        text = f"Saving {self.ts.name} for CellProfiler"
        if self.total:
            text += f": {self.done} of {self.total} images"
        left = self.left_words()
        return f"{text}, {left}" if left else text

    def stopped_words(self) -> str:
        return (
            f"Stopped after {self.done} of {self.total} images. The files in "
            f"{self.folder} are not complete, and there is no table with them yet."
        )

    def closing_words(self) -> str:
        return (
            f"The images for CellProfiler are being saved: {self.done} of {self.total}. "
            "If you close now, save them again later."
        )

    def show_page(self) -> None:
        self.window_.overview(self.ts)


def gigabytes(size: float) -> str:
    """'3.2 GB', '120 MB'."""
    if size >= 1e9:
        return f"{size / 1e9:.1f} GB"
    return f"{max(round(size / 1e6), 1)} MB"


def open_folder(folder: Path) -> None:
    QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))


def save_for_cellprofiler(window: MainWindow, ts: Any) -> None:
    """Ask for a folder and save the set in a new folder inside it."""
    if window.busy_with_job():
        return
    if not any(r.processed and not r.excluded for r in ts.units()):
        window.say("Nothing is outlined in this set yet, so there is nothing to save.")
        return
    store = theme.settings()
    chosen = QFileDialog.getExistingDirectory(
        window,
        "Choose where to save the folder for CellProfiler",
        str(store.value("cellprofiler/folder", str(Path.home()))),
    )
    if chosen:
        store.setValue("cellprofiler/folder", chosen)
        window.start_job(
            SaveJob(window, ts, Path(chosen) / f"{slug(ts.name)}_cellprofiler")
        )
