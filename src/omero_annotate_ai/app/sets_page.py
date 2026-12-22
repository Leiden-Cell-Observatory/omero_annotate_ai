# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The first page: the training sets on this computer and on OMERO.

Sets with a folder on this computer are listed first, read on the IO worker before
OMERO is asked, so they show without a server. Sets found only on OMERO follow;
their progress fills in one by one. Last used first, progress in words.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QSize, Qt, Signal
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from ..core.annotation_config import AnnotationConfig
from ..omero.omero_utils import set_access
from ..omero.tracking_table import find_tables
from ..trainingset import TrainingSetSummary, summarize
from . import theme
from .account import AccountButton
from .models_dialog import show_models

if TYPE_CHECKING:
    from .window import MainWindow

logger = logging.getLogger(__name__)


@dataclass
class SetEntry:
    """One row of the list. ``ref`` opens it: a table ID or a folder."""

    ref: int | Path
    name: str
    place: str
    progress: str = ""
    host: str | None = None
    """Server of an OMERO set, when known (to log in to the right one)."""


def progress_words(summary: TrainingSetSummary) -> str:
    """'14 of 60 images', over all splits."""
    done = sum(d for d, _ in summary.progress.values())
    total = sum(t for _, t in summary.progress.values())
    noun = "image" if total == 1 else "images"
    return f"{done} of {total} {noun}"


def local_sets(home: Path) -> list[SetEntry]:
    """Every set with a folder under ``home``, last used first.

    Folders of OMERO sets (``home/<server>/<table id>_<name>``) open by table ID;
    their progress is read from the folder, so it shows without logging in.
    """
    found: list[tuple[float, SetEntry]] = []
    for config_file in home.glob("*/*/config.yaml"):
        folder = config_file.parent
        try:
            config = AnnotationConfig.from_yaml(config_file)
            summary = summarize(folder)
        except Exception:  # noqa: BLE001 - one broken folder must not hide the rest
            logger.warning("Could not read the set in %s", folder, exc_info=True)
            continue
        table_id = config.identity.table_id
        if folder.parent.name == "local" or table_id is None:
            entry = SetEntry(folder, config.name, "on this computer")
        else:
            server = config.omero_server
            host = server.host if server is not None else None
            entry = SetEntry(
                int(table_id), config.name, f"OMERO {host or ''}", "", host
            )
        entry.progress = progress_words(summary)
        table = folder / "tracking_table.csv"
        used = (table if table.exists() else config_file).stat().st_mtime
        found.append((used, entry))
    return [entry for _, entry in sorted(found, key=lambda x: -x[0])]


def omero_sets(conn: Any, known: set[int]) -> list[SetEntry]:
    """The sets on OMERO not in ``known``, newest first (progress left empty)."""
    host = str(getattr(conn, "host", "") or "")
    entries = []
    for table_id, file_name, _created in find_tables(conn):
        if table_id in known:
            continue
        name = file_name.removesuffix(".csv").removesuffix(".h5")
        entries.append(SetEntry(table_id, name, f"OMERO {host}", "", host))
    return entries


def _same_host(conn: Any, host: str) -> bool:
    """Whether ``conn`` is logged in to ``host`` (``"name"`` or ``"name:port"``)."""
    if conn is None:
        return False
    name = str(getattr(conn, "host", "") or "")
    port = getattr(conn, "port", None)
    return host in (name, f"{name}:{port}")


class SetRow(QWidget):
    def __init__(self, entry: SetEntry) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        self.name = QLabel(entry.name)
        self.name.setProperty("role", "strong")
        self.place = QLabel(entry.place)
        self.place.setProperty("role", "muted")
        self.progress = QLabel(entry.progress)
        self.progress.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        layout.addWidget(self.name)
        layout.addWidget(self.place)
        layout.addStretch(1)
        layout.addWidget(self.progress)
        self.explore = QPushButton("Explore")
        self.explore.setProperty("role", "link")
        self.explore.setAccessibleName(f"Explore {entry.name}")
        layout.addWidget(self.explore)


class SetsPage(QWidget):
    open_set = Signal(object)
    new_set = Signal()

    def __init__(self, window: MainWindow) -> None:
        super().__init__()
        self.window_ = window
        self.entries: list[SetEntry] = []
        self._closed = False
        self._generation = 0

        top = QFrame()
        top.setProperty("role", "bar-top")
        bar = QHBoxLayout(top)
        bar.setContentsMargins(16, 8, 12, 8)
        title = QLabel("OMERO Annotate")
        title.setProperty("role", "strong")
        self.account = AccountButton(window)
        self.theme = QPushButton()
        self.theme.setProperty("role", "link")
        self.theme.clicked.connect(window.toggle_theme)
        bar.addWidget(title)
        bar.addStretch(1)
        self.models = QPushButton("Models")
        self.models.setProperty("role", "link")
        self.models.clicked.connect(lambda: show_models(window))
        bar.addWidget(self.models)
        bar.addWidget(self.theme)
        bar.addWidget(self.account)

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(48, 32, 48, 24)
        column.setSpacing(16)
        head = QHBoxLayout()
        heading = QLabel("Training sets")
        heading.setProperty("role", "title")
        self.new_button = QPushButton("New set")
        self.new_button.setProperty("primary", "true")
        self.new_button.clicked.connect(self.new_set)
        head.addWidget(heading)
        head.addStretch(1)
        head.addWidget(self.new_button)
        self.list = QListWidget()
        self.list.setProperty("role", "sets")
        self.list.itemActivated.connect(self._activated)
        self.list.itemClicked.connect(self._activated)
        self.status = QLabel()
        self.status.setProperty("role", "muted")
        self.status.setWordWrap(True)
        column.addLayout(head)
        column.addWidget(self.list, 1)
        column.addWidget(self.status)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top)
        layout.addWidget(body, 1)

        self.open_set.connect(window.open_set)
        self.new_set.connect(window.new_set)
        self.theme_changed()

    # --- filling the list -----------------------------------------------------------

    def refresh(self) -> None:
        """List the local sets, then (when logged in) the ones on OMERO."""
        self._generation += 1
        generation = self._generation
        home, conn = self.window_.home, self.window_.conn
        self.status.setText("Looking for training sets")

        def listed(entries: list[SetEntry]) -> None:
            if generation != self._generation:
                return
            self._show(entries)
            if conn is not None:
                self._list_omero(conn, generation)
            else:
                self._done()

        self.window_.run_io(
            lambda: local_sets(home), listed, "list the sets on this computer"
        )

    def _list_omero(self, conn: Any, generation: int) -> None:
        known = {e.ref for e in self.entries if isinstance(e.ref, int)}

        def listed(found: list[SetEntry]) -> None:
            if generation != self._generation:
                return
            self._show(self.entries + found)
            self._done()
            for entry in found:
                self._fill_progress(conn, entry, generation)

        def failed(_: BaseException) -> None:
            if generation == self._generation:
                self.status.setText("The sets on OMERO could not be listed.")

        self.window_.run_io(
            lambda: omero_sets(conn, known), listed, "list the sets on OMERO", failed
        )

    def _fill_progress(self, conn: Any, entry: SetEntry, generation: int) -> None:
        def read() -> str:
            if self._closed or generation != self._generation:
                return ""  # the page moved on: leave the IO worker free
            words = progress_words(summarize(entry.ref, conn))
            look = isinstance(entry.ref, int) and not set_access(conn, entry.ref).write
            return f"{words}, look only" if look else words

        def done(words: str) -> None:
            if words and generation == self._generation:
                entry.progress = words
                self._update_row(entry)

        # A set that cannot be read stays listed without progress.
        self.window_.io.run(read, done, lambda _: None)

    def _show(self, entries: list[SetEntry]) -> None:
        self.entries = entries
        self.list.clear()
        for entry in entries:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, entry)
            row = SetRow(entry)
            row.explore.clicked.connect(
                lambda _, e=entry: self._open(e, self.window_.explore_set)
            )
            item.setSizeHint(row.sizeHint() + QSize(0, 1))  # the line below it
            self.list.addItem(item)
            self.list.setItemWidget(item, row)

    def _update_row(self, entry: SetEntry) -> None:
        for i in range(self.list.count()):
            item = self.list.item(i)
            if item is not None and item.data(Qt.ItemDataRole.UserRole) is entry:
                row = self.list.itemWidget(item)
                if isinstance(row, SetRow):
                    row.progress.setText(entry.progress)

    def _done(self) -> None:
        if self.entries:
            self.status.setText(
                ""
                if self.window_.conn is not None
                else "Log in to see the sets on OMERO."
            )
        elif self.window_.conn is None:
            self.status.setText(
                "No training sets on this computer. Log in to see the sets on OMERO, "
                "or make a new one."
            )
        else:
            self.status.setText(
                "No training sets in this group yet. New set makes one; the menu at "
                "the top right shows the sets of another group."
            )

    def _activated(self, item: QListWidgetItem) -> None:
        entry = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(entry, SetEntry):
            self._open(entry, self.open_set.emit)

    def _open(self, entry: SetEntry, how: Callable[[Any], None]) -> None:
        """Open ``entry`` with ``how``, after a login if it is on another server."""
        window = self.window_
        on_omero = isinstance(entry.ref, int)
        if on_omero and entry.host and not _same_host(window.conn, entry.host):
            if window.conn is not None:
                window.say(f"{entry.name} is on {entry.host}. Log in there to open it.")
            window.log_in(lambda: how(entry.ref), entry.host)
            return
        how(entry.ref)

    # --- window hooks --------------------------------------------------------------

    def connection_changed(self) -> None:
        self.account.refresh()
        self.refresh()

    def theme_changed(self) -> None:
        self.theme.setText("Light" if theme.chosen() == "dark" else "Dark")

    def close_page(self) -> None:
        self._closed = True
        self._generation += 1  # answers still on their way are for no one
