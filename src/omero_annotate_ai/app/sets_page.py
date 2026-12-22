# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The first page: the sets on this computer and on OMERO.

Sets with a folder on this computer are listed first, read on the IO worker before
OMERO is asked, so they show without a server. Sets found only on OMERO follow; the
progress of all sets on this OMERO server is then read one by one. Last used first,
progress in words.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator, Sequence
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
from ..omero.simple_connection import ensure_connected
from ..omero.tracking_table import find_tables
from ..trainingset import TrainingSetSummary, on_server, summarize
from . import theme
from .account import AccountButton
from .labels import NameLabel, plain
from .models_dialog import show_models

if TYPE_CHECKING:
    from .window import MainWindow

logger = logging.getLogger(__name__)

LISTED = 200
"""Sets asked from OMERO, the newest: longer lists make the window slow."""


@dataclass
class SetEntry:
    """One row of the list. ``ref`` opens it: its folder, or for a set found only on
    the OMERO server logged in to its table ID."""

    ref: int | Path
    name: str
    place: str
    progress: str = ""
    config: AnnotationConfig | None = None
    """Of a set with a folder: tells which server it needs."""


def table_on(entry: SetEntry, conn: Any) -> int | None:
    """The tracking table of ``entry`` if it is on the server of ``conn``: the same
    number is another set elsewhere."""
    if isinstance(entry.ref, int):
        return entry.ref
    config = entry.config
    return config.identity.table_id if config and on_server(config, conn) else None


def progress_words(summary: TrainingSetSummary) -> str:
    """'14 of 60 images', over all splits (parts for timepoints or patches), whether a
    model outlines them, and how many of its outlines nobody has checked."""
    done = sum(d for d, _ in summary.progress.values())
    total = sum(t for _, t in summary.progress.values())
    left = f", {summary.unchecked} not checked" if summary.unchecked else ""
    model = ", outlined by a model" if summary.by_model else ""
    return f"{done} of {total} {summary.noun}{'' if total == 1 else 's'}{model}{left}"


def local_sets(home: Path) -> list[SetEntry]:
    """Every set with a folder under ``home``, last used first.

    Of OMERO sets too the progress is read from the folder first, so it shows without
    logging in.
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
        place = "on this computer"
        if config.identity.table_id is not None:
            place = f"OMERO {config.omero_server.host if config.omero_server else ''}"
        words = progress_words(summary)
        entry = SetEntry(folder, config.name, place, words, config)
        table = folder / "tracking_table.csv"
        used = (table if table.exists() else config_file).stat().st_mtime
        found.append((used, entry))
    return [entry for _, entry in sorted(found, key=lambda x: -x[0])]


def omero_sets(conn: Any, known: Sequence[SetEntry]) -> list[SetEntry]:
    """The sets on OMERO not in ``known``, newest first (progress left empty)."""
    ensure_connected(conn)
    host = str(getattr(conn, "host", "") or "")
    here = {table_on(entry, conn) for entry in known}
    entries = []
    for table_id, file_name, _created in find_tables(conn, LISTED):
        if table_id in here:
            continue
        name = file_name.removesuffix(".csv").removesuffix(".h5")
        entries.append(SetEntry(table_id, name, f"OMERO {host}"))
    return entries


class SetRow(QWidget):
    def __init__(self, entry: SetEntry) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(16, 10, 16, 10)
        self.name = NameLabel(entry.name)
        self.place = plain(entry.place, "muted")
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
        heading = QLabel("Sets")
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
        self.status.setText("Looking for sets")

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
        known = list(self.entries)

        def listed(found: list[SetEntry]) -> None:
            if generation != self._generation:
                return
            self._show(self.entries + found)
            self._done()
            self._fill_progress(conn, iter(self.entries), generation)

        def failed(_: BaseException) -> None:
            if generation == self._generation:
                self.status.setText("The sets on OMERO could not be listed.")

        self.window_.run_io(
            lambda: omero_sets(conn, known), listed, "list the sets on OMERO", failed
        )

    def _fill_progress(
        self, conn: Any, entries: Iterator[SetEntry], generation: int
    ) -> None:
        """Read how far the sets on OMERO are, also those with a folder here: others
        work on them too. One job at a time, so opening a set need not wait for all."""
        entry = next(entries, None)
        if entry is None or generation != self._generation:
            return

        def read() -> str:
            table = table_on(entry, conn)
            if table is None:
                return ""
            words = progress_words(summarize(table, conn))
            return words if set_access(conn, table).write else f"{words}, look only"

        def done(words: str) -> None:
            if words and generation == self._generation:
                entry.progress = words
                self._update_row(entry)
            self._fill_progress(conn, entries, generation)

        # A set that cannot be read stays listed as it was.
        self.window_.io.run(read, done, lambda _: done(""))

    def _show(self, entries: list[SetEntry]) -> None:
        self.entries = entries
        self.list.clear()
        for entry in entries:
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, entry)
            row = SetRow(entry)
            row.explore.clicked.connect(lambda _, e=entry: self._explore(e))
            # As wide as the list, whatever the name; 1 for the line below it.
            item.setSizeHint(QSize(0, row.sizeHint().height() + 1))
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
        on_omero = [
            e for e in self.entries if not e.config or e.config.identity.table_id
        ]
        if self.window_.conn is not None and len(on_omero) >= LISTED:
            self.status.setText(
                f"Of the sets on OMERO the {LISTED} newest are listed; older ones may "
                "be missing."
            )
        elif self.entries:
            self.status.setText(
                ""
                if self.window_.conn is not None
                else "Log in to see the sets on OMERO."
            )
        elif self.window_.conn is None:
            self.status.setText(
                "No sets on this computer. Log in to see the sets on OMERO, "
                "or make a new one."
            )
        else:
            self.status.setText(
                "No sets in this group yet. New set makes one; the menu at "
                "the top right shows the sets of another group."
            )

    def _activated(self, item: QListWidgetItem) -> None:
        entry = item.data(Qt.ItemDataRole.UserRole)
        if isinstance(entry, SetEntry):
            self._open(entry, self.open_set.emit)

    def _explore(self, entry: SetEntry) -> None:
        window, config = self.window_, entry.config
        if config is not None and config.storage == "local":
            window.explore_set(entry.ref)  # its images are here as well, once read
        else:
            self._open(entry, window.explore_set)

    def _open(self, entry: SetEntry, how: Callable[[Any], None]) -> None:
        if entry.config is None:  # found on the server logged in to
            how(entry.ref)
        else:
            self.window_.with_login(entry.config, lambda: how(entry.ref))

    # --- window hooks --------------------------------------------------------------

    def connection_changed(self) -> None:
        # The other table IDs mean nothing on the next server.
        self._show([e for e in self.entries if isinstance(e.ref, Path)])
        self.account.refresh()
        self.refresh()

    def theme_changed(self) -> None:
        self.theme.setText("Light" if theme.chosen() == "dark" else "Dark")

    def close_page(self) -> None:
        self._closed = True
        self._generation += 1  # answers still on their way are for no one
