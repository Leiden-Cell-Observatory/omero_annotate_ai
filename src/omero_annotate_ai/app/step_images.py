# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 1, Images: open a training set, or make a new one."""

from __future__ import annotations

from collections.abc import Iterator
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import QHeaderView, QTreeWidget, QTreeWidgetItem

from ..trainingset import needs_omero, on_server, summarize
from . import parts
from .labels import wrapped
from .new_set import NewSet
from .sets import LISTED, SetEntry, local_sets, omero_sets, progress_words, table_on
from .step import Step

if TYPE_CHECKING:
    from .panel import Panel


class ImagesStep(Step):
    """The training sets on this computer first (they show without a server), then those
    found only on OMERO; last used first."""

    def __init__(self, panel: Panel) -> None:
        super().__init__(panel)
        self.entries: list[SetEntry] = []
        self._generation = 0
        self.form: NewSet | None = None
        self.about = wrapped()
        self.new_button = parts.button("New training set", self.new_set)
        self.list = QTreeWidget()
        self.list.setHeaderLabels(["Training set", "Labelled"])
        self.list.setRootIsDecorated(False)
        self.list.setUniformRowHeights(True)
        header = self.list.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.list.itemActivated.connect(lambda _: self.open_chosen())
        self.list.itemSelectionChanged.connect(self._chosen_changed)
        self.open_button = parts.button("Open", self.open_chosen)
        self.open_button.setEnabled(False)
        self.log_in = parts.button("Log in to OMERO", lambda: panel.log_in())
        self.status = wrapped(role="muted")
        self._widgets = (
            self.about,
            self.log_in,
            self.new_button,
            self.list,
            self.status,
            self.open_button,
        )
        self.add(*self._widgets, grows=self.list)

    # --- filling the list -------------------------------------------------------------

    def refresh(self) -> None:
        """List the local sets, then (when logged in) the ones on OMERO."""
        self._generation += 1
        generation = self._generation
        home, conn = self.panel.home, self.panel.conn
        self.log_in.setVisible(conn is None)
        self.about.setText(
            "Open a training set, or make a new one."
            if conn is not None
            else "Log in to OMERO, where your images are."
        )
        self.status.setText("Looking for training sets")
        self._fill_button()

        def listed(entries: list[SetEntry]) -> None:
            if generation != self._generation:
                return
            self._show(entries)
            if conn is not None:
                self._list_omero(conn, generation)
            else:
                self.status.setText("")

        self.panel.run_io(
            lambda: local_sets(home), listed, "list the training sets here"
        )

    def _list_omero(self, conn: Any, generation: int) -> None:
        known = list(self.entries)

        def listed(found: list[SetEntry]) -> None:
            if generation != self._generation:
                return
            self._show(self.entries + found)
            self.status.setText(
                f"The {LISTED} newest training sets on OMERO are listed."
                if len(found) >= LISTED
                else ""
                if self.entries
                else "There are no training sets in this OMERO group yet."
            )
            self._fill_progress(conn, iter(self.entries), generation)

        def failed(_: BaseException) -> None:
            if generation == self._generation:
                self.status.setText("The training sets on OMERO could not be listed.")

        self.panel.run_io(
            lambda: omero_sets(conn, known), listed, "list the training sets", failed
        )

    def _fill_progress(
        self, conn: Any, entries: Iterator[SetEntry], generation: int
    ) -> None:
        """Read how far the sets on OMERO are, also those with a folder here: others
        work on them too. One job at a time, so opening a set need not wait for all."""
        entry = next(entries, None)
        if entry is None or generation != self._generation:
            return

        def read() -> str | None:
            table = table_on(entry, conn)
            if table is None:
                return ""
            summary = summarize(table, conn)
            return None if summary.by_model else progress_words(summary)

        def done(words: str | None) -> None:
            if generation == self._generation:
                item = self._item(entry)
                if item is not None and words is None:  # it opens from step 4
                    self.list.takeTopLevelItem(self.list.indexOfTopLevelItem(item))
                elif item is not None and words:
                    item.setText(1, words)
            self._fill_progress(conn, entries, generation)

        # A set that cannot be read stays listed as it was.
        self.panel.io.run(read, done, lambda _: done(""))

    def _show(self, entries: list[SetEntry]) -> None:
        items = self.list.selectedItems()
        chosen = self._entry_of(items[0]) if items else None
        self.entries = entries
        self.list.clear()
        for number, entry in enumerate(entries):
            item = QTreeWidgetItem([entry.name, entry.progress])
            item.setData(0, Qt.ItemDataRole.UserRole, number)
            item.setToolTip(0, f"{entry.name}, {entry.place}")
            self.list.addTopLevelItem(item)
            if chosen is not None:
                opened = entry is chosen
            else:
                ts = self.panel.ts
                opened = ts is not None and entry.ref in (ts.table_id, ts.bundle_dir)
            if opened:
                self.list.setCurrentItem(item)
        self._fill_button()

    def _item(self, entry: SetEntry) -> QTreeWidgetItem | None:
        for i in range(self.list.topLevelItemCount()):
            item = self.list.topLevelItem(i)
            if item is not None and self._entry_of(item) is entry:
                return item
        return None

    def _entry_of(self, item: QTreeWidgetItem) -> SetEntry:
        return self.entries[item.data(0, Qt.ItemDataRole.UserRole)]

    def _chosen_changed(self) -> None:
        self.open_button.setEnabled(bool(self.list.selectedItems()))
        self._fill_button()

    def _fill_button(self) -> None:
        """The main button is what comes next: open what is chosen, else log in
        or make a new one."""
        chosen, out = bool(self.list.selectedItems()), self.panel.conn is None
        parts.fill(self.open_button, chosen)
        parts.fill(self.log_in, not chosen)
        parts.fill(self.new_button, not chosen and not out)

    # --- opening ---------------------------------------------------------------------

    def open_chosen(self) -> None:
        items = self.list.selectedItems()
        if not items:
            return
        entry, panel = self._entry_of(items[0]), self.panel
        config = entry.config
        if config is None or not needs_omero(config):
            panel.open_set(entry.ref)
        elif panel.conn is None or on_server(config, panel.conn) is False:
            host = config.omero_server.host if config.omero_server else None
            panel.log_in(lambda: panel.open_set(entry.ref), host)
        else:
            panel.open_set(entry.ref)

    # --- a new one --------------------------------------------------------------------

    def new_set(self) -> None:
        if self.panel.conn is None:
            self.panel.log_in(self.new_set)
            return
        self._close_form()
        self.form = form = NewSet(self.panel, [entry.name for entry in self.entries])
        form.cancelled.connect(self._back_to_list)
        form.created.connect(self._made)
        for widget in self._widgets:
            widget.hide()
        self.column.insertWidget(0, form, 100)

    def _made(self, ts: Any) -> None:
        self.panel.use_set(ts)
        self.panel.go_to("label")

    def _back_to_list(self) -> None:
        self._close_form()
        for widget in self._widgets:
            widget.show()
        self.viewer.clear()
        self.refresh()

    def _close_form(self) -> None:
        form, self.form = self.form, None
        if form is not None:
            form.close_form()
            form.hide()
            form.deleteLater()

    # --- what the panel asks -------------------------------------------------------------

    def may_leave(self, closing: bool = False) -> bool:
        return closing or self.form is None or not self.form.making

    def connection_changed(self) -> None:
        if self.form is not None:  # its images are of another user
            self._back_to_list()
        else:
            self._show([])  # not those of the login before
            self.refresh()

    def close_step(self) -> None:
        super().close_step()
        self._generation += 1  # answers still on their way are for no one
        self._close_form()
