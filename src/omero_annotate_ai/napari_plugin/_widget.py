# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# (conda's PyQt6 ships no type stubs, so Qt classes are unknown to pyright.)
"""The plugin's dock widget: connect, pick a training set, annotate, finish.

Every call into the core (connect, list, open, next batch, commit, finish) runs on
one IO thread, because a BlitzGateway must be used from one thread at a time.

No ``from __future__ import annotations`` here: npe2 reads the ``napari.Viewer``
annotation of ``__init__`` at runtime to inject the viewer.
"""

import contextlib
import functools
import html
import logging
from collections.abc import Callable, Iterable, Mapping
from pathlib import Path
from typing import Any

import napari
import numpy as np
import tifffile
from qtpy.QtCore import QEvent, QObject, Qt, QTimer
from qtpy.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .. import presegment
from ..annotators import Batch, BatchItem
from ..bundle import home_dir
from ..errors import TableWriteError
from ..events import (
    ClaimsHeld,
    ClaimsReleased,
    Event,
    ReconcileAction,
    UnitCommitted,
    UnitConflict,
    UploadFailed,
)
from ..forms import SPLITS, WELL_CONTAINERS
from ..omero.omero_utils import get_container_info, plate_well_metadata
from ..omero.simple_connection import KnownServer, SimpleOMEROConnection
from ..omero.tokens import SavedLogin, login_for
from ..session import NEEDS_REVIEW, AnnotationSession
from ..trainingset import (
    TrainingSet,
    TrainingSetSummary,
    list_training_sets,
    summarize,
)
from ._controller import LayerConflict, MicroSamController
from ._wizard import ContainerBrowser, NewSetDialog, combo, hbox, model_box
from ._workers import Embedder, Embedding, EventBridge, Worker

logger = logging.getLogger(__name__)

ACCEPT_KEY = "n"
SKIP_KEY = "Shift-N"
CATEGORIES = ("training", "validation", "test")
PREVIEW_PREFIX = "sample "

Ref = int | Path
"""A training set as the core opens it: a tracking-table ID or a set folder."""

Opened = tuple[
    AnnotationSession, Batch | None, dict[str, list[int]], int, dict[str, int]
]
"""The session, its first batch, ``(done, total)`` per split, units needing review,
excluded units per split."""


def _summary_text(summary: TrainingSetSummary) -> str:
    where = f"table {summary.table_id}" if summary.table_id else summary.storage
    lines = [f"<b>{summary.name}</b> ({where})"]
    for category in CATEGORIES:
        done, total = summary.progress.get(category, (0, 0))
        if total:
            excluded = summary.excluded.get(category, 0)
            lines.append(
                f"{category.capitalize()}: {done}/{total}"
                + (f" ({excluded} excluded)" if excluded else "")
            )
    for record in summary.sessions[-3:]:
        note = f" — {record.note}" if record.note else ""
        lines.append(
            f"Session {record.id} ({record.started:%Y-%m-%d}, {record.status}): "
            f"{record.n_annotated} annotated{note}"
        )
    return "<br>".join(lines)


def _info_text(info: Mapping[str, Any], n_containers: int) -> str:
    """Images, a sample's dimensions and its channel names, for the Data step."""
    if not info:
        return ""
    sizes = info.get("dimensions") or {}
    dims = ", ".join(f"{k}={sizes[k]}" for k in "XYZCT" if k in sizes)
    names = info.get("channel_names") or []
    parts = [f"{info.get('total_images', 0)} images"]
    if n_containers > 1:
        parts = [f"{n_containers} containers; the first has {parts[0]}"]
    if dims:
        parts.append(f"sample {dims}")
    if names:
        parts.append("channels " + ", ".join(f"{i}: {n}" for i, n in enumerate(names)))
    if info.get("channel_names_vary"):
        parts.append("<i>channel names differ between images</i>")
    return " · ".join(parts)


def _scrolled(widget: QWidget) -> QScrollArea:
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setFrameShape(QScrollArea.Shape.NoFrame)
    # The dock is narrow: wrap and elide instead of scrolling sideways.
    area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    return area


def _describe(item: BatchItem) -> str:
    """One line for the dock: where the image comes from, and which plane."""
    unit = item.unit
    if unit is None:
        return item.annotation_id
    identity = unit.identity
    place = " / ".join(
        p for p in (identity.image_name, identity.well, identity.field) if p
    )
    z = (
        f"z{unit.z_slice}"
        if unit.z_slice >= 0
        else f"z{unit.z_start}-{unit.z_end} {unit.projection}"
    )
    return f"{place} · t{unit.timepoint} c{unit.channel} {z} [{unit.category}]"


def _local_sets(home: Path) -> list[tuple[Ref, TrainingSetSummary]]:
    """Training sets with a folder under ``home`` (read-only)."""
    found: list[tuple[Ref, TrainingSetSummary]] = []
    for config in sorted(home.glob("*/*/config.yaml")):
        try:
            found.append((config.parent, summarize(config.parent)))
        except Exception:  # noqa: BLE001 - a broken folder must not hide the others
            logger.warning("Skipping %s: not a readable training set", config.parent)
    return found


class _Live:
    """State that outlives the Qt widget, so a destroyed dock still ends its session."""

    def __init__(self) -> None:
        self.session: AnnotationSession | None = None
        self.closed = False


def _close_dock(
    live: _Live,
    io: Worker,
    compute: Worker,
    viewer: Any,
    controller: Any,
    *_: Any,
) -> None:
    """End an open session as interrupted (releasing its claims), unbind the keys,
    remove micro-SAM's layers and stop the threads. Safe to call more than once and
    after the widget itself is gone (it touches no widget)."""
    if live.closed:
        return
    live.closed = True
    session, live.session = live.session, None
    if session is not None:
        future = io.run(
            lambda: session.finish(status="interrupted"), lambda _: None, lambda _: None
        )
        try:
            future.result(timeout=30)
        except Exception:  # noqa: BLE001 - closing; the next open closes it anyway
            logger.warning("Could not record the session as interrupted")
    for key in (ACCEPT_KEY, SKIP_KEY):
        with contextlib.suppress(Exception):  # the viewer may be closing too
            viewer.bind_key(key, None, overwrite=True)
    try:
        controller.teardown()
    except Exception:  # noqa: BLE001 - the viewer may be closing too
        logger.debug("micro-SAM teardown after close failed", exc_info=True)
    io.shutdown()
    compute.shutdown()


class OMEROAnnotateDock(QWidget):
    """Annotate an omero-annotate-ai training set with micro-SAM in this viewer."""

    # napari's window, watched for closing. A class default too: Qt may deliver a
    # window event to a dock whose Python side is already being torn down.
    _window: QWidget | None = None

    def __init__(
        self,
        napari_viewer: napari.Viewer,
        *,
        home: Path | None = None,
        core_options: Mapping[str, Any] | None = None,
        controller: MicroSamController | None = None,
        embedder: Embedder | None = None,
    ) -> None:
        super().__init__()
        self._viewer = napari_viewer
        self._home = home_dir(home)
        # Extra TrainingSet.open() arguments (tests pass an image source and fake OMERO).
        self._core_options = dict(core_options or {})
        # id() of the pixels shown -> their unit, for the Segment with model dock.
        self._shown_ids: dict[int, str] = {}
        self._controller = controller or MicroSamController(
            napari_viewer,
            tracker=presegment.PresegmentTracker() if presegment.available() else None,
            annotation_id_of=self._shown_ids.get,
        )
        self._io = Worker("oai-io")
        self._compute = Worker("oai-compute")
        self._embedder = embedder or Embedder(self._compute)
        self._bridge = EventBridge()
        self._bridge.event.connect(self._on_event)
        self._conn: Any = None
        self._sets: list[tuple[Ref, TrainingSetSummary]] = []
        self._sample: int | None = None  # an image of the picked container, to preview
        self._last_ref: Ref | None = None  # the set of the last session, to reselect
        self._cancel_requested = False

        self._live = _Live()
        self._batch: Batch | None = None
        self._cursor = 0
        self._committed: set[int] = set()
        # Images saved in earlier batches of this session (for Prev), with their model.
        # Images saved in earlier batches of this session, for Prev: (id, model).
        # Their pixels are read back from the set's folder when shown again.
        self._history: list[tuple[str, str]] = []
        self._revisit: str | None = None  # one of those, shown again
        self._unsaved: set[str] = set()  # accepted, but the save failed or conflicted
        self._counted: set[str] = set()  # images counted in the progress line
        self._loading = False  # the next batch is being loaded
        self._excluded: set[str] = set()  # excluded in this session
        self._n_excluded: dict[str, int] = {}  # per split, for the progress line
        self._skipped: set[str] = set()
        self._done: dict[str, list[int]] = {}
        self._confirm_empty = False
        self._ready = False
        self._revised = 0
        self._finishing = False  # no Accept/next batch once Finish was pressed
        self._docked = False
        self._window = None

        self._pages = QStackedWidget()
        self._pages.addWidget(self._build_start_page())
        self._pages.addWidget(self._build_annotate_page())
        self._pages.currentChanged.connect(self._fit_page)
        self._fit_page(0)
        layout = QVBoxLayout(self)
        layout.addWidget(self._pages)
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(self.status)

        app = QApplication.instance()
        if app is not None:  # quitting napari mid-session records it as interrupted
            app.aboutToQuit.connect(self._interrupt)
        # Closing or removing the dock (napari deletes it) ends the session too.
        self.destroyed.connect(
            functools.partial(
                _close_dock,
                self._live,
                self._io,
                self._compute,
                napari_viewer,
                self._controller,
            )
        )
        self._refresh()

    @property
    def _session(self) -> AnnotationSession | None:
        return self._live.session

    @_session.setter
    def _session(self, session: AnnotationSession | None) -> None:
        self._live.session = session

    # --- layout -------------------------------------------------------------------

    def _build_start_page(self) -> QWidget:
        """The wizard: 1 Server, 2 Data, 3 Training set (open one or make a new one)."""
        self.steps = QTabWidget()
        self.steps.addTab(_scrolled(self._build_server_step()), "1 Server")
        self.steps.addTab(_scrolled(self._build_data_step()), "2 Data")
        self.steps.addTab(self._build_set_step(), "3 Training set")
        return self.steps

    def _build_server_step(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        connection = QGroupBox("OMERO server")
        form = QFormLayout(connection)
        # Servers logged in to before; one with a saved login needs no password.
        self.server = combo()
        self.server.currentIndexChanged.connect(self._on_server_selected)
        self.forget_button = QPushButton("Forget")
        self.forget_button.setToolTip(
            "Remove this server from the list and end its saved login "
            "(also on the server)"
        )
        self.forget_button.clicked.connect(self._forget_server)
        self.remember = QCheckBox("Stay logged in on this computer (saves a token)")
        self.remember.setChecked(True)
        self.host = QLineEdit()
        self.user = QLineEdit()
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.returnPressed.connect(self._connect)
        self.session_key = QLineEdit()
        self.session_key.setEchoMode(QLineEdit.EchoMode.Password)
        self.session_key.setPlaceholderText("or a session key (e.g. from OMERO.web)")
        self.connect_button = QPushButton("Connect")
        self.connect_button.clicked.connect(self._connect)
        form.addRow("Server", self.server)
        form.addRow("Host", self.host)
        form.addRow("User", self.user)
        form.addRow("Password", self.password)
        form.addRow("Session key", self.session_key)
        form.addRow(self.remember)
        form.addRow(hbox(self.connect_button, self.forget_button))
        self._fill_servers()
        layout.addWidget(connection)
        self.connected_label = QLabel(
            "Sets with a folder on this computer need no server: see step 3."
        )
        self.connected_label.setWordWrap(True)
        layout.addWidget(self.connected_label)
        layout.addStretch()
        return page

    def _build_data_step(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.browser = ContainerBrowser(self._run_io)
        self.browser.picked.connect(self._on_picked)
        self.container_info = QLabel()
        self.container_info.setWordWrap(True)
        self.next_button = QPushButton("Next: training set →")
        self.next_button.setEnabled(False)
        self.next_button.clicked.connect(lambda: self.steps.setCurrentIndex(2))
        layout.addWidget(self.browser)
        layout.addWidget(self.container_info)
        layout.addWidget(self.next_button)
        layout.addStretch()
        return page

    def _build_set_step(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.picked_label = QLabel()
        self.picked_label.setWordWrap(True)
        layout.addWidget(self.picked_label)

        # The sets: open one (or add images to it)
        self.set_list = QListWidget()
        self.set_list.currentRowChanged.connect(self._on_set_selected)
        self.summary = QLabel(
            "Sets with a folder in the home folder are listed here; pick a container "
            "in step 2 to list the sets on OMERO."
        )
        self.summary.setWordWrap(True)
        self.add = {}
        for category, _ in SPLITS:
            box = QSpinBox()
            box.setRange(0, 100_000)
            box.setPrefix("+")
            box.setToolTip(f"Add {category} images to the set")
            self.add[category] = box
        self.review = QCheckBox("Review annotated images (correct their saved masks)")
        self.review.toggled.connect(lambda _: self._sync_action())
        self.list_button = QPushButton("Refresh")
        self.list_button.setEnabled(False)
        self.list_button.clicked.connect(self._refresh)
        self.folder_button = QPushButton("Open folder…")
        self.folder_button.clicked.connect(self._choose_folder)
        add_row = QHBoxLayout()
        add_row.addWidget(QLabel("Add images"))
        for box in self.add.values():
            add_row.addWidget(box)
        layout.addWidget(self.set_list, 1)
        layout.addWidget(self.summary)
        layout.addLayout(add_row)
        layout.addWidget(self.review)
        layout.addWidget(hbox(self.list_button, self.folder_button))

        # A new set: the form opens in its own, wider window
        self.new_dialog = NewSetDialog(self)
        self.new_set = self.new_dialog.panel
        self.preview_button = self.new_dialog.preview_button
        self.preview_button.setEnabled(False)
        self.preview_button.clicked.connect(self._preview)
        self.new_dialog.create_button.clicked.connect(self._create)
        self.new_button = QPushButton("New training set…")
        self.new_button.clicked.connect(self._show_new_dialog)

        # Model, batch size, go
        run = QFormLayout()
        self.model = model_box()
        self.batch_size = QSpinBox()
        self.batch_size.setRange(0, 10_000)
        self.batch_size.setSpecialValueText("all")
        self.batch_size.setToolTip("Images per batch (all: one batch)")
        run.addRow("Model", self.model)
        run.addRow("Batch size", self.batch_size)
        layout.addLayout(run)
        self.open_button = QPushButton("Annotate")
        self.open_button.setEnabled(False)
        self.open_button.clicked.connect(self._open_selected)
        self.cancel_button = QPushButton("Cancel")
        self.cancel_button.setVisible(False)
        self.cancel_button.clicked.connect(self._request_cancel)
        layout.addWidget(hbox(self.open_button, self.new_button, self.cancel_button))
        self._sync_action()
        return page

    def _build_annotate_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        self.progress_label = QLabel()
        self.current_label = QLabel()
        self.current_label.setWordWrap(True)
        self.notice = QLabel()  # lasting warnings: needs review, claims, conflicts
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet("color: #d9534f;")
        self.busy = QProgressBar()
        self.busy.setRange(0, 0)
        self.busy.setVisible(False)
        buttons = QHBoxLayout()
        self.prev_button = QPushButton("◀ Prev")
        self.accept_button = QPushButton("Accept [N]")
        self.skip_button = QPushButton("Skip [Shift-N]")
        self.exclude_button = QPushButton("Exclude")
        self.exclude_button.setToolTip(
            "Leave this image out of the training set for good (e.g. out of focus): "
            "it counts as done and is not exported. Prev and Accept undo it."
        )
        self.prev_button.clicked.connect(self._prev)
        self.accept_button.clicked.connect(self._accept)
        self.skip_button.clicked.connect(self._skip)
        self.exclude_button.clicked.connect(self._exclude)
        for button in (
            self.prev_button,
            self.accept_button,
            self.skip_button,
            self.exclude_button,
        ):
            button.setEnabled(False)
            buttons.addWidget(button)
        self.note = QLineEdit()
        self.note.setPlaceholderText(
            "Session note (optional), e.g. 'nuclei only, skipped small debris'"
        )
        self.finish_button = QPushButton("Finish session")
        self.finish_button.clicked.connect(self._finish)
        for widget in (self.progress_label, self.current_label, self.notice, self.busy):
            layout.addWidget(widget)
        layout.addLayout(buttons)
        layout.addWidget(self.note)
        layout.addWidget(self.finish_button)
        layout.addStretch()
        return page

    def _fit_page(self, index: int) -> None:
        """Size the dock to the shown page only: a stacked widget otherwise keeps
        the minimum height of its tallest page, so the short annotate page could not
        be shrunk to make room for micro-SAM's dock below it."""
        for i in range(self._pages.count()):
            policy = (
                QSizePolicy.Policy.Preferred
                if i == index
                else QSizePolicy.Policy.Ignored
            )
            self._pages.widget(i).setSizePolicy(policy, policy)
        self._pages.updateGeometry()

    # --- start page ---------------------------------------------------------------

    def _connect(self) -> None:
        host, user, password, key = (
            self.host.text().strip(),
            self.user.text().strip(),
            self.password.text(),
            self.session_key.text().strip(),
        )
        self.password.clear()  # never kept, also not after a failed login
        self.session_key.clear()
        login = None if (password or key) else login_for(host, user)
        if login is not None:
            self._connect_saved(login)
            return
        if not (host and (key or (user and password))):
            self._say(
                "Fill in host, and user and password or a session key.", error=True
            )
            return

        remember = self.remember.isChecked()

        def connect() -> tuple[Any, str]:
            # The password is never stored; "Stay logged in" saves a token instead.
            omero = SimpleOMEROConnection()
            if key:
                return omero.join_session(host, key), ""  # closing it only detaches
            conn = omero.create_connection_from_config(
                {
                    "host": host,
                    "username": user,
                    "password": password,
                    "remember": remember,
                }
            )
            if not remember:
                return conn, ""
            if omero.saved_login is None:
                return conn, " (the login could not be saved)"
            return conn, " Login saved: next time no password needed."

        self._run_connect(connect, host)

    def _run_connect(self, connect: Callable[[], tuple[Any, str]], host: str) -> None:
        def done(result: tuple[Any, str]) -> None:
            self._conn, note = result
            self._fill_servers()
            self.connect_button.setEnabled(True)
            self.list_button.setEnabled(True)
            self.connected_label.setText(f"Connected to <b>{host}</b>.")
            self.browser.set_connection(self._conn)
            self.steps.setCurrentIndex(1)
            self._sync_action()
            self._say(f"Connected to {host}. Find your data in step 2.{note}")

        def failed(exc: BaseException) -> None:
            self.connect_button.setEnabled(True)
            self._on_error(exc)

        self.connect_button.setEnabled(False)
        self._say(f"Connecting to {host}…")
        self._io.run(connect, done, failed)

    def _fill_servers(self) -> None:
        """List the known servers; select (and fill in) the most recent one."""
        self.server.blockSignals(True)
        self.server.clear()
        self.server.addItem("New server", None)
        for server in SimpleOMEROConnection().known_servers():
            self.server.addItem(server.label, server)
        self.server.setCurrentIndex(min(1, self.server.count() - 1))
        self.server.blockSignals(False)
        self._on_server_selected()

    def _on_server_selected(self) -> None:
        server: KnownServer | None = self.server.currentData()
        self.forget_button.setEnabled(server is not None)
        self.password.clear()
        self.password.setPlaceholderText(
            "not needed: saved login" if server and server.login else ""
        )
        if server is not None:
            self.host.setText(server.host)
            self.user.setText(server.username)

    def _connect_saved(self, login: SavedLogin) -> None:
        def connect() -> tuple[Any, str]:
            return SimpleOMEROConnection().connect_saved(login), ""

        self._run_connect(connect, login.host)

    def _forget_server(self) -> None:
        server: KnownServer | None = self.server.currentData()
        if server is None:
            return

        def forgotten(_: None) -> None:
            self._fill_servers()
            self._say(f"Forgot {server.label}.")

        self._io.run(
            lambda: SimpleOMEROConnection().forget_server(server),
            forgotten,
            self._on_error,
        )

    def _run_io(self, fn: Callable[[], Any], done: Callable[[Any], None]) -> None:
        self._io.run(fn, done, self._on_error)

    # --- data and training sets ---------------------------------------------------

    def _on_picked(self) -> None:
        """New picks: list their sets, read the first one's channels (and wells)."""
        picked, kind, conn = self.browser.selected, self.browser.kind, self._conn
        self.next_button.setEnabled(bool(picked))
        self.preview_button.setEnabled(False)
        self._sample = None
        self.new_set.show_wells(kind in WELL_CONTAINERS)
        self.new_set.wells.load({}, set())
        self.container_info.setText("")
        self.picked_label.setText(
            f"<b>{kind.capitalize()}</b>: " + ", ".join(self.browser.names())
            if picked
            else "No container picked (step 2): only local sets are listed."
        )
        self._refresh()
        self._sync_action()
        if conn is None or not picked:
            return

        def read() -> tuple[dict[str, Any], Any]:
            info = get_container_info(conn, kind, picked[0]) or {}
            wells = (
                plate_well_metadata(conn, kind, picked)
                if kind in WELL_CONTAINERS
                else None
            )
            return info, wells

        def show(result: tuple[dict[str, Any], Any]) -> None:
            if self.browser.selected != picked:
                return  # the picks changed meanwhile
            info, wells = result
            self.container_info.setText(_info_text(info, len(picked)))
            sizes = info.get("dimensions") or {}
            names = info.get("channel_names") or [
                f"Channel {i}" for i in range(int(sizes.get("C") or 1))
            ]
            self.new_set.channels.set_channels([str(n) for n in names])
            if not self.new_set.name.text() and info.get("container_name"):
                self.new_set.name.setText(str(info["container_name"]))
            self._sample = info.get("sample_image_id")
            self.preview_button.setEnabled(self._sample is not None)
            if wells is not None:
                self.new_set.wells.load(*wells)

        self._run_io(read, show)

    def _refresh(self) -> None:
        conn, home = self._conn, self._home
        picked, kind = self.browser.selected, self.browser.kind

        def list_sets() -> list[tuple[Ref, TrainingSetSummary]]:
            found = _local_sets(home)
            if conn is not None and picked:
                listed = list_training_sets(conn, kind, picked[0])
                ids = {info.table_id for info in listed}
                found = [(r, s) for r, s in found if s.table_id not in ids]
                found += [(i.table_id, summarize(i.table_id, conn)) for i in listed]
            return found

        self._io.run(list_sets, self._show_sets, self._on_error)

    def _show_sets(self, sets: list[tuple[Ref, TrainingSetSummary]]) -> None:
        self._sets = sets
        self.set_list.clear()
        for _ref, summary in sets:
            done = sum(d for d, _ in summary.progress.values())
            total = sum(t for _, t in summary.progress.values())
            where = f"table {summary.table_id}" if summary.table_id else "local"
            self.set_list.addItem(
                QListWidgetItem(f"{summary.name}  ({done}/{total}, {where})")
            )
        if sets:
            refs = [ref for ref, _ in sets]
            last = self._last_ref
            self.set_list.setCurrentRow(refs.index(last) if last in refs else 0)
        else:
            self.summary.setText(
                "No training sets here yet: make one with New training set…"
            )
        self._sync_action()

    def _on_set_selected(self, row: int) -> None:
        if 0 <= row < len(self._sets):
            self.summary.setText(_summary_text(self._sets[row][1]))
        self._sync_action()

    def _sync_action(self) -> None:
        """Annotate the picked set; a new set needs a connection and a container."""
        busy = self.cancel_button.isVisible()
        self.open_button.setText("Review" if self.review.isChecked() else "Annotate")
        ready = 0 <= self.set_list.currentRow() < len(self._sets)
        self.open_button.setToolTip("" if ready else "Pick a training set first")
        self.open_button.setEnabled(ready and not busy)
        can_create = self._conn is not None and bool(self.browser.selected)
        self.new_button.setToolTip(
            "Make a training set from the picked containers"
            if can_create
            else "Connect (step 1) and pick a container (step 2) first"
        )
        self.new_button.setEnabled(can_create and not busy)
        self.new_dialog.create_button.setEnabled(can_create and not busy)

    def _show_new_dialog(self) -> None:
        kind = self.browser.kind.capitalize()
        names = ", ".join(self.browser.names())
        self.new_dialog.heading.setText(f"<b>{kind}</b>: {names}")
        self.new_dialog.error.clear()
        self.new_dialog.show()
        self.new_dialog.raise_()
        self.new_dialog.activateWindow()

    def _choose_folder(self) -> None:
        folder = QFileDialog.getExistingDirectory(
            self, "Training set folder", str(self._home)
        )
        if folder:
            self._open(Path(folder), Path(folder).name)

    def _open_selected(self) -> None:
        row = self.set_list.currentRow()
        if 0 <= row < len(self._sets):
            ref, summary = self._sets[row]
            self._open(ref, summary.name)

    def _open(self, ref: Ref, name: str) -> None:
        conn, home, options = self._conn, self._home, self._core_options
        add = {category: box.value() for category, box in self.add.items()}

        def open_set() -> TrainingSet:
            ts = TrainingSet.open(
                ref,
                conn,
                home=home,
                events=self._bridge.sink,
                cancel=lambda: self._cancel_requested,
                **options,
            )
            if any(add.values()):
                current = ts.config.training
                ts.extend(
                    **{
                        key: getattr(current, key) + add[category]
                        for category, key in SPLITS
                    }
                )
            return ts

        self._start(
            open_set,
            f"Opening {name} (repairing it if a run was interrupted)…",
            review=self.review.isChecked(),
        )

    def _create(self) -> None:
        error = self.new_dialog.error
        if self._conn is None or not self.browser.selected:
            error.setText("Connect (step 1) and pick a container (step 2) first.")
            return
        try:
            config = self.new_set.form(
                self.browser.kind,
                self.browser.selected,
                self.model.currentData(),
                self.batch_size.value(),
            ).to_config()
        except ValueError as exc:  # a field: shown in the form, nothing created
            error.setText(str(exc))
            return
        self.new_dialog.hide()
        conn, home, options = self._conn, self._home, self._core_options

        def create() -> TrainingSet:
            return TrainingSet.create(
                config,
                conn,
                home=home,
                events=self._bridge.sink,
                cancel=lambda: self._cancel_requested,
                **options,
            )

        self._start(create, f"Creating {config.name}: picking the images…")

    def _start(
        self, make: Callable[[], TrainingSet], message: str, *, review: bool = False
    ) -> None:
        """Open or create a set on the IO thread, start a session, show its first image."""
        model, batch_size = self.model.currentData(), self.batch_size.value() or None
        try:
            self._controller.check_layers()  # before anything is claimed
        except LayerConflict as exc:
            self._say(str(exc), error=True)
            return
        self._cancel_requested = False
        self._finishing = False
        self.notice.clear()  # events from opening (claims held elsewhere) add to it

        def open_set() -> Opened:
            ts = make()
            self._last_ref = ts.table_id if ts.table_id is not None else ts.bundle_dir
            done = {c: [0, 0] for c in CATEGORIES}
            excluded: dict[str, int] = dict.fromkeys(CATEGORIES, 0)
            flagged = 0
            for row in ts.units():
                done[row.category][1] += 1
                done[row.category][0] += int(row.processed)
                excluded[row.category] += int(row.excluded)
                flagged += (row.error or "").startswith(NEEDS_REVIEW)
            session = ts.start_session(
                review=review, model=model, batch_size=batch_size
            )
            try:
                batch = session.next_batch()
            except BaseException:  # incl. Cancelled: record it, release its claims
                session.finish(status="interrupted")
                raise
            return session, batch, done, flagged, excluded

        def opened(result: Opened) -> None:
            self._session, batch, self._done, flagged, self._n_excluded = result
            self._revised = 0
            self._set_start_controls(True)
            self.cancel_button.setVisible(False)
            for box in self.add.values():
                box.setValue(0)
            self._remove_preview()
            self._skipped.clear()
            self._history, self._revisit = [], None
            self._unsaved, self._counted, self._excluded = set(), set(), set()
            self._bind_keys(True)
            self._pages.setCurrentIndex(1)
            self._start_batch(batch)
            if flagged:
                self._notify(
                    f"{flagged} image(s) need review: the local mask differs from the "
                    "one on OMERO, so they are skipped (see Troubleshooting)."
                )

        self._set_start_controls(False)
        self.cancel_button.setVisible(True)
        self._say(message)
        self._io.run(open_set, opened, self._on_error)

    def _preview(self) -> None:
        """Each channel of the sample image (first plane) as a layer, named after it."""
        conn, image_id = self._conn, self._sample
        if conn is None or image_id is None:
            return
        rows = list(self.new_set.channels.rows)

        def read() -> list[np.ndarray]:
            pixels = conn.getObject("Image", image_id).getPrimaryPixels()
            return [pixels.getPlane(0, row.index, 0) for row in rows]

        def show(planes: list[np.ndarray]) -> None:
            self._remove_preview()
            for row, plane in zip(rows, planes, strict=True):
                self._viewer.add_image(
                    plane,
                    name=f"{PREVIEW_PREFIX}{row.index}: {row.name}",
                    colormap=row.colormap,
                    blending="additive",
                )
            self._say("Sample image shown; its layers are removed when you start.")

        self._say("Loading the sample image…")
        self._run_io(read, show)

    def _remove_preview(self) -> None:
        for layer in list(self._viewer.layers):
            if layer.name.startswith(PREVIEW_PREFIX):
                self._viewer.layers.remove(layer)

    def _request_cancel(self) -> None:
        self._cancel_requested = True
        self._say("Cancelling…")

    # --- annotate page ------------------------------------------------------------

    def _start_batch(self, batch: Batch | None) -> None:
        self._loading = False
        if self._finishing:
            return  # Finish ends every open batch (and releases its claims)
        session = self._session
        if batch is not None and (
            batch.is_volumetric
            or all(i.annotation_id in self._skipped for i in batch.items)
        ):
            # 3D, or only skipped images left: hand the batch back and stop.
            leftover = batch
            if session is not None:
                self._io.run(
                    lambda: session.release(leftover), lambda _: None, self._on_error
                )
            if batch.is_volumetric:
                self._say(
                    "3D training sets are not supported in the plugin yet.", error=True
                )
                self._batch = None
                self._set_buttons(False)
                return
            batch = None
        self._batch, self._committed = batch, set()
        if batch is None:
            self._no_images_left()
            return
        first = next(
            (
                i
                for i, item in enumerate(batch.items)
                if item.annotation_id not in self._skipped
            ),
            0,
        )
        self._show(first)

    def _embedding_path(self, batch: Batch, index: int) -> Path:
        embeddings = batch.embedding_dir or batch.mask_dir / "embeddings"
        embeddings.mkdir(parents=True, exist_ok=True)
        return embeddings / f"embedding_{index:05}.zarr"

    def _saved_ids(self, batch: Batch, indices: Iterable[int]) -> list[str]:
        """The images among ``indices`` that are saved (their save did not fail)."""
        ids = [batch.items[i].annotation_id for i in indices]
        return [i for i in ids if i not in self._unsaved]

    def _show(self, index: int) -> None:
        """Show image ``index`` of the current batch; a saved one with its mask."""
        batch = self._batch
        if batch is None:
            return
        self._cursor, self._revisit = index, None
        item = batch.items[index]
        saved = index in self._committed
        self.current_label.setText(
            f"Image {index + 1}/{len(batch.items)}: {_describe(item)}"
            + (" (saved)" if saved else "")
            + (
                " (excluded: Accept saves it after all)"
                if item.annotation_id in self._excluded
                else ""
            )
        )
        path = self._embedding_path(batch, index)

        def current() -> bool:
            return (
                self._batch is batch and self._cursor == index and self._revisit is None
            )

        if saved:
            self._show_saved_unit(
                item.annotation_id, path, batch.model_type, current, item.context
            )
            return
        # A copy: the viewer's edits never touch the saved mask, which stays the
        # reference for "unchanged".
        start = (
            None if item.initial_mask is None else item.initial_mask.astype(np.uint32)
        )
        self._register_shown(item.pixels, item.annotation_id, item.context)
        self._present(
            item.pixels, path, batch.model_type, start, False, current, item.context
        )
        self._prefetch(batch, index)

    def _show_earlier(self, annotation_id: str, model_type: str) -> None:
        """Show an image saved in an earlier batch of this session."""
        session = self._session
        if session is None:
            return
        self._revisit = annotation_id
        self.current_label.setText(f"Saved earlier: {annotation_id}")
        path = session.scratch / f"{annotation_id}.zarr"
        self._show_saved_unit(
            annotation_id, path, model_type, lambda: self._revisit == annotation_id
        )

    def _show_saved_unit(
        self,
        annotation_id: str,
        path: Path,
        model_type: str,
        current: Callable[[], bool],
        context: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        """Read a saved image and its mask from the set's folder (on the IO thread,
        so after its save), then show them (with ``context`` channels if known)."""
        session = self._session
        if session is None:
            return
        self._wait(None)

        def loaded(unit: tuple[np.ndarray, np.ndarray]) -> None:
            if self._finishing or not current():
                return
            pixels, mask = unit
            self._register_shown(pixels, annotation_id, context)
            self._present(
                pixels, path, model_type, mask.astype(np.uint32), True, current, context
            )

        self._io.run(
            lambda: session.saved_unit(annotation_id), loaded, self._on_image_error
        )

    def _wait(self, pixels: np.ndarray | None) -> None:
        """No Accept/Skip/Prev until the image is ready; the viewer shows it dimmed."""
        self._confirm_empty, self._ready = False, False
        self._update_progress()
        self._set_buttons(False)
        self._controller.hold(pixels)
        self.busy.setVisible(True)

    def _present(
        self,
        pixels: np.ndarray,
        path: Path,
        model_type: str,
        start: np.ndarray | None,
        saved: bool,
        current: Callable[[], bool],
        context: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        """Compute (or load) the embedding of ``pixels``, then hand it to micro-SAM
        with the objects ``start`` and the ``context`` channels; ``current()`` says
        whether the user is still on this image by then."""
        self._wait(pixels)
        self._say("Computing the image embedding…")

        def ready(embedding: Embedding) -> None:
            if self._finishing or not current():
                return  # the user moved on (or finished) meanwhile
            self.busy.setVisible(False)
            try:
                batch = self._batch
                self._controller.show(
                    pixels,
                    embedding,
                    model_type,
                    start,
                    context,
                    batch.context_colormaps if batch else {},
                    batch.colormap if batch else "gray",
                )
            except Exception as exc:  # noqa: BLE001 - shown to the user, logged
                self._on_image_error(exc)
                return
            self._ready = True
            self._set_buttons(True)
            self._say(
                "Correct the saved objects, then Accept (unchanged masks stay as they are)."
                if saved or self._reviewing
                else "Segment with micro-SAM, commit objects, then Accept."
            )

        self._embedder.compute(pixels, path, model_type, ready, self._on_image_error)

    def _prefetch(self, batch: Batch, index: int) -> None:
        """Compute the next image's embedding while this one is annotated; showing it
        then only loads it. Errors surface when it is shown."""
        following = self._todo(batch, index)
        if following:
            nxt = following[0]
            self._embedder.compute(
                batch.items[nxt].pixels,
                self._embedding_path(batch, nxt),
                batch.model_type,
                lambda _embedding: None,
                lambda _exc: None,
            )

    def _todo(self, batch: Batch, after: int) -> list[int]:
        """Images of ``batch`` after position ``after`` not yet saved or skipped."""
        return [
            i
            for i in range(after + 1, len(batch.items))
            if i not in self._committed
            and batch.items[i].annotation_id not in self._skipped
            and batch.items[i].annotation_id not in self._excluded
        ]

    def _accept(self) -> None:
        batch, session = self._batch, self._session
        if session is None or not self._ready or self._finishing or self._loading:
            return
        if self._revisit is None and batch is None:
            return
        mask = self._controller.current_mask()
        if not mask.any() and not self._confirm_empty:
            self._confirm_empty = True
            self._say(
                "No objects committed. Press Accept again to save this image as empty."
            )
            return
        if self._revisit is not None:
            self._revise(session, self._revisit, mask)
            self._resume()
            return
        assert batch is not None
        index = self._cursor
        item = batch.items[index]
        if index in self._committed:  # saved earlier in this batch: replace it
            self._revise(session, item.annotation_id, mask)
            self._advance()
            return
        if item.annotation_id in self._excluded:  # saved after all
            self._excluded.discard(item.annotation_id)
            self._count_excluded(item, -1)
        path = batch.mask_dir / f"seg_{index:05}.tif"
        initial = item.initial_mask
        if initial is not None and np.array_equal(mask, initial):
            mask = initial  # unchanged: same dtype too, so the review keeps the upload
        else:
            mask = mask.astype(np.uint32)
        tifffile.imwrite(path, mask, compression="zlib")
        self._committed.add(index)
        self._skipped.discard(item.annotation_id)
        result = {item.annotation_id: path}
        proposed = self._proposed(item.annotation_id)
        # The OMERO config is replaced once, at finish, not after every image.
        self._io.run(
            lambda: session.commit(
                batch,
                result,
                publish_config=False,
                segmented_with={item.annotation_id: proposed} if proposed else None,
            ),
            lambda report: self._unsaved.update(report.failed, report.conflicts),
            self._on_error,
        )
        self._advance()

    def _register_shown(
        self,
        pixels: np.ndarray,
        annotation_id: str,
        context: Mapping[str, np.ndarray] | None,
    ) -> None:
        """Remember which unit the arrays shown belong to (the image and its context
        channels), so a Segment with model run on any of them is credited to that unit."""
        self._shown_ids[id(pixels)] = annotation_id
        for channel in (context or {}).values():
            self._shown_ids[id(channel)] = annotation_id

    def _proposed(self, annotation_id: str) -> str | None:
        """The model that proposed objects for this image (Segment with model dock), if any."""
        tracker = getattr(self._controller, "tracker", None)
        return None if tracker is None else tracker.segmented_with(annotation_id)

    def _revise(
        self, session: AnnotationSession, annotation_id: str, mask: np.ndarray
    ) -> None:
        """Save corrected objects of an image saved earlier in this session."""
        proposed = self._proposed(annotation_id)

        def revise() -> str:
            # The session's folder is inside the set's folder: the mask moves into
            # place on the same filesystem.
            path = session.scratch / f"{annotation_id}_mask.tif"
            tifffile.imwrite(path, mask.astype(np.uint32), compression="zlib")
            return session.revise(
                annotation_id, path, publish_config=False, segmented_with=proposed
            )

        def revised(outcome: str) -> None:
            if outcome == "failed":
                self._notify(
                    f"The correction of {annotation_id} could not be uploaded; "
                    "the earlier mask is kept."
                )
            if outcome in ("failed", "conflict"):
                self._unsaved.add(annotation_id)

        self._io.run(revise, revised, self._on_error)

    def _skip(self) -> None:
        # Also without a shown image: an image whose embedding failed can be skipped.
        if self._finishing or self._loading:
            return
        if self._revisit is not None:  # leave the saved image as it is
            self._resume()
            return
        if self._batch is None:
            return
        if self._cursor not in self._committed:
            self._skipped.add(self._batch.items[self._cursor].annotation_id)
        self._advance()

    def _exclude(self) -> None:
        """Leave the current image out for good: done, not shown again, not
        exported. Works also when the image could not be shown."""
        batch, session = self._batch, self._session
        if (
            batch is None
            or session is None
            or self._finishing
            or self._loading
            or not self._can_exclude()
        ):
            return
        index = self._cursor
        item = batch.items[index]
        annotation_id = item.annotation_id
        self._excluded.add(annotation_id)
        self._skipped.discard(annotation_id)
        self._count_excluded(item, +1)

        def excluded(ids: tuple[str, ...]) -> None:
            if annotation_id in ids or annotation_id not in self._excluded:
                return
            # Another computer saved (or excluded) it first: theirs is kept. It is
            # done, but not by this session: never offered here again.
            self._excluded.discard(annotation_id)
            self._count_excluded(item, -1, done=False)
            self._committed.add(index)
            self._unsaved.add(annotation_id)
            self._notify(
                f"{annotation_id} was done on another computer meanwhile; "
                "theirs is kept."
            )

        def failed(exc: BaseException) -> None:
            # Not marked at all (a table write failure keeps the local mark): the
            # image stays to do.
            if not isinstance(exc, TableWriteError) and annotation_id in self._excluded:
                self._excluded.discard(annotation_id)
                self._count_excluded(item, -1)
            self._on_error(exc)

        self._io.run(
            lambda: session.exclude(batch, [annotation_id], publish_config=False),
            excluded,
            failed,
        )
        self._advance()

    def _count_excluded(self, item: BatchItem, step: int, *, done: bool = True) -> None:
        """Keep the progress line right: an excluded image counts as done."""
        category = item.unit.category if item.unit is not None else None
        if category in self._done:
            self._n_excluded[category] = self._n_excluded.get(category, 0) + step
            if done:
                self._done[category][0] += step
            self._update_progress()

    def _prev(self) -> None:
        """Back one image: within the batch (saved or skipped), then through the
        images saved in earlier batches of this session."""
        if self._finishing or self._loading or self._session is None:
            return
        batch = self._batch
        if self._revisit is None and batch is not None:
            earlier = [
                i
                for i in range(self._cursor)
                if batch.items[i].annotation_id not in self._unsaved
            ]
            if earlier:
                self._show(earlier[-1])
                return
        saved = [e for e in self._history if e[0] not in self._unsaved]
        ids = [annotation_id for annotation_id, _ in saved]
        if self._revisit is not None and self._revisit in ids:
            saved = saved[: ids.index(self._revisit)]
        if saved:
            self._show_earlier(*saved[-1])

    def _resume(self) -> None:
        """From an image of an earlier batch back to the current batch."""
        self._revisit = None
        if self._batch is None:
            self._no_images_left()
            return
        self._cursor = -1
        self._advance()

    def _no_images_left(self) -> None:
        self._ready = False
        self._set_buttons(False)
        self.prev_button.setEnabled(bool(self._history))
        self.current_label.setText("No images left in this session.")
        self._say(
            "All images are done or skipped. Prev goes back to saved images; "
            "add a note and finish the session."
        )

    def _advance(self) -> None:
        batch, session = self._batch, self._session
        if batch is None or session is None or self._finishing or self._loading:
            return
        todo = self._todo(batch, self._cursor)
        if todo:
            self._show(todo[0])
            return
        saved = self._saved_ids(batch, sorted(self._committed))
        self._history += [(annotation_id, batch.model_type) for annotation_id in saved]

        def next_batch() -> Batch | None:
            session.release(batch)
            return session.next_batch()

        self._loading = True
        self._ready = False  # no Accept/Skip (also by key) until the next image shows
        self._set_buttons(False)
        self._controller.hold(None)
        self._io.run(next_batch, self._start_batch, self._on_error)

    def _finish(self) -> None:
        session = self._session
        if session is None:
            return
        note = self.note.text().strip() or None
        batch = self._batch
        self._finishing, self._ready = True, False
        self._bind_keys(False)

        def finish() -> int:
            if batch is not None:
                session.release(batch)
            return session.finish(note)

        def finished(annotated: int) -> None:
            reviewed = self._reviewing
            self._finishing = False
            self._session = self._batch = None
            self._history, self._revisit = [], None
            self._bind_keys(False)
            self._controller.teardown()
            self.note.clear()
            self._pages.setCurrentIndex(0)
            done = "revised" if reviewed else "annotated"
            self._say(f"Session finished: {annotated} image(s) {done}.")
            self._refresh()

        def failed(exc: BaseException) -> None:
            self._finishing = False  # let the user try Finish again
            self._bind_keys(True)
            self._on_error(exc)

        self._set_buttons(False)
        self.finish_button.setEnabled(False)
        self._io.run(finish, finished, failed)

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        """Once docked, watch napari's window: closing it interrupts the session."""
        window = self.window()
        if window is not self and window is not self._window:
            window.installEventFilter(self)
            self._window = window
        super().showEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        """Closing the viewer window (napari keeps running, e.g. from Jupyter)
        records the session as interrupted and releases its claims - once the close
        really happened: napari may ask for confirmation, and the user may cancel."""
        if watched is self._window:
            kind = event.type()
            if kind == QEvent.Type.Close:
                QTimer.singleShot(0, self._interrupt_if_window_closed)
            elif kind == QEvent.Type.Hide and not event.spontaneous():
                self._interrupt_if_window_closed()  # hidden by close(), not minimised
        return super().eventFilter(watched, event)

    def _interrupt_if_window_closed(self) -> None:
        if self._window is not None and not self._window.isVisible():
            self._interrupt()

    def event(self, event: QEvent) -> bool:
        """Taken out of napari (dock removed): end the session and stop."""
        if event.type() == QEvent.Type.ParentChange:
            if self.parent() is not None:
                self._docked = True
            elif self._docked:
                self._shutdown()
        return super().event(event)

    def _shutdown(self) -> None:
        _close_dock(self._live, self._io, self._compute, self._viewer, self._controller)

    def _interrupt(self) -> None:
        """Record a session still open when napari closes as interrupted.

        Finishing releases the claims of its open batches, so other computers (and
        this one) can take those images at once.
        """
        session = self._session
        if session is None:
            return
        self._session = None
        future = self._io.run(
            lambda: session.finish(status="interrupted"),
            lambda _: None,
            self._on_error,
        )
        try:
            future.result(timeout=30)
        except Exception:  # noqa: BLE001 - quitting; the next open closes it anyway
            logger.warning("Could not record the session as interrupted")

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        """Record an open session as interrupted, then stop the background threads."""
        self._shutdown()
        super().closeEvent(event)

    # --- helpers ------------------------------------------------------------------

    @property
    def _reviewing(self) -> bool:
        return self._session is not None and self._session.review

    def _on_event(self, event: Event) -> None:
        if isinstance(event, UnitCommitted):
            if event.annotation_id in self._counted:
                return  # corrected again with Prev: counted already
            self._counted.add(event.annotation_id)
            if self._reviewing:
                self._revised += 1
            else:
                category = self._category_of(event.annotation_id)
                if category:
                    self._done[category][0] += 1
            self._update_progress()
        elif isinstance(event, UnitConflict):
            self._notify(
                f"{event.annotation_id} was saved on another computer first; yours is "
                f"kept as {event.mask_file}"
            )
        elif isinstance(event, ClaimsHeld):
            self._notify(
                f"{event.units} image(s) are being annotated on another computer "
                "and are skipped."
            )
        elif isinstance(event, ClaimsReleased):
            self._say(f"Released {event.units} image(s) an earlier run left claimed.")
        elif isinstance(event, UploadFailed):
            self._say(
                f"Upload failed for {event.annotation_id}: {event.error}", error=True
            )
        elif isinstance(event, ReconcileAction):
            self._say(f"Repaired {event.annotation_id}: {event.action} {event.detail}")

    def _category_of(self, annotation_id: str) -> str | None:
        if self._batch is None:
            return None
        for item in self._batch.items:
            if item.annotation_id == annotation_id and item.unit is not None:
                return item.unit.category
        return None

    def _update_progress(self) -> None:
        parts = [
            f"{c.capitalize()} {d}/{t}"
            + (f" ({x} excluded)" if (x := self._n_excluded.get(c, 0)) else "")
            for c, (d, t) in self._done.items()
            if t
        ]
        if self._reviewing:
            parts.append(f"revised {self._revised}")
        self.progress_label.setText(" · ".join(parts))

    def _set_buttons(self, enabled: bool) -> None:
        for button in (self.accept_button, self.skip_button, self.prev_button):
            button.setEnabled(enabled)
        self.exclude_button.setEnabled(enabled and self._can_exclude())
        self.finish_button.setEnabled(self._session is not None)

    def _can_exclude(self) -> bool:
        """An image of the current batch not saved yet (saved ones keep their mask);
        also one that could not be shown."""
        return (
            self._batch is not None
            and not self._reviewing
            and self._revisit is None
            and self._cursor not in self._committed
            and self._batch.items[self._cursor].annotation_id not in self._excluded
        )

    def _bind_keys(self, on: bool) -> None:
        self._viewer.bind_key(
            ACCEPT_KEY, (lambda _v: self._accept()) if on else None, overwrite=True
        )
        self._viewer.bind_key(
            SKIP_KEY, (lambda _v: self._skip()) if on else None, overwrite=True
        )

    def _on_error(self, exc: BaseException) -> None:
        self.busy.setVisible(False)
        self.cancel_button.setVisible(False)
        self.connect_button.setEnabled(True)
        self._set_start_controls(True)
        self._set_buttons(self._ready)
        self._say(f"{type(exc).__name__}: {exc}", error=True)

    def _on_image_error(self, exc: BaseException) -> None:
        """The image could not be shown: Skip moves on, Prev goes back."""
        self._on_error(exc)
        if self._session is not None and not self._finishing and not self._loading:
            self.skip_button.setEnabled(True)
            self.prev_button.setEnabled(True)
            self.exclude_button.setEnabled(self._can_exclude())

    def _set_start_controls(self, enabled: bool) -> None:
        for widget in (self.folder_button, self.review, self.browser):
            widget.setEnabled(enabled)
        if enabled:
            self._sync_action()
        else:
            self.open_button.setEnabled(False)

    def _notify(self, text: str) -> None:
        """Add a lasting warning to the annotate page (status messages get replaced)."""
        lines = [line for line in self.notice.text().split("<br>") if line]
        self.notice.setText("<br>".join([*lines, html.escape(text)]))

    def _say(self, text: str, *, error: bool = False) -> None:
        self.status.setStyleSheet("color: #d9534f;" if error else "")
        self.status.setText(text)
