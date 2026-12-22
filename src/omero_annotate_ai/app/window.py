# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The app's one window: pages in a stack, one message line at the bottom.

Every call into the core and to OMERO runs on the window's IO worker, every model
call on its compute worker (one thread each, from the napari plugin). Pages ask the
window to go elsewhere (:meth:`MainWindow.open_set`, :meth:`MainWindow.go_home`, ...).
"""

from __future__ import annotations

import logging
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..bundle import home_dir
from ..errors import ConnectionFailed, OmeroAnnotateAIError
from ..napari_plugin._workers import Worker
from . import theme
from .background import Background, JobLine
from .models import ModelError, ModelWorkers
from .run_model import outlined_in

logger = logging.getLogger(__name__)

APP_NAME = "OMERO Annotate"
Ref = int | Path
"""A training set as the core opens it: a tracking-table ID or a set folder."""


def sentence(exc: BaseException, doing: str) -> tuple[str, str]:
    """What to tell the user about ``exc`` (one or two sentences) and the details
    for *Copy details*."""
    details = "".join(traceback.format_exception(exc))
    if isinstance(exc, ModelError):
        return str(exc), exc.details or details
    if isinstance(exc, ConnectionFailed):
        return (
            str(exc).splitlines()[0]
            or "The connection to OMERO failed. Check the network and log in again.",
            details,
        )
    if isinstance(exc, OmeroAnnotateAIError | ValueError):
        text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        return text or f"Could not {doing}.", details
    return (
        f"Could not {doing}. Copy the details and send them to whoever looks after "
        "the app.",
        details,
    )


class MessageLine(QFrame):
    """One line at the bottom of the window; *Copy details* when there are any."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "bar-bottom")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 4, 8, 4)
        self.text = QLabel()
        self.text.setWordWrap(True)
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.copy = QPushButton("Copy details")
        self.copy.setProperty("role", "link")
        self.copy.clicked.connect(self._copy)
        self.action = QPushButton()
        self.action.setProperty("role", "link")
        self.action.clicked.connect(lambda _=False: self._act())
        self._act: Callable[[], Any] = self.clear
        hide = QPushButton("Close")
        hide.setProperty("role", "link")
        hide.clicked.connect(self.clear)
        layout.addWidget(self.text, 1)
        layout.addWidget(self.action)
        layout.addWidget(self.copy)
        layout.addWidget(hide)
        self.details = ""
        self.clear()

    def show_text(
        self,
        text: str,
        details: str = "",
        action: tuple[str, Callable[[], Any]] | None = None,
    ) -> None:
        self.text.setText(text)
        self.details = details
        self.copy.setVisible(bool(details))
        self.action.setVisible(action is not None)
        if action is not None:
            self.action.setText(action[0])
            self._act = action[1]
        self.setVisible(bool(text))

    def clear(self) -> None:
        self.show_text("")

    def _copy(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.details)
        self.copy.setText("Copied")
        QTimer.singleShot(1500, lambda: self.copy.setText("Copy details"))


class MainWindow(QMainWindow):
    """The app window. ``home`` is the folder of the training sets (default:
    ``$OMERO_ANNOTATE_AI_HOME``, else ``~/omero_annotate_ai``)."""

    def __init__(
        self, home: Path | None = None, models: ModelWorkers | None = None
    ) -> None:
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.home = home_dir(home)
        self.io = Worker("oai-io")
        self.compute = Worker("oai-compute")
        self.models = models if models is not None else ModelWorkers()
        self.conn: Any = None
        self.server = ""  # "user @ host" of the connection
        self._closing = False
        self._closed = False
        self.job: Background | None = None  # what goes on whatever page is shown

        central = QWidget()
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.pages = QStackedWidget()
        self.message = MessageLine()
        self.job_line = JobLine()
        layout.addWidget(self.pages, 1)
        layout.addWidget(self.job_line)
        layout.addWidget(self.message)
        self.setCentralWidget(central)
        self.resize(1240, 800)
        QShortcut(QKeySequence("Ctrl+Shift+L"), self, activated=self.toggle_theme)

    # --- pages ------------------------------------------------------------------

    def show_page(self, page: QWidget) -> None:
        """Show ``page``; the page shown before is closed and removed."""
        old = self.pages.currentWidget()
        if old is page:
            return
        self.pages.addWidget(page)
        self.pages.setCurrentWidget(page)
        if old is not None:
            self._close_page(old)
            self.pages.removeWidget(old)
            old.deleteLater()
        self._show_job()
        page.setFocus()

    @property
    def page(self) -> QWidget | None:
        return self.pages.currentWidget()

    def go_home(self) -> None:
        from .sets_page import SetsPage

        page = SetsPage(self)
        self.show_page(page)
        page.refresh()

    def open_set(
        self,
        ref: Ref,
        *,
        review: bool = False,
        ids: Any = None,
        go_on: bool = False,
    ) -> None:
        """Open a set (repairing what an interrupted run left), then annotate it. A set
        over all images opens on the page of its run; ``go_on`` continues that."""
        running = getattr(self.job, "target", None)
        if running is not None and ref in (running.table_id, running.bundle_dir):
            self.run_model(running)  # opened again, its session would be ended
            return
        if isinstance(ref, int) and self.conn is None:
            self.log_in(lambda: self.open_set(ref, review=review, ids=ids, go_on=go_on))
            return
        from ..trainingset import TrainingSet
        from .account import enter_group_of

        conn, home = self.conn, self.home
        self.say("Opening the set, and repairing it if a run was interrupted")

        def open_it() -> TrainingSet:
            if isinstance(ref, int):
                enter_group_of(conn, ref)
            return TrainingSet.open(ref, conn, home=home)

        def opened(ts: TrainingSet) -> None:
            self.message.clear()
            if outlined_in(ts.config) is not None:
                self.run_model(ts, go_on=go_on)
            elif ts.read_only:  # the overview says what is possible, before any work
                self.overview(ts)
            else:
                self.annotate(ts, review=review, ids=ids)

        self.run_io(open_it, opened, "open the set")

    def annotate(
        self,
        ts: Any,
        *,
        review: bool = False,
        ids: Any = None,
        at: Any = None,
        back: Callable[[], None] | None = None,
    ) -> None:
        """Outline images, or check outlines. ``at`` maps an annotation ID to the
        ``(y, x)`` to show it at; ``back`` is where leaving goes instead of home."""
        from .annotate_page import AnnotatePage

        self.show_page(AnnotatePage(self, ts, review=review, ids=ids, at=at, back=back))

    def new_set(self) -> None:
        if self.conn is None:
            self.log_in(self.new_set)
            return
        from .new_set import NewSetDialog

        dialog = NewSetDialog(self)
        dialog.created.connect(lambda ts: self.annotate(ts))
        dialog.open()

    def overview(self, ts: Any) -> None:
        from .overview import OverviewPage

        page = OverviewPage(self, ts)
        self.show_page(page)
        page.refresh()

    def run_model(self, ts: Any, *, go_on: bool = False) -> None:
        """The page that runs a trained model on all images; ``ts`` is the set it was
        trained on or the one over all images. ``go_on`` continues without asking."""
        from .run_page import RunPage

        page = RunPage(self, ts, go_on=go_on)
        self.show_page(page)
        page.refresh()

    def save_for_cellprofiler(self, ts: Any) -> None:
        from .save_cellprofiler import save_for_cellprofiler

        save_for_cellprofiler(self, ts)

    # --- work that goes on in the background --------------------------------------

    def busy_with_job(self) -> bool:
        """Whether something runs already; says so if it does."""
        if self.job is not None:
            self.say(f"{self.job.words()}. Wait until that is done, or stop it first.")
        return self.job is not None

    def start_job(self, job: Background) -> None:
        self.job = job
        job.changed.connect(self._show_job)
        job.ended.connect(self._job_ended)
        job.start()
        self._show_job()

    def _job_ended(self) -> None:
        job, self.job = self.job, None
        self._show_job()
        if job is not None:
            if job.conn is not self.conn:  # another login meanwhile
                self.io.run(
                    lambda: _close_quietly(job.conn), lambda _: None, lambda _: None
                )
            job.deleteLater()

    def _show_job(self) -> None:
        """The line about the job, unless the page shown is about it."""
        if self.job is None or getattr(self.page, "job", None) is self.job:
            self.job_line.hide()
        else:
            self.job_line.show_job(self.job)

    def offer_interrupted(self) -> None:
        """After a start: offer to go on with a run on all images that was cut off."""
        from .run_page import forget_interrupted, interrupted

        found = interrupted()
        if found is None:
            return

        def go() -> None:
            if found.server and self.server != found.server:
                user, _, host = found.server.partition(" @ ")
                self.log_in(lambda: self.open_set(found.ref, go_on=True), host, user)
            else:
                self.open_set(found.ref, go_on=True)

        self.job_line.offer(found.words, go, forget_interrupted)

    # --- OMERO ------------------------------------------------------------------

    def log_in(
        self,
        then: Callable[[], None] | None = None,
        host: str | None = None,
        user: str | None = None,
    ) -> None:
        """Ask for a login (to ``host``, as ``user``, if given); ``then`` runs once
        connected."""
        from .login import LoginDialog

        dialog = LoginDialog(self, host, user)
        if then is not None:
            dialog.connected.connect(lambda: then())
        dialog.open()

    def set_connection(self, conn: Any, server: str) -> None:
        job = self.job
        if job is not None and server == self.server:
            job.use(conn)  # logged in again after the connection was lost
        old, self.conn, self.server = self.conn, conn, server
        kept = job is not None and job.conn is old
        if old is not None and old is not conn and not kept:
            self.io.run(lambda: _close_quietly(old), lambda _: None, lambda _: None)
        self.account_changed()

    def account_changed(self) -> None:
        """Tell the page that another user or another OMERO group is chosen."""
        page = self.page
        if page is not None and hasattr(page, "connection_changed"):
            page.connection_changed()

    # --- background work and messages --------------------------------------------

    def run_io(
        self,
        fn: Callable[[], Any],
        done: Callable[[Any], None],
        doing: str,
        failed: Callable[[BaseException], None] | None = None,
    ) -> None:
        """Run ``fn`` on the IO worker; an error is told in the message line."""

        def on_error(exc: BaseException) -> None:
            self.problem(exc, doing)
            if failed is not None:
                failed(exc)

        self.io.run(fn, done, on_error)

    def say(
        self,
        text: str,
        details: str = "",
        action: tuple[str, Callable[[], Any]] | None = None,
    ) -> None:
        """Tell the user something in the message line (empty text hides it);
        ``action`` is the text of a button and what it does."""
        if not self._closing:
            self.message.show_text(text, details, action)

    def problem(self, exc: BaseException, doing: str) -> None:
        text, details = sentence(exc, doing)
        logger.error("Could not %s", doing, exc_info=exc)
        self.say(text, details)

    def toggle_theme(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            theme.apply(app, "light" if theme.chosen() == "dark" else "dark")
            page = self.page
            if page is not None and hasattr(page, "theme_changed"):
                page.theme_changed()

    # --- closing ----------------------------------------------------------------

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        if self._closed:
            super().closeEvent(event)
            return
        page = self.page
        reasons = [getattr(page, "busy_reason", lambda: "")()]
        if self.job is not None:
            reasons.append(self.job.closing_words())
        busy = " ".join(r for r in reasons if r)
        if busy and not self._closing:
            answer = QMessageBox.question(
                self,
                APP_NAME,
                f"{busy} Close anyway?",
                QMessageBox.StandardButton.Close | QMessageBox.StandardButton.Cancel,
            )
            if answer != QMessageBox.StandardButton.Close:
                event.ignore()
                return
        self._closing = True
        if page is not None:
            self._close_page(page)
        job = self.job
        if job is not None:
            job.close()
        # The IO worker runs jobs in order: once the connection is closed, whatever
        # the page queued (ending its session, releasing claims) has run too.
        last = self.io.run(
            lambda: [_close_quietly(c) for c in {self.conn, job.conn if job else None}],
            lambda _: None,
            lambda _: None,
        )
        try:
            last.result(timeout=30)
        except Exception:  # noqa: BLE001 - quitting; the next open repairs the set
            logger.warning("Closing: the last OMERO calls did not finish in time")
        self.io.shutdown()
        self.models.close()  # first: ends a model call that would take minutes
        self.compute.shutdown()
        self._closed = True
        super().closeEvent(event)

    def _close_page(self, page: QWidget) -> None:
        close = getattr(page, "close_page", None)
        if close is not None:
            try:
                close()
            except Exception:  # noqa: BLE001 - closing: logged, never blocks
                logger.exception("Closing %s", type(page).__name__)


def _close_quietly(conn: Any) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except Exception:  # noqa: BLE001 - a dead connection may raise anything
        logger.debug("Closing the connection", exc_info=True)
