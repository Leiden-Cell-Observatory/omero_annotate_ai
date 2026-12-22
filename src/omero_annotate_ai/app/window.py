# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The app's one window: pages in a stack, one message line at the bottom.

Every call into the core and to OMERO runs on the window's IO worker, every model
call on its compute worker (one thread each, from the napari plugin). Pages ask the
window to go elsewhere (:meth:`MainWindow.open_set`, :meth:`MainWindow.go_home`, ...).
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable
from concurrent.futures import wait
from pathlib import Path
from typing import Any

import Ice
from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QApplication,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..bundle import home_dir
from ..core.annotation_config import AnnotationConfig
from ..errors import ConnectionFailed, OmeroAnnotateAIError, WrongServer
from ..events import Event, ReconcileAction, log_events
from ..napari_plugin._workers import Worker, is_gone
from ..session import NEEDS_REVIEW
from . import parts, theme
from .background import Background, JobLine
from .explore_data import View
from .labels import wrapped
from .models import ModelError, ModelWorkers
from .page import Page
from .run_model import outlined_in

logger = logging.getLogger(__name__)

APP_NAME = "OMERO Annotate"
CLOSE_SECONDS = 15
"""How long a closed (hidden) window waits for what OMERO is still saving. An upload
takes a second or two; one cut off here is repaired when the set is opened again."""
SLOW_SECONDS = 10
"""When a call to OMERO that still runs is mentioned: one that hangs never fails."""
LOOK_MS = 1000
WAITING = (
    f"Still waiting for OMERO, for more than {SLOW_SECONDS} seconds now. If this goes "
    "on, check the network."
)
Ref = int | Path
"""A training set as the core opens it: a tracking-table ID or a set folder."""


def sentence(exc: BaseException, doing: str) -> tuple[str, str]:
    """What to tell the user about ``exc`` (one or two sentences) and the details
    for *Copy details*."""
    details = "".join(traceback.format_exception(exc))
    if isinstance(exc, ModelError):
        return str(exc), exc.details or details
    if isinstance(exc, Ice.LocalException | ConnectionFailed):
        if _no_answer(exc):
            return (
                "The OMERO server does not answer. Check its address and the network.",
                details,
            )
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


def left_over(events: list[Event], ts: Any) -> tuple[str, str]:
    """What the user should know of the repair of a set that was opened, and details."""
    names = {r.annotation_id: r.image_name for r in ts.rows}
    waiting = {
        r.annotation_id for r in ts.rows if (r.error or "").startswith(NEEDS_REVIEW)
    }
    actions = [e for e in events if isinstance(e, ReconcileAction)]
    said: list[str] = []
    for ids, text in (
        (
            {e.annotation_id for e in actions if e.action == "kept"},
            "Somebody else changed {} before your outlines were saved. Theirs are used; "
            "the others are on this computer, and the history of the image offers them.",
        ),
        (
            {e.annotation_id for e in actions if e.action == "damaged"},
            "A file with outlines of {} cannot be read and was put aside.",
        ),
        (
            {e.annotation_id for e in actions if e.action == "divergent"},
            "The files of {} on this computer are not those on OMERO, which are used.",
        ),
        (
            waiting,
            "Outlines of {} still wait to be uploaded: open the set again later.",
        ),
    ):
        if ids:
            shown = sorted(names[i] for i in ids)
            if len(shown) > 3:
                shown[2:] = [f"{len(shown) - 2:,} more images"]
            head = ", ".join(shown[:-1])
            said.append(text.format(f"{head} and {shown[-1]}" if head else shown[0]))
    details = [
        f"{names[e.annotation_id]}: {e.action} {e.detail}"
        for e in actions
        if e.action in ("kept", "damaged", "divergent")
    ]
    details += [
        f"{r.image_name}: {r.error}" for r in ts.rows if r.annotation_id in waiting
    ]
    return " ".join(said), "\n".join(details)


def _no_answer(exc: BaseException | None) -> bool:
    """Whether the network is behind ``exc``: OMERO's own library names only that."""
    while exc is not None:
        if isinstance(exc, Ice.LocalException):
            return True
        exc = exc.__cause__
    return False


class MessageLine(QFrame):
    """One line at the bottom of the window; *Copy details* when there are any."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "bar-bottom")
        layout = QHBoxLayout(self)
        layout.setContentsMargins(12, 4, 8, 4)
        self.text = wrapped()
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.copy = parts.link("Copy details", self._copy)
        self.action = parts.link("", lambda: self._act())
        self._act: Callable[[], Any] = self.clear
        layout.addWidget(self.text, 1)
        layout.addWidget(self.action)
        layout.addWidget(self.copy)
        layout.addWidget(parts.link("Close", self.clear))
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
        QTimer.singleShot(1500, self._copy_again)  # a method: not called once deleted

    def _copy_again(self) -> None:
        self.copy.setText("Copy details")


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
        self._opening = False
        self.explored: dict[Path, View] = {}
        """What was chosen on the explore page, per set folder."""
        self._closing = False
        self._closed = False
        self.job: Background | None = None  # what goes on whatever page is shown
        self.unfinished = False
        """After closing: a call to OMERO or a model never ended (see ``__main__``)."""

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
        self._look = QTimer(self)
        self._look.setInterval(LOOK_MS)
        self._look.timeout.connect(self._say_if_slow)
        self._look.start()
        QShortcut(QKeySequence("Ctrl+Shift+L"), self, activated=self.toggle_theme)

    # --- pages ------------------------------------------------------------------

    def show_page(self, page: Page) -> None:
        """Show ``page``; the page shown before is closed and removed."""
        old = self.page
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
    def page(self) -> Page | None:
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
        at: dict[str, tuple[float, float]] | None = None,
        back: Callable[[], None] | None = None,
        go_on: bool = False,
    ) -> None:
        """Open a set (repairing what an interrupted run left), then annotate it, or show
        its overview when all its images are outlined. A set over all images opens on
        the page of its run; ``go_on`` continues that."""
        if (running := self._running(ref)) is not None:
            self.run_model(running)
            return

        def opened(ts: Any) -> None:
            if outlined_in(ts.config) is not None and not (review or ids):
                self.run_model(ts, go_on=go_on)
            elif ts.read_only or not (
                review or ids or any(not r.processed for r in ts.units())
            ):  # the overview says what is possible, or what comes next
                self.overview(ts)
            else:
                self.annotate(ts, review=review, ids=ids, at=at, back=back)

        self._open(
            ref, opened, "Opening the set, and repairing it if a run was interrupted"
        )

    def _running(self, ref: Ref) -> Any:
        """The set a run goes on in, if ``ref`` is that one: opening it again would end
        the session of the run."""
        target = getattr(self.job, "target", None)
        mine = target is not None and ref == _ref(target)
        return target if mine else None

    def explore_set(self, ref: Ref) -> None:
        """Look through a set without repairing it or writing anything to it."""
        self._open(ref, self.explore, "Opening the set", read_only=True)

    def _open(
        self,
        ref: Ref,
        then: Callable[[Any], None],
        words: str,
        read_only: bool = False,
    ) -> None:
        if isinstance(ref, int) and self.conn is None:
            self.log_in(lambda: self._open(ref, then, words, read_only))
            return
        if self._opening:  # a double-click asks twice
            return
        from ..trainingset import TrainingSet, needs_omero
        from .account import enter_group_of

        conn, home = self.conn, self.home
        self._opening = True
        self.say(words)
        events: list[Event] = []

        def open_it() -> TrainingSet:
            enter_group_of(conn, ref)
            ts = TrainingSet.open(
                ref, conn, home=home, read_only=read_only, events=events.append
            )
            ts.events = log_events
            return ts

        def opened(ts: TrainingSet) -> None:
            self._opening = False
            self.message.clear()
            if self.conn is not conn and needs_omero(ts.config):
                return  # logged out meanwhile: it could not read an image
            if ts.in_use:
                self.overview(ts)
                self.say(ts.in_use)
                return
            self.say(*left_over(events, ts))
            then(ts)

        def failed(exc: BaseException) -> None:
            self._opening = False
            if isinstance(exc, WrongServer):
                self.log_in(lambda: self._open(ref, then, words, read_only), exc.host)

        self.run_io(open_it, opened, "open the set", failed)

    def annotate(
        self,
        ts: Any,
        *,
        review: bool = False,
        ids: Any = None,
        at: dict[str, tuple[float, float]] | None = None,
        back: Callable[[], None] | None = None,
    ) -> None:
        """Outline images, or check outlined ones (``review``).

        ``at`` maps an annotation ID to the pixel (y, x) to show in the middle; ``back``
        is called instead of :meth:`go_home` when the user leaves.
        """
        if ts.read_only:  # opened only to look at: open it again, for work
            self.with_login(
                ts.config,
                lambda: self.open_set(
                    _ref(ts), review=review, ids=ids, at=at, back=back
                ),
            )
            return
        from .annotate_page import AnnotatePage
        from .canvas import missing_opengl

        if problem := missing_opengl():
            self.say(problem)
            return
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

    def train(self, ts: Any) -> None:
        from .train_page import TrainPage

        page = TrainPage(self, ts)
        self.show_page(page)
        page.refresh()

    def explore(self, ts: Any) -> None:
        """Look through the images and objects of a set (changes nothing)."""
        from .explore_page import ExplorePage

        page = ExplorePage(self, ts)
        self.show_page(page)
        page.refresh()

    def run_model(self, ts: Any, *, go_on: bool = False, model: str = "") -> None:
        """The page that runs a trained model on all images; ``ts`` is the set it was
        trained on or the one over all images. ``go_on`` continues without asking;
        ``model`` is the digest of the one to start with."""
        from .run_page import RunPage

        if (running := self._running(_ref(ts))) is not None:
            ts = running
        elif ts.read_only and ts.may_write:  # opened only to look at
            self.with_login(
                ts.config,
                lambda: self._open(
                    _ref(ts),
                    lambda t: self.run_model(t, go_on=go_on, model=model),
                    "Opening the set",
                ),
            )
            return
        page = RunPage(self, ts, go_on=go_on, model=model)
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
                    lambda: close_quietly(job.conn), lambda _: None, lambda _: None
                )
            job.deleteLater()

    def _show_job(self) -> None:
        """The line about the job, unless the page shown is about it."""
        if self.job is None or (self.page is not None and self.page.job is self.job):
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
            if self.page is not None and (reason := self.page.busy_reason()):
                self.say(
                    f"{reason} Go on with the run from the list of sets when it is done."
                )
            elif found.server and self.server != found.server:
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

    def with_login(self, config: AnnotationConfig, then: Callable[[], None]) -> None:
        """Run ``then``, after a login if the set needs OMERO and there is none. (A
        login to the wrong server is found, and told, when the set is opened.)"""
        from ..trainingset import needs_omero

        if self.conn is None and needs_omero(config):
            server = config.omero_server
            self.log_in(then, server.host if server else None)
        else:
            then()

    def set_connection(self, conn: Any, server: str) -> None:
        job = self.job
        if job is not None and server == self.server:
            job.use(conn)  # logged in again after the connection was lost
        old, self.conn, self.server = self.conn, conn, server
        kept = job is not None and job.conn is old
        if old is not None and old is not conn and not kept:
            self.io.run(lambda: close_quietly(old), lambda _: None, lambda _: None)
        self.account_changed()

    def account_changed(self) -> None:
        """Tell the page that another user or another OMERO group is chosen."""
        if self.page is not None:
            self.page.connection_changed()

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
            if failed is not None and not is_gone(failed):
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

    def _say_if_slow(self) -> None:
        since = self.io.busy_since
        slow = since is not None and time.monotonic() - since > SLOW_SECONDS
        told = self.message.text.text() == WAITING
        if slow and self.conn is not None and not self.message.details:
            if not told:
                self.say(WAITING)
        elif told:
            self.message.clear()

    def problem(self, exc: BaseException, doing: str) -> None:
        text, details = sentence(exc, doing)
        logger.error("Could not %s", doing, exc_info=exc)
        self.say(text, details)

    def unexpected(self, kind: type[BaseException], exc: BaseException, _: Any) -> None:
        """``sys.excepthook`` of the app: an error nobody handled becomes a message.

        Without it PyQt ends the process when a slot raises, with every outline that
        is not saved yet. The details name code lines, not the values in them.
        """
        if issubclass(kind, KeyboardInterrupt):  # Ctrl+C in the terminal
            self.close()
            return
        logger.error("Unexpected error", exc_info=exc)
        self.say(
            "Something went wrong, but the app is still running. Copy the details and "
            "send them to whoever looks after the app.",
            "".join(traceback.format_exception(exc)),
        )

    def toggle_theme(self) -> None:
        app = QApplication.instance()
        if isinstance(app, QApplication):
            theme.apply(app, "light" if theme.chosen() == "dark" else "dark")
            if self.page is not None:
                self.page.theme_changed()

    # --- closing ----------------------------------------------------------------

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        if self._closed:
            super().closeEvent(event)
            return
        page = self.page
        reasons = [page.busy_reason()] if page is not None else []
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
        self.hide()  # gone at once, whatever the network does
        until = time.monotonic() + CLOSE_SECONDS
        if page is not None:
            self._close_page(page)
        job = self.job
        if job is not None:
            job.close()
        # The IO worker runs jobs in order: once the connection is closed, whatever
        # the page queued (ending its session, releasing claims) has run too.
        last = self.io.run(
            lambda: [close_quietly(c) for c in {self.conn, job.conn if job else None}],
            lambda _: None,
            lambda _: None,
        )
        wait([last], CLOSE_SECONDS)
        done = self.io.shutdown(timeout=0)
        self.models.close()  # ends the call the compute worker may be waiting for
        done &= self.compute.shutdown(timeout=max(0, until - time.monotonic()))
        self.unfinished = not done
        if not done:  # the next open repairs the set
            logger.warning("Closing: the last calls did not finish in time")
        self._closed = True
        super().closeEvent(event)

    def _close_page(self, page: Page) -> None:
        try:
            page.close_page()
        except Exception:  # noqa: BLE001 - closing: logged, never blocks
            logger.exception("Closing %s", type(page).__name__)


def _ref(ts: Any) -> Ref:
    return ts.bundle_dir if ts.is_local else ts.table_id


def close_quietly(conn: Any) -> None:
    if conn is None:
        return
    try:
        conn.close()
    except Exception:  # noqa: BLE001 - a dead connection may raise anything
        logger.debug("Closing the connection", exc_info=True)
