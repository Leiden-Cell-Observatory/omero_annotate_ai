# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The panel at the right of napari: the five steps of the work, one open at a time.

The image is always in napari's own viewer, with napari's own tools. A step (:mod:`.step`)
is what is under its name in the list; it asks the panel to go elsewhere
(:meth:`Panel.go_to`). Every call into the core and to OMERO runs on the panel's IO
worker, every model call on its compute worker (one thread each, from the napari plugin).
"""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable, Collection, Sequence
from concurrent.futures import wait
from pathlib import Path
from typing import Any

from qtpy.QtCore import QEvent, QObject, Qt, QTimer, QUrl
from qtpy.QtGui import QDesktopServices, QPixmap
from qtpy.QtWidgets import (
    QApplication,
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from ..bundle import home_dir
from ..errors import WrongServer
from ..events import Event, ReconcileAction, log_events
from ..napari_plugin._workers import Worker, is_gone
from ..omero import certificates
from ..session import NEEDS_REVIEW
from ..words import count
from . import look, parts
from .account import AccountButton
from .background import Background, JobLine
from .image_list import blind_names
from .labels import NameLabel, plain
from .login import close_quietly
from .messages import MessageLine, sentence
from .models import ModelWorkers
from .run_job import RunJob, forget_interrupted, interrupted
from .run_model import open_first, outlined_in
from .step import Step
from .viewer import Viewer

logger = logging.getLogger(__name__)

APP_NAME = "OMERO Annotate"
WIDTH = 340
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


def left_over(events: list[Event], ts: Any) -> tuple[str, str]:
    """What the user should know of the repair of a set that was opened, and details."""
    names = {r.annotation_id: r.image_name for r in ts.rows}
    names |= blind_names(ts.rows, ts.config)
    waiting = {
        r.annotation_id for r in ts.rows if (r.error or "").startswith(NEEDS_REVIEW)
    }
    actions = [e for e in events if isinstance(e, ReconcileAction)]
    said: list[str] = []
    for ids, text in (
        (
            {e.annotation_id for e in actions if e.action == "kept"},
            "Somebody else changed {} before your labels were saved. Theirs are used; "
            "yours are kept in a file on this computer.",
        ),
        (
            {e.annotation_id for e in actions if e.action == "damaged"},
            "A file with labels of {} cannot be read and was put aside.",
        ),
        (
            {e.annotation_id for e in actions if e.action == "divergent"},
            "The files of {} on this computer are not those on OMERO, which are used.",
        ),
        (
            waiting,
            "Labels of {} still wait to be uploaded: open the training set again later.",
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
        f"{names[r.annotation_id]}: {r.error}"
        for r in ts.rows
        if r.annotation_id in waiting
    ]
    return " ".join(said), "\n".join(details)


STEPS = (
    ("images", "Images"),
    ("label", "Label"),
    ("train", "Train"),
    ("run", "Run on all images"),
    ("export", "Export"),
)
"""The steps, in the order of the work: what goes from one to the next is drawn in
``docs/app.md``."""
HELP = "https://leiden-cell-observatory.github.io/omero_annotate_ai/app/"
"""The guide; each step has a part of it, named as the step with its number."""


class Panel(QWidget):
    """The panel. ``viewer`` is a napari viewer; ``home`` is the folder of the training
    sets (default: ``$OMERO_ANNOTATE_AI_HOME``, else ``~/omero_annotate_ai``)."""

    def __init__(
        self, viewer: Any, home: Path | None = None, models: ModelWorkers | None = None
    ) -> None:
        super().__init__()
        self.setObjectName("omero-annotate")
        self.home = home_dir(home)
        self.viewer = Viewer(viewer)
        self.io = Worker("oai-io")
        self.compute = Worker("oai-compute")
        self.models = models if models is not None else ModelWorkers()
        self.conn: Any = None
        self.server = ""  # "user @ host" of the connection
        self.ts: Any = None
        """The training set the steps are about; None before one is opened."""
        self.all_images: Any = None
        """The labels of the model on all images, once step 4 has read them."""
        self.job: Background | None = None  # what goes on whatever step is open
        self.unfinished = False
        """After closing: a call to OMERO or a model never ended (see ``__main__``)."""
        self._opening = self._closing = self._closed = False
        self._window: QWidget | None = None  # napari's, once docked

        self.name = NameLabel("", "title")
        self.account = AccountButton(self)
        self.help = parts.button("", self.show_help, "help")
        self.help.setProperty("role", "link")
        self.help.setToolTip("Open the guide at this step")
        self.help.setAccessibleName("Help")
        mark = QLabel()
        mark.setPixmap(
            QPixmap(str(Path(__file__).parent / "assets" / "icon.png")).scaled(
                20,
                20,
                Qt.AspectRatioMode.KeepAspectRatio,
                Qt.TransformationMode.SmoothTransformation,
            )
        )
        top = QHBoxLayout()
        top.setSpacing(6)
        top.addWidget(mark)
        top.addWidget(self.account)
        top.addStretch(1)
        top.addWidget(self.help)
        steps = QWidget()
        layout = QVBoxLayout(steps)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)
        layout.addLayout(top)
        layout.addWidget(self.name)
        self.step: Step | None = None
        self.at = "images"
        self.buttons: dict[str, QPushButton] = {}
        self.states = {name: plain(role="state") for name, _ in STEPS}
        self.progress = {name: parts.progress_bar() for name, _ in STEPS}
        self._badges: dict[str, QLabel] = {}
        self._titles: dict[str, QLabel] = {}
        self._done: set[str] = set()
        self._places: dict[str, QVBoxLayout] = {}
        for number, (name, text) in enumerate(STEPS, 1):
            button = QPushButton()
            button.setAccessibleName(f"{number} {text}")
            button.setProperty("role", "step")
            button.setProperty("step", name)
            button.setCheckable(True)
            button.setMinimumHeight(36)
            button.clicked.connect(lambda _=False, to=name: self._step_clicked(to))
            badge, title, state = (
                plain(str(number), "badge"),
                plain(text),
                self.states[name],
            )
            badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
            badge.setProperty("step", name)
            title.setProperty("role", "step-name")
            on_it = QHBoxLayout(button)
            on_it.setContentsMargins(8, 0, 10, 0)
            on_it.setSpacing(8)
            for widget in (badge, title, state):
                widget.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
                on_it.addWidget(widget, 1 if widget is title else 0)
            line = self.progress[name]
            line.setProperty("step", name)
            line.setFixedHeight(3)
            line.hide()
            layout.addWidget(button)
            layout.addWidget(line)
            place = QVBoxLayout()
            place.setContentsMargins(6, 0, 0, 0)
            layout.addLayout(place)
            self.buttons[name], self._places[name] = button, place
            self._badges[name], self._titles[name] = badge, title
        self._column = layout
        self._end = layout.count()
        layout.addStretch(1)
        self.message = MessageLine()
        policy = self.message.sizePolicy()
        policy.setRetainSizeWhenHidden(True)  # or the buttons move when it comes
        self.message.setSizePolicy(policy)
        self.job_line = JobLine()
        self.room = room = QScrollArea()  # or a low window would grow with the panel
        room.setFrameShape(QFrame.Shape.NoFrame)
        room.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        room.setWidgetResizable(True)
        room.setWidget(steps)
        everything = QVBoxLayout(self)
        everything.setContentsMargins(0, 0, 0, 0)
        everything.addWidget(room, 1)
        everything.addWidget(self.job_line)
        everything.addWidget(self.message)
        bar = room.verticalScrollBar()
        assert bar is not None
        self.setMinimumWidth(WIDTH + bar.sizeHint().width())
        self._look = QTimer(self)
        self._look.setInterval(LOOK_MS)
        self._look.timeout.connect(self._say_if_slow)
        self._look.start()
        self._style()
        viewer.events.theme.connect(self._style)
        self.use_set(None)

    def _style(self, _: Any = None) -> None:
        """The colours of the open step, in napari's theme (:mod:`.look`)."""
        self.setStyleSheet(look.style(self.at))
        look.tint(self)

    def show_help(self) -> None:
        """The part of the guide about the step that is open, in the browser."""
        number, text = next(
            (n, text) for n, (name, text) in enumerate(STEPS, 1) if name == self.at
        )
        part = f"{number}-{text.lower().replace(' ', '-')}"
        QDesktopServices.openUrl(QUrl(f"{HELP}#{part}"))

    def _show_states(self) -> None:
        """Each heading says where the work is: open, done (a tick), or not yet."""
        for number, (name, _) in enumerate(STEPS, 1):
            is_open = name == self.at and self.step is not None
            reachable = self.buttons[name].isEnabled()
            state = (
                "open"
                if is_open
                else "done"
                if name in self._done
                else ""
                if reachable
                else "off"
            )
            badge = self._badges[name]
            badge.setText("✓" if name in self._done else str(number))
            badge.setProperty("state", state)
            for widget in (self._titles[name], self.states[name]):
                widget.setProperty("open", "true" if is_open else "false")
            for widget in (badge, self._titles[name], self.states[name]):
                widget.style().unpolish(widget)
                widget.style().polish(widget)

    # --- the steps --------------------------------------------------------------

    def show_step(self, name: str, step: Step) -> None:
        """Open ``step`` under its name; the one that was open is closed and removed."""
        old = self.step
        self.step = None
        if old is not None:
            self._close_step(old)
            self._places[self.at].removeWidget(old)
            old.hide()
            old.deleteLater()
        self.at, self.step = name, step
        step.setProperty("role", "body")
        step.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, True)
        step.column.setContentsMargins(8, 6, 0, 8)
        self._places[name].addWidget(step, 1)
        for i in range(self._column.count()):
            here = self._column.itemAt(i)
            grows = here is not None and here.layout() is self._places[name]
            self._column.setStretch(i, 1000 if grows else 0)
        self._column.setStretch(self._end, 1)
        for each, button in self.buttons.items():
            button.setChecked(each == name)
        self._style()
        self._show_job()
        self.show_counts()
        step.refresh()

    def _step_clicked(self, name: str) -> None:
        self.buttons[name].setChecked(name == self.at)  # the step may not be left
        if name != self.at:
            self.leave_to(lambda: self.go_to(name))

    def leave_to(self, go: Callable[[], None]) -> None:
        """Go elsewhere, unless the user stays for what the open step asks."""
        if self.step is None or self.step.may_leave():
            go()

    def go_to(self, name: str, first: str = "") -> None:
        """Another step of the training set that is open; ``first``: the annotation ID
        of the image to show there."""
        from .step_export import ExportStep
        from .step_images import ImagesStep
        from .step_label import LabelStep
        from .step_run import RunStep
        from .step_train import TrainStep

        kinds: dict[str, Callable[[Panel], Step]] = {
            "images": ImagesStep,
            "label": LabelStep,
            "train": TrainStep,
            "run": RunStep,
            "export": ExportStep,
        }
        self.viewer.clear()
        step = kinds[name](self)
        step.first = first
        self.show_step(name, step)

    def label(
        self, ids: Sequence[str], *, of: Any = None, back: str = "", check: bool = False
    ) -> None:
        """Step 2 on these images only: ``check`` for images that have labels, ``of``
        another set than the training set, ``back`` the step to return to after them."""
        from .step_label import LabelStep

        self.viewer.clear()
        self.show_step(
            "label", LabelStep(self, ts=of, ids=list(ids), review=check, back=back)
        )

    def go_home(self) -> None:
        """To the list of training sets, with none open."""
        self.use_set(None)
        self.go_to("images")

    def alert(self) -> None:
        """Something long is done: people do something else meanwhile."""
        QApplication.alert(self.window())

    def use_set(self, ts: Any) -> None:
        """The steps are about the training set ``ts`` from here on; None: about none."""
        self.ts, self.all_images = ts, None
        self.name.setText(ts.name if ts is not None else "")
        self.name.setVisible(ts is not None)
        self._done.clear()
        for name, button in self.buttons.items():
            button.setEnabled(ts is not None or name == "images")
            self.progress[name].hide()
            if ts is None:
                self.states[name].setText("")
        self.show_counts()

    def show_counts(
        self, saved: Collection[str] = (), excluded: Collection[str] = ()
    ) -> None:
        """How far the training set is, beside the first two steps. ``saved`` and
        ``excluded``: a moment ago, before the table says so."""
        if self.ts is not None:
            units = self.ts.units()
            self.states["images"].setText(count(len(units), "image"))
            done = {r.annotation_id for r in units if r.processed}.union(saved)
            out = {r.annotation_id for r in units if r.excluded}.union(excluded)
            out.difference_update(saved)
            labelled, of = len(done - out), len(units) - len(out)
            self.states["label"].setText(f"{labelled:,} of {of:,}")
            line = self.progress["label"]
            line.setRange(0, max(of, 1))
            line.setValue(labelled)
            line.setVisible(0 < labelled < of)
            self._done.add("images")
            if of and labelled == of:
                self._done.add("label")
            else:
                self._done.discard("label")
        self._show_states()

    def open_set(self, ref: Ref, *, go_on: bool = False) -> None:
        """Open a training set, repairing what an interrupted run left, at the step that
        comes next. The labels of a model on all images open at step 4 of their training
        set; ``go_on`` continues that run."""
        if self._opening:  # a double-click asks twice
            return
        job = self.job
        if isinstance(job, RunJob) and ref in (
            job.target.table_id,
            job.target.bundle_dir,
        ):
            job.show_page()
            return
        if isinstance(ref, int) and self.conn is None:
            self.log_in(lambda: self.open_set(ref, go_on=go_on))
            return
        from ..trainingset import TrainingSet, needs_omero
        from .account import enter_group_of

        conn, home = self.conn, self.home
        self._opening = True
        self.say("Opening the training set")
        events: list[Event] = []

        def open_it() -> tuple[TrainingSet, TrainingSet | None]:
            enter_group_of(conn, ref)
            ts = TrainingSet.open(ref, conn, home=home, events=events.append)
            ts.events = log_events
            if outlined_in(ts.config) is None:
                return ts, None
            return open_first(ts), ts

        def opened(result: tuple[TrainingSet, TrainingSet | None]) -> None:
            ts, by_model = result
            self._opening = False
            if self.conn is not conn and needs_omero(ts.config):  # logged out since
                self.say("")
                return
            if ts.in_use:
                self.say(ts.in_use)
                return
            self.say(*left_over(events, ts))
            self.use_set(ts)
            if by_model is not None:
                from .step_run import RunStep

                self.all_images = by_model
                self.show_step("run", RunStep(self, go_on=go_on))
            else:
                self.go_to("label")

        def failed(exc: BaseException) -> None:
            self._opening = False
            if isinstance(exc, WrongServer):
                self.log_in(lambda: self.open_set(ref, go_on=go_on), exc.host)

        self.run_io(open_it, opened, "open the training set", failed)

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
        """The line about the job, unless the open step shows it."""
        if self.job is None or (self.step is not None and self.step.job is self.job):
            self.job_line.hide()
        else:
            self.job_line.show_job(self.job)

    def offer_interrupted(self) -> None:
        """After a start: offer to go on with a run on all images that was cut off."""
        found = interrupted()
        if found is None:
            return

        def go() -> None:
            self.go_home()
            if found.server and self.server != found.server:
                user, _, host = found.server.partition(" @ ")
                self.log_in(lambda: self.open_set(found.ref, go_on=True), host, user)
            else:
                self.open_set(found.ref, go_on=True)

        self.job_line.offer(found.words, lambda: self.leave_to(go), forget_interrupted)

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
            self.io.run(lambda: close_quietly(old), lambda _: None, lambda _: None)
        self.account_changed()

    def account_changed(self) -> None:
        """Tell the step that another user or another OMERO group is chosen."""
        self.account.refresh()
        if self.step is not None:
            self.step.connection_changed()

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
            self.window().close()
            return
        logger.error("Unexpected error", exc_info=exc)
        self.say(
            "Something went wrong, but the app is still running. Copy the details and "
            "send them to whoever looks after the app.",
            "".join(traceback.format_exception(exc)),
        )

    # --- closing ----------------------------------------------------------------

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        """Once docked, watch napari's window: it must not close over unsaved labels."""
        window = self.window()
        if window is not self and window is not self._window:
            window.installEventFilter(self)
            self._window = window
        super().showEvent(event)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802
        window = self._window
        if (
            window is not None
            and watched is window
            and event.type() == QEvent.Type.Close
            and not self._closed
        ):
            event.ignore()
            if self.may_close():
                window.hide()  # gone at once, whatever the network does
                self.shut_down()
                QTimer.singleShot(0, window.close)
            return True
        return super().eventFilter(watched, event)

    def may_close(self) -> bool:
        """Ask, if closing now loses or stops something."""
        if self._closing:
            return True
        if self.step is not None and not self.step.may_leave(closing=True):
            return False
        reasons = [self.step.busy_reason()] if self.step is not None else []
        if self.job is not None:
            reasons.append(self.job.closing_words())
        busy = " ".join(r for r in reasons if r)
        if not busy:
            return True
        answer = QMessageBox.question(
            self,
            APP_NAME,
            f"{busy} Close anyway?",
            QMessageBox.StandardButton.Close | QMessageBox.StandardButton.Cancel,
        )
        return answer == QMessageBox.StandardButton.Close

    def shut_down(self) -> None:
        """End what goes on, wait a moment for what OMERO is saving, and stop."""
        if self._closed:
            return
        self._closing = True
        until = time.monotonic() + CLOSE_SECONDS
        if self.step is not None:
            self._close_step(self.step)
        job = self.job
        if job is not None:
            job.close()
        # The IO worker runs jobs in order: once the connection is closed, whatever
        # the step queued (ending its session, releasing claims) has run too.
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

    def _close_step(self, step: Step) -> None:
        try:
            step.close_step()
        except Exception:  # noqa: BLE001 - closing: logged, never blocks
            logger.exception("Closing %s", type(step).__name__)


def dock(panel: Panel, viewer: Any) -> None:
    """Put the panel at the right of napari's window, where it cannot be closed: without
    it there is no app."""
    widget = viewer.window.add_dock_widget(
        panel, name=APP_NAME, area="right", add_vertical_stretch=False
    )
    widget.setTitleBarWidget(QWidget())  # that is where the button to close it is


class InNapari(Panel):
    """The same panel in a napari that is already open: ``Plugins > OMERO Annotate``.
    It works on layers of its own and leaves the others alone."""

    def __init__(self, napari_viewer: Any) -> None:
        certificates.require()
        super().__init__(napari_viewer)
        self.go_to("images")
        QTimer.singleShot(0, self.offer_interrupted)

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        """napari's button to close a plugin throws its widget away, with the labels
        that are not saved yet: the panel is hidden from the Window menu instead."""
        dock = self.parent()
        if isinstance(dock, QDockWidget):
            dock.setTitleBarWidget(QWidget())
        super().showEvent(event)


def fit_on_screen(window: QWidget) -> None:
    """On a small screen napari's first window is too wide: the panel would be partly
    beside it."""
    screen = window.screen()
    assert screen is not None
    room = screen.availableSize()
    if window.width() > room.width() or window.height() > room.height():
        window.showMaximized()
