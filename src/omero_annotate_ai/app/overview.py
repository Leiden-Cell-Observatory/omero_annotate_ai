# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The overview of one set: how far it is, per condition and per person, and what
can be done next.

It also says what this user may do before they start: people without the right to
change the set see that in words instead of an error at their first image. Images
somebody left open can be freed here (:func:`omero_annotate_ai.claims.free`).
The counts are read again every minute while the page is shown.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt, QTimer
from qtpy.QtGui import QKeySequence, QShortcut
from qtpy.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from .. import claims, rows
from ..history import Event
from ..omero.omero_utils import SetAccess, full_names
from ..rows import EXTERNAL_TOOL, Person, Row, Tally
from ..trainingset import needs_omero
from . import training
from .account import AccountButton
from .explore_cache import count_objects
from .flow import FlowLayout
from .labels import NameLabel, on_button, wrapped
from .publish import PublishDialog
from .run_model import looked_at, models_of, outlined_in

if TYPE_CHECKING:
    from .window import MainWindow

logger = logging.getLogger(__name__)

REFRESH_MS = 60_000

# Pages of the window this one leads to, shown as soon as the window has them.
ELSEWHERE = (
    ("explore", "Explore"),
    ("train", "Train a model"),
    ("run_model", "Run on all images"),
    ("save_for_cellprofiler", "Save for CellProfiler"),
)


@dataclass
class Facts:
    """What the page shows about the set, read on the IO worker."""

    user: str | None
    rows: Sequence[Row]
    sessions: Sequence[Any]
    claim_hours: float
    names: dict[str, str] = field(default_factory=dict[str, str])
    checked: frozenset[str] = frozenset()
    """Images whose outlines somebody looked at and left as they were."""
    unchecked: int = 0
    """Images outlined by a model that nobody has looked at."""
    good_model: bool = False
    """Whether a model of this set is worth running (see :func:`has_good_model`)."""
    history: dict[str, Sequence[Event]] = field(
        default_factory=dict[str, Sequence[Event]]
    )


def known(ts: Any) -> Facts:
    """The set as this computer knows it, without asking OMERO."""
    config = ts.config
    # Copies: a claim changes a row in place, and the page compares with what it shows.
    units = [r.model_copy() for r in ts.units()]
    sessions = [s.model_copy() for s in config.sessions]
    checked = looked_at(ts)
    return Facts(
        ts.user,
        units,
        sessions,
        float(config.workflow.claim_hours),
        checked=frozenset(checked),
        unchecked=len(rows.unchecked(units, config, checked)),
        history={r.annotation_id: ts.history.of(r.annotation_id) for r in units},
    )


def read(ts: Any) -> Facts:
    """Read the set as it is now, with what colleagues saved meanwhile."""
    if not ts.is_local:
        ts.refresh(sessions=True)
        if ts.access is None:  # a set made in this run
            ts.access = ts.omero_writes.access(ts.conn, ts.table_id, None)
    facts = known(ts)
    if outlined_in(ts.config) is not None:
        facts.names[EXTERNAL_TOOL] = "Copied from the first set"
    if not ts.is_local:
        users = {s.user for s in facts.sessions if s.user}
        users |= {claims.user_of(r.claimed_by) for r in facts.rows if r.claimed_by}
        facts.names |= full_names(ts.conn, sorted(users))
    count_objects(ts, facts.rows, 0)  # as far as they were counted before
    return facts


def open_images(facts: Facts) -> list[Row]:
    """The images this user could be given now."""
    me = f"@{claims.owner(facts.user)}"
    return [
        r
        for r in facts.rows
        if not r.processed
        and not claims.held_by_other(r.claimed_by, r.claimed_at, me, facts.claim_hours)
    ]


def has_good_model(ts: Any, units: Sequence[Row]) -> bool:
    """Whether a model of the set was tested, and its result page offers to run it on
    all images rather than to outline more."""
    try:
        models = models_of(ts)
    except Exception:  # noqa: BLE001 - it only decides which button is filled
        logger.warning("The models of %s could not be listed", ts.name, exc_info=True)
        return False
    for info in models:
        try:
            if info.score["images"] and training.advice(info, units).run:
                return True
        except (KeyError, TypeError, ValueError, AttributeError):
            logger.warning("The record of model %s is damaged", info.name)
    return False


# --- Words --------------------------------------------------------------------------


def count(number: int, noun: str) -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def objects_words(number: int | None) -> str:
    return "objects not counted" if number is None else count(number, "object")


def apart_words(pairs: Sequence[tuple[str, str]], *, people: bool = False) -> str:
    """What :func:`omero_annotate_ai.rows.apart` found, as a warning."""
    if not pairs:
        return ""
    a, b = pairs[0]
    more = f" (and {count(len(pairs) - 1, 'other pair')})" if len(pairs) > 1 else ""
    if people:
        return (
            f"{a} and {b}{more} outlined no condition in common. A difference between "
            "them can then also be a difference between the conditions."
        )
    return (
        f"Nobody outlined images in both {a} and {b}{more}. A difference between them "
        "can then also be a difference between how two people outline."
    )


def when(moment: datetime | None, now: datetime | None = None) -> str:
    """'5 minutes ago', 'today 14:05', 'yesterday 9:30', '3 March'."""
    if moment is None:
        return ""
    now = now or datetime.now().astimezone()
    minutes = int((now - moment).total_seconds() // 60)
    if minutes < 2:
        return "just now"
    if minutes < 60:
        return f"{minutes} minutes ago"
    return clock(moment, now)


def clock(moment: datetime, now: datetime | None = None) -> str:
    """A moment by day and time, as short as the distance allows."""
    now = now or datetime.now().astimezone()
    moment = moment.astimezone()  # a claim is stored in UTC
    days = (moment.date() - now.date()).days
    time = f"{moment.hour}:{moment.minute:02}"
    near = {0: f"today {time}", -1: f"yesterday {time}", 1: f"tomorrow {time}"}
    date = f"{moment.day} {moment:%B}"
    return near.get(days, date if moment.year == now.year else f"{date} {moment.year}")


def access_words(access: SetAccess | None) -> str:
    """What this user, or the others in the group, can do with an OMERO set."""
    if access is None:
        return ""
    if not access.write:
        reason = {
            "look": f"in the OMERO group {access.group} only the owner of a set can "
            "change it",
            "private": f"the OMERO group {access.group} is private",
            "write": "OMERO does not let you change it or its images",
        }[access.sharing]
        whose = "" if access.mine else f" This set belongs to {access.owner}, and"
        return (
            "You can look at this set and its outlines, but not outline, check or "
            f"free images.{whose or ' Here,'} {reason}. To work on it together, ask "
            "your OMERO administrator to make the group read-write."
        )
    if access.sharing == "write":
        return f"Everybody in the OMERO group {access.group} can outline in this set."
    others = (
        "can look at this set, but not outline in it"
        if access.sharing == "look"
        else "cannot see this set"
    )
    return (
        f"Colleagues in the OMERO group {access.group} {others}. An OMERO "
        "administrator can make the group read-write."
    )


def condition_keys(units: Sequence[Row], config: Any) -> list[str]:
    """What the conditions can be split by: what the set was spread over first, then
    every key whose value differs between images, then the wells."""
    values: dict[str, set[str]] = {}
    for row in units:
        for key, value in row.well_metadata.items():
            values.setdefault(key, set()).add(value)
    split = config.split
    spread = [k for k in (split.stratify_by if split else None) or [] if k in values]
    differ = [k for k, v in values.items() if len(v) > 1]
    wells = ["well"] if len({r.well for r in units if r.well}) > 1 else []
    return list(dict.fromkeys([*spread, *differ, *wells]))


class OverviewPage(QWidget):
    def __init__(self, window: MainWindow, ts: Any) -> None:
        super().__init__()
        self.window_ = window
        self.ts = ts
        self.facts: Facts | None = None
        self._closed = False
        self._reading = False
        self._read_at = datetime.now().astimezone()
        self._failed = False  # the last time
        self._noun = "image"

        top = QFrame()
        top.setProperty("role", "bar-top")
        bar = QHBoxLayout(top)
        bar.setContentsMargins(8, 8, 12, 8)
        self.back = _button("Sets", window.go_home, link=True)
        self.account = AccountButton(window)
        bar.addWidget(self.back)
        bar.addWidget(NameLabel(ts.name), 1)
        self.publish = _button("For publication", self.for_publication, link=True)
        self.publish.hide()
        bar.addWidget(self.publish)
        bar.addWidget(self.account)

        self.summary = QLabel()
        self.summary.setProperty("role", "title")
        self.old = _words()
        self.progress = _bar()
        self.outline = _button("Outline images", self.outline_images)
        _fill(self.outline, True)
        self.check_others = _button("", self.check_outlines_of_others)
        self.check_all = _button("Check everything", self.check_everything)
        actions = FlowLayout()
        for button in (self.outline, self.check_others, self.check_all):
            button.hide()
            actions.addWidget(button)
        self.elsewhere: dict[str, QPushButton] = {}
        over_all = outlined_in(ts.config) is not None
        for method, text in ELSEWHERE:
            go = getattr(window, method, None)
            if method == "train" and over_all:
                continue  # its outlines are a model's own
            if go is not None:
                button = _button(text, lambda go=go: go(ts))
                self.elsewhere[method] = button
                actions.addWidget(button)

        self.may = _words()
        self.news = _words()
        self.warning = _words()
        self.balance = _button("", self.outline_for_balance)
        self.balance.hide()
        warned = QHBoxLayout()
        warned.addWidget(self.warning, 1)
        warned.addWidget(self.balance)

        # The heading is the plate's own word: "Compound", not "Conditions".
        self.key = QComboBox()
        self.key.setAccessibleName("Show the images by")
        self.key.addItems(condition_keys(ts.units(), ts.config))
        self.key.currentIndexChanged.connect(lambda _: self._show())
        one = {0: "Images", 1: self.key.currentText()}
        conditions_head = _heading(one.get(self.key.count(), "Images by"))
        conditions_head.addWidget(self.key)
        self.key.setVisible(self.key.count() > 1)
        conditions_head.addStretch(1)
        self.conditions = _Table(stretch=(0, 3, 0, 0, 2))
        people_head = _heading("People")
        self.note = _button("Leave a note", self.leave_note, link=True)
        self.note.hide()
        people_head.addStretch(1)
        people_head.addWidget(self.note)
        self.people = _Table(stretch=(3, 2, 2, 2, 2))

        body = QWidget()
        column = QVBoxLayout(body)
        column.setContentsMargins(48, 28, 48, 24)
        column.setSpacing(12)
        for widget in (self.summary, self.progress, self.old, self.may, self.news):
            column.addWidget(widget)
        column.addLayout(actions)
        column.addSpacing(12)
        column.addLayout(conditions_head)
        column.addWidget(self.conditions)
        column.addLayout(warned)
        column.addSpacing(12)
        column.addLayout(people_head)
        column.addWidget(self.people)
        column.addStretch(1)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        scroll.setWidget(body)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top)
        layout.addWidget(scroll, 1)
        self.setFocusProxy(self.back)
        scrolled = scroll.verticalScrollBar()
        for key, way in (("PgDown", 1), ("PgUp", -1)):
            QShortcut(
                QKeySequence(key),
                self,
                activated=lambda way=way: scrolled.setValue(
                    scrolled.value() + way * scrolled.pageStep()
                ),
            )

        self.timer = QTimer(self)
        self.timer.setInterval(REFRESH_MS)
        self.timer.timeout.connect(self.refresh)

    # --- reading and showing ------------------------------------------------------------

    def refresh(self) -> None:
        if self._reading:
            return
        self._reading = True

        def done(facts: Facts) -> None:
            self._reading = self._failed = False
            if self._closed:
                return
            self.timer.start()
            self._read_at = datetime.now().astimezone()
            self.old.say("")
            in_use = self.people.isAncestorOf(self.focusWidget() or self)
            new = facts != self.facts
            if not new and in_use:
                return  # nothing new: keep the focus on the button it is on
            first = self.facts is None
            self.facts = facts
            self._show(conditions=new)
            self._count_objects(facts)
            if first and self.back.hasFocus():
                for button in (self.outline, *self.elsewhere.values()):
                    if button.property("primary") == "true" and button.isVisible():
                        button.setFocus()

        def failed(exc: BaseException) -> None:
            self._reading = False
            if self._closed:
                return
            self.timer.start()
            if not self._failed:  # said once, not every minute
                self.window_.problem(exc, "read the set")
            self._failed = True
            if self.facts is None:
                self.summary.setText("The set could not be read")
            else:
                self.old.say(
                    "The set could not be read again. These numbers are from "
                    f"{clock(self._read_at)}; it is tried again every minute."
                )

        def read_it() -> Facts:
            facts = read(self.ts)
            if not open_images(facts):  # only then it decides what comes next
                facts.good_model = has_good_model(self.ts, facts.rows)
            return facts

        self.window_.io.run(read_it, done, failed)

    def _count_objects(self, facts: Facts) -> None:
        """Count what the table does not say in short jobs, then show it."""

        def uncounted() -> int:
            return sum(r.processed and r.n_objects is None for r in facts.rows)

        missing = uncounted()
        if not missing:
            return

        def count_some(left: Sequence[Row]) -> None:
            # Without a connection it stays uncounted; the next reading says why.
            self.window_.io.run(
                lambda: count_objects(self.ts, left), counted, lambda _: None
            )

        def counted(left: list[Row]) -> None:
            if self._closed or self.facts is not facts:
                return
            if left:
                count_some(left)
            elif uncounted() < missing:  # some outlines are in no place to count
                self._show()

        count_some(facts.rows)

    def _count(self, number: int) -> str:
        """'3 images', or parts of images."""
        return count(number, self._noun)

    def _show(self, *, conditions: bool = True) -> None:
        """Show the facts; the ``conditions`` only when they changed (a plate has
        hundreds), the rest also because "5 minutes ago" does not stay true."""
        facts = self.facts
        if facts is None:
            return
        (total,) = rows.by_condition(facts.rows, "") or [Tally("", 0, 0, 0)]
        self._noun = rows.unit_noun(facts.rows)
        images = len({r.image_uri for r in facts.rows})
        of_images = f" of {count(images, 'image')}" if self._noun != "image" else ""
        self.summary.setText(
            f"{total.done} of {self._count(total.images)}{of_images} outlined, "
            f"{objects_words(total.objects)}"
            + (f", {facts.unchecked} not checked" if facts.unchecked else "")
        )
        self.progress.setMaximum(max(total.images, 1))
        self.progress.setValue(total.done)
        self.may.say(access_words(self.ts.access), muted=self.ts.may_write)
        self.news.say(self._news(facts))
        self._show_actions(facts)
        if conditions:
            self._show_conditions(facts)
        self._show_people(facts)

    def _name(self, user: str) -> str:
        if self.facts is not None and user == self.facts.user:
            return f"{self.facts.names.get(user, user)} (you)"
        return self.facts.names.get(user, user) if self.facts else user

    def _show_actions(self, facts: Facts) -> None:
        may_write = self.ts.may_write
        to_outline = bool(open_images(facts))
        self.outline.setVisible(may_write and to_outline)
        # One filled button: what comes next. A set over all images has nothing to
        # train on, so what is left there is to look at it.
        after = "run_model" if facts.good_model else "train"
        after = (
            after
            if after in self.elsewhere and "train" in self.elsewhere
            else "explore"
        )
        for method, button in self.elsewhere.items():
            _fill(button, may_write and not to_outline and method == after)
        others = self.others_images()
        self.check_others.setText(f"Check outlines of others ({len(others)})")
        self.check_others.setVisible(may_write and bool(others))
        drawn = any(r.processed and not r.excluded for r in facts.rows)
        self.check_all.setVisible(may_write and drawn)
        self.note.setVisible(
            not self.ts.read_only and self._my_session(facts) is not None
        )
        self.publish.setVisible(may_write)

    def others_images(self) -> list[str]:
        """Images outlined by somebody else (or by a model), without excluded ones and
        those somebody has checked already."""
        facts = self.facts
        if facts is None:
            return []
        over_all = outlined_in(self.ts.config) is not None
        copied = EXTERNAL_TOOL if over_all else None  # drawn or checked by a person
        return [
            r.annotation_id
            for r in facts.rows
            if r.processed
            and not r.excluded
            and r.annotation_id not in facts.checked
            and rows.drawn_by(r, facts.sessions) not in (facts.user, copied)
        ]

    def _news(self, facts: Facts) -> str:
        """What the others did since this user was here, and the notes they left."""
        moment = rows.last_visit(facts.sessions, facts.user)
        if moment is None:
            return ""
        parts: list[str] = []
        for entry in rows.since(facts.rows, facts.sessions, facts.user, moment):
            did = [f"outlined {self._count(entry.outlined)}"] if entry.outlined else []
            if entry.corrected:
                did.append(f"corrected {self._count(entry.corrected)}")
            name = self._name(entry.name)
            text = f"{name} {' and '.join(did)}" if did else name
            parts.append(text + (f", and wrote: “{entry.note}”" if entry.note else ""))
        return (
            f"Since you were here ({when(moment)}): {'; '.join(parts)}" if parts else ""
        )

    def _show_conditions(self, facts: Facts) -> None:
        key = self.key.currentText()
        self.conditions.hide()  # or Qt lays out all rows again for each cell
        self.conditions.clear()
        drawers: dict[str, Counter[str]] = {}
        for r in facts.rows:
            if r.processed and not r.excluded:
                who = self._name(rows.drawn_by(r, facts.sessions))
                drawers.setdefault(rows.condition(r, key), Counter())[who] += 1
        for tally in rows.by_condition(facts.rows, key):
            bar = _bar()
            bar.setMaximum(tally.images)
            bar.setValue(tally.done)
            self.conditions.add(
                NameLabel(tally.name),
                bar,
                QLabel(f"{tally.done} of {self._count(tally.images)}"),
                QLabel(objects_words(tally.objects) if tally.done else ""),
                NameLabel(
                    ", ".join(
                        f"{n} {c}" for n, c in drawers.get(tally.name, {}).items()
                    ),
                    "muted",
                ),
            )
        omero = self.ts.config.omero
        plates = len(omero.get_all_container_ids()) > 1
        if key == "well" and (omero.container_type == "screen" or plates):
            self.conditions.add_note(
                "Wells with the same name on different plates are counted together.",
                None,
            )
        self.conditions.show()
        self._show_warning(facts, key)

    def _show_warning(self, facts: Facts, key: str) -> None:
        """Say it when two conditions were outlined by different people only."""
        pairs = rows.apart(facts.rows, facts.sessions, key) if key else []
        self._balance_ids: list[str] = []
        self.balance.hide()
        self.warning.say(apart_words(pairs))
        if not pairs or not self.ts.may_write:
            return
        a, b = pairs[0]
        mine = {
            rows.condition(r, key)
            for r in facts.rows
            if r.processed
            and not r.excluded
            and rows.drawn_by(r, facts.sessions) == facts.user
        }
        for name in sorted({a, b} - mine):
            ids = [
                r.annotation_id
                for r in open_images(facts)
                if rows.condition(r, key) == name
            ]
            if ids:
                self._balance_ids = ids
                self.balance.setText(f"Outline images of {on_button(name)} next")
                self.balance.show()
                return

    def _show_people(self, facts: Facts) -> None:
        self.people.clear()
        people = rows.by_person(facts.rows, facts.sessions, facts.claim_hours)
        for person in people:
            self.people.add(
                NameLabel(self._name(person.name)),
                QLabel(f"{self._count(person.done)} outlined"),
                QLabel(objects_words(person.objects) if person.done else ""),
                _muted(when(person.last_active)),
                QLabel(f"working on {self._count(person.now)}" if person.now else ""),
            )
            self._show_claims(person, facts)
        if not people:
            self.people.add(_muted("Nobody has outlined anything yet."))

    def _show_claims(self, person: Person, facts: Facts) -> None:
        """Below a person: what their claims mean, and *Free these images*."""
        mine = person.name == facts.user
        until = clock(person.now_until) if person.now_until else ""
        said: list[str] = []
        one = person.now == 1
        if person.now and mine:
            said.append(
                f"You hold {self._count(person.now)} on another computer or in "
                f"another window, until {until}. Once freed, the first outline "
                "saved counts; the other computer does not overwrite it."
            )
        elif person.now:
            what = f"this {self._noun}" if one else f"these {self._count(person.now)}"
            said.append(
                f"Nobody else gets {what} now. {'It comes' if one else 'They come'} "
                f"free when {self._name(person.name)} saves {'it' if one else 'them'} "
                f"or closes the app, at the latest {until}."
            )
        if person.stale:
            said.append(
                f"{self._count(person.stale)} left open more than "
                f"{facts.claim_hours:g} hours ago, probably by accident."
            )
        if not said:
            return
        button = None
        if (person.stale or mine) and not self.ts.read_only:
            free = person.stale + (person.now if mine else 0)
            button = _button(
                f"Free this {self._noun}" if free == 1 else f"Free these {self._noun}s",
                lambda: self.free_images(person.name),
            )
        self.people.add_note(" ".join(said), button)

    # --- what it does -----------------------------------------------------------------

    def outline_images(self) -> None:
        self.window_.annotate(self.ts)

    def outline_for_balance(self) -> None:
        self.window_.annotate(self.ts, ids=self._balance_ids)

    def check_outlines_of_others(self) -> None:
        self.window_.annotate(self.ts, review=True, ids=self.others_images())

    def check_everything(self) -> None:
        self.window_.annotate(self.ts, review=True)

    def free_images(self, user: str) -> None:
        """Free what may be freed of ``user``'s images (the core decides, on the
        table as it is then)."""
        held = [
            r.annotation_id
            for r in (self.facts.rows if self.facts else ())
            if claims.user_of(r.claimed_by) == user
        ]
        ts = self.ts

        def done(freed: list[str]) -> None:
            if not self._closed:
                self.window_.say(
                    f"{self._count(len(freed))} can be outlined again."
                    if freed
                    else f"Somebody took these {self._noun}s meanwhile; nothing was freed."
                )
                self.refresh()

        self.window_.run_io(lambda: claims.free(ts, held), done, "free the images")

    def _my_session(self, facts: Facts) -> int | None:
        """This user's last session: where a note to the others is kept."""
        mine = [s.id for s in facts.sessions if s.user == facts.user]
        return max(mine, default=None)

    def leave_note(self) -> None:
        facts = self.facts
        session = self._my_session(facts) if facts is not None else None
        if facts is None or session is None:
            return
        old = next((s.note for s in facts.sessions if s.id == session), None) or ""
        text, ok = QInputDialog.getText(
            self,
            "Leave a note",
            "What should the others know? They see it when they open the set.",
            text=old,
        )
        if ok:
            self.window_.run_io(
                lambda: self.ts.set_session_note(session, text.strip()),
                lambda _: None if self._closed else self.refresh(),
                "save the note",
            )

    def for_publication(self) -> None:
        PublishDialog(self.window_, self.ts).open()

    # --- window hooks -------------------------------------------------------------------

    def connection_changed(self) -> None:
        """Another user or group may not see this set, and its images are read with
        the old connection: back to the list, unless it is all on this computer."""
        if needs_omero(self.ts.config):
            self.window_.go_home()
        else:
            self.account.refresh()

    def close_page(self) -> None:
        self._closed = True
        self.timer.stop()


# --- Small widgets --------------------------------------------------------------------


def _button(text: str, do: Callable[[], Any], *, link: bool = False) -> QPushButton:
    button = QPushButton(text)
    if link:
        button.setProperty("role", "link")
    button.clicked.connect(lambda _=False: do())
    return button


def _fill(button: QPushButton, on: bool) -> None:
    """Make it the filled button of the page, or a plain one again."""
    button.setProperty("primary", "true" if on else "")
    button.style().unpolish(button)  # Qt reads the property only when polishing
    button.style().polish(button)


def _bar() -> QProgressBar:
    bar = QProgressBar()
    bar.setTextVisible(False)
    bar.setFixedHeight(6)
    return bar


def _strong(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "strong")
    return label


def _muted(text: str) -> QLabel:
    return wrapped(text, "muted")


def _heading(text: str) -> QHBoxLayout:
    layout = QHBoxLayout()
    layout.setSpacing(12)
    layout.addWidget(_strong(text))
    return layout


class _words(QLabel):  # noqa: N801 - used like the functions above
    """A sentence that takes no room when there is nothing to say."""

    def __init__(self) -> None:
        super().__init__()
        self.setTextFormat(Qt.TextFormat.PlainText)
        self.setWordWrap(True)
        self.setMinimumWidth(1)  # a long name in it does not widen the window
        self.hide()

    def say(self, text: str, *, muted: bool = True) -> None:
        self.setProperty("role", "muted" if muted else "")
        self.style().unpolish(self)  # Qt reads the property only when polishing
        self.style().polish(self)
        self.setText(text)
        self.setVisible(bool(text))


class _Table(QFrame):
    """Rows of labels in a panel; a note can span the row below."""

    def __init__(self, stretch: Sequence[int]) -> None:
        super().__init__()
        self.setProperty("role", "float")
        self.grid = QGridLayout(self)
        self.grid.setContentsMargins(16, 12, 16, 12)
        self.grid.setHorizontalSpacing(24)
        self.grid.setVerticalSpacing(10)
        self.used = 0  # the grid's own rowCount never shrinks
        for column, share in enumerate(stretch):
            self.grid.setColumnStretch(column, share)

    def clear(self) -> None:
        while (item := self.grid.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        self.used = 0

    def add(self, *cells: QWidget) -> None:
        for column, cell in enumerate(cells):
            self.grid.addWidget(cell, self.used, column)
        self.used += 1

    def add_note(self, text: str, button: QPushButton | None) -> None:
        self.grid.addWidget(_muted(text), self.used, 0, 1, 4)
        if button is not None:
            self.grid.addWidget(button, self.used, 4, Qt.AlignmentFlag.AlignRight)
        self.used += 1
