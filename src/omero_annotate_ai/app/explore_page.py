# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Explore: a set at a glance, as images and as objects.

*Images* is a wall of thumbnails with their outlines; above it one bar per image, as
high as its number of objects. *Objects* is a wall of all outlined objects at one scale,
beside it what they measure. Both show what one filter keeps and what one selection
holds, so a choice made in one is there in the other. The page only reads: nothing is
claimed, repaired or written until the user goes on to check images.
"""

from __future__ import annotations

import random
import time
import traceback
from collections.abc import Callable
from html import escape
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtCore import QSignalBlocker, Qt, QTimer
from qtpy.QtGui import QAction, QActionGroup
from qtpy.QtWidgets import (
    QButtonGroup,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..rows import apart
from ..trainingset import needs_omero
from ..words import count
from . import theme
from .explore_cache import Thumb, count_objects, drop_outdated, name_of, objects_path
from .explore_data import (
    DONE,
    MADE,
    OPEN,
    PART,
    PERSON,
    SORTS,
    STATE,
    WELL,
    Entry,
    Filter,
    Group,
    View,
    arrange,
    entries_of,
    facet_label,
    others,
    shared_conditions,
    shown_names,
    stand_out,
    tally,
    useful_facets,
)
from .explore_images import ImageWall, Preview, Skyline, second_line
from .explore_objects import ObjectsPanel, ObjectWall
from .explore_reader import Reader
from .explore_wall import Wall
from .flow import FlowLayout
from .labels import NameLabel, on_button, plain, tip, wrapped
from .overview import Facts, apart_words, known, read
from .population import MEASURE, MEASURES, Population, UnitObjects

if TYPE_CHECKING:
    from .window import MainWindow

REDRAW_SECONDS = 1.0
"""How often the page follows the measuring."""
HINT = "   ".join(  # where it is broken off, a key stays with its word
    keys.replace(" ", "\u00a0")
    for keys in (
        "Space larger",
        "Enter check",
        "O outlines",
        "+ − size",
        "/ search",
        "1 2 views",
    )
)
CARET = " \u25be"
"""Says that a button opens a menu (the theme hides Qt's own arrow)."""
CONDITION = "Condition"
KINDS = {
    "whole": "Whole objects",
    "all": "All objects",
    "cut": "Cut off by the edge",
    "pieces": "In several pieces",
}
OBJECT_ORDERS = {
    "unlike": "Stand out most first",
    "high": "{measure}, high to low",
    "low": "{measure}, low to high",
    "image": "Image by image",
}


class _CheckMenu(QMenu):
    """Stays open while boxes are ticked, so several values take one visit."""

    def _tick(self) -> bool:
        action = self.activeAction()
        if action is None or not action.isCheckable() or not action.isEnabled():
            return False
        action.trigger()
        return True

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        if not self._tick():
            super().mouseReleaseEvent(event)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802
        if event.key() != Qt.Key.Key_Space or not self._tick():
            super().keyPressEvent(event)


class _Over(QWidget):
    """``over`` on top of ``under``, both filling it (``under`` keeps the focus)."""

    def __init__(self, under: QWidget, over: QWidget) -> None:
        super().__init__()
        self._both = (under, over)
        for widget in self._both:
            widget.setParent(self)

    def resizeEvent(self, _: Any) -> None:  # noqa: N802
        for widget in self._both:
            widget.setGeometry(self.rect())


def _menu_button(menu: QMenu, fill: Callable[[], None]) -> QToolButton:
    """A button with ``menu``, which ``fill`` fills each time it opens."""
    button = QToolButton()
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    menu.setParent(button, menu.windowFlags())
    menu.aboutToShow.connect(fill)
    button.setMenu(menu)
    return button


def _fill_choices(
    menu: QMenu, choices: dict[Any, str], chosen: Any, choose: Callable[[Any], None]
) -> None:
    """One of ``choices`` (value: text) at a time."""
    menu.clear()
    group = QActionGroup(menu)
    for value, text in choices.items():
        action = QAction(
            on_button(text), group, checkable=True, checked=value == chosen
        )
        action.triggered.connect(lambda _, v=value: choose(v))
        menu.addAction(action)


def _toggle(text: str) -> QToolButton:
    button = QToolButton()
    button.setText(text)
    button.setCheckable(True)
    button.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
    return button


def _link(text: str, do: Callable[[], Any]) -> QPushButton:
    button = QPushButton(text)
    button.setProperty("role", "link")
    button.clicked.connect(lambda _=False: do())
    return button


def _bar(role: str, *margins: int) -> tuple[QFrame, QHBoxLayout]:
    frame = QFrame()
    frame.setProperty("role", role)
    bar = QHBoxLayout(frame)
    bar.setContentsMargins(*margins)
    return frame, bar


def _wrapping_bar(*margins: int, spacing: int) -> tuple[QFrame, FlowLayout]:
    """A bar that goes on on a second line where the window is too narrow."""
    frame = QFrame()
    frame.setProperty("role", "bar-top")
    bar = FlowLayout(frame, spacing=spacing)
    bar.setContentsMargins(*margins)
    return frame, bar


class ExplorePage(QWidget):
    """Call :meth:`refresh` once it is shown."""

    def __init__(self, window: MainWindow, ts: Any) -> None:
        super().__init__()
        self.window_ = window
        self.ts = ts
        self.view = window.explored.setdefault(ts.bundle_dir, View())
        self.facts: Facts | None = None
        self.entries: list[Entry] = []
        self.counts: dict[str, int] = {}
        self.remarks: dict[str, str] = {}
        self.facets: list[str] = []
        self.groups: list[Group] = []
        self.population = Population()
        self.measured: dict[str, UnitObjects] = {}
        self.unmeasured: dict[str, BaseException] = {}
        self._names: dict[str, str] = {}  # per image: changes with its outlines
        self._kept: set[str] = set()  # images measured in an earlier run
        self._fresh: list[str] = []  # measured, but not in the population yet
        self._unlike = self.population.unlike("")
        self._compared: tuple[Any, ...] = ()
        self._measuring = False
        self._holding = False  # new objects wait until the pointer leaves the wall
        self._drawn_at = 0.0
        self._closed = False
        self._told_failure = False
        self._sharp = ""  # the image of which the preview has the full detail
        # Coming back: what to show again, once it is there.
        self._to_image, self._to_object = self.view.image, self.view.object
        self._carried: set[str] = set()  # selected images whose objects are to come

        self.reader = Reader(ts, window.io.run)
        self.reader.thumb.connect(self._thumb_ready)
        self.reader.sharp.connect(self._sharp_ready)
        self.reader.cuts.connect(self._cuts_ready)
        self.reader.objects.connect(self._objects_ready)
        self.reader.counted.connect(self._counted)
        self.reader.failed.connect(self._thumb_failed)
        self.reader.stopped.connect(self._stopped)

        self.image_wall = ImageWall(self.view, self.reader.get, self.reader.is_broken)
        self.image_wall.view_changed.connect(self._images_scrolled)
        self.object_wall = ObjectWall(self.view)
        self.object_wall.caption = self._caption
        self.object_wall.wanted.connect(self._want_cuts)
        self.object_wall.pointed.connect(self._release)
        for wall in (self.image_wall, self.object_wall):
            wall.current_changed.connect(self._current_changed)
            wall.selection_changed.connect(self._show_check)
            wall.pointed.connect(self._show_facts)
            wall.larger.connect(self.toggle_preview)
            wall.opened.connect(self.check_chosen)
        self.skyline = Skyline()
        self.skyline.picked.connect(self._go_to)
        self.preview = Preview(self.view)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self._top_bar())
        layout.addWidget(self._filter_bar())
        layout.addWidget(self._skyline_bar())
        self.walls = QStackedWidget()
        self.walls.addWidget(self.image_wall)
        self.walls.addWidget(self.object_wall)
        middle = QHBoxLayout()
        middle.setSpacing(0)
        middle.addWidget(self._panel())
        middle.addWidget(_Over(self.walls, self._preview_box()), 1)
        layout.addLayout(middle, 1)
        layout.addWidget(self._bottom_bar())
        self._recount = QTimer(self)  # counts learned from masks come in one by one
        self._recount.setSingleShot(True)
        self._recount.setInterval(250)
        self._recount.timeout.connect(self._show_counts)
        self._show_view()
        self._show_words([])
        self._show_check()

    # --- the bars ---------------------------------------------------------------------

    def _top_bar(self) -> QFrame:
        frame, bar = _wrapping_bar(8, 8, 12, 8, spacing=6)
        self.back = _link("Sets", self.window_.go_home)
        self.as_images, self.as_objects = _toggle("Images"), _toggle("Objects")
        self.as_images.setToolTip("1")
        self.as_objects.setToolTip("2")
        views = QButtonGroup(self)
        for button, shown in ((self.as_images, False), (self.as_objects, True)):
            views.addButton(button)
            button.clicked.connect(lambda _, o=shown: self.show_view(objects=o))
        self.summary = QLabel()
        self.summary.setProperty("role", "muted")
        self.progress = QProgressBar()
        self.progress.setFixedSize(90, 6)
        self.progress.setTextVisible(False)
        self.progress.hide()
        self.retry = _link("Try again", self.refresh)
        self.retry.hide()
        self.their_images = QPushButton("Show their images")
        self.their_images.clicked.connect(self.show_their_images)
        overview = QPushButton("Overview")
        overview.clicked.connect(lambda: self.window_.overview(self.ts))
        self.check = QPushButton()
        self.check.setProperty("primary", "true")
        self.check.clicked.connect(self.check_chosen)
        bar.addWidget(self.back)
        name = NameLabel(self.ts.name)
        name.setContentsMargins(0, 0, 8, 0)
        self.summary.setContentsMargins(8, 0, 0, 0)
        bar.addWidget(name)
        bar.addWidget(self.as_images)
        bar.addWidget(self.as_objects)
        bar.addWidget(self.summary)
        bar.addWidget(self.progress)
        bar.addWidget(self.retry)
        bar.push_right()
        together = QWidget()  # also on a second line
        together.setProperty("role", "panel")
        actions = QHBoxLayout(together)
        actions.setContentsMargins(0, 0, 0, 0)
        for button in (self.their_images, overview, self.check):
            actions.addWidget(button)
        bar.addWidget(together)
        return frame

    def _filter_bar(self) -> QFrame:
        frame, bar = _wrapping_bar(8, 4, 12, 4, spacing=2)
        self.group_button = _menu_button(QMenu(), self._fill_groups)
        self.sort_button = _menu_button(QMenu(), self._fill_sorts)
        bar.addWidget(self.group_button)
        bar.addWidget(self.sort_button)
        self.filters: dict[str, QToolButton] = {}
        for name in (CONDITION, PERSON, STATE, PART, MADE):
            self.filters[name] = _menu_button(
                _CheckMenu(), lambda n=name: self._fill_filter(n)
            )
            bar.addWidget(self.filters[name])
        self.odd = _toggle("")
        self.odd.setToolTip(
            "Images with far fewer or more objects than the others in their group"
        )
        self.odd.setChecked(self.view.odd)
        self.odd.toggled.connect(self._only_odd)
        self.of_objects = _toggle("")
        self.of_objects.setToolTip("Click to show the other images too")
        self.of_objects.clicked.connect(self._drop_their_images)
        self.everything = _link("Show all", self.show_all)
        self.search = QLineEdit(self.view.filter.text)
        self.search.setPlaceholderText("Image or well")
        self.search.setClearButtonEnabled(True)
        self.search.setFixedWidth(theme.scaled(160))
        self.search.textChanged.connect(self._searched)
        self.search.returnPressed.connect(lambda: self.wall.setFocus())
        bar.addWidget(self.odd)
        bar.addWidget(self.of_objects)
        bar.addWidget(self.everything)
        bar.push_right()
        bar.addWidget(self.search)
        return frame

    def _skyline_bar(self) -> QFrame:
        self.skyline_bar, bar = _bar("bar-top", 16, 6, 16, 6)
        bar.setSpacing(16)
        self.scale = QLabel()
        self.scale.setProperty("role", "muted")
        self.scale.setMinimumWidth(theme.scaled(120))
        bar.addWidget(self.scale)
        bar.addWidget(self.skyline, 1)
        return self.skyline_bar

    def _panel(self) -> ObjectsPanel:
        self.kind_button = _menu_button(QMenu(), self._fill_kinds)
        self.panel = ObjectsPanel(self.kind_button)
        self.panel.brushed.connect(self._brushed)
        self.panel.activated.connect(self._activate)
        self.panel.picked.connect(self._pick_group)
        self.panel.fair.connect(self._only_shared)
        return self.panel

    def _preview_box(self) -> QWidget:
        self.preview_box = QWidget()
        self.preview_box.setProperty("role", "stage")
        self.details = QLabel()
        self.details.setWordWrap(True)
        self.details.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.details.setTextFormat(Qt.TextFormat.RichText)
        side = QFrame()
        side.setProperty("role", "panel")
        side.setFixedWidth(260)
        column = QVBoxLayout(side)
        column.setContentsMargins(16, 16, 16, 16)
        column.addWidget(self.details, 1)
        row = QHBoxLayout(self.preview_box)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(0)
        row.addWidget(self.preview, 1)
        row.addWidget(side)
        self.preview_box.hide()
        return self.preview_box

    def _bottom_bar(self) -> QFrame:
        frame, bar = _bar("bar-bottom", 16, 5, 16, 5)
        words = QVBoxLayout()
        words.setSpacing(0)
        self.about, self.origin = plain(), plain(role="muted")
        for label in (self.about, self.origin):
            # A long image name must not make the window wider.
            label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            words.addWidget(label)
        hint = wrapped(HINT, "muted")
        hint.setToolTip(
            "Shift and arrows, or Ctrl and click, select several.\n"
            "Esc takes back the last choice. F5 reads the set again."
        )
        hint.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        bar.addLayout(words, 1)
        bar.addSpacing(16)
        bar.addWidget(hint, 1)
        return frame

    # --- the two views ----------------------------------------------------------------

    @property
    def wall(self) -> Wall:
        return self.object_wall if self.view.objects else self.image_wall

    def show_view(self, *, objects: bool) -> None:
        """Images or objects; what is selected in one is selected in the other."""
        if objects == self.view.objects:
            self.wall.setFocus()
            return
        if self.previewing:
            self.toggle_preview()
        population = self.population
        if objects:
            if self.view.of_objects is None:
                self._carried = set(self.image_wall.selected)
                self.object_wall.selected = self._objects_of(self._carried)
            self.view.of_objects = None  # the objects themselves are here again
        else:
            picked = self.object_wall.selected
            self.image_wall.selected = {population.entry(i).id for i in picked}
            current = self.object_wall.current_key
            if current is not None:
                self._to_image = population.entry(current).id
        self.view.objects = objects
        self._show_view()
        self.show_chosen()

    def _show_view(self) -> None:
        shown = self.view.objects
        self.as_images.setChecked(not shown)
        self.as_objects.setChecked(shown)
        self.skyline_bar.setVisible(not shown)
        self.panel.setVisible(shown)
        self.walls.setCurrentWidget(self.wall)
        self.setFocusProxy(self.wall)
        self.wall.setFocus()

    def _objects_of(self, ids: set[str]) -> set[int]:
        flags = [e.id in ids for e in self.population.entries]
        return set(np.flatnonzero(self.population.of(flags)).tolist()) if ids else set()

    def show_their_images(self) -> None:
        """Go on with the images of the objects selected, else of all shown."""
        wall = self.object_wall
        keys = wall.chosen() if wall.selected else wall.keys
        self.view.of_objects = self._centres(keys)
        self.show_view(objects=False)
        self.image_wall.select(set(self.view.of_objects) & set(self.image_wall.keys))

    def _drop_their_images(self) -> None:
        self.view.of_objects = None
        self.image_wall.selected.clear()
        self.show_chosen()

    def _centres(self, keys: list[int]) -> dict[str, tuple[float, float]]:
        """Of the first of these objects on each image."""
        _, first = np.unique(self.population.unit[keys], return_index=True)
        chosen = [keys[at] for at in np.sort(first).tolist()]
        return {self.population.entry(i).id: self.population.centre(i) for i in chosen}

    # --- reading the set --------------------------------------------------------------

    def refresh(self) -> None:
        """Read the set as it is now; what is chosen and what is current stay."""
        self._told_failure = False
        self.retry.hide()
        ts = self.ts

        def read_state() -> tuple[Facts, set[str], BaseException | None]:
            offline = None
            try:
                facts = read(ts)
            except Exception as exc:  # noqa: BLE001 - what is known here still shows
                facts, offline = known(ts), exc
                count_objects(ts, facts.rows, 0)
            drop_outdated(ts, facts.rows)
            kept = {r.annotation_id for r in facts.rows if objects_path(ts, r).exists()}
            return facts, kept, offline

        def done(result: tuple[Facts, set[str], BaseException | None]) -> None:
            if self._closed:
                return
            self.facts, self._kept, offline = result
            self.retry.hide()  # a read from before may have failed since the click
            self._show_read(self.facts)
            if offline is not None:
                self._stopped(offline)

        def failed(_: BaseException) -> None:
            if not self._closed:
                self.summary.setText("The set could not be read")
                self.retry.show()

        self.window_.run_io(read_state, done, "read the set", failed)

    def _show_read(self, facts: Facts) -> None:
        self.entries = entries_of(facts)
        names = {e.id: name_of(e.row) for e in self.entries}
        changed = [i for i, n in self._names.items() if names.get(i) != n]
        self._names = names
        self.reader.forget(changed)
        self.image_wall.forget_tiles()
        self.object_wall.forget_cuts(changed)
        self.unmeasured.clear()
        for annotation_id in changed:
            self.measured.pop(annotation_id, None)
        self._renew_population()
        self._offer_facets()
        self.show_chosen()
        self.reader.count([e.row for e in self.entries])

    def _renew_population(self) -> None:
        """The images are read anew; what was measured of them stays."""
        old, wall = self.population, self.object_wall
        places = [
            (old.entry(i).id, int(old.position[i]))
            for i in (*wall.selected, *([] if wall.current < 0 else [wall.current_key]))
        ]
        self.population = Population([e for e in self.entries if e.state == DONE])
        self._fresh = []
        self.population.add(
            (at, self.measured[e.id])
            for at, e in enumerate(self.population.entries)
            if e.id in self.measured
        )
        numbers = self.population.numbers(places)
        if wall.current >= 0:
            self._to_object = self._to_object or places.pop()
            numbers.pop()
        wall.keys, wall.current, wall.hovered = [], -1, -1
        wall.selected = {n for n in numbers if n is not None}
        self._measuring = False

    def _offer_facets(self) -> None:
        """Filters and groups for what differs between the images of this set."""
        self.facets = useful_facets(self.entries)
        wells = self._wells()
        if self.view.group_by is None:
            spread = [WELL + k for k in self.ts.config.split.stratify_by or ()]
            few = [f for f in wells if len({e.value(f) for e in self.entries}) <= 12]
            person = [PERSON] if PERSON in self.facets else [""]
            offered = [f for f in (*spread, *few) if f in wells]
            self.view.group_by = [*offered, *person][0]
        self.filters[CONDITION].setVisible(bool(wells))
        for name in (PERSON, STATE, PART, MADE):
            self.filters[name].setVisible(name in self.facets)

    def _wells(self) -> list[str]:
        return [f for f in self.facets if f.startswith(WELL)]

    @property
    def by(self) -> str:
        return self.view.group_by or ""

    # --- what is shown ----------------------------------------------------------------

    def show_chosen(self) -> None:
        """Show what the filter keeps, in the chosen groups and order."""
        self._look_at_counts()
        chips = self.view.of_objects
        ids = None if chips is None else frozenset(chips)
        if self.view.odd:
            odd = frozenset(self.remarks)
            ids = odd if ids is None else ids & odd
        self.view.filter.ids = ids
        kept = [e for e in self.entries if self.view.filter.keeps(e)]
        if self.view.objects:
            self._show_objects()
            self._measure()
        else:
            self._show_images()
        self._show_words(kept)
        self._show_check()
        self._show_facts()

    def _look_at_counts(self) -> None:
        self.counts = {
            e.id: e.row.n_objects
            for e in self.entries
            if e.state == DONE and e.row.n_objects is not None
        }
        self.remarks = stand_out(self.entries, self.by, self.counts)

    def _show_images(self) -> None:
        self.groups = arrange(self.entries, self.by, self.view.order, self.counts)
        keeps = self.view.filter.keeps
        parts = [
            Group(g.name, tuple(e for e in g.entries if keeps(e))) for g in self.groups
        ]
        wall = self.image_wall
        wall.counts, wall.remarks = self.counts, self.remarks
        wall.empty_text = (
            "No images match. Esc shows all of them again."
            if self.view.filter.active
            else "This set has no images."
            if self.entries
            else ""
        )
        back_to, self._to_image = self._to_image, ""
        wall.show_groups([g for g in parts if g.entries])
        if back_to:
            wall.go_to(back_to)
        self._show_skyline()

    def _show_skyline(self) -> None:
        shown = set(self.image_wall.keys)
        self.skyline.show_groups(self.groups, self.counts, self.remarks, shown)
        without = any(e.state != DONE for e in self.entries)
        self.scale.setText(
            f"Objects per image\n0 to {self.skyline.top:,}"
            + "\nHollow: no outlines" * without
        )

    def _counted(self) -> None:
        self._recount.start()

    def _show_counts(self) -> None:
        """Counts came in: new sums and bars, but every image stays where it is until
        all are counted."""
        if self._closed:
            return
        by_count = self.view.order.endswith("objects") and not self.view.objects
        if by_count and not self.reader.counting:
            self.show_chosen()
            return
        self._look_at_counts()
        self.image_wall.counts = self.counts
        self.image_wall.remarks = self.remarks
        self.image_wall.viewport().update()
        if not self.view.objects:
            self._show_skyline()
        self._show_words([e for e in self.entries if self.view.filter.keeps(e)])

    def _show_words(self, kept: list[Entry]) -> None:
        view, total = self.view, len(self.entries)
        narrowed = view.filter.active or (view.objects and view.narrowed)
        if not self.entries:
            self.summary.setText("Reading the set")
        elif view.objects:
            self._show_measured_words()
        elif view.filter.active:
            self.summary.setText(f"Showing {len(kept):,} of {count(total, 'image')}")
        else:
            self.summary.setText(tally(self.entries, self.counts))
        if not view.objects:
            self.progress.hide()
        self.everything.setVisible(narrowed)
        by = facet_label(self.by)
        self.group_button.setText(
            on_button(f"Grouped by {by}" if by else "Not grouped", 28) + CARET
        )
        order = self._object_orders()[view.object_order] if view.objects else view.order
        self.sort_button.setText(order + CARET)
        self.kind_button.setText(KINDS[view.kind] + CARET)
        for name, button in self.filters.items():
            values = [
                v
                for facet, chosen in view.filter.chosen.items()
                if facet == name or (name == CONDITION and facet.startswith(WELL))
                for v in sorted(chosen)
            ]
            # The value alone says which filter it is of, and takes less room.
            # That of the wells goes by the plate's own words.
            called = name
            if name == CONDITION:
                called = ", ".join(map(facet_label, self._wells())) or name
            called = on_button(called, 18)
            text = on_button(values[0], 18) if len(values) == 1 else called
            if len(values) > 1:
                text = f"{called}: {len(values)}"
            button.setText(text + CARET)
            button.setToolTip(tip(f"{called}: {', '.join(values)}") if values else "")
            button.setCheckable(bool(values))
            button.setChecked(bool(values))
        n = len(self.remarks)
        self.odd.setText(f"{count(n, 'image')} stand{'s' if n == 1 else ''} out")
        self.odd.setVisible(bool(n) or view.odd)
        chip = view.of_objects
        self.of_objects.setVisible(chip is not None)
        self.of_objects.setChecked(chip is not None)
        self.of_objects.setText(f"With chosen objects: {len(chip or ()):,}")

    def _fill_groups(self) -> None:
        wells = self._wells()
        names = ["", *wells, *(f for f in self.facets if f not in wells)]
        choices = {n: facet_label(n) or "Nothing" for n in names}
        _fill_choices(self.group_button.menu(), choices, self.by, self._set_group)

    def _object_orders(self) -> dict[str, str]:
        name = MEASURE[self.view.measure].name
        return {k: text.format(measure=name) for k, text in OBJECT_ORDERS.items()}

    def _fill_sorts(self) -> None:
        menu = self.sort_button.menu()
        if self.view.objects:
            orders, chosen = self._object_orders(), self.view.object_order
        else:
            orders, chosen = {o: o for o in SORTS}, self.view.order
        _fill_choices(menu, orders, chosen, self._set_order)

    def _fill_kinds(self) -> None:
        _fill_choices(self.kind_button.menu(), KINDS, self.view.kind, self._set_kind)

    def _fill_filter(self, name: str) -> None:
        menu = self.filters[name].menu()
        menu.clear()
        wells, chosen = self._wells(), self.view.filter.chosen
        for facet in wells if name == CONDITION else [name]:
            if name == CONDITION and len(wells) > 1:
                menu.addAction(on_button(facet_label(facet))).setEnabled(False)
            picked = chosen.get(facet, set())
            for value, n in self.view.filter.counts(self.entries, facet).items():
                action = menu.addAction(f"{on_button(value)}\t{n:,}")
                action.setCheckable(True)
                action.setChecked(value in picked)
                action.setEnabled(n > 0 or value in picked)
                action.toggled.connect(
                    lambda on, f=facet, v=value: self._choose(f, v, on)
                )

    def _choose(self, facet: str, value: str, on: bool) -> None:
        chosen = self.view.filter.chosen.setdefault(facet, set())
        (chosen.add if on else chosen.discard)(value)
        self.show_chosen()

    def _searched(self, text: str) -> None:
        self.view.filter.text = text.strip()
        self.show_chosen()

    def _only_odd(self, on: bool) -> None:
        self.view.odd = on
        self.show_chosen()

    def show_all(self) -> None:
        self.view.filter = Filter()
        self.view.odd, self.view.of_objects = False, None
        self.view.ranges.clear()
        if self.view.kind != "whole":
            self.view.kind = "all"
        with QSignalBlocker(self.search), QSignalBlocker(self.odd):
            self.search.clear()
            self.odd.setChecked(False)
        self.show_chosen()
        self.wall.setFocus()

    def _set_group(self, name: str) -> None:
        self.view.group_by = name
        self.show_chosen()

    def _set_order(self, order: str) -> None:
        if self.view.objects:
            self.view.object_order = order
            self._forget_object()
        else:
            self.view.order = order
        self.show_chosen()
        if not self.view.objects and self.image_wall.keys:
            self.image_wall.go(0)  # another order: start at its first image

    # --- the objects ------------------------------------------------------------------

    def _measure(self) -> None:
        """Measure what is not measured yet: in random order, so that the first charts
        are about the whole set, but first what an earlier run measured."""
        if self._measuring:
            return
        self._measuring = True
        todo = [
            e.row
            for e in self.population.entries
            if e.id not in self.measured and e.id not in self.unmeasured
        ]
        random.Random(0).shuffle(todo)
        todo.sort(key=lambda r: r.annotation_id not in self._kept)
        self.reader.measure(todo)

    @property
    def to_measure(self) -> int:
        """How many images are still to be measured."""
        done = len(self.measured) + len(self.unmeasured)
        return len(self.population.entries) - done

    def _objects_ready(
        self, annotation_id: str, result: UnitObjects | BaseException
    ) -> None:
        if annotation_id not in self._names:
            return
        if isinstance(result, BaseException):
            self.unmeasured[annotation_id] = result
        else:
            self.measured[annotation_id] = result
            self._fresh.append(annotation_id)
        if self.to_measure and time.monotonic() - self._drawn_at < REDRAW_SECONDS:
            if self.view.objects:
                self._show_measured_words()
            return
        self._add_measured()
        if not self.to_measure and self.unmeasured:
            self._tell_unmeasured()

    def _add_measured(self) -> None:
        """The population follows the measuring, except the wall while someone points
        at it (it would move under the pointer)."""
        self._drawn_at = time.monotonic()
        population, fresh = self.population, set(self._fresh)
        self._fresh = []
        for at, entry in enumerate(population.entries):
            if entry.id in fresh:
                part = self.measured[entry.id]
                entry.row.n_objects = len(part.table)
                population.add([(at, part)])
        if self._carried & fresh:
            self.object_wall.selected |= self._objects_of(self._carried & fresh)
        self._look_at_counts()
        if self.view.objects:
            self._show_objects(measuring=True)
            self._show_measured_words()
            self._show_check()

    def _show_measured_words(self) -> None:
        total, left = len(self.population.entries), self.to_measure
        self.progress.setVisible(left > 0 and self.retry.isHidden())
        self.progress.setMaximum(max(total, 1))
        self.progress.setValue(total - left)
        n, every = len(self.object_wall.order), len(self.population)
        if left:
            self.summary.setText(
                f"{total - left:,} of {count(total, 'image')} measured"
            )
        elif self.view.kind == "whole" and not (
            self.view.filter.active or self.view.narrowed
        ):
            cut = f", {every - n:,} cut off by the edge left out" if n < every else ""
            self.summary.setText(
                f"{count(n, 'object')} in {count(total, 'image')}{cut}"
            )
        elif n < every:
            self.summary.setText(f"Showing {n:,} of {count(every, 'object')}")
        else:
            self.summary.setText(f"{count(every, 'object')} in {count(total, 'image')}")

    def _tell_unmeasured(self) -> None:
        self.retry.show()
        errors = self.unmeasured
        reasons = {str(e).splitlines()[0] for e in errors.values() if str(e)}
        files = {e.id: e.row.image_name for e in self.entries}
        self.window_.say(
            f"{count(len(errors), 'image')} could not be measured and "
            f"{'is' if len(errors) == 1 else 'are'} not among the objects. "
            + (f"{reasons.pop()}." if len(reasons) == 1 else ""),
            "\n".join(
                f"{files[i]}: " + "".join(traceback.format_exception(e))
                for i, e in errors.items()
            ),
        )

    def _show_objects(self, *, measuring: bool = False) -> None:
        population, view, keeps = self.population, self.view, self.view.filter.keeps
        if len(population) and population.in_micrometres != view.in_micrometres:
            # Ranges and scale are in the unit shown, which changed.
            view.in_micrometres = population.in_micrometres
            view.ranges.pop("area", None)
            view.scale = 0.0
        compared = (population, population.images, self.by)
        if compared != self._compared:  # not with every step of a brush
            self._compared, self._unlike = compared, population.unlike(self.by)
        kind = population.within({}, view.kind)
        inside = population.of([keeps(e, besides=self.by) for e in population.entries])
        here = population.of([keeps(e) for e in population.entries])
        here &= population.within(view.ranges, view.kind)
        self.panel.show_data(population, view, kind, inside & kind, here)
        self._show_fairness()
        # Someone points at an object: what is new waits until the pointer leaves.
        self._holding = (
            measuring and self.to_measure > 0 and self.object_wall.hovered >= 0
        )
        if not self._holding:
            self._show_object_wall(here, keep_place=measuring)

    def _show_object_wall(self, here: np.ndarray, keep_place: bool) -> None:
        population, view, wall = self.population, self.view, self.object_wall
        if not view.scale and len(population):
            longest = np.maximum(population.column("cut_h"), population.column("cut_w"))
            usual = float(np.median(longest * population.pixel_size))
            view.scale = 104 / usual
        if self.to_measure and not len(population):
            wall.empty_text = "Measuring the objects"
        elif not population.entries:
            wall.empty_text = "No outlines saved in this set yet." * bool(self.entries)
        elif not len(population):
            wall.empty_text = "The saved images have no objects."
        elif not (view.filter.active or view.narrowed):
            wall.empty_text = "Every object is cut off by the edge of its image."
        else:
            wall.empty_text = "No objects match. Esc shows all of them again."
        order = self._ordered(here)
        wall.set_objects(population, order, wall.current_key)
        if self._to_object is not None:  # coming back from an image
            (number,) = population.numbers([self._to_object])
            if number is not None or not self.to_measure:
                self._to_object = None
            if number is not None and wall.go_to(number):
                return
        if not keep_place:
            if wall.current < 0:
                wall.verticalScrollBar().setValue(0)
            else:
                wall.scroll_to(wall.current)

    def _release(self) -> None:
        if self._holding and self.object_wall.hovered < 0:
            self._show_objects()

    def _ordered(self, here: np.ndarray) -> np.ndarray:
        population, order = self.population, self.view.object_order
        found = np.flatnonzero(here)
        if order == "unlike":
            # Outlines in several pieces are all infinitely far; largest first.
            area = population.column("area")[found]
            return found[np.lexsort((-area, -self._unlike.score[found]))]
        if order == "image":
            key = population.unit[found]
        else:
            values = population.values(self.view.measure)[found]
            key = values if order == "low" else -values
        return found[np.argsort(key, kind="stable")]

    def _show_fairness(self) -> None:
        """Whether the groups differ in more than what they are grouped by."""
        facts, wells = self.facts, self._wells()
        condition = self.by if self.by in wells else next(iter(wells), "")
        shared: set[str] = set()
        text = ""
        if facts is not None and condition and self.by in (PERSON, condition):
            people = self.by == PERSON
            key = facet_label(condition)
            pairs = apart(facts.rows, facts.sessions, key, people=people)
            if people:
                names = shown_names(facts)
                pairs = [(names.get(a, a), names.get(b, b)) for a, b in pairs]
                shared, every = shared_conditions(self.entries, condition)
                if shared == every or shared == self.view.filter.chosen.get(condition):
                    shared = set()
            text = apart_words(pairs, people=people)
        self._shared = (condition, shared)
        self.panel.show_fairness(text, len(shared))

    def _only_shared(self) -> None:
        condition, shared = self._shared
        self.view.filter.chosen[condition] = shared
        self.show_chosen()

    def _forget_object(self) -> None:
        """Other objects, or another order: start at the first."""
        self._carried = set()
        self.object_wall.selected.clear()
        self.object_wall.current = -1

    def _brushed(self, key: str, limits: tuple[float, float] | None) -> None:
        if limits is None:
            self.view.ranges.pop(key, None)
        else:
            self.view.ranges[key] = limits
        self._forget_object()
        self.show_chosen()

    def _activate(self, key: str) -> None:
        if key != self.view.measure:
            self.view.measure = key
            self.show_chosen()

    def _set_kind(self, kind: str) -> None:
        self.view.kind = kind
        self._forget_object()
        self.show_chosen()

    def _pick_group(self, name: str) -> None:
        self._choose(
            self.by, name, name not in self.view.filter.chosen.get(self.by, ())
        )

    def _want_cuts(self, units: list[int]) -> None:
        self.reader.want_cuts([self.population.entries[u].row for u in units])

    def _cuts_ready(self, annotation_id: str, cuts: Any) -> None:
        self.object_wall.add_cuts(annotation_id, cuts)

    def _caption(self, i: int) -> str:
        population = self.population
        if self.view.object_order in ("high", "low"):
            key = self.view.measure
            return population.text(key, float(population.values(key)[i]))
        if population.column("pieces")[i] > 1:
            return f"{population.column('pieces')[i]:.0f} pieces"
        key = self._unlike.reason[i]
        name = "" if key == "area" else MEASURE[key].name.lower()
        value = population.text(key, float(population.values(key)[i]))
        return f"{name} {value}".strip()

    # --- thumbnails -------------------------------------------------------------------

    def _images_scrolled(self) -> None:
        wall = self.image_wall
        seen = wall.on_screen()
        self.skyline.set_seen(set(wall.keys[seen.start : seen.stop]))
        if not self.view.objects:
            self.reader.want_thumbs([e.row for e in wall.wanted()])

    def _thumb_ready(self, annotation_id: str) -> None:
        self.image_wall.tile_ready(annotation_id)
        thumb = self.reader.get(annotation_id)
        entry = self._previewed()
        if entry is not None and entry.id == annotation_id != self._sharp:
            self.preview.show_thumb(thumb)

    def _thumb_failed(self, annotation_id: str, exc: BaseException) -> None:
        self.image_wall.tile_ready(annotation_id)
        self.retry.show()
        if not self._told_failure:  # once, however many images it is
            self._told_failure = True
            self.window_.problem(exc, "read some of the images")

    def _stopped(self, exc: BaseException) -> None:
        """No connection: say it once, and offer to go on."""
        self.window_.problem(exc, "read the images")
        self.retry.show()
        self.progress.hide()

    # --- the larger preview -----------------------------------------------------------

    @property
    def previewing(self) -> bool:
        return not self.preview_box.isHidden()

    def _entry(self, key: Any) -> Entry | None:
        """The image shown under ``key`` of the wall, or that object ``key`` is on."""
        if key is None:
            return None
        if self.view.objects:
            return self.population.entry(key)
        return self.image_wall.entries[self.image_wall.keys.index(key)]

    def _previewed(self) -> Entry | None:
        return self._entry(self.wall.current_key) if self.previewing else None

    def toggle_preview(self) -> None:
        if self.previewing:
            self.preview_box.hide()
            self.reader.want_sharp(None)
        elif self.wall.current >= 0:
            self.preview_box.show()
            self.preview_box.raise_()
            self._show_preview()
        self.wall.setFocus()

    def _current_changed(self) -> None:
        key = self.wall.current_key
        if self.view.objects:
            if key is not None:
                position = int(self.population.position[key])
                self.view.object = (self.population.entry(key).id, position)
        elif key is not None:
            self.view.image = key
        if self.previewing:
            if key is None:
                self.toggle_preview()
            else:
                self._show_preview()
        self._show_facts()

    def _show_preview(self) -> None:
        entry = self._previewed()
        assert entry is not None
        i = self.wall.current_key
        box = self.population.box(i) if self.view.objects else None
        self._sharp = ""
        self.preview.reset(box)
        self.preview.show_thumb(self.reader.get(entry.id))
        self.details.setText(self._describe(entry))
        self.reader.want_sharp(entry.row)

    def _sharp_ready(self, annotation_id: str, thumb: Thumb) -> None:
        entry = self._previewed()
        if entry is not None and entry.id == annotation_id:
            self._sharp = annotation_id
            self.preview.show_thumb(thumb)

    def _describe(self, entry: Entry) -> str:
        row, muted = entry.row, theme.palette().muted
        count = self.counts.get(entry.id)
        lines = [
            *((k, v) for k, v in row.well_metadata.items() if WELL + k in self.facets),
            ("Image", row.image_name),
            (STATE, entry.state),
            ("Objects", "" if count is None else f"{count:,}"),
            (PERSON, entry.person),
            ("Date", "" if entry.story else entry.date),
            ("History", entry.story),
            (MADE, entry.made if entry.state == DONE else ""),
            ("Model", row.segmented_with or ""),
            (PART, entry.value(PART)),
            ("Note", entry.note),
            ("Not on OMERO yet", entry.problem),
        ]
        title, remark = entry.title, self.remarks.get(entry.id, "")
        if self.view.objects:
            i = self.wall.current_key
            measured = [(m.name, self._value(m.key, i)) for m in MEASURES]
            lines = [*measured, *lines[:-1]]
            title, remark = f"Object on {title}", self._remark(i)
        table = "".join(
            f"<tr><td style='color:{muted}; padding:0 12px 8px 0'>{escape(k)}</td>"
            f"<td style='padding-bottom:8px'>{escape(v)}</td></tr>"
            for k, v in lines
            if v
        )
        place = f"{self.wall.current + 1:,} of {len(self.wall.keys):,}"
        return (
            f"<p style='margin:0 0 4px 0'><b>{escape(title)}</b></p>"
            f"<p style='margin:0 0 12px 0; color:{muted}'>{place}</p>"
            + (f"<p style='margin:0 0 12px 0'>{escape(remark)}</p>" if remark else "")
            + f"<table cellspacing='0' style='margin-top:12px'>{table}</table>"
        )

    # --- telling ----------------------------------------------------------------------

    def _value(self, key: str, i: int) -> str:
        return self.population.text(key, float(self.population.values(key)[i]))

    def _remark(self, i: int) -> str:
        """In what object ``i`` is unlike the others."""
        if self.population.column("edge")[i]:
            return "Cut off by the image edge"
        if self.population.column("pieces")[i] > 1:
            return "In several pieces"
        if not self._unlike.score[i] > 0:
            return ""
        key = self._unlike.reason[i]
        usual = self.population.text(key, float(self._unlike.usual[i]))
        what = "" if key == "area" else f" ({MEASURE[key].name.lower()})"
        return f"{others(bool(self._unlike.in_group[i]))} about {usual}{what}"

    def _show_facts(self) -> None:
        """One line about what is under the pointer, else about the current one."""
        key = self.wall.told_key
        entry = self._entry(key)
        if entry is None:
            choose = "Click an object to choose it." if self.wall.keys else ""
            self.about.setText(choose)
            self.origin.setText("")
            return
        conditions = [entry.row.well, *entry.row.well_metadata.values()]
        place = ", ".join(t for t in (entry.row.image_name, *conditions) if t)
        if self.view.objects:
            self.about.setText(
                ", ".join(
                    f"{m.name if at == 0 else m.name.lower()} {self._value(m.key, key)}"
                    for at, m in enumerate(MEASURES)
                )
            )
            told = [place, second_line(entry), self._remark(key)]
        else:
            self.about.setText(place)
            n = self.counts.get(entry.id)
            told = [
                "" if n is None else count(n, "object"),
                self.remarks.get(entry.id, ""),
                second_line(entry),
                entry.made if entry.state == DONE else "",
            ]
        self.origin.setText(". ".join(t for t in told if t))

    # --- going on ---------------------------------------------------------------------

    def _to_check(self) -> tuple[list[str], bool, dict[str, tuple[float, float]]]:
        """What the button opens: ``(ids, review, places to look at)``. Outlined images
        to check, or when none is chosen the open ones, to outline."""
        chosen = self.wall.chosen()
        if self.view.objects:
            if not chosen and (self.view.narrowed or self.view.filter.active):
                chosen = self.wall.keys
            at = self._centres(chosen)
            return list(at), True, at
        entries = [e for e in map(self._entry, chosen) if e is not None]
        done = [e.id for e in entries if e.state == DONE]
        at = {i: p for i, p in (self.view.of_objects or {}).items() if i in done}
        if done:
            return done, True, at
        return [e.id for e in entries if e.state == OPEN], False, at

    def _show_check(self) -> None:
        ids, review, _ = self._to_check()
        verb = "Check" if review or not ids else "Outline"
        what = (
            "this image"
            if len(ids) == 1
            else count(len(ids), "image")
            if ids
            else "images"
        )
        self.check.setText(f"{verb} {what}")
        self.check.setEnabled(bool(ids) and self.ts.may_write)
        self.check.setToolTip(
            ""
            if self.ts.may_write
            else "You can look at this set, but OMERO does not let you change it."
        )
        narrowed = self.view.narrowed or self.view.filter.active
        self.their_images.setVisible(
            self.view.objects
            and bool(self.wall.keys)
            and (narrowed or bool(self.wall.selected))
        )

    def check_chosen(self) -> None:
        """Open the chosen images on the annotate screen, and come back here after."""
        ids, review, at = self._to_check()
        if not ids or not self.ts.may_write:
            return
        window, ts = self.window_, self.ts
        if ts.read_only:  # it is opened again for work, so read it again after
            ref = ts.bundle_dir if ts.is_local else ts.table_id

            def back() -> None:
                window.explore_set(ref)
        else:

            def back() -> None:
                window.explore(ts)

        window.annotate(ts, review=review, ids=ids, at=at or None, back=back)

    # --- keys and window hooks ----------------------------------------------------------

    def _go_to(self, annotation_id: str) -> None:
        self.image_wall.selected.clear()
        self.image_wall.go_to(annotation_id)
        self.image_wall.setFocus()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        key, keys = event.key(), Qt.Key
        if key == keys.Key_O:
            self.view.outlines = not self.view.outlines
            self.image_wall.forget_tiles()
            self.object_wall.viewport().update()
            self.preview.update()
        elif key in (keys.Key_Plus, keys.Key_Equal, keys.Key_Minus):
            larger = key != keys.Key_Minus
            if self.previewing:
                self.preview.zoom(1.25 if larger else 0.8)
            else:
                self.wall.resize_items(1 if larger else -1)
        elif key in (keys.Key_1, keys.Key_2):
            self.show_view(objects=key == keys.Key_2)
        elif key == keys.Key_Slash:
            self.search.setFocus()
        elif key == keys.Key_F5:
            self.refresh()
        elif key == keys.Key_Escape:
            self._back_out()
        else:
            super().keyPressEvent(event)

    def _back_out(self) -> None:
        """Escape undoes the last thing: the preview, the selection, the filters."""
        wall = self.wall
        if self.previewing:
            self.toggle_preview()
        elif self.search.hasFocus():
            wall.setFocus()
        elif wall.selected:
            self._carried = set()
            wall.select(set())
        elif self.view.filter.active or (self.view.objects and self.view.narrowed):
            self.show_all()

    def theme_changed(self) -> None:
        self.skyline.update()
        self.panel.update()
        entry = self._previewed()
        if entry is not None:
            self.details.setText(self._describe(entry))

    def connection_changed(self) -> None:
        """Another user or group may not see this set, and its images are read with
        the old connection: back to the list, unless it is all on this computer."""
        if needs_omero(self.ts.config):
            self.window_.go_home()

    def close_page(self) -> None:
        self._closed = True
        self._recount.stop()
        self.reader.close()
