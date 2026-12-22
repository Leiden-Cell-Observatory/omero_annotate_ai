# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Which images a new set will hold, before it is made.

The set is planned here exactly as ``TrainingSet.create`` does it: the same images, the
same :func:`~omero_annotate_ai.planning.plan_usable_split`, and the seed goes into the
config. So the plate map and the conditions on screen are the set, not an impression.

Images of one well look alike. A model tested on a well it learned from looks better
than it is. Planning avoids that where it can; where some conditions have too few wells,
the draw that shares the fewest is kept.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Sequence
from dataclasses import dataclass
from typing import Any

from qtpy.QtCore import QEvent, QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QFontMetrics, QPainter, QPen
from qtpy.QtWidgets import QToolTip, QWidget

from ..planning import ImageInfo, SplitPlan, SplitSpec, plan_usable_split
from ..words import count
from . import theme

DRAWS = 40
SEEDS = 2**31
"""Seeds picked for the user are below this; larger ones may be typed."""
WELL = "well"
"""``split.stratify_by`` value that spreads images over the wells themselves."""
_WELL_NAME = re.compile(r"([A-Z]+)(\d+)")


@dataclass(frozen=True)
class Pick:
    """The images of a set to be, and the seed that picks them."""

    seed: int
    plan: SplitPlan
    shared: int
    """Test images from a well that is also learned from."""


@dataclass
class Tally:
    """Images picked from one well or one condition."""

    learn: int = 0
    test: int = 0

    def add(self, category: str | None) -> None:
        if category == "training":
            self.learn += 1
        elif category is not None:
            self.test += 1

    def words(self) -> str:
        parts = [
            f"{count(n, 'image')} to {what}"
            for n, what in ((self.learn, "learn from"), (self.test, "set aside"))
            if n
        ]
        return " and ".join(parts) or "not used"


def pick_images(
    images: Sequence[ImageInfo],
    spec: SplitSpec,
    seed: int,
    draws: int = DRAWS,
    unusable: Collection[str] = (),
) -> Pick:
    """The draw that shares the fewest wells between learning and testing, of the
    seeds from ``seed`` on. ``unusable``: the URIs of images the set would leave out.

    Raises:
        SelectionError: There are fewer images than asked for.
    """
    best: Pick | None = None
    for draw in range(seed, seed + draws):
        plan = plan_usable_split(
            images, spec, draw, lambda uris: [uri for uri in uris if uri in unusable]
        )
        learned = {
            (image.plate, image.well)
            for image in images
            if image.well and plan.assignment.get(image.uri) == "training"
        }
        shared = sum(
            (image.plate, image.well) in learned
            for image in images
            if plan.assignment.get(image.uri) in ("validation", "test")
        )
        if best is None or shared < best.shared:
            best = Pick(draw, plan, shared)
        if best.shared == 0:
            break
    assert best is not None  # draws >= 1
    return best


def condition_of(image: ImageInfo, keys: Sequence[str]) -> str:
    """The image's values of the well keys, in words."""
    values = image.well_metadata
    return ", ".join(values.get(key) or f"no {key}" for key in keys)


def one_of_each(
    images: Sequence[ImageInfo], pick: Pick, keys: Sequence[str]
) -> list[ImageInfo]:
    """The picked images, ordered to see every condition before one comes again."""
    seen: Counter[str] = Counter()
    turns: list[tuple[int, ImageInfo]] = []
    for image in images:
        if image.uri in pick.plan.assignment:
            condition = condition_of(image, keys)
            turns.append((seen[condition], image))
            seen[condition] += 1
    return [image for _, image in sorted(turns, key=lambda item: item[0])]


def per_condition(
    images: Sequence[ImageInfo], pick: Pick, keys: Sequence[str]
) -> dict[str, Tally]:
    """What is picked from every condition there is, in alphabetical order. Nothing
    when the images are spread over wells or not at all."""
    if not keys or WELL in keys:
        return {}
    tallies: dict[str, Tally] = {}
    for image in images:
        tally = tallies.setdefault(condition_of(image, keys), Tally())
        tally.add(pick.plan.assignment.get(image.uri))
    return dict(sorted(tallies.items(), key=lambda item: item[0].lower()))


def _some(names: Sequence[str]) -> str:
    """Up to three names, and how many more there are."""
    if len(names) > 3:
        return f"{', '.join(names[:3])} and {len(names) - 3} more"
    return " and ".join([", ".join(names[:-1]), names[-1]] if names[1:] else names)


def remarks(
    images: Sequence[ImageInfo],
    pick: Pick,
    conditions: dict[str, Tally],
    keys: Sequence[str] = (),
) -> list[str]:
    """What the user should know about the pick, spread over ``keys``, in sentences."""
    said: list[str] = []
    counted = Tally()
    for category in pick.plan.assignment.values():
        counted.add(category)
    if missed := [name for name, tally in conditions.items() if not tally.learn]:
        said.append(f"Too few images to learn from {_some(missed)}.")
    if counted.test and (
        missed := [name for name, tally in conditions.items() if not tally.test]
    ):
        said.append(f"Too few images to test on {_some(missed)}.")
    wells = {(image.plate, image.well) for image in images if image.well}
    if pick.shared:
        verb = "comes" if pick.shared == 1 else "come"
        why = (
            "Spreading over the wells puts a well on both sides."
            if WELL in keys
            else "There are too few wells to keep the two apart."
        )
        which = f"{pick.shared} of the {counted.test} test images"
        said.append(
            f"{'The test image' if counted.test == 1 else which} {verb} from a well "
            "that is also learned from, so the test will look better than it is. "
            f"{why}"
        )
    elif counted.test and wells and len(wells) < len(images):
        said.append("No well is used both to learn from and to test.")
    return said


def _position(well: str) -> tuple[int, int] | None:
    """Row and column of a well name, from 0: ``B3`` is ``(1, 2)``."""
    match = _WELL_NAME.fullmatch(well)
    if match is None:
        return None
    row = 0
    for letter in match.group(1):
        row = row * 26 + ord(letter) - ord("A") + 1
    return row - 1, int(match.group(2)) - 1


@dataclass(frozen=True)
class _Dot:
    center: QPointF
    radius: float
    tally: Tally
    words: str


class PickView(QWidget):
    """The plates with the picked wells, and a dot per image for every condition."""

    MAP_WIDTH = 216

    def __init__(self) -> None:
        super().__init__()
        self.legend, self.row = theme.scaled(24), theme.scaled(19)
        self.setFixedHeight(theme.scaled(154))
        self.setMouseTracking(True)
        self._wells: dict[tuple[str, str], tuple[str, Tally]] = {}
        self._conditions: dict[str, Tally] = {}

    def show_pick(
        self,
        images: Sequence[ImageInfo],
        pick: Pick,
        keys: Sequence[str],
        conditions: dict[str, Tally],
    ) -> None:
        self._wells = {}
        shown = [key for key in keys if key != WELL]
        for image in images:
            if image.well:
                words = ", ".join(
                    filter(None, (image.well, condition_of(image, shown)))
                )
                _, tally = self._wells.setdefault(
                    (image.plate, image.well), (words, Tally())
                )
                tally.add(pick.plan.assignment.get(image.uri))
        self._conditions = conditions
        self.setAccessibleName(
            "; ".join(f"{name}: {t.words()}" for name, t in conditions.items())
        )
        self.update()

    def dots(self) -> list[_Dot]:
        """One dot per well, the plates side by side."""
        plates = sorted({plate for plate, _ in self._wells})
        spots = {
            key: spot for key in self._wells if (spot := _position(key[1])) is not None
        }
        if not spots:
            return []
        rows = 1 + max(row for row, _ in spots.values())
        columns = 1 + max(column for _, column in spots.values())
        width = self.MAP_WIDTH if self._conditions else self.width()
        height = self.height() - self.legend
        # As many plates next to each other as leaves the wells largest; a plate
        # takes one well more than it has, as the space around it.
        across, pitch = max(
            (
                (
                    n,
                    min(
                        width / (n * (columns + 1)),
                        height / (-(-len(plates) // n) * (rows + 1)),
                    ),
                )
                for n in range(1, len(plates) + 1)
            ),
            key=lambda item: item[1],
        )
        pitch = min(pitch, 18.0)
        found = []
        for key, (row, column) in spots.items():
            down, right = divmod(plates.index(key[0]), across)
            words, tally = self._wells[key]
            found.append(
                _Dot(
                    QPointF(
                        (right * (columns + 1) + column + 0.5) * pitch,
                        (down * (rows + 1) + row + 0.5) * pitch,
                    ),
                    pitch * 0.36,
                    tally,
                    f"{words}: {tally.words()}",
                )
            )
        return found

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt's name
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            colours = theme.palette()
            for dot in self.dots():
                if dot.tally.learn or dot.tally.test:
                    self._mark(painter, dot.center, dot.radius, dot.tally)
                else:
                    painter.setPen(Qt.PenStyle.NoPen)
                    painter.setBrush(QColor(colours.line))
                    painter.drawEllipse(dot.center, dot.radius * 0.6, dot.radius * 0.6)
            self._paint_conditions(painter)
            base = self.height() - 8.0
            x = 5.0
            marks = [(Tally(1, 0), "to learn from"), (Tally(0, 1), "set aside")]
            if any(tally.learn and tally.test for _, tally in self._wells.values()):
                marks.append((Tally(1, 1), "both"))
            for tally, words in marks:
                self._mark(painter, QPointF(x, base), 4.5, tally)
                painter.setPen(QColor(colours.muted))
                painter.drawText(QPointF(x + 10, base + 5), words)
                x += 10 + painter.fontMetrics().horizontalAdvance(words) + 20

    def _paint_conditions(self, painter: QPainter) -> None:
        """A line per condition: its name, then a dot for every image."""
        if not self._conditions:
            return
        colours, metrics = theme.palette(), painter.fontMetrics()
        left = self.MAP_WIDTH + 20.0 if self._wells else 0.0
        names = list(self._conditions)
        fit = (self.height() - self.legend) // self.row
        shown = names if len(names) <= fit else names[: fit - 1]
        most = max(t.learn + t.test for t in self._conditions.values())
        name_width = min(
            max(metrics.horizontalAdvance(name) for name in shown) + 10.0,
            (self.width() - left) * 0.5,
        )
        step = min(11.0, (self.width() - left - name_width) / max(most, 1))
        for i, name in enumerate(shown):
            middle = (i + 0.5) * self.row
            painter.setPen(QColor(colours.ink))
            self._text(painter, metrics, left, middle, name_width - 8, name)
            tally = self._conditions[name]
            for j in range(tally.learn + tally.test):
                center = QPointF(left + name_width + (j + 0.5) * step, middle)
                one = Tally(1, 0) if j < tally.learn else Tally(0, 1)
                self._mark(painter, center, min(4.0, step * 0.4), one)
        if len(shown) < len(names):
            painter.setPen(QColor(colours.muted))
            text = f"and {len(names) - len(shown)} more"
            middle = (len(shown) + 0.5) * self.row
            self._text(painter, metrics, left, middle, self.width() - left, text)

    @staticmethod
    def _text(
        painter: QPainter,
        metrics: QFontMetrics,
        left: float,
        middle: float,
        width: float,
        text: str,
    ) -> None:
        painter.drawText(
            QRectF(left, middle - 10, width, 20),
            int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
            metrics.elidedText(text, Qt.TextElideMode.ElideRight, int(width)),
        )

    @staticmethod
    def _mark(painter: QPainter, center: QPointF, radius: float, tally: Tally) -> None:
        """Filled: learned from. A ring: tested on. A ring around a dot: both."""
        ink = QColor(theme.palette().ink)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ink)
        if tally.learn:
            inner = radius * 0.5 if tally.test else radius
            painter.drawEllipse(center, inner, inner)
        if tally.test:
            line = max(1.2, radius * 0.3)
            painter.setPen(QPen(ink, line))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawEllipse(center, radius - line / 2, radius - line / 2)

    def event(self, event: Any) -> bool:
        if event.type() == QEvent.Type.ToolTip:
            at = QPointF(event.pos())
            for dot in self.dots():
                off = dot.center - at
                if max(abs(off.x()), abs(off.y())) <= dot.radius * 1.4:
                    QToolTip.showText(event.globalPos(), dot.words, self)
                    return True
            QToolTip.hideText()
            return True
        return super().event(event)
