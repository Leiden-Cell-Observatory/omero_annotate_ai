# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The objects of the explore page: the wall of cut-outs, all at one scale, and beside it
what they measure, to drag a range over. The numbers come from :mod:`.population`.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np
from qtpy.QtCore import QPointF, QRect, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QFont, QImage, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from ..words import count
from . import parts, theme
from .explore_data import WELL, View, facet_label
from .explore_wall import INK, Wall, gray_image
from .labels import tip, wrapped
from .population import MEASURE, MEASURES, Cut, Group, Population

CUTS_BYTES = 128 * 1024 * 1024
"""Cut-outs kept in memory; the rest is read again from the cache when shown."""
SIDE = 336
MARGIN = 16  # left and right of every chart, so their axes line up


ALIKE = "Objects in one image are alike: compare images, not objects."


def small_font(widget: QWidget) -> QFont:
    font = QFont(widget.font())
    font.setPixelSize(theme.FONT_SIZE_PX - 2)
    return font


# --- Charts ---------------------------------------------------------------------------


def _bars(
    painter: QPainter,
    plot: QRectF,
    counts: np.ndarray,
    chosen: np.ndarray,
    colors: theme.Palette,
) -> None:
    """Bars of ``counts``, pink for the ``chosen`` part of each: as in the skyline of the
    images, what is left out stays in grey. A bar is at least 2 px high: a single odd
    object next to thousands is what one looks for here."""
    top = max(int(counts.max(initial=0)), 1)
    width = plot.width() / len(counts)
    for part, color in ((counts, colors.line), (chosen, colors.object)):
        for i, n in enumerate(part.tolist()):
            if n:
                height = max(2.0, plot.height() * n / top)
                bar = QRectF(
                    plot.left() + i * width, plot.bottom() - height, width - 1, height
                )
                painter.fillRect(bar, QColor(color))


def _ticks(edges: np.ndarray, log: bool) -> list[float]:
    """Two to five round values between the ends of an axis."""
    low, high = float(edges[0]), float(edges[-1])
    if log:
        decades = range(int(np.floor(np.log10(low))), int(np.ceil(np.log10(high))) + 1)
        for steps in ((1,), (1, 3), (1, 2, 5)):
            ticks = [s * 10.0**d for d in decades for s in steps]
            ticks = [t for t in ticks if low <= t <= high]
            if len(ticks) >= 3:
                return ticks
        # Less than a decade: round values as on a linear axis.
    step = 10.0 ** np.floor(np.log10((high - low) / 2))
    for factor in (5, 2, 1):
        if (high - low) / (factor * step) >= 2:
            step *= factor
            break
    first = np.ceil(low / step)
    # "+ 0.0" makes -0.0 a plain zero
    return [float(k * step) + 0.0 for k in np.arange(first, np.floor(high / step) + 1)]


class _Axis:
    """Values to pixels and back, linear or logarithmic."""

    def __init__(self, edges: np.ndarray, log: bool, left: float, width: float) -> None:
        self.edges, self.log = edges, log
        self.left, self.width = left, width

    def x(self, value: float) -> float:
        low, high = float(self.edges[0]), float(self.edges[-1])
        if self.log:
            low, high, value = np.log(low), np.log(high), np.log(max(value, 1e-9))
        return self.left + self.width * (value - low) / (high - low)

    def bin(self, x: float) -> int:
        share = (x - self.left) / self.width
        n = len(self.edges) - 1
        return min(n - 1, max(0, int(share * n)))

    def draw(self, painter: QPainter, y: float, colors: theme.Palette) -> None:
        painter.setPen(QPen(QColor(colors.line), 1))
        painter.drawLine(QPointF(self.left, y), QPointF(self.left + self.width, y))
        painter.setPen(QColor(colors.muted))
        metrics = painter.fontMetrics()
        free = self.left - 8.0  # labels never overlap
        for value in _ticks(self.edges, self.log):
            text = f"{value:,.10g}"
            width = metrics.horizontalAdvance(text)
            left = min(
                max(self.x(value) - width / 2, self.left),
                self.left + self.width - width,
            )
            if left >= free + 8:
                painter.drawText(QPointF(left, y + metrics.ascent() + 3), text)
                free = left + width


class Histogram(QWidget):
    """The distribution of one measure; dragging over it chooses a range.

    With the keyboard: Left and Right move the lower end, with Shift the upper end,
    Delete removes the range.
    """

    brushed = Signal(object)  # (low, high) or None
    activated = Signal()

    def __init__(self, key: str) -> None:
        super().__init__()
        self.key = key
        self.active = False
        self.population = Population()
        self.counts = self.chosen = np.zeros(1, int)
        self.edges = self.population.edges(key)
        self.span: tuple[int, int] | None = None  # first and last bin
        self.headline = ""
        self._from: int | None = None
        self.setFixedHeight(theme.scaled(82))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setAccessibleName(MEASURE[key].name)
        self.setAccessibleDescription(MEASURE[key].explanation)

    def set_data(
        self,
        population: Population,
        among: np.ndarray,
        chosen: np.ndarray,
        limits: tuple[float, float] | None,
    ) -> None:
        self.population = population
        self.edges = population.edges(self.key)
        values = population.values(self.key)
        self.counts = np.histogram(values[among], self.edges)[0]
        self.chosen = np.histogram(values[chosen], self.edges)[0]
        self.span = None
        if limits is not None:
            low = int(np.argmin(np.abs(self.edges - limits[0])))
            high = int(np.argmin(np.abs(self.edges - limits[1])))
            self.span = (min(low, len(self.counts) - 1), max(low, high - 1))
            self.headline = " to ".join(population.text(self.key, x) for x in limits)
        elif chosen.any():
            median = float(np.nanmedian(values[chosen]))
            self.headline = f"median {population.text(self.key, median)}"
        else:
            self.headline = ""
        self.update()

    def _plot(self) -> QRectF:
        top, below = theme.scaled(26), theme.scaled(18)
        width = self.width() - 2 * MARGIN
        return QRectF(MARGIN, top, width, self.height() - top - below)

    def _axis(self) -> _Axis:
        plot = self._plot()
        return _Axis(self.edges, MEASURE[self.key].log, plot.left(), plot.width())

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        colors = theme.palette()
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(colors.panel))
            plot = self._plot()
            if self.span is not None:
                width = plot.width() / len(self.counts)
                left = plot.left() + self.span[0] * width
                right = plot.left() + (self.span[1] + 1) * width
                painter.fillRect(
                    QRectF(left, plot.top(), right - left, plot.height()),
                    QColor(colors.hover),
                )
                painter.setPen(QPen(QColor(colors.muted), 1))
                for x in (left, right):
                    painter.drawLine(QPointF(x, plot.top()), QPointF(x, plot.bottom()))
            _bars(painter, plot, self.counts, self.chosen, colors)
            painter.setPen(QColor(colors.ink))
            if self.active:
                painter.fillRect(
                    QRectF(0, 6, 3, self.height() - 10), QColor(colors.ink)
                )
            name = MEASURE[self.key].name
            beside = MEASURE[self.key].brief or self.population.unit_of(self.key)
            line = theme.scaled(18)
            painter.drawText(QPointF(MARGIN, line), name)
            at = MARGIN + painter.fontMetrics().horizontalAdvance(name) + 6
            painter.setFont(small_font(self))
            painter.setPen(QColor(colors.muted))
            metrics = painter.fontMetrics()
            wide = metrics.horizontalAdvance(self.headline)
            painter.drawText(QPointF(self.width() - MARGIN - wide, line), self.headline)
            if len(self.population):
                room = self.width() - MARGIN - wide - 8 - at
                beside = metrics.elidedText(
                    beside, Qt.TextElideMode.ElideRight, int(room)
                )
                painter.drawText(QPointF(at, line), beside)
            if len(self.population):
                self._axis().draw(painter, plot.bottom() + 1, colors)
            if self.hasFocus():
                painter.setPen(QPen(QColor(colors.focus), 2))
                painter.drawRoundedRect(
                    QRectF(self.rect()).adjusted(3, 2, -3, -1), 6, 6
                )

    def _brush(self, first: int, last: int) -> None:
        self.span = (min(first, last), max(first, last))
        self.brushed.emit(
            (float(self.edges[self.span[0]]), float(self.edges[self.span[1] + 1]))
        )

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        self.activated.emit()
        self._from = self._axis().bin(event.position().x())

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        at = self._axis().bin(event.position().x())
        if self._from is not None and (at != self._from or self.span is not None):
            self._brush(self._from, at)
        text = self.population.text
        QToolTip.showText(
            event.globalPosition().toPoint(),
            f"{text(self.key, self.edges[at])} to {text(self.key, self.edges[at + 1])}:"
            f" {count(int(self.counts[at]), 'object')}\n{MEASURE[self.key].explanation}",
            self,
        )

    def mouseReleaseEvent(self, event: Any) -> None:  # noqa: N802
        started, self._from = self._from, None
        if started == self._axis().bin(event.position().x()) and self.span is not None:
            self.brushed.emit(None)  # a click takes the range away

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802
        step = {Qt.Key.Key_Left: -1, Qt.Key.Key_Right: 1}.get(event.key(), 0)
        last_bin = len(self.counts) - 1
        if step:
            first, last = self.span or (0, last_bin)
            if event.modifiers() & Qt.KeyboardModifier.ShiftModifier:
                last = min(last_bin, max(first, last + step))
            else:
                first = max(0, min(last, first + step))
            self._brush(first, last)
        elif event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.brushed.emit(None)
        else:
            super().keyPressEvent(event)

    def focusInEvent(self, event: Any) -> None:  # noqa: N802
        self.activated.emit()
        super().focusInEvent(event)


class GroupChart(QWidget):
    """One measure per group: a row each, on the axis of the histograms.

    Clicking a row (or Up, Down and Space) puts that group in the filter of the page, or
    takes it out again.
    """

    picked = Signal(str)

    def __init__(self) -> None:
        super().__init__()
        self.row = theme.scaled(46)
        """Height of a group."""
        self.key = "area"
        self.population = Population()
        self.groups: list[Group] = []
        self.chosen = np.zeros(0, bool)
        self.picks: set[str] = set()
        self.current = 0
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setAccessibleName("The same measure per group")
        self.setMouseTracking(True)

    def set_data(
        self,
        population: Population,
        key: str,
        groups: list[Group],
        chosen: np.ndarray,
        picks: set[str],
    ) -> None:
        self.population, self.key, self.groups = population, key, groups
        self.chosen, self.picks = chosen, picks
        self.current = min(self.current, max(0, len(groups) - 1))
        self.setFixedHeight(self.row * len(groups) + theme.scaled(20))
        self.update()

    def paintEvent(self, event: Any) -> None:  # noqa: N802
        colors = theme.palette()
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(colors.panel))
            if not self.groups:
                return
            edges = self.population.edges(self.key)
            values = self.population.values(self.key)
            axis = _Axis(
                edges, MEASURE[self.key].log, MARGIN, self.width() - 2 * MARGIN
            )
            small, line = small_font(self), theme.scaled(14)
            for i, group in enumerate(self.groups):
                top = i * self.row
                if group.name in self.picks:
                    painter.fillRect(
                        QRectF(8, top, self.width() - 16, self.row - 2),
                        QColor(colors.hover),
                    )
                here = values[group.members]
                median = float(np.nanmedian(here))
                painter.setFont(small)
                metrics = painter.fontMetrics()
                number = self.population.text(self.key, median)
                facts = f"median {number}, {count(group.images, 'image')}"
                wide = metrics.horizontalAdvance(facts)
                painter.setPen(QColor(colors.muted))
                painter.drawText(
                    QPointF(self.width() - MARGIN - wide, top + line), facts
                )
                painter.setPen(QColor(colors.ink))
                painter.drawText(
                    QPointF(MARGIN, top + line),
                    metrics.elidedText(
                        group.name,
                        Qt.TextElideMode.ElideRight,
                        int(self.width() - 2 * MARGIN - wide - 8),
                    ),
                )
                plot = QRectF(
                    axis.left, top + line + 5, axis.width, self.row - line - 10
                )
                _bars(
                    painter,
                    plot,
                    np.histogram(here, edges)[0],
                    np.histogram(values[group.members & self.chosen], edges)[0],
                    colors,
                )
                x = axis.x(median)
                middle = QRectF(x - 1, plot.top() - 2, 2, plot.height() + 5)
                painter.fillRect(middle.adjusted(-2, 0, 2, 0), QColor(colors.panel))
                painter.fillRect(middle, QColor(colors.ink))
                if self.hasFocus() and i == self.current:
                    painter.setPen(QPen(QColor(colors.focus), 2))
                    painter.drawRoundedRect(
                        QRectF(7, top + 1, self.width() - 14, self.row - 3), 6, 6
                    )
            painter.setFont(small)
            axis.draw(painter, self.row * len(self.groups) + 1, colors)

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        row = int(event.position().y() // self.row)
        if row < len(self.groups):
            group = self.groups[row]
            n = count(int(group.members.sum()), "object")
            QToolTip.showText(
                event.globalPosition().toPoint(),
                tip(
                    f"{group.name}: {n} in {count(group.images, 'image')}.\n"
                    f"{ALIKE}\nEach row is scaled to its own highest bar."
                ),
                self,
            )

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        row = int(event.position().y() // self.row)
        if row < len(self.groups):
            self.current = row
            self.picked.emit(self.groups[row].name)

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802
        step = {Qt.Key.Key_Up: -1, Qt.Key.Key_Down: 1}.get(event.key(), 0)
        if step and self.groups:
            self.current = min(len(self.groups) - 1, max(0, self.current + step))
            self.update()
        elif event.key() in (Qt.Key.Key_Space, Qt.Key.Key_Return) and self.groups:
            self.picked.emit(self.groups[self.current].name)
        else:
            super().keyPressEvent(event)


# --- The wall -------------------------------------------------------------------------


class _Picture:
    """A cut-out ready to paint (made when it is first shown)."""

    def __init__(self, cut: Cut) -> None:
        self.image: QImage = gray_image(cut.pixels)
        self.outline = QPainterPath()
        for contour in cut.contours:
            points = (contour + 0.5).tolist()  # through the middle of the pixels
            if len(points) == 1:
                self.outline.addEllipse(QPointF(*points[0]), 0.7, 0.7)
                continue
            self.outline.moveTo(*points[0])
            for x, y in points[1:]:
                self.outline.lineTo(x, y)
            self.outline.closeSubpath()


class ObjectWall(Wall):
    """All chosen objects at one scale, in rows. Its keys are their numbers in the
    population."""

    wanted = Signal(object)  # units (entries of the population) whose cut-outs lack
    LARGEST = 300  # px; larger objects are shown reduced, and say so
    HEAD = Wall.GAP

    def __init__(self, view: View) -> None:
        super().__init__(view, "Objects")
        self.population = Population()
        self.order = np.zeros(0, int)
        self.caption: Callable[[int], str] = lambda _: ""
        self.below = theme.scaled(20)
        """Room for the caption."""
        self.cuts: OrderedDict[str, list[Cut | _Picture]] = OrderedDict()
        """Per image (by its ID)."""
        self._sizes: dict[str, int] = {}  # of the cut-outs, in bytes
        self.visible_units: list[int] = []
        self._rects: list[tuple[int, int, int, int]] = []  # x, y, w, h of the cells
        self._row_tops: list[int] = []
        self._row_starts: list[int] = []

    @property
    def scale(self) -> float:
        """Screen pixels per micrometre (or image pixel)."""
        return self.view.scale or 1.0

    # --- contents -----------------------------------------------------------------------

    def set_objects(
        self, population: Population, order: np.ndarray, current: int | None = None
    ) -> None:
        """Show these objects. The current one if it is on screen, else the first one in
        view once scrolled, keeps its height on the screen."""
        bar, seen = self.verticalScrollBar(), self.on_screen()
        anchor, offset = None, 0
        if bar.value() > 0 and seen:
            at = self.current if self.current in seen else seen.start
            anchor, offset = self.keys[at], self._rects[at][1] - bar.value()
        self.population, self.order = population, order
        self.show_keys(order.tolist(), current)
        if anchor in self.keys:
            bar.setValue(self._rects[self.keys.index(anchor)][1] - offset)
        self._told()

    def resize_items(self, step: int) -> None:
        self.view.scale = min(40.0, max(0.02, self.scale * 1.25**step))
        self.set_objects(self.population, self.order, self.current_key)

    # --- where they are -----------------------------------------------------------------

    def arrange(self) -> int:
        """Fill rows from left to right; a row is as high as its largest object."""
        order, population = self.order, self.population
        size = population.pixel_size[order] * self.scale
        wide = population.column("cut_w")[order] * size
        high = population.column("cut_h")[order] * size
        room = max(self.viewport().width() - 2 * self.GAP, 80)
        largest = min(self.LARGEST, room)
        self._reduced = np.minimum(1.0, largest / np.maximum(wide, high).clip(1e-6))
        widths = np.maximum(wide * self._reduced, 1).astype(int).tolist()
        heights = np.maximum(high * self._reduced, 1).astype(int).tolist()
        self._rects, self._row_tops, self._row_starts = [], [], []
        x, y, row_height, row_start = self.GAP, self.GAP, 0, 0
        cells: list[tuple[int, int, int, int]] = self._rects
        for i, (w, h) in enumerate(zip(widths, heights, strict=True)):
            cell = max(w, 86)  # room for the caption
            if x + cell > self.GAP + room and i > row_start:
                self._end_row(row_start, y, row_height)
                y += row_height + self.below + self.GAP
                x, row_height, row_start = self.GAP, 0, i
            cells.append((x, h, cell, 0))
            x += cell + self.GAP
            row_height = max(row_height, h)
        if cells:
            self._end_row(row_start, y, row_height)
            y += row_height + self.below + self.GAP
        self._widths, self._heights = widths, heights
        return y

    def _end_row(self, start: int, top: int, height: int) -> None:
        self._row_tops.append(top)
        self._row_starts.append(start)
        for i in range(start, len(self._rects)):
            x, _, cell, _ = self._rects[i]
            self._rects[i] = (x, top, cell, height)

    def rect(self, index: int) -> QRect:
        x, top, cell, height = self._rects[index]
        return QRect(x, top, cell, height + self.below)

    def visible(self, top: int, bottom: int) -> range:
        if not self._row_tops:
            return range(0)
        first = max(0, bisect.bisect_right(self._row_tops, top) - 1)
        after = bisect.bisect_right(self._row_tops, bottom)
        starts = [*self._row_starts, len(self._rects)]
        return range(starts[first], starts[max(after, first + 1)])

    def step(self, index: int, rows: int) -> int:
        last = len(self._row_starts) - 1
        row = bisect.bisect_right(self._row_starts, index) - 1
        to = min(max(row + rows, 0), last)
        if to == row:
            return index
        ends = [*self._row_starts[1:], len(self._rects)]
        middle = self._rects[index][0] + self._rects[index][2] / 2
        return min(
            range(self._row_starts[to], ends[to]),
            key=lambda i: abs(self._rects[i][0] + self._rects[i][2] / 2 - middle),
        )

    def describe(self, index: int) -> str:
        key = self.keys[index]
        return f"{self.caption(key)}, {self.population.entry(key).title}"

    # --- cut-outs -----------------------------------------------------------------------

    def add_cuts(self, annotation_id: str, cuts: list[Cut]) -> None:
        """Cut-outs read for :attr:`wanted`; the longest unseen ones make room."""
        self.forget_cuts([annotation_id])
        self.cuts[annotation_id] = list(cuts)
        self._sizes[annotation_id] = sum(c.pixels.nbytes for c in cuts)
        entries = self.population.entries
        keep = {entries[unit].id for unit in self.visible_units}
        for key in [k for k in self.cuts if k not in keep]:
            if sum(self._sizes.values()) <= CUTS_BYTES:
                break
            self.forget_cuts([key])
        self.viewport().update()

    def forget_cuts(self, annotation_ids: list[str]) -> None:
        """Those of images that changed."""
        for key in annotation_ids:
            self.cuts.pop(key, None)
            self._sizes.pop(key, None)

    # --- painting -----------------------------------------------------------------------

    def paint(self, painter: QPainter, shown: range, top: int) -> None:
        painter.setFont(small_font(self))
        metrics = painter.fontMetrics()
        population = self.population
        missing: dict[int, None] = {}
        seen: dict[int, None] = {}
        pen = QPen(QColor(INK.object), 1.6)
        pen.setCosmetic(True)
        for i in shown:
            x, y, cell, row = self._rects[i]
            index = self.keys[i]
            unit = int(population.unit[index])
            seen[unit] = None
            w, h = self._widths[i], self._heights[i]
            spot = QRectF(x + (cell - w) / 2, y + (row - h) / 2, w, h)
            picture = self._picture(unit, int(population.position[index]))
            if picture is None:
                if population.entries[unit].id not in self.cuts:  # else: unreadable
                    missing[unit] = None
                painter.fillRect(spot, QColor(INK.panel))
            else:
                painter.drawImage(spot, picture.image)
                if self.view.outlines:
                    painter.save()
                    painter.setClipRect(spot)
                    painter.translate(spot.topLeft())
                    factor = w / float(population.column("cut_w")[index])
                    painter.scale(factor, factor)
                    painter.setPen(pen)
                    painter.drawPath(picture.outline)
                    painter.restore()
            self.paint_marks(painter, i, spot)
            text = self.caption(index)
            if self._reduced[i] < 1:
                text += f", shown at {100 * self._reduced[i]:.0f}%"
            text = metrics.elidedText(text, Qt.TextElideMode.ElideRight, cell + 8)
            strong = index in self.selected or i == self.current
            painter.setPen(QColor(INK.ink if strong else INK.muted))
            painter.drawText(
                QRectF(x - 4, y + row + 5, cell + 8, self.below - 4),
                Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop,
                text,
            )
        painter.translate(0, top)
        self._scale_bar(painter)
        self.visible_units = list(seen)
        if missing:
            self.wanted.emit(list(missing))

    def _picture(self, unit: int, position: int) -> _Picture | None:
        key = self.population.entries[unit].id
        items = self.cuts.get(key)
        if items is None or position >= len(items):
            return None
        self.cuts.move_to_end(key)
        item = items[position]
        if isinstance(item, Cut):
            picture = items[position] = _Picture(item)
            return picture
        return item

    def _scale_bar(self, painter: QPainter) -> None:
        target = 90 / self.scale
        length = 10 ** np.floor(np.log10(target))
        length *= max(f for f in (1, 2, 5) if f * length <= target)
        unit = "\u00b5m" if self.population.in_micrometres else "pixels"
        text = f"{length:g} {unit}"
        wide = painter.fontMetrics().horizontalAdvance(text)
        right = self.viewport().width() - 14
        bottom = self.viewport().height() - 12
        bar = length * self.scale
        box = QRectF(right - max(wide, bar) - 10, bottom - 28, max(wide, bar) + 18, 34)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(theme.STAGE))
        painter.drawRect(box)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QColor(INK.ink))
        painter.drawText(QPointF(right - (bar + wide) / 2, bottom - 10), text)
        painter.fillRect(QRectF(right - bar, bottom - 3, bar, 3), QColor(INK.ink))


# --- Beside the wall ------------------------------------------------------------------


class ObjectsPanel(QFrame):
    """What the objects measure: a histogram per measure, and one measure per group."""

    brushed = Signal(str, object)  # a measure and (low, high) or None
    activated = Signal(str)  # a measure
    picked = Signal(str)  # a group
    fair = Signal()  # only the conditions everybody outlined

    def __init__(self, kind: QWidget) -> None:
        super().__init__()
        self.setProperty("role", "panel")
        self.setFixedWidth(theme.scaled(SIDE))
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 6, 0, 0)
        column.setSpacing(0)
        top = QHBoxLayout()
        top.setContentsMargins(MARGIN - 12, 0, MARGIN, 0)  # its text lines up
        top.addWidget(kind)
        top.addStretch(1)
        column.addLayout(top)
        # All below the kind of objects scrolls: five charts and the groups are more
        # than fits in a low window.
        holder = QFrame()
        holder.setProperty("role", "panel")
        column.addWidget(parts.scrolling(holder, sideways=False), 1)
        column = QVBoxLayout(holder)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(0)
        self.histograms = {m.key: Histogram(m.key) for m in MEASURES}
        for key, histogram in self.histograms.items():
            histogram.brushed.connect(lambda r, k=key: self.brushed.emit(k, r))
            histogram.activated.connect(lambda k=key: self.activated.emit(k))
            column.addWidget(histogram)
        self.compared = wrapped(role="strong")
        self.compared.setContentsMargins(MARGIN, 10, MARGIN, 2)
        self.alike = wrapped(ALIKE, "muted")
        self.alike.setFont(small_font(self))
        self.alike.setContentsMargins(MARGIN, 0, MARGIN, 6)
        self.fairness = wrapped(role="muted")
        self.fairness.setFont(small_font(self))
        self.fairness.setContentsMargins(MARGIN, 0, MARGIN, 4)
        self.only_shared = parts.link("", self.fair.emit)
        line = QHBoxLayout()
        line.setContentsMargins(MARGIN - 6, 0, MARGIN, 6)
        line.addWidget(self.only_shared)
        line.addStretch(1)
        column.addWidget(self.compared)
        column.addWidget(self.alike)
        column.addWidget(self.fairness)
        column.addLayout(line)
        self.chart = GroupChart()
        self.chart.picked.connect(self.picked)
        column.addWidget(self.chart)
        column.addStretch(1)

    def show_data(
        self,
        population: Population,
        view: View,
        every: np.ndarray,
        among: np.ndarray,
        here: np.ndarray,
    ) -> None:
        """``every`` object of the kind shown, those the filter would keep in any group
        (``among``), and those on the wall (``here``)."""
        for key, histogram in self.histograms.items():
            histogram.active = key == view.measure
            histogram.set_data(population, every, here, view.ranges.get(key))
        by = view.group_by or ""
        name = MEASURE[view.measure].name
        # The plate's own word as it is written there. And what to look at, not
        # "area per drug", which reads as if a difference had been found.
        label = facet_label(by)
        label = label if by.startswith(WELL) else label.lower()
        self.compared.setText(
            f"A first look at {name.lower()}, by {label}" if by else ""
        )
        for widget in (self.compared, self.alike):
            widget.setVisible(bool(by))
        groups = population.groups(by, among) if by else []
        picks = view.filter.chosen.get(by, set())
        self.chart.set_data(population, view.measure, groups, here, picks)

    def show_fairness(self, text: str, shared: int) -> None:
        """Whether the groups can be compared; ``shared``: how many conditions
        everybody outlined, when it helps to show only those."""
        self.fairness.setText(text)
        self.fairness.setVisible(bool(text))
        what = "condition" if shared == 1 else f"{shared} conditions"
        self.only_shared.setText(f"Show only the {what} all of them outlined")
        self.only_shared.setVisible(shared > 0)
