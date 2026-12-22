# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The images of the explore page: the wall of thumbnails, the skyline above it (one bar
per image, as high as its number of objects) and the larger preview.
"""

from __future__ import annotations

import bisect
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from qtpy.QtCore import QPointF, QRect, QRectF, Qt, Signal
from qtpy.QtGui import (
    QColor,
    QFont,
    QFontMetrics,
    QImage,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from qtpy.QtWidgets import QToolTip, QWidget

from ..words import count
from . import theme
from .explore_cache import Thumb
from .explore_data import DONE, NOW, OPEN, OUT, Entry, Group, View, tally
from .explore_wall import INK, Wall, gray_image
from .labels import tip

MARGIN, GAP, HEAD, CAPTION = 16, 10, 42, 42
HEAD_TEXT = 36  # the rest of a heading's height is room for the ring of a tile
SIZES = (120, 150, 190, 240, 300, 380)
KEEP_TILES = 300
"""Drawn tiles kept as pixmaps, so scrolling only copies them."""


def draw_outlines(
    painter: QPainter, thumb: Thumb, target: QRectF, width: float
) -> None:
    """The outlines of ``thumb`` over its image drawn in ``target``."""
    if len(thumb.starts) < 2:
        return
    scale = target.width() / thumb.shape[1]
    points = thumb.points * scale + (target.x(), target.y())
    pink = QColor(theme.DARK.object)
    painter.setPen(QPen(pink, width))
    pink.setAlphaF(0.16)
    painter.setBrush(pink)
    for start, end in zip(thumb.starts[:-1], thumb.starts[1:], strict=True):
        painter.drawPolygon(QPolygonF([QPointF(x, y) for x, y in points[start:end]]))


def fit(shape: tuple[int, int], box: QRectF) -> QRectF:
    """Where an image of ``shape`` goes in ``box``: as large as fits, centred."""
    height, width = shape
    scale = min(box.width() / width, box.height() / height)
    w, h = width * scale, height * scale
    return QRectF(
        box.x() + (box.width() - w) / 2, box.y() + (box.height() - h) / 2, w, h
    )


@dataclass(frozen=True, slots=True)
class _Section:
    top: int  # of its heading
    first: int  # index of its first image
    group: Group


class Layout:
    """Where every tile is, for a wall ``width`` pixels wide."""

    def __init__(self, groups: Sequence[Group], width: int, size: int) -> None:
        self.size = size
        room = max(size, width - 2 * MARGIN)
        self.columns = max(1, (room + GAP) // (size + GAP))
        self.caption = theme.scaled(CAPTION)
        self.row_height = size + self.caption + GAP
        self.sections: list[_Section] = []
        top = first = 0
        for group in groups:
            self.sections.append(_Section(top, first, group))
            rows = -(-len(group.entries) // self.columns)
            top += HEAD + rows * self.row_height
            first += len(group.entries)
        self.height, self.count = top + GAP, first
        self._tops = [s.top for s in self.sections]
        self._firsts = [s.first for s in self.sections]

    def section_of(self, index: int) -> _Section:
        return self.sections[bisect.bisect_right(self._firsts, index) - 1]

    def rect(self, index: int) -> QRect:
        section = self.section_of(index)
        row, column = divmod(index - section.first, self.columns)
        return QRect(
            MARGIN + column * (self.size + GAP),
            section.top + HEAD + row * self.row_height,
            self.size,
            self.size + self.caption,
        )

    def visible(self, top: int, bottom: int) -> range:
        """The images with a part between ``top`` and ``bottom``."""
        if not self.sections:
            return range(0)
        return range(self._at(top, after=False), self._at(bottom, after=True))

    def _at(self, y: int, after: bool) -> int:
        """First image of the row at ``y`` (the image after that row, with ``after``)."""
        section = self.sections[max(0, bisect.bisect_right(self._tops, y) - 1)]
        inside = y - section.top - HEAD
        if inside < 0:
            return section.first
        row = inside // self.row_height + after
        return section.first + min(len(section.group.entries), row * self.columns)

    def step(self, index: int, rows: int) -> int:
        """The image ``rows`` rows further in the same column, over headings too."""
        for _ in range(abs(rows)):
            section = self.section_of(index)
            place = index - section.first
            size = len(section.group.entries)
            column = place % self.columns
            if rows > 0:
                last_row = (size - 1) // self.columns
                if place // self.columns < last_row:
                    index = section.first + min(size - 1, place + self.columns)
                elif section.first + size < self.count:
                    following = self.section_of(section.first + size)
                    index = following.first + min(
                        column, len(following.group.entries) - 1
                    )
            elif place >= self.columns:
                index -= self.columns
            elif section.first > 0:
                before = self.section_of(section.first - 1)
                last = len(before.group.entries) - 1
                start = last - last % self.columns
                index = before.first + min(last, start + column)
        return index


class ImageWall(Wall):
    """The thumbnails, in groups. Its keys are the IDs of the images."""

    HEAD = HEAD  # the heading of a group stays in view
    GAP = GAP

    def __init__(
        self,
        view: View,
        thumb: Callable[[str], Thumb | None],
        broken: Callable[[str], bool],
    ) -> None:
        super().__init__(view, "Images of the set")
        self._thumb = thumb
        self._broken = broken
        self.groups: Sequence[Group] = ()
        self.entries: list[Entry] = []
        self.counts: dict[str, int] = {}
        self.remarks: dict[str, str] = {}
        """Second caption line of the images that stand out."""
        self._tiles: OrderedDict[str, QPixmap] = OrderedDict()
        self.layout_ = Layout((), 1, SIZES[view.size_step])

    def show_groups(self, groups: Sequence[Group]) -> None:
        """Other images, or another order; the current one stays when still there."""
        self.groups = groups
        self.entries = [e for g in groups for e in g.entries]
        self.show_keys([e.id for e in self.entries], self.current_key)
        if self.current < 0 and self.keys:
            self.current = self._anchor = 0
        self.scroll_to(self.current)
        self._told()

    def wanted(self) -> list[Entry]:
        """What to load: the images on screen, then a screen further down."""
        seen = self.on_screen()
        return self.entries[seen.start : seen.stop + len(seen)]

    def tile_ready(self, annotation_id: str) -> None:
        self._tiles.pop(annotation_id, None)
        self.viewport().update()

    def forget_tiles(self) -> None:
        self._tiles.clear()
        self.viewport().update()

    def resize_items(self, step: int) -> None:
        step = min(max(self.view.size_step + step, 0), len(SIZES) - 1)
        if step != self.view.size_step:
            self.view.size_step = step
            self._tiles.clear()
            self.lay_out()
            self.scroll_to(self.current)

    # --- where they are -----------------------------------------------------------------

    def arrange(self) -> int:
        self.layout_ = Layout(
            self.groups, self.viewport().width(), SIZES[self.view.size_step]
        )
        return self.layout_.height

    def rect(self, index: int) -> QRect:
        return self.layout_.rect(index)

    def visible(self, top: int, bottom: int) -> range:
        return self.layout_.visible(top, bottom)

    def step(self, index: int, rows: int) -> int:
        return self.layout_.step(index, rows)

    def describe(self, index: int) -> str:
        entry = self.entries[index]
        n = self.counts.get(entry.id)
        told = [entry.title, entry.state, "" if n is None else count(n, "object")]
        return ", ".join(t for t in told if t)

    # --- painting -----------------------------------------------------------------------

    def paint(self, painter: QPainter, shown: range, top: int) -> None:
        for index in shown:
            self._paint_tile(painter, index)
        self._paint_headings(painter, top)

    def _paint_headings(self, painter: QPainter, top: int) -> None:
        """The headings on screen; the one scrolled past stays at the top."""
        layout = self.layout_
        bottom, width = top + self.viewport().height(), self.viewport().width()
        for i, section in enumerate(layout.sections):
            following = (
                layout.sections[i + 1].top if i + 1 < len(layout.sections) else 1 << 30
            )
            if following <= top or section.top > bottom:
                continue
            y = min(max(section.top, top), following - HEAD)
            painter.fillRect(QRect(0, y, width, HEAD_TEXT), QColor(theme.STAGE))
            box = QRect(MARGIN, y, width - 2 * MARGIN, HEAD_TEXT)
            middle = Qt.AlignmentFlag.AlignVCenter
            bold = QFont(self.font())
            bold.setWeight(QFont.Weight.DemiBold)
            name = section.group.name
            if name:
                painter.setFont(bold)
                painter.setPen(QColor(INK.ink))
                painter.drawText(box, middle, name)
                box.setLeft(MARGIN + QFontMetrics(bold).horizontalAdvance(name) + 14)
            painter.setFont(self.font())
            painter.setPen(QColor(INK.muted))
            painter.drawText(box, middle, tally(section.group.entries, self.counts))

    def _paint_tile(self, painter: QPainter, index: int) -> None:
        entry, rect = self.entries[index], self.layout_.rect(index)
        size = self.layout_.size
        painter.drawPixmap(rect.topLeft(), self._tile(entry, size))
        picture = QRectF(rect.x(), rect.y(), size, size)
        self.paint_marks(painter, index, picture)
        self._paint_caption(painter, entry, rect.adjusted(2, size + 5, -2, -1))

    def _paint_caption(self, painter: QPainter, entry: Entry, box: QRect) -> None:
        metrics = QFontMetrics(self.font())
        line = metrics.height()
        first = QRect(box.x(), box.y(), box.width(), line)
        second = QRect(box.x(), box.y() + line, box.width(), line)
        right, elide = Qt.AlignmentFlag.AlignRight, Qt.TextElideMode.ElideRight
        count = self.counts.get(entry.id) if entry.state == DONE else None
        painter.setFont(self.font())
        painter.setPen(QColor(INK.ink))
        room = first.width()
        if count is not None:
            painter.drawText(first, right, f"{count:,}")
            room -= metrics.horizontalAdvance(f"{count:,}") + 8
        painter.drawText(first, 0, metrics.elidedText(entry.title, elide, room))
        painter.setPen(QColor(INK.muted))
        text = self.remarks.get(entry.id) or second_line(entry)
        if entry.id in self.remarks:
            painter.setPen(QColor(INK.ink))
        painter.drawText(second, 0, metrics.elidedText(text, elide, second.width()))

    def _tile(self, entry: Entry, size: int) -> QPixmap:
        pixmap = self._tiles.get(entry.id)
        if pixmap is not None:
            self._tiles.move_to_end(entry.id)
            return pixmap
        ratio = self.devicePixelRatioF()
        pixmap = QPixmap(round(size * ratio), round(size * ratio))
        pixmap.setDevicePixelRatio(ratio)
        pixmap.fill(QColor(INK.background))
        thumb = self._thumb(entry.id)
        with QPainter(pixmap) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            box = QRectF(0, 0, size, size)
            if thumb is None:
                if self._broken(entry.id):
                    painter.setPen(QColor(INK.muted))
                    painter.setFont(self.font())
                    painter.drawText(
                        box,
                        int(Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap),
                        "This image could not be read",
                    )
                return pixmap  # not kept: it is drawn again when the image is there
            target = fit(thumb.shape, box)
            if entry.state != DONE:
                painter.setOpacity(0.35 if entry.state == OUT else 0.6)
            source = gray_image(thumb.pixels)
            painter.drawImage(target, source, QRectF(source.rect()))
            painter.setOpacity(1)
            if self.view.outlines:
                draw_outlines(painter, thumb, target, 1.4 if size > 160 else 1.1)
        self._tiles[entry.id] = pixmap
        while len(self._tiles) > KEEP_TILES:
            self._tiles.popitem(last=False)
        return pixmap


def second_line(entry: Entry) -> str:
    """The caption below an image's name: what its state is, or who did it and when."""
    if entry.problem:
        return "Not on OMERO yet"
    if entry.state == NOW:
        return f"{entry.person or 'Someone'} has it now"
    if entry.state == OPEN:
        return "Open"
    who = ", ".join(t for t in (entry.person, entry.date) if t)
    if entry.seen_by and entry.state != OUT:
        return f"{who}, checked by {entry.seen_by}"
    return f"Left out, {who}" if entry.state == OUT and who else who or entry.state


class Skyline(QWidget):
    """One bar per image in the order of the wall, as high as its number of objects.

    The part of the wall on screen is marked, and a click goes there: it is the wall's
    scroll bar with the content visible. Images without outlines are low hollow bars.
    What a filter hides stays, in grey, so the picture of the set never changes.
    """

    picked = Signal(str)  # an image's ID; never one the filter hides

    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(80)
        self.setMouseTracking(True)
        self.setAccessibleName("Objects per image")
        self._groups: Sequence[Group] = ()
        self._entries: list[Entry] = []
        self._counts: dict[str, int] = {}
        self._remarks: dict[str, str] = {}
        self._shown: set[str] = set()
        self._seen: set[str] = set()
        self.top = 1
        """The count a full bar stands for."""

    def show_groups(
        self,
        groups: Sequence[Group],
        counts: dict[str, int],
        remarks: dict[str, str],
        shown: set[str],
    ) -> None:
        """All images of the set, and the IDs of those the filter keeps. A few with
        far more objects than the rest are cut off, or they would flatten all others."""
        order = sorted(counts.values()) or [1]
        self.top = max(1, min(order[-1], 3 * order[int(len(order) * 0.9)]))
        self._groups, self._counts, self._remarks = groups, counts, remarks
        self._shown = shown
        self._entries = [e for g in groups for e in g.entries]
        self.update()

    def set_seen(self, seen: set[str]) -> None:
        if seen != self._seen:
            self._seen = seen
            self.update()

    def _slot(self) -> tuple[float, float]:
        """Width of one image and of the gap between groups."""
        gaps = max(0, len(self._groups) - 1)
        gap = min(8.0, self.width() / 4 / gaps) if gaps else 0.0
        slot = (self.width() - gaps * gap) / max(1, len(self._entries))
        return min(slot, 18.0), gap

    def _x(self, index: int, group: int, slot: tuple[float, float]) -> float:
        return index * slot[0] + group * slot[1]

    def index_at(self, x: float) -> int:
        slot, first = self._slot(), 0
        for number, group in enumerate(self._groups):
            last = first + len(group.entries)
            if x < self._x(last, number, slot) + slot[1]:
                inside = int((x - number * slot[1]) / slot[0])
                return min(max(inside, first), last - 1)
            first = last
        return len(self._entries) - 1

    def _pick(self, x: float) -> None:
        """Tell the image at ``x``, or the nearest one that is shown."""
        at = self.index_at(x)
        shown = [i for i, e in enumerate(self._entries) if e.id in self._shown]
        if shown:
            self.picked.emit(self._entries[min(shown, key=lambda i: abs(i - at))].id)

    def paintEvent(self, _: Any) -> None:  # noqa: N802
        with QPainter(self) as painter:
            palette, slot, top = theme.palette(), self._slot(), self.top
            metrics = QFontMetrics(self.font())
            floor = self.height() - metrics.height() - 2
            room = floor - 10
            index = 0
            thin = slot[0] < 3
            for number, group in enumerate(self._groups):
                first = index
                for entry in group.entries:
                    x = self._x(index, number, slot)
                    if entry.id in self._seen:
                        band = QRectF(x, 0, slot[0] + 0.5, floor)
                        painter.fillRect(band, QColor(palette.hover))
                    here = entry.id in self._shown
                    width = max(1.0, slot[0] - (0.6 if thin else 2.0))
                    count = self._counts.get(entry.id) if entry.state == DONE else None
                    quiet = QColor(palette.muted if here else palette.line)
                    if entry.state != DONE:
                        self._hollow(painter, QRectF(x, floor - 10, width, 10), quiet)
                    elif count is None:  # not counted yet
                        painter.fillRect(QRectF(x, floor - 3, width, 3), quiet)
                    else:
                        high = max(1.0, room * min(count, top) / top)
                        painter.fillRect(
                            QRectF(x, floor - high, width, high),
                            QColor(palette.object if here else palette.line),
                        )
                    if entry.id in self._remarks:
                        painter.fillRect(
                            QRectF(x + width / 2 - 2, 2, 4, 4), QColor(palette.ink)
                        )
                    index += 1
                left, wide = self._x(first, number, slot), len(group.entries) * slot[0]
                painter.fillRect(QRectF(left, floor, wide - 1, 1), QColor(palette.line))
                name = metrics.elidedText(
                    group.name, Qt.TextElideMode.ElideRight, int(wide + slot[1])
                )
                if len(name) > 2 or name == group.name:  # not just an ellipsis
                    painter.setPen(QColor(palette.muted))
                    painter.drawText(QPointF(left, self.height() - 3), name)

    @staticmethod
    def _hollow(painter: QPainter, bar: QRectF, color: QColor) -> None:
        """Only the edge of ``bar``. Side by side, bars too thin for that are one."""
        left, top, width = bar.left(), bar.top(), bar.width()
        painter.fillRect(QRectF(left, top, width, 1), color)
        painter.fillRect(QRectF(left, bar.bottom() - 1, width, 1), color)
        if width >= 4:
            for side in (left, bar.right() - 1):
                painter.fillRect(QRectF(side, top, 1, bar.height()), color)

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        if self._entries:
            self._pick(event.position().x())

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if not self._entries:
            return
        index = self.index_at(event.position().x())
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._pick(event.position().x())
        entry = self._entries[index]
        n = self._counts.get(entry.id) if entry.state == DONE else None
        told = [entry.title, entry.state if n is None else count(n, "object")]
        QToolTip.showText(event.globalPosition().toPoint(), tip(", ".join(told)), self)


class Preview(QWidget):
    """One image as large as fits, over the wall. The wheel zooms, dragging moves."""

    def __init__(self, view: View) -> None:
        super().__init__()
        self.view = view
        self.setProperty("role", "stage")
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # the wall keeps the keys
        self._thumb: Thumb | None = None
        self._image: QImage | None = None
        self._object: tuple[float, float, float, float] | None = None
        self._placed = False  # whether the object was brought to the middle
        self._zoom = 1.0
        self._shift = QPointF()
        self._drag: QPointF | None = None

    def show_thumb(self, thumb: Thumb | None) -> None:
        self._thumb = thumb
        self._image = None if thumb is None else gray_image(thumb.pixels)
        if thumb is not None and self._object is not None and not self._placed:
            self._to_object()
        self.update()

    def reset(self, object_: tuple[float, float, float, float] | None = None) -> None:
        """Before another image: all of it, or with one object marked and in the
        middle, given as its box ``(y, x, height, width)`` in pixels."""
        self._zoom, self._shift = 1.0, QPointF()
        self._object, self._placed = object_, False
        self._thumb = self._image = None
        self.update()

    def _to_object(self) -> None:
        assert self._thumb is not None and self._object is not None
        self._placed = True
        y, x, height, width = self._object
        whole = self.target()
        scale = whole.width() / self._thumb.shape[1]
        share = max(width * scale / self.width(), height * scale / self.height())
        self._zoom = min(max(0.25 / max(share, 1e-6), 1.0), 8.0)
        middle = QPointF(x + width / 2, y + height / 2) * scale + whole.topLeft()
        self._shift = (whole.center() - middle) * self._zoom

    def _mark(self, target: QRectF) -> QRectF:
        """Where the object is on screen, with some room around it."""
        assert self._thumb is not None and self._object is not None
        scale = target.width() / self._thumb.shape[1]
        y, x, height, width = (v * scale for v in self._object)
        return QRectF(target.x() + x, target.y() + y, width, height).adjusted(
            -6, -6, 6, 6
        )

    def target(self) -> QRectF:
        assert self._thumb is not None
        area = QRectF(self.rect()).adjusted(16, 16, -16, -16)
        base = fit(self._thumb.shape, area)
        center = base.center() + self._shift
        width, height = base.width() * self._zoom, base.height() * self._zoom
        return QRectF(center.x() - width / 2, center.y() - height / 2, width, height)

    def paintEvent(self, _: Any) -> None:  # noqa: N802
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(theme.STAGE))
            if self._thumb is None or self._image is None:
                return
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            target = self.target()
            painter.drawImage(target, self._image, QRectF(self._image.rect()))
            if self.view.outlines:
                draw_outlines(painter, self._thumb, target, 2)
            if self._object is not None:
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.setPen(QPen(QColor(INK.ink), 2))
                painter.drawRect(self._mark(target))

    def zoom(self, factor: float, at: QPointF | None = None) -> None:
        if self._thumb is None:
            return
        zoom = min(max(self._zoom * factor, 1.0), 16.0)
        old = self.target().center()
        at = old if at is None else at
        moved = (old - at) * (zoom / self._zoom) + at  # what is under ``at`` stays
        self._shift += moved - old
        self._zoom = zoom
        if zoom == 1.0:
            self._shift = QPointF()
        self.update()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802
        self.zoom(1.25 if event.angleDelta().y() > 0 else 0.8, event.position())

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        self._drag = event.position()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        if self._drag is not None and self._zoom > 1:
            self._shift += event.position() - self._drag
            self._drag = event.position()
            self.update()

    def mouseReleaseEvent(self, _: Any) -> None:  # noqa: N802
        self._drag = None
