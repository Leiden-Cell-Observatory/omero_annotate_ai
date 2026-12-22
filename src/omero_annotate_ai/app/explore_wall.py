# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""What the two walls of the explore page (images, objects) have in common: moving,
selecting and opening with the same keys and the same mouse.

The walls are painted by hand: 500 images or 20,000 objects as widgets would take
seconds to build, and only what is on screen is ever drawn. Image areas are dark in both
themes. White marks what is selected, pink where the keyboard is.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from qtpy.QtCore import QRect, QRectF, Qt, Signal
from qtpy.QtGui import QColor, QImage, QPainter, QPen
from qtpy.QtWidgets import QAbstractScrollArea

from . import theme
from .explore_data import View

INK = theme.DARK  # on the dark image area in both themes


def gray_image(pixels: np.ndarray) -> QImage:
    height, width = pixels.shape
    data = np.ascontiguousarray(pixels)
    image = QImage(data.data, width, height, width, QImage.Format.Format_Grayscale8)
    return image.copy()  # the first one borrows the array's memory


class Wall(QAbstractScrollArea):
    """Things side by side, each known by its key, in the order of :attr:`keys`.

    A subclass says where each is (:meth:`rect`, :meth:`visible`, :meth:`step`) and
    paints them.
    """

    current_changed = Signal()
    selection_changed = Signal()
    larger = Signal()  # Space or a double click
    opened = Signal()  # Enter
    pointed = Signal()  # another one, or none, is under the pointer
    view_changed = Signal()  # scrolled, resized or other things
    HEAD, GAP = 0, 10  # what to keep in view above and below the current one

    def __init__(self, view: View, name: str) -> None:
        super().__init__()
        self.view = view
        self.keys: list[Any] = []
        self.selected: set[Any] = set()
        self.current = -1
        self.hovered = -1
        self.empty_text = ""
        """What to say when there is nothing to show."""
        self._anchor = -1
        self.setFrameShape(QAbstractScrollArea.Shape.NoFrame)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setAccessibleName(name)
        self.viewport().setProperty("role", "stage")
        self.viewport().setMouseTracking(True)
        self.verticalScrollBar().valueChanged.connect(self._scrolled)

    # --- for the subclass -------------------------------------------------------------

    def arrange(self) -> int:
        """Place everything for the width there is; returns the height it takes."""
        raise NotImplementedError

    def rect(self, index: int) -> QRect:
        raise NotImplementedError

    def visible(self, top: int, bottom: int) -> range:
        """The things with a part between ``top`` and ``bottom``."""
        raise NotImplementedError

    def step(self, index: int, rows: int) -> int:
        """The one ``rows`` rows further, about in the same column."""
        raise NotImplementedError

    def paint(self, painter: QPainter, shown: range, top: int) -> None:
        raise NotImplementedError

    def resize_items(self, step: int) -> None:
        """Show everything larger (1) or smaller (-1)."""
        raise NotImplementedError

    def describe(self, index: int) -> str:
        """The thing in words, for screen readers."""
        raise NotImplementedError

    # --- what it shows ------------------------------------------------------------------

    @property
    def current_key(self) -> Any:
        return self.keys[self.current] if self.current >= 0 else None

    @property
    def told_key(self) -> Any:
        """The one to tell about: under the pointer, else the current one."""
        return self.keys[self.hovered] if self.hovered >= 0 else self.current_key

    def chosen(self) -> list[Any]:
        """The selected ones in the order shown, else the current one."""
        if self.selected:
            return [k for k in self.keys if k in self.selected]
        return [] if self.current < 0 else [self.current_key]

    def show_keys(self, keys: Sequence[Any], current: Any) -> None:
        """Show these; ``current`` and the selected ones stay so if still there."""
        self.keys = list(keys)
        self.hovered = -1
        if self.selected:
            self.selected &= set(self.keys)
        self.current = -1
        if current is not None and current in self.keys:
            self.current = self.keys.index(current)
        self._anchor = self.current
        self.lay_out()

    def lay_out(self) -> None:
        height, page = self.arrange(), self.viewport().height()
        bar = self.verticalScrollBar()
        bar.setRange(0, max(0, height - page))
        bar.setPageStep(page)
        bar.setSingleStep(48)
        self._scrolled()

    def on_screen(self) -> range:
        top = self.verticalScrollBar().value()
        return self.visible(top, top + self.viewport().height())

    def _scrolled(self) -> None:
        self.hovered = -1  # another one is under the pointer now
        self.viewport().update()
        self.view_changed.emit()

    # --- moving and selecting -----------------------------------------------------------

    def scroll_to(self, index: int, center: bool = False) -> None:
        if index < 0:
            return
        rect, bar = self.rect(index), self.verticalScrollBar()
        height = self.viewport().height()
        if center:
            bar.setValue(rect.center().y() - height // 2)
        elif rect.top() - self.HEAD < bar.value():
            bar.setValue(rect.top() - self.HEAD)
        elif rect.bottom() + self.GAP > bar.value() + height:
            bar.setValue(rect.bottom() + self.GAP - height)

    def go(self, index: int, extend: bool = False) -> None:
        """Make ``index`` the current one; ``extend`` selects everything up to it."""
        if not self.keys:
            return
        index = min(max(index, 0), len(self.keys) - 1)
        if extend:
            first, last = sorted((max(self._anchor, 0), index))
            self.selected = set(self.keys[first : last + 1])
        else:
            self._anchor = index
            self.selected.clear()
        self.current = index
        self.scroll_to(index)
        self._told()

    def go_to(self, key: Any) -> bool:
        """Make ``key`` the current one, in the middle; False when it is not here."""
        if key not in self.keys:
            return False
        self.current = self._anchor = self.keys.index(key)
        self.scroll_to(self.current, center=True)
        self._told()
        return True

    def toggle(self, index: int) -> None:
        """Select ``index`` besides the others, or no longer."""
        if not self.selected and self.current >= 0 and index != self.current:
            self.selected.add(self.current_key)  # the one that looked selected
        self.selected ^= {self.keys[index]}
        self.current = self._anchor = index
        self._told()

    def select(self, keys: set[Any]) -> None:
        self.selected = keys
        self._told()

    def _told(self) -> None:
        if self.current >= 0:
            self.setAccessibleDescription(self.describe(self.current))
        self.viewport().update()
        self.current_changed.emit()
        self.selection_changed.emit()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        keys, held = Qt.Key, event.modifiers()
        extend = bool(held & Qt.KeyboardModifier.ShiftModifier)
        control = bool(held & Qt.KeyboardModifier.ControlModifier)
        key, now = event.key(), self.current
        if now < 0:  # nothing current yet: start at what is on screen
            now = self.on_screen().start
        page = max(1, len({self.rect(i).top() for i in self.on_screen()}) - 1)
        fresh = self.current < 0
        moves: dict[Any, Callable[[], int]] = {
            keys.Key_Left: lambda: now if fresh else now - 1,
            keys.Key_Right: lambda: now if fresh else now + 1,
            keys.Key_Up: lambda: now if fresh else self.step(now, -1),
            keys.Key_Down: lambda: now if fresh else self.step(now, 1),
            keys.Key_PageUp: lambda: self.step(now, -page),
            keys.Key_PageDown: lambda: self.step(now, page),
            keys.Key_Home: lambda: 0,
            keys.Key_End: lambda: len(self.keys) - 1,
        }
        if key in moves:
            if self.keys:
                self.go(moves[key](), extend)
        elif key == keys.Key_Space and control:
            if self.current >= 0:
                self.toggle(self.current)
        elif key == keys.Key_Space:
            self.larger.emit()
        elif key in (keys.Key_Return, keys.Key_Enter):
            self.opened.emit()
        elif key == keys.Key_A and control:
            self.select(set(self.keys))
        else:
            event.ignore()  # the page's keys

    def index_at(self, x: float, y: float) -> int:
        """The one at a place of the viewport, or -1."""
        down = int(y) + self.verticalScrollBar().value()
        for index in self.visible(down, down):
            if self.rect(index).contains(int(x), down):
                return index
        return -1

    def _index_of(self, event: Any) -> int:
        return self.index_at(event.position().x(), event.position().y())

    def mousePressEvent(self, event: Any) -> None:  # noqa: N802
        index = self._index_of(event)
        if event.button() != Qt.MouseButton.LeftButton or index < 0:
            return
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.toggle(index)
        else:
            self.go(index, bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier))

    def mouseDoubleClickEvent(self, event: Any) -> None:  # noqa: N802
        if self._index_of(event) >= 0:
            self.larger.emit()

    def mouseMoveEvent(self, event: Any) -> None:  # noqa: N802
        self._point(self._index_of(event))

    def leaveEvent(self, _: Any) -> None:  # noqa: N802
        self._point(-1)

    def _point(self, index: int) -> None:
        if index != self.hovered:
            self.hovered = index
            self.viewport().update()
            self.pointed.emit()

    def wheelEvent(self, event: Any) -> None:  # noqa: N802
        if event.modifiers() & Qt.KeyboardModifier.ControlModifier:
            self.resize_items(1 if event.angleDelta().y() > 0 else -1)
        else:
            super().wheelEvent(event)

    def resizeEvent(self, _: Any) -> None:  # noqa: N802
        self.lay_out()

    def focusInEvent(self, event: Any) -> None:  # noqa: N802
        super().focusInEvent(event)
        self.viewport().update()

    focusOutEvent = focusInEvent  # noqa: N815 - the ring follows the focus

    # --- painting -----------------------------------------------------------------------

    def paintEvent(self, _: Any) -> None:  # noqa: N802
        with QPainter(self.viewport()) as painter:
            painter.fillRect(self.viewport().rect(), QColor(theme.STAGE))
            if not self.keys:
                painter.setPen(QColor(INK.muted))
                painter.drawText(
                    self.viewport().rect(),
                    Qt.AlignmentFlag.AlignCenter,
                    self.empty_text,
                )
                return
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            top = self.verticalScrollBar().value()
            painter.translate(0, -top)
            self.paint(painter, self.on_screen(), top)

    def paint_marks(self, painter: QPainter, index: int, picture: QRectF) -> None:
        """Around ``picture``: white when selected, outside it pink where the keyboard
        is, and a thin line under the pointer."""
        painter.setBrush(Qt.BrushStyle.NoBrush)
        if self.keys[index] in self.selected:
            painter.setPen(QPen(QColor(INK.ink), 3))
            painter.drawRect(picture.adjusted(-1.5, -1.5, 1.5, 1.5))
        elif index == self.hovered:
            painter.setPen(QPen(QColor(INK.ink), 1))
            painter.drawRect(picture.adjusted(-0.5, -0.5, 0.5, 0.5))
        if index == self.current:
            painter.setPen(QPen(QColor(INK.focus if self.hasFocus() else INK.muted), 2))
            painter.drawRect(picture.adjusted(-4, -4, 4, 4))
