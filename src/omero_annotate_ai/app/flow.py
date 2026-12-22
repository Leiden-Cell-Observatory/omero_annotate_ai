# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""A row of widgets that goes on below where the window is too narrow for one line."""

from __future__ import annotations

from qtpy.QtCore import QPoint, QRect, QSize, Qt
from qtpy.QtWidgets import QLayout, QLayoutItem, QWidget


class FlowLayout(QLayout):
    """Lays its widgets out from left to right, each as wide as it asks for. What is
    added after :meth:`push_right` stands at the right end of its line."""

    def __init__(self, parent: QWidget | None = None, *, spacing: int = 8) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._right: int | None = None
        self.setSpacing(spacing)
        self.setContentsMargins(0, 0, 0, 0)

    def push_right(self) -> None:
        self._right = len(self._items)

    # --- what Qt asks of a layout -----------------------------------------------------

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802 - Qt's name
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items[index] if 0 <= index < len(self._items) else None

    def takeAt(self, index: int) -> QLayoutItem | None:  # noqa: N802
        return self._items.pop(index) if 0 <= index < len(self._items) else None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._arrange(QRect(0, 0, width, 0), move=False)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._arrange(rect, move=True)

    def sizeHint(self) -> QSize:  # noqa: N802
        """All on one line."""
        sizes = [item.sizeHint() for item in self._items if not item.isEmpty()]
        gaps = self.spacing() * max(0, len(sizes) - 1)
        return self._with_margins(
            sum(size.width() for size in sizes) + gaps,
            max((size.height() for size in sizes), default=0),
        )

    def minimumSize(self) -> QSize:  # noqa: N802
        """The widest on a line of its own."""
        sizes = [item.minimumSize() for item in self._items if not item.isEmpty()]
        return self._with_margins(
            max((size.width() for size in sizes), default=0),
            max((size.height() for size in sizes), default=0),
        )

    def _with_margins(self, width: int, height: int) -> QSize:
        around = self.contentsMargins()
        return QSize(
            width + around.left() + around.right(),
            height + around.top() + around.bottom(),
        )

    def _arrange(self, rect: QRect, *, move: bool) -> int:
        """Break the items into lines within ``rect``; the height this takes."""
        around, gap = self.contentsMargins(), self.spacing()
        left, room = rect.x() + around.left(), rect.width()
        room -= around.left() + around.right()
        lines: list[list[tuple[int, QLayoutItem, QSize]]] = [[]]
        used = 0
        for index, item in enumerate(self._items):
            if item.isEmpty():  # hidden
                continue
            size = item.sizeHint()
            size.setWidth(min(size.width(), max(room, item.minimumSize().width())))
            if lines[-1] and used + size.width() > room:
                lines.append([])
                used = 0
            lines[-1].append((index, item, size))
            used += size.width() + gap
        y = rect.y() + around.top()
        for line in lines:
            high = max((size.height() for _, _, size in line), default=0)
            free = room - sum(size.width() + gap for _, _, size in line) + gap
            x, pushed = left, False
            for index, item, size in line:
                if self._right is not None and index >= self._right and not pushed:
                    x, pushed = x + max(0, free), True
                if move:
                    at = QPoint(x, y + (high - size.height()) // 2)
                    item.setGeometry(QRect(at, size))
                x += size.width() + gap
            y += high + 4
        return y - 4 - rect.y() + around.bottom()
