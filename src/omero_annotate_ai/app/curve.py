# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""How wrong a model still is while it is trained, as two lines that should go down."""

from __future__ import annotations

from collections.abc import Sequence

from qtpy.QtCore import QPointF, QRectF, Qt
from qtpy.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from qtpy.QtWidgets import QWidget

LEARN, CHECK = QColor("#338ced"), QColor("#e76624")

Errors = Sequence[tuple[int, float | None, float | None]]
"""After how many rounds: the error on the images learned from, and on those that check."""


class Curve(QWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setFixedHeight(120)
        self.setToolTip("The number is how wrong the model is: lower is better")
        self._errors: Errors = ()

    def show_errors(self, errors: Errors) -> None:
        self._errors = errors
        self.setAccessibleDescription(
            ", ".join(f"round {e[0]}: {e[1]}, {e[2]}" for e in errors[-3:])
        )
        self.update()

    def paintEvent(self, a0: QPaintEvent | None) -> None:  # noqa: N802
        lines = [
            (colour, words, [(e[0], e[i]) for e in self._errors if e[i] is not None])
            for i, colour, words in (
                (1, LEARN, "Images it learns from"),
                (2, CHECK, "Images that check it"),
            )
        ]
        values = [v for _, _, points in lines for _, v in points if v is not None]
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            ink = self.palette().text().color()
            row = painter.fontMetrics().height()
            if not values:
                painter.setPen(ink)
                painter.drawText(
                    self.rect(),
                    Qt.AlignmentFlag.AlignCenter,
                    "The first results appear here",
                )
                return
            x = 0
            for colour, words, points in lines:  # the legend, above the lines
                if points:
                    painter.setPen(QPen(colour, 2))
                    painter.drawLine(x, row // 2, x + 12, row // 2)
                    painter.setPen(ink)
                    painter.drawText(x + 16, painter.fontMetrics().ascent(), words)
                    x += 28 + painter.fontMetrics().horizontalAdvance(words)
            top, last = max(values) or 1, max(self._errors[-1][0], 2)
            left = painter.fontMetrics().horizontalAdvance("0.00") + 6
            area = QRectF(left, row + 8, self.width() - left - 6, 0)
            area.setBottom(self.height() - 6)
            painter.drawText(0, int(area.top()) + row // 2, f"{top:.2g}")
            painter.drawText(0, int(area.bottom()) + 4, "0")
            painter.setPen(QPen(QColor(128, 128, 128, 90), 1))
            painter.drawLine(area.bottomLeft(), area.bottomRight())
            for colour, _, points in lines:
                places = [
                    QPointF(
                        area.left() + area.width() * (n - 1) / (last - 1),
                        area.bottom() - area.height() * (v or 0) / top,
                    )
                    for n, v in points
                ]
                painter.setPen(QPen(colour, 2))
                painter.drawPolyline(QPolygonF(places))
                if places:
                    painter.setBrush(colour)
                    painter.drawEllipse(places[-1], 3, 3)
