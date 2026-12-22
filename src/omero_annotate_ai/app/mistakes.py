# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""What a model got wrong on the test images, as pictures.

The numbers say how many objects a model misses, not which ones: small ones, those at
the edge, or those a person would argue about. The record of a model keeps for each
test image which objects it missed and the outlines it drew where there is nothing,
so any computer that opens the set can show them without running the model.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from qtpy.QtCore import QRectF, QSize, Qt
from qtpy.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from qtpy.QtWidgets import QHBoxLayout, QSizePolicy, QToolButton, QWidget

from ..bundle import pixel_digest
from ..processing.model_record import ModelInfo
from ..rows import Row
from . import theme
from .sample import blend, for_screen, to_qimage
from .training import Mistakes, mistakes_of

SHOWN = 3
"""Pictures side by side: the images with the most mistakes."""


@dataclass(frozen=True)
class Drawing:
    """An image with its objects, ready to paint."""

    image: QImage
    scale: float
    """From pixels of the original to pixels of ``image``."""
    found: Sequence[np.ndarray]
    missed: Sequence[np.ndarray]
    not_there: Sequence[np.ndarray]
    at: tuple[int, int]
    """The first mistake, as (y, x) in the original."""


def draw(ts: Any, row: Row, mistakes: Mistakes) -> Drawing | None:
    """Read one image of the set (on the IO worker); None when its outlines are not
    the ones the model was tested against any more."""
    ts.ensure_connected()
    # A copy: preparing an image notes things in its row, and this only looks.
    item = ts.prepare_item(row.model_copy(), with_mask=True)
    mask = item.initial_mask
    if mask is None or pixel_digest(mask) != mistakes.mask_digest:
        return None
    grey = for_screen(np.asarray(item.pixels))
    found: list[np.ndarray] = []
    missed: list[np.ndarray] = []
    for value in np.unique(mask[mask != 0]):
        shape = (mask == value).astype(np.uint8)
        parts, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        (missed if int(value) in mistakes.missed else found).extend(
            part[:, 0].astype(float) for part in parts
        )
    not_there = [np.asarray(o, dtype=float)[:, ::-1] for o in mistakes.not_there]
    x, y = (missed or not_there)[0].mean(axis=0)
    return Drawing(
        to_qimage(blend(grey, ())),
        grey.shape[0] / mask.shape[0],
        found,
        missed,
        not_there,
        (int(y), int(x)),
    )


class Picture(QToolButton):
    """One image with its mistakes; a click opens it at the first one."""

    def __init__(self, words: str) -> None:
        super().__init__()
        self.words = words
        self.drawing: Drawing | None = None
        self.state = "Reading the image"
        self.setAccessibleName(f"Open the image with {words}")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setFixedHeight(220)
        self.setEnabled(False)

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return QSize(272, 220)

    def show_drawing(self, drawing: Drawing | None, state: str = "") -> None:
        self.drawing, self.state = drawing, state
        self.setEnabled(drawing is not None)
        self.update()

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt's name
        colors = theme.palette()
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        area = QRectF(self.rect()).adjusted(2, 2, -2, -26)
        painter.fillRect(area, QColor(theme.STAGE))
        words = QRectF(2, self.height() - 22, self.width() - 4, 22)
        painter.setPen(QColor(colors.ink))
        painter.drawText(words, Qt.AlignmentFlag.AlignLeft, self.words)
        if self.drawing is None:
            painter.setPen(QColor(theme.DARK.muted))
            flags = Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap
            painter.drawText(area.adjusted(12, 0, -12, 0), int(flags), self.state)
        else:
            self._paint(painter, area, self.drawing)
        if self.hasFocus():
            painter.setPen(QPen(QColor(colors.object), 2))
            painter.drawRoundedRect(QRectF(self.rect()).adjusted(1, 1, -1, -1), 4, 4)

    def _paint(self, painter: QPainter, area: QRectF, drawing: Drawing) -> None:
        image = drawing.image
        fit = min(area.width() / image.width(), area.height() / image.height())
        width, height = image.width() * fit, image.height() * fit
        left = area.center().x() - width / 2
        top = area.center().y() - height / 2
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
        painter.drawImage(QRectF(left, top, width, height), image)
        painter.setClipRect(QRectF(left, top, width, height))
        scale, pink = fit * drawing.scale, QColor(theme.palette().object)

        def path(outline: np.ndarray) -> QPainterPath:
            shape = QPainterPath()
            for n, (x, y) in enumerate(outline):
                at = left + (x + 0.5) * scale, top + (y + 0.5) * scale
                shape.lineTo(*at) if n else shape.moveTo(*at)
            shape.closeSubpath()
            return shape

        painter.setPen(QPen(pink, 1))
        for outline in drawing.found:
            painter.drawPath(path(outline))
        painter.setPen(QPen(pink, 2))
        filling = QColor(pink)
        filling.setAlpha(130)
        for outline in drawing.missed:
            painter.fillPath(path(outline), filling)
            painter.drawPath(path(outline))
        for outline in drawing.not_there:  # white on black: brightfield is bright
            painter.setPen(QPen(QColor(theme.STAGE), 3))
            painter.drawPath(path(outline))
            painter.setPen(QPen(QColor("white"), 1.5, Qt.PenStyle.DashLine))
            painter.drawPath(path(outline))


class Gallery(QWidget):
    """The images with the most mistakes, side by side."""

    def __init__(self, open_at: Callable[[str, tuple[int, int]], None]) -> None:
        super().__init__()
        self._open = open_at
        self._drawings: dict[tuple[str, str], Drawing | None] = {}
        self.pictures: dict[str, Picture] = {}
        self._layout = QHBoxLayout(self)
        self._layout.setContentsMargins(0, 0, 0, 0)
        self._layout.setSpacing(16)

    def show_mistakes(
        self,
        info: ModelInfo,
        rows: Sequence[Row],
        read: Callable[[Callable[[], Any], Callable[[Any], None]], None],
        ts: Any,
    ) -> bool:
        """Show those of a model; ``read`` runs a job on the IO worker and gives its
        result, or the exception. Whether there are any."""
        while (item := self._layout.takeAt(0)) is not None:
            if (widget := item.widget()) is not None:
                widget.hide()
                widget.deleteLater()
        self.pictures = {}
        by_id: Mapping[str, Row] = {r.annotation_id: r for r in rows}
        for mistakes in [m for m in mistakes_of(info) if m.annotation_id in by_id][
            :SHOWN
        ]:
            key = mistakes.annotation_id
            picture = self.pictures[key] = Picture(mistakes.words)
            self._layout.addWidget(picture, 1)
            seen = (info.digest, key)
            if seen in self._drawings:
                self._show(seen, picture)
                continue

            def done(result: Any, seen: Any = seen, picture: Any = picture) -> None:
                failed = isinstance(result, BaseException)
                if not failed:
                    self._drawings[seen] = result
                if self.pictures.get(seen[1]) is not picture:
                    return  # another model is shown by now
                if failed:
                    picture.show_drawing(None, "This image could not be read.")
                else:
                    self._show(seen, picture)

            read(lambda m=mistakes: draw(ts, by_id[m.annotation_id], m), done)
        self._layout.addStretch(max(SHOWN - len(self.pictures), 0))
        return bool(self.pictures)

    def _show(self, seen: tuple[str, str], picture: Picture) -> None:
        drawing = self._drawings[seen]
        if drawing is None:
            picture.show_drawing(
                None, "The outlines of this image were changed after the test."
            )
            return
        picture.show_drawing(drawing)
        picture.clicked.connect(lambda: self._open(seen[1], drawing.at))
