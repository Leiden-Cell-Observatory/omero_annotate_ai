# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# (conda's PyQt6 ships no type stubs, so Qt classes are unknown to pyright.)
"""The second look on the annotate screen: how many places there are to look at, and
one place at a time on request.

It stays out of the way: a number next to the number of objects, nothing on the image
until the user asks (L), and Accept never waits for it. What counts as a mistake is
decided by the user, who fixes a place or leaves it (X)."""

from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtCore import QRectF, Qt, QTimer
from qtpy.QtGui import QColor, QPainter, QPen
from qtpy.QtWidgets import QWidget

from ..napari_plugin._workers import Worker
from .second_look import Lesson, Place, View, look, reduced

if TYPE_CHECKING:
    from .annotate_page import AnnotatePage
    from .loop import Shown

logger = logging.getLogger(__name__)

SETTLE_MS = 400
"""The outlines are looked at when nothing changed for this long."""
FILE = "second_look.npz"
WHY = {
    "missing": "Looks like your objects, but has no outline",
    "two": "This outline may hold two objects",
    "wide": "Part of this outline looks like background",
    "short": "This object seems to go on outside its outline",
}


class Places(QWidget):
    """Marks the place that is looked at, over the canvas; mouse and keys pass."""

    def __init__(self, page: AnnotatePage) -> None:
        super().__init__(page.stage)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.page = page
        self._seen: list[Place] = []
        self.found: list[Place] = []  # what of it is worth showing
        self.now: Place | None = None
        self._left: dict[str, list[Place]] = {}  # by annotation ID: fine as they are
        # Not the compute worker: that is busy with micro-SAM when this is needed.
        self._worker = Worker("second look")
        self._round = 0
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(SETTLE_MS)
        self._timer.timeout.connect(self._look)
        # From here on only touched on the worker.
        self._path = page.ts.bundle_dir / FILE
        self._lesson: Lesson | None = None
        self._view: tuple[str, View] | None = None
        self.hide()

    # --- looking ------------------------------------------------------------------------

    def changed(self) -> None:
        """The outlines changed, or another image is shown."""
        self._round += 1
        self._timer.start()

    def _look(self) -> None:
        image = self.page.image
        if image is None:
            return
        asked, small = self._round, reduced(self.page.objects.labels)

        def wanted() -> bool:
            return asked == self._round

        def find() -> list[Place]:  # on the worker
            if not wanted():
                return []
            lesson, view = self._read(image, small)
            if view is None:
                return []
            return look(lesson, image.annotation_id, view, small, wanted)

        def found(places: list[Place]) -> None:
            if wanted() and self.page.image is image:
                self._show_found(places)

        self._worker.run(find, found, self._failed)

    def _read(self, image: Shown, small: np.ndarray) -> tuple[Lesson, View | None]:
        if self._lesson is None:
            self._lesson = Lesson.load(self._path)
        lesson, key = self._lesson, image.annotation_id
        if not lesson.start(image.pixels, small):
            return lesson, None
        if self._view is None or self._view[0] != key:
            self._view = key, lesson.view(image.pixels)
        return lesson, self._view[1]

    def _failed(self, exc: BaseException) -> None:
        # Nothing the user asked for: it is in the log, and the number stays away.
        logger.warning("Second look failed: %s", exc)
        self._show_found([])

    def leave(self, image: Shown, labels: np.ndarray, *, keep: bool) -> None:
        """The image is left. Only outlines that were accepted teach anything: half an
        image would say that the other half is background."""
        self._round += 1
        self._timer.stop()
        self._show_found([])
        small = reduced(labels) if keep else None

        def learn() -> None:
            if small is None:
                if self._lesson is not None:
                    self._lesson.forget(image.annotation_id)
                return
            lesson, view = self._read(image, small)
            if view is not None:
                lesson.learn(image.annotation_id, view, small)

        self._worker.run(learn, lambda _: None, self._failed)

    def close_places(self) -> None:
        """Keep the lesson for the next time, and stop."""
        self._timer.stop()

        def keep() -> None:
            if self._lesson is not None and self._lesson.images:
                self._lesson.save(self._path)

        saved = self._worker.run(keep, lambda _: None, lambda _: None)
        saved.exception()  # wait: shutdown would drop it; a failure is in the log
        self._worker.shutdown()

    # --- one place at a time ---------------------------------------------------------------

    def _show_found(self, places: list[Place]) -> None:
        self._seen = places
        self.sift()

    def sift(self) -> None:
        """Leave out what the user has left, and what is suggested as an object: that is
        shown once, as a suggestion."""
        image = self.page.image
        left = [] if image is None else self._left.get(image.annotation_id, [])
        self.found = [
            p
            for p in self.page.not_suggested(self._seen)
            if not any(_same(p, q) for q in left)
        ]
        if self.now is not None:  # fixed, or still there
            self.now = next((p for p in self.found if _same(p, self.now)), None)
        self._tell()

    def next(self) -> None:
        """Go to the next place, after the last one to the first."""
        if not self.found:
            return
        at = self.found.index(self.now) + 1 if self.now in self.found else 0
        self.now = self.found[at % len(self.found)]
        self.page.show_place(self.now)
        self._tell()

    def leave_it(self) -> None:
        """This place is fine as it is: do not come back to it."""
        image, now = self.page.image, self.now
        if image is None or now is None:
            return
        self._left.setdefault(image.annotation_id, []).append(now)
        at = self.found.index(now)
        self.found.remove(now)
        self.now = None
        if at < len(self.found):
            self.now = self.found[at]
            self.page.show_place(self.now)
        self._tell()

    def stop(self) -> None:
        self.now = None
        self._tell()

    def _tell(self) -> None:
        self.setVisible(self.now is not None)
        self.update()
        self.page.tell_places()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        canvas = self.page.canvas
        if self.now is None or canvas.bare:
            return
        p = self.now
        half = 0.75 * p.size
        start = canvas.to_widget(p.y - half, p.x - half)
        stop = canvas.to_widget(p.y + half, p.x + half)
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            # Dark under light, to be seen on any image; pink is for objects.
            for color, width in ((QColor(0, 0, 0, 160), 4.0), (QColor("white"), 1.5)):
                painter.setPen(QPen(color, width))
                painter.drawEllipse(QRectF(start, stop))


def _same(a: Place, b: Place) -> bool:
    return (
        a.kind == b.kind and math.hypot(a.y - b.y, a.x - b.x) < max(a.size, b.size) / 2
    )
