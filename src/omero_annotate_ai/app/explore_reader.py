# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Reads what the explore page needs on the IO worker, the most wanted first.

The page says what it wants each time it scrolls; the list replaces the one before, so
what was scrolled past is never read. At most one short job waits in the worker's queue,
so opening an image comes after one of those and not after hundreds.
"""

from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

from qtpy.QtCore import QObject, Signal

from ..errors import ConnectionFailed
from ..rows import Row
from .explore_cache import (
    SLICE_SECONDS,
    Thumb,
    count_objects,
    load_cuts,
    load_objects,
    load_thumb,
    sharp_thumb,
)

logger = logging.getLogger(__name__)

KEEP = 200
"""Thumbnails kept in memory; the rest is read again from the cache."""
CHECK_SECONDS = 60
"""How often the connection is checked while images are read from OMERO."""

_READ: dict[str, Callable[[Any, Row], Any]] = {
    "sharp": sharp_thumb,
    "thumb": load_thumb,
    "cuts": load_cuts,
    "objects": load_objects,
}
"""Everything there is to read of an image, the most urgent first."""

Made = tuple[str, str, Any]
"""What was read of which image, and the result or the error."""


class Reader(QObject):
    thumb = Signal(str)  # it is in :meth:`get`
    sharp = Signal(str, object)  # a Thumb in the detail of the larger preview
    cuts = Signal(str, object)  # the cut-outs of its objects (none: unreadable)
    objects = Signal(str, object)  # its UnitObjects, or why they were not measured
    counted = Signal()  # more rows have their ``n_objects``
    failed = Signal(str, object)  # no thumbnail, or no sharper one
    stopped = Signal(object)  # no connection: nothing more until something is wanted

    def __init__(self, ts: Any, run_io: Callable[..., Any]) -> None:
        super().__init__()
        self._ts = ts
        self._run_io = run_io  # Worker.run
        self._lock = threading.Lock()
        self._wanted: dict[str, list[Row]] = {kind: [] for kind in _READ}
        self._reading: set[tuple[str, str]] = set()
        self._uncounted: list[Row] = []
        self._busy = False
        self._closed = False
        self._thumbs: OrderedDict[str, Thumb] = OrderedDict()
        self._broken: set[str] = set()
        self._checked = 0.0  # when the connection was last known to work

    def get(self, annotation_id: str) -> Thumb | None:
        thumb = self._thumbs.get(annotation_id)
        if thumb is not None:
            self._thumbs.move_to_end(annotation_id)
        return thumb

    def is_broken(self, annotation_id: str) -> bool:
        return annotation_id in self._broken

    @property
    def pending(self) -> bool:
        """Whether something wanted is still to come."""
        return self._busy or self.counting or any(self._wanted.values())

    @property
    def counting(self) -> bool:
        return bool(self._uncounted)

    # --- what the page wants ----------------------------------------------------------

    def want_thumbs(self, rows: Sequence[Row]) -> None:
        """Thumbnails of these, in this order."""
        self._want(
            "thumb",
            [
                r
                for r in rows
                if r.annotation_id not in self._thumbs
                and r.annotation_id not in self._broken
            ],
        )

    def want_sharp(self, row: Row | None) -> None:
        """This image for the preview before anything else (None: no longer)."""
        self._want("sharp", [] if row is None else [row])

    def want_cuts(self, rows: Sequence[Row]) -> None:
        self._want("cuts", rows)

    def measure(self, rows: Sequence[Row]) -> None:
        """Measure the objects of all of these, behind everything on screen."""
        self._want("objects", rows)

    def count(self, rows: Sequence[Row]) -> None:
        """Fill in ``n_objects`` of those that lack it, when nothing else is wanted."""
        self._uncounted = [
            r for r in rows if r.processed and not r.excluded and r.n_objects is None
        ]
        self._next()

    def forget(self, annotation_ids: Sequence[str]) -> None:
        """Drop these from memory, and try unreadable ones again."""
        self._broken.clear()
        for key in annotation_ids:
            self._thumbs.pop(key, None)

    def close(self) -> None:
        self._closed = True
        with self._lock:
            self._wanted = {kind: [] for kind in _READ}

    # --- reading ----------------------------------------------------------------------

    def _want(self, kind: str, rows: Sequence[Row]) -> None:
        with self._lock:
            self._wanted[kind] = [
                r for r in rows if (kind, r.annotation_id) not in self._reading
            ]
        self._next()

    def _next(self) -> None:
        if self._busy or self._closed:
            return
        if self._uncounted or any(self._wanted.values()):
            self._busy = True
            self._run_io(self._work, self._worked, self._lost)

    def _take(self) -> tuple[str, Row] | None:
        with self._lock:
            for kind, rows in self._wanted.items():
                if rows:
                    row = rows.pop(0)
                    self._reading.add((kind, row.annotation_id))
                    return kind, row
        return None

    def _work(self) -> tuple[list[Made], BaseException | None]:
        """On the IO thread: what is wanted now, for a moment."""
        made: list[Made] = []
        until = time.monotonic() + SLICE_SECONDS
        try:
            if not self._ts.is_local and (
                time.monotonic() - self._checked > CHECK_SECONDS
            ):
                self._ts.ensure_connected()
                self._checked = time.monotonic()
            while not self._closed and time.monotonic() < until:
                task = self._take()
                if task is None:
                    break
                kind, row = task
                try:
                    result = _READ[kind](self._ts, row)
                except ConnectionFailed:
                    raise
                except Exception as exc:  # noqa: BLE001 - one bad image, not all
                    logger.warning("%s of %s", kind, row.annotation_id, exc_info=True)
                    result = exc
                    self._checked = 0.0  # perhaps the connection: look before the next
                made.append((kind, row.annotation_id, result))
            if not made and not self._closed:
                self._uncounted = count_objects(self._ts, self._uncounted)
        except ConnectionFailed as exc:
            return made, exc
        return made, None

    def _worked(self, result: tuple[list[Made], BaseException | None]) -> None:
        made, lost = result
        self._busy = False
        self._reading.clear()
        if self._closed:
            return
        for kind, annotation_id, thing in made:
            bad = isinstance(thing, Exception)
            if kind == "objects":
                self.objects.emit(annotation_id, thing)
            elif kind == "cuts":
                self.cuts.emit(annotation_id, [] if bad else thing)
            elif bad:
                if kind == "thumb":
                    self._broken.add(annotation_id)
                self.failed.emit(annotation_id, thing)
            elif kind == "sharp":
                self.sharp.emit(annotation_id, thing)
            else:
                self._thumbs[annotation_id] = thing
                self.thumb.emit(annotation_id)
        while len(self._thumbs) > KEEP:
            self._thumbs.popitem(last=False)
        if not made:
            self.counted.emit()
        if lost is not None:
            self._lost(lost)
        else:
            self._next()

    def _lost(self, exc: BaseException) -> None:
        self._busy = False
        self._reading.clear()
        if not self._closed:
            self._uncounted = []
            for rows in self._wanted.values():
                rows.clear()
            self.stopped.emit(exc)
