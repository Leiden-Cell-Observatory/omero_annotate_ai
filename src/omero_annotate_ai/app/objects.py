"""The objects of the image on screen, with one undo history for every change.

No Qt: the annotate screen keeps one :class:`Objects` per image and shows its labels.
Clicks, proposals, brush strokes and deletions all go through here, so ``Ctrl+Z``
undoes whatever was done last. A change stores only the pixels it changed (their flat
indices, old and new values), not whole images.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import cv2
import numpy as np
from scipy import ndimage

_LARGEST_ID = 2**31
"""Labels with an ID above this are renumbered, so new IDs always fit in uint32."""


def _whole(labels: np.ndarray) -> None:
    """Refuse values that are no labels (negative, fractional, NaN, infinite)."""
    if labels.dtype.kind == "f" and not (
        np.isfinite(labels).all() and np.array_equal(labels, np.floor(labels))
    ):
        raise ValueError("Labels must be whole numbers, 0 for background")
    if labels.size and labels.min() < 0:
        raise ValueError("Labels must be whole numbers from 0, not negative")


def _as_labels(labels: np.ndarray, largest: int) -> np.ndarray:
    """A uint32 copy in C order, renumbered from 1 when an ID is above ``largest``."""
    _whole(labels)
    if labels.max() > largest:
        values, position = np.unique(labels, return_inverse=True)
        labels = position.reshape(labels.shape) + int(values[0] != 0)
    return np.array(labels, dtype=np.uint32, order="C")


def holes_in(mask: np.ndarray) -> np.ndarray:
    """What cannot be reached from outside ``mask`` (0 and 1)."""
    padded = np.pad(mask, 1)
    cv2.floodFill(padded, None, (0, 0), 1)
    return padded[1:-1, 1:-1] == 0


def one_object(
    mask: np.ndarray,
    at: tuple[int, int] | None = None,
    labels: np.ndarray | None = None,
) -> np.ndarray | None:
    """What of a model's outline would become an object: one piece, without holes and
    outside the objects in ``labels``. The piece at pixel ``at``, else the largest; None
    when there is none. A model leaves specks, which nobody would draw."""
    whole = np.ascontiguousarray(mask).view(np.uint8)
    x, y, width, height = cv2.boundingRect(whole)
    if not width or (at is not None and not mask[at]):
        return None
    box = slice(y, y + height), slice(x, x + width)
    free = np.ones((height, width), bool) if labels is None else labels[box] == 0
    pieces = (mask[box] & free).view(np.uint8)
    n, parts, stats, _ = cv2.connectedComponentsWithStats(pieces, connectivity=4)
    if n < 2:
        return None
    if at is None:
        part = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    elif not (part := int(parts[at[0] - y, at[1] - x])):
        return None
    piece = parts == part
    one = np.zeros(mask.shape, bool)
    one[box] = (piece | holes_in(piece.view(np.uint8))) & free
    return one


@dataclass(frozen=True, slots=True)
class _Change:
    index: np.ndarray  # flat pixel indices
    old: np.ndarray
    new: np.ndarray


class Objects:
    """Labelled objects of one 2D image; label 0 is background."""

    def __init__(
        self, shape: tuple[int, int], labels: np.ndarray | None = None
    ) -> None:
        # Always C-contiguous: every change goes through a flat view of it.
        self._labels = np.zeros(shape, np.uint32)
        if labels is not None:
            self._labels = _as_labels(self._fitting(labels), _LARGEST_ID)
        self._undo: list[_Change] = []
        self._redo: list[_Change] = []
        self._next = int(self._labels.max()) + 1
        # Pixels per object, kept up to date with every change: counting them again
        # takes most of a second on a large image.
        ids, sizes = np.unique(self._labels, return_counts=True)
        self._sizes = dict(zip(ids.tolist(), sizes.tolist(), strict=True))
        self._sizes.pop(0, None)

    @property
    def labels(self) -> np.ndarray:
        """The label image, read-only (copy it to keep it)."""
        view = self._labels.view()
        view.flags.writeable = False
        return view

    @property
    def shape(self) -> tuple[int, int]:
        return self._labels.shape  # type: ignore[return-value]

    @property
    def count(self) -> int:
        """Number of objects (distinct non-zero labels)."""
        return len(self._sizes)

    @property
    def sizes(self) -> Mapping[int, int]:
        """The objects by ID, with how many pixels each has."""
        return MappingProxyType(self._sizes)

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def at(self, y: int, x: int) -> int:
        """The object at a pixel; 0 on background or outside the image."""
        height, width = self._labels.shape
        if 0 <= y < height and 0 <= x < width:
            return int(self._labels[y, x])
        return 0

    # --- changes ----------------------------------------------------------------

    def add(self, mask: np.ndarray) -> int:
        """Add ``mask`` as a new object where there is none yet; returns its ID, or 0
        when nothing of it is on background. Never overwrites another object."""
        index = np.flatnonzero(self._mask(mask) & (self._labels == 0))
        if index.size == 0:
            return 0
        object_id = self._new_id()
        self._apply(index, np.full(index.size, object_id, np.uint32))
        return object_id

    def cut(self, object_id: int, mask: np.ndarray) -> None:
        """Cut ``mask`` out of object ``object_id`` (Alt-click); it keeps its ID."""
        if object_id == 0:
            return
        index = np.flatnonzero(self._mask(mask) & (self._labels == object_id))
        self._apply(index, np.zeros(index.size, np.uint32))

    def remove(self, object_id: int) -> None:
        """Delete one object."""
        if object_id == 0:
            return
        index = np.flatnonzero(self._labels == object_id)
        self._apply(index, np.zeros(index.size, np.uint32))

    def add_proposal(self, labels: np.ndarray, min_free: float = 0.5) -> int:
        """Add a model's objects where there are none: an object is skipped when less
        than ``min_free`` of it lies on background, else its free part is added.
        Returns the number added; one undo removes them all."""
        # find_objects makes a list as long as the largest ID.
        labels = _as_labels(self._fitting(labels), largest=2**20)
        width = self._labels.shape[1]
        indices: list[np.ndarray] = []
        values: list[np.ndarray] = []
        next_id = self._next
        for value, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            obj = labels[box] == value
            free = obj & (self._labels[box] == 0)
            n_obj, n_free = int(obj.sum()), int(free.sum())
            if n_free == 0 or n_free < min_free * n_obj:
                continue
            ys, xs = np.nonzero(free)
            indices.append((ys + box[0].start) * width + xs + box[1].start)
            values.append(np.full(ys.size, next_id, np.uint32))
            next_id += 1
        if not indices:
            return 0
        self._next = next_id
        self._apply(np.concatenate(indices), np.concatenate(values))
        return len(indices)

    def record_stroke(self, before: np.ndarray, after: np.ndarray) -> None:
        """Take over a brush or erase stroke drawn on a copy of the labels: the
        pixels that differ between ``before`` and ``after``."""
        before, after = self._fitting(before), self._fitting(after)
        index = np.flatnonzero(before != after)
        new = after.ravel()[index]
        _whole(new)
        new = new.astype(np.uint32)
        if new.size:
            self._next = max(self._next, int(new.max()) + 1)
        self._apply(index, new)

    def new_id(self) -> int:
        """An ID no object has: for the brush to paint a new object with."""
        return self._next

    def undo(self) -> None:
        if not self._undo:
            return
        change = self._undo.pop()
        self._write(change.index, change.new, change.old)
        self._redo.append(change)

    def redo(self) -> None:
        if not self._redo:
            return
        change = self._redo.pop()
        self._write(change.index, change.old, change.new)
        self._undo.append(change)

    # --- helpers ----------------------------------------------------------------

    def _fitting(self, array: np.ndarray) -> np.ndarray:
        """``array`` if it has this image's shape (never broadcast)."""
        array = np.asarray(array)
        if array.shape != self._labels.shape:
            raise ValueError(
                f"An array of shape {array.shape} does not fit this image of shape "
                f"{self._labels.shape}"
            )
        return array

    def _mask(self, mask: np.ndarray) -> np.ndarray:
        return self._fitting(mask).astype(bool)

    def _new_id(self) -> int:
        object_id = self._next
        self._next += 1
        return object_id

    def _apply(self, index: np.ndarray, new: np.ndarray) -> None:
        flat = self._labels.ravel()
        keep = flat[index] != new
        index, new = index[keep], new[keep]
        if index.size == 0:
            return
        old = flat[index].copy()
        self._undo.append(_Change(index, old, new))
        self._redo.clear()
        self._write(index, old, new)

    def _write(self, index: np.ndarray, old: np.ndarray, new: np.ndarray) -> None:
        self._labels.ravel()[index] = new
        for values, sign in ((old, -1), (new, 1)):
            for value, n in zip(*np.unique(values, return_counts=True), strict=True):
                if value:
                    left = self._sizes.pop(int(value), 0) + sign * int(n)
                    if left:
                        self._sizes[int(value)] = left
