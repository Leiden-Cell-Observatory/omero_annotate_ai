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


class Proposal:
    """The objects in a label image of a model. Finding their pixels takes most of a
    second on a large image, so make it on a worker."""

    def __init__(self, labels: np.ndarray) -> None:
        # The counts are as long as the largest ID.
        flat = _as_labels(np.asarray(labels), largest=2**20).ravel()
        self.shape = labels.shape
        self.index = np.flatnonzero(flat)
        self.ids = flat[self.index]
        self.sizes = np.bincount(self.ids, minlength=1)


@dataclass(frozen=True, slots=True)
class _Change:
    index: np.ndarray  # flat pixel indices
    old: np.ndarray
    new: np.ndarray
    grown: dict[int, int]
    """The objects it changes, and by how many pixels."""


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
        self._sizes: dict[int, int] = {}
        if labels is not None:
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

    def add_proposal(self, proposal: Proposal, min_free: float = 0.5) -> int:
        """Add a model's objects where there are none: an object is skipped when less
        than ``min_free`` of it lies on background, else its free part is added.
        Returns the number added; one undo removes them all."""
        self._check_shape(proposal.shape)
        index, ids, n_free = proposal.index, proposal.ids, proposal.sizes
        free = self._labels.ravel()[index] == 0
        if not free.all():
            n_free = np.bincount(ids[free], minlength=n_free.size)
            added = n_free >= min_free * proposal.sizes
            free &= added[ids]
            index, ids, n_free = index[free], ids[free], n_free * added
        if not index.size:
            return 0
        added = np.flatnonzero(n_free)
        new_ids = np.zeros(n_free.size, np.uint32)
        new_ids[added] = np.arange(self._next, self._next + added.size)
        self._next += added.size
        grown = dict(zip(new_ids[added].tolist(), n_free[added].tolist(), strict=True))
        old = np.zeros(index.size, np.uint32)
        self._do(_Change(index, old, new_ids[ids], grown))
        return added.size

    def record_stroke(self, before: np.ndarray, after: np.ndarray) -> None:
        """Take over a brush or erase stroke drawn on a copy of the labels: the
        pixels that differ between ``before`` and ``after``."""
        before, after = self._fitting(before), self._fitting(after)
        index = np.flatnonzero((before != after) & (after != self._labels))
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
        self._write(change, back=True)
        self._redo.append(change)

    def redo(self) -> None:
        if not self._redo:
            return
        change = self._redo.pop()
        self._write(change)
        self._undo.append(change)

    # --- helpers ----------------------------------------------------------------

    def _fitting(self, array: np.ndarray) -> np.ndarray:
        """``array`` if it has this image's shape (never broadcast)."""
        array = np.asarray(array)
        self._check_shape(array.shape)
        return array

    def _check_shape(self, shape: tuple[int, ...]) -> None:
        if shape != self._labels.shape:
            raise ValueError(
                f"An array of shape {shape} does not fit this image of shape "
                f"{self._labels.shape}"
            )

    def _mask(self, mask: np.ndarray) -> np.ndarray:
        return self._fitting(mask).astype(bool)

    def _new_id(self) -> int:
        object_id = self._next
        self._next += 1
        return object_id

    def _apply(self, index: np.ndarray, new: np.ndarray) -> None:
        """Give the pixels at ``index`` other values than they have."""
        if index.size == 0:
            return
        old = self._labels.ravel()[index]
        grown: dict[int, int] = {}
        for values, sign in ((old, -1), (new, 1)):
            for value, n in zip(*np.unique(values, return_counts=True), strict=True):
                if value:
                    grown[int(value)] = grown.get(int(value), 0) + sign * int(n)
        self._do(_Change(index, old, new, grown))

    def _do(self, change: _Change) -> None:
        self._undo.append(change)
        self._redo.clear()
        self._write(change)

    def _write(self, change: _Change, back: bool = False) -> None:
        self._labels.ravel()[change.index] = change.old if back else change.new
        for object_id, n in change.grown.items():
            left = self._sizes.pop(object_id, 0) + (-n if back else n)
            if left:
                self._sizes[object_id] = left
