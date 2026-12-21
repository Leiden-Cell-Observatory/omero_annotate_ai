"""The objects of the image on screen, with one undo history for every change.

No Qt: the annotate screen keeps one :class:`Objects` per image and shows its labels.
Clicks, proposals, brush strokes and deletions all go through here, so ``Ctrl+Z``
undoes whatever was done last. A change stores only the pixels it changed (their flat
indices, old and new values), not whole images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage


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
        if labels is not None and labels.shape != shape:
            raise ValueError(f"Labels of shape {labels.shape} for an image of {shape}")
        self._labels = (
            np.zeros(shape, np.uint32)
            if labels is None
            else np.asarray(labels).astype(np.uint32, copy=True)
        )
        self._undo: list[_Change] = []
        self._redo: list[_Change] = []
        self._next = int(self._labels.max()) + 1
        self._count: int | None = None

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
        if self._count is None:
            self._count = int(np.count_nonzero(np.unique(self._labels)))
        return self._count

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
        index = np.flatnonzero(np.asarray(mask, bool) & (self._labels == 0))
        if index.size == 0:
            return 0
        object_id = self._new_id()
        self._apply(index, np.full(index.size, object_id, np.uint32))
        return object_id

    def cut(self, object_id: int, mask: np.ndarray) -> None:
        """Cut ``mask`` out of object ``object_id`` (Alt-click); it keeps its ID."""
        if object_id == 0:
            return
        index = np.flatnonzero(np.asarray(mask, bool) & (self._labels == object_id))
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
        labels = np.asarray(labels)
        if labels.shape != self._labels.shape:
            raise ValueError(
                f"Proposal of shape {labels.shape} for an image of {self.shape}"
            )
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
        index = np.flatnonzero(np.asarray(before) != np.asarray(after))
        new = np.asarray(after).ravel()[index].astype(np.uint32)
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
        self._labels.ravel()[change.index] = change.old
        self._redo.append(change)
        self._count = None

    def redo(self) -> None:
        if not self._redo:
            return
        change = self._redo.pop()
        self._labels.ravel()[change.index] = change.new
        self._undo.append(change)
        self._count = None

    # --- helpers ----------------------------------------------------------------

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
        self._undo.append(_Change(index, flat[index].copy(), new))
        self._redo.clear()
        flat[index] = new
        self._count = None
