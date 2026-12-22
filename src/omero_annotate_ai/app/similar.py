"""Where are more objects like the ones already outlined? No Qt, no model.

:class:`Likeness` remembers what the outlined objects of a set look like: a small
picture of the average one, their sizes and how much they stand out. With that it
points at places in an image (:meth:`Likeness.places`) for micro-SAM to outline, and
judges the outlines that come back (:meth:`Likeness.fits`). :class:`Suggesting` does
this for the images of a set, one short question to micro-SAM at a time. It only ever
proposes: the outlines are micro-SAM's, and the user keeps or drops them.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Set
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from scipy import ndimage

from .models import Prompt
from .objects import one_object
from .tiles import tile_at

if TYPE_CHECKING:
    from .loop import Shown

ENOUGH = 3
"""Objects to have seen before anything is proposed: two can both be exceptions."""
REMEMBERED = 60
"""The objects seen last; a set changes from plate to plate."""
MOST = 150
"""Places to look at in one image."""
FREE = 0.8
"""A suggestion has at least this share of its pixels outside other objects."""

_RADIUS = 8  # an average object's, in pixels of the reduced image and the picture
_REACH = 13  # half the side of the picture: the object and what is around it
_SCALES = (0.75, 1.0, 1.35)
_LOWEST_SCORE = 0.4  # correlation with the average picture, 1: identical


@dataclass(frozen=True, slots=True, eq=False)
class Suggestion:
    """An outline nobody has kept yet: ``mask`` within ``box`` of the image."""

    box: tuple[slice, slice]
    mask: np.ndarray

    def free(self, labels: np.ndarray) -> float:
        """How much of it (0 to 1) has no object in ``labels`` yet."""
        return float(np.count_nonzero(self.mask & (labels[self.box] == 0))) / float(
            self.mask.sum()
        )

    def whole(self, shape: tuple[int, int]) -> np.ndarray:
        """The mask in an image of ``shape``."""
        mask = np.zeros(shape, bool)
        mask[self.box] = self.mask
        return mask

    def overlap(self, other: Suggestion) -> int:
        """How many pixels it shares with ``other``."""
        rows, columns = (
            slice(max(a.start, b.start), min(a.stop, b.stop))
            for a, b in zip(self.box, other.box, strict=True)
        )
        if rows.start >= rows.stop or columns.start >= columns.stop:
            return 0
        a, b = (
            one.mask[
                rows.start - one.box[0].start : rows.stop - one.box[0].start,
                columns.start - one.box[1].start : columns.stop - one.box[1].start,
            ]
            for one in (self, other)
        )
        return int(np.count_nonzero(a & b))


@dataclass(slots=True, eq=False)
class Suggested:
    """The suggestions for one image."""

    places: list[tuple[int, int]] | None = None  # to ask micro-SAM about; None: look
    found: list[Suggestion] = field(default_factory=list[Suggestion])
    refused: list[Suggestion] = field(default_factory=list[Suggestion])
    own: bool = False  # looked for with this image's own objects

    def add(self, one: Suggestion) -> bool:
        """Add ``one`` unless it is an object found before, or a part or clump of some."""
        size = int(one.mask.sum())
        for other in self.found:
            if one.overlap(other) > (1 - FREE) * min(size, int(other.mask.sum())):
                return False
        self.found.append(one)
        return True

    def at(self, y: int, x: int) -> Suggestion | None:
        for one in self.found:
            rows, columns = one.box
            inside = rows.start <= y < rows.stop and columns.start <= x < columns.stop
            if inside and one.mask[y - rows.start, x - columns.start]:
                return one
        return None

    def refuse(self, one: Suggestion) -> None:
        """The user says that this is no object."""
        self.found.remove(one)
        self.refused.append(one)

    def drop(self) -> None:
        """No more suggestions here."""
        self.found, self.places, self.own = [], [], True

    def covers(self, places: np.ndarray) -> np.ndarray:
        """Which of ``places`` (one row ``y, x, size`` each) have been suggested as an
        object. All at once: a full image has thousands, looked at on every move."""
        boxes = [one.box for one in (*self.found, *self.refused)]
        middles = [[(side.start + side.stop) / 2 for side in box] for box in boxes]
        away = places[:, None, :2] - np.reshape(middles, (-1, 2))
        return (np.hypot(*away.T) < places[:, 2] / 2).any(axis=0)

    def waiting(self, labels: np.ndarray) -> list[Suggestion]:
        """Those not kept, nor outlined otherwise."""
        return [one for one in self.found if one.free(labels) >= FREE]


@dataclass(frozen=True, slots=True)
class _Seen:
    picture: np.ndarray  # normalised, the object in the middle
    area: int
    contrast: float  # its brightness against its surroundings, in the image's noise


class Likeness:
    """What the outlined objects of a set have in common."""

    def __init__(self) -> None:
        self._seen: deque[_Seen] = deque(maxlen=REMEMBERED)

    @property
    def enough(self) -> bool:
        return len(self._seen) >= ENOUGH

    def learn(self, pixels: np.ndarray, labels: np.ndarray) -> None:
        """Look at the objects of an image the user has finished (or begun)."""
        boxes = ndimage.find_objects(labels.astype(np.int32))
        found = [(i, box) for i, box in enumerate(boxes, start=1) if box is not None]
        for object_id, (rows, columns) in found[-REMEMBERED:]:
            if min(rows.stop - rows.start, columns.stop - columns.start) < 3:
                continue
            box = rows, columns
            seen = _look(pixels, Suggestion(box, labels[box] == object_id))
            if seen is not None:
                self._seen.append(seen)

    def places(self, pixels: np.ndarray, taken: np.ndarray) -> list[tuple[int, int]]:
        """Pixels (y, x) that may lie in such an object outside ``taken``, best first."""
        if not self.enough:
            return []
        radius = float(np.median([np.sqrt(s.area / np.pi) for s in self._seen]))
        small = _reduced(pixels, _RADIUS / radius)
        average = np.mean([s.picture for s in self._seen], axis=0)
        # An object can lie any way round.
        turns = [np.rot90(m, k) for m in (average, average[::-1]) for k in range(4)]
        average = np.mean(turns, axis=0).astype(np.float32)
        best = np.full(small.shape, -1.0, np.float32)
        for scale in _SCALES:
            side = 2 * round(_REACH * scale) + 1
            template = cv2.resize(average, (side, side), interpolation=cv2.INTER_AREA)
            around = side // 2
            padded = cv2.copyMakeBorder(
                small, around, around, around, around, cv2.BORDER_REFLECT
            )
            match = cv2.matchTemplate(padded, template, cv2.TM_CCOEFF_NORMED)
            np.maximum(best, np.nan_to_num(match, nan=-1.0, posinf=-1.0), out=best)
        reach = np.ones((2 * (_RADIUS // 2) + 1,) * 2, np.uint8)
        peaks = (best == cv2.dilate(best, reach)) & (best >= _LOWEST_SCORE)
        ys, xs = np.nonzero(peaks)
        order = np.argsort(-best[ys, xs])[:MOST]
        factor_y, factor_x = (
            n / m for n, m in zip(pixels.shape, small.shape, strict=True)
        )
        found = [
            (int((ys[i] + 0.5) * factor_y), int((xs[i] + 0.5) * factor_x))
            for i in order
        ]
        return [at for at in found if not taken[at]]

    def fits(self, pixels: np.ndarray, mask: np.ndarray) -> Suggestion | None:
        """``mask`` as a suggestion if it is about as large, and stands out about as
        much, as the objects seen so far."""
        x, y, width, height = cv2.boundingRect(mask.view(np.uint8))
        if min(width, height) < 3:
            return None
        box = slice(y, y + height), slice(x, x + width)
        suggestion = Suggestion(box, mask[box].copy())
        areas = [s.area for s in self._seen]
        if not min(areas) / 2 <= suggestion.mask.sum() <= max(areas) * 2:
            return None
        seen = _look(pixels, suggestion)
        usual = float(np.median([s.contrast for s in self._seen]))
        if seen is None or seen.contrast * np.sign(usual) < abs(usual) / 3:
            return None
        return suggestion


Step = tuple[Callable[[], Any], Callable[[Any], None]]
"""Work for the compute worker, and what to do with its answer on the GUI thread."""


class Suggesting:
    """Objects like the ones kept, for every image of a set."""

    def __init__(self) -> None:
        self._likeness = Likeness()  # used on the compute worker
        self._images: dict[str, Suggested] = {}

    def on(self, key: str) -> Suggested:
        return self._images.setdefault(key, Suggested())

    def forget(self, key: str) -> None:
        self._images.pop(key, None)

    def learn(self, pixels: np.ndarray, labels: np.ndarray) -> None:
        """Take over the objects of a finished image; on the compute worker."""
        self._likeness.learn(pixels, labels)

    def _asks_own(self, suggested: Suggested, count: int) -> bool:
        """Whether an image's own objects are asked: others say nothing about it, as
        they look different from those of the images before."""
        silent = suggested.places == [] and not suggested.found
        silent |= not self._likeness.enough
        return silent and not suggested.own and count >= ENOUGH

    def expects(self, key: str, count: int) -> bool:
        """Whether more may be suggested on an image with ``count`` objects."""
        suggested = self.on(key)
        if suggested.places is None:
            return self._likeness.enough or count >= ENOUGH
        return bool(suggested.places) or self._asks_own(suggested, count)

    def step(
        self,
        image: Shown,
        labels: np.ndarray,
        count: int,
        read: Set[int],
        outline: Callable[[Shown, Prompt], np.ndarray],
    ) -> Step | None:
        """The next step towards the objects of ``image``, which has ``count`` objects
        now. micro-SAM can answer on the tiles in ``read``. None: nothing to do."""
        if not read:
            return None
        pixels, likeness = image.pixels, self._likeness
        suggested = self.on(image.annotation_id)
        own = self._asks_own(suggested, count)
        if own:
            suggested.own, suggested.places = True, None
        if suggested.places is None:
            if not likeness.enough and not own:
                return None
            objects = labels.copy()  # the user goes on meanwhile

            def look() -> list[tuple[int, int]]:
                if own:
                    likeness.learn(pixels, objects)
                return likeness.places(pixels, objects != 0)

            def looked(places: list[tuple[int, int]] | None) -> None:
                suggested.places = places or []

            suggested.places = []  # not twice
            return look, looked
        for at in list(suggested.places):
            if tile_at(pixels.shape, *at).number not in read:
                continue
            suggested.places.remove(at)
            if labels[at] or suggested.at(*at) is not None:
                continue

            def ask(at: tuple[int, int] = at) -> Suggestion | None:
                mask = one_object(outline(image, Prompt(((*at, True),))), at)
                return None if mask is None else likeness.fits(pixels, mask)

            def asked(one: Suggestion | None) -> None:
                if one is not None:
                    suggested.add(one)

            return ask, asked
        return None


def _reduced(pixels: np.ndarray, factor: float) -> np.ndarray:
    """The image with an average object ``_RADIUS`` pixels large."""
    height, width = pixels.shape
    size = max(1, round(width * factor)), max(1, round(height * factor))
    how = cv2.INTER_AREA if factor < 1 else cv2.INTER_LINEAR
    return cv2.resize(pixels.astype(np.float32), size, interpolation=how)


def _look(pixels: np.ndarray, one: Suggestion) -> _Seen | None:
    """What an object looks like, with some of what is around it."""
    (rows, columns), area = one.box, int(one.mask.sum())
    ys, xs = np.nonzero(one.mask)
    middle_y, middle_x = rows.start + ys.mean(), columns.start + xs.mean()
    half = max(2.0, np.sqrt(area / np.pi) * _REACH / _RADIUS)
    side = 2 * _REACH + 1
    around = 2 * half / side
    move = np.array(
        [[around, 0, middle_x - half], [0, around, middle_y - half]], np.float32
    )
    flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
    top = max(0, min(rows.start, int(middle_y - 2 * half)))
    left = max(0, min(columns.start, int(middle_x - 2 * half)))
    bottom = max(rows.stop, int(middle_y + 2 * half) + 1)
    right = max(columns.stop, int(middle_x + 2 * half) + 1)
    part = pixels[top:bottom, left:right]
    part = part.astype(np.float32)
    move[:, 2] -= (left, top)
    blurred = cv2.GaussianBlur(part, (0, 0), max(0.5, around / 2))
    picture = cv2.warpAffine(
        blurred, move, (side, side), flags=flags, borderMode=cv2.BORDER_REFLECT
    )
    spread = float(part.std())
    if spread == 0:
        return None
    inside = np.zeros(part.shape, np.uint8)
    place = (
        slice(rows.start - top, rows.stop - top),
        slice(columns.start - left, columns.stop - left),
    )
    inside[place] = one.mask
    ring = cv2.dilate(
        inside, np.ones((3, 3), np.uint8), iterations=max(2, int(half / 3))
    )
    ring = (ring > 0) & (inside == 0)
    if not ring.any():
        return None
    contrast = float(part[inside > 0].mean() - part[ring].mean()) / spread
    return _Seen((picture - picture.mean()) / (picture.std() + 1e-6), area, contrast)
