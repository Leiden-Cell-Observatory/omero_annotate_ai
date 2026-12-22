"""A second look at the outlines of an image: what is missing, and what does not fit.

A model that is trained on outlines learns two things from every pixel: this is an
object, this is not. Here the same is done on a very small scale, in a fraction of a
second: :class:`Lesson` counts how pixels inside and outside the outlines look (grey
value, grey value of the surroundings, roughness), in this image and in the ones
before it. Where that lesson says "object" and the outlines say "background", or the
other way around, they contradict each other, and :func:`look` returns the place.

It has no opinion of its own on what an object is: it only knows the outlines it was
given. So it finds a forgotten object, but not one of a kind that was never outlined,
and it follows the user's rule, whatever that is. No Qt, no trained model.

Outlines are handed over reduced (:func:`reduced`), everything else is done from there.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import cv2
import numpy as np
from scipy import ndimage

from ..bundle import atomic_write

SIDE = 800
"""Longest side in pixels at which an image is looked at; larger ones are reduced."""
BINS = 14
ENOUGH = 3
"""Objects to learn from before anything is said."""
OWN = 4.0
"""How much more an outline in this image counts than one in an earlier image."""

Kind = Literal["missing", "two", "wide", "short"]
_Array = np.ndarray


@dataclass(frozen=True, slots=True)
class Place:
    """Somewhere to look at. ``y, x`` is its middle and ``size`` its width, in image
    pixels; ``object_id`` is 0 for an object without outline."""

    kind: Kind
    y: float
    x: float
    size: float
    object_id: int = 0


@dataclass(frozen=True, slots=True)
class View:
    """An image, reduced, with how each of its pixels looks as a number (a cell of the
    table in :class:`Lesson`)."""

    scale: float  # reduced pixels per image pixel
    looks: _Array


@dataclass(frozen=True, slots=True)
class Evidence:
    """How pixels look inside and outside the outlines of one image, and how large
    its objects are."""

    inside: _Array
    outside: _Array
    radii: _Array  # of the largest circle in each object, in image pixels


@dataclass(slots=True)
class Lesson:
    """What the outlines of a set say so far, image by image.

    Grey values are compared between images as they were stored, over the grey range
    of the first image."""

    radius: float = 0.0  # typical, in image pixels
    low: float = 0.0
    high: float = 1.0
    images: dict[str, Evidence] = field(default_factory=dict[str, Evidence])

    @property
    def objects(self) -> int:
        return sum(len(e.radii) for e in self.images.values())

    def view(self, pixels: _Array) -> View:
        """Prepare an image; needs :meth:`start` first."""
        scale = _scale(pixels)
        grey = pixels.astype(np.float32)
        if scale < 1:
            size = _size(pixels)[::-1]
            grey = cv2.resize(grey, size, interpolation=cv2.INTER_AREA)
        grey = np.nan_to_num((grey - self.low) / (self.high - self.low))
        r = max(self.radius * scale, 2.0)
        fine = _blur(grey, max(0.8, r / 8))
        coarse = _blur(grey, r / 1.5)
        rough = np.sqrt(np.maximum(_blur((grey - fine) ** 2, max(1.0, r / 4)), 0))
        looks = _bin(fine) * BINS * BINS + _bin(coarse) * BINS + _bin(rough * 5)
        return View(scale, looks)

    def start(self, pixels: _Array, small: _Array) -> bool:
        """Fix the grey range and the typical size, from the first image with enough
        outlines. False: there are too few yet."""
        if self.radius:
            return True
        radii = _radii(small) / _scale(pixels)
        if len(radii) < ENOUGH:
            return False
        step = max(1, int(np.sqrt(pixels.size / 1e6)))
        low, high = np.nanpercentile(pixels[::step, ::step], (0.5, 99.8))
        self.low, self.high = float(low), float(max(high, low + 1e-6))
        self.radius = float(np.median(radii))
        return True

    def learn(self, key: str, view: View, small: _Array) -> None:
        """Take over the outlines of an image, in place of its earlier ones."""
        inside = small != 0
        n = BINS**3
        found = np.bincount(view.looks[inside], minlength=n)
        rest = np.bincount(view.looks[~inside], minlength=n)
        self.images[key] = Evidence(found, rest, _radii(small) / view.scale)

    def forget(self, key: str) -> None:
        self.images.pop(key, None)

    def save(self, path: Path) -> None:
        """Keep the lesson, so that tomorrow's outlines are compared with today's."""
        arrays: dict[str, _Array] = {
            "scale": np.array([self.radius, self.low, self.high]),
            "keys": np.array(list(self.images)),
        }
        for n, seen in enumerate(self.images.values()):
            arrays[f"inside{n}"] = seen.inside
            arrays[f"outside{n}"] = seen.outside
            arrays[f"radii{n}"] = seen.radii

        def write(temp: Path) -> None:
            with temp.open("wb") as file:
                np.savez_compressed(file, **arrays)  # type: ignore[arg-type]

        atomic_write(path, write)

    @classmethod
    def load(cls, path: Path) -> Lesson:
        """The lesson kept in ``path``; an empty one if there is none to use."""
        try:
            with np.load(path, allow_pickle=False) as kept:
                radius, low, high = (float(v) for v in kept["scale"])
                seen = {
                    str(key): Evidence(
                        kept[f"inside{n}"], kept[f"outside{n}"], kept[f"radii{n}"]
                    )
                    for n, key in enumerate(kept["keys"])
                }
        except (OSError, ValueError, KeyError, EOFError, BadZipFile):
            return cls()
        if any(len(e.inside) != BINS**3 for e in seen.values()):
            return cls()
        return cls(radius, low, high, seen)

    def says_object(self, view: View, key: str, times: int) -> _Array:
        """Per pixel whether it lies in an object, by all outlines so far. ``times``:
        see :func:`_spread`."""
        inside = np.zeros(BINS**3)
        outside = np.zeros(BINS**3)
        for name, seen in self.images.items():
            weight = len(seen.radii) * (OWN if name == key else 1.0)
            if not weight:
                continue
            inside += weight * seen.inside / max(seen.inside.sum(), 1)
            outside += weight * seen.outside / max(seen.outside.sum(), 1)
        inside, outside = _spread(inside, times), _spread(outside, times)
        doubt = 1e-4 * (inside.sum() + outside.sum())  # what was never seen: no object
        chance = inside / (inside + outside + doubt)
        return _blur(chance[view.looks].astype(np.float32), 1.0) > 0.5


def reduced(labels: _Array) -> _Array:
    """The outlines of an image at the size at which it is looked at (a copy)."""
    height, width = _size(labels)
    rows = ((np.arange(height) + 0.5) * labels.shape[0] / height).astype(int)
    columns = ((np.arange(width) + 0.5) * labels.shape[1] / width).astype(int)
    return labels[np.ix_(rows, columns)].astype(np.int32)


def look(
    lesson: Lesson,
    key: str,
    view: View,
    small: _Array,
    wanted: Callable[[], bool] = lambda: True,
) -> list[Place]:
    """Where the outlines of an image contradict the lesson: missing objects first.
    Gives up, with no places, when it is not ``wanted`` any more: thousands of objects
    take many seconds."""
    lesson.learn(key, view, small)
    if lesson.objects < ENOUGH:
        return []
    misfits = _misfits(lesson, view, small, lesson.says_object(view, key, 1), wanted)
    halves = [p for p in misfits if p.kind == "short"]
    # The rest of an object that is outlined in part is not another object.
    missing = [
        m
        for m in _missing(lesson, view, small, lesson.says_object(view, key, 3))
        if not any(
            np.hypot(m.y - h.y, m.x - h.x) < (m.size + h.size) / 2 for h in halves
        )
    ]
    return missing + misfits


def _missing(lesson: Lesson, view: View, small: _Array, likely: _Array) -> list[Place]:
    """Free areas that look like objects and hold a circle as large as an object's."""
    radii = np.concatenate([e.radii for e in lesson.images.values()])
    least = 0.7 * float(np.percentile(radii, 5)) * view.scale
    free = likely & (cv2.dilate((small != 0).view(np.uint8), _disc(1)) == 0)
    # An object may touch the edge of the image: the distance does not count from there.
    depth = _depth(free)
    places: list[Place] = []
    core = (depth >= max(least, 1.5)).view(np.uint8)
    _, _, stats, centres = cv2.connectedComponentsWithStats(core)
    for (x, y), area in zip(centres[1:], stats[1:, cv2.CC_STAT_AREA], strict=True):
        size = 2 * (np.sqrt(area / np.pi) + least)
        places.append(Place("missing", *_full(view, y, x), size / view.scale))
    return sorted(places, key=lambda p: -p.size)


def _misfits(
    lesson: Lesson,
    view: View,
    small: _Array,
    likely: _Array,
    wanted: Callable[[], bool],
) -> list[Place]:
    places: list[Place] = []
    typical = lesson.radius * view.scale
    rim = _disc(max(1, round(typical / 8)))
    found: list[tuple[int, float, float, Place]] = []
    for object_id, (rows, columns) in _boxes(small):
        if not wanted():
            return []
        margin = max(3, round(0.6 * typical))
        box = (
            slice(max(rows.start - margin, 0), rows.stop + margin),
            slice(max(columns.start - margin, 0), columns.stop + margin),
        )
        here = small[box] == object_id
        area = int(here.sum())
        y = (rows.start + rows.stop) / 2
        x = (columns.start + columns.stop) / 2
        size = max(rows.stop - rows.start, columns.stop - columns.start)
        where = (*_full(view, y, x), size / view.scale, int(object_id))
        if _in_two(here, typical):
            places.append(Place("two", *where))
            continue
        near = cv2.dilate(here.view(np.uint8), _disc(margin)) != 0
        others = (small[box] != 0) & ~here
        # One pixel along the outline is a matter of taste, not a mistake.
        inner = cv2.erode(here.view(np.uint8), _disc(1)) != 0
        outer = cv2.dilate((here | others).view(np.uint8), _disc(1)) != 0
        # Nor is the glow around a small object: only parts with some width count.
        wide = _open(inner & ~likely[box], rim) / area
        short = _open(near & ~outer & _joined(likely[box], here), rim) / area
        found.append((int(object_id), wide, short, Place("wide", *where)))
    for kind, column, least in (("wide", 1, 0.13), ("short", 2, 0.2)):
        values = np.array([f[column] for f in found])
        if not len(values):
            continue
        usual = float(np.median(values))
        spread = 1.5 * float(np.median(np.abs(values - usual)))
        for entry, value in zip(found, values, strict=True):
            if value > max(least, usual + 4 * spread):
                p = entry[3]
                places.append(Place(kind, p.y, p.x, p.size, p.object_id))  # type: ignore[arg-type]
    return places


def _in_two(mask: _Array, typical: float) -> bool:
    """Whether an outline has a waist: two parts, each as thick as a normal object,
    joined by something much thinner."""
    depth = _depth(mask)
    thick = float(depth.max())
    if thick < 0.5 * typical:
        return False
    for share in (0.4, 0.5, 0.6, 0.7, 0.8):
        level = share * thick
        n, parts = cv2.connectedComponents((depth > level).view(np.uint8))
        if n < 3:
            continue
        depths = sorted(float(depth[parts == i].max()) for i in range(1, n))
        if depths[-2] >= max(0.6 * typical, 0.55 * thick) and level < 0.8 * depths[-2]:
            return True
    return False


# --- helpers -----------------------------------------------------------------------------


def _full(view: View, y: float, x: float) -> tuple[float, float]:
    return float((y + 0.5) / view.scale - 0.5), float((x + 0.5) / view.scale - 0.5)


def _scale(image: _Array) -> float:
    return min(1.0, SIDE / max(image.shape[:2]))


def _size(image: _Array) -> tuple[int, int]:
    scale = _scale(image)
    height, width = image.shape[:2]
    return max(1, round(height * scale)), max(1, round(width * scale))


def _blur(array: _Array, sigma: float) -> _Array:
    return cv2.GaussianBlur(array, (0, 0), sigma, borderType=cv2.BORDER_REFLECT)


def _bin(array: _Array) -> _Array:
    return np.clip(array * BINS, 0, BINS - 1).astype(np.int32)


def _spread(table: _Array, times: int) -> _Array:
    """Grey values close to one that was seen count too: a few objects do not show
    every brightness there is. Often for finding objects, once for judging an edge."""
    cube = table.reshape(BINS, BINS, BINS)
    for _ in range(times):
        for axis in range(3):
            cube = ndimage.convolve1d(cube, [0.25, 0.5, 0.25], axis, mode="nearest")
    return cube.ravel()


def _disc(radius: int) -> _Array:
    size = 2 * radius + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def _depth(mask: _Array) -> _Array:
    """How far each pixel is from the edge of ``mask``; the edge of the image is none."""
    padded = np.pad(mask, 1, mode="edge").astype(np.uint8)
    if padded.all():
        return np.full(mask.shape, float(max(mask.shape)), np.float32)
    return cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1]


def _open(mask: _Array, disc: _Array) -> int:
    """How many pixels of ``mask`` belong to a part that is wider than ``disc``."""
    return cv2.countNonZero(cv2.morphologyEx(mask.view(np.uint8), cv2.MORPH_OPEN, disc))


def _joined(mask: _Array, seed: _Array) -> _Array:
    """The parts of ``mask`` that touch ``seed``."""
    _, parts = cv2.connectedComponents((mask | seed).view(np.uint8), connectivity=4)
    return mask & np.isin(parts, np.unique(parts[seed]))


def _boxes(labels: _Array) -> Sequence[tuple[int, tuple[slice, slice]]]:
    numbers, position = np.unique(labels, return_inverse=True)
    start = int(numbers[0] != 0)
    found = ndimage.find_objects(position.reshape(labels.shape) + start)
    names = numbers if start else numbers[1:]
    return [(int(n), b) for n, b in zip(names, found, strict=True) if b is not None]


def _radii(labels: _Array) -> _Array:
    """The radius of the largest circle in each object that lies within the image (one
    cut off by the edge says nothing about size)."""
    radii: list[float] = []
    height, width = labels.shape
    for object_id, (rows, columns) in _boxes(labels):
        if (
            min(rows.start, columns.start) == 0
            or rows.stop == height
            or columns.stop == width
        ):
            continue
        mask = np.pad(labels[rows, columns] == object_id, 1).astype(np.uint8)
        radii.append(float(cv2.distanceTransform(mask, cv2.DIST_L2, 5).max()))
    return np.array(radii)
