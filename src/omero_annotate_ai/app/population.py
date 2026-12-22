"""The outlined objects of a set as one population (no Qt).

:func:`measure_objects` measures every object of one image and cuts it out.
:class:`Population` holds the measurements of all images and answers what the explore
page asks: histograms, groups, a selection, and which objects are least like the
others.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

import cv2
import numpy as np
from skimage.measure import regionprops

from ..rows import natural
from .explore_data import Entry, far

RING = 3
"""Width in pixels of the surroundings an object's contrast is measured against."""

CUT_MAX = 128
"""Longest side of a stored cut-out in pixels; larger ones are reduced."""

COLUMNS = (
    "area",  # pixels
    "roundness",
    "solidity",
    "brightness",
    "contrast",
    "pieces",
    "edge",  # 1: touches the edge of the image or patch
    "y",  # centre, pixels
    "x",
    "cut_h",  # size of the cut-out in image pixels
    "cut_w",
    "cut_y",  # its top left corner in the image
    "cut_x",
)


@dataclass(frozen=True, slots=True)
class Measure:
    key: str
    name: str
    explanation: str
    brief: str = ""
    """A few words of it, to stand beside the name."""
    log: bool = False


MEASURES = (
    Measure("area", "Area", "Size of the outline.", log=True),
    Measure(
        "roundness",
        "Roundness",
        "4\u03c0 \u00d7 area / perimeter\u00b2 (ImageJ calls it circularity): 1 is a "
        "circle, less is longer or more ragged.",
        "1 is a circle",
    ),
    Measure(
        "solidity",
        "Solidity",
        "Area divided by the area of the convex hull: 1 has no dents. Two objects in "
        "one outline have a dent, so less.",
        "1 has no dents",
    ),
    Measure(
        "brightness",
        "Brightness",
        "Mean grey value inside the outline, as stored in the image. Compare it only "
        "between images taken with the same settings.",
    ),
    Measure(
        "contrast",
        "Contrast",
        f"Mean grey value inside the outline minus the {RING} pixels around it, in % "
        "of the grey range of its image. Near 0: nothing changes at the outline.",
        "% above its surroundings",
    ),
)
MEASURE = {m.key: m for m in MEASURES}


# --- One image -----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Cut:
    """An object cut out of its image, with some of its surroundings."""

    pixels: np.ndarray
    """8 bit, scaled over its image's grey range; at most :data:`CUT_MAX` long."""
    contours: tuple[np.ndarray, ...]
    """Outline (pieces and holes) as ``(n, 2)`` x, y in image pixels from the
    cut-out's top left corner."""


@dataclass(frozen=True, slots=True)
class UnitObjects:
    """What was measured on one saved image: a row of :data:`COLUMNS` per object."""

    table: np.ndarray
    pixel_size: float | None
    """Micrometres per pixel; None if unknown or not square."""
    shape: tuple[int, int]
    """Height and width of the image in pixels."""


class NotMeasurable(ValueError):
    """The outlines of an image cannot be measured; the text says why."""


def measure_objects(
    labels: np.ndarray, image: np.ndarray
) -> tuple[np.ndarray, list[Cut]]:
    """The table (one row of :data:`COLUMNS` per object) and the cut-outs of an image."""
    if labels.ndim != 2:
        raise NotMeasurable("Its outlines are a volume; only flat images are measured")
    if labels.shape != image.shape:
        raise NotMeasurable("Its outlines and the image do not have the same size")
    if int(labels.max(initial=0)) > np.iinfo(np.uint16).max:
        # regionprops makes a list as long as the highest label
        found, numbers = np.unique(labels, return_inverse=True)
        labels = numbers.reshape(labels.shape) + int(found[0] != 0)
    image = np.nan_to_num(image.astype(np.float32))
    stride = max(1, int(np.sqrt(image.size / 1e6)))
    low, high = np.percentile(image[::stride, ::stride], (0.5, 99.8))
    span = float(high - low) or 1.0
    rows: list[tuple[float, ...]] = []
    cuts: list[Cut] = []
    for region in regionprops(labels.astype(np.int32, copy=False)):
        top, left, bottom, right = region.bbox
        margin = max(12, (max(bottom - top, right - left)) // 6)
        box = (
            slice(max(0, top - margin), min(labels.shape[0], bottom + margin)),
            slice(max(0, left - margin), min(labels.shape[1], right + margin)),
        )
        around, grey = labels[box], image[box]
        inside = (around == region.label).astype(np.uint8)
        ring = cv2.dilate(inside, _DISK).astype(bool) & (around == 0)
        mean = float(grey[inside.astype(bool)].mean())
        contrast = (
            100 * (mean - float(grey[ring].mean())) / span if ring.any() else np.nan
        )
        contours, hierarchy = cv2.findContours(
            inside, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE
        )
        pieces = int((np.asarray(hierarchy)[0, :, 3] < 0).sum())
        area = float(region.area)
        # skimage's solidity gives the same within 1% and takes most of the time.
        hull = np.zeros_like(inside)
        cv2.fillConvexPoly(hull, cv2.convexHull(np.concatenate(contours)), 1)
        solidity = area / max(area, float(hull.sum()))
        perimeter = float(region.perimeter_crofton)
        roundness = min(1.0, 4 * np.pi * area / perimeter**2) if perimeter else 1.0
        y, x = region.centroid
        edge = (
            top == 0
            or left == 0
            or bottom == labels.shape[0]
            or right == labels.shape[1]
        )
        height, width = around.shape
        rows.append(
            (area, roundness, solidity, mean, contrast, pieces, float(edge))
            + (y, x, height, width, box[0].start, box[1].start)
        )
        shown = np.clip((grey - low) * (255 / span), 0, 255).astype(np.uint8)
        reduce = CUT_MAX / max(height, width)
        if reduce < 1:
            size = (max(1, round(width * reduce)), max(1, round(height * reduce)))
            shown = np.asarray(cv2.resize(shown, size, interpolation=cv2.INTER_AREA))
        cuts.append(Cut(shown, tuple(np.asarray(c)[:, 0, :] for c in contours)))
    return np.array(rows, dtype=np.float32).reshape(-1, len(COLUMNS)), cuts


_DISK = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RING + 1, 2 * RING + 1))


# --- All images ----------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Group:
    """Objects that belong together: of one person, or of one condition."""

    name: str
    members: np.ndarray
    """Per object of the population: whether it belongs to the group."""
    images: int


class Population:
    """The measurements of all objects of a set, growing while images are measured.

    Objects are numbered in the order they were added; ``unit`` says from which of the
    ``entries`` each is. ``values`` are in display units: micrometres if the pixel size
    of every image is known, else pixels.
    """

    def __init__(self, entries: Sequence[Entry] = ()) -> None:
        self.entries = list(entries)
        self._parts: list[tuple[int, UnitObjects]] = []
        self._join()

    def add(self, parts: Iterable[tuple[int, UnitObjects]]) -> None:
        """Add measured images: ``(position in entries, its objects)``."""
        self._parts += parts
        self._join()

    def _join(self) -> None:
        tables = [np.zeros((0, len(COLUMNS)), np.float32)]
        tables += [part.table for _, part in self._parts]
        self._table = np.concatenate(tables)
        counts = [len(part.table) for _, part in self._parts]
        self.unit = np.repeat([i for i, _ in self._parts] or [0], counts or [0])
        self.position = np.concatenate([np.zeros(0, int), *map(np.arange, counts)])
        sizes = [part.pixel_size for _, part in self._parts if len(part.table)]
        self.in_micrometres = bool(sizes) and None not in sizes
        """Whether lengths are micrometres (the pixel size of every image is known)."""
        size = np.repeat(
            [s or np.nan for s in (part.pixel_size for _, part in self._parts)]
            or [np.nan],
            counts or [0],
        )
        self.pixel_size = size if self.in_micrometres else np.ones(len(self.unit))

    def __len__(self) -> int:
        return len(self._table)

    @property
    def images(self) -> int:
        """Images measured so far (also those without objects)."""
        return len(self._parts)

    def column(self, key: str) -> np.ndarray:
        """A column as measured, in pixels."""
        return self._table[:, COLUMNS.index(key)]

    def values(self, key: str) -> np.ndarray:
        """A measure in the unit it is shown in (see :meth:`unit_of`)."""
        values = self.column(key)
        return values * self.pixel_size**2 if key == "area" else values

    def unit_of(self, key: str) -> str:
        if key == "area":
            return "\u00b5m\u00b2" if self.in_micrometres else "pixels"
        return {"contrast": "%", "brightness": "grey value"}.get(key, "")

    def text(self, key: str, value: float) -> str:
        """A value with its unit, as short as it can be read."""
        if not np.isfinite(value):
            return "not measured"
        if key in ("roundness", "solidity"):
            return f"{value:.2f}"
        rounded = round(value, 0 if abs(value) >= 10 else 1) + 0.0  # no "-0"
        number = f"{rounded:,.10g}"
        unit = {"area": " " + self.unit_of("area"), "contrast": " %"}.get(key, "")
        return number + unit

    # --- distributions ---------------------------------------------------------------

    def edges(self, key: str, bins: int = 36) -> np.ndarray:
        """Bin edges over all objects, so bars stay where they are when a selection
        changes. Areas are binned on a logarithmic scale."""
        values = self.values(key)
        values = values[np.isfinite(values)]
        if not len(values):
            return np.linspace(1, 2, bins + 1)  # nothing measured yet: any axis
        low, high = float(values.min()), float(values.max())
        if MEASURE[key].log:
            low, high = low / 1.05, high * 1.05
            return np.geomspace(low, high, bins + 1)
        if high - low < 1e-6:
            low, high = low - 0.5, high + 0.5
        # float32 values at the ends must not fall outside
        pad = (high - low) * 1e-4
        return np.linspace(low - pad, high + pad, bins + 1)

    def within(
        self, ranges: Mapping[str, tuple[float, float]], show: str = "all"
    ) -> np.ndarray:
        """Which objects lie in every range, and are of the kind ``show``: ``all``,
        ``whole`` / ``cut`` (by the image edge) or ``pieces`` (in several)."""
        chosen = np.ones(len(self), bool)
        for key, (low, high) in ranges.items():
            values = self.values(key)
            chosen &= (values >= low) & (values <= high)
        if show == "whole":
            chosen &= self.column("edge") == 0
        elif show == "cut":
            chosen &= self.column("edge") == 1
        elif show == "pieces":
            chosen &= self.column("pieces") > 1
        return chosen

    # --- groups ----------------------------------------------------------------------

    def of(self, entries: Sequence[bool]) -> np.ndarray:
        """The objects of these images (a flag per entry)."""
        return np.asarray(entries, bool)[self.unit]

    def entry(self, i: int) -> Entry:
        """The image object ``i`` is on."""
        return self.entries[self.unit[i]]

    def centre(self, i: int) -> tuple[float, float]:
        """Where object ``i`` is on its image, as (y, x) in pixels."""
        return float(self.column("y")[i]), float(self.column("x")[i])

    def box(self, i: int) -> tuple[float, float, float, float]:
        """What the cut-out of object ``i`` shows of its image: ``(y, x, height,
        width)`` in pixels."""
        y, x, height, width = (
            float(self.column(c)[i]) for c in ("cut_y", "cut_x", "cut_h", "cut_w")
        )
        return y, x, height, width

    def numbers(self, places: Iterable[tuple[str, int]]) -> list[int | None]:
        """The objects at ``(ID of the image, position on it)``; None: not there."""
        unit_of = {e.id: at for at, e in enumerate(self.entries)}
        first: dict[int, int] = {}
        for i in np.flatnonzero(self.position == 0).tolist():
            first[int(self.unit[i])] = i
        found: list[int | None] = []
        for annotation_id, position in places:
            unit = unit_of.get(annotation_id, -1)
            i = first.get(unit, len(self)) + position
            found.append(i if i < len(self) and self.unit[i] == unit else None)
        return found

    def groups(self, by: str, among: np.ndarray) -> list[Group]:
        """The groups of facet ``by`` with objects ``among`` these, by name."""
        names = [e.value(by) for e in self.entries]
        found: list[Group] = []
        for name in sorted(set(names), key=natural):
            members = self.of([n == name for n in names]) & among
            if members.any():
                images = len(np.unique(self.unit[members]))
                found.append(Group(name, members, images))
        return found

    # --- what stands out -------------------------------------------------------------

    def unlike(self, by: str) -> Unlike:
        """How far each object is from the others of its group of facet ``by``.

        The distance is the largest of those (see :func:`.explore_data.far`) of area
        (log), roundness, solidity and contrast. A group with fewer than
        :data:`MIN_GROUP` objects is compared with the whole set. Objects cut off by
        the image edge do not count towards what is usual, and only their contrast is
        compared: the rest of them is not in the image. An outline in several pieces
        is infinitely far.
        """
        n = len(self)
        score, usual, reason = np.zeros(n), np.zeros(n), np.zeros(n, int)
        in_group = np.zeros(n, bool)
        whole = self.column("edge") == 0
        everyone = np.ones(n, bool)
        names = [e.value(by) for e in self.entries]
        for name in dict.fromkeys(names):
            members = self.of([other == name for other in names])
            enough = bool(by) and int((members & whole).sum()) >= MIN_GROUP
            in_group |= members & enough
            peers = members if enough else everyone
            for at, key in enumerate(_COMPARED):
                values = self.values(key)
                scaled = np.log10(values) if MEASURE[key].log else values
                known = np.isfinite(scaled) & (whole | (key == "contrast"))
                if not (peers & known).any():
                    continue
                distance, median = far(
                    scaled, scaled[peers & known], _LEAST_SPREAD[key]
                )
                further = members & known & (distance > score)
                score[further] = distance[further]
                reason[further] = at
                usual[further] = 10**median if MEASURE[key].log else median
        score[self.column("pieces") > 1] = np.inf
        return Unlike(score, [_COMPARED[i] for i in reason], usual, in_group)


@dataclass(frozen=True, slots=True)
class Unlike:
    """Per object, how unlike the others it is."""

    score: np.ndarray
    reason: list[str]
    """The measure in which it is furthest from the others."""
    usual: np.ndarray
    """What is usual in that measure."""
    in_group: np.ndarray
    """Whether the others are those of its group (else the whole set)."""


MIN_GROUP = 20
_COMPARED = ("area", "roundness", "solidity", "contrast")
_LEAST_SPREAD = {"area": 0.02, "roundness": 0.01, "solidity": 0.005, "contrast": 1.0}
"""Objects that are all alike must not make a tiny difference look large."""
