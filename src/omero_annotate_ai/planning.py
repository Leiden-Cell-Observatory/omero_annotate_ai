"""Which images to annotate, in which split, and which units each image gives.

Everything here is pure: inputs (including the seed) in, plan out; no config, OMERO
or disk access. :func:`rng_for` derives a separate random stream per purpose from the
training set's seed, so each choice is reproducible on its own. A change that makes a
seed choose otherwise raises :data:`PLANNER`.
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

from .errors import SelectionError
from .sources.base import ImageMeta, Region
from .sources.uri import annotation_id as make_annotation_id

PLANNER = 3
"""Which images a seed chooses. Raise it with any change here, in the order images are
listed in, or in how patches are drawn, that lets a seed choose other images, planes or
patches; every set records it. 2: images are always sorted before the draw.
3: a well is kept on one side of the split, and images without the timepoints and slices
asked for are left out."""

Category = Literal["training", "validation", "test"]
CATEGORIES: tuple[Category, ...] = ("training", "validation", "test")
Mode = Literal["all", "random", "specific"]


def parse_indices(text: str, what: str) -> list[int]:
    """``"0, 3, 5-7"`` as ``[0, 3, 5, 6, 7]``; a clear ``ValueError`` otherwise."""
    indices: list[int] = []
    for part in filter(None, (p.strip() for p in text.split(","))):
        low, dash, high = part.partition("-")
        try:
            start = int(low)
            stop = int(high) if dash else start
        except ValueError:
            raise ValueError(
                f"{what}: '{part}' is not a number or range (use e.g. 0, 3, 5-7)"
            ) from None
        if start < 0 or stop < start:
            raise ValueError(f"{what}: '{part}' is not a valid range")
        indices.extend(range(start, stop + 1))
    if not indices:
        raise ValueError(f"{what}: list at least one index (e.g. 0)")
    return sorted(set(indices))


def rng_for(seed: int, purpose: str, *parts: object) -> random.Random:
    """A random stream for ``purpose`` (and e.g. an image URI), reproducible from ``seed``."""
    return random.Random(":".join(str(part) for part in (seed, purpose, *parts)))


@dataclass(frozen=True, slots=True)
class ImageIdentity:
    """Which image a unit belongs to, as stored on every row of that image."""

    image_uri: str
    image_name: str
    image_id: int | None = None
    level: int = 0
    well: str = ""
    field: str = ""
    well_metadata: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])


@dataclass(frozen=True, slots=True)
class Unit:
    """One annotation unit: a plane, a volume, or a patch of either.

    ``z_slice`` is the plane (the first slice of a volume; -1 for a projected
    stack, whose slices ``z_start..z_end`` are projected with ``projection``;
    ``focus_z``, the slice chosen, for ``focus`` - -1 until the image was read);
    ``patch`` is ``(x, y, width, height)`` or ``None`` for the whole plane.
    """

    annotation_id: str
    identity: ImageIdentity
    category: Category
    timepoint: int
    z_start: int
    z_end: int
    z_length: int
    channel: int
    is_volumetric: bool = False
    patch: Region | None = None
    projection: str = ""
    focus_z: int = -1

    @property
    def z_slice(self) -> int:
        return self.focus_z if self.projection else self.z_start


# --- Splits -------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageInfo:
    """An image as split planning sees it; ``well=None`` means no well information."""

    uri: str
    plate: str = ""
    well: str | None = None
    well_metadata: Mapping[str, str] = dataclasses.field(default_factory=dict[str, str])


@dataclass(frozen=True, slots=True)
class SplitSpec:
    """How images are divided over the splits (``config.training``)."""

    split_unit: Literal["image", "well"] = "image"
    stratify_by: tuple[str, ...] = ()
    segment_all: bool = False
    train_n: int = 0
    validate_n: int = 0
    test_n: int = 0
    validation_fraction: float = 0.0
    test_fraction: float = 0.0


@dataclass(frozen=True, slots=True)
class SplitPlan:
    """``assignment`` maps each selected URI to its split, training first.

    ``shortfalls`` lists, per condition, the requested splits it did not reach
    (only with ``stratify_by``).
    """

    assignment: Mapping[str, Category]
    n_units: int
    unit_name: str
    n_strata: int
    shortfalls: Mapping[str, tuple[Category, ...]]

    def shortfall_message(self) -> str | None:
        if not self.shortfalls:
            return None
        lacking = "; ".join(
            f"{s} lacks {', '.join(m)}" for s, m in self.shortfalls.items()
        )
        return (
            f"{len(self.shortfalls)} of {self.n_strata} conditions are not in every "
            f"split (too few {self.unit_name}): {lacking}"
        )


def _unit_key(image: ImageInfo, spec: SplitSpec) -> str:
    if spec.split_unit == "image":
        return image.uri
    if image.well is None:
        raise SelectionError(
            f"split_unit='well' needs plate images with well information, "
            f"but {image.uri} has none. Use split_unit='image' for non-plate data."
        )
    return f"{image.plate}/{image.well}"


def _stratum(image: ImageInfo, spec: SplitSpec) -> str:
    well = image.well or ""
    return ", ".join(
        f"{key}={well if key == 'well' else image.well_metadata.get(key, '(missing)')}"
        for key in spec.stratify_by
    )


def _check_stratify_keys(images: Sequence[ImageInfo], spec: SplitSpec) -> None:
    plates = [image for image in images if image.well is not None]
    for key in spec.stratify_by:
        if not any(key == "well" or key in image.well_metadata for image in plates):
            available = sorted({k for image in plates for k in image.well_metadata})
            raise SelectionError(
                f"stratify_by key '{key}' is not found on any image. "
                f"Available well keys: {[*available, 'well']}"
            )


def plan_split(
    images: Sequence[ImageInfo], spec: SplitSpec, rng: random.Random
) -> SplitPlan:
    """Assign images to splits, keeping every split unit (image or well) in one split.

    Counts and fractions refer to split units. With ``stratify_by``, units are
    divided over the splits per condition; count mode fills test and validation
    first so they reach as many conditions as possible. Images are not taken from one
    well both to learn from and to validate or test, as far as there are enough wells
    (see :func:`_keep_wells_apart`).

    Raises:
        SelectionError: Too few units, an unknown ``stratify_by`` key, or
            ``split_unit='well'`` on images without wells.
    """
    unit_name = f"{spec.split_unit}s"
    _check_stratify_keys(images, spec)
    units: dict[str, list[ImageInfo]] = {}
    for image in images:
        units.setdefault(_unit_key(image, spec), []).append(image)
    strata: dict[str, list[str]] = {}
    for key, members in units.items():
        strata.setdefault(_stratum(members[0], spec), []).append(key)
    for keys in strata.values():
        rng.shuffle(keys)

    assignment: dict[str, Category] = {}
    if spec.segment_all:
        for keys in strata.values():
            n = len(keys)
            n_val = min(math.floor(n * spec.validation_fraction + 0.5), n)
            n_test = min(math.floor(n * spec.test_fraction + 0.5), n - n_val)
            for i, key in enumerate(keys):
                assignment[key] = (
                    "validation"
                    if i < n_val
                    else "test"
                    if i < n_val + n_test
                    else "training"
                )
        wanted = {"training"} | {
            c
            for c, f in (
                ("validation", spec.validation_fraction),
                ("test", spec.test_fraction),
            )
            if f > 0
        }
    else:
        counts: tuple[tuple[Category, int], ...] = (
            ("test", spec.test_n),
            ("validation", spec.validate_n),
            ("training", spec.train_n),
        )
        n_requested = sum(n for _, n in counts)
        if n_requested > len(units):
            raise SelectionError(
                f"Not enough {unit_name}: requested {spec.train_n} training + "
                f"{spec.validate_n} validation + {spec.test_n} test = {n_requested}, "
                f"but only {len(units)} {unit_name} available. Reduce train_n, "
                f"validate_n, or test_n in the annotation settings."
            )
        assignment, _ = _deal(strata, counts, rng)
        wanted = {category for category, n in counts if n > 0}

    well_of = {key: _well(members[0], spec) for key, members in units.items()}
    assignment = _keep_wells_apart(strata, assignment, well_of, {})
    shortfalls: dict[str, tuple[Category, ...]] = {}
    if spec.stratify_by:
        for stratum, keys in strata.items():
            missing = wanted - {assignment[k] for k in keys if k in assignment}
            if missing:
                shortfalls[stratum] = tuple(c for c in CATEGORIES if c in missing)

    ordered = sorted(assignment.items(), key=lambda item: CATEGORIES.index(item[1]))
    return SplitPlan(
        assignment={
            image.uri: category for key, category in ordered for image in units[key]
        },
        n_units=len(units),
        unit_name=unit_name,
        n_strata=len(strata),
        shortfalls=shortfalls,
    )


def plan_usable_split(
    images: Sequence[ImageInfo],
    spec: SplitSpec,
    seed: int,
    unusable: Callable[[Sequence[str]], Iterable[str]],
) -> SplitPlan:
    """The split of a new set: :func:`plan_split`, planned again without the images
    of which ``unusable`` says that the set cannot use them, until all chosen ones are.

    Only chosen images are asked about: reading the sizes of a full plate is slow.

    Raises:
        SelectionError: As :func:`plan_split`, or no image is usable.
    """
    left_out: set[str] = set()
    while True:
        left = [image for image in images if image.uri not in left_out]
        if not left:
            raise SelectionError("No usable images.")
        plan = plan_split(left, spec, rng_for(seed, "split"))
        found = set(unusable(list(plan.assignment)))
        if not found:
            return plan
        left_out |= found


def _deal(
    strata: Mapping[str, Sequence[str]],
    counts: Sequence[tuple[Category, int]],
    rng: random.Random,
    present: Mapping[str, Iterable[Category]] | None = None,
) -> tuple[dict[str, Category], dict[Category, tuple[int, int]]]:
    """Deal split units to the splits, round-robin over the strata.

    ``strata`` maps each stratum to its unit keys (shuffled; dealt from the end),
    ``counts`` the splits in the order they are filled. A split first goes to strata
    that do not have it yet (``present`` lists the splits a stratum already has,
    e.g. in a set being extended), so each stratum reaches as many splits as
    possible. Returns the assignment and, per split, ``(got, asked)`` when the units
    ran out.
    """
    names = list(strata)
    rng.shuffle(names)
    pools = [list(strata[name]) for name in names]
    has = [set((present or {}).get(name, ())) for name in names]
    assignment: dict[str, Category] = {}
    shortfalls: dict[Category, tuple[int, int]] = {}
    turn = 0
    for category, n in counts:
        taken = 0
        while taken < n:
            filled = [i for i, pool in enumerate(pools) if pool]
            if not filled:
                shortfalls[category] = (taken, n)
                break
            lacking = [i for i in filled if category not in has[i]]
            i = min(lacking or filled, key=lambda i: (i - turn) % len(pools))
            turn = i + 1
            assignment[pools[i].pop()] = category
            has[i].add(category)
            taken += 1
    return assignment, shortfalls


Side = Literal["learn", "hold out"]
SIDES: tuple[Side, ...] = ("learn", "hold out")


def _side(category: Category) -> Side:
    return "learn" if category == "training" else "hold out"


def _well(image: ImageInfo, spec: SplitSpec) -> str:
    """The well of an image; a unit that cannot share one counts as its own well."""
    if spec.split_unit == "image" and image.well:
        return f"{image.plate}/{image.well}"
    return _unit_key(image, spec)


def _keep_wells_apart(
    strata: Mapping[str, Sequence[str]],
    assignment: Mapping[str, Category],
    well_of: Mapping[str, str],
    used: Mapping[str, set[Side]],
) -> dict[str, Category]:
    """``assignment`` with units traded, so that no well is on both sides.

    Images of one well look alike: a model tested on a well it learned from looks
    better than it is. Every stratum keeps its number of units per split, so the
    conditions stay balanced, and what was dealt stays when trading does not help.
    ``used`` holds the sides of the wells already in a set that is extended.
    """
    result = dict(assignment)
    for keys in strata.values():
        dealt: dict[str, Category] = {k: assignment[k] for k in keys if k in assignment}
        shared = _n_shared(dealt, well_of, used)
        if not shared:
            continue
        traded = _trade(keys, dealt, well_of, used)
        if _n_shared(traded, well_of, used) < shared:
            for key in dealt:
                del result[key]
            result.update(traded)
    return result


def _n_shared(
    assignment: Mapping[str, Category],
    well_of: Mapping[str, str],
    used: Mapping[str, set[Side]],
) -> int:
    """Units that put a well on both sides: held out from a well that is learned
    from, or added to learn from in a well the set already holds out."""
    learned = {well for well, sides in used.items() if "learn" in sides}
    learned |= {well_of[k] for k, c in assignment.items() if _side(c) == "learn"}
    held = {well for well, sides in used.items() if "hold out" in sides}
    return sum(
        well_of[key] in (held if _side(category) == "learn" else learned)
        for key, category in assignment.items()
    )


def _trade(
    keys: Sequence[str],
    dealt: Mapping[str, Category],
    well_of: Mapping[str, str],
    used: Mapping[str, set[Side]],
) -> dict[str, Category]:
    """Units of one stratum for the splits of ``dealt``: each well goes to one side,
    first until both have enough units, then in proportion to what they need."""
    wanted: dict[Side, list[Category]] = {side: [] for side in SIDES}
    for category in dealt.values():
        wanted[_side(category)].append(category)
    wells: dict[str, list[str]] = {}
    for key in keys:
        wells.setdefault(well_of[key], []).append(key)

    side: Side
    owner: dict[str, Side] = {}
    room: dict[Side, int] = {side: 0 for side in SIDES}
    for well in sorted(wells, key=lambda well: well not in used):  # used wells first
        size = len(wells[well])
        if well in used:
            if len(used[well]) > 1:
                continue  # on both sides already: only when nothing else is left
            side = next(iter(used[well]))
        else:
            short: list[Side] = [s for s in SIDES if room[s] < len(wanted[s])]
            side = min(
                short or [s for s in SIDES if wanted[s]],
                key=lambda s: (room[s] + size / 2) / len(wanted[s]),
            )
        owner[well] = side
        room[side] += size

    picked = {
        side: [k for k in keys if owner.get(well_of[k]) == side][: len(wanted[side])]
        for side in SIDES
    }
    for side, other in (SIDES, SIDES[::-1]):
        busy = Counter(well_of[key] for key in picked[other])
        taken = {key for chosen in picked.values() for key in chosen}
        rest = sorted(
            (key for key in keys if key not in taken),
            key=lambda key: (other in used.get(well_of[key], ()), busy[well_of[key]]),
        )
        picked[side] += rest[: len(wanted[side]) - len(picked[side])]
    return {
        key: category
        for side in SIDES
        for key, category in zip(picked[side], wanted[side], strict=True)
    }


# --- Units of one image -------------------------------------------------------

PatchFn = Callable[
    [tuple[int, int], random.Random], tuple[list[tuple[int, int]], tuple[int, int]]
]
"""``((height, width), rng) -> (patch origins (x, y), patch (height, width))``."""


@dataclass(frozen=True, slots=True)
class CoverageSpec:
    """What to annotate in each image (``config.sampling``).

    ``patches`` draws patch origins for an image; ``None`` annotates whole planes.
    """

    channel: int
    timepoint_mode: Mode = "specific"
    timepoints: tuple[int, ...] = (0,)
    n_timepoints: int | None = None
    z_slice_mode: Mode = "specific"
    z_slices: tuple[int, ...] = (0,)
    n_slices: int | None = None
    three_d: bool = False
    patches: PatchFn | None = None
    projection: str = ""  # "max", "min" or "focus": one unit per timepoint, all slices


def select_indices(
    size: int,
    mode: Mode,
    listed: Sequence[int],
    n_random: int | None,
    rng: random.Random,
) -> list[int]:
    """Indices of an axis of ``size`` to use: all, a random draw, or the listed ones."""
    if mode == "all":
        return list(range(size))
    if mode == "random":
        return rng.sample(
            range(size), min(n_random if n_random is not None else len(listed), size)
        )
    return [i for i in listed if i < size]


def timepoints_for(meta: ImageMeta, coverage: CoverageSpec, seed: int) -> list[int]:
    rng = rng_for(seed, "timepoints", meta.image_uri)
    return select_indices(
        meta.size_t,
        coverage.timepoint_mode,
        coverage.timepoints,
        coverage.n_timepoints,
        rng,
    )


def z_slices_for(meta: ImageMeta, coverage: CoverageSpec, seed: int) -> list[int]:
    rng = rng_for(seed, "z_slices", meta.image_uri)
    return select_indices(
        meta.size_z, coverage.z_slice_mode, coverage.z_slices, coverage.n_slices, rng
    )


def has_planes(meta: ImageMeta, coverage: CoverageSpec) -> bool:
    """Whether an image has any of the timepoints and slices that are asked for."""
    return (
        coverage.timepoint_mode != "specific"
        or min(coverage.timepoints) < max(meta.size_t, 1)
    ) and (
        bool(coverage.projection)
        or coverage.three_d
        or coverage.z_slice_mode != "specific"
        or min(coverage.z_slices) < max(meta.size_z, 1)
    )


def units_for_image(
    meta: ImageMeta,
    identity: ImageIdentity,
    coverage: CoverageSpec,
    category: Category,
    seed: int,
) -> list[Unit]:
    """Every unit (plane, volume or patch) one image gives; the same for the same seed."""
    z_slices = z_slices_for(meta, coverage, seed)
    if coverage.projection:
        z_ranges = [(0, max(meta.size_z, 1) - 1, max(meta.size_z, 1))]
    elif coverage.three_d:
        z_ranges = (
            [(min(z_slices), max(z_slices), len(z_slices))] if z_slices else [(0, 0, 1)]
        )
    else:
        z_ranges = [(z, z, 1) for z in z_slices]
    patch_rng = rng_for(seed, "patches", meta.image_uri)
    units: list[Unit] = []
    for t in timepoints_for(meta, coverage, seed):
        for z_start, z_end, z_length in z_ranges:
            if coverage.patches is None:
                patches: list[Region | None] = [None]
            else:
                origins, (height, width) = coverage.patches(
                    (meta.size_y, meta.size_x), patch_rng
                )
                patches = [(x, y, width, height) for x, y in origins]
            for i, patch in enumerate(patches):
                aid = make_annotation_id(
                    identity.image_uri,
                    t,
                    z_start,
                    volumetric=coverage.three_d,
                    patch=None if patch is None else i,
                    projection=coverage.projection,
                )
                units.append(
                    Unit(
                        aid,
                        identity,
                        category,
                        t,
                        z_start,
                        z_end,
                        z_length,
                        coverage.channel,
                        coverage.three_d,
                        patch,
                        coverage.projection,
                    )
                )
    return units


# --- Extending a training set -------------------------------------------------


@dataclass(frozen=True, slots=True)
class ExtensionPlan:
    """New image URIs per split, and what could not be done.

    ``shortfalls`` holds the splits that got fewer split units than asked, as
    ``(got, asked)``; ``strata_missing`` the conditions (with ``stratify_by``) still
    lacking a requested split after the extension.
    """

    picks: Mapping[Category, tuple[str, ...]]
    shortfalls: Mapping[Category, tuple[int, int]]
    unit_name: str = "images"
    strata_missing: Mapping[str, tuple[Category, ...]] = dataclasses.field(
        default_factory=dict[str, tuple[Category, ...]]
    )

    def warnings(self) -> list[str]:
        """One sentence per request that could not be met."""
        messages = [
            f"Only {got} unused {self.unit_name} left for {category} (asked for "
            f"{asked} more); {self.unit_name} already in the set keep their split"
            for category, (got, asked) in self.shortfalls.items()
        ]
        if self.strata_missing:
            lacking = "; ".join(
                f"{s} lacks {', '.join(m)}" for s, m in self.strata_missing.items()
            )
            messages.append(
                f"{len(self.strata_missing)} conditions are not in every split "
                f"(too few unused {self.unit_name}): {lacking}"
            )
        return messages


def plan_extension(
    existing: Iterable[tuple[ImageInfo, Category]],
    spec: SplitSpec,
    available: Callable[[], Sequence[ImageInfo]],
    rng: random.Random,
) -> ExtensionPlan:
    """Images to add when a set is asked for more split units per split than it holds.

    ``existing`` holds ``(image, category)`` per unit of the set; ``spec`` gives the
    counts (in split units, as at creation), the split unit and ``stratify_by``.
    Images are never removed and a split unit already in the set never changes split,
    so a lower count changes nothing. New split units are assigned whole (every
    image of a new well), dealt like :func:`plan_split` deals them, with splits a
    condition lacks going to that condition first, and wells kept on the side (to
    learn from, or to validate and test) they are on. ``available`` lists the images
    the set may draw from; it is only called when images must be added.
    """
    unit_name = f"{spec.split_unit}s"
    have: dict[Category, set[str]] = {c: set() for c in CATEGORIES}
    present: dict[str, set[Category]] = {}
    used: set[str] = set()
    sides: dict[str, set[Side]] = {}
    for image, category in existing:
        key = _unit_key(image, spec)
        sides.setdefault(_well(image, spec), set()).add(_side(category))
        have[category].add(key)
        present.setdefault(_stratum(image, spec), set()).add(category)
        used.add(image.uri)
    wanted: dict[Category, int] = {
        "training": spec.train_n,
        "validation": spec.validate_n,
        "test": spec.test_n,
    }
    missing = {c: max(0, wanted[c] - len(have[c])) for c in CATEGORIES}
    if not any(missing.values()):
        return ExtensionPlan(picks={}, shortfalls={}, unit_name=unit_name)

    in_set = set[str]().union(*have.values())
    units: dict[str, list[str]] = {}
    well_of: dict[str, str] = {}
    stratum_of: dict[str, str] = {}
    strata: dict[str, list[str]] = {}
    for image in available():
        if image.uri in used:
            continue
        key = _unit_key(image, spec)
        if key in in_set:
            continue  # the rest of a well already in the set: it is not re-split
        if key not in units:
            well_of[key] = _well(image, spec)
            stratum_of[key] = _stratum(image, spec)
            strata.setdefault(stratum_of[key], []).append(key)
        units.setdefault(key, []).append(image.uri)
    for keys in strata.values():
        rng.shuffle(keys)
    counts: tuple[tuple[Category, int], ...] = (
        ("test", missing["test"]),
        ("validation", missing["validation"]),
        ("training", missing["training"]),
    )
    assignment, shortfalls = _deal(strata, counts, rng, present)
    assignment = _keep_wells_apart(strata, assignment, well_of, sides)

    picks: dict[Category, tuple[str, ...]] = {}
    for category in CATEGORIES:
        keys = [k for k, c in assignment.items() if c == category]
        if missing[category]:
            picks[category] = tuple(uri for key in keys for uri in units[key])
    for key, category in assignment.items():
        present.setdefault(stratum_of[key], set()).add(category)
    strata_missing: dict[str, tuple[Category, ...]] = {}
    if spec.stratify_by:
        asked = {c for c in CATEGORIES if wanted[c] > 0}
        for stratum, categories in present.items():
            if lacking := asked - categories:
                strata_missing[stratum] = tuple(c for c in CATEGORIES if c in lacking)
    return ExtensionPlan(
        picks=picks,
        shortfalls={c: shortfalls[c] for c in CATEGORIES if c in shortfalls},
        unit_name=unit_name,
        strata_missing=strata_missing,
    )
