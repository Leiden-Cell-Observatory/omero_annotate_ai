"""Every image a set's choice was made from, and the check that the choice follows.

A seed says little once the container it drew from has changed. ``candidates.csv`` in
the set's folder (and attached to the set on OMERO) lists every image there was to
choose from, with its well and conditions, and why it was left out. The config keeps,
under ``extensions["omero_annotate_ai"]["choices"]``, the numbers asked for each time
images were chosen: at creation, and at every :meth:`TrainingSet.extend`. From the two,
:func:`check_choice` makes the choice again and says whether it gives this set.
"""

from __future__ import annotations

import csv
import dataclasses
import io
import json
import random
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from .core.annotation_config import AnnotationConfig
from .errors import ConfigError
from .planning import (
    PLANNER,
    Category,
    CoverageSpec,
    ImageIdentity,
    ImageInfo,
    Mode,
    SplitSpec,
    plan_extension,
    plan_split,
    rng_for,
    units_for_image,
)
from .processing.image_functions import generate_patch_coordinates
from .rows import Row, read_rows
from .sources import UNKNOWN_SIZE, ImageMeta, PixelSize
from .sources.uri import parse_omero_uri, uri_key

CANDIDATES_FILE = "candidates.csv"
NOT_DRAWN = "not drawn"
WELL_FILTER = "well not selected"

_SIZES = ("size_t", "size_c", "size_z", "size_y", "size_x")
_PIXEL_SIZES = ("pixel_size_z_um", "pixel_size_y_um", "pixel_size_x_um")
_TEXTS = ("image_uri", "image_name", "plate", "well", "field")
COLUMNS = (
    *_TEXTS,
    "conditions",
    "rounds",
    "left_out",
    *_SIZES,
    *_PIXEL_SIZES,
    "channels",
)


@dataclass
class Candidate:
    """An image that could have been chosen (or a whole well that was not selected).

    ``rounds`` are the choices it was there for, as positions in the config's
    ``choices``; ``left_out`` says why it is not in the set, and is empty when it is.
    The sizes and channel names are known for the images in the set only.
    """

    image_uri: str
    image_name: str = ""
    plate: str = ""
    well: str = ""
    field: str = ""
    conditions: dict[str, str] = dataclasses.field(default_factory=dict[str, str])
    rounds: tuple[int, ...] = ()
    left_out: str = NOT_DRAWN
    size: tuple[int, ...] = ()
    pixel_size: PixelSize = UNKNOWN_SIZE
    channels: tuple[str, ...] = ()

    def info(self, *, listed: bool = True) -> ImageInfo:
        """The image as planning saw it. One no longer in the container (not
        ``listed``) is known by its row only, which has no plate."""
        return ImageInfo(
            self.image_uri,
            self.plate if listed else "",
            self.well or None,
            self.conditions,
        )

    def describe(self, meta: ImageMeta, channels: Iterable[str]) -> None:
        """Take over what reading the image told."""
        self.image_name = self.image_name or meta.name
        self.size = (meta.size_t, meta.size_c, meta.size_z, meta.size_y, meta.size_x)
        self.pixel_size = meta.pixel_size
        self.channels = tuple(channels)


def about_images(candidates: Iterable[Candidate]) -> dict[str, Any]:
    """Pixel size (in micrometres) and channel names of the images in the set, for the
    config; where the images differ it refers to the file."""
    chosen = [c for c in candidates if not c.left_out]
    differs = f"differs between the images, see {CANDIDATES_FILE}"
    sizes = {c.pixel_size for c in chosen} - {UNKNOWN_SIZE}
    channels = {c.channels for c in chosen} - {()}
    about: dict[str, Any] = {}
    if sizes:
        z, y, x = sizes.pop()
        size = {axis: n for axis, n in (("x", x), ("y", y), ("z", z)) if n}
        about["pixel_size_um"] = differs if sizes else size
    if channels:
        names = list(channels.pop())
        about["channels"] = differs if channels else names
    return about


# --- the file -----------------------------------------------------------------------


def to_csv(candidates: Iterable[Candidate]) -> str:
    text = io.StringIO()
    writer = csv.writer(text, lineterminator="\n")
    writer.writerow(COLUMNS)
    for c in candidates:
        writer.writerow(
            [
                *(getattr(c, name) for name in _TEXTS),
                json.dumps(c.conditions, ensure_ascii=False) if c.conditions else "",
                " ".join(map(str, c.rounds)),
                c.left_out,
                *(c.size or [""] * len(_SIZES)),
                *("" if size is None else f"{size:.6g}" for size in c.pixel_size),
                json.dumps(c.channels, ensure_ascii=False) if c.channels else "",
            ]
        )
    return text.getvalue()


def from_csv(text: str) -> list[Candidate]:
    """The candidates in a ``candidates.csv``.

    Raises:
        ConfigError: It is no list of candidates, or a damaged one.
    """
    try:
        return _parse(text)
    except (KeyError, TypeError, ValueError, AttributeError, csv.Error) as error:
        raise ConfigError(
            "The list of images this set was chosen from cannot be read. Its copy in "
            f"the set's folder or on OMERO was changed or damaged ({error!r})"
        ) from error


def _parse(text: str) -> list[Candidate]:
    return [
        Candidate(
            **{name: row[name] for name in _TEXTS},
            conditions=json.loads(row["conditions"] or "{}"),
            rounds=tuple(map(int, row["rounds"].split())),
            left_out=row["left_out"],
            size=tuple(int(row[name]) for name in _SIZES if row[name]),
            pixel_size=cast(
                PixelSize,
                tuple(float(row[n]) if row[n] else None for n in _PIXEL_SIZES),
            ),
            channels=tuple(json.loads(row["channels"] or "[]")),
        )
        for row in csv.DictReader(io.StringIO(text))
    ]


# --- what the config asks for ---------------------------------------------------------


def split_spec(config: AnnotationConfig) -> SplitSpec:
    training, split = config.training, config.split
    return SplitSpec(
        split_unit="well" if split.unit == "well" else "image",
        stratify_by=tuple(split.stratify_by or ()),
        segment_all=training.segment_all,
        train_n=training.train_n,
        validate_n=training.validate_n,
        test_n=training.test_n,
        validation_fraction=training.validation_fraction,
        test_fraction=training.test_fraction,
    )


def coverage_spec(config: AnnotationConfig) -> CoverageSpec:
    """What to annotate in each image, from ``config.sampling``."""
    sampling = config.sampling
    spec = sampling.patches

    def patches(
        shape: tuple[int, int], rng: random.Random
    ) -> tuple[list[tuple[int, int]], tuple[int, int]]:
        assert spec is not None
        origins, (height, width) = generate_patch_coordinates(
            image_shape=shape,
            patch_size=[spec.height, spec.width],
            n_patches=spec.per_image or 1,
            random_patch=spec.random if spec.random is not None else True,
            rng=rng,
        )
        return origins, (height, width)

    timepoints, z_slices = sampling.timepoints, sampling.z_slices
    return CoverageSpec(
        channel=config.label_channel(),
        timepoint_mode=_mode(timepoints),
        timepoints=tuple(config.timepoint_values()),
        n_timepoints=timepoints.n if timepoints else None,
        z_slice_mode=_mode(z_slices),
        z_slices=tuple(config.z_values()),
        n_slices=z_slices.n if z_slices else None,
        three_d=bool(sampling.volumetric),
        patches=patches if spec is not None else None,
        projection=config.projection or "",
    )


def _mode(selection: Any) -> Mode:
    """The selection mode of a plane selection (``specific`` when not given)."""
    mode = getattr(selection, "mode", None) or "specific"
    mode = getattr(mode, "value", mode)  # an enum member, or its value
    return cast(Mode, mode if mode in ("all", "random") else "specific")


def in_order(uris: Iterable[str]) -> list[str]:
    """Image URIs in the order every choice starts from: by OMERO ID, else by URI."""
    return sorted(uris, key=lambda uri: (parse_omero_uri(uri) or 0, uri))


# --- the check ------------------------------------------------------------------------


@dataclass(frozen=True)
class ChoiceCheck:
    """Whether the recorded candidates, numbers and seed give the set as it is.

    ``same`` is None when it cannot be told; ``words`` says what was found.
    """

    same: bool | None
    words: str


def make_choice(
    config: AnnotationConfig, candidates: Sequence[Candidate]
) -> dict[str, Category]:
    """The images the recorded choices give, with their split."""
    seed = config.split.seed
    assert seed is not None, "a set has a seed from its creation on"
    known = {c.image_uri: c for c in candidates}
    chosen: dict[str, Category] = {}
    for number, choice in enumerate(config.own_extension()["choices"]):
        spec = dataclasses.replace(split_spec(config), **choice["asked"])
        listed = [c.image_uri for c in candidates if number in c.rounds]
        picked: Mapping[str, Category]
        if number == 0:
            images = [known[uri].info() for uri in listed]
            picked = plan_split(images, spec, rng_for(seed, "split")).assignment
        else:
            there = set(listed)
            plan = plan_extension(
                [(known[u].info(listed=u in there), c) for u, c in chosen.items()],
                spec,
                lambda listed=listed: [known[uri].info() for uri in listed],
                rng_for(seed, "extend", choice["units_before"]),
            )
            picked = {uri: c for c, uris in plan.picks.items() for uri in uris}
        # One that turned out to lack a channel was replaced in the next round
        chosen.update((u, c) for u, c in picked.items() if not known[u].left_out)
    return chosen


def check_choice(
    config: AnnotationConfig, rows: Sequence[Row], candidates: Sequence[Candidate]
) -> ChoiceCheck:
    """Make the choice of images again, and the planes and patches in them, and
    compare with the set's ``rows``."""
    choices = config.own_extension().get("choices")
    if not choices or choices[0]["units_before"] or not candidates:
        return ChoiceCheck(
            None,
            "This set does not say which images it was chosen from (it was made "
            "before 0.7), so the choice cannot be made again.",
        )
    others = {c["planner"] for c in choices} - {PLANNER}
    note = (
        f" The set was made with planner {', '.join(map(str, sorted(others)))} and "
        f"this version has planner {PLANNER}, which can choose differently."
        if others
        else ""
    )
    chosen = make_choice(config, candidates)
    held: dict[str, Category] = {row.image_uri: row.category for row in rows}
    if chosen != held:
        different = {u for u in chosen.keys() | held.keys()} - {
            u for u in chosen.keys() & held.keys() if chosen[u] == held[u]
        }
        return ChoiceCheck(
            False,
            f"The recorded choice does not give this set: {len(different)} image(s) "
            f"differ, for example {in_order(different)[0]}.{note}",
        )
    told = (
        f"The same {len(chosen)} images in the same splits are chosen again from "
        f"{sum(bool(c.rounds) for c in candidates)}"
    )
    if any(not r.annotation_id.startswith(uri_key(r.image_uri)) for r in rows):
        # A copy for others: patches are drawn per full address, which it leaves out
        return ChoiceCheck(True, f"{told}.{note}")
    have = {row.annotation_id: row.unit().patch for row in rows}
    seed = cast(int, config.split.seed)
    missing = [
        unit.annotation_id
        for c in candidates
        if c.image_uri in chosen and c.size
        for unit in units_for_image(
            ImageMeta(c.image_uri, c.image_name, *c.size, dtype=""),
            ImageIdentity(c.image_uri, c.image_name),
            coverage_spec(config),
            chosen[c.image_uri],
            seed,
        )
        if have.get(unit.annotation_id, ()) != unit.patch
    ]
    if missing:
        return ChoiceCheck(
            False,
            f"The images are the same, but {len(missing)} plane(s) or patch(es) in "
            f"them are not in the set, for example {missing[0]}.{note}",
        )
    return ChoiceCheck(True, f"{told}, with the same planes and patches.{note}")


def check_folder(folder: str | Path) -> ChoiceCheck:
    """:func:`check_choice` for a set's folder, or a copy of one made for others:
    needs no OMERO and no images."""
    folder = Path(folder)
    file = folder / CANDIDATES_FILE
    return check_choice(
        AnnotationConfig.from_yaml(folder / "config.yaml"),
        read_rows(folder / "tracking_table.csv"),
        from_csv(file.read_text(encoding="utf-8")) if file.is_file() else [],
    )
