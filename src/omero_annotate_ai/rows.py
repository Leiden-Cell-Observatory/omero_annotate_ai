"""The rows of a training set: one per annotation unit, and their one table codec.

Rows live in the set's ``tracking_table.csv`` and its OMERO tracking table - never in
the config. :func:`rows_to_frame` and :func:`rows_from_frame` are the only mapping
between a :class:`Row` and a table row, used for both.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd
from pydantic import BaseModel, Field, model_validator

from . import claims
from .errors import UnsupportedTableError
from .planning import ImageIdentity, Unit
from .sources.uri import omero_uri

if TYPE_CHECKING:
    from .core.annotation_config import AnnotationConfig, SessionRecord

Category = Literal["training", "validation", "test"]
SPLIT_CATEGORIES: tuple[Category, ...] = ("training", "validation", "test")

OMERO_ID_UNSET = 0
"""OMERO id columns are non-nullable: 0 means "not uploaded" (no object has id 0)."""

EXCLUDED = "excluded"
"""``annotation_type`` of a unit the annotator excluded (see :attr:`Row.excluded`)."""

EXTERNAL_TOOL = "external tool"
"""Session tool recorded when nobody said which tool made the masks."""


class Row(BaseModel):
    """One annotation unit and its state: what to annotate, and what was saved."""

    # The image
    image_uri: str = Field(default="", description="omero:image:<id> or OME-Zarr URL")
    image_id: int | None = Field(default=None, description="OMERO image ID")
    image_name: str = Field(description="Image name")
    annotation_id: str = Field(description="Unique annotation identifier")
    level: int = Field(default=0, description="Multiscale level of the coordinates")
    well: str = Field(default="", description="Plate well, e.g. B2")
    field: str = Field(default="", description="Field (well sample) path, e.g. 0")
    well_metadata: dict[str, str] = Field(default_factory=dict)

    # The unit
    category: Category = "training"
    timepoint: int = -1
    z_slice: int = -1
    channel: int = -1
    is_volumetric: bool = False
    z_start: int = -1
    z_end: int = -1
    z_length: int = 1
    is_patch: bool = False
    patch_x: int = 0
    patch_y: int = 0
    patch_width: int = 0
    patch_height: int = 0
    projection: str = Field(
        default="",
        description="max, min or focus: the slices z_start..z_end projected to one "
        "plane ('' for a plane or volume); z_slice is then -1, or for focus the slice "
        "chosen when the image was first read",
    )

    # State
    processed: bool = False
    annotation_created_at: str | None = None
    annotation_updated_at: str | None = None
    annotation_type: str = "segmentation_mask"
    session: int = Field(default=-1, description="Session that annotated it (-1: none)")
    roi_id: int | None = None
    label_id: int | None = None
    annotation_input_id: int | None = None
    input_digest: str | None = Field(default=None, description="Pixel SHA-256 of input")
    mask_digest: str | None = Field(default=None, description="Pixel SHA-256 of mask")
    input_iscc: str | None = Field(
        default=None, description="ISCC Image-Code of input (provenance extra)"
    )
    mask_iscc: str | None = Field(
        default=None, description="ISCC Image-Code of mask (provenance extra)"
    )
    segmented_with: str | None = Field(
        default=None,
        description="Model and parameters that proposed the mask (pre-segmentation)",
    )
    n_objects: int | None = Field(
        default=None, description="Objects (distinct labels) in the saved mask"
    )
    claimed_by: str = Field(
        default="",
        description="Session holding the unit (see omero_annotate_ai.claims)",
    )
    claimed_at: str = Field(default="", description="When it was claimed (UTC, ISO)")
    error: str | None = Field(
        default=None, description="Last upload error (local tracking_table.csv only)"
    )

    @model_validator(mode="after")
    def _fill_image_uri(self) -> Row:
        if not self.image_uri and self.image_id is not None:
            self.image_uri = omero_uri(self.image_id)
        return self

    @classmethod
    def from_unit(cls, unit: Unit) -> Row:
        """A new, not yet annotated row for a planned unit."""
        x, y, width, height = unit.patch if unit.patch is not None else (0, 0, 0, 0)
        image = unit.identity
        return cls(
            image_uri=image.image_uri,
            image_id=image.image_id,
            image_name=image.image_name,
            level=image.level,
            well=image.well,
            field=image.field,
            well_metadata=dict(image.well_metadata),
            annotation_id=unit.annotation_id,
            category=unit.category,
            timepoint=unit.timepoint,
            z_slice=unit.z_slice,
            z_start=unit.z_start,
            z_end=unit.z_end,
            z_length=unit.z_length,
            channel=unit.channel,
            is_volumetric=unit.is_volumetric,
            is_patch=unit.patch is not None,
            patch_x=x,
            patch_y=y,
            patch_width=width,
            patch_height=height,
            projection=unit.projection,
        )

    def unit(self) -> Unit:
        """The planned unit this row describes."""
        patch = (
            (self.patch_x, self.patch_y, self.patch_width, self.patch_height)
            if self.is_patch
            else None
        )
        return Unit(
            annotation_id=self.annotation_id,
            identity=ImageIdentity(
                image_uri=self.image_uri,
                image_name=self.image_name,
                image_id=self.image_id,
                level=self.level,
                well=self.well,
                field=self.field,
                well_metadata=dict(self.well_metadata),
            ),
            category=self.category,
            timepoint=self.timepoint,
            z_start=self.z_start,
            z_end=self.z_end,
            z_length=self.z_length,
            channel=self.channel,
            is_volumetric=self.is_volumetric,
            patch=patch,
            projection=self.projection,
            focus_z=self.z_slice if self.projection else -1,
        )

    def stamp(self, time: str | None = None) -> None:
        """Set the unit's annotation time (to now), keeping its first one."""
        self.annotation_updated_at = time or datetime.now().astimezone().isoformat()
        if self.annotation_created_at is None:
            self.annotation_created_at = self.annotation_updated_at

    def mark_processed(
        self, annotation_type: str = "segmentation_mask", time: str | None = None
    ) -> None:
        """Mark the unit annotated, at ``time`` (now)."""
        self.stamp(time)
        self.processed = True
        self.annotation_type = annotation_type

    @property
    def excluded(self) -> bool:
        """Whether the annotator excluded the unit: done, with no mask and no uploads.

        Excluded units are never handed out again and never exported for training.
        """
        return self.processed and self.annotation_type == EXCLUDED

    def mark_excluded(self, session: int, time: str | None = None) -> None:
        """Mark the unit excluded by ``session``, at ``time`` (now): done, without mask,
        uploads or claim."""
        self.mark_processed(EXCLUDED, time)
        self.session = session
        self.label_id = self.roi_id = None
        self.mask_digest = self.mask_iscc = None
        self.n_objects = None
        self.error = None
        self.claimed_by = self.claimed_at = ""


# --- Table codec ----------------------------------------------------------------

COLUMNS: tuple[str, ...] = (
    "image_id",
    "image_uri",
    "image_name",
    "annotation_id",
    "category",
    "channel",
    "z_slice",
    "timepoint",
    "label_id",
    "roi_id",
    "is_volumetric",
    "processed",
    "is_patch",
    "patch_x",
    "patch_y",
    "patch_width",
    "patch_height",
    "annotation_type",
    "annotation_created_at",
    "annotation_updated_at",
    "annotation_input_id",
    "session",
    "z_start",
    "z_end",
    "z_length",
    "level",
    "well",
    "field",
    "well_metadata",
    "input_digest",
    "mask_digest",
    "input_iscc",
    "mask_iscc",
    "segmented_with",
    "claimed_by",
    "claimed_at",
    "projection",
    "n_objects",
)
_INT_COLUMNS = (
    "image_id",
    "patch_x",
    "patch_y",
    "patch_width",
    "patch_height",
    "z_slice",
    "timepoint",
    "z_start",
    "z_end",
    "z_length",
    "level",
    "session",
    "n_objects",
)
_BOOL_COLUMNS = ("processed", "is_patch", "is_volumetric")


def _omero_id(value: int | None) -> int:
    return OMERO_ID_UNSET if value is None else int(value)


def _is_missing(value: Any) -> bool:
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False  # array-like cells are never "missing"


def _int(row: Any, key: str, default: int) -> int:
    value = row.get(key, default)
    if _is_missing(value):
        return default
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):  # OverflowError: infinity
        return default


def _str(row: Any, key: str) -> str:
    value = row.get(key, "")
    return "" if _is_missing(value) else str(value)


def _optional_str(row: Any, key: str) -> str | None:
    value = _str(row, key)
    return None if value in ("", "None") else value


def _bool(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes")
    return False if _is_missing(value) else bool(value)


def _id(value: Any) -> int | None:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return None
    try:
        parsed = int(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return None if parsed in (OMERO_ID_UNSET, -1) else parsed


def _count(value: int) -> int | None:
    return None if value < 0 else value


def rows_to_frame(rows: Sequence[Row], *, local: bool = False) -> pd.DataFrame:
    """The table holding ``rows``; ``local=True`` adds the CSV-only ``error`` column."""
    records = [
        {
            "image_id": _omero_id(r.image_id),
            "image_uri": r.image_uri,
            "image_name": r.image_name,
            "annotation_id": r.annotation_id,
            "category": r.category,
            "channel": r.channel,
            "z_slice": r.z_slice,
            "timepoint": r.timepoint,
            "label_id": _omero_id(r.label_id),
            "roi_id": _omero_id(r.roi_id),
            "is_volumetric": r.is_volumetric,
            "processed": r.processed,
            "is_patch": r.is_patch,
            "patch_x": r.patch_x,
            "patch_y": r.patch_y,
            "patch_width": r.patch_width,
            "patch_height": r.patch_height,
            "annotation_type": r.annotation_type,
            "annotation_created_at": r.annotation_created_at or "None",
            "annotation_updated_at": r.annotation_updated_at or "None",
            "annotation_input_id": _omero_id(r.annotation_input_id),
            "session": r.session,
            "z_start": r.z_start,
            "z_end": r.z_end,
            "z_length": r.z_length,
            "level": r.level,
            "well": r.well,
            "field": r.field,
            "well_metadata": json.dumps(r.well_metadata, sort_keys=True),
            "input_digest": r.input_digest or "",
            "mask_digest": r.mask_digest or "",
            "input_iscc": r.input_iscc or "",
            "mask_iscc": r.mask_iscc or "",
            # Cut to the column's width: many models on one image must not stop a save.
            "segmented_with": (r.segmented_with or "")[:512],
            "claimed_by": r.claimed_by,
            "claimed_at": r.claimed_at,
            "projection": r.projection,
            "n_objects": -1 if r.n_objects is None else r.n_objects,
            **({"error": r.error or ""} if local else {}),
        }
        for r in rows
    ]
    columns = [*COLUMNS, "error"] if local else list(COLUMNS)
    frame = pd.DataFrame(records, columns=columns)
    for column in _INT_COLUMNS:
        numbers = pd.Series(pd.to_numeric(frame[column], errors="coerce"))
        frame[column] = numbers.fillna(-1).astype(int)
    for column in _BOOL_COLUMNS:
        frame[column] = frame[column].astype(bool)
    return frame


def new_table_frame(rows: Sequence[Row]) -> pd.DataFrame:
    """``rows`` as the first content of a set's OMERO table, which fixes its columns.

    omero-annotate-ai 0.6 cannot save to a table holding a column it does not know.
    It refuses projected sets (their config has a key it does not know), so only
    their tables get the newer columns; every other set stays usable from both. The
    object counts of those sets are kept in ``tracking_table.csv``.
    """
    frame = rows_to_frame(rows)
    if any(r.projection for r in rows):
        return frame
    return frame.drop(columns=["projection", "n_objects"])


UNIT_ID = re.compile("[A-Za-z0-9_-]+")
"""What a unit's id can look like: it becomes a file name."""


def _checked_id(row: Any) -> str:
    """The unit's id: it becomes a file name, and everybody in an OMERO group can
    write the table, so it must not lead out of the set's folder."""
    found = _str(row, "annotation_id")
    if not UNIT_ID.fullmatch(found):
        raise UnsupportedTableError(
            f"This training set is not opened: its table names an image {found[:60]!r}, "
            "which could write files outside the set's folder. Ask the owner of the "
            "set who changed its table."
        )
    return found


def rows_from_frame(frame: pd.DataFrame | None) -> list[Row]:
    """The rows of a tracking table (OMERO or CSV).

    Raises:
        ValueError: The table has no ``annotation_id`` column (tables written before
            0.5.0 are not supported).
        UnsupportedTableError: An ``annotation_id`` cannot be a file name.
    """
    if frame is None or len(frame) == 0:
        return []
    if "annotation_id" not in frame.columns:
        raise ValueError(
            "This tracking table has no annotation_id column; tables made before "
            "omero-annotate-ai 0.5.0 are not supported"
        )
    rows: list[Row] = []
    for _, row in frame.iterrows():
        category = row.get("category")
        rows.append(
            Row(
                image_id=_id(row.get("image_id")),
                image_uri=_str(row, "image_uri"),
                image_name=_str(row, "image_name"),
                annotation_id=_checked_id(row),
                level=_int(row, "level", 0),
                well=_str(row, "well"),
                field=_str(row, "field"),
                well_metadata=json.loads(_str(row, "well_metadata") or "{}"),
                category=category if category in SPLIT_CATEGORIES else "training",
                timepoint=_int(row, "timepoint", -1),
                z_slice=_int(row, "z_slice", -1),
                channel=_int(row, "channel", -1),
                is_volumetric=_bool(row.get("is_volumetric", False)),
                z_start=_int(row, "z_start", -1),
                z_end=_int(row, "z_end", -1),
                z_length=_int(row, "z_length", 1),
                is_patch=_bool(row.get("is_patch", False)),
                patch_x=_int(row, "patch_x", 0),
                patch_y=_int(row, "patch_y", 0),
                patch_width=_int(row, "patch_width", 0),
                patch_height=_int(row, "patch_height", 0),
                processed=_bool(row.get("processed", False)),
                annotation_type=_str(row, "annotation_type") or "segmentation_mask",
                annotation_created_at=_optional_str(row, "annotation_created_at"),
                annotation_updated_at=_optional_str(row, "annotation_updated_at"),
                session=_int(row, "session", -1),
                roi_id=_id(row.get("roi_id")),
                label_id=_id(row.get("label_id")),
                annotation_input_id=_id(row.get("annotation_input_id")),
                input_digest=_str(row, "input_digest") or None,
                mask_digest=_str(row, "mask_digest") or None,
                input_iscc=_str(row, "input_iscc") or None,
                mask_iscc=_str(row, "mask_iscc") or None,
                segmented_with=_str(row, "segmented_with") or None,
                claimed_by=_str(row, "claimed_by"),
                claimed_at=_str(row, "claimed_at"),
                projection=_str(row, "projection"),
                n_objects=_count(_int(row, "n_objects", -1)),
                error=_str(row, "error") or None,
            )
        )
    return rows


def read_rows(path: Path) -> list[Row]:
    """The rows of a ``tracking_table.csv``."""
    return rows_from_frame(pd.read_csv(path, keep_default_na=False))


def keep_local_values(row: Row, local: Row | None) -> None:
    """Keep what ``local`` knows and ``row`` (from the table) lacks: ISCC codes,
    ``segmented_with``, the object count and the slice chosen for ``focus``.

    A table may lack a column (see :func:`new_table_frame`; 0.5.0 had no ISCC
    codes, an older one lacks ``segmented_with``); the local CSV still has the
    values. A value is kept only while the pixel digest it belongs to is
    unchanged. A chosen slice reaches the table with the unit's mask.
    """
    if local is None:
        return
    if row.projection and row.z_slice < 0:
        row.z_slice = local.z_slice
    if (
        not row.input_iscc
        and local.input_iscc
        and row.input_digest == local.input_digest
    ):
        row.input_iscc = local.input_iscc
    if not row.mask_iscc and local.mask_iscc and row.mask_digest == local.mask_digest:
        row.mask_iscc = local.mask_iscc
    if (
        not row.segmented_with
        and local.segmented_with
        and row.mask_digest == local.mask_digest
    ):
        row.segmented_with = local.segmented_with
    if row.n_objects is None and row.mask_digest == local.mask_digest:
        row.n_objects = local.n_objects


# --- Reports --------------------------------------------------------------------


def progress_summary(rows: Sequence[Row]) -> dict[str, int | float]:
    """Units in total, done (annotated or excluded), excluded, pending; percent done."""
    total = len(rows)
    done = sum(r.processed for r in rows)
    return {
        "total_units": total,
        "completed_units": done,
        "excluded_units": sum(r.excluded for r in rows),
        "pending_units": total - done,
        "progress_percent": round(100 * done / total, 1) if total else 0,
    }


def _split_level(rows: Iterable[Row], key: Callable[[Row], str]) -> dict[str, Any]:
    """Per split, how many distinct keys it has; and the keys found in several."""
    splits: dict[str, set[str]] = {}
    for row in rows:
        splits.setdefault(key(row), set()).add(row.category)
    return {
        "total": len(splits),
        "per_split": {
            c: sum(c in s for s in splits.values()) for c in SPLIT_CATEGORIES
        },
        "spanning_splits": sorted(k for k, s in splits.items() if len(s) > 1),
    }


def unit_noun(rows: Sequence[Row]) -> str:
    """What to call a unit: "image", or "part" when an image has several (timepoints,
    slices or patches), so nobody takes their number for that of the images."""
    return "part" if len({r.image_uri for r in rows}) < len(rows) else "image"


def split_report(
    rows: Sequence[Row],
    split_unit: str,
    stratify_by: Sequence[str] = (),
    split_rationale: str | None = None,
) -> dict[str, Any]:
    """How images and wells are distributed over the splits.

    Records rather than judges: for the declared split unit and every level above it,
    lists the units whose rows fall in more than one split. The ``wells`` section is
    present only when rows carry well information.
    """
    report: dict[str, Any] = {
        "split_unit": split_unit,
        "split_rationale": split_rationale,
        "images": _split_level(rows, lambda r: r.image_uri),
    }
    if any(r.well for r in rows):
        report["wells"] = _split_level([r for r in rows if r.well], lambda r: r.well)
    if stratify_by:
        unit: Callable[[Row], str] = (
            (lambda r: r.well) if split_unit == "well" else (lambda r: r.image_uri)
        )
        by_stratum: dict[str, list[Row]] = {}
        for r in rows:
            label = ", ".join(
                f"{k}={r.well if k == 'well' else r.well_metadata.get(k, '(missing)')}"
                for k in stratify_by
            )
            by_stratum.setdefault(label, []).append(r)
        wanted = {r.category for r in rows}
        report["stratify_by"] = list(stratify_by)
        report["strata"] = {
            label: _split_level(group, unit)["per_split"]
            for label, group in by_stratum.items()
        }
        report["strata_missing_splits"] = {
            label: [c for c in SPLIT_CATEGORIES if c in wanted and not counts[c]]
            for label, counts in report["strata"].items()
            if any(c in wanted and not counts[c] for c in SPLIT_CATEGORIES)
        }
    return report


def split_summary(report: dict[str, Any]) -> str:
    """One-paragraph, human-readable version of a :func:`split_report`."""
    parts = [f"Split unit: {report['split_unit']}."]
    for level in ("images", "wells"):
        if level not in report:
            continue
        section = report[level]
        spanning = section["spanning_splits"]
        if spanning:
            parts.append(
                f"{len(spanning)} of {section['total']} {level} have annotations in "
                f"more than one split ({', '.join(spanning)})."
            )
        else:
            parts.append(
                f"None of {section['total']} {level} span more than one split."
            )
    if "strata" in report:
        stratified = f"Stratified by {', '.join(report['stratify_by'])}"
        missing = report["strata_missing_splits"]
        if missing:
            parts.append(
                f"{stratified}: {len(missing)} of {len(report['strata'])} strata are "
                "not in every split ("
                + "; ".join(f"{s} lacks {', '.join(m)}" for s, m in missing.items())
                + ")."
            )
        else:
            parts.append(
                f"{stratified}: every stratum ({len(report['strata'])}) is in every split."
            )
    if report["split_rationale"]:
        parts.append(f"Rationale: {report['split_rationale'].rstrip('.')}.")
    return " ".join(parts)


# --- Who did what ---------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Tally:
    """How far one condition is. ``objects`` is None when they were not counted (a
    table made before object counts existed)."""

    name: str
    images: int
    done: int
    objects: int | None


@dataclass(frozen=True, slots=True)
class Person:
    """What one person (or program, see :func:`drawn_by`) did in a set."""

    name: str
    done: int
    now: int
    """Images claimed and still being worked on."""
    objects: int | None = None
    stale: int = 0
    """Images claimed too long ago to count: anybody may take them."""
    last_active: datetime | None = None
    now_until: datetime | None = None
    """When the last of the live claims expires."""


@dataclass(frozen=True, slots=True)
class Since:
    """What one person did since a moment, and the last note they left."""

    name: str
    outlined: int
    corrected: int
    note: str


UNKNOWN = "unknown"
"""Who drew a unit whose session is not in the config."""


def as_moment(text: datetime | str | None) -> datetime | None:
    """A stored time with its zone (stored without one: this computer's)."""
    if not text:
        return None
    try:
        return (
            text if isinstance(text, datetime) else datetime.fromisoformat(text)
        ).astimezone()
    except (ValueError, OverflowError):
        return None


def _objects(rows: Iterable[Row]) -> int | None:
    """Objects in the outlined ``rows``; None if any of them was never counted."""
    counts = [r.n_objects for r in rows if r.processed and not r.excluded]
    return None if None in counts else sum(n for n in counts if n is not None)


def condition(row: Row, key: str) -> str:
    """The value of well key ``key`` (or ``"well"``) for a row, as reports show it."""
    if not key:
        return "All images"
    return (row.well if key == "well" else row.well_metadata.get(key)) or f"no {key}"


def by_condition(rows: Sequence[Row], key: str) -> list[Tally]:
    """Progress per value of a well key, sorted as people count (A2 before A10).

    With an empty ``key`` (a set without wells) everything is one line.
    """
    groups: dict[str, list[Row]] = {}
    for row in rows:
        groups.setdefault(condition(row, key), []).append(row)
    return [
        Tally(name, len(group), sum(r.processed for r in group), _objects(group))
        for name, group in sorted(groups.items(), key=lambda item: natural(item[0]))
    ]


def natural(name: str) -> list[tuple[int, float, str]]:
    """Sort key that compares the numbers in a name as numbers (B2 before B10)."""
    parts = re.split(r"(\d+(?:\.\d+)?)", name.lower())
    return [(0, float(p), "") if i % 2 else (1, 0.0, p) for i, p in enumerate(parts)]


def _who(session: SessionRecord) -> str:
    return session.tool or session.user or UNKNOWN


def drawn_by(row: Row, sessions: Sequence[SessionRecord]) -> str:
    """Who drew (or last changed) a row's outlines: the user of its session, or the
    program for a session that collected masks made by one."""
    return next((_who(s) for s in sessions if s.id == row.session), UNKNOWN)


def checked_by_person(
    config: AnnotationConfig, looked_at: Collection[str]
) -> Callable[[Row], bool]:
    """Whether a person has seen a row's outlines: drew or corrected them (the row's
    session names no other tool), or looked at them and left them as they were (it is
    among ``looked_at``, see :meth:`~omero_annotate_ai.history.History.checked`)."""
    over_all = "outlined_in" in config.own_extension()
    sessions = {s.id: s for s in config.sessions}

    def checked(row: Row) -> bool:
        if row.annotation_id in looked_at:
            return True
        session = sessions.get(row.session)
        if session is None:
            return False
        if session.tool is None:
            return True
        # A run on all images copies the hand outlines in without naming a tool.
        return over_all and session.tool == EXTERNAL_TOOL

    return checked


def unchecked(
    rows: Iterable[Row], config: AnnotationConfig, looked_at: Collection[str]
) -> list[Row]:
    """The rows outlined by another program that no person has looked at (see
    :func:`checked_by_person`)."""
    checked = checked_by_person(config, looked_at)
    tools = {s.id for s in config.sessions if s.tool is not None}
    return [
        r
        for r in rows
        if r.processed and not r.excluded and r.session in tools and not checked(r)
    ]


def by_person(
    rows: Sequence[Row], sessions: Sequence[SessionRecord], claim_hours: float
) -> list[Person]:
    """Everybody who did something in the set, or holds images; most images first."""
    done: dict[str, list[Row]] = {_who(s): [] for s in sessions}
    held: dict[str, list[Row]] = {}
    for row in rows:
        if row.processed:
            done.setdefault(drawn_by(row, sessions), []).append(row)
        if row.claimed_by:
            held.setdefault(claims.user_of(row.claimed_by), []).append(row)
    people: list[Person] = []
    for name in dict.fromkeys([*done, *held]):
        mine, holding = done.get(name, []), held.get(name, [])
        live = [
            r
            for r in holding
            if claims.is_live(r.claimed_by, r.claimed_at, claim_hours)
        ]
        ends = [claims.expires(r.claimed_at, claim_hours) for r in live]
        moments = [as_moment(r.annotation_updated_at) for r in mine]
        moments += [as_moment(r.claimed_at) for r in holding]
        moments += [
            as_moment(s.ended or s.started) for s in sessions if _who(s) == name
        ]
        people.append(
            Person(
                name=name,
                done=len(mine),
                now=len(live),
                objects=_objects(mine),
                stale=len(holding) - len(live),
                last_active=max((m for m in moments if m), default=None),
                now_until=max((e for e in ends if e), default=None),
            )
        )
    return sorted(people, key=lambda p: (-p.done, p.name.lower()))


def apart(
    rows: Sequence[Row],
    sessions: Sequence[SessionRecord],
    key: str,
    at_least: int = 3,
    *,
    people: bool = False,
) -> list[tuple[str, str]]:
    """Pairs of conditions in which nobody outlined images of both; with ``people``,
    pairs of people who outlined no condition in common.

    Comparing such a pair compares two people as much as two conditions. Those with
    fewer than ``at_least`` outlined images are left out: too early to tell.
    """
    met: dict[str, list[str]] = {}
    for row in rows:
        if row.processed and not row.excluded:
            where, who = condition(row, key), drawn_by(row, sessions)
            name, other = (who, where) if people else (where, who)
            met.setdefault(name, []).append(other)
    enough = {
        name: set(others) for name, others in met.items() if len(others) >= at_least
    }
    return [(a, b) for a, b in combinations(enough, 2) if not enough[a] & enough[b]]


def last_visit(sessions: Sequence[SessionRecord], user: str | None) -> datetime | None:
    """When ``user`` last worked on the set; None if they never did."""
    mine = [as_moment(s.ended or s.started) for s in sessions if s.user == user]
    return max((m for m in mine if m), default=None)


def since(
    rows: Sequence[Row],
    sessions: Sequence[SessionRecord],
    user: str | None,
    moment: datetime,
) -> list[Since]:
    """What everybody but ``user`` did after ``moment``, with their newest note."""
    found: list[Since] = []
    others = [s for s in sessions if s.user != user]
    for name in dict.fromkeys(_who(s) for s in others):
        theirs = [s for s in others if _who(s) == name]
        kinds = {s.id: s.kind for s in theirs}
        new = [
            kinds[r.session]
            for r in rows
            if r.session in kinds
            and r.processed
            and (as_moment(r.annotation_updated_at) or moment) > moment
        ]
        notes = [
            s.note
            for s in theirs
            if s.note and (as_moment(s.ended or s.started) or moment) > moment
        ]
        entry = Since(
            name, new.count("annotate"), new.count("review"), notes[-1] if notes else ""
        )
        if new or entry.note:
            found.append(entry)
    return found
