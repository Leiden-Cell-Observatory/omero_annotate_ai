"""Save the labels of a training set with measurements of every object.

:func:`saving` writes one folder: ``labels/`` with a label image per labelled
image, ``objects.csv`` with a row per object, ``images.csv`` with a row per image, and
``README.txt``, which says what the columns are and who or what made the labels.

Names of images and conditions are written as they are. A spreadsheet program takes one
that starts with ``=``, ``+``, ``-`` or ``@`` for a formula: do not open the tables of
somebody you do not trust in one.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Generator
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from ..bundle import atomic_write, pixel_digest, write_tiff
from ..errors import IntegrityError
from ..rows import EXTERNAL_TOOL, checked_by_person, natural
from ..sharing import without_paths
from ..sources import PixelSize, read_unit
from ..sources.zarr_discovery import discover_zarr_images
from ..trainingset import _software_version
from ..words import count
from .bia_data import changed_input
from .model_record import weakest_kept

if TYPE_CHECKING:
    from ..rows import Row
    from ..trainingset import TrainingSet

_COLUMNS = """\
objects.csv has one row per object, images.csv one row per image, also without objects.
  image, image_id              name of the image, and its ID on OMERO or its address
  plate, well, field           where it is on a plate; fields count from 1
  timepoint, slice             only when images have several; they count from 1
  patch_x, patch_y             only when parts of images were labelled: the corner, in pixels
  (your own keys)              the key-value pairs of the wells, such as the treatment
  label_image                  the file in the folder labels
  checked_by_person            yes: a person drew, corrected or accepted the labels
  label                        the value of the object in the label image
  area_px, area_um2            area in pixels, and in square micrometres (empty: size unknown)
  centroid_y, centroid_x       middle of the object, in pixels of the label image
  mean_intensity_(channel)     mean of the object's pixels, without subtracting a background
  objects                      number of objects in the image
  mean_area_px, mean_area_um2  mean area of the objects in the image
"""
_TAKEN = {
    name
    for line in _COLUMNS.splitlines()[1:]
    for name in line[2:30].strip().split(", ")
}
"""No key of a well gets the name of another column."""


def saving(ts: TrainingSet, folder: Path) -> Generator[tuple[int, int], None, Path]:
    """Save and measure one image at a time, so that whoever runs it can do other work
    in between, or stop: yields ``(done, total)``, returns the folder. ``list(...)`` does
    all.

    Excluded and open units are left out. In a projected set the drawn and training
    channels are projected as the app does, the others by their maximum. Files of the
    same name are replaced; the tables are written last.

    Raises:
        ValueError: Nothing is labelled yet, or the set labels volumes.
        IntegrityError: An image or its labels changed since it was labelled.
    """
    ts.refresh()  # colleagues' labels
    ts._merge_remote_config()  # their sessions, and what they checked
    config, source = ts.config, ts.image_source
    rows = sorted(
        (r for r in ts.units() if r.processed and not r.excluded),
        key=lambda r: (
            natural(r.well),
            natural(r.field),
            natural(r.image_name),
            r.annotation_id,
        ),
    )
    if not rows:
        raise ValueError("No labelled images to save yet. Label one first.")
    if any(r.is_volumetric for r in rows):
        raise ValueError(
            "This set labels whole z-stacks, and only flat images can be measured."
        )
    checked = checked_by_person(config, ts.history.checked())
    known = {r.annotation_id: r for r in ts.rows}
    names = _channels(ts, source.get_image(rows[0].image_uri))
    drawn = {config.label_channel(), *config.training_channels()}
    as_drawn = {name for c, name in enumerate(names) if c in drawn}
    place = _places(ts, rows)

    folder = Path(folder).expanduser().resolve()
    for name in ("objects.csv", "images.csv"):  # a stopped save must not look complete
        (folder / name).unlink(missing_ok=True)
    objects: list[pd.DataFrame] = []
    images: list[dict[str, Any]] = []
    for done, row in enumerate(rows, start=1):
        image = source.get_image(row.image_uri)
        pixel_size = source.metadata(image).pixel_size
        annotated = row.channel if row.channel >= 0 else config.label_channel()
        pixels = read_unit(source, row, annotated)
        if change := changed_input(row, pixels):
            raise IntegrityError(
                f"Images are not what they were when they were labelled: {change}. "
                "No tables were written."
            )
        labels = _labels(ts, row, pixels)
        if row.annotation_id in known:  # not counted yet if a colleague labelled it
            known[row.annotation_id].n_objects = int(labels.max())
        channels: dict[str, np.ndarray] = {}
        for c, name in enumerate(_channels(ts, image)):
            unit = row
            if c == annotated and name not in names:  # called otherwise in this image
                as_drawn.add(name)
            if row.projection and name not in as_drawn:
                unit = row.model_copy(update={"projection": "max"})
            same = unit is row and c == annotated
            channels[name] = pixels if same else read_unit(source, unit, c)
        where = place(row, image) | {"checked_by_person": "no"}
        if checked(row):
            where["checked_by_person"] = "yes"
        write_tiff(folder / "labels" / where["label_image"], labels, pixel_size)
        found = _measure(labels, channels, pixel_size)
        mean = {f"mean_{k}": found[k].mean() for k in ("area_px", "area_um2")}
        images.append({**where, "objects": len(found), **mean})
        objects.append(pd.DataFrame({**where, **found}, index=found.index))
        yield done, len(rows)

    seen = [image["checked_by_person"] == "yes" for image in images]
    text = _readme(ts, rows, seen, sum(map(len, objects)))
    atomic_write(
        folder / "README.txt", lambda tmp: tmp.write_text(text, encoding="utf-8")
    )
    for name, table in (
        ("objects.csv", pd.concat([o for o in objects if len(o)] or objects)),
        ("images.csv", pd.DataFrame(images)),
    ):
        # The mark at the start tells Excel how to read "µ".
        write = partial(
            table.to_csv, index=False, float_format="%.7g", encoding="utf-8-sig"
        )
        atomic_write(folder / name, write)
    return folder


def _places(
    ts: TrainingSet, rows: list[Row]
) -> Callable[[Row, object], dict[str, Any]]:
    """Gives for a row and its image the columns that say which one it is, and a file
    name of its own."""
    config, taken, files = ts.config, set(_TAKEN), set[str]()
    conditions = sorted({key for r in rows for key in r.well_metadata})
    columns = {key: _unlike(key, taken) for key in conditions}
    on_plates = config.source == "zarr" and any(r.well for r in rows)
    refs = discover_zarr_images(config.zarr) if on_plates else []
    plates = {ref.uri: ref.plate for ref in refs}
    several_t = len({r.timepoint for r in rows}) > 1
    several_z = len({r.z_slice for r in rows if not r.projection}) > 1

    def place(row: Row, image: object) -> dict[str, Any]:
        get_plate = getattr(image, "getPlate", None) if row.well else None
        plate = get_plate() if get_plate else None
        spot = {
            "plate": plate.getName() if plate else plates.get(row.image_uri, ""),
            "well": row.well,
            "field": int(row.field) + 1 if row.field.isdecimal() else row.field,
        }
        part: dict[str, int] = {}
        if several_t:
            part["timepoint"] = row.timepoint + 1
        if several_z:
            part["slice"] = row.z_slice + 1
        if row.is_patch:
            part |= {"patch_x": row.patch_x, "patch_y": row.patch_y}
        named = [str(v) for v in spot.values() if v != ""] if row.well else []
        named = named or [re.sub(r"\.tiff?$", "", row.image_name)]
        named += [f"{key.removeprefix('patch_')[0]}{v}" for key, v in part.items()]
        name = re.sub(r"[^\w.-]+", "-", "_".join(named)).strip("-.")
        name = name[-150:] or row.annotation_id
        return {
            "image": row.image_name,
            "image_id": row.image_uri if row.image_id is None else row.image_id,
            **spot,
            **part,
            **{column: row.well_metadata.get(k, "") for k, column in columns.items()},
            "label_image": f"{_unlike(name, files)}.tif",
        }

    return place


def _measure(
    labels: np.ndarray, channels: dict[str, np.ndarray], pixel_size: PixelSize
) -> pd.DataFrame:
    """A row per object of ``labels`` (numbered 1..n)."""
    at = np.nonzero(labels)
    of = labels[at]

    def total(values: np.ndarray | None = None) -> np.ndarray:
        return np.bincount(of, values, minlength=int(labels.max()) + 1)[1:]

    area = total()
    _, y, x = pixel_size
    um2 = y * x if y and x else np.nan
    found = {"label": np.arange(1, len(area) + 1), "area_px": area}
    found["area_um2"] = area * um2
    found |= {f"centroid_{k}": total(p) / area for k, p in zip("yx", at, strict=True)}
    for name, pixels in channels.items():
        found[f"mean_intensity_{name}"] = total(pixels.reshape(labels.shape)[at]) / area
    return pd.DataFrame(found)


def _unlike(name: str, taken: set[str]) -> str:
    """``name``, with a number if it is in ``taken`` already, whatever the case: file
    systems may ignore it."""
    unique, number = name, 1
    while unique.lower() in taken:
        number += 1
        unique = f"{name}_{number}"
    taken.add(unique.lower())
    return unique


def _channels(ts: TrainingSet, image: object) -> list[str]:
    """What each channel of the image is called; else what the set calls it."""
    names = dict(enumerate(ts.image_source.channel_names(image)))
    names = names or {c: name for c, name, _ in ts.config.display.specs()}
    taken: set[str] = set()
    size = ts.image_source.metadata(image).size_c
    return [_unlike(names.get(c) or f"ch{c}", taken) for c in range(size)]


def _labels(ts: TrainingSet, row: Row, pixels: np.ndarray) -> np.ndarray:
    """The row's labels with the objects numbered 1..n."""
    mask = ts.saved_mask(row)
    if mask is None or np.squeeze(mask).shape != np.squeeze(pixels).shape:
        raise ValueError(
            f"The labels of {row.image_name} cannot be found, or are not of the size of "
            "the image. Open the set again and label it once more."
        )
    if row.mask_digest and pixel_digest(mask) != row.mask_digest:
        raise IntegrityError(
            f"The labels of {row.image_name} are not what was saved "
            f"({row.annotation_id}). No tables were written."
        )
    mask = mask.reshape(pixels.shape)
    ids = np.unique(mask[mask != 0])
    kind = np.uint16 if ids.size <= np.iinfo(np.uint16).max else np.uint32
    return np.where(mask != 0, np.searchsorted(ids, mask) + 1, 0).astype(kind)


def _readme(ts: TrainingSet, rows: list[Row], seen: list[bool], n_objects: int) -> str:
    """The columns, and where the labels come from in sentences for a methods section.
    No names of people, and no date, so that saving again gives the same text."""
    config = ts.config
    said = [
        f"{count(n_objects, 'object')} in {count(len(rows), 'image')} of the "
        f'set "{config.name}".',
        f"A person drew, corrected or accepted the labels of {count(sum(seen), 'image')}.",
    ]
    sessions = {s.id: s for s in config.sessions}
    models: Counter[str] = Counter()
    for session, row in ((sessions.get(r.session), r) for r in rows):
        if session and session.tool and session.tool != EXTERNAL_TOOL:
            model = f" (model {session.model})" if session.model else ""
            models[f"{session.tool}{model} made the labels of"] += 1
        elif row.segmented_with:
            model = row.segmented_with.split()[0]
            models[f"A person started from what {model} found in"] += 1
    said += [f"{text} {count(n, 'image')}." for text, n in sorted(models.items())]
    weakest = weakest_kept(config)
    if weakest.concerns(r for r, ok in zip(rows, seen, strict=True) if not ok):
        said.append(f"{weakest.words} Not all labels there were checked.")
    if projections := sorted({r.projection for r in rows if r.projection}):
        said.append(
            f"Z-stacks were projected ({', '.join(projections)}) for the labelled and "
            "training channels; the other channels by their maximum."
        )
    said.append(f"Saved with omero-annotate-ai {_software_version()}.")
    return without_paths("\n".join(said)) + "\n\n" + _COLUMNS
