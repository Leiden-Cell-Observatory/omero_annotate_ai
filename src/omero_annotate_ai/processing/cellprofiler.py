"""Save a training set's outlines for CellProfiler.

:func:`save_for_cellprofiler` writes one folder: per annotated image every channel as a
TIFF, the outlines as a 16-bit label image, and ``load_data.csv`` for CellProfiler's
LoadData module (``Image_FileName_<name>``, ``Image_ObjectsFileName_<name>``,
``Metadata_<key>``). ``outlines_<page>.png`` shows every image with its outlines, to
look through before measuring.
"""

from __future__ import annotations

import csv
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import tifffile
from PIL import Image, ImageDraw, ImageFont

from ..bundle import atomic_write, pixel_digest
from ..errors import IntegrityError
from ..sources import read_unit
from ..sources.zarr_discovery import discover_zarr_images
from ..trainingset import EXTERNAL_TOOL
from .bia_data import changed_input

if TYPE_CHECKING:
    from ..rows import Row
    from ..trainingset import TrainingSet

CSV_NAME = "load_data.csv"
_MAX_OBJECTS = int(np.iinfo(np.uint16).max)

_TILE, _CAPTION, _COLUMNS, _PER_PAGE = 320, 22, 5, 30
_PINK = (245, 107, 181)  # the app's colour for objects


def save_for_cellprofiler(
    ts: TrainingSet,
    folder: Path,
    *,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Write the set's annotated images and outlines to ``folder``; returns the CSV.

    Excluded and open units are left out. Channels are read as the app showed them:
    a projected set projects the drawn and training channels as it does, the other
    channels by their maximum. ``Metadata_Checked`` is ``yes`` when a person drew,
    corrected or accepted the outlines, ``no`` when only a model did. Files of the
    same name are replaced; ``progress(done, total)`` is called after each image.

    Raises:
        ValueError: Nothing is annotated yet, the set is volumetric, images differ
            in their number of channels, or an image has over 65,535 objects.
        IntegrityError: An image or outline no longer has the pixels recorded when
            it was annotated.
    """
    ts.refresh()  # colleagues' outlines
    ts._merge_remote_config()  # their sessions, and what they checked
    config = ts.config
    rows = sorted(
        (r for r in ts.units() if r.processed and not r.excluded),
        key=lambda r: (r.well, r.field, r.image_name, r.annotation_id),
    )
    if not rows:
        raise ValueError("No outlined images to save yet. Outline one first.")
    if any(r.is_volumetric for r in rows):
        raise ValueError(
            "This set outlines z-stacks, and CellProfiler's LoadData reads flat "
            "images only."
        )

    source = ts.image_source
    images = {r.image_uri: source.get_image(r.image_uri) for r in rows}
    sizes = {uri: source.metadata(image).size_c for uri, image in images.items()}
    n_channels = max(sizes.values())
    for row in rows:
        if sizes[row.image_uri] != n_channels:
            raise ValueError(
                f"{row.image_name} has {sizes[row.image_uri]} channel(s) and other "
                f"images have {n_channels}; CellProfiler needs the same channels in "
                "every image."
            )

    taken: set[str] = set()
    first_class = config.classes[0].name if config.classes else ""
    objects = _name(first_class, "Objects", taken)
    taken.add("objects")  # the label images are <id>_objects.tif
    channels = [
        _name(label, f"ch{c}", taken)
        for c, label in enumerate(_channel_labels(ts, images[rows[0].image_uri]))
    ]
    plates = _plates(ts, rows, images)
    keys = sorted({key for r in rows for key in r.well_metadata})
    used = {"image", "plate", "well", "checked"}
    key_columns = {key: "Metadata_" + _name(key, "key", used) for key in keys}
    checked = _checked(ts)
    drawn = {config.label_channel(), *config.training_channels()}

    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / CSV_NAME
    csv_path.unlink(missing_ok=True)  # a stopped save must not look complete
    for old in folder.glob("outlines_*.png"):
        old.unlink()
    records: list[dict[str, str]] = []
    tiles: list[Image.Image] = []
    for done, row in enumerate(rows, start=1):
        record: dict[str, str] = {}
        annotated = row.channel if row.channel >= 0 else config.label_channel()
        drawn_on = np.empty((0, 0))
        for c, name in enumerate(channels):
            unit = row
            if row.projection and c not in drawn:
                unit = row.model_copy(update={"projection": "max"})
            pixels = read_unit(source, unit, c)
            if c == annotated:
                drawn_on = pixels
                change = changed_input(row, pixels)
                if change is not None:
                    raise IntegrityError(
                        f"Images on the server no longer match what was outlined: "
                        f"{change}. Nothing was saved."
                    )
            record[f"Image_FileName_{name}"] = _write(
                folder, f"{row.annotation_id}_{name}.tif", pixels
            )
            record[f"Image_PathName_{name}"] = str(folder)
        labels = _labels(ts, row, drawn_on.shape)
        record[f"Image_ObjectsFileName_{objects}"] = _write(
            folder, f"{row.annotation_id}_objects.tif", labels
        )
        record[f"Image_ObjectsPathName_{objects}"] = str(folder)
        record["Metadata_Image"] = row.image_name
        record["Metadata_Plate"] = plates.get(row.image_uri, "")
        record["Metadata_Well"] = row.well
        record["Metadata_Checked"] = "yes" if checked(row) else "no"
        for key, column in key_columns.items():
            record[column] = row.well_metadata.get(key, "")
        records.append(record)
        caption = " ".join(filter(None, (row.well, row.image_name)))
        if record["Metadata_Checked"] == "no":
            caption = f"not checked: {caption}"
        tiles.append(_tile(drawn_on, labels, caption))
        if len(tiles) == _PER_PAGE or done == len(rows):
            _write_page(
                folder / f"outlines_{(done - 1) // _PER_PAGE + 1:02}.png", tiles
            )
            tiles = []
        if progress is not None:
            progress(done, len(rows))

    atomic_write(csv_path, lambda tmp: _write_csv(tmp, records))
    return csv_path


def _write_csv(path: Path, records: list[dict[str, str]]) -> None:
    # No byte order mark: CellProfiler would read it as part of the first column name.
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _write(folder: Path, name: str, pixels: np.ndarray) -> str:
    atomic_write(
        folder / name,
        lambda tmp: tifffile.imwrite(tmp, pixels, photometric="minisblack"),
    )
    return name


def _name(text: str, fallback: str, taken: set[str]) -> str:
    """``text`` as a CellProfiler name (letters, digits, ``_``; starts with a letter),
    unlike any in ``taken`` also when case is ignored, as file systems may."""
    name = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or fallback
    if not name[0].isalpha():
        name = f"ch{name}"
    unique, number = name, 1
    while unique.lower() in taken:
        number += 1
        unique = f"{name}_{number}"
    taken.add(unique.lower())
    return unique


def _channel_labels(ts: TrainingSet, image: object) -> Iterable[str]:
    """OMERO's channel names; else the names the set gives its channels."""
    labels = getattr(image, "getChannelLabels", None)
    if labels is not None:
        return [str(label) for label in labels()]
    shown = {c: name for c, name, _ in ts.config.display.specs()}
    size_c = ts.image_source.metadata(image).size_c
    return [shown.get(c, f"ch{c}") for c in range(size_c)]


def _plates(
    ts: TrainingSet, rows: list[Row], images: dict[str, object]
) -> dict[str, str]:
    """``{image_uri: plate name}``; rows carry the well but not its plate."""
    in_wells = {r.image_uri for r in rows if r.well}
    if not in_wells:
        return {}
    config = ts.config
    if config.source == "zarr":
        refs = discover_zarr_images(config.zarr)
        return {ref.uri: ref.plate for ref in refs}
    plates: dict[str, str] = {}
    for uri in in_wells:
        get_plate = getattr(images[uri], "getPlate", None)
        plate = None if get_plate is None else get_plate()
        if plate is not None:
            plates[uri] = str(plate.getName())
    return plates


def _checked(ts: TrainingSet) -> Callable[[Row], bool]:
    """Whether a person has seen a row's outlines, from what the set records."""
    config = ts.config
    own = config.extensions.get("omero_annotate_ai", {})
    listed = set(own.get("checked", []))  # accepted unchanged while checking
    sessions = {s.id: s for s in config.sessions}

    def checked(row: Row) -> bool:
        if row.annotation_id in listed:
            return True
        session = sessions.get(row.session)
        if session is None:
            return False
        if session.tool is None:  # drawn, corrected or accepted in this package
            return True
        # A run on all images copies the hand outlines in without naming a tool.
        return "outlined_in" in own and session.tool == EXTERNAL_TOOL

    return checked


def _labels(ts: TrainingSet, row: Row, shape: tuple[int, ...]) -> np.ndarray:
    """The row's outlines as uint16 with the objects numbered 1..n."""
    mask = ts.saved_mask(row)
    if mask is None:
        raise ValueError(
            f"The outlines of {row.image_name} are neither in the set's folder nor "
            "on OMERO. Open the set again and outline it once more."
        )
    if row.mask_digest and pixel_digest(mask) != row.mask_digest:
        raise IntegrityError(
            f"The outlines of {row.image_name} no longer match what was saved "
            f"({row.annotation_id}). Nothing was saved."
        )
    mask = np.squeeze(mask)
    if mask.shape != np.squeeze(np.empty(shape, bool)).shape:
        raise ValueError(
            f"The outlines of {row.image_name} are {mask.shape} pixels and the "
            f"image is {shape}."
        )
    mask = mask.reshape(shape)
    ids = np.unique(mask[mask != 0])
    if ids.size > _MAX_OBJECTS:
        raise ValueError(
            f"{row.image_name} has {ids.size:,} objects; a 16-bit label image holds "
            f"{_MAX_OBJECTS:,} at most."
        )
    return np.where(mask != 0, np.searchsorted(ids, mask) + 1, 0).astype(np.uint16)


def _tile(pixels: np.ndarray, labels: np.ndarray, caption: str) -> Image.Image:
    """One image, scaled down, with its outlines and a line saying which it is."""
    low, high = np.percentile(pixels, (1, 99.8))
    gray = np.clip((pixels - low) / max(high - low, 1) * 255, 0, 255).astype(np.uint8)
    scale = _TILE / max(gray.shape)
    size = (
        max(round(gray.shape[1] * scale), 1),
        max(round(gray.shape[0] * scale), 1),
    )
    small = np.array(Image.fromarray(gray).resize(size).convert("RGB"))
    # Outlines are drawn after scaling, so a line stays one pixel wide.
    ids = np.array(Image.fromarray(labels).resize(size, Image.Resampling.NEAREST))
    padded = np.pad(ids, 1, mode="edge")
    neighbours = (
        padded[:-2, 1:-1],
        padded[2:, 1:-1],
        padded[1:-1, :-2],
        padded[1:-1, 2:],
    )
    small[(ids != 0) & np.any([ids != n for n in neighbours], axis=0)] = _PINK
    tile = Image.new("RGB", (_TILE, size[1] + _CAPTION))
    tile.paste(Image.fromarray(small), (0, 0))
    ImageDraw.Draw(tile).text(
        (4, size[1] + 4), caption, fill="white", font=ImageFont.load_default(size=13)
    )
    return tile


def _write_page(path: Path, tiles: list[Image.Image]) -> None:
    columns = min(_COLUMNS, len(tiles))
    lines = (len(tiles) - 1) // columns + 1
    gap = 6
    width, height = _TILE + gap, max(tile.height for tile in tiles) + gap
    page = Image.new("RGB", (columns * width + gap, lines * height + gap), (40, 45, 60))
    for i, tile in enumerate(tiles):
        line, column = divmod(i, columns)
        page.paste(tile, (gap + column * width, gap + line * height))
    atomic_write(path, lambda tmp: page.save(tmp, format="PNG"))
