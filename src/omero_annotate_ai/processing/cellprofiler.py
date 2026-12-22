"""Save a training set's outlines for CellProfiler.

:func:`save_for_cellprofiler` writes one folder: per annotated image every channel as a
TIFF, the outlines as a 16-bit label image, and ``load_data.csv`` for CellProfiler's
LoadData module (``Image_FileName_<name>``, ``Image_ObjectsFileName_<name>``,
``Metadata_<key>``). ``outlines_<page>.png`` shows every image with its outlines, to
look through before measuring, and ``methods.txt`` says in a few sentences who or what
made the outlines.

Names of images and conditions are written as they are, as LoadData needs them. A
spreadsheet program takes one that starts with ``=``, ``+``, ``-`` or ``@`` for a formula:
do not open the CSV of somebody you do not trust in one.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Callable, Collection, Generator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from ..bundle import atomic_write, pixel_digest, write_tiff
from ..errors import IntegrityError
from ..rows import EXTERNAL_TOOL, checked_by_person
from ..sharing import without_paths
from ..sources import PixelSize, read_unit
from ..sources.zarr_discovery import discover_zarr_images
from ..trainingset import _software_version
from .bia_data import changed_input
from .model_record import weakest_kept

if TYPE_CHECKING:
    from ..rows import Row
    from ..trainingset import TrainingSet

CSV_NAME = "load_data.csv"
PART_OF_ALL = (
    "This set holds only the images chosen to train and test on, which need not be "
    "all of the plate or dataset."
)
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

    See :func:`saving`, which does the same image by image; ``progress(done, total)``
    is called after each one.
    """
    steps = saving(ts, folder)
    while True:
        try:
            done, total = next(steps)
        except StopIteration as end:
            return end.value
        if progress is not None:
            progress(done, total)


def saving(
    ts: TrainingSet, folder: Path, wrong: Collection[str] = ()
) -> Generator[tuple[int, int], None, Path]:
    """Save for CellProfiler one image at a time, so that whoever runs it can do
    other work in between, or stop: yields ``(done, total)``, returns the CSV.

    Excluded and open units are left out. Channels are read as the app showed them:
    a projected set projects the drawn and training channels as it does, the other
    channels by their maximum. A file named after a channel holds that channel, also
    where an image has its channels in another order. Sets of several timepoints,
    slices or patches get columns for them. ``Metadata_Checked`` is ``yes`` when a person drew,
    corrected or accepted the outlines, ``no`` when only a model did, or for the ids in
    ``wrong``, which a person found to need correcting. Files of the
    same name are replaced; the CSV is written last.

    Raises:
        ValueError: Nothing is annotated yet, the set is volumetric, images differ
            in their number of channels or in the names of them, or an image has over
            65,535 objects.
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
    metas = {uri: source.metadata(image) for uri, image in images.items()}
    n_channels = max(meta.size_c for meta in metas.values())
    for row in rows:
        if metas[row.image_uri].size_c != n_channels:
            raise ValueError(
                f"{row.image_name} has {metas[row.image_uri].size_c} channel(s) and other "
                f"images have {n_channels}; CellProfiler needs the same channels in "
                "every image."
            )

    taken: set[str] = set()
    first_class = config.classes[0].name if config.classes else ""
    objects = _name(first_class, "Objects", taken)
    taken.add("objects")  # the label images are <id>_objects.tif
    labels_of = {uri: _channel_labels(ts, image) for uri, image in images.items()}
    order = _channel_order(rows, labels_of)
    channels = [
        _name(label, f"ch{c}", taken)
        for c, label in enumerate(labels_of[rows[0].image_uri])
    ]
    plates = _plates(ts, rows, images)
    keys = sorted({key for r in rows for key in r.well_metadata})
    places = _places(rows)
    used = {"image", "plate", "well", "checked", *(name.lower() for name in places)}
    key_columns = {key: "Metadata_" + _name(key, "key", used) for key in keys}
    checked = checked_by_person(config, ts.history.checked().difference(wrong))
    drawn = {config.label_channel(), *config.training_channels()}

    folder = Path(folder).expanduser().resolve()
    folder.mkdir(parents=True, exist_ok=True)
    csv_path = folder / CSV_NAME
    csv_path.unlink(missing_ok=True)  # a stopped save must not look complete
    for old in folder.glob("outlines_*.png"):
        old.unlink()
    records: list[dict[str, str]] = []
    tiles: list[Image.Image] = []
    n_objects = 0
    for done, row in enumerate(rows, start=1):
        record: dict[str, str] = {}
        annotated = _drawn_channel(ts, row)
        pixel_size = metas[row.image_uri].pixel_size
        drawn_on = read_unit(source, row, annotated)
        change = changed_input(row, drawn_on)
        if change is not None:
            raise IntegrityError(
                f"Images on the server no longer match what was outlined: "
                f"{change}. No load_data.csv was written."
            )
        for c, name in enumerate(channels):
            unit, channel = row, order[row.image_uri][c]
            if row.projection and c not in drawn:
                unit = row.model_copy(update={"projection": "max"})
            pixels = (
                drawn_on
                if unit is row and channel == annotated
                else read_unit(source, unit, channel)
            )
            record[f"Image_FileName_{name}"] = _write(
                folder, f"{row.annotation_id}_{name}.tif", pixels, pixel_size
            )
            record[f"Image_PathName_{name}"] = str(folder)
        labels = _labels(ts, row, drawn_on.shape)
        n_objects += int(labels.max())
        record[f"Image_ObjectsFileName_{objects}"] = _write(
            folder, f"{row.annotation_id}_objects.tif", labels, pixel_size
        )
        record[f"Image_ObjectsPathName_{objects}"] = str(folder)
        record["Metadata_Image"] = row.image_name
        record["Metadata_Plate"] = plates.get(row.image_uri, "")
        record["Metadata_Well"] = row.well
        record["Metadata_Checked"] = "yes" if checked(row) else "no"
        for name, place in places.items():
            record[f"Metadata_{name}"] = str(place(row))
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
        yield done, len(rows)

    seen = [record["Metadata_Checked"] == "yes" for record in records]
    drawn_on_names = Counter(
        labels_of[r.image_uri][_drawn_channel(ts, r)] for r in rows
    )
    text = _methods(ts, rows, seen, n_objects, drawn_on_names)
    atomic_write(
        folder / "methods.txt", lambda tmp: tmp.write_text(text, encoding="utf-8")
    )
    atomic_write(csv_path, lambda tmp: _write_csv(tmp, records))
    return csv_path


def _write_csv(path: Path, records: list[dict[str, str]]) -> None:
    # No byte order mark: CellProfiler would read it as part of the first column name.
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def _write(folder: Path, name: str, pixels: np.ndarray, pixel_size: PixelSize) -> str:
    write_tiff(folder / name, pixels, pixel_size)
    return name


def _name(text: str, fallback: str, taken: set[str]) -> str:
    """``text`` as a CellProfiler name (letters, digits, ``_``; starts with a letter),
    unlike any in ``taken`` also when case is ignored, as file systems may."""
    text = re.sub("[\N{MICRO SIGN}\N{GREEK SMALL LETTER MU}]", "u", text)  # not an M
    name = re.sub(r"[^A-Za-z0-9_]+", "_", text).strip("_") or fallback
    if not name[0].isalpha():
        name = f"ch{name}"
    unique, number = name, 1
    while unique.lower() in taken:
        number += 1
        unique = f"{name}_{number}"
    taken.add(unique.lower())
    return unique


def _channel_labels(ts: TrainingSet, image: object) -> list[str]:
    """The image's channel names; else the names the set gives its channels."""
    if names := ts.image_source.channel_names(image):
        return list(names)
    shown = {c: name for c, name, _ in ts.config.display.specs()}
    size_c = ts.image_source.metadata(image).size_c
    return [shown.get(c, f"ch{c}") for c in range(size_c)]


def _channel_order(
    rows: list[Row], labels_of: dict[str, list[str]]
) -> dict[str, list[int]]:
    """Per image, where the channels of the first image are, found by their names.

    Raises:
        ValueError: The names are not the same set, or not unique and in another order.
    """
    first = rows[0]
    wanted = labels_of[first.image_uri]
    order: dict[str, list[int]] = {}
    differ: dict[str, str] = {}
    for row in rows:
        labels = labels_of[row.image_uri]
        if labels == wanted:
            order[row.image_uri] = list(range(len(labels)))
        elif sorted(labels) == sorted(wanted) and len(set(labels)) == len(labels):
            order[row.image_uri] = [labels.index(name) for name in wanted]
        else:
            differ[row.image_uri] = f"{row.image_name} ({', '.join(labels)})"
    if differ:
        named = ", ".join(list(differ.values())[:3])
        more = f" and {len(differ) - 3} more" if len(differ) > 3 else ""
        raise ValueError(
            f"The channels of {named}{more} cannot be matched by name to those of "
            f"{first.image_name} ({', '.join(wanted)}). Give the channels the same "
            "names in OMERO, each name once, and save again."
        )
    return order


def _drawn_channel(ts: TrainingSet, row: Row) -> int:
    return row.channel if row.channel >= 0 else ts.config.label_channel()


def _places(rows: list[Row]) -> dict[str, Callable[[Row], int]]:
    """What tells the rows of one image apart, as columns; counted from 0 like the
    set's table. Empty for a set of whole images at one timepoint."""
    places: dict[str, Callable[[Row], int]] = {}
    if len({r.timepoint for r in rows}) > 1:
        places["Timepoint"] = lambda r: r.timepoint
    if len({r.z_slice for r in rows if not r.projection}) > 1:
        places["ZSlice"] = lambda r: r.z_slice
    if any(r.is_patch for r in rows):
        places["PatchX"] = lambda r: r.patch_x
        places["PatchY"] = lambda r: r.patch_y
    return places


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


def _methods(
    ts: TrainingSet,
    rows: list[Row],
    seen: list[bool],
    n_objects: int,
    drawn_on: Counter[str],
) -> str:
    """Where the outlines come from, in sentences for a methods section.

    Only what the set records: no names of people, and no date, so that saving
    again gives the same text.
    """
    config = ts.config
    sentences = [
        f"{_count(n_objects, 'object')} {'was' if n_objects == 1 else 'were'} "
        f"outlined in {_count(len(rows), 'image')} "
        f'of the set "{config.name}".',
        f"A person drew, corrected or accepted the outlines of "
        f"{_count(sum(seen), 'image')}.",
    ]
    sessions = {s.id: s for s in config.sessions}
    made: dict[str, list[bool]] = {}  # model -> was each of its images checked
    for row, checked in zip(rows, seen, strict=True):
        session = sessions.get(row.session)
        if session is None or session.tool in (None, EXTERNAL_TOOL):
            continue
        name = f"{session.tool} (model {session.model})" if session.model else None
        made.setdefault(name or str(session.tool), []).append(checked)
    for name, checks in sorted(made.items()):
        sentences.append(
            f"{name} made the outlines of {_count(len(checks), 'image')}, of "
            f"which a person checked {sum(checks)}."
        )
    if unknown := len(rows) - sum(seen) - sum(c.count(False) for c in made.values()):
        sentences.append(
            f"For {_count(unknown, 'image')} the set does not record that a person "
            "saw the outlines."
        )
    by_tool = {n for n, s in sessions.items() if s.tool is not None}  # told above
    proposed = [r for r in rows if r.segmented_with and r.session not in by_tool]
    if proposed:
        models = ", ".join(sorted({str(r.segmented_with).split()[0] for r in proposed}))
        sentences.append(
            f"In {_count(len(proposed), 'image')} the outlining started from "
            f"proposals of {models}."
        )
    if len(drawn_on) > 1:  # images with their channels in another order
        where = " and on ".join(
            f"{name} in {_count(n, 'image')}" for name, n in drawn_on.items()
        )
        sentences.append(f"The outlines were drawn on {where}.")
    units = ts.units()
    if excluded := sum(r.excluded for r in units):
        sentences.append(f"Images left out on purpose: {excluded}.")
    if pending := sum(not r.processed for r in units):
        sentences.append(f"Images not outlined, so not included: {pending}.")
    if not config.training.segment_all:
        sentences.append(PART_OF_ALL)
    weakest = weakest_kept(config)
    if weakest.concerns(
        r for r, checked in zip(rows, seen, strict=True) if not checked
    ):
        sentences.append(f"{weakest.words} Not all outlines there were checked.")
    if projections := sorted({r.projection for r in rows if r.projection}):
        sentences.append(
            f"Z-stacks were projected ({', '.join(projections)}) for the outlined "
            "channel; other fluorescence channels by their maximum."
        )
    sentences.append(f"Saved with omero-annotate-ai {_software_version()}.")
    return without_paths("\n".join(sentences)) + "\n"


def _count(n: int, noun: str) -> str:
    return f"{n:,} {noun}{'' if n == 1 else 's'}"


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
            f"({row.annotation_id}). No load_data.csv was written."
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


def outlined(
    pixels: np.ndarray, labels: np.ndarray, longest: int, line: int = 1
) -> np.ndarray:
    """An image scaled to ``longest`` pixels with its outlines, ``line`` pixels wide,
    as RGB."""
    values = np.nan_to_num(pixels.astype(np.float64))  # also 1-bit and missing pixels
    low, high = np.percentile(values, (1, 99.8))
    gray = np.clip((values - low) / ((high - low) or 1) * 255, 0, 255).astype(np.uint8)
    scale = longest / max(gray.shape)
    size = (
        max(round(gray.shape[1] * scale), 1),
        max(round(gray.shape[0] * scale), 1),
    )
    small = np.array(Image.fromarray(gray).resize(size).convert("RGB"))
    # Outlines are drawn after scaling, so a line stays one pixel wide.
    numbers = labels.astype(np.int32)  # a type Pillow can scale
    ids = np.array(Image.fromarray(numbers).resize(size, Image.Resampling.NEAREST))
    padded, inner = np.pad(ids, line, mode="edge"), slice(line, -line)
    neighbours = (
        padded[: -2 * line, inner],
        padded[2 * line :, inner],
        padded[inner, : -2 * line],
        padded[inner, 2 * line :],
    )
    small[(ids != 0) & np.any([ids != n for n in neighbours], axis=0)] = _PINK
    return small


def _tile(pixels: np.ndarray, labels: np.ndarray, caption: str) -> Image.Image:
    """One image, scaled down, with its outlines and a line saying which it is."""
    small = outlined(pixels, labels, _TILE)
    tile = Image.new("RGB", (_TILE, small.shape[0] + _CAPTION))
    tile.paste(Image.fromarray(small), (0, 0))
    ImageDraw.Draw(tile).text(
        (4, small.shape[0] + 4),
        caption,
        fill="white",
        font=ImageFont.load_default(size=13),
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
