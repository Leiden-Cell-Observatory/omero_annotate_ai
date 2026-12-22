"""What the explore and overview pages see of the images of a set, read once (no Qt).

Of each image a small picture with its outlines (:class:`Thumb`), its objects measured
and cut out (:mod:`.population`), and how many objects it has. They are kept in the
set's ``.scratch/explore/`` folder under a name that changes with the outlines or the
image, so a corrected mask is read again, and deleting the folder only costs time.

Everything here reads files and OMERO: call it on the thread that owns the connection.
Nothing writes to OMERO, claims an image or touches the set's own files.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import time
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import cv2
import numpy as np
from scipy import ndimage

from ..bundle import input_path, mask_path, pixel_digest, read_tiff
from ..errors import ConnectionFailed
from ..rows import Row
from ..sources.base import read_unit
from .population import Cut, NotMeasurable, UnitObjects, measure_objects

logger = logging.getLogger(__name__)

VERSION = 1
"""Part of every cache name: raise it when a file or a measurement changes."""
SIZE = 384
"""Longest side of a thumbnail, in pixels."""
SHARP = 2048
"""Longest side of the image in the larger preview."""
SLICE_SECONDS = 0.05
"""How long one job reads images before others get their turn on the worker."""

T = TypeVar("T")


# --- Reading an image and its outlines ------------------------------------------------


def _is_here(ts: Any, row: Row) -> bool:
    """Whether the image is in the set's folder (else it comes from the server)."""
    return input_path(ts.bundle_dir, row.annotation_id).exists()


def read_pixels(ts: Any, row: Row) -> np.ndarray:
    """The channel that is outlined: the folder's copy if it is the outlined one, else
    from where the images are."""
    if _is_here(ts, row):
        path = input_path(ts.bundle_dir, row.annotation_id)
        pixels = read_tiff(
            path, lambda: path.stat().st_size
        )  # it is saved uncompressed
        if row.input_digest is None or pixel_digest(pixels) == row.input_digest:
            return pixels
    ts.ensure_connected()
    return read_unit(ts.image_source, row, ts.config.label_channel())


def read_mask(ts: Any, row: Row) -> np.ndarray | None:
    """The saved outlines: the folder's copy if it is the one in the table, else the
    label file on OMERO. None without outlines, or when they are in neither place.

    Unlike ``TrainingSet.saved_mask`` a download is not kept in the set's folder:
    looking at everybody's outlines must not leave copies there that a later repair
    reports as different once a colleague corrects them.
    """
    if not row.processed or row.excluded:
        return None
    path = mask_path(ts.bundle_dir, row.annotation_id)
    if path.exists():
        mask = read_tiff(path, lambda: ts.most_pixels(row))
        if ts.is_local or row.label_id is None or pixel_digest(mask) == row.mask_digest:
            return mask
    if not ts.is_local and row.label_id is not None:
        ts.ensure_connected()
        return ts.download_mask(row, row.label_id)
    return None


def read_pixel_size(ts: Any, row: Row) -> float | None:
    """Micrometres per pixel of an OMERO image with square pixels, else None."""
    if ts.conn is None:
        return None
    image = ts.image_source.get_image(row.image_uri)
    if not hasattr(image, "getPixelSizeX"):
        return None
    try:
        x, y = (
            None if size is None else float(size.getValue())
            for size in (
                image.getPixelSizeX(units="MICROMETER"),
                image.getPixelSizeY(units="MICROMETER"),
            )
        )
    except Exception:  # noqa: BLE001 - e.g. stored in "pixels", which has no length
        return None
    if not x or not y or abs(x - y) > 0.01 * x:
        return None
    return x


# --- The small picture ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Thumb:
    """An image as small as it is shown. Its outlines are polygons, not drawn into the
    picture, so they stay sharp at any size and can be hidden."""

    pixels: np.ndarray
    """Grey values, uint8, contrast stretched."""
    shape: tuple[int, int]
    """Height and width of the full image: the outlines are in its pixels."""
    points: np.ndarray
    """Corners of all outlines after each other, ``(n, 2)`` as x, y."""
    starts: np.ndarray
    """Where each outline starts in ``points``, and the end of the last one."""
    n_objects: int | None
    """Objects in the mask; None for an image without one."""


def picture(pixels: np.ndarray, size: int) -> np.ndarray:
    """``pixels`` as an 8-bit image of at most ``size`` on its longest side, darkest to
    brightest (a stack as its maximum projection)."""
    plane = np.asarray(pixels)
    if plane.ndim == 3:
        plane = plane.max(axis=0)
    height, width = plane.shape
    if plane.dtype not in (np.uint8, np.uint16):
        plane = plane.astype(np.float32)
    scale = size / max(height, width)
    if scale < 1:
        plane = cv2.resize(
            plane,
            (max(1, round(width * scale)), max(1, round(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
    step = max(1, max(plane.shape) // 512)
    low, high = np.percentile(plane[::step, ::step], (0.5, 99.8))
    gray = (plane.astype(np.float32) - low) * (255 / max(float(high - low), 1e-9))
    return np.ascontiguousarray(np.clip(gray, 0, 255).astype(np.uint8))


def outlines(mask: np.ndarray, detail: float) -> tuple[np.ndarray, np.ndarray, int]:
    """The polygons around the objects of a label image, simplified to ``detail``
    pixels: ``(points, starts, number of objects)``."""
    labels = np.squeeze(np.asarray(mask))
    if labels.ndim == 3:
        count = count_labels(labels)
        labels = labels.max(axis=0)
    else:
        count = -1
    if labels.max(initial=0) > 1_000_000:  # label values may be anything
        values, labels = np.unique(labels, return_inverse=True)
        labels = labels.reshape(mask.shape[-2:]) + (values[0] != 0)
    points: list[np.ndarray] = []
    found = 0
    for value, box in enumerate(
        ndimage.find_objects(labels.astype(np.int32, copy=False)), start=1
    ):
        if box is None:
            continue
        found += 1
        inside = np.zeros(
            [side.stop - side.start + 2 for side in box], np.uint8
        )  # with an empty border
        inside[1:-1, 1:-1] = labels[box] == value
        contours, _ = cv2.findContours(
            inside, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        # Contours run through pixel centres; the padding shifted them by one.
        offset = (box[1].start - 0.5, box[0].start - 0.5)
        for contour in contours:
            line = cv2.approxPolyDP(contour, detail, True).reshape(-1, 2)
            points.append(line.astype(np.float32) + np.array(offset, np.float32))
    starts = np.cumsum([0, *(len(p) for p in points)], dtype=np.int32)
    joined = np.concatenate(points) if points else np.zeros((0, 2), np.float32)
    return joined, starts, found if count < 0 else count


def count_labels(mask: np.ndarray) -> int:
    return int(np.count_nonzero(np.unique(mask)))


def make_thumb(pixels: np.ndarray, mask: np.ndarray | None, size: int = SIZE) -> Thumb:
    """Image and outlines, both in as much detail as ``size`` pixels can show."""
    shape = (int(pixels.shape[-2]), int(pixels.shape[-1]))
    detail = max(0.5, 0.35 * max(shape) / size)
    if mask is None:
        points, starts = np.zeros((0, 2), np.float32), np.zeros(1, np.int32)
        count = None
    else:
        points, starts, count = outlines(mask, detail)
    return Thumb(picture(pixels, size), shape, points, starts, count)


def sharp_thumb(ts: Any, row: Row) -> Thumb:
    """The image in the detail of the larger preview (not kept)."""
    return make_thumb(read_pixels(ts, row), read_mask(ts, row), SHARP)


# --- The files ------------------------------------------------------------------------


def name_of(row: Row) -> str:
    """The name of what is kept of ``row``: another one as soon as its outlines or its
    image change."""
    state = (
        VERSION,
        row.processed,
        row.excluded,
        row.mask_digest,
        row.input_digest,
        row.label_id,
        row.annotation_updated_at,
    )
    key = hashlib.sha256(repr(state).encode()).hexdigest()[:16]
    return f"{row.annotation_id}-{key}"


def _folder(ts: Any) -> Path:
    return ts.bundle_dir / ".scratch" / "explore"


def thumb_path(ts: Any, row: Row) -> Path:
    return _folder(ts) / f"{name_of(row)}.thumb.npz"


def objects_path(ts: Any, row: Row) -> Path:
    return _folder(ts) / f"{name_of(row)}.objects.npz"


def drop_outdated(ts: Any, rows: Iterable[Row]) -> None:
    """Remove what is kept of outlines that changed since."""
    current = {name_of(row) for row in rows}
    for path in _folder(ts).glob("*.npz"):
        if path.name.rsplit(".", 2)[0] not in current:
            path.unlink(missing_ok=True)


def _store(path: Path, **arrays: Any) -> None:
    # Not bundle.atomic_write: waiting for the disk would take longer than making the
    # file, and one lost in a crash is simply made again.
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(f".{path.name}.tmp")
        with temp.open("wb") as file:
            np.savez(file, **arrays)
        temp.replace(path)
    except OSError:  # a full or read-only disk: it is only a cache
        logger.debug("Could not keep %s", path, exc_info=True)


def _kept(path: Path, read: Callable[[Any], T]) -> T | None:
    if not path.exists():
        return None
    try:
        with np.load(path) as data:
            return read(data)
    except Exception:  # noqa: BLE001 - whatever is wrong with it: made again
        logger.warning("Damaged cache file %s", path, exc_info=True)
        return None


def load_thumb(ts: Any, row: Row) -> Thumb:
    """The small picture of an image with its outlines, kept or made now."""

    def kept(data: Any) -> Thumb:
        count = int(data["n_objects"])
        return Thumb(
            np.asarray(cv2.imdecode(data["jpeg"], cv2.IMREAD_GRAYSCALE)),
            (int(data["shape"][0]), int(data["shape"][1])),
            data["points"],
            data["starts"],
            None if count < 0 else count,
        )

    thumb = _kept(thumb_path(ts, row), kept)
    if thumb is None:
        far = not _is_here(ts, row)
        pixels, mask = read_pixels(ts, row), read_mask(ts, row)
        thumb = _make_thumb(ts, row, pixels, mask)
        if far and mask is not None:  # downloading was the slow part: use it all
            with contextlib.suppress(NotMeasurable):  # said with the objects
                _make_objects(ts, row, pixels, mask)
    return thumb


def _make_thumb(
    ts: Any, row: Row, pixels: np.ndarray, mask: np.ndarray | None
) -> Thumb:
    thumb = make_thumb(pixels, mask)
    if row.processed and not row.excluded and mask is None:
        return thumb  # its outlines may come back: do not keep it without them
    _, jpeg = cv2.imencode(".jpg", thumb.pixels, [cv2.IMWRITE_JPEG_QUALITY, 85])
    count = thumb.n_objects
    _store(
        thumb_path(ts, row),
        jpeg=jpeg,
        shape=np.array(thumb.shape),
        points=thumb.points,
        starts=thumb.starts,
        n_objects=np.array(-1 if count is None else count),
    )
    if count is not None:
        _keep_count(ts, row, count)
    return thumb


def load_objects(ts: Any, row: Row) -> UnitObjects:
    """The objects of one saved image, kept or measured now.

    Raises:
        NotMeasurable: Its outlines are missing, a volume, or of another size.
    """

    def kept(data: Any) -> UnitObjects:
        size = float(data["pixel_size"])
        height, width = data["shape"].tolist()
        return UnitObjects(
            data["table"], size if np.isfinite(size) else None, (height, width)
        )

    objects = _kept(objects_path(ts, row), kept)
    if objects is None:
        if row.is_volumetric:
            raise NotMeasurable("Its outlines are a volume; only flat images are")
        mask = read_mask(ts, row)
        if mask is None:
            raise NotMeasurable(
                "Its outlines are neither on this computer nor on OMERO"
            )
        far = not _is_here(ts, row)
        pixels = read_pixels(ts, row)
        objects = _make_objects(ts, row, pixels, mask)
        if far:
            _make_thumb(ts, row, pixels, mask)
    return objects


def _make_objects(
    ts: Any, row: Row, pixels: np.ndarray, mask: np.ndarray
) -> UnitObjects:
    table, cuts = measure_objects(mask, pixels)
    size = read_pixel_size(ts, row)
    objects = UnitObjects(table, size, (mask.shape[0], mask.shape[1]))
    contours = [c for cut in cuts for c in cut.contours]
    _store(
        objects_path(ts, row),
        table=table,
        pixel_size=np.array(size or np.nan),
        shape=np.array(objects.shape),
        shapes=np.array([c.pixels.shape for c in cuts], np.int32).reshape(-1, 2),
        pixels=np.concatenate(
            [np.zeros(0, np.uint8), *(c.pixels.ravel() for c in cuts)]
        ),
        n_contours=np.array([len(c.contours) for c in cuts], np.int32),
        n_points=np.array([len(c) for c in contours], np.int32),
        points=np.concatenate([np.zeros((0, 2), np.int32), *contours]).astype(np.int32),
    )
    _keep_count(ts, row, len(table))
    return objects


def load_cuts(ts: Any, row: Row) -> list[Cut]:
    """The cut-outs of the objects of a measured image, in the order of its table."""

    def kept(data: Any) -> list[Cut]:
        shapes, pixels = data["shapes"], data["pixels"]
        points = np.split(data["points"], np.cumsum(data["n_points"])[:-1])
        cuts, at, contour = [], 0, 0
        for (height, width), n in zip(
            shapes.tolist(), data["n_contours"].tolist(), strict=True
        ):
            end = at + height * width
            cuts.append(
                Cut(
                    pixels[at:end].reshape(height, width),
                    tuple(points[contour : contour + n]),
                )
            )
            at, contour = end, contour + n
        return cuts

    path = objects_path(ts, row)
    cuts = _kept(path, kept)
    if cuts is None:  # removed or damaged meanwhile
        path.unlink(missing_ok=True)
        load_objects(ts, row)
        cuts = _kept(path, kept)
    return cuts or []


# --- Counting -------------------------------------------------------------------------


def _keep_count(ts: Any, row: Row, count: int) -> None:
    try:
        _folder(ts).mkdir(parents=True, exist_ok=True)
        with (_folder(ts) / "counts.txt").open("a", encoding="utf-8") as file:
            file.write(f"{name_of(row)} {count}\n")
    except OSError:
        logger.debug("Could not keep the count of %s", row.annotation_id, exc_info=True)


def count_objects(
    ts: Any, rows: Sequence[Row], seconds: float = SLICE_SECONDS
) -> list[Row]:
    """Fill in ``n_objects`` of the outlined ``rows`` that lack it (an OMERO table
    without that column does not say it for colleagues' outlines).

    What was counted before comes from the cache at once. Other outlines are read, but
    for no longer than ``seconds`` (at least one image; with 0 none): the rows still to
    count are returned, to be counted in a next job. An image whose outlines cannot be
    read stays uncounted.
    """
    todo = [r for r in rows if r.processed and not r.excluded and r.n_objects is None]
    if not todo:
        return []
    kept: dict[str, int] = {}
    path = _folder(ts) / "counts.txt"
    if path.exists():
        for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            name, _, count = line.rpartition(" ")
            if count.isdigit():
                kept[name] = int(count)
    for row in todo:
        row.n_objects = kept.get(name_of(row))
    left = [r for r in todo if r.n_objects is None]
    until = time.monotonic() + seconds
    while seconds and left:
        row = left.pop(0)
        try:
            mask = read_mask(ts, row)
        except ConnectionFailed:
            raise
        except Exception:  # noqa: BLE001 - one image: the others still count
            logger.warning("Objects of %s", row.annotation_id, exc_info=True)
            mask = None
        if mask is not None:
            row.n_objects = count_labels(mask)
            _keep_count(ts, row, row.n_objects)
        if time.monotonic() > until:
            break
    return left
