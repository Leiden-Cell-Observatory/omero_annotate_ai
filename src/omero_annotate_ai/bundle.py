"""Where a training set's files live on disk, and how they are written.

Every training set has one folder (its *bundle*) with the same layout in every
mode::

    config.yaml
    tracking_table.csv
    annotation_input/{annotation_id}.tif
    annotation_output/{annotation_id}_mask.tif
    .scratch/s{session}-b{batch}/      one batch at a time, removed afterwards

Bundles live under a home folder: ``<home>/<server>/<table_id>_<name>/`` for sets
tracked in an OMERO table, ``<home>/local/<id>_<name>/`` for local sets
(``storage: local``, e.g. OME-Zarr). Files are written atomically, so a crash
never leaves half a file.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import shutil
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from .errors import IntegrityError
from .sources.base import UNKNOWN_SIZE, PixelSize

HOME_ENV = "OMERO_ANNOTATE_AI_HOME"


def home_dir(home: str | Path | None = None) -> Path:
    """The folder holding all bundles: ``home``, else ``$OMERO_ANNOTATE_AI_HOME``,
    else ``~/omero_annotate_ai``."""
    if home is not None:
        return Path(home).expanduser()
    if env := os.environ.get(HOME_ENV):
        return Path(env).expanduser()
    return Path.home() / "omero_annotate_ai"


def slug(text: str) -> str:
    """Lower-case, filesystem-safe: anything but letters, digits, ``.`` and ``_`` becomes ``-``."""
    return re.sub(r"[^a-z0-9._]+", "-", text.lower()).strip("-.") or "unnamed"


def server_slug(host: str, port: int | None = None) -> str:
    """A folder name for an OMERO server, e.g. ``omero.example.org-4064``.

    A URL host (``wss://example.org/omero-ws``) keeps its host and path, without the
    scheme.
    """
    host = re.sub(r"^[a-z]+://", "", host.strip().lower()).rstrip("/")
    return slug(f"{host}-{port}" if port else host)


def omero_bundle(home: Path, server: str, table_id: int, name: str) -> Path:
    """Bundle of a set tracked in OMERO table ``table_id`` on ``server``."""
    return home / server / f"{table_id}_{slug(name)}"


def new_local_id() -> str:
    """ID of a new set kept only on disk (``storage: local``)."""
    return uuid.uuid4().hex[:8]


def local_bundle(home: Path, local_id: str, name: str) -> Path:
    """Bundle of a set kept only on disk (``storage: local``, e.g. OME-Zarr)."""
    return home / "local" / f"{local_id}_{slug(name)}"


def bundles_of(server: Path, ref: int | str) -> list[Path]:
    """The folders of set ``ref`` (a table or local ID) under ``server``, whatever the
    set is called; several when it was renamed in between."""
    return sorted(p for p in server.glob(f"{ref}_*") if p.is_dir())


def atomic_write(path: Path, write: Callable[[Path], object]) -> None:
    """Write ``path`` via ``write(temp_path)``, then swap it in, so readers never see
    a partial file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(f".{path.name}.tmp")
    try:
        write(temp)
        with temp.open("r+b") as handle:  # Windows needs write access to fsync
            os.fsync(handle.fileno())
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    if os.name == "posix":  # make the rename itself durable
        directory = os.open(path.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)


def write_tiff(
    path: Path,
    pixels: np.ndarray,
    pixel_size: PixelSize = UNKNOWN_SIZE,
    *,
    axes: str | None = None,
) -> None:
    """Write an image as TIFF, atomically, with its pixel size where it is known: x and
    y as the resolution every program reads, z as ``spacing`` in the description.

    ``axes`` (e.g. ``YXC``) are only needed for channels last; else a stack is written
    as grey planes, never taken for a colour image.
    """
    z, y, x = pixel_size
    about: dict[str, object] = {"axes": axes} if axes else {}
    options: dict[str, Any] = {} if axes else {"photometric": "minisblack"}
    if x and y:
        about["unit"] = "um"
        options |= {"resolution": (1e4 / x, 1e4 / y), "resolutionunit": "CENTIMETER"}
        if z:
            about["spacing"] = z
    atomic_write(
        path,
        lambda tmp: tifffile.imwrite(tmp, pixels, metadata=about, **options),
    )


def write_mask(path: Path, labels: np.ndarray, made_with: str | None = None) -> None:
    """Write accepted outlines, atomically, with the models that took part in them
    (``Row.segmented_with``): the file can be all that is left after a crash.

    The app waits for this: weak compression, and large strips, as a busy Python thread
    holds every single one up."""
    about = {"made_with": made_with} if made_with else {}
    atomic_write(
        path,
        lambda tmp: tifffile.imwrite(
            tmp,
            labels,
            compression="zlib",
            compressionargs={"level": 1},
            rowsperstrip=512,
            metadata=about,
        ),
    )


def read_made_with(path: Path) -> str | None:
    """The models :func:`write_mask` wrote into a file."""
    with tifffile.TiffFile(path) as tif:
        return (tif.shaped_metadata or ({},))[0].get("made_with")


def read_pixel_size(path: Path) -> PixelSize:
    """The pixel size :func:`write_tiff` wrote into a TIFF."""
    with tifffile.TiffFile(path) as tif:
        page = tif.pages.first
        about = (tif.shaped_metadata or ({},))[0]
        if about.get("unit") != "um":
            return UNKNOWN_SIZE
        x, y = (
            1e4 * below / above
            for above, below in (page.tags[n].value for n in (282, 283))
        )
        return about.get("spacing"), y, x


def fresh_scratch(bundle: Path, session: int, batch: int) -> Path:
    """An empty scratch folder for one batch (left-overs of a crash are removed)."""
    scratch = bundle / ".scratch" / f"s{session}-b{batch}"
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    return scratch


def drop_old_embeddings(bundle: Path) -> None:
    """Remove the embeddings that sessions which ended in a crash left in the scratch
    folder: several MB per image. Masks in it stay."""
    for scratch in (bundle / ".scratch").glob("s*-*"):
        for old in (*scratch.glob("*.zarr"), scratch / "embeddings"):
            shutil.rmtree(old, ignore_errors=True)
        with contextlib.suppress(OSError):  # not empty
            scratch.rmdir()


def count_labels(mask: np.ndarray) -> int:
    """How many objects a mask holds: its different values, without the background."""
    return int(np.count_nonzero(np.unique(mask)))


def collect_masks(mask_dir: Path, annotation_ids: Sequence[str]) -> dict[str, Path]:
    """Mask files written for a batch, by exact name: ``seg_{i:05}.tif`` (or
    ``.tiff``) is the mask of item ``i``. Missing files are units left unannotated."""
    masks: dict[str, Path] = {}
    for position, annotation_id in enumerate(annotation_ids):
        for suffix in (".tif", ".tiff"):
            path = mask_dir / f"seg_{position:05}{suffix}"
            if path.is_file():
                masks[annotation_id] = path
                break
    return masks


def input_path(bundle: Path, annotation_id: str) -> Path:
    """Where a unit's annotated image is kept: ``annotation_input/{id}.tif``."""
    return bundle / "annotation_input" / f"{annotation_id}.tif"


def mask_path(bundle: Path, annotation_id: str) -> Path:
    """Where the mask of ``annotation_id`` is kept."""
    return bundle / "annotation_output" / f"{annotation_id}_mask.tif"


def conflict_path(bundle: Path, annotation_id: str, session: int) -> Path:
    """Where a mask is kept that lost to another session's upload of the same unit."""
    return (
        bundle
        / "annotation_output"
        / "conflicts"
        / f"{annotation_id}_session{session}.tif"
    )


def pixel_digest(pixels: np.ndarray) -> str:
    """SHA-256 of an image's pixels: data type, shape and values, not the file.

    A mask saved locally and the same mask uploaded zlib-compressed to OMERO have
    different bytes on disk but the same digest.
    """
    array = np.ascontiguousarray(pixels)
    array = array.astype(array.dtype.newbyteorder("<"), copy=False)
    digest = hashlib.sha256(f"{array.dtype.str}|{array.shape}|".encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


_ALWAYS_FINE = 2**24


def check_tiff(path: Path, most: Callable[[], int]) -> None:
    """Refuse a TIFF whose header announces more than ``most()`` pixels.

    A mask on OMERO can be from anybody in the group, and a few MB of one can unfold
    to more than the memory holds. Small ones pass without a look at the image, which
    may take a question to OMERO.

    Raises:
        IntegrityError: The file holds more pixels than its image.
    """
    with tifffile.TiffFile(path) as tif:
        # A tile is unfolded whole, also where it sticks out of the image.
        size = max(
            math.prod(n) for s in tif.series for n in (s.shape, s.keyframe.chunks)
        )
    if size > _ALWAYS_FINE and size > (limit := most()):
        raise IntegrityError(
            f"The file {path.name} holds {size} pixels and its image only {limit}, so it "
            "is not read. Ask the owner of the set who put it there."
        )


def read_tiff(path: Path, most: Callable[[], int]) -> np.ndarray:
    """The pixels of a TIFF somebody else may have made, after :func:`check_tiff`."""
    check_tiff(path, most)
    return np.asarray(tifffile.imread(path))


def file_digest(path: Path) -> str:
    """:func:`pixel_digest` of a TIFF file."""
    return pixel_digest(np.asarray(tifffile.imread(path)))
