"""Where a training set's files live on disk, and how they are written.

Every training set has one folder (its *bundle*) with the same layout in every
mode::

    config.yaml
    tracking_table.csv
    annotation_input/{annotation_id}.tif
    annotation_output/{annotation_id}_mask.tif
    annotation_output/unsaved/         accepted corrections until they are saved
    annotation_output/conflicts/       outlines that lost to somebody else's
    .scratch/s{session}-b{batch}/      one batch at a time, removed afterwards
    .lock                              held by the program that changes the set

Bundles live under a home folder: ``<home>/<server>/<table_id>_<name>/`` for sets
tracked in an OMERO table, ``<home>/local/<id>_<name>/`` for local sets
(``storage: local``, e.g. OME-Zarr). Files are written atomically, so a crash
never leaves half a file.
"""

from __future__ import annotations

import contextlib
import errno
import hashlib
import json
import logging
import math
import os
import re
import shutil
import socket
import sys
import threading
import uuid
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime
from pathlib import Path
from typing import Any, BinaryIO, Literal

import numpy as np
import tifffile

from .errors import IntegrityError, SetInUse
from .sources.base import UNKNOWN_SIZE, PixelSize

if sys.platform == "win32":
    import msvcrt
else:
    import fcntl

logger = logging.getLogger(__name__)

HOME_ENV = "OMERO_ANNOTATE_AI_HOME"

BY_HAND = "by hand"
"""``Accepted.made_with`` and ``Event.made_with`` when no model took part."""

NOT_WRITTEN = (errno.ENOSPC, errno.EDQUOT, errno.EROFS, errno.EACCES, errno.EPERM)
"""What a write fails with on a full disk, or in a folder one may only read."""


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


# --- One program at a time -----------------------------------------------------------


@dataclass(slots=True)
class _Hold:
    """A set folder this program has taken, ``times`` over."""

    file: BinaryIO | None  # None: folders cannot be locked there
    holder: str = ""
    times: int = 0


_holds: dict[Path, _Hold] = {}
_holds_guard = threading.Lock()


def take_folder(bundle: Path, holder: str) -> str:
    """Keep other programs from changing a set's folder until :func:`give_back_folder`.

    The operating system holds the lock, so it ends with this program, however that
    ends. This program can take a folder again: run on all images has two sessions, and
    a notebook cell may open its set twice. Where files cannot be locked (some network
    drives) that is logged, and nobody is kept out.

    Returns the ``holder`` that had the folder last (empty: not known).

    Raises:
        SetInUse: Another program has it.
    """
    bundle.mkdir(parents=True, exist_ok=True)
    path = bundle.resolve() / ".lock"
    with _holds_guard:
        hold = _holds.get(path)
        if hold is None:
            hold = _Hold(None)
            try:
                hold.file = open(path, "r+b", buffering=0, opener=_or_new)  # noqa: SIM115
                _lock(hold.file, True)
            except OSError as error:
                told = _read_lock(hold.file)
                if hold.file is not None:
                    hold.file.close()
                    hold.file = None
                    if error.errno in (errno.EAGAIN, errno.EACCES):
                        raise SetInUse(told.get("host", "")) from None
                logger.warning(
                    "%s cannot be locked: do not open the set twice",
                    bundle,
                    exc_info=True,
                )
            hold.holder = _read_lock(hold.file).get("holder", "")
            _holds[path] = hold
        before, hold.holder = hold.holder, holder
        hold.times += 1
        if hold.file is not None and before != holder:
            about = {"holder": holder, "host": socket.gethostname()}
            try:
                hold.file.seek(0)
                hold.file.write(json.dumps(about).encode())
                hold.file.truncate()
            except OSError:  # a full disk: the folder is taken all the same
                logger.warning("Could not write %s", path, exc_info=True)
    return before


def taken_once(bundle: Path) -> bool:
    """Whether nothing else in this program has the folder that the caller took."""
    with _holds_guard:
        return _holds[bundle.resolve() / ".lock"].times == 1


def _or_new(path: str, flags: int) -> int:
    return os.open(path, flags | os.O_CREAT, 0o666)


def give_back_folder(bundle: Path) -> None:
    """The end of one :func:`take_folder`."""
    path = bundle.resolve() / ".lock"
    with _holds_guard:
        hold = _holds[path]
        hold.times -= 1
        if hold.times == 0:
            del _holds[path]
            if hold.file is not None:
                with contextlib.suppress(OSError):  # closing it ends the lock too
                    _lock(hold.file, False)
                hold.file.close()


def _lock(file: BinaryIO, on: bool) -> None:
    if sys.platform == "win32":
        file.seek(2**30)  # far behind the text: nobody can read a locked byte there
        msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK if on else msvcrt.LK_UNLCK, 1)
    else:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB if on else fcntl.LOCK_UN)


def _read_lock(file: BinaryIO | None) -> dict[str, str]:
    """Who took the folder last, as :func:`take_folder` wrote it."""
    if file is None:
        return {}
    file.seek(0)
    try:
        return json.loads(file.read())
    except (OSError, ValueError):  # new, or cut off by a crash
        return {}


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


@dataclass(frozen=True, slots=True)
class Accepted:
    """What accepting outlines meant, kept in their file: after a crash the file can be
    all there is (see :mod:`..reconcile`)."""

    session: int
    """The session, and so the person, they were accepted in."""
    replaces: str = ""
    """``Row.mask_digest`` of the outlines the unit had then; empty: it had none."""
    made_with: str | None = None
    """The models that took part, or :data:`BY_HAND`; None: that of the session, if any."""
    time: str = field(default_factory=lambda: datetime.now().astimezone().isoformat())

    @property
    def models(self) -> str | None:
        """What :attr:`made_with` is as ``Row.segmented_with``."""
        return None if self.made_with == BY_HAND else self.made_with


def write_mask(path: Path, labels: np.ndarray, accepted: Accepted) -> None:
    """Write accepted outlines, atomically.

    The app waits for this: weak compression, and large strips, as a busy Python thread
    holds every single one up."""
    about = asdict(accepted)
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


def read_accepted(path: Path) -> Accepted | None:
    """What :func:`write_mask` wrote into a file; None for one of another program. One
    from OMERO can be from anybody in the group."""
    with tifffile.TiffFile(path) as tif:
        about = (tif.shaped_metadata or ({},))[0]
    try:
        session, replaces, made, when = (about[f.name] for f in fields(Accepted))
        made = None if made is None else str(made)
        return Accepted(int(session), str(replaces), made, str(when))
    except (KeyError, TypeError, ValueError, OverflowError):
        return None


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


Beside = Literal["unsaved", "conflicts"]
"""Folders for accepted outlines that are not the unit's: ones that wait to be saved
(the unit has others, or some that may be half on OMERO), and ones that lost to outlines
another session saved first."""


def beside(
    bundle: Path, folder: Beside, annotation_id: str, accepted: Accepted
) -> Path:
    """The file for outlines in such a folder; no other outlines get the same one."""
    stamp = re.sub(r"\D", "", accepted.time)
    return bundle / "annotation_output" / folder / f"{annotation_id}@{stamp}.tif"


def all_beside(bundle: Path, folder: Beside) -> dict[str, list[Path]]:
    """The files in such a folder, by unit."""
    found: dict[str, list[Path]] = {}
    for path in sorted((bundle / "annotation_output" / folder).glob("*@*.tif")):
        found.setdefault(path.name.partition("@")[0], []).append(path)
    return found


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
