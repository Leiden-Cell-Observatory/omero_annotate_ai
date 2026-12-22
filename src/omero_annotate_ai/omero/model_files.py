"""Trained models kept with their training set, each with its record.

On OMERO a model is a file attached where the set's table is attached, followed by
its record (:class:`~omero_annotate_ai.processing.model_record.ModelInfo` as JSON).
The record is written last: a model without one was not attached completely and is not
listed. All carry the set's tag, so ``delete_training_set`` removes them.

The outlines the model found on the test images go along as ``<file_name>.found.zip``
(``{annotation_id}.tif`` label images). With the record, which names the masks they were
compared with, the score can be counted again after somebody corrected those masks.

On disk they are in one folder, the ``models`` folder of a set: where a local set
keeps its models, and where a model from OMERO is downloaded to.
"""

from __future__ import annotations

import hashlib
import io
import logging
import shutil
import zipfile
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import tifffile

from ..bundle import atomic_write
from ..errors import IntegrityError, RemoteError
from ..processing.model_record import ModelInfo, file_sha256
from . import tracking_table
from ._untyped import omero_model, omero_rtypes
from .omero_functions import (
    MODELS_NS,
    _delete_and_wait,
    _table_containers,
    find_model_files,
)

__all__ = [
    "ModelInfo",
    "attach",
    "delete",
    "delete_local",
    "fetch",
    "list_models",
    "local_models",
    "save_model",
]

logger = logging.getLogger(__name__)

BLOCK = 4 * 1024 * 1024
"""Bytes per call. A Cellpose model is 1.2 GB; the gateway's own upload reads it into
memory and sends it in blocks of 10 kB, which takes hours on a slow connection."""

FOUND = ".found.zip"

Progress = Callable[[int, int], None]
"""Told how many bytes of how many are done; an exception it raises stops the transfer."""


# --- on OMERO -------------------------------------------------------------------


def attach(
    conn: Any,
    table_id: int,
    path: Path,
    info: ModelInfo,
    *,
    progress: Progress | None = None,
) -> int:
    """Attach a trained model, its record and the outlines next to it to the set on
    OMERO; returns the ID of the model's file, which is what ``list_models`` gives as
    ``file_id``.

    When it fails or is stopped, nothing stays behind.
    """
    with _group_of(conn, table_id):
        containers = _table_containers(conn, table_id)
        if not containers:
            raise RemoteError(
                f"The table of set {table_id} is not attached to anything on OMERO, "
                "so the model cannot be attached there either"
            )
        tag = tracking_table.tag_for(table_id, f"model:{info.file_name}")
        about = f"{tag} | Model '{info.name}', trained on {info.trained_on} images"
        made: list[int] = []
        try:
            size = path.stat().st_size
            with path.open("rb") as handle:
                blocks = _told(iter(lambda: handle.read(BLOCK), b""), size, progress)
                file_id = _upload(conn, info.file_name, blocks, size, about)
            made.append(file_id)
            found = path.with_name(f"{info.file_name}{FOUND}")
            if found.is_file():
                data = found.read_bytes()
                made.append(
                    _upload(
                        conn,
                        found.name,
                        [data],
                        len(data),
                        f"{about}: what it found on the test images",
                    )
                )
            text = replace(info, file_id=file_id).to_json().encode()
            made.append(
                _upload(
                    conn,
                    f"{info.file_name}.json",
                    [text],
                    len(text),
                    f"{about}: record",
                )
            )
            for file in made:  # the record last: it is what makes the model listed
                annotation = conn.getObject("FileAnnotation", file)
                for container_type, container_id in containers:
                    container = conn.getObject(container_type, container_id)
                    container.linkAnnotation(annotation)
        except BaseException:
            _remove(conn, made)
            raise
        return file_id


def list_models(conn: Any, table_id: int) -> list[ModelInfo]:
    """The models attached to a set, newest first."""
    models: list[ModelInfo] = []
    with _group_of(conn, table_id):
        files = find_model_files(conn, table_id)
        for annotation_id, name in files.items():
            if not name.endswith(".json"):
                continue
            annotation = conn.getObject("FileAnnotation", annotation_id)
            text = b"".join(annotation.getFileInChunks()).decode()
            try:
                info = ModelInfo.from_json(text)
            except ValueError:
                logger.warning("Model record %d cannot be read", annotation_id)
                continue
            if info.file_id in files:
                models.append(info)
    return sorted(models, key=lambda m: m.created, reverse=True)


def fetch(
    conn: Any,
    table_id: int,
    info: ModelInfo,
    folder: Path,
    *,
    progress: Progress | None = None,
) -> Path:
    """The model's file in ``folder`` (the set's ``models`` folder), downloaded unless
    it is there already. The file is checked against the record's digest.

    Raises:
        RemoteError: The model is no longer on OMERO.
        IntegrityError: What arrived is not the model that was attached.
    """
    target = folder / info.file_name
    if target.is_file() and file_sha256(target) == info.digest:
        return target
    with _group_of(conn, table_id):
        annotation = conn.getObject("FileAnnotation", info.file_id or 0)
        if annotation is None:
            raise RemoteError(f"The model '{info.name}' is no longer on OMERO")
        chunks = _told(
            annotation.getFileInChunks(buf=BLOCK),
            annotation.getFile().getSize(),
            progress,
        )

        def download(temp: Path) -> None:
            digest = hashlib.sha256()
            with temp.open("wb") as handle:
                for chunk in chunks:
                    digest.update(chunk)
                    handle.write(chunk)
            if digest.hexdigest() != info.digest:
                raise IntegrityError(
                    f"The model '{info.name}' did not arrive as it was attached. "
                    "Try again; if it stays, train it again."
                )

        atomic_write(target, download)
    _write_record(target, info)
    return target


def delete(conn: Any, table_id: int, info: ModelInfo) -> None:
    """Delete a model and its record from OMERO."""
    names = _files_of(info)
    with _group_of(conn, table_id):
        files = find_model_files(conn, table_id)
        ids = [i for i, name in files.items() if name in names]
        if ids:
            _delete_and_wait(conn, "Annotation", ids)


# --- on disk --------------------------------------------------------------------


def save_model(
    folder: Path,
    path: Path,
    info: ModelInfo,
    found: Mapping[str, np.ndarray] | None = None,
) -> Path:
    """Copy a trained model and its record into ``folder``: how a local set keeps its
    models, and what saves the computer that trained one the download. ``found`` are
    the outlines it found on each test image, by annotation ID."""
    target = folder / info.file_name
    if found is not None:
        atomic_write(
            folder / f"{info.file_name}{FOUND}", lambda temp: _write_found(temp, found)
        )
    atomic_write(target, lambda temp: shutil.copyfile(path, temp))
    _write_record(target, info)
    return target


def local_models(folder: Path) -> list[ModelInfo]:
    """The models in ``folder``, newest first. Their files are ``folder /
    info.file_name``."""
    models: list[ModelInfo] = []
    for path in folder.glob("*.json"):
        try:
            info = ModelInfo.from_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning("Model record %s cannot be read", path)
            continue
        if (folder / info.file_name).is_file():
            models.append(info)
    return sorted(models, key=lambda m: m.created, reverse=True)


def _files_of(info: ModelInfo) -> tuple[str, ...]:
    name = info.file_name
    return name, f"{name}.json", f"{name}{FOUND}"


def _write_found(path: Path, found: Mapping[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for annotation_id, labels in found.items():
            image = io.BytesIO()
            tifffile.imwrite(image, labels, compression="zlib")
            archive.writestr(f"{annotation_id}.tif", image.getvalue())


def delete_local(folder: Path, info: ModelInfo) -> None:
    """Delete a model and its record from ``folder``, if they are there."""
    for name in _files_of(info):
        (folder / name).unlink(missing_ok=True)


def _write_record(target: Path, info: ModelInfo) -> None:
    text = info.to_json()
    atomic_write(
        target.with_name(f"{target.name}.json"),
        lambda temp: temp.write_text(text, encoding="utf-8"),
    )


# --- transfer -------------------------------------------------------------------


def _told(
    chunks: Iterable[bytes], size: int, progress: Progress | None
) -> Iterator[bytes]:
    done = 0
    for chunk in chunks:
        yield chunk
        done += len(chunk)
        if progress is not None:
            progress(done, size)


def _upload(
    conn: Any, name: str, chunks: Iterable[bytes], size: int, description: str
) -> int:
    """A new file annotation holding ``chunks``, not linked yet; returns its ID."""
    rstring = omero_rtypes.rstring
    updates = conn.getUpdateService()
    file = omero_model.OriginalFileI()
    file.setName(rstring(name))
    file.setPath(rstring(""))
    file.setMimetype(
        rstring(
            "application/json" if name.endswith(".json") else "application/octet-stream"
        )
    )
    file.setSize(omero_rtypes.rlong(size))
    file = updates.saveAndReturnObject(file, conn.SERVICE_OPTS)
    file_id = file.getId().getValue()
    annotation = omero_model.FileAnnotationI()
    annotation.setNs(rstring(MODELS_NS))
    annotation.setDescription(rstring(description))
    annotation.setFile(omero_model.OriginalFileI(file_id, False))
    annotation = updates.saveAndReturnObject(annotation, conn.SERVICE_OPTS)
    annotation_id = annotation.getId().getValue()
    try:
        store = conn.createRawFileStore()
        try:
            store.setFileId(file_id, conn.SERVICE_OPTS)
            position = 0
            for chunk in chunks:
                store.write(chunk, position, len(chunk), conn.SERVICE_OPTS)
                position += len(chunk)
            store.save(conn.SERVICE_OPTS)
        finally:
            store.close()
    except BaseException:
        _remove(conn, [annotation_id])
        raise
    return annotation_id


def _remove(conn: Any, annotation_ids: list[int]) -> None:
    if not annotation_ids:
        return
    try:
        conn.deleteObjects("Annotation", annotation_ids, wait=True)
    except Exception:  # noqa: BLE001 - the first error is the one to report
        logger.warning("Could not remove the unfinished files %s", annotation_ids)


@contextmanager
def _group_of(conn: Any, table_id: int) -> Iterator[None]:
    """Work in the group of the set's table, whichever group the user is in."""
    before = conn.SERVICE_OPTS.getOmeroGroup()
    conn.SERVICE_OPTS.setOmeroGroup("-1")
    try:
        table = conn.getObject("FileAnnotation", int(table_id))
        if table is None:
            raise RemoteError(f"Training set {table_id} is not on OMERO (any more)")
        conn.SERVICE_OPTS.setOmeroGroup(str(table.getDetails().getGroup().getId()))
        yield
    finally:
        conn.SERVICE_OPTS.setOmeroGroup(before)
