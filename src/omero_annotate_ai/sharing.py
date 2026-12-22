"""What leaves the lab when a set is exported, and under which name.

A set's own folder and OMERO table know who works on it by login name, and hold paths
on the computers used. Everything written for others goes through this module: login
names become "annotator 1", "annotator 2" in the order they joined, unless a person
chose to be named (:meth:`TrainingSet.name_me`), paths lose their folders, and session
notes, which are messages to colleagues, stay behind unless somebody chose to share
them. These choices are kept under ``extensions["omero_annotate_ai"]["publish"]``.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Generator, Iterable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
import pandas as pd
import tifffile

from . import candidates as candidate_list
from .bundle import (
    atomic_write,
    file_digest,
    input_path,
    mask_path,
    pixel_digest,
    write_tiff,
)
from .candidates import CANDIDATES_FILE, Candidate
from .core.annotation_config import OWN_EXTENSION, AnnotationConfig
from .errors import IntegrityError
from .history import HISTORY_FILE, Event, by_time, to_csv
from .processing.training_layout import assert_output_dir_is_separate
from .rows import UNKNOWN, Row, rows_to_frame
from .sources import UNKNOWN_SIZE, read_unit
from .sources.uri import normalize_zarr_uri

if TYPE_CHECKING:
    from .processing.model_record import ModelInfo
    from .trainingset import TrainingSet

T = TypeVar("T")

DESCRIPTIONS = ("ro-crate-metadata.json", "croissant.json", "rdf.yaml")
"""What is written next to the shared files, each on request."""

BLIND = (
    "Set up for blind labelling: the desktop app gave the images in random order, "
    "without their condition, well or name."
)

# The start of a full path: a slash, a drive, a server or a home folder, but not the
# slashes of a web address.
_START = (
    r"(?<![\w./\\])(?:file:///?(?:[A-Za-z]:[\\/])?|(?:~|[A-Za-z]:)?[\\/](?![\\/])"
    r"|(?<!:)[\\/]{2}(?=\w))(?=[^\s\\/])"
)
_FOLDER = r"[^\\/:*?\"<>|\r\n]+(?<!\s)[\\/]"
_PEOPLE = r"(?:home|Users)[\\/]"
# Its folders, up to the last; not when that is the folder of all home folders, because
# what follows is then a login name, which goes too.
_FOLDERS = re.compile(
    rf"{_START}(?:{_FOLDER})+(?<!home[\\/])(?<!Users[\\/])(?!{_PEOPLE})"
)
_HOME = re.compile(
    rf"{_START}(?:{_FOLDER})*?{_PEOPLE}(?:[^\\/\"'<>|\r\n]+$|[^\\/\s\"'<>|]+)"
)


# --- names --------------------------------------------------------------------------


def person_name(person: Mapping[str, Any]) -> str:
    return f"{person['first_name']} {person['last_name']}"


def named_people(config: AnnotationConfig) -> dict[str, dict[str, Any]]:
    """Login name -> the person (``bas.Person`` fields) who chose to be named."""
    return dict(config.own_extension().get("publish", {}).get("people", {}))


def public_names(config: AnnotationConfig, also: Iterable[str] = ()) -> dict[str, str]:
    """Login name -> how the exports call that person. Numbers follow the first
    session, so they stay the same as the set grows and as others choose a name;
    ``also`` are people without a session, numbered after them."""
    named = named_people(config)
    names: dict[str, str] = {}
    sessions = sorted(config.sessions, key=lambda s: s.id)
    for user in (*(s.user for s in sessions), *also):
        if user and user not in names:
            person = named.get(user)
            names[user] = (
                person_name(person) if person else f"annotator {len(names) + 1}"
            )
    return names


# --- paths --------------------------------------------------------------------------


def without_paths(value: T) -> T:
    """``value`` (a text, or a mapping or list of them) with every full path cut to its
    file name, or to what follows the store for OME-Zarr."""
    if isinstance(value, str):
        text = _FOLDERS.sub(_store_onwards, value)
        return cast(T, _HOME.sub("home folder", text))
    if isinstance(value, Mapping):
        items = cast(Mapping[Any, Any], value).items()
        return cast(T, {key: without_paths(item) for key, item in items})
    if isinstance(value, (list, tuple)):
        listed = cast(Sequence[Any], value)
        return cast(T, type(value)(without_paths(item) for item in listed))
    return value


def _store_onwards(match: re.Match[str]) -> str:
    folders = re.split(r"[\\/]", match.group())
    for i, folder in enumerate(folders):
        if folder.endswith(".zarr"):
            return "/".join(folders[i:])
    return ""


def public_uris(config: AnnotationConfig) -> dict[str, str]:
    """The set's OME-Zarr stores on this computer -> the names the exports give them
    (two stores of the same name are told apart)."""
    names: dict[str, str] = {}
    for uri in config.zarr.uris if config.source == "zarr" else ():
        full = normalize_zarr_uri(uri)
        if "://" in full or full in names:
            continue
        name = short = without_paths(full)
        number = 1
        while name in names.values():
            number += 1
            name = f"{number}-{short}"
        names[full] = name
    return names


def public_uri(uri: str, stores: Mapping[str, str]) -> str:
    """The address of an image without the folders of this computer."""
    for full, name in stores.items():
        if uri == full or uri.startswith(f"{full}/"):
            return name + uri[len(full) :]
    return without_paths(uri)


# --- the set's own files, for others ---------------------------------------------------


def _known_issue(config: AnnotationConfig) -> str:
    """What the model that outlined the set does worse under one condition. Others
    cannot see it in the outlines, so every description of the set says it."""
    from .processing.model_record import weakest_kept  # which imports this module

    words = weakest_kept(config).words
    return words and f"{words} This concerns images whose labels no person checked."


def public_config(config: AnnotationConfig) -> AnnotationConfig:
    """The config as others get it."""
    names, stores = public_names(config), public_uris(config)
    publish = config.own_extension().get("publish", {})
    data = config.to_dict()
    for session in data["sessions"]:
        session.pop("host", None)
        if session.get("user"):
            session["user"] = names[session["user"]]
        if not publish.get("notes"):
            session.pop("note", None)
    if config.source == "zarr":
        data["zarr"]["uris"] = [
            public_uri(normalize_zarr_uri(uri), stores) for uri in config.zarr.uris
        ]
    data["extensions"].get(OWN_EXTENSION, {}).pop("publish", None)
    if (issue := _known_issue(config)) and issue not in (config.notes or ""):
        data["notes"] = f"{config.notes or ''}\n\n{issue}".strip()
    if config.display.blind:
        how = data["methodology"].get("method_description") or ""
        if BLIND not in how:
            data["methodology"]["method_description"] = f"{how}\n\n{BLIND}".strip()
    joined = list(names)
    people = [p for user, p in named_people(config).items() if user in joined]
    listed = data["methodology"].setdefault("annotators", [])
    known = {person_name(p) for p in listed}
    listed += [p for p in people if person_name(p) not in known]
    if not listed:
        del data["methodology"]["annotators"]
    return AnnotationConfig.from_dict(without_paths(data))


def public_rows(
    rows: Iterable[Row], config: AnnotationConfig | None = None
) -> list[Row]:
    """The rows as others get them: who holds a unit and upload errors are left out."""
    stores = {} if config is None else public_uris(config)
    return [
        row.model_copy(
            update={
                "image_uri": public_uri(row.image_uri, stores),
                "image_name": without_paths(row.image_name),
                "well_metadata": without_paths(row.well_metadata),
                "segmented_with": without_paths(row.segmented_with),
                "claimed_by": "",
                "claimed_at": "",
                "error": None,
            }
        )
        for row in rows
    ]


def public_table(rows: Iterable[Row], config: AnnotationConfig | None = None) -> str:
    """A ``tracking_table.csv`` for others."""
    frame: pd.DataFrame = rows_to_frame(public_rows(rows, config), local=True)
    return frame.drop(columns=["claimed_by", "claimed_at", "error"]).to_csv(
        index=False, lineterminator="\n"
    )


def public_history(events: Iterable[Event], config: AnnotationConfig) -> list[Event]:
    """The events as others get them. The earlier outlines they name stay behind."""
    events = sorted(events, key=by_time)
    names = public_names(config, [e.who for e in events if e.who != UNKNOWN])
    return [
        dataclasses.replace(
            e,
            who=names.get(e.who, UNKNOWN),
            made_with=without_paths(e.made_with),
            tool=without_paths(e.tool),
        )
        for e in events
    ]


def public_candidates(
    candidates: Iterable[Candidate], config: AnnotationConfig
) -> list[Candidate]:
    stores = public_uris(config)
    return [
        dataclasses.replace(
            c,
            image_uri=public_uri(c.image_uri, stores),
            image_name=without_paths(c.image_name),
            conditions=without_paths(c.conditions),
        )
        for c in candidates
    ]


def public_model(info: ModelInfo, config: AnnotationConfig) -> ModelInfo:
    stores = public_uris(config)
    record = without_paths(
        {
            **info.record,
            "images": [
                {**image, "image": public_uri(image["image"], stores)}
                for image in info.record.get("images", ())
            ],
        }
    )
    return dataclasses.replace(info, record=record)


# --- a folder to give away --------------------------------------------------------------


def write_shared_files(ts: TrainingSet, folder: Path) -> list[ModelInfo]:
    """Fill ``folder`` with a set's files as others get them, next to which the
    descriptions (RO-Crate, Croissant, bioimage.io) are written: the images and masks
    of the annotated units with their pixel size, the config, the table, the history
    (without the earlier outlines), the images the set was chosen from, and the records
    of its models (which are returned).

    Raises:
        IntegrityError: An image or mask is not what was annotated any more.
    """
    steps = copying(ts, folder)
    while True:
        try:
            next(steps)
        except StopIteration as end:
            return end.value


def copying(
    ts: TrainingSet, folder: Path
) -> Generator[tuple[int, int], None, list[ModelInfo]]:
    """:func:`write_shared_files` one image at a time, so that whoever runs it can do
    other work in between, or stop: yields ``(done, total)`` in outlined images."""
    assert_output_dir_is_separate(folder, ts.bundle_dir)
    ts.ensure_connected()
    config = ts.config
    # As they are now: work on the set can go on between two images
    rows, events = ts.units(), list(ts.history.events)
    total, done = sum(r.processed and not r.excluded for r in rows), 0
    candidates = ts.candidates()
    sizes = {c.image_uri: c.pixel_size for c in candidates}
    changed: list[str] = []
    for row in rows:
        for path, wanted, load in (
            (
                input_path(folder, row.annotation_id),
                row.input_digest if row.processed else None,
                lambda row=row: _input(ts, row),
            ),
            (
                mask_path(folder, row.annotation_id),
                None if row.excluded else row.mask_digest,
                lambda row=row: ts.saved_mask(row),
            ),
        ):
            if wanted is None:  # e.g. excluded since the folder was last written
                path.unlink(missing_ok=True)
            elif not path.exists() or file_digest(path) != wanted:
                pixels = load()
                if pixels is None or pixel_digest(pixels) != wanted:
                    changed.append(path.name)
                else:
                    write_tiff(path, pixels, sizes.get(row.image_uri, UNKNOWN_SIZE))
        if row.processed and not row.excluded:
            done += 1
            yield done, total
    if changed:
        raise IntegrityError(
            f"{len(changed)} file(s) are missing or no longer hold what was annotated, "
            f"for example {changed[0]}, so the set was not exported. Open the set again "
            "to repair it, or label these images again"
        )
    models = [public_model(m, config) for m in ts.models()]
    texts = {
        "config.yaml": public_config(config).to_yaml(),
        "tracking_table.csv": public_table(rows, config),
        HISTORY_FILE: to_csv(public_history(events, config)),
        **{f"models/{m.file_name}.json": m.to_json() for m in models},
    }
    if candidates:
        texts[CANDIDATES_FILE] = candidate_list.to_csv(
            public_candidates(candidates, config)
        )
    old = {name: folder / name for name in texts}
    if any(p.exists() and p.read_bytes() != texts[n].encode() for n, p in old.items()):
        # A description of the set as it was could still name a person who changed
        # their mind since.
        for name in DESCRIPTIONS:
            (folder / name).unlink(missing_ok=True)
    for name, text in texts.items():
        atomic_write(
            folder / name,
            lambda tmp, text=text: tmp.write_bytes(text.encode()),  # same on Windows
        )
    return models


def _input(ts: TrainingSet, row: Row) -> np.ndarray:
    """The image a unit was drawn on: the folder's copy, else read again."""
    path = input_path(ts.bundle_dir, row.annotation_id)
    if path.exists() and file_digest(path) == row.input_digest:
        return np.asarray(tifffile.imread(path))
    return read_unit(ts.image_source, row, max(row.channel, 0))
