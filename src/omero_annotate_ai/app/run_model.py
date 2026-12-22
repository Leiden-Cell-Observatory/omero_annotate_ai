"""A trained model on every image of its set's container: what it covers, the steps of
a run, and what to look at first afterwards (no Qt).

The outlines go into a second set, "<name>, all images" (:func:`all_images_config`),
so a model's output never ends up in the training data. One such set holds the
outlines of one model: another model gets another set, or a difference between two
conditions could be a difference between two models. Outlines a person drew in the
first set are copied, images left out there stay left out.

:class:`Run` does one image per call, each method on the thread it names, so the app
stays usable in between. It saves through two sessions of the core, one with the hand
outlines and one naming the model, and an image counts as done once it is saved. So a
run that stopped, for whatever reason, goes on with the images that are still open.
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import shutil
import statistics
import time
from collections import Counter, deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import tifffile
from PIL import Image
from scipy.stats import binomtest

from ..annotators import Batch
from ..bundle import atomic_write, bundles_of, count_labels, input_path, pixel_digest
from ..core.annotation_config import (
    OWN_EXTENSION,
    AnnotationConfig,
    Identity,
    TrainingConfig,
)
from ..errors import ConfigError
from ..history import by_time
from ..omero import model_files
from ..planning import rng_for
from ..processing.cellprofiler import outlined
from ..processing.model_record import (
    ModelInfo,
    Weakest,
    outdated,
    weakest_condition,
    weakest_kept,
)
from ..rows import (
    EXTERNAL_TOOL,
    Row,
    as_moment,
    checked_by_person,
    condition,
    unchecked,
)
from ..session import AnnotationSession
from ..sources import read_unit
from ..trainingset import TrainingSet
from . import envs, training
from .explore_data import unusual_counts
from .models import PARAMS, ModelError, ModelWorkers, defaults

logger = logging.getLogger(__name__)

TRIES = 2
"""How often an image is read, outlined or saved before it is given up."""
TRY_FIRST = 3
"""Images outlined before a run, to look at and to measure the time with."""
LOOK = 960
"""Longest side of the pictures with outlines kept to look at."""


# --- The set of a run ----------------------------------------------------------------


def set_id(config: AnnotationConfig) -> int | str | None:
    """What names a set: its table on OMERO, or its local ID."""
    return config.identity.table_id or config.identity.local_uuid


def outlined_in(config: AnnotationConfig) -> int | str | None:
    """The first set of an all-images set; None for every other set."""
    return config.own_extension().get("outlined_in")


def all_images_config(ts: TrainingSet) -> AnnotationConfig:
    """The config of a set over all images ``ts`` was drawn from, read as ``ts`` reads
    them: the same channels, plane or projection, well filters and seed."""
    config = ts.config
    for name in ("description", "version", "url", "changes", "previous_version"):
        setattr(config, name, None)
    config.name = f"{ts.name}, all images"
    config.created = datetime.now().astimezone()
    config.identity, config.sessions = Identity(), []
    config.selection = None
    config.sampling.patches = None
    config.split.unit = "image"
    config.training = TrainingConfig(
        segment_all=True, train_fraction=1.0, validation_fraction=0.0, test_fraction=0.0
    )
    config.extensions = {
        **{k: v for k, v in config.extensions.items() if k != OWN_EXTENSION},
        OWN_EXTENSION: {"outlined_in": set_id(ts.config)},
    }
    return config


def plan(
    ts: TrainingSet, settings: Mapping[str, Any], taken: Iterable[str]
) -> TrainingSet:
    """The all-images set of ``ts`` for the model of ``settings`` (see
    :func:`run_settings`), not made yet; ``taken`` are names in use."""
    config = all_images_config(ts)
    config.extensions[OWN_EXTENSION]["run"] = dict(settings)
    name, number = config.name, 1
    while config.name in set(taken):
        number += 1
        config.name = f"{name} {number}"
    return TrainingSet.plan(
        config,
        ts.conn,
        home=ts.home,
        image_source=ts.image_source,
        omero_writes=ts.omero_writes,
    )


def is_planned(ts: TrainingSet) -> bool:
    """Whether a set is only planned: nothing of it is on OMERO or on disk."""
    return ts.table_id is None and not (
        ts.is_local and (ts.bundle_dir / "config.yaml").exists()
    )


def forget_plan(ts: TrainingSet) -> None:
    """Remove what planning a local set may have left on disk."""
    if ts.is_local and is_planned(ts):
        shutil.rmtree(ts.bundle_dir, ignore_errors=True)


@dataclass(frozen=True, slots=True)
class Earlier:
    """An all-images set made before."""

    ref: int | Path
    config: AnnotationConfig

    @property
    def digest(self) -> str:
        return str(self.config.own_extension().get("run", {}).get("digest", ""))


def earlier_runs(ts: TrainingSet) -> list[Earlier]:
    """The all-images sets of ``ts``, on this computer or on OMERO."""
    this = set_id(ts.config)
    found: list[Earlier] = []
    if ts.is_local:
        for path in sorted((ts.home / "local").glob("*/config.yaml")):
            try:
                config = AnnotationConfig.from_yaml(path)
            except Exception:  # noqa: BLE001 - one broken folder must not hide the rest
                logger.warning("Could not read %s", path, exc_info=True)
                continue
            found.append(Earlier(path.parent, config))
    else:
        for table_id, name, _ in ts.omero_writes.find_tables(ts.conn):
            if name.startswith(f"{ts.name}, all images"):
                config = ts.omero_writes.read_config(ts.conn, table_id)
                if config is not None:
                    found.append(Earlier(table_id, config))
    return [e for e in found if outlined_in(e.config) == this]


def open_like(ts: TrainingSet, ref: int | Path) -> TrainingSet:
    """Open another set of the same images."""
    return TrainingSet.open(
        ref,
        ts.conn,
        home=ts.home,
        image_source=ts.image_source,
        omero_writes=ts.omero_writes,
    )


def open_first(target: TrainingSet) -> TrainingSet:
    """Open the set the hand outlines of ``target`` come from."""
    first = outlined_in(target.config)
    if isinstance(first, int):
        return open_like(target, first)
    return open_like(target, _local_folder(target, first))


def _local_folder(ts: TrainingSet, first: Any) -> Path:
    """The folder of the set ``first``, which is only on the computer it was made on."""
    folders = bundles_of(ts.home / "local", first)
    if not folders:
        raise ConfigError(
            "The set with the hand outlines and the models is not on this computer: "
            f"there is no folder {first}_... in {ts.home / 'local'}."
        )
    return folders[0]


# --- The model ----------------------------------------------------------------------


def models_of(ts: TrainingSet) -> list[ModelInfo]:
    """The models trained on the set ``ts``, or on the first set of an all-images set,
    newest first."""
    first = outlined_in(ts.config) or set_id(ts.config)
    if isinstance(first, int):
        return model_files.list_models(ts.conn, first)
    folders = bundles_of(ts.home / "local", str(first))
    return model_files.local_models(folders[0] / "models") if folders else []


def fetch_model(
    ts: TrainingSet, info: ModelInfo, progress: Callable[[int, int], None]
) -> Path:
    """The model's file on this computer, downloaded once into the first set's folder."""
    first = outlined_in(ts.config) or set_id(ts.config)
    if isinstance(first, int):
        folders = [ts.bundle_dir] if not outlined_in(ts.config) else []
        folders += bundles_of(ts.bundle_dir.parent, first)
        # The first set may never have been opened here: then next to its outlines.
        folder = (folders or [ts.bundle_dir])[0] / "models"
        return model_files.fetch(ts.conn, first, info, folder, progress=progress)
    return _local_folder(ts, first) / "models" / info.file_name


def run_settings(info: ModelInfo, config: AnnotationConfig) -> dict[str, Any]:
    """How the model is run, as kept with the set: the model family, the settings its
    test score was measured with, the channel, the exact file, and the condition it
    does worst under.

    Raises:
        ModelError: The app cannot run this model on these images.
    """
    trained = info.record["training"]
    family = f"{trained['trainer']}{str(trained['version']).partition('.')[0]}"
    if family not in PARAMS:
        raise ModelError(
            f"{info.name} was trained with {trained['trainer']} {trained['version']}, "
            "which the app cannot run on images. Train a Cellpose model."
        )
    if trained["params"].get("normalize") is False:
        raise ModelError(
            f"{info.name} was trained on images that were normalised beforehand, "
            "which the app does not do. Train the model again in the app."
        )
    channels = info.record["set"]["trained_channels"]
    if len(channels) != 1 or channels != config.training_channels():
        raise ModelError(
            f"{info.name} was trained on the channels {channels}; the app runs a model "
            "on one channel, the one this set trains on."
        )
    scored = info.record.get("scoring", {}).get("params") or {}
    known = {k: v for k, v in defaults(family).items() if k != "own_model"}
    weakest = weakest_condition(info)
    return {
        "model": info.file_name,
        "name": info.name,
        "digest": info.digest,
        "family": family,
        "params": {**known, **{k: v for k, v in scored.items() if k in known}},
        "channel": channels[0],
        # Kept with the outlines (see model_record.weakest_kept): the model may be
        # deleted, and whoever measures them still has to know.
        **({"weakest": asdict(weakest)} if weakest.condition else {}),
    }


def scored_with_settings(info: ModelInfo) -> bool:
    """Whether the record says which settings the test score was measured with."""
    return bool(info.record.get("scoring", {}).get("params"))


# --- What a run covers ----------------------------------------------------------------


def _where(row: Row) -> tuple[Any, ...]:
    """Which pixels a row is, the same in both sets."""
    return row.image_uri, row.timepoint, "" if row.projection else row.z_slice


@dataclass(slots=True)
class Cover:
    """What happens to each image of the set, by annotation ID."""

    by_hand: dict[str, Row] = field(default_factory=dict[str, Row])
    """Outlined by a person in the first set (that row): copied."""
    left_out: set[str] = field(default_factory=set[str])
    for_model: list[str] = field(default_factory=list[str])


def cover(target: TrainingSet, source: TrainingSet | None) -> Cover:
    """What a run does with the images of ``target`` that are still open.

    Only whole images a person drew or checked are copied: patches do not cover their
    image, and what a program drew is not a hand outline. The model's images alternate
    between the conditions, so a run that stops halfway has some of each.
    """
    found = Cover()
    theirs: dict[tuple[Any, ...], Row] = {}
    if source is not None:
        seen = checked_by_person(source.config, source.history.checked())
        theirs = {
            _where(r): r
            for r in source.units()
            if r.processed and not r.is_patch and (r.excluded or seen(r))
        }
    groups: dict[str, deque[str]] = {}
    for row in target.rows:
        if row.processed:
            continue
        first = theirs.get(_where(row))
        if first is None:
            name = repr(sorted(row.well_metadata.items()))
            groups.setdefault(name, deque()).append(row.annotation_id)
        elif first.excluded:
            found.left_out.add(row.annotation_id)
        else:
            found.by_hand[row.annotation_id] = first
    while groups:
        for name, waiting in list(groups.items()):
            found.for_model.append(waiting.popleft())
            if not waiting:
                del groups[name]
    return found


def used_by(info: ModelInfo, rows: Iterable[Row]) -> tuple[set[str], set[str]]:
    """Which of ``rows`` the model has learned from, and which it was tested on."""
    learned: set[str] = set()
    tested: set[str] = set()
    for image in info.record["images"]:
        if image["split"] == "test":
            tested.add(image["image"])
        elif image["used"]:
            learned.add(image["image"])
    return (
        {r.annotation_id for r in rows if r.image_uri in learned},
        {r.annotation_id for r in rows if r.image_uri in tested},
    )


def first_to_try(
    rows: Sequence[Row],
    for_model: Sequence[str],
    seed: int,
    weak: tuple[str, str] | None,
) -> list[str]:
    """Images to try a model on: drawn at random, each from another condition, the one
    the model is weakest under first."""
    by_id = {r.annotation_id: r for r in rows}
    keys = list(for_model)
    rng_for(seed, "try").shuffle(keys)
    if weak is not None:
        keys.sort(key=lambda k: by_id[k].well_metadata.get(weak[0]) != weak[1])
    chosen: list[str] = []
    conditions: list[Mapping[str, str]] = []
    for key in keys:
        if by_id[key].well_metadata not in conditions:
            conditions.append(by_id[key].well_metadata)
            chosen.append(key)
    chosen += [k for k in keys if k not in chosen]
    return chosen[:TRY_FIRST]


# --- One image ------------------------------------------------------------------------


@dataclass(slots=True)
class Item:
    """One image on its way through a run."""

    id: str
    name: str
    pixels: np.ndarray
    batch: Batch | None = None
    labels: np.ndarray | None = None
    n_objects: int = 0
    picture: bytes = b""
    made_with: str | None = None
    """The model that made the outlines, as ``Row.segmented_with`` stores it."""
    seconds: float = 0.0
    """To read and outline it, or only to outline it during a run."""

    def outlined(self, labels: np.ndarray) -> None:
        """Take the outlines, and draw them."""
        self.labels = labels
        self.n_objects = count_labels(labels)
        self.picture = picture(self.pixels, labels)


def picture(pixels: np.ndarray, labels: np.ndarray) -> bytes:
    """The image with its outlines, as a small JPEG to look at."""
    drawn = outlined(pixels, labels, min(LOOK, max(pixels.shape)), line=3)
    out = io.BytesIO()
    Image.fromarray(drawn).save(out, format="JPEG", quality=85)
    return out.getvalue()


def picture_path(ts: TrainingSet, row: Row) -> Path:
    """Named after the outlines too: once they are corrected, it is not used again."""
    name = f"{row.annotation_id}-{(row.mask_digest or '')[:12]}.jpg"
    return ts.bundle_dir / ".scratch" / "pictures" / name


def _marks_path(ts: TrainingSet) -> Path:
    return ts.bundle_dir / ".scratch" / "to_correct.json"


def marked(ts: TrainingSet) -> list[str]:
    """The images somebody marked on this computer as needing correcting, and that
    nobody has corrected, left out or accepted at full size since. Saved as checked from
    the small picture does not count: a mark wins over that, also when it came first."""
    return list(_marks(ts))


def _marks(ts: TrainingSet) -> dict[str, list[str]]:
    """Per marked image its outlines (their digest) and the time of the mark."""
    if is_planned(ts):  # on OMERO it has no folder yet
        return {}
    try:
        kept = json.loads(_marks_path(ts).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    now = {r.annotation_id: r.mask_digest for r in ts.rows if not r.excluded}

    def accepted(key: str, time: str) -> bool:
        """In a session, where the outlines are seen at full size."""
        since = as_moment(time)
        return since is not None and any(
            e.action == "checked"
            and e.session >= 0
            and by_time(e) > (True, since.timestamp())
            for e in ts.history.of(key)
        )

    return {
        key: [mask, time]
        for key, (mask, time) in kept.items()
        if now.get(key) == mask and not accepted(key, time)
    }


def keep_marked(ts: TrainingSet, ids: Sequence[str]) -> None:
    """Remember these marks, and no others."""
    earlier, masks = _marks(ts), {r.annotation_id: r.mask_digest for r in ts.rows}
    time = datetime.now().astimezone().isoformat()
    text = json.dumps({key: earlier.get(key, [masks[key], time]) for key in ids})
    atomic_write(_marks_path(ts), lambda p: p.write_text(text, encoding="utf-8"))


def looked_at(ts: TrainingSet) -> set[str]:
    """The images whose outlines a person accepted, without those marked as wrong."""
    return ts.history.checked().difference(marked(ts))


def kept_picture(ts: TrainingSet, row: Row) -> bytes:
    """The picture kept of a unit, drawn now if another computer outlined it (IO
    thread)."""
    path = picture_path(ts, row)
    if not path.exists():
        labels = ts.saved_mask(row)
        if labels is None:
            raise FileNotFoundError(f"No outlines of {row.image_name}")
        channel = ts.config.own_extension()["run"]["channel"]
        drawn = picture(read_unit(ts.image_source, row, channel), labels)
        atomic_write(path, lambda p: p.write_bytes(drawn))
    return path.read_bytes()


def mask_bytes(labels: np.ndarray) -> bytes:
    """The outlines as the file that is kept of them."""
    out = io.BytesIO()
    tifffile.imwrite(out, labels, compression="zlib")
    return out.getvalue()


def space(tried: Sequence[Item], n: int, keeps_images: bool) -> int:
    """Bytes ``n`` images take on this computer, measured on the images tried. Images
    on OMERO are not kept here; a local set needs its own copy of each."""
    each = [
        len(mask_bytes(i.labels)) + len(i.picture) + (i.pixels.nbytes * keeps_images)
        for i in tried
        if i.labels is not None
    ]
    return round(n * statistics.fmean(each)) if each else 0


# --- The run ----------------------------------------------------------------------------


class Run:
    """The steps of a run on ``target``. ``source`` is the first set, None when it
    cannot be opened (then nothing is copied); ``tried`` are images outlined already.

    ``settings`` and ``path`` (the model's file) are fixed once the set is made: a run
    that goes on after a break outlines every image in the same way.
    """

    def __init__(
        self,
        target: TrainingSet,
        source: TrainingSet | None,
        settings: Mapping[str, Any],
        path: Path,
        workers: ModelWorkers,
        tried: Iterable[Item] = (),
    ) -> None:
        self.target, self.source = target, source
        self.settings = dict(settings)
        self._path = path
        self._workers = workers
        self._tried = {i.id: i for i in tried}
        self._session: AnnotationSession | None = None
        self._tool = ""
        self._tries: Counter[str] = Counter()
        self.failed: dict[str, str] = {}
        """Why images could not be outlined, by annotation ID."""
        self._unsaved: set[str] = set()  # kept on this computer, tried again at the end
        self.cover = Cover()
        self.copying: deque[str] = deque()
        """Images a person dealt with in the first set, still to be copied."""
        self.todo: deque[str] = deque()
        """Images still to be outlined by the model."""
        self._copy: Item | None = None

    # --- on the IO thread ---------------------------------------------------------------

    def start(self) -> None:
        """Make the set if it is only planned, and see what is still to be done."""
        if is_planned(self.target):
            self.target.start_tracking()
        else:
            self.target.refresh(sessions=True)
        self.cover = cover(self.target, self.source)
        first = [k for k in self._tried if k in self.cover.for_model]
        self.todo.extend(dict.fromkeys([*first, *self.cover.for_model]))
        self.copying = deque([*self.cover.by_hand, *self.cover.left_out])

    def copy_next(self) -> None:
        """Take over what a person did with one image in the first set."""
        key = self.copying[0]
        try:
            if self._copy is None:
                self._copy = self._hand_outlines(key)
            if self._copy is not None:
                first = self.cover.by_hand.get(key)
                self._commit(
                    self._copy, None if first is None else first.segmented_with
                )
        except Exception as error:  # noqa: BLE001 - told at the end; the rest goes on
            self.target.ensure_connected()  # no connection: not the image's fault
            if not self._give_up(key, error):
                return
        self._copy = None
        self.copying.popleft()

    def _hand_outlines(self, key: str) -> Item | None:
        """An image with a person's outlines (without: it is left out). Outlines of
        pixels that changed since are not taken: the model gets that image."""
        batch = self._session_of(EXTERNAL_TOOL, None).next_batch(only=[key])
        if batch is None:  # done on another computer meanwhile
            return None
        item = Item(key, "", batch.items[0].pixels, batch)
        first = self.cover.by_hand.get(key)
        if first is None:
            return item
        assert self.source is not None and self._session is not None
        labels = self.source.saved_mask(first)
        changed = first.input_digest not in (None, pixel_digest(item.pixels))
        if labels is None or changed or labels.shape != item.pixels.shape:
            self._session.release(batch)
            self.todo.append(key)
            return None
        item.outlined(labels)
        return item

    def load(self) -> Item | None:
        """The next image for the model, claimed on OMERO; None when it was done
        elsewhere meanwhile or could not be read (it is tried once more at the end)."""
        key = self.todo.popleft()
        row = self._row(key)
        if row.processed:
            return None
        try:
            channel, pixels = self.settings["channel"], None
            if channel != self.target.config.label_channel():
                pixels = read_unit(self.target.image_source, row, channel)
            session = self._session_of(self._drawn_with(), self.settings["model"])
            batch = session.next_batch(only=[key])
        except Exception as error:  # noqa: BLE001 - told at the end; the rest goes on
            self.todo.append(key)
            self.target.ensure_connected()  # no connection: not the image's fault
            if self._give_up(key, error):
                self.todo.remove(key)
            return None
        if batch is None:
            return None
        if pixels is None:
            pixels = batch.items[0].pixels
        return Item(key, row.image_name, pixels, batch)

    def _drawn_with(self) -> str:
        """The program and version that runs the model, as the session records it."""
        family = self.settings["family"]
        return f"{envs.NAMES[family].split()[0]} {envs.version(family)}".strip()

    def save(self, item: Item) -> None:
        """Save one outlined image. Raises ConnectionFailed when there is no
        connection: call it again later."""
        if self._row(item.id).processed:  # asked twice, while the app closes
            return
        self._commit(item, item.made_with)

    def give_back(self, item: Item, error: BaseException) -> None:
        """The model could not outline this image: leave it open."""
        self.failed[item.id] = str(error)
        if self._session is not None and item.batch is not None:
            self._session.release(item.batch)

    def _commit(self, item: Item, proposed: str | None) -> None:
        session, batch = self._session, item.batch
        assert session is not None and batch is not None
        if item.labels is None:
            session.exclude(batch, [item.id], publish_config=False)
            return
        path = batch.mask_dir / f"{item.id}.tif"
        outcome = "failed"
        while outcome == "failed":
            error: Exception = OSError("OMERO did not take the outlines.")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(mask_bytes(item.labels))
            try:
                outcome = session.save(batch, item.id, path, segmented_with=proposed)
            except Exception as raised:  # noqa: BLE001 - told at the end
                error = raised
            if outcome == "failed":
                self.target.ensure_connected()  # no connection: called again later
                if self._give_up(item.id, error):
                    path.write_bytes(mask_bytes(item.labels))
                    session.keep(item.id, path, segmented_with=proposed)
                    self._unsaved.add(item.id)
                    break
        if outcome == "conflict":  # saved on another computer meanwhile
            return
        atomic_write(
            picture_path(self.target, self._row(item.id)),
            lambda p: p.write_bytes(item.picture),
        )
        if not self.target.is_local:  # it is on OMERO; hundreds would fill the disk
            drop_image(self.target, item.id)

    def end(self, *, stopped: bool) -> None:
        """End the session, and save what could not be saved before."""
        if self._session is not None:
            session, self._session = self._session, None
            session.finish(status="interrupted" if stopped else "finished")
        if self._unsaved:
            self.target.reconcile()
            for key in self._unsaved:
                if self._row(key).processed:
                    self.failed.pop(key, None)

    def _session_of(self, tool: str, model: str | None) -> AnnotationSession:
        if self._session is None or self._tool != tool:
            if self._session is not None:
                self._session.finish()
                self._session = None
            self._session = self.target.start_session(
                batch_size=1, tool=tool, model=model
            )
            self._tool = tool
        return self._session

    def _row(self, key: str) -> Row:
        return next(r for r in self.target.rows if r.annotation_id == key)

    def _give_up(self, key: str, error: BaseException) -> bool:
        logger.warning("Image %s of the run failed", key, exc_info=error)
        self._tries[key] += 1
        if self._tries[key] < TRIES:
            return False
        text = str(error).strip().splitlines()
        self.failed[key] = text[0] if text else type(error).__name__
        return True

    # --- on the compute thread ------------------------------------------------------------

    def outline(self, item: Item) -> None:
        """Let the model outline one image, twice if it has to: a process that ran out
        of memory is started again. Raises :class:`ModelError`."""
        tried = self._tried.pop(item.id, None)
        if tried is not None:
            item.labels, item.n_objects = tried.labels, tried.n_objects
            item.picture, item.made_with = tried.picture, tried.made_with
            return
        for left in reversed(range(TRIES)):
            try:
                outline(self._workers, self.settings, self._path, item)
                return
            except ModelError:
                if not left:
                    raise


def outline(
    workers: ModelWorkers, settings: Mapping[str, Any], path: Path, item: Item
) -> Item:
    """Outline one image with the model in ``path``, and take the time (compute
    thread)."""
    started = time.perf_counter()
    params = {**settings["params"], "own_model": str(path)}
    item.outlined(workers.propose(settings["family"], item.pixels, params))
    item.made_with = workers.made_with(settings["family"], params)
    item.seconds += time.perf_counter() - started
    return item


def read_to_try(ts: TrainingSet, row: Row, channel: int) -> Item:
    """An image of a planned set to try the model on (IO thread)."""
    started = time.perf_counter()
    pixels = read_unit(ts.image_source, row, channel)
    return Item(
        row.annotation_id,
        row.image_name,
        pixels,
        seconds=time.perf_counter() - started,
    )


def drop_image(ts: TrainingSet, annotation_id: str) -> None:
    """Delete this computer's copy of an image that is on OMERO."""
    path = input_path(ts.bundle_dir, annotation_id)
    path.unlink(missing_ok=True)
    (path.parent.parent / "model_input" / path.name).unlink(missing_ok=True)


# --- What there is to run, and what a run does ----------------------------------------


@dataclass
class Found:
    """What there is to choose from: the first set, its models, earlier runs."""

    source: TrainingSet | None
    models: list[ModelInfo]
    earlier: list[Earlier]


@dataclass
class Plan:
    """One model and the set its outlines go into, planned or made already."""

    target: TrainingSet
    info: ModelInfo | None
    settings: dict[str, Any]
    cover: Cover
    learned: set[str]
    tested: set[str]
    weakest: Weakest = field(default_factory=Weakest)
    verdict: str = ""
    usable: bool = True
    old: str = ""
    tried: list[Item] = field(default_factory=list[Item])
    path: Path | None = None

    @property
    def planned(self) -> bool:
        return is_planned(self.target)

    @property
    def left(self) -> int:
        cover = self.cover
        return len(cover.for_model) + len(cover.by_hand) + len(cover.left_out)

    def __post_init__(self) -> None:
        self.trying = self.planned and bool(self.cover.for_model)


def find(ts: TrainingSet) -> Found:
    """Read what the page needs to know about ``ts``, either set (IO worker)."""
    ts.refresh(sessions=True)
    source: TrainingSet | None = ts
    if outlined_in(ts.config) is not None:
        try:
            source = open_first(ts)
        except Exception:  # noqa: BLE001 - deleted, or in another group: said on the page
            logger.warning("The first set of %s did not open", ts.name, exc_info=True)
            source = None
    models: list[ModelInfo] = []
    if source is not None:
        models = models_of(source)
    earlier = [] if source is not ts else earlier_runs(ts)
    return Found(source, models, earlier)


def make_plan(ts: TrainingSet, found: Found, info: ModelInfo | None) -> Plan:
    """What a run with ``info`` does; goes on with the set it has already (IO worker).

    Raises:
        ModelError: The app cannot run this model on these images.
    """
    source = found.source
    if outlined_in(ts.config) is not None:
        target = ts
    else:
        assert source is not None and info is not None
        earlier = next((e for e in found.earlier if e.digest == info.digest), None)
        if earlier is not None:
            target = open_like(ts, earlier.ref)
        else:
            settings = run_settings(info, ts.config)
            target = plan(ts, settings, [e.config.name for e in found.earlier])
    settings = target.config.own_extension()["run"]
    made = Plan(target, info, settings, cover(target, source), set(), set())
    made.weakest = weakest_kept(target.config)
    if info is not None:
        made.learned, made.tested = used_by(info, target.rows)
        made.weakest = weakest_condition(info)
        made.verdict, made.usable = training.verdict(info)
        made.old = outdated(info, source.units()) if source is not None else ""
    return made


# --- What to look at first ----------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Group:
    """Images to look at, and why."""

    why: str
    ids: tuple[str, ...]


def far_more(rows: Sequence[Row], key: str) -> list[str]:
    """Images with far more objects than the others of their condition (see
    :func:`~.explore_data.unusual_counts`)."""
    counts = {r.annotation_id: r.n_objects for r in rows if r.n_objects is not None}
    unusual = unusual_counts(counts, {r.annotation_id: condition(r, key) for r in rows})
    return [name for name, (usual, _) in unusual.items() if counts[name] > usual]


def drawn_by_model(rows: Sequence[Row], config: AnnotationConfig) -> list[Row]:
    """The images the model outlined, also when a person corrected them since."""
    tools = {s.id for s in config.sessions if s.tool not in (None, EXTERNAL_TOOL)}
    corrected = {s.id for s in config.sessions if s.tool is None}
    return [
        r
        for r in rows
        if r.processed
        and not r.excluded
        and (r.session in tools or (r.session in corrected and r.segmented_with))
    ]


@dataclass(frozen=True, slots=True)
class Sample:
    """Images drawn at random, and what a person made of them."""

    ids: tuple[str, ...]
    unchecked: tuple[str, ...]
    corrected: int

    def of_100(self) -> tuple[int, int]:
        """Between how many of 100 images need correcting, with 95% confidence
        (Wilson's interval)."""
        result: Any = binomtest(self.corrected, len(self.ids))
        low, high = result.proportion_ci(method="wilson")
        return math.floor(100 * low), math.ceil(100 * high)


SAMPLE = 20
"""Images drawn at random to judge a run by."""


def random_sample(ts: TrainingSet) -> Sample | None:
    """The same images on every computer, whatever was checked before: a sample of only
    what is left would leave out the ones that looked worst. None if the model outlined
    too few images for a sample to save work."""
    config = ts.config
    drawn = drawn_by_model(ts.units(), config)
    if len(drawn) < 2 * SAMPLE:
        return None
    drawn.sort(key=lambda r: hashlib.sha256(r.annotation_id.encode()).digest())
    chosen = drawn[:SAMPLE]
    people = {s.id for s in config.sessions if s.tool is None}
    return Sample(
        tuple(r.annotation_id for r in chosen),
        tuple(r.annotation_id for r in unchecked(chosen, config, looked_at(ts))),
        sum(r.session in people for r in chosen),
    )


def look_first(
    rows: Sequence[Row],
    config: AnnotationConfig,
    key: str,
    weak: tuple[str, str] | None,
) -> list[Group]:
    """The images whose outlines a model drew that need a human eye most, checked or
    not: an image can be in several groups."""
    drawn = drawn_by_model(rows, config)
    groups = [
        Group(
            "No objects found",
            tuple(r.annotation_id for r in drawn if r.n_objects == 0),
        ),
        Group(
            f"Far more objects than others with the same {key}"
            if key
            else "Far more objects than the others",
            tuple(far_more(drawn, key)),
        ),
    ]
    if weak is not None:
        name, value = weak
        groups.append(
            Group(
                f"{name} {value}, where the model did worst on the test images",
                tuple(
                    r.annotation_id for r in drawn if r.well_metadata.get(name) == value
                ),
            )
        )
    return [g for g in groups if g.ids]
