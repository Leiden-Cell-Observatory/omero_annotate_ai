"""In-memory stand-ins for OMERO and image sources, shared by the unit tests.

:class:`FakeOmero` replaces every OMERO call the pipeline makes (it subclasses the
pipeline's :class:`OmeroWrites` seam): a tracking table, label files and ROIs with
their tags. It can fail a call (``fail``) or simulate the process dying mid-call
(``crash``), which raises :class:`Crash` - a ``BaseException`` the pipeline does not
catch, like a killed kernel.
"""

from __future__ import annotations

import contextlib
import subprocess
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd

from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.bundle import Accepted
from omero_annotate_ai.candidates import in_order
from omero_annotate_ai.core.annotation_config import (
    AnnotationConfig,
    create_default_config,
)
from omero_annotate_ai.omero.omero_utils import SetAccess
from omero_annotate_ai.omero.tracking_table import update_table_cells
from omero_annotate_ai.rows import new_table_frame, rows_to_frame
from omero_annotate_ai.sources import ImageMeta
from omero_annotate_ai.sources.base import clamp_region
from omero_annotate_ai.sources.uri import omero_uri, parse_omero_uri
from omero_annotate_ai.trainingset import OmeroWrites, TrainingSet


class Crash(BaseException):
    """The process died here (not caught by the pipeline's error handling)."""


@contextlib.contextmanager
def another_program(folder, holder="other"):
    """A second program that has taken a set's folder; killed at the end."""
    code = (
        "import sys, time; from pathlib import Path; "
        "from omero_annotate_ai.bundle import take_folder; "
        "take_folder(Path(sys.argv[1]), sys.argv[2]); "
        "print('taken', flush=True); time.sleep(60)"
    )
    program = subprocess.Popen(
        [sys.executable, "-c", code, str(folder), holder], stdout=subprocess.PIPE
    )
    try:
        assert program.stdout.readline().strip() == b"taken"
        yield
    finally:
        program.kill()
        program.communicate()


class FakeImage:
    """Handle with no OMERO methods: proves the pipeline only talks to the source."""

    def __init__(self, image_id, name):
        self.image_id = image_id
        self.name = name


class FakeImageSource:
    """In-memory ImageSource over (t, c, z, y, x) arrays; records read calls."""

    pixel_size = (1.0, 0.325, 0.325)
    channels: tuple[str, ...] = ()

    def __init__(self, arrays):
        self.arrays = arrays  # {image_id: ndarray (t, c, z, y, x)}
        self.reads = []

    def get_image(self, image_id):
        if isinstance(image_id, str):
            image_id = parse_omero_uri(image_id)
        if image_id not in self.arrays:
            raise LookupError(image_id)
        return FakeImage(image_id, f"img{image_id}")

    def metadata(self, image):
        t, c, z, y, x = self.arrays[image.image_id].shape
        return ImageMeta(
            omero_uri(image.image_id),
            image.name,
            t,
            c,
            z,
            y,
            x,
            str(self.arrays[image.image_id].dtype),
            pixel_size=self.pixel_size,
        )

    def channel_names(self, image):
        return list(self.channels[: self.arrays[image.image_id].shape[1]])

    def read_plane(self, image, *, t, c, z, region=None):
        self.reads.append(("plane", image.image_id, t, c, z, region))
        plane = self.arrays[image.image_id][t, c, z]
        if region is not None:
            x, y, w, h = clamp_region(region, *plane.shape)
            plane = plane[y : y + h, x : x + w]
        return plane

    def read_volume(self, image, *, t, c, z_start, z_end, region=None):
        self.reads.append(("volume", image.image_id, t, c, (z_start, z_end), region))
        return np.stack(
            [
                self.read_plane(image, t=t, c=c, z=z, region=region)
                for z in range(z_start, z_end + 1)
            ]
        )


class FrameTable:
    """An OMERO.tables table over a fake's DataFrame, with the server's semantics.

    ``readCoordinates`` returns every column of the rows asked for; ``slice`` the
    given columns; ``update`` writes every column it is given for every row it is
    given - exactly what the server does, so a client that writes back more than it
    changed overwrites a concurrent writer. ``FakeOmero.hooks`` runs another
    computer's action once just before a method.
    """

    def __init__(self, omero: FakeOmero, table_id: int):
        self._omero, self._id = omero, table_id

    @property
    def _frame(self) -> pd.DataFrame:
        return self._omero.tables[self._id]

    def _hook(self, name: str) -> None:
        self._omero._hook(name)

    def getHeaders(self):
        return [SimpleNamespace(name=str(c)) for c in self._frame.columns]

    def getNumberOfRows(self):
        return len(self._frame)

    def _data(self, columns, rows):
        frame = self._frame
        return SimpleNamespace(
            columns=[
                SimpleNamespace(
                    name=str(frame.columns[c]), values=[frame.iat[r, c] for r in rows]
                )
                for c in columns
            ],
            rowNumbers=list(rows),
        )

    def read(self, columns, start, stop):
        self._hook("read")
        return self._data(columns, range(start, stop))

    def readCoordinates(self, rows):
        self._hook("readCoordinates")
        return self._data(range(len(self._frame.columns)), rows)

    def slice(self, columns, rows):
        self._hook("slice")
        return self._data(columns, rows)

    def update(self, data):
        self._hook("update")
        frame = self._frame
        for i, row in enumerate(data.rowNumbers):
            for column in data.columns:
                frame.iat[row, frame.columns.get_loc(column.name)] = column.values[i]


@dataclass
class Upload:
    image_id: int
    tag: str
    pixels: np.ndarray | None = None
    accepted: Accepted | None = None


@dataclass
class FakeOmero(OmeroWrites):
    """OMERO in memory: one tracking table, label files and ROIs with their tags.

    ``fail`` / ``crash`` map a call name (``label``, ``label_after``, ``roi``,
    ``roi_after``, ``table``, ``read``, ``cells``, ``delete``) to the 1-based call
    number that fails with a ``ConnectionError`` / dies with :class:`Crash` (and so
    does every later one: a dead process does not try again).
    ``retire`` moves a replaced label off its image, ``history`` adds events to the
    history and ``read_history`` reads them.
    ``*_after`` fire once the object exists on the server, i.e. the upload happened
    but the caller never heard back. ``hooks`` maps ``read_config``,
    ``replace_config`` or a table method (see :class:`FrameTable`) to a callable run
    once just before it (``read_config``: just after reading): another computer
    acting at that moment.
    """

    fail: dict[str, int] = field(default_factory=dict)
    crash: dict[str, int] = field(default_factory=dict)
    tables: dict[int, pd.DataFrame] = field(default_factory=dict)
    titles: dict[int, str] = field(default_factory=dict)
    labels: dict[int, Upload] = field(default_factory=dict)
    rois: dict[int, Upload] = field(default_factory=dict)
    retired: dict[int, int] = field(default_factory=dict)  # label -> set's table
    history: dict[int, list[dict]] = field(default_factory=dict)
    configs: list[int] = field(default_factory=list)
    config_text: dict[int, str] = field(default_factory=dict)
    candidates_text: dict[int, str] = field(default_factory=dict)
    models: list = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    hooks: dict[str, Callable[[], None]] = field(default_factory=dict)
    # Columns new tables lack, like a table made by an older version (e.g. 0.5.0
    # tables have no ISCC columns). Writes follow the table's columns, as on OMERO.
    missing_columns: tuple[str, ...] = ()
    # Users who may change the set although it is not theirs; None: everybody.
    writers: tuple[str, ...] | None = None
    owner: str = "tester"
    _next_id: int = 100

    def conn(self, user: str = "tester") -> Mock:
        """A connection of ``user`` whose getObject finds the tables, labels and ROIs."""
        conn = Mock()

        def get_object(kind, object_id=None, attributes=None):
            if object_id is None:
                return None
            store = {
                "FileAnnotation": {**self.labels, **dict.fromkeys(self.tables, True)},
                "Roi": self.rois,
            }.get(kind, {})
            return Mock() if int(object_id) in store else None

        conn.getObject.side_effect = get_object
        conn.host, conn.port = "fake.omero", 4064
        conn.getUser.return_value.getName.return_value = user
        return conn

    def access(self, conn, table_id, image_id):
        user = conn.getUser().getName()
        shared = self.writers is None
        return SetAccess(
            write=shared or user == self.owner or user in self.writers,
            mine=user == self.owner,
            owner=self.owner,
            group="lab",
            sharing="write" if shared else "look",
        )

    def _new_id(self) -> int:
        self._next_id += 1
        return self._next_id

    def _call(self, name: str) -> None:
        self.calls[name] = self.calls.get(name, 0) + 1
        if self.crash.get(name, self.calls[name] + 1) <= self.calls[name]:
            raise Crash(name)
        if self.fail.get(name) == self.calls[name]:
            raise ConnectionError(f"simulated {name} failure")

    # tables -------------------------------------------------------------------
    def find_tables(self, conn):
        return [(i, name, "") for i, name in reversed(self.titles.items())]

    def create_table(self, conn, rows, title, container_type, container_ids):
        table_id = self._new_id()
        self.titles[table_id] = title
        self.tables[table_id] = new_table_frame(rows).drop(
            columns=list(self.missing_columns)
        )
        return table_id

    def read_table(self, conn, table_id):
        self._call("read")
        return self.tables[table_id].copy()

    def write_rows(self, conn, table_id, rows):
        """In place, like OMERO: existing rows keep their row number, new ones append."""
        self._call("table")
        new = rows_to_frame(rows)
        table = self.tables[table_id]
        position = {str(k): i for i, k in enumerate(table["annotation_id"])}
        fresh = new[~new["annotation_id"].astype(str).isin(position)]
        for _, row in new.iterrows():
            at = position.get(str(row["annotation_id"]))
            if at is None:
                continue
            for name in new.columns:
                if name in table.columns:  # OMERO cannot add columns to a table
                    table.iat[at, table.columns.get_loc(name)] = row[name]
        if len(fresh):
            fresh = fresh[[c for c in table.columns if c in fresh.columns]]
            self.tables[table_id] = pd.concat([table, fresh], ignore_index=True)
        return {"updated": len(new) - len(fresh), "added": len(fresh)}

    def read_rows(self, conn, table_id, keys):
        self._call("read")
        table = self.tables[table_id]
        wanted = [str(k) for k in keys]
        return table[table["annotation_id"].astype(str).isin(wanted)].copy()

    def update_cells(self, conn, table_id, keys, change):
        self._call("cells")
        return update_table_cells(FrameTable(self, table_id), keys, change)

    def _hook(self, name: str) -> None:
        hook = self.hooks.pop(name, None)
        if hook is not None:
            hook()

    def replace_config(self, conn, table_id, file_path, container_type, container_id):
        self._hook("replace_config")
        self.configs.append(table_id)
        with open(file_path, encoding="utf-8") as handle:
            self.config_text[table_id] = handle.read()
        return self._new_id()

    def read_config(self, conn, table_id):
        text = self.config_text.get(int(table_id))
        self._hook("read_config")  # after reading: the caller acts on what it read
        return None if text is None else AnnotationConfig.from_yaml(text)

    def replace_candidates(
        self, conn, table_id, file_path, container_type, container_id
    ):
        with open(file_path, encoding="utf-8") as handle:
            self.candidates_text[table_id] = handle.read()
        return self._new_id()

    def read_candidates(self, conn, table_id):
        return self.candidates_text.get(int(table_id))

    def list_models(self, conn, table_id):
        return self.models

    def image_names(self, conn, image_ids):
        return {i: f"img{i}" for i in image_ids}

    # uploads ------------------------------------------------------------------
    def upload_label(self, conn, image_id, label_img, **fields):
        self._call("label")
        label_id = self._new_id()
        self.labels[label_id] = Upload(
            int(image_id), fields["tag"], label_img.copy(), fields.get("accepted")
        )
        self._call("label_after")
        return label_id

    def upload_roi(self, conn, image_id, label_img, **fields):
        self._call("roi")
        if not np.any(label_img):
            return None
        roi_id = self._new_id()
        self.rois[roi_id] = Upload(int(image_id), fields["tag"], label_img.copy())
        self._call("roi_after")
        return roi_id

    def find_tagged(self, conn, image_id, tag):
        def ids(store):
            return sorted(
                i
                for i, u in store.items()
                if u.image_id == image_id and u.tag == tag and i not in self.retired
            )

        return ids(self.labels), ids(self.rois)

    def download_label(self, conn, label_id, most):
        upload = self.labels.get(int(label_id))
        return None if upload is None else upload.pixels

    def label_accepted(self, conn, label_id):
        upload = self.labels.get(int(label_id))
        return None if upload is None else upload.accepted

    def object_exists(self, conn, kind, object_id):
        store = self.rois if kind == "Roi" else self.labels
        return int(object_id) in store

    def delete_objects(self, conn, kind, ids):
        self._call("delete")
        store = self.rois if kind == "Roi" else self.labels
        for i in ids:
            store.pop(int(i), None)

    def retire_label(self, conn, table_id, label_id):
        self._call("retire")
        if int(label_id) in self.labels:
            self.retired[int(label_id)] = table_id

    def retired_labels(self, conn, table_id, tag):
        return [
            i
            for i, t in sorted(self.retired.items(), reverse=True)
            if t == table_id and self.labels[i].tag == tag
        ]

    # history --------------------------------------------------------------------
    def read_history(self, conn, table_id):
        self._call("read_history")
        return list(self.history.get(int(table_id), ()))

    def add_history(self, conn, table_id, events):
        self._call("history")
        self.history.setdefault(int(table_id), []).extend(events)
        self._call("history_after")

    # checks -------------------------------------------------------------------
    def checked(self, table_id) -> set[str]:
        """The units with a published event of somebody checking them."""
        return {
            e["annotation_id"]
            for e in self.history.get(table_id, ())
            if e["action"] == "checked"
        }

    @property
    def on_images(self) -> set[int]:
        """The label files a person sees at the images."""
        return self.labels.keys() - self.retired.keys()

    def uploads_per_tag(self) -> dict[str, tuple[int, int]]:
        """tag -> (number of label files, number of ROIs) on the images."""
        counts: dict[str, list[int]] = {}
        for label_id in self.on_images:
            counts.setdefault(self.labels[label_id].tag, [0, 0])[0] += 1
        for upload in self.rois.values():
            counts.setdefault(upload.tag, [0, 0])[1] += 1
        return {tag: (n[0], n[1]) for tag, n in counts.items()}


# --- Training sets on the fakes -------------------------------------------------------


def omero_set(tmp_path, n_images=3):
    """A dataset of ``n_images`` 16x16 images (pixel value = image ID), all training."""
    source = FakeImageSource(
        {
            i: np.full((1, 1, 1, 16, 16), i, dtype=np.uint16)
            for i in range(1, n_images + 1)
        }
    )
    config = create_default_config()
    config.name = "fake_set"
    config.omero.container_type = "dataset"
    config.omero.container_id = 1
    config.training.train_n = n_images
    config.training.validate_n = 0
    config.training.test_n = 0
    return config, source, FakeOmero()


def plate_uris(conditions, per_well=1):
    """For ``TrainingSet.get_image_uris``: every image of the fake source, ``per_well``
    in a well, with the metadata ``conditions[image_id]``."""

    def get_image_uris(self):
        self._omero_wells = {
            omero_uri(i): {
                "well": f"A{i // per_well}",
                "field": str(i % per_well),
                "well_metadata": conditions[i],
            }
            for i in self.image_source.arrays
        }
        self._omero_plates = dict.fromkeys(self._omero_wells, 1)
        return in_order(self._omero_wells)

    return get_image_uris


def image_mask(pixels):
    """The scripted user's mask: the whole plane, labelled with the image's ID."""
    return np.full(np.asarray(pixels).shape, int(np.asarray(pixels).max()), np.uint16)


def create_set(config, source, omero, home, events=None, **kwargs) -> TrainingSet:
    """A new training set on the fakes (home folder ``home``), over all images."""
    kwargs.setdefault("images", [source.get_image(i) for i in sorted(source.arrays)])
    return TrainingSet.create(
        config,
        None if config.storage == "local" else omero.conn(),
        home=home,
        image_source=source,
        omero_writes=omero,
        events=None if events is None else events.append,
        **kwargs,
    )


def reopen(
    ts, source, omero, events=None, *, user="tester", home=None, **kwargs
) -> TrainingSet:
    """The same set opened again by its table ID (repairs it first), by ``user``."""
    return TrainingSet.open(
        ts.table_id,
        omero.conn(user),
        home=home or ts.home,
        image_source=source,
        omero_writes=omero,
        events=None if events is None else events.append,
        **kwargs,
    )


def annotate(ts, limit=None, **kwargs) -> int:
    """Annotate the pending units like a scripted user (``limit`` units at most)."""
    return ts.annotate(ScriptedAnnotator(image_mask, limit=limit), **kwargs)


def make_mifa_ready(config):
    """Fill the description fields MIFA requires (study, keywords, link, version)."""
    from bioimage_annotation_schema import datamodel as bas

    config.study = bas.Study(
        title="Nuclei", description="Nuclei in a test screen", funding_statement="None."
    )
    config.keywords = ["nuclei"]
    config.links = [bas.Link(url="https://example.org/set")]
    config.version = "1"
    config.license = "CC-BY-4.0"
    return config
