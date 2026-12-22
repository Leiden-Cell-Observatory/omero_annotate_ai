# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""A new training set: which images on OMERO, which channel, how many of them.

What the form does not ask has a default that suits most plates: the images are picked at
random and spread over the conditions, some are kept apart to test the model on, and the
training set is saved on OMERO. The napari plugin and the notebooks ask for more.
"""

from __future__ import annotations

import re
import secrets
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

import numpy as np
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QFormLayout,
    QLineEdit,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from ..errors import SelectionError
from ..forms import (
    WELL_CONTAINERS,
    NewSetForm,
    Planes,
    channel_rows,
    well_condition_keys,
)
from ..napari_plugin._wizard import ContainerBrowser, combo
from ..omero._untyped import ezomero, omero_rtypes, omero_sys
from ..omero.omero_utils import (
    _channel_labels,
    get_container_info,
    plate_well_metadata,
)
from ..planning import ImageInfo, SplitSpec, plan_usable_split
from ..rows import Row
from ..sources import read_unit
from ..sources.omero import OmeroImageSource
from ..sources.uri import omero_uri, parse_omero_uri
from ..trainingset import TrainingSet, _well_name
from ..words import are, count
from . import parts
from .account import switch_group
from .labels import wrapped

if TYPE_CHECKING:
    from .panel import Panel

DRAWS = 40
Projection = Literal["focus", "max", "min"]
SEEDS = 2**31
PROJECTIONS: tuple[tuple[Projection, str], ...] = (
    ("focus", "Sharpest slice"),
    ("max", "Maximum projection"),
    ("min", "Minimum projection"),
)
FEWEST = 7
"""Images a model can be trained with: five to learn from, one to check the training and
one to test the model (see :func:`share_out` and :data:`.training.LEAST_TRAINING`)."""
USUAL = 18
"""Images to label to start with: a few hours' work. Step 3 can add more."""
BATCH_SIZE = 3
"""Images the app asks for at a time, so that colleagues find open images too."""
_TRANSMITTED = re.compile(
    r"bright|trans|phase|\b(bf|tl|dic|ph\d?)\b", re.IGNORECASE | re.ASCII
)
# Well keys that usually hold what was done to the cells, tried first to spread over.
_TREATMENT = re.compile(
    r"treat|compound|drug|condition|sirna|genotype|perturb", re.IGNORECASE
)


class Sizes(NamedTuple):
    """How many channels, slices and timepoints an image has."""

    c: int
    z: int
    t: int


@dataclass
class Found:
    """What the form needs to know of the picked containers. Images can differ in
    size: ``channels`` are those of one that has the most, ``size_z`` and ``size_t``
    the largest there are, and ``sizes`` has every image by its URI."""

    name: str
    images: list[ImageInfo]  # by image ID, as TrainingSet orders them
    channels: list[str]
    size_z: int = 1
    size_t: int = 1
    wells: dict[int, dict[str, str]] = field(default_factory=dict)
    mihcsme: set[str] = field(default_factory=set)
    sizes: dict[str, Sizes] = field(default_factory=dict)
    channels_vary: bool = False
    """Some images name their channels differently, or in another order."""

    def size(self, image: ImageInfo) -> Sizes:
        largest = Sizes(len(self.channels), self.size_z, self.size_t)
        return self.sizes.get(image.uri, largest)


def read_containers(conn: Any, kind: str, ids: list[int]) -> Found:
    """On the IO worker: the images of the containers, their channels and wells."""
    wells: dict[int, dict[str, str]] = {}
    mihcsme: set[str] = set()
    if kind in WELL_CONTAINERS:
        wells, mihcsme = plate_well_metadata(conn, kind, ids)
        images = _plate_images(conn, kind, ids, wells)
    else:
        found = {i for c in ids for i in ezomero.get_image_ids(conn, **{kind: c})}
        images = [ImageInfo(omero_uri(i)) for i in sorted(found)]
    infos: list[dict[str, Any]] = []
    for i in ids:
        info = get_container_info(conn, kind, i)
        if info is None:
            raise SelectionError(f"Could not read {kind} {i}. Pick it again to retry.")
        infos.append(info)
    sizes = _image_sizes(conn, images)
    # A single small image, such as an overview, must not stand for all of them.
    largest = Sizes(*map(max, zip(Sizes(1, 1, 1), *sizes.values(), strict=True)))
    all_names = [info["channel_names"] for info in infos if info["channel_names"]]
    names = next((n for n in all_names if len(n) == largest.c), None)
    if names is None and sizes:
        uri = next(uri for uri, size in sizes.items() if size.c == largest.c)
        names = _channel_labels(conn.getObject("Image", parse_omero_uri(uri)))
    return Found(
        str(infos[0]["container_name"] or ""),
        images,
        names or [f"Channel {i + 1}" for i in range(largest.c)],
        largest.z,
        largest.t,
        wells,
        mihcsme,
        sizes,
        any(info["channel_names_vary"] for info in infos)
        or any(n != all_names[0] for n in all_names),
    )


def _image_sizes(conn: Any, images: list[ImageInfo]) -> dict[str, Sizes]:
    """The sizes of all images, by URI, in a query per 10,000 images."""
    found: dict[str, Sizes] = {}
    for start in range(0, len(images), 10_000):
        params = omero_sys.ParametersI()
        ids = [parse_omero_uri(i.uri) for i in images[start : start + 10_000]]
        params.add("ids", omero_rtypes.rlist([omero_rtypes.rlong(i) for i in ids]))
        rows = conn.getQueryService().projection(
            "select p.image.id, p.sizeC, p.sizeZ, p.sizeT from Pixels p "
            "where p.image.id in (:ids)",
            params,
            conn.SERVICE_OPTS,
        )
        for image, *size in rows:
            found[omero_uri(image.val)] = Sizes(*(n.val for n in size))
    return found


def _plate_images(
    conn: Any, kind: str, ids: list[int], wells: dict[int, dict[str, str]]
) -> list[ImageInfo]:
    """The images of plates or screens with their wells, in one query."""
    plates = (
        [p for s in ids for p in ezomero.get_plate_ids(conn, screen=s)]
        if kind == "screen"
        else ids
    )
    if not plates:
        return []
    params = omero_sys.ParametersI()
    params.add("pids", omero_rtypes.rlist([omero_rtypes.rlong(i) for i in plates]))
    rows = conn.getQueryService().projection(
        "select s.image.id, w.id, w.row, w.column, w.plate.id from WellSample s "
        "join s.well w where w.plate.id in (:pids)",
        params,
        conn.SERVICE_OPTS,
    )
    found = {
        image.val: ImageInfo(
            omero_uri(image.val),
            str(plate.val),
            _well_name(row.val, column.val),
            wells.get(well.val, {}),
        )
        for image, well, row, column, plate in rows
    }
    return [found[i] for i in sorted(found)]


def spread_keys(wells: dict[int, dict[str, str]], mihcsme: set[str]) -> list[str]:
    """The conditions images can be spread over: the well keys whose value differs
    between wells, treatments first."""
    keys = [
        key
        for _, key in well_condition_keys(wells, mihcsme)
        if len({kv.get(key) for kv in wells.values()}) > 1
    ]
    return sorted(keys, key=lambda key: _TREATMENT.search(key) is None)


def starting_projection(channel: str) -> Projection:
    """``focus`` for transmitted light, whose maximum over a stack is a blur; ``max``
    for fluorescence."""
    return "focus" if _TRANSMITTED.search(channel) else "max"


def pick_images(
    images: Sequence[ImageInfo],
    spec: SplitSpec,
    seed: int,
    draws: int = DRAWS,
    unusable: Collection[str] = (),
) -> int:
    """The seed that picks the images of the training set: of the draws from ``seed``
    on, the one that shares the fewest wells between training and testing.
    Images of one well look alike, and a model tested on a well it was trained on looks
    better than it is. ``unusable``: the URIs of images the set would leave out.

    Raises:
        SelectionError: There are fewer images than asked for.
    """
    best, fewest = seed, len(images) + 1
    for draw in range(seed, seed + draws):
        plan = plan_usable_split(
            images, spec, draw, lambda uris: [uri for uri in uris if uri in unusable]
        )
        learned = {
            (image.plate, image.well)
            for image in images
            if image.well and plan.assignment.get(image.uri) == "training"
        }
        shared = sum(
            (image.plate, image.well) in learned
            for image in images
            if plan.assignment.get(image.uri) in ("validation", "test")
        )
        if shared < fewest:
            best, fewest = draw, shared
        if shared == 0:
            break
    return best


class NewSet(QWidget):
    """The form. ``created(ts)`` once the training set is made."""

    created = Signal(object)
    cancelled = Signal()

    def __init__(self, panel: Panel, taken: Collection[str] = ()) -> None:
        """``taken``: names of the training sets there are."""
        super().__init__()
        self.panel, self._taken = panel, taken
        self.found: Found | None = None
        self._making = self._closed = False
        self._counts_changed = self._projection_chosen = False
        self._given_name = ""  # the name filled in here, replaced with the next pick

        self.browser = ContainerBrowser(self._run)
        self.browser.picked.connect(self._picked)
        self.browser.list.setMinimumHeight(100)
        self.channel = combo()
        self.channel.currentIndexChanged.connect(lambda _: self._channel_changed())
        self.projection = combo()
        for how, name in PROJECTIONS:
            self.projection.addItem(name, how)
        self.projection.activated.connect(lambda _: self._choose_projection())
        self.projection.setToolTip("How a z-stack becomes the flat image you label")
        self.timepoint = QSpinBox()
        self.timepoint.valueChanged.connect(lambda _: self._timepoint_changed())
        self.number = QSpinBox()
        self.number.setRange(1, 1)
        self.number.valueChanged.connect(lambda _: self._number_changed())
        self.name = QLineEdit()
        self.note = wrapped(role="muted")
        self.make = parts.button("Make training set", self.make_set)
        parts.fill(self.make, True)
        self.make.setEnabled(False)
        self.cancel = parts.button("Cancel", self.cancelled.emit)

        self.fields = QFormLayout()
        self.fields.addRow("Channel to label", self.channel)
        self.fields.addRow("Z-stack", self.projection)
        self.fields.addRow("Timepoint", self.timepoint)
        self.fields.addRow("Images to label", self.number)
        self.fields.addRow("Name", self.name)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addWidget(self.browser, 1)
        column.addLayout(self.fields)
        column.addWidget(self.note)
        column.addWidget(self.make)
        column.addWidget(self.cancel)
        self._show_found(None)
        self.browser.set_connection(panel.conn)

    def _run(
        self,
        fn: Callable[[], Any],
        done: Callable[[Any], None],
        doing: str = "read from OMERO",
        failed: Callable[[BaseException], None] | None = None,
    ) -> None:
        """On the IO worker; an answer after the form is closed is for nobody."""
        self.panel.run_io(
            fn,
            lambda result: None if self._closed else done(result),
            doing,
            lambda exc: None if self._closed or failed is None else failed(exc),
        )

    def close_form(self) -> None:
        """Back to the group that was chosen before."""
        self._closed = True
        conn, group = self.panel.conn, self.browser.first_group
        if conn is not None and group is not None:
            self.panel.io.run(
                lambda: switch_group(conn, group), lambda _: None, lambda _: None
            )

    # --- the images ----------------------------------------------------------------

    def _picked(self) -> None:
        picked, kind, conn = self.browser.selected, self.browser.kind, self.panel.conn
        self._show_found(None)
        if not picked:
            return
        self.note.setText("Reading the images")

        def show(found: Found) -> None:
            if (self.browser.selected, self.browser.kind) == (picked, kind):
                self._show_found(found)

        self._run(
            lambda: read_containers(conn, kind, picked),
            show,
            "read the images",
            lambda _: self.note.setText(""),
        )

    def _show_found(self, found: Found | None) -> None:
        """Fill the form for newly picked images (None: nothing picked yet)."""
        self.found = None  # the fields below change one by one: not a choice yet
        self._counts_changed = self._projection_chosen = False
        self.channel.clear()
        self.timepoint.setValue(0)
        for widget, shown in (
            (self.channel, found is not None),
            (self.projection, found is not None and found.size_z > 1),
            (self.timepoint, found is not None and found.size_t > 1),
            (self.number, found is not None),
            (self.name, found is not None),
        ):
            self.fields.setRowVisible(widget, shown)
        self.panel.viewer.clear()
        self.make.setEnabled(False)
        self.note.setText("" if found else "Pick the images you want to analyse.")
        if found is None:
            return
        self.channel.addItems(found.channels)
        self.timepoint.setMaximum(found.size_t - 1)
        if self.name.text() in ("", self._given_name):
            name, number = found.name, 1
            while name in self._taken:
                number += 1
                name = f"{found.name} {number}"
            self._given_name = name
            self.name.setText(name)
        self.found = found
        self._channel_changed()

    def _channel_changed(self) -> None:
        if self.found is None:
            return
        if not self._projection_chosen:
            how = starting_projection(self.channel.currentText())
            self.projection.setCurrentIndex(self.projection.findData(how))
        self._images_changed()
        self._show_image()

    def _choose_projection(self) -> None:
        self._projection_chosen = True
        self._show_image()

    def _timepoint_changed(self) -> None:
        self._images_changed()
        self._show_image()

    def images(self) -> list[ImageInfo]:
        """The images that have the channel and the timepoint."""
        found = self.found
        if found is None:
            return []
        channel, timepoint = self.channel.currentIndex(), self.timepoint.value()
        sizes = ((image, found.size(image)) for image in found.images)
        return [i for i, size in sizes if size.c > channel and size.t > timepoint]

    def _images_changed(self) -> None:
        number = len(self.images())
        self.number.blockSignals(True)
        self.number.setRange(min(FEWEST, number), number)
        if not self._counts_changed:
            self.number.setValue(min(USUAL, number))
        self.number.blockSignals(False)
        self._show_words()

    def _number_changed(self) -> None:
        self._counts_changed = True
        self._show_words()

    def _counts(self) -> dict[str, int]:
        """How the images are divided: one in three is kept apart, as far as it goes."""
        return share_out(self.number.value())

    def _spread_over(self) -> list[str]:
        """The condition; never the wells: that puts each of them on both sides."""
        found = self.found
        return spread_keys(found.wells, found.mihcsme)[:1] if found is not None else []

    def _show_words(self) -> None:
        found, images = self.found, self.images()
        self.make.setEnabled(len(images) >= FEWEST and not self._making)
        if found is None:
            return
        if not images:
            self.note.setText("There are no images here with that channel.")
            return
        if len(images) < FEWEST:
            self.note.setText(
                f"Only {are(len(images), 'image')} here, and training a model needs at "
                f"least {FEWEST}. Pick more plates or datasets with Ctrl-click."
            )
            return
        counts = self._counts()
        keys = self._spread_over()
        spread = f", some of each {keys[0]}" if keys else ""
        text = (
            f"{self.number.value():,} of {count(len(images), 'image')}, picked at "
            f"random{spread}. {self.number.value() - counts['test']} to train the "
            f"model with, {counts['test']} to test it."
        )
        if found.channels_vary:
            text += " Not all images have the same channels: check the image."
        self.note.setText(text)

    def _show_image(self) -> None:
        """The first image in napari, as it will be labelled."""
        images, found, conn = self.images(), self.found, self.panel.conn
        if found is None or not images:
            return
        image, channel = images[0], self.channel.currentIndex()
        row = Row(
            image_uri=image.uri,
            image_name=image.uri,
            annotation_id="preview",
            timepoint=self.timepoint.value(),
        )
        slices = found.size(image).z
        if slices > 1:
            row.projection = self.projection.currentData()
            row.z_start, row.z_end = 0, slices - 1
        asked = (image, channel, row.timepoint, row.projection)
        self._asked = asked

        def show(pixels: np.ndarray) -> None:
            if self._asked == asked and self.found is found:
                self.panel.viewer.show(pixels, None)

        self._run(
            lambda: read_unit(OmeroImageSource(conn), row, channel),
            show,
            "show the first image",
        )

    # --- making it -------------------------------------------------------------------

    def form(self) -> NewSetForm:
        """The fields; what is not asked has its default."""
        found = self.found
        assert found is not None
        rows, label = channel_rows(found.channels), self.channel.currentIndex()
        rows = channel_rows(found.channels, label)
        fewest = min(found.size(i).c for i in self.images())
        for row in rows:  # the other channels can be shown in napari
            row.show = row.index != label and row.index < fewest
        counts, keys = self._counts(), self._spread_over()
        taken = {i.uri for i in self.images()}
        seed = pick_images(
            found.images,
            SplitSpec(
                stratify_by=tuple(keys),
                train_n=counts["training"],
                validate_n=counts["validation"],
                test_n=counts["test"],
            ),
            secrets.randbelow(SEEDS),
            unusable={i.uri for i in found.images if i.uri not in taken},
        )
        return NewSetForm(
            name=self.name.text().strip() or found.name,
            container_type=self.browser.kind,
            container_ids=self.browser.selected,
            label_channel=label,
            channels=rows,
            timepoints=Planes(listed=str(self.timepoint.value())),
            counts=counts,
            seed=str(seed),
            batch_size=BATCH_SIZE,
            projection=self.projection.currentData() if found.size_z > 1 else None,
            stratify_by=keys,
        )

    def make_set(self) -> None:
        if self._making or self.found is None:
            return
        try:
            config = self.form().to_config()
        except (ValueError, SelectionError) as exc:
            self.note.setText(str(exc).splitlines()[0])
            return
        self._set_making(True)
        self.note.setText("Making the training set. A full plate can take a minute.")
        conn, home = self.panel.conn, self.panel.home

        def made(ts: Any) -> None:
            self.browser.first_group = None  # stay in the group of the training set
            self.created.emit(ts)

        def failed(_: BaseException) -> None:
            self._set_making(False)
            self._show_words()

        self._run(
            lambda: TrainingSet.create(config, conn, home=home),
            made,
            "make the training set",
            failed,
        )

    def _set_making(self, on: bool) -> None:
        self._making = on
        for widget in (self.browser, self.channel, self.number, self.name, self.cancel):
            widget.setEnabled(not on)
        self.make.setEnabled(not on)

    @property
    def making(self) -> bool:
        return self._making


def share_out(number: int) -> dict[str, int]:
    """``number`` images divided over training, validation and test: two thirds, one
    sixth and one sixth, at least one each as far as they go."""
    held_out = max(1, round(number / 6))
    test = min(held_out, number - 1)
    validation = min(held_out, number - 1 - test)
    return {
        "training": number - test - validation,
        "validation": validation,
        "test": test,
    }
