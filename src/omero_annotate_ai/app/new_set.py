# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*New set*: which images, how many of them, what to draw on, and a name.

One dialog that starts from choices that are right for most sets, so that picking the
images is enough. The form logic is in :mod:`omero_annotate_ai.forms`, the image
browser and the pickers under *More options* come from the napari plugin.
"""

from __future__ import annotations

import re
import secrets
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal, NamedTuple

from qtpy.QtCore import QSize, Qt, QTimer, Signal
from qtpy.QtGui import QColor, QIcon, QPixmap
from qtpy.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..errors import SelectionError
from ..forms import (
    WELL_CONTAINERS,
    ChannelRow,
    NewSetForm,
    Planes,
    channel_rows,
    default_counts,
    move_label,
    seed_number,
    well_condition_keys,
)
from ..napari_plugin._wizard import ContainerBrowser, PlanesPicker, WellFilterBox, combo
from ..omero._untyped import ezomero, omero_rtypes, omero_sys
from ..omero.omero_utils import (
    _channel_labels,
    get_container_info,
    plate_well_metadata,
)
from ..omero.simple_connection import ensure_connected
from ..planning import ImageInfo, SplitSpec, parse_indices
from ..sources.omero import OmeroImageSource
from ..sources.uri import omero_uri, parse_omero_uri
from ..sources.wells import match_well_filter
from ..trainingset import TrainingSet, _well_name
from . import theme, training
from .account import switch_group
from .flow import FlowLayout
from .pick import (
    SEEDS,
    WELL,
    Pick,
    PickView,
    condition_of,
    one_of_each,
    per_condition,
    pick_images,
    remarks,
)
from .sample import ON_TOP_COLORMAPS, SampleView, blend, to_qimage
from .window import MessageLine, sentence

if TYPE_CHECKING:
    from .window import MainWindow

BATCH_SIZE = 3
"""Images the app asks for at a time, so that colleagues find open images too."""
Projection = Literal["focus", "max", "min"]
PROJECTION_LABELS: tuple[tuple[Projection, str, str], ...] = (
    ("focus", "Sharpest slice", "The one slice of each stack with the most detail"),
    ("max", "Maximum", "The brightest value of the stack at every pixel"),
    ("min", "Minimum", "The darkest value of the stack at every pixel"),
)
PICTURE = QSize(128, 96)
"""Size of the picture on a projection's button."""
_TRANSMITTED = re.compile(
    r"bright|trans|phase|\b(bf|tl|dic|ph\d?)\b", re.IGNORECASE | re.ASCII
)
_NO_NAME = re.compile(r"(channel|ch|c)?[\s_:]*\d*", re.IGNORECASE)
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
    """What the dialog needs to know of the picked containers. Images can differ in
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


def starting_projection(channel: str, bright_background: bool | None) -> Projection:
    """``focus`` for transmitted light, whose maximum over a stack is a blur; ``max``
    for fluorescence. By the channel's name, or by the image if it has none."""
    if _TRANSMITTED.search(channel) or (
        bright_background and _NO_NAME.fullmatch(channel.strip())
    ):
        return "focus"
    return "max"


def _heading(text: str) -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "strong")
    return label


def _muted(text: str = "") -> QLabel:
    label = QLabel(text)
    label.setProperty("role", "muted")
    label.setWordWrap(True)
    return label


def _in_our_colours(widget: QWidget) -> QWidget:
    """The napari plugin's pickers grey out their notes; here the theme does."""
    for label in widget.findChildren(QLabel):
        if label.styleSheet() == "color: gray":
            label.setStyleSheet("")
            label.setProperty("role", "muted")
    return widget


def _row(*items: QWidget | str) -> QWidget:
    """Widgets and words on one line, from the left; on more where they do not fit."""
    box = QWidget()
    layout = FlowLayout(box)
    for item in items:
        layout.addWidget(QLabel(item) if isinstance(item, str) else item)
    return box


def _scrolling(widget: QWidget) -> QScrollArea:
    """``widget``, scrolled where the window is too small for it."""
    area = QScrollArea()
    area.setWidget(widget)
    area.setWidgetResizable(True)
    area.setFocusPolicy(Qt.FocusPolicy.NoFocus)
    return area


def _number(low: int, high: int, value: int = 0) -> QSpinBox:
    box = QSpinBox()
    box.setRange(low, high)
    box.setValue(value)
    box.setMinimumWidth(56)
    return box


class NewSetDialog(QDialog):
    """Makes a training set; ``created`` brings the ``TrainingSet``."""

    created = Signal(object)

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.window_ = window
        self.setWindowTitle("New set")
        self.setModal(True)
        self.found: Found | None = None
        self.rows: list[ChannelRow] = []
        self._label = 0
        self._making = False
        self._closed = False
        self._counts_changed = False
        self._projection_chosen = False
        self._is_stack = False
        self.pick: Pick | None = None
        self._sample_at = 0
        self._sample_uri = ""
        self._first_seed = secrets.randbelow(SEEDS)
        self._given_name = ""  # the name filled in here, replaced with the next pick

        columns = QHBoxLayout()
        columns.setContentsMargins(20, 20, 20, 16)
        columns.setSpacing(20)
        left = self._build_left()
        self.scroll = _scrolling(left)
        # As wide as what is in it asks for, also with more options, and the scroll bar.
        wide = max(w.minimumSizeHint().width() for w in (left, self.more_box))
        self.scroll.setFixedWidth(max(472, wide + 24))
        columns.addWidget(self.scroll)
        columns.addWidget(_scrolling(self._build_right()), 1)
        self.message = MessageLine()

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(columns, 1)
        layout.addWidget(self.message)
        layout.addWidget(self._build_bottom())
        room = window.screen().availableSize()
        self.resize(min(1160, room.width() - 40), min(740, room.height() - 60))

        self._show_found(None)
        self.browser.picked.connect(self._picked)
        self.browser.set_connection(window.conn)
        self.browser.search.setFocus()

    # --- building -------------------------------------------------------------------

    def _build_left(self) -> QWidget:
        self.browser = ContainerBrowser(
            lambda fn, done: self._run(fn, done, "read from OMERO"), wide=True
        )
        self.browser.list.setMinimumHeight(110)
        self.browser.list.setMaximumHeight(110)
        self.learn = _number(1, 100_000, 20)
        self.test = _number(0, 100_000, 10)
        self.aside = _muted()
        self.count = _muted()
        self.spread = combo()
        self.spread_too = combo()
        self.spread_row = _row(
            _row("Spread over", self.spread), _row("and", self.spread_too)
        )
        self.others = QPushButton("Pick others")
        self.others.setProperty("role", "link")
        self.others.setToolTip("Draw other images, spread in the same way")
        self.others.clicked.connect(self._pick_others)
        self.pick_view = PickView()
        self.learn.valueChanged.connect(self._count_edited)
        self.test.valueChanged.connect(self._count_edited)
        self.spread.currentIndexChanged.connect(lambda _: self._update())
        self.spread_too.currentIndexChanged.connect(lambda _: self._update())

        self.more = QPushButton("More options")
        self.more.setProperty("role", "link")
        self.more_box = self._build_more()
        self.more_box.hide()
        self.more.clicked.connect(self._toggle_more)

        left = QWidget()
        column = QVBoxLayout(left)
        column.setContentsMargins(0, 0, 12, 0)
        column.setSpacing(10)
        column.addWidget(_heading("Which images"))
        column.addWidget(_in_our_colours(self.browser))
        column.addSpacing(8)
        column.addWidget(_heading("How many to outline by hand"))
        column.addWidget(
            _row(_row(self.learn, "to learn from"), _row(self.test, "to set aside"))
        )
        column.addWidget(self.aside)
        column.addWidget(self.spread_row)
        words = QHBoxLayout()
        words.addWidget(self.count, 1)
        words.addWidget(self.others, alignment=Qt.AlignmentFlag.AlignTop)
        column.addLayout(words)
        column.addWidget(self.pick_view)
        column.addWidget(self.more, alignment=Qt.AlignmentFlag.AlignLeft)
        column.addWidget(self.more_box)
        column.addStretch(1)
        return left

    def _build_right(self) -> QWidget:
        self.draw_on = combo()
        self.draw_on.setMinimumContentsLength(16)
        self.draw_on.currentIndexChanged.connect(self._draw_on_changed)
        self.on_top = QWidget()
        self.on_top_row = FlowLayout(self.on_top)
        self.on_top_label = QLabel("Show on top")
        self.sample = SampleView(self._run_sample)
        self.sample.ready.connect(self._sample_ready)
        self.another = QPushButton("Another image")
        self.another.setProperty("role", "link")
        self.another.setToolTip(
            "Goes through the picked images, a different condition each time"
        )
        self.another.clicked.connect(self._next_sample)
        self.projection: dict[Projection, QToolButton] = {}
        self._projections = QButtonGroup(self)
        self._projections.setExclusive(True)
        pictures = FlowLayout(spacing=4)
        for how, label, tip in PROJECTION_LABELS:
            button = QToolButton()
            button.setText(label)
            button.setToolTip(tip)
            button.setCheckable(True)
            button.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextUnderIcon)
            button.setIconSize(PICTURE)
            button.clicked.connect(lambda _=False, h=how: self._choose_projection(h))
            self._projections.addButton(button)
            self.projection[how] = button
            pictures.addWidget(button)
        self.projection_box = QWidget()
        box = QVBoxLayout(self.projection_box)
        box.setContentsMargins(0, 0, 0, 0)
        box.setSpacing(6)
        self.projection_label = QLabel()
        box.addWidget(self.projection_label)
        box.addLayout(pictures)

        right = QWidget()
        column = QVBoxLayout(right)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(10)
        column.addWidget(_heading("What you draw on"))
        self.channel_row = _row("Channel", self.draw_on)
        column.addWidget(self.channel_row)
        self.channel_note = _muted()
        column.addWidget(self.channel_note)
        tops = QHBoxLayout()
        tops.setSpacing(12)
        tops.addWidget(self.on_top_label, alignment=Qt.AlignmentFlag.AlignTop)
        tops.addWidget(self.on_top, 1)
        column.addLayout(tops)
        column.addWidget(self.sample, 1)
        self.sample.add_beside_caption(self.another)
        column.addWidget(self.projection_box)
        return right

    def _build_bottom(self) -> QWidget:
        self.name = QLineEdit()
        self.name.setPlaceholderText("Name of the set")
        self.name.setMinimumWidth(320)
        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.reject)
        self.make = QPushButton("Make the set")
        self.make.setProperty("primary", "true")
        self.make.setDefault(True)
        self.make.clicked.connect(self.make_set)
        bottom = QFrame()
        bottom.setProperty("role", "bar-bottom")
        bar = QHBoxLayout(bottom)
        bar.setContentsMargins(24, 10, 24, 10)
        bar.setSpacing(10)
        bar.addWidget(_heading("Name"))
        bar.addWidget(self.name)
        bar.addStretch(1)
        bar.addWidget(self.cancel)
        bar.addWidget(self.make)
        return bottom

    def _build_more(self) -> QWidget:
        self.criteria = QPlainTextEdit()
        self.criteria.setPlaceholderText(
            "For example: every organoid larger than 50 µm, also when it touches the "
            "edge. No debris."
        )
        self.criteria.setTabChangesFocus(True)
        self.criteria.setFixedHeight(76)
        self.learn_from = QWidget()
        self.learn_from_row = FlowLayout(self.learn_from)
        self.timepoints = PlanesPicker()
        self.timepoints.setToolTip("The first timepoint is 0")
        self.timepoints.mode.currentIndexChanged.connect(
            lambda _: self._images_changed()
        )
        self.timepoints.listed.textChanged.connect(lambda _: self._images_changed())
        self.timepoints.n.valueChanged.connect(lambda _: self._images_changed())
        self.wells = WellFilterBox()
        self.wells.changed.connect(self._images_changed)
        self.patches = QCheckBox("Outline square parts instead of whole images")
        self.patch_size = _number(32, 8192, 512)
        self.patch_size.setSuffix(" pixels")
        self.per_image = _number(1, 1000, 1)
        self.patch_row = _row(self.per_image, "per image, each side", self.patch_size)
        self.patches.toggled.connect(self.patch_row.setVisible)
        self.patches.toggled.connect(lambda _: self._update())
        self.per_image.valueChanged.connect(lambda _: self._update())
        self.patch_row.hide()
        self.storage = combo()
        self.storage.addItem("OMERO, so that colleagues can join in", "omero")
        self.storage.addItem("Only this computer", "local")
        self.seed = QLineEdit()
        self.seed.textChanged.connect(lambda _: self._update())
        seeded = QWidget()
        lines = QVBoxLayout(seeded)
        lines.setContentsMargins(0, 0, 0, 0)
        lines.setSpacing(4)
        lines.addWidget(_muted("The same number picks the same images again."))
        lines.addWidget(self.seed)

        box = QWidget()
        column = QVBoxLayout(box)
        column.setContentsMargins(0, 0, 0, 0)
        column.setSpacing(6)
        self._more_rows: dict[str, tuple[QLabel, QWidget]] = {}
        for key, title, widget in (
            ("criteria", "What counts as an object", self.criteria),
            ("learn_from", "Channels the model learns from", self.learn_from),
            ("timepoints", "Timepoints", self.timepoints),
            ("wells", "Which wells", self.wells),
            ("patches", "Parts of images", self.patches),
            ("storage", "Keep the set on", self.storage),
            ("seed", "Seed, the number the random pick starts from", seeded),
        ):
            label = QLabel(title)
            column.addWidget(label)
            column.addWidget(widget)
            if key == "patches":
                column.addWidget(self.patch_row)
            column.addSpacing(6)
            self._more_rows[key] = (label, widget)
        return box

    def _toggle_more(self) -> None:
        on = self.more_box.isHidden()
        self.more.setText("Fewer options" if on else "More options")
        self.more_box.setVisible(on)
        if on:  # once the layout has made room for it
            QTimer.singleShot(50, self._scroll_to_more)  # not called once deleted

    def _scroll_to_more(self) -> None:
        bar = self.scroll.verticalScrollBar()
        if bar is not None:
            bar.setValue(self.more.y() - 8)

    def _show_option(self, key: str, visible: bool) -> None:
        for widget in self._more_rows[key]:
            widget.setVisible(visible)

    # --- background work --------------------------------------------------------------

    def _run(
        self,
        fn: Callable[[], Any],
        done: Callable[[Any], None],
        doing: str,
        failed: Callable[[BaseException], None] | None = None,
    ) -> None:
        """``fn`` on the IO worker, on a connection that is restored first if it was
        lost; errors go to this dialog's message line (the window's is behind the
        dialog). Nothing arrives after closing."""
        conn = self.window_.conn

        def run() -> Any:
            ensure_connected(conn)
            return fn()

        def on_done(value: Any) -> None:
            if not self._closed:
                done(value)

        def on_error(exc: BaseException) -> None:
            if not self._closed:
                self.message.show_text(*sentence(exc, doing))
                if failed is not None:
                    failed(exc)

        self.window_.io.run(run, on_done, on_error)

    def _run_sample(
        self,
        fn: Callable[[], Any],
        done: Callable[[Any], None],
        failed: Callable[[BaseException], None],
    ) -> None:
        self._run(fn, done, "read the sample image", failed)

    # --- the picked containers ----------------------------------------------------------

    def _picked(self) -> None:
        picked, kind, conn = self.browser.selected, self.browser.kind, self.window_.conn
        self.message.clear()
        self._show_found(None)
        if not picked:
            return
        self.count.setText("Reading the images")

        def show(found: Found) -> None:
            if (self.browser.selected, self.browser.kind) == (picked, kind):
                self._show_found(found)

        def failed(_: BaseException) -> None:
            self._update()

        self._run(
            lambda: read_containers(conn, kind, picked), show, "read the images", failed
        )

    def _show_found(self, found: Found | None) -> None:
        """Fill the form for newly picked images (None: nothing picked yet)."""
        self.found = None  # the fields below change one by one: not a choice yet
        self._counts_changed = self._projection_chosen = False
        wells = found.wells if found is not None else {}
        self.wells.load(wells, found.mihcsme if found is not None else set())
        self._show_option("wells", bool(wells))
        self._show_option("timepoints", found is not None and found.size_t > 1)
        self._fill_spread(found)
        self._fill_channels(found.channels if found is not None else [])
        self.channel_note.setVisible(found is not None and found.channels_vary)
        self.found = found
        if found is None:
            self.sample.clear("Pick images to see one of them here.")
            self.another.hide()
            self._set_stack(1)
            self._update()
            return
        if self.name.text() in ("", self._given_name):
            self._given_name = found.name
            self.name.setText(found.name)
        self._images_changed()
        self._set_stack(found.size_z)
        self._suggest_projection()
        self._sample_at = -1
        self._next_sample()

    def _fill_spread(self, found: Found | None) -> None:
        for box in (self.spread, self.spread_too):
            box.blockSignals(True)
            box.clear()
        keys = spread_keys(found.wells, found.mihcsme) if found is not None else []
        for key in keys:
            self.spread.addItem(key, [key])
        self.spread.addItem("the wells", [WELL])
        self.spread.addItem("nothing", [])
        if not keys:  # over the wells, every well would be learned from and tested on
            self.spread.setCurrentIndex(1)
        self.spread_too.addItem("nothing else", [])
        for key in keys:
            self.spread_too.addItem(key, [key])
        for box in (self.spread, self.spread_too):
            box.blockSignals(False)
        self.spread_row.setVisible(found is not None and bool(found.wells))

    def stratify_by(self) -> list[str]:
        """The well keys chosen to spread over."""
        if self.found is None or not self.found.wells:
            return []
        first, second = self.spread.currentData(), self.spread_too.currentData()
        return list(dict.fromkeys([*first, *second]))

    def _candidates(self) -> list[ImageInfo]:
        """All images, or those of the wells the filter keeps."""
        if self.found is None:
            return []
        filters = self.wells.filters() if self.found.wells else None
        if not filters:
            return self.found.images
        keep = self.wells.filter_mode == "include"
        return [
            image
            for image in self.found.images
            if match_well_filter(dict(image.well_metadata), filters) == keep
        ]

    def _left_out(self) -> dict[str, str]:
        """What images lack that the set needs, by URI: ``TrainingSet`` leaves out
        those without a channel it reads or without any of its timepoints."""
        if self.found is None:
            return {}
        highest = max([self._label, *(r.index for r in self.rows if r.train or r.show)])
        planes = self._planes()
        first = self._listed(planes)[0] if planes.mode == "specific" else 0
        lacking: dict[str, str] = {}
        for image in self._candidates():
            size = self.found.size(image)
            if size.c <= highest:
                lacking[image.uri] = f"channel {self.rows[highest].name}"
            elif size.t <= first:
                lacking[image.uri] = f"timepoint {planes.listed.strip()}"
        return lacking

    def images(self) -> list[ImageInfo]:
        """The images to pick from."""
        left_out = self._left_out()
        return [image for image in self._candidates() if image.uri not in left_out]

    @staticmethod
    def _listed(planes: Planes) -> list[int]:
        try:
            return parse_indices(planes.listed, "Timepoints")
        except ValueError:  # still being typed; named when the set is made
            return [0]

    def _planes(self) -> Planes:
        """The timepoints asked for; the first one where the field is hidden."""
        many = self.found is not None and self.found.size_t > 1
        return self.timepoints.planes() if many else Planes()

    def _images_changed(self) -> None:
        """Other images can be picked: the counts follow until they were edited."""
        if self.found is not None and not self._counts_changed:
            counts = default_counts(len(self.images()))
            for box, value in (
                (self.learn, counts["training"]),
                (self.test, counts["validation"] + counts["test"]),
            ):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        self._update()
        if self._sample_uri in self._left_out():
            self._open_sample()

    def _count_edited(self) -> None:
        self._counts_changed = True
        self._update()

    # --- channels, projection and sample ----------------------------------------------

    def _fill_channels(self, names: list[str]) -> None:
        self.rows = channel_rows(names)
        self._label = 0
        self.draw_on.blockSignals(True)
        self.draw_on.clear()
        for name in names:
            self.draw_on.addItem(name)
        self.draw_on.blockSignals(False)
        self.channel_row.setVisible(bool(names))
        self._sync_channels()

    def _draw_on_changed(self, index: int) -> None:
        if index < 0 or index == self._label:
            return
        move_label(self.rows, self._label, index)
        self._label = index
        self._sync_channels()
        self._suggest_projection()
        self._show_projections()
        self._images_changed()

    def _sync_channels(self) -> None:
        """The check boxes and the sample for the channel that is drawn on."""
        others = [r for r in self.rows if r.index != self._label]
        for i, row in enumerate(others):
            row.colormap = ON_TOP_COLORMAPS[i % len(ON_TOP_COLORMAPS)]
        for line, rows, wanted in (
            (self.on_top_row, others, "show"),
            (self.learn_from_row, self.rows, "train"),
        ):
            while (item := line.takeAt(0)) is not None:
                if (widget := item.widget()) is not None:
                    widget.hide()
                    widget.deleteLater()
            for row in rows:
                box = QCheckBox(
                    f"{row.name} ({row.colormap})" if wanted == "show" else row.name
                )
                box.setChecked(getattr(row, wanted))
                box.toggled.connect(
                    lambda on, r=row, w=wanted: self._channel_toggled(r, w, on)
                )
                line.addWidget(box)
        self.on_top.setVisible(bool(others))
        self.on_top_label.setVisible(bool(others))
        self._show_option("learn_from", bool(others))
        if self.rows:
            self.channel_note.setText(
                "Some images name their channels differently or in another order. The "
                f"set reads channel {self._label + 1} of every image, which is "
                f"{self.rows[self._label].name} here."
            )
        self._show_channels()

    def _channel_toggled(self, row: ChannelRow, what: str, on: bool) -> None:
        setattr(row, what, on)
        if what == "show":
            self._show_channels()
        self._images_changed()

    def _show_channels(self) -> None:
        self.sample.set_channels(
            self._label, [(r.index, r.colormap) for r in self.rows if r.show]
        )

    def _set_stack(self, size_z: int) -> None:
        self._is_stack = size_z > 1
        self.projection_box.setVisible(self._is_stack)
        sizes = {s.z for s in self.found.sizes.values()} if self.found else set()
        self.projection_label.setText(
            f"Stacks of up to {size_z} slices become one image to draw on"
            if len(sizes) > 1
            else f"A stack of {size_z} slices becomes one image to draw on"
        )

    def _choose_projection(self, how: str) -> None:
        self._projection_chosen = True
        self.sample.set_projection(how)

    def _suggest_projection(self) -> None:
        """Until the user chose one, the projection follows the channel."""
        if self._projection_chosen or not self.rows:
            return
        stack = self.sample.stack(self._label)
        how = starting_projection(
            self.rows[self._label].name,
            None if stack is None else stack.bright_background,
        )
        self.projection[how].setChecked(True)
        self.sample.set_projection(how)

    def chosen_projection(self) -> Projection | None:
        if not self._is_stack:
            return None
        return next(how for how, b in self.projection.items() if b.isChecked())

    def _next_sample(self) -> None:
        self._sample_at += 1
        self._open_sample()

    def _open_sample(self) -> None:
        """Show an image that will be outlined (or any, as long as none are picked)."""
        keys = [key for key in self.stratify_by() if key != WELL]
        images = self.images()
        if self.pick is not None:
            images = one_of_each(images, self.pick, keys)
        if (found := self.found) is not None:  # stacks show what a projection does
            images = sorted(images, key=lambda i: found.size(i).z == 1)
        self.another.setVisible(len(images) > 1)
        if not images:
            return
        image = images[self._sample_at % len(images)]
        image_id = parse_omero_uri(image.uri)
        if image_id is None:
            return
        self._sample_uri = image.uri
        place = f"Well {image.well}" if image.well else ""  # else the image's name
        label = ", ".join(filter(None, (place, condition_of(image, keys))))
        self.sample.open(OmeroImageSource(self.window_.conn), image_id, label)
        self._show_projections()

    def _sample_ready(self, channel: int) -> None:
        if channel != self._label:
            return
        self._suggest_projection()
        self._show_projections()

    def _show_projections(self) -> None:
        """The same detail of the sample on every projection's button."""
        stack = self.sample.stack(self._label)
        for how, button in self.projection.items():
            picture = QPixmap(PICTURE)
            picture.fill(QColor(theme.STAGE))
            # An image with one slice is the same in every projection.
            if stack is not None:
                plane = stack.planes.get(how, stack.planes.get(""))
                assert plane is not None
                x, y, width, height = stack.detail
                part = plane[y : y + height, x : x + width]
                picture = QPixmap.fromImage(to_qimage(blend(part, []))).scaled(
                    PICTURE,
                    Qt.AspectRatioMode.KeepAspectRatioByExpanding,
                    Qt.TransformationMode.SmoothTransformation,
                )
            button.setIcon(QIcon(picture))

    # --- the counts in words --------------------------------------------------------------

    def _update(self) -> None:
        """Pick the images, say what the choices come down to, and whether a set can
        be made."""
        self.pick = None
        self.make.setEnabled(self.found is not None and not self._making)
        images, refusal = self.images(), self._refusal()
        if self.found is not None and not refusal:
            self._pick()
        on_plate = self.found is not None and bool(self.found.wells)
        some = self.pick is not None and len(self.pick.plan.assignment) < len(images)
        self.others.setVisible(some)
        self.pick_view.setVisible(self.pick is not None and on_plate)
        counts = self._counts()
        self.aside.setText(
            training.set_aside(counts["validation"], counts["test"])
            if self.test.value()
            else "Without images set aside, nobody can tell how good a model is."
        )
        if self.found is None or refusal:
            self.count.setText(refusal)
            return
        available, wanted = len(images), self.learn.value() + self.test.value()
        if wanted < available:
            text = f"{wanted} of {available} images, picked at random"
        elif available == 1:
            text = "The only image"
        else:
            text = f"All {available} images, divided at random"
        if keys := ["the wells" if k == WELL else k for k in self.stratify_by()]:
            text += f" and spread over {' and '.join(keys)}"
        text += "."
        for lacking, n in Counter(self._left_out().values()).items():
            noun, verb = ("image", "is") if n == 1 else ("images", "are")
            text += f" {n} {noun} without {lacking} {verb} left out."
        if self.pick is not None:
            text += self._pieces_in_words(images, self.pick)
        if self.pick is not None:
            keys = self.stratify_by()
            conditions = per_condition(images, self.pick, keys)
            self.pick_view.show_pick(images, self.pick, keys, conditions)
            text = " ".join([text, *remarks(images, self.pick, conditions, keys)])
        self.count.setText(text)

    def _refusal(self) -> str:
        """Why no set can be made of these images; empty when one can."""
        if self.found is None:
            return ""
        images, left_out = self.images(), self._left_out()
        if left_out and not images:
            lacking = next(iter(left_out.values()))
            last = self.found.size_t - 1
            timepoints = f" The first is 0, the last {last}."
            return f"None of these images has {lacking}." + (
                timepoints if lacking.startswith("timepoint") else ""
            )
        for key in self.stratify_by() if images else []:
            if key != WELL and not any(key in i.well_metadata for i in images):
                return (
                    f"None of these wells has a value for {key}: spread over "
                    "something else."
                )
        if self.learn.value() + self.test.value() > len(images):
            return self._too_many(len(images))
        return ""

    def _pick(self) -> None:
        """Draw the images, exactly as the set will."""
        try:
            typed = seed_number(self.seed.text())
        except ValueError:
            return  # named when the set is made
        counts = self._counts()
        spec = SplitSpec(
            stratify_by=tuple(self.stratify_by()),
            train_n=counts["training"],
            validate_n=counts["validation"],
            test_n=counts["test"],
        )
        images, left_out = self._candidates(), self._left_out()
        self.pick = (
            pick_images(images, spec, self._first_seed, unusable=left_out)
            if typed is None
            else pick_images(images, spec, typed, draws=1, unusable=left_out)
        )
        self.seed.setPlaceholderText(f"{self.pick.seed}, picked for you")

    def _pick_others(self) -> None:
        self._first_seed = secrets.randbelow(SEEDS)
        self.seed.clear()
        self._update()

    def _counts(self) -> dict[str, int]:
        held_out = self.test.value()
        return {
            "training": self.learn.value(),
            "validation": held_out // 2,
            "test": held_out - held_out // 2,
        }

    def _too_many(self, available: int) -> str:
        if not available:
            return "There are no images here."
        noun = "image" if available == 1 else "images"
        return (
            f"There are only {available} {noun}: "
            "lower the number to learn from or to set aside."
        )

    def _pieces_in_words(self, images: list[ImageInfo], pick: Pick) -> str:
        """The timepoints and parts to outline, where that is more than the images."""
        planes = self._planes()
        listed = self._listed(planes)
        pieces: list[int] = []
        for image in images:
            if self.found is None or image.uri not in pick.plan.assignment:
                continue
            size_t = self.found.size(image).t
            times = {
                "all": size_t,
                "random": min(planes.n, size_t),
                "specific": sum(t < size_t for t in listed),
            }[planes.mode]
            parts = self.per_image.value() if self.patches.isChecked() else 1
            pieces.append(times * parts)
        if max(pieces) == 1:
            return ""
        if min(pieces) == max(pieces):
            return f" {pieces[0]} parts of each, {sum(pieces)} in all."
        return f" {sum(pieces)} parts in all: some images have fewer timepoints."

    # --- making the set --------------------------------------------------------------------

    def form(self) -> NewSetForm:
        """The dialog's fields.

        Raises:
            ValueError: A field is empty or does not fit (named in the message).
        """
        if self.found is None:
            raise ValueError("Pick the images first.")
        if not self.name.text().strip():
            raise ValueError("Give the set a name.")
        if refusal := self._refusal():
            raise ValueError(refusal)
        on_plate = bool(self.found.wells)
        return NewSetForm(
            name=self.name.text(),
            container_type=self.browser.kind,
            container_ids=self.browser.selected,
            label_channel=self._label,
            channels=self.rows,
            timepoints=self._planes(),
            patch_size=self.patch_size.value() if self.patches.isChecked() else None,
            patches_per_image=self.per_image.value(),
            counts=self._counts(),
            seed=self.seed.text() or (str(self.pick.seed) if self.pick else ""),
            storage=self.storage.currentData(),
            batch_size=BATCH_SIZE,
            well_filters=self.wells.filters() if on_plate else None,
            well_filter_mode=self.wells.filter_mode,
            projection=self.chosen_projection(),
            stratify_by=self.stratify_by(),
            criteria=self.criteria.toPlainText(),
        )

    def make_set(self) -> None:
        if self._making:
            return
        try:
            config = self.form().to_config()
        except ValueError as exc:  # a field: said here, nothing is made
            self.message.show_text(str(exc).splitlines()[0])
            return
        self.sample.clear("")  # leaves the IO worker to the new set
        self._set_making(True)
        self.message.show_text(
            "Making the set. A full plate can take a minute."
            if config.omero.container_type in WELL_CONTAINERS
            else ""
        )
        conn, home = self.window_.conn, self.window_.home

        def made(ts: TrainingSet) -> None:
            self._set_making(False)
            self.accept()
            self.created.emit(ts)

        def failed(_: BaseException) -> None:
            self._set_making(False)
            self._open_sample()

        self._run(
            lambda: TrainingSet.create(config, conn, home=home),
            made,
            "make the set",
            failed,
        )

    def _set_making(self, on: bool) -> None:
        self._making = on
        self.cancel.setEnabled(not on)
        self.scroll.setEnabled(not on)
        self.name.setEnabled(not on)
        self.make.setText("Making the set" if on else "Make the set")
        self._update()

    # --- keys and closing ---------------------------------------------------------------

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        """Enter makes the set from the name field only, not while searching."""
        enter = event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter)
        focus = self.focusWidget()
        if enter and focus is not self.name and not isinstance(focus, QPushButton):
            return
        super().keyPressEvent(event)

    def done(self, result: int) -> None:
        """Close, unless the set is being made: OMERO would keep half of it."""
        if self._making:
            return
        self._closed = True
        self.sample.clear()
        group, conn = self.browser.first_group, self.window_.conn
        cancelled = result != QDialog.DialogCode.Accepted
        if cancelled and group is not None and not self.window_._closing:
            # Looking around in another group moved the whole connection there.
            self.window_.run_io(
                lambda: (
                    conn.getEventContext().groupId != group
                    and switch_group(conn, group)
                ),
                lambda _: None,
                "go back to your OMERO group",
            )
        super().done(result)
