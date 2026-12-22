"""People at the real window of the app, on the Docker OMERO: a plate of their own, mouse
and keys, stand-in models in real processes, and what must be true of a set afterwards.

Every image has the discs of :func:`outlines`, so whatever is saved can be compared."""

from __future__ import annotations

import sys
import time
import uuid
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import napari
import numpy as np
import psutil
from qtpy.QtCore import QObject, QPoint, Qt, QTimer
from qtpy.QtTest import QTest
from qtpy.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QLabel,
    QWidget,
)

from omero_annotate_ai.app.login import LoginDialog
from omero_annotate_ai.app.models import ModelWorkers, Scripts
from omero_annotate_ai.app.panel import Panel, dock
from omero_annotate_ai.bundle import pixel_digest
from omero_annotate_ai.omero.omero_functions import delete_training_set
from omero_annotate_ai.trainingset import OmeroWrites, TrainingSet, list_training_sets

SHAPE = (160, 240)
CENTRES = [(y, x) for y in (30, 80, 125) for x in (30, 90, 150, 210)]
KEY, LEFT = Qt.Key, Qt.MouseButton.LeftButton
LAB, ADA, BO = "oai-lab", "oai-ada", "oai-bo"
DRUGS = ("DMSO", "Nutlin", "Taxol")


def outlines(image: int) -> np.ndarray:
    """The objects of an image: 12 discs, a little different in each."""
    ys, xs = np.indices(SHAPE)
    labels = np.zeros(SHAPE, np.uint32)
    for i, (y, x) in enumerate(CENTRES, start=1):
        radius = 12 + (i + image) % 5
        labels[(ys - y - image % 13) ** 2 + (xs - x) ** 2 <= radius**2] = i
    return labels


def picture(image: int) -> np.ndarray:
    """Its pixels; the first one says which image it is."""
    noise = np.random.default_rng(image).integers(0, 40, SHAPE)
    pixels = (200 + 900 * (outlines(image) > 0) + noise).astype(np.uint16)
    pixels[0, 0] = image
    return pixels


# --- The models -----------------------------------------------------------------------

_BRIGHT = """
import numpy as np
from scipy import ndimage
images = {}
def objects(pixels):
    return ndimage.label(np.asarray(pixels) > 600)[0]
"""

MODELS = {
    # Outlines the discs that are clicked or have a box around them, and all but the
    # last one of a whole image.
    "microsam": Scripts(
        _BRIGHT
        + """
def embed(key, pixels):
    images[key] = objects(pixels)
def outline(key, points, labels, box, out):
    if key not in images:
        raise KeyError(f"No embedding for {key}")
    at = [((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)] if box else []
    at += [p for p, inside in zip(points, labels) if inside]
    out[:] = np.isin(images[key], [n for y, x in at if (n := images[key][int(y), int(x)])])
    for (y, x), inside in zip(points, labels):
        if not inside:
            out[images[key] == images[key][int(y), int(x)]] = 0
task.export(embed=embed, outline=outline, objects=objects)
""",
        {
            "embed": "embed(key, image.ndarray())",
            "outline": "outline(key, points, labels, box, out.ndarray())",
            "run": """
found = objects(image.ndarray())
found[found == found.max()] = 0
labels.ndarray()[:] = found
""",
        },
        "numpy, scipy.ndimage",
    ),
    # Finds nothing before it is trained; then every object but the topmost.
    "cellpose4": Scripts(
        _BRIGHT + "task.export(objects=objects)",
        {
            "run": """
found = objects(image.ndarray())
found[found == 1] = 0
labels.ndarray()[:] = found if own_model else 0
"""
        },
        "numpy, scipy.ndimage",
    ),
    **{
        model: Scripts(
            _BRIGHT + "task.export(objects=objects)",
            {"run": "labels.ndarray()[:] = objects(image.ndarray())"},
            "numpy, scipy.ndimage",
        )
        for model in ("cellpose3", "stardist")
    },
}


IDENTIFY = """
task.outputs.update(version="1", weights=__import__("sys").executable, dtype="float32")
"""


def stand_in_models() -> ModelWorkers:
    return ModelWorkers(lambda _: Path(sys.prefix), MODELS)


# --- The lab on OMERO -------------------------------------------------------------------


def people(root, password: str) -> None:
    """Ada and Bo, who log in with ``password``, in a group where both may change
    everything. OMERO cannot delete users, so they are made once and stay."""
    from omero.model import ExperimenterGroupI, ExperimenterI, PermissionsI
    from omero.rtypes import rbool, rstring

    admin = root.getAdminService()
    group = root.getObject("ExperimenterGroup", attributes={"name": LAB})
    if group is None:
        new = ExperimenterGroupI()
        new.name, new.ldap = rstring(LAB), rbool(False)
        new.details.permissions = PermissionsI("rwrw--")
        group_id = admin.createGroup(new)
    else:
        group_id = group.getId()
    group = ExperimenterGroupI(group_id, False)
    everybody = ExperimenterGroupI(admin.getSecurityRoles().userGroupId, False)
    for login, first in ((ADA, "Ada"), (BO, "Bo")):
        if root.getObject("Experimenter", attributes={"omeName": login}) is None:
            person = ExperimenterI()
            person.omeName, person.ldap = rstring(login), rbool(False)
            person.firstName, person.lastName = rstring(first), rstring("Example")
            admin.createExperimenterWithPassword(
                person, rstring(password), group, [everybody]
            )
        admin.changeUserPassword(login, rstring(password))


def make_plate(conn, rows: int, columns: int) -> tuple[str, int]:
    """A plate with an image per well and a drug per row; its name and ID."""
    from omero.gateway import MapAnnotationWrapper
    from omero.model import ImageI, PlateI, WellI, WellSampleI
    from omero.rtypes import rint, rstring

    name = f"oai-lab-{uuid.uuid4().hex[:8]}"
    update = conn.getUpdateService()
    plate = PlateI()
    plate.name = rstring(name)
    plate = update.saveAndReturnObject(plate, conn.SERVICE_OPTS)
    for i in range(rows * columns):
        planes = (picture(i), np.full(SHAPE, 100 + i, np.uint16))
        image = conn.createImageFromNumpySeq(
            iter(planes), f"{name}_{i:03}", sizeC=2, channelList=[0, 1]
        )
        for channel, label in zip(image.getChannels(), ("DAPI", "GFP"), strict=True):
            logical = channel.getLogicalChannel()
            logical.setName(label)
            logical.save()
        well, sample = WellI(), WellSampleI()
        well.plate = PlateI(plate.id.val, False)
        well.row, well.column = rint(i // columns), rint(i % columns)
        sample.image = ImageI(image.getId(), False)
        well.addWellSample(sample)
        well = update.saveAndReturnObject(well, conn.SERVICE_OPTS)
        drug = MapAnnotationWrapper(conn)
        drug.setValue([["Drug", DRUGS[i // columns % len(DRUGS)]]])
        drug.save()
        conn.getObject("Well", well.id.val).linkAnnotation(drug)
    return name, plate.id.val


def delete_plate(conn, plate_id: int) -> None:
    """The plate, its images and wells, and every set made of it."""
    from omero.cmd import Delete2

    for found in list_training_sets(conn, "plate", plate_id):
        delete_training_set(conn, found.table_id, dry_run=False, force_others=True)
    delete = Delete2(targetObjects={"Plate": [plate_id]})  # with images and drugs
    conn.c.submit(delete, loops=200, ms=500)


# --- Somebody at the window ---------------------------------------------------------------


class Pulse(QObject):
    """How long the window did not answer: a timer that should tick every 20 ms."""

    def __init__(self) -> None:
        super().__init__()
        self.gaps: list[tuple[float, str]] = []  # seconds, during what
        self.doing = ""
        self._last = time.monotonic()
        self._timer = QTimer(self)
        self._timer.setInterval(20)
        self._timer.timeout.connect(self._tick)
        self._timer.start()

    def _tick(self) -> None:
        now = time.monotonic()
        self.gaps.append((now - self._last, self.doing))
        self._last = now

    @property
    def longest(self) -> tuple[float, str]:
        return max(self.gaps, default=(0.0, ""))


class Person:
    """Somebody with a window of their own: clicks what is on screen, types, waits."""

    def __init__(self, home: Path, models: ModelWorkers | None = None) -> None:
        self.models = models or stand_in_models()
        self.viewer = napari.Viewer(show=False, show_welcome_screen=False)
        self.panel = Panel(self.viewer, home=home, models=self.models)
        dock(self.panel, self.viewer)
        self.window = self.viewer.window._qt_window
        self.pulse = Pulse()
        self.window.resize(1400, 900)
        self.window.show()
        QTest.qWaitForWindowExposed(self.window)
        self.panel.go_to("images")

    @property
    def step(self):
        return self.panel.step

    def close(self) -> None:
        if self.panel._closed:
            return
        self.pulse._timer.stop()
        self.window.close()
        self.until(lambda: self.panel._closed)

    def until(self, ready: Callable[[], object], seconds: float = 30) -> None:
        end = time.monotonic() + seconds
        while not ready():
            assert time.monotonic() < end, (
                f"Waited {seconds} s while {self.pulse.doing or 'starting'} on "
                f"{type(self.step).__name__}; the app says: "
                f"{self.panel.message.text.text()!r}\n{self.panel.message.details}\n"
                f"On screen: {self.words()}"
            )
            QTest.qWait(5)

    def words(self) -> list[str]:
        """What can be read in the panel."""
        labels = [w for w in self.panel.findChildren(QLabel) if w.isVisible()]
        return [w.text() for w in labels if w.text()]

    def press(self, button: QWidget) -> None:
        """Click a button, once it is there."""
        self.until(lambda: button.isVisible() and button.isEnabled())
        QTest.mouseClick(button, LEFT)

    def pick(self, view: QAbstractItemView, item) -> None:
        view.scrollToItem(item)
        at = view.visualItemRect(item).center()
        QTest.mouseClick(view.viewport(), LEFT, pos=at)

    def type(self, field: QWidget, text: str) -> None:
        field.setFocus()
        field.selectAll()
        QTest.keyClicks(field, text)

    def go_to(self, name: str) -> None:
        """Click on a step."""
        self.press(self.panel.buttons[name])
        self.until(lambda: self.panel.at == name)

    # --- the steps ---

    def log_in(self, server: str, user: str, password: str) -> None:
        self.pulse.doing = "logging in"
        self.press(self.panel.account)
        QTest.qWait(50)
        if (menu := QApplication.activePopupWidget()) is not None:  # used before
            (other,) = [a for a in menu.actions() if a.text().startswith("Log in as s")]
            QTest.mouseClick(menu, LEFT, pos=menu.actionGeometry(other).center())
        self.until(lambda: isinstance(QApplication.activeModalWidget(), LoginDialog))
        dialog = QApplication.activeModalWidget()
        self.type(dialog.host, server)
        self.type(dialog.user, user)
        self.type(dialog.password, password)
        self.press(dialog.button)
        self.until(lambda: self.panel.conn is not None and not dialog.isVisible())

    def row(self, name: str):
        """The training set ``name`` in the list."""
        found = self.step.list.findItems(name, Qt.MatchFlag.MatchExactly, 0)
        return found[0] if found else None

    def open_set(self, name: str) -> None:
        self.pulse.doing = f"opening {name}"
        self.until(lambda: self.row(name) is not None)
        self.pick(self.step.list, self.row(name))
        self.press(self.step.open_button)
        self.until(lambda: self.panel.ts is not None and self.panel.at != "images", 300)

    def make_set(self, plate: str, images: int) -> None:
        """A new training set of a plate, named after it; opens at step 2."""
        self.pulse.doing = "making the training set"
        self.press(self.step.new_button)
        form = self.step.form
        browser = form.browser
        self.until(lambda: browser.first_group is not None)
        browser.container_type.setCurrentText("plate")
        browser.container_type.activated.emit(browser.container_type.currentIndex())
        self.type(browser.search, plate)
        self.until(lambda: browser.list.count() == 1)
        self.pick(browser.list, browser.list.item(0))
        self.until(lambda: form.found is not None and form.make.isEnabled())
        self.until(lambda: self.viewer.layers)  # the first image is shown
        self.type(form.number, str(images))
        self.press(form.make)
        self.until(lambda: self.panel.at == "label", 300)

    # --- labelling ---

    @property
    def labels(self) -> np.ndarray:
        """The labels on screen."""
        return self.panel.viewer.labels.data

    @property
    def image(self) -> int | None:
        """Which image step 2 shows, as in :func:`outlines`."""
        image = self.step.image
        return None if image is None else int(image.pixels[0, 0])

    @property
    def canvas(self) -> QWidget:
        return self.viewer.window._qt_viewer.canvas.native

    def at(self, y: float, x: float) -> QPoint:
        """Where a pixel of the image is on napari's canvas."""
        scene = self.viewer.window._qt_viewer.canvas.view.scene
        px, py = scene.transform.map([x, y])[:2]
        return QPoint(round(px), round(py))

    def click(
        self, y: float, x: float, held: Any = Qt.KeyboardModifier.NoModifier
    ) -> None:
        QTest.mouseClick(self.canvas, LEFT, held, self.at(y, x))

    def draw(self, *points: tuple[float, float]) -> None:
        """Press at the first point, and move over the others."""
        first, *others = [self.at(*p) for p in points]
        QTest.mousePress(self.canvas, LEFT, pos=first)
        for point in others:
            QTest.mouseMove(self.canvas, point)
            QTest.qWait(20)
        QTest.mouseRelease(self.canvas, LEFT, pos=others[-1])

    def key(self, key, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        QTest.keyClick(self.canvas, key, modifiers)

    def label_all(self, but: int = 0) -> None:
        """Click every object of the image that has no label yet, ``but`` one."""
        for number, (y, x) in enumerate(CENTRES, start=1):
            y += self.image % 13
            if number != but and not self.labels[y, x]:
                self.click(y, x)
                self.until(lambda y=y, x=x: self.labels[y, x])

    def save(self) -> None:
        """*Save and next*, and again when it asks; until another image is there."""
        step, image = self.step, self.step.image
        self.press(step.save_button)
        if self.step is step and step.image is image:
            self.press(step.save_button)
        self.until(lambda: self.step is not step or step.image is not image)


# --- What must be true afterwards ---------------------------------------------------------


def same_objects(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether two label images hold the same objects, whatever their numbers."""
    pairs = np.unique(np.stack([a.ravel(), b.ravel()]), axis=1)
    return all(len(np.unique(side)) == pairs.shape[1] for side in pairs)


def problems(ts: TrainingSet, saved: dict[str, np.ndarray]) -> list[str]:
    """What is wrong with a set in which exactly ``saved`` (by annotation ID) should be:
    each once in the table, as label file, as ROI and in the history, with these
    outlines. Reads the table and OMERO anew."""
    conn, writes, wrong = ts.conn, OmeroWrites(), []
    outlined: list[tuple[str, str]] = []  # the outlines that were drawn or changed
    ts.refresh(sessions=True)
    events: dict[str, list[str]] = {}
    for event in ts.history.events:
        events.setdefault(event.annotation_id, []).append(event.action)
        if event.action in ("drawn", "changed"):
            outlined.append((event.annotation_id, event.mask))
    rows = writes.read_table(conn, ts.table_id).set_index("annotation_id")
    if rows.index.has_duplicates:
        wrong.append("the table has a unit twice")
    for row in ts.units():
        key = row.annotation_id
        stored = rows.loc[key]
        labels, rois = writes.find_tagged(conn, row.image_id, ts.upload_tag(key))
        if stored["claimed_by"]:
            wrong.append(f"{key}: still reserved for {stored['claimed_by']}")
        if key not in saved:
            if stored["processed"] or labels or rois or key in events:
                wrong.append(
                    f"{key}: not accepted, but {stored['processed']=} {labels=} "
                    f"{rois=} {events.get(key)}"
                )
            continue
        if not stored["processed"]:
            wrong.append(f"{key}: accepted, but open in the table")
        if labels != [stored["label_id"]] or rois != [stored["roi_id"]]:
            wrong.append(
                f"{key}: label files {labels} and ROIs {rois}, the table has "
                f"{stored['label_id']} and {stored['roi_id']}"
            )
        if events.get(key, []).count("drawn") != 1 or (
            outlined.count((key, pixel_digest(saved[key]))) != 1
        ):
            wrong.append(f"{key}: in the history as {events.get(key)}")
        if labels:
            pixels = ts.download_mask(row, labels[-1])
            if pixels is None or not np.array_equal(pixels, saved[key]):
                wrong.append(f"{key}: the label file is not what was accepted")
        if rois:
            roi = conn.getRoiService().findByRoi(rois[-1], None, conn.SERVICE_OPTS)
            shapes = roi.rois[0].copyShapes()
            if len(shapes) != len(np.unique(saved[key])) - 1:
                wrong.append(f"{key}: the ROI has {len(shapes)} shapes")
        here = ts.saved_mask(row)  # a colleague's correction is not in this folder
        if here is None or not np.array_equal(here, saved[key]):
            wrong.append(f"{key}: the app would show other outlines")
    return wrong


def left_over(homes: Iterable[Path]) -> list[str]:
    """Temporary files of sessions that ended."""
    return [
        str(path)
        for home in homes
        for path in home.rglob("*")
        if (path.parent.name == ".scratch" and path.name.startswith("s"))
        or path.name.endswith(".tmp")
    ]


def processes() -> list[str]:
    """Processes this one started that do not end, without Python's own for shared
    memory, which stays until this one does."""
    children = {
        p: p.as_dict(["cmdline"], ad_value=())["cmdline"]
        for p in psutil.Process().children(recursive=True)
    }
    others = [p for p, line in children.items() if "resource_tracker" not in str(line)]
    _, alive = psutil.wait_procs(others, timeout=10)
    return [" ".join(children[p])[:200] for p in alive]
