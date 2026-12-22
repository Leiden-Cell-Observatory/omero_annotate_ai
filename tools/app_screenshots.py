# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOptionalMemberAccess=false
"""The pictures in ``docs/app.md``: one person goes through the whole app, in its
real window, with made-up images on the test OMERO and stand-ins for the models.

    pixi run start-omero
    xvfb-run -a -s "-screen 0 1500x1000x24" env QT_QPA_PLATFORM=xcb \\
        pixi run -e dev python tools/app_screenshots.py

Writes ``app_<step>.webp`` to ``docs/images`` (or ``--out DIR``). What it makes on OMERO
is deleted at the end.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections.abc import Generator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO = Path(__file__).parents[1]
sys.path.insert(0, str(REPO))  # for the tests' Person
_made = tempfile.TemporaryDirectory(prefix="oai-shots-")
FOLDER = Path(_made.name)
# Nothing is read from or written to the home folder of who runs this. Before the import:
# napari then puts its icons there.
os.environ["HOME"] = os.environ["USERPROFILE"] = _made.name
os.environ["OMERO_ANNOTATE_AI_HOME"] = str(FOLDER / "sets")

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QFileDialog  # noqa: E402

from omero_annotate_ai.app import envs, models, new_set, run_job, training  # noqa: E402
from omero_annotate_ai.app.background import Awake  # noqa: E402
from tests import app_lab  # noqa: E402
from tests.conftest import _connect  # noqa: E402
from tests.test_app_whole_job import TRAINER  # noqa: E402

SERVER = {
    "host": "localhost",
    "port": 6064,
    "user": "root",
    "password": "omero",
    "secure": True,
}
SHAPE = (640, 640)
"""One part for micro-SAM, which reads larger images in parts."""
ROWS, COLUMNS, CHOSEN = 3, 12, 18
EMPTY = 16
"""A well without cells: what to look at after a run."""
CLICKED = 14
PLATE = "Drug screen, nuclei"

FIRST_ROUND = 'log("0, train_loss=0.5, test_loss=0.4, LR=0.000000, time 3.10s")'
ROUNDS = """import time
        for i in range(0, 46, 5):
            log("%d, train_loss=%.3f, test_loss=%.3f, LR=0.000001, time %.2fs",
                i, 0.1 + 0.8 * 0.93**i, 0.25 + 0.6 * 0.94**i, 8 + 9.5 * i)
        time.sleep(4)"""

# The model processes read the true objects of an image from a file. Cellpose misses
# every ninth of them, before training every third, and finds a few too many.
OBJECTS = """
import numpy as np
images = {{}}
def objects(pixels):
    return np.load(f"{folder}/{{int(np.asarray(pixels)[0, 0])}}.npy")
"""
CELLPOSE = """
import numpy as np
from scipy import ndimage
pixels = image.ndarray()
found = objects(pixels)
found[found % (9 if own_model else 3) == 1] = 0
if pixels[0, 0] % 3 == 0:
    far = ndimage.distance_transform_edt(found == 0)
    y, x = np.unravel_index(far.argmax(), far.shape)
    ys, xs = np.indices(found.shape)
    found[(ys - y) ** 2 + (xs - x) ** 2 < 150] = found.max() + 1
labels.ndarray()[:] = found
"""


@cache
def field(image: int) -> tuple[np.ndarray, np.ndarray]:
    """A made-up image of nuclei, uneven and sometimes touching, and its objects."""
    rng = np.random.default_rng(image)
    height, width = SHAPE
    number, size = ((44, 27), (24, 36), (56, 20))[image // COLUMNS]  # by drug
    number = 0 if image == EMPTY else number + int(rng.integers(-5, 6))
    ramp = np.arange(width, dtype=np.float32) / width * rng.uniform(1, 3)
    pixels = np.tile(300 + 120 * np.sin(ramp + rng.uniform(0, 6)), (height, 1))
    objects = np.zeros(SHAPE, np.uint32)
    for _ in range(number * 6):
        if objects.max() == number:
            break
        y, x = rng.uniform(0, height), rng.uniform(0, width)
        r = size * rng.uniform(0.7, 1.3)
        near = tuple(
            slice(max(0, int(c - 2 * r)), min(end, int(c + 2 * r)))
            for c, end in ((y, height), (x, width))
        )
        ys, xs = np.mgrid[near]
        angle = np.arctan2(ys - y, xs - x)
        wobble = 1 + sum(
            rng.uniform(0, 0.16 / k) * np.cos(k * angle + rng.uniform(0, 6))
            for k in range(2, 6)
        )
        far = np.hypot(ys - y, (xs - x) * rng.uniform(0.75, 1.25)) / (r * wobble)
        inside = (far < 1) & (objects[near] == 0)
        if inside.sum() < 0.8 * np.pi * r * r:
            continue
        objects[near][inside] = objects.max() + 1
        body = rng.uniform(900, 2600) * np.clip(1.15 - far**2, 0, 1) ** 0.6
        body[np.hypot(ys - y - r * 0.15, xs - x + r * 0.1) < r * 0.38] *= 1.35
        pixels[near][inside] = np.maximum(pixels[near], body)[inside]
    pixels = np.clip(pixels + rng.normal(0, 90, SHAPE), 0, 65535).astype(np.uint16)
    pixels[0, 0] = image  # says which image it is, as in app_lab
    return pixels, objects


@contextmanager
def plate() -> Generator[None]:
    """The images as a plate of the tests' Ada; deleted at the end."""
    root = _connect(SERVER)
    app_lab.people(root, SERVER["password"])
    root.close()
    conn = _connect({**SERVER, "user": app_lab.ADA})
    _, plate_id = app_lab.make_plate(conn, ROWS, COLUMNS)
    try:
        made = conn.getObject("Plate", plate_id)
        made.setName(PLATE)
        made.save()
        yield
    finally:
        app_lab.delete_plate(conn, plate_id)
        conn.close()


def stand_ins() -> ExitStack:
    """The app with every model installed and a graphics card, all of it pretended."""
    for image in range(ROWS * COLUMNS):
        np.save(FOLDER / f"{image}.npy", field(image)[1])
    load = OBJECTS.format(folder=FOLDER)
    scripts = {
        model: replace(made, load=made.load.replace(app_lab._BRIGHT, load))
        for model, made in app_lab.MODELS.items()
    }
    for model, before in (("cellpose4", 3), ("cellpose3", 2)):
        run = CELLPOSE.replace("else 3", f"else {before}")
        scripts[model] = replace(scripts[model], calls={"run": run})
    (FOLDER / "trainer.py").write_text(TRAINER.replace(FIRST_ROUND, ROUNDS))
    real = training.arguments
    stack = ExitStack()
    for target, name, value in (
        (app_lab, "SHAPE", SHAPE),
        (app_lab, "picture", lambda image: field(image)[0]),
        (app_lab, "MODELS", scripts),
        (models, "IDENTIFY", dict.fromkeys(scripts, app_lab.IDENTIFY)),
        (envs, "has_nvidia", lambda: True),
        (envs, "processor_only", lambda model: False),
        (envs, "prefix", lambda model: Path(sys.prefix)),
        (Awake, "command", lambda self: ["true"]),
        (run_job, "QUIET", 0.0),
        (training, "arguments", lambda *a: [str(FOLDER / "trainer.py"), *real(*a)]),
        (new_set.secrets, "randbelow", lambda _: 3),  # the same images each time
        (QFileDialog, "getExistingDirectory", lambda *a: str(FOLDER / "measure")),
    ):
        stack.enter_context(patch.object(target, name, value))
    return stack


def take(person: app_lab.Person, out: Path, name: str, of: Any = None) -> None:
    """Save what is on screen, once it is drawn; ``of``: only this part of it."""
    person.panel.account.setText("ada @ omero.example.org, Cell lab")
    QTest.qWait(500)
    picture = (of or person.window).grab()
    path = out / f"app_{name}.webp"
    picture.save(str(path.with_suffix(".png")))
    Image.open(path.with_suffix(".png")).convert("RGB").save(path, quality=88)
    path.with_suffix(".png").unlink()
    print(path)


def go_through(person: app_lab.Person, out: Path) -> None:
    person.log_in(f"localhost:{SERVER['port']}", app_lab.ADA, SERVER["password"])

    # 1 Images: the form, filled in.
    person.press(person.step.new_button)
    form = person.step.form
    browser: Any = form.browser
    person.until(lambda: browser.first_group is not None)
    browser.container_type.setCurrentText("plate")
    browser.container_type.activated.emit(browser.container_type.currentIndex())
    person.type(browser.search, PLATE)
    person.until(lambda: browser.list.count() == 1)
    person.pick(browser.list, browser.list.item(0))
    person.until(lambda: form.make.isEnabled() and person.viewer.layers)
    person.type(form.number, str(CHOSEN))
    browser.group.setItemText(browser.group.currentIndex(), "Cell lab")
    take(person, out, "images")
    person.press(form.make)
    person.until(lambda: person.panel.at == "label", 60)

    # 2 Label: some by clicking, the others all at once.
    for number in range(CHOSEN):
        person.until(lambda: person.image is not None)
        objects = field(person.image)[1]
        if number == 6:
            for value in range(1, min(CLICKED, objects.max()) + 1):
                ys, xs = np.nonzero(objects == value)
                middle = np.hypot(ys - ys.mean(), xs - xs.mean()).argmin()
                y, x = int(ys[middle]), int(xs[middle])
                person.click(y, x)
                person.until(lambda y=y, x=x: person.labels[y, x])
            person.until(lambda: person.step.loop.n_unsaved == 0)
            take(person, out, "label")
            person.press(person.step.compare_button)
            compare = person.step.compare
            person.press(compare.run)
            tops = [compare.list.topLevelItem(i) for i in range(4)]
            person.until(lambda tops=tops: all(i.text(3) for i in tops))
            person.pick(compare.list, tops[0])
            take(person, out, "compare")
            person.press(compare.close_button)
        person.panel.viewer.labels.data = objects.copy()
        person.save()
    person.until(lambda: person.step.next_step.isVisible())
    person.until(lambda: not person.step.loop.n_unsaved)

    # 3 Train: a test image with its mistakes.
    person.press(person.step.next_step)
    person.until(lambda: person.panel.at == "train" and person.step.facts is not None)
    person.press(person.step.train_button)
    person.until(lambda: person.step.reading.done > 40)
    take(person, out, "training")
    person.until(lambda: not person.step.busy and person.step.model is not None, 90)
    person.until(lambda: "Missed" in person.viewer.layers)
    take(person, out, "train")

    # 4 Run on all images: one that the model labelled.
    person.press(person.step.run_all)
    person.until(lambda: person.panel.at == "run" and person.step.plan is not None)
    person.press(person.step.start)
    person.until(
        lambda: person.panel.job is None and person.step.export.isVisible(), 90
    )
    by_model = next(r for r in person.step.target.units() if r.segmented_with)
    person.pick(person.step.list, person.step.list._items[by_model.annotation_id])
    person.until(lambda: person.panel.viewer.labels is not None)
    take(person, out, "run")

    # 5 Export, after saving labels and measurements.
    person.press(person.step.export)
    person.press(person.step.save)
    person.until(
        lambda: "Saved" in person.panel.message.text.text() and not person.panel.job
    )
    message = person.panel.message.text
    message.setText(message.text().replace(str(FOLDER), "/home/ada"))
    take(person, out, "export", person.panel)  # napari has nothing to show here


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=REPO / "docs" / "images")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)
    _app = QApplication.instance() or QApplication([])
    with stand_ins(), plate():
        person = app_lab.Person(FOLDER / "sets")
        person.window.resize(1240, 800)
        try:
            go_through(person, out)
        finally:
            person.close()
    _made.cleanup()


if __name__ == "__main__":
    main()
