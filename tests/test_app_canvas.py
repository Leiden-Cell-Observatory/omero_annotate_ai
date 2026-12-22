"""The whole window with the real mouse, on a training set in a folder (needs OpenGL)."""

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QApplication, QMessageBox  # noqa: E402

from omero_annotate_ai.app.opengl import missing_opengl  # noqa: E402

# As in the app: ask before napari's canvas is imported, which needs the QApplication.
APP = QApplication.instance() or QApplication([])
PROBLEM = missing_opengl()

from omero_annotate_ai.app import models as models_module  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.step_label import LabelStep  # noqa: E402
from omero_annotate_ai.bundle import mask_path, read_tiff  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.app_lab import IDENTIFY, KEY, MODELS, Person, stand_in_models  # noqa: E402
from tests.fakes import FakeImageSource, create_set, omero_set  # noqa: E402

pytestmark = [pytest.mark.napari, pytest.mark.canvas]

SHAPE = (200, 300)


def test_this_screen_can_draw_images():
    assert PROBLEM == ""


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A set of three images with two squares in a folder; opens the window on it."""
    close = QMessageBox.StandardButton.Close
    monkeypatch.setattr(QMessageBox, "question", lambda *_: close)
    monkeypatch.setattr(LabelStep, "ask_to_save", lambda self: False)
    # Not the real ones: micro-SAM would download its weights to say what it is.
    monkeypatch.setattr(models_module, "IDENTIFY", dict.fromkeys(MODELS, IDENTIFY))
    config, _, omero = omero_set(tmp_path)
    config.name, config.storage = "Nuclei", "local"
    pixels = {i: np.full((1, 1, 1, *SHAPE), 100 + i, np.uint16) for i in (1, 2, 3)}
    for image in pixels.values():
        image[..., 20:60, 20:60] = image[..., 120:160, 200:240] = 2000
    source = FakeImageSource(pixels)
    ts = create_set(config, source, omero, tmp_path)
    there: list[Person] = []

    def open_window(models: ModelWorkers | None = None) -> Person:
        person = Person(tmp_path, models or ModelWorkers(prefix=lambda _: None))
        there.append(person)
        person.panel.use_set(
            TrainingSet.open(ts.bundle_dir, home=tmp_path, image_source=source)
        )
        person.go_to("label")
        person.until(lambda: person.step.image is not None)
        person.until(lambda: person.at(0, 0).x() > 0)  # the canvas knows its size
        return person

    yield open_window
    for person in there:
        person.close()


def tool(person: Person, mode: str) -> None:
    """Choose a tool of napari, with its key."""
    person.key({"erase": KEY.Key_1, "paint": KEY.Key_2, "polygon": KEY.Key_3}[mode])
    person.until(lambda: person.viewer.layers["Labels"].mode == mode)


def test_draw_erase_undo_save_and_find_it_again(lab):
    person = lab()
    tool(person, "paint")
    person.draw((100, 100), (100, 150))
    first = person.labels.copy()
    assert first[100, 100] == first[100, 150] == 1 and first[20, 20] == 0
    person.key(KEY.Key_M)  # a new label
    person.draw((50, 200), (50, 250))
    assert person.labels[50, 225] == 2
    tool(person, "erase")
    person.draw((50, 200), (50, 250))
    assert person.labels[50, 225] == 0
    person.key(KEY.Key_Z, Qt.KeyboardModifier.ControlModifier)
    assert person.labels[50, 225] == 2
    drawn, key = person.labels.copy(), person.step.image.annotation_id
    person.save()
    assert not person.labels.any()  # the next image
    person.close()
    ts = person.panel.ts
    row = next(r for r in ts.rows if r.annotation_id == key)
    assert row.processed and row.n_objects == 2
    assert mask_path(ts.bundle_dir, key).is_file()

    again = lab()
    assert again.step.image.annotation_id != key
    again.pick(again.step.list, again.step.list._items[key])
    again.until(lambda: again.step.image and again.step.image.annotation_id == key)
    assert np.array_equal(again.labels, drawn)
    again.viewer.layers["Labels"].mode = "pick"
    again.click(100, 125)
    again.key(KEY.Key_Delete)
    assert np.unique(again.labels).tolist() == [0, 2]


def test_a_box_and_what_is_missing_or_too_much(lab):
    """micro-SAM with the mouse alone; dragging moves nothing but the box."""
    person = lab(stand_in_models())
    person.press(person.step.box)
    before = person.viewer.camera.center
    person.draw((10, 10), (40, 40), (70, 70))
    person.until(lambda: person.labels[40, 40])
    assert person.viewer.camera.center == before
    assert np.count_nonzero(person.labels) == 40 * 40
    person.click(140, 220, Qt.KeyboardModifier.ShiftModifier)  # this too
    person.until(lambda: person.labels[140, 220])
    assert np.unique(person.labels).tolist() == [0, 1]
    person.click(140, 220, Qt.KeyboardModifier.ControlModifier)  # no, not that
    person.until(lambda: not person.labels[140, 220])
    assert person.labels[40, 40] == 1

    person.press(person.step.click)
    person.click(140, 220)
    person.until(lambda: person.labels[140, 220] == 2)
    tool(person, "erase")
    assert person.step.draw.isChecked()
    person.draw((140, 205), (140, 235))
    assert not person.labels[140, 220]


def answers(monkeypatch, *said):
    """The answers to "The labels of this image are not saved yet", one by one."""
    left = list(said)
    monkeypatch.setattr(LabelStep, "ask_to_save", lambda self: left.pop(0))
    return left


def saved_labels(person, key):
    path = mask_path(person.panel.ts.bundle_dir, key)
    return (
        np.unique(read_tiff(path, lambda: 10**6)).tolist() if path.is_file() else None
    )


def test_labels_that_are_not_saved_are_never_left_without_asking(lab, monkeypatch):
    person = lab()
    key = person.step.image.annotation_id
    left = answers(monkeypatch, None, None, None, None, True)
    tool(person, "paint")
    person.draw((100, 100), (100, 150))
    drawn = person.labels.copy()
    person.press(person.step.skip)
    other = next(k for k in person.step.list._items if k != key)
    person.pick(person.step.list, person.step.list._items[other])
    person.press(person.panel.buttons["train"])
    person.window.close()
    assert len(left) == 1 and person.window.isVisible() and person.panel.at == "label"
    assert person.step.image.annotation_id == key
    assert np.array_equal(person.labels, drawn)

    person.press(person.step.skip)
    person.until(lambda: person.step.image and person.step.image.annotation_id != key)
    assert not left and saved_labels(person, key) == [0, 1]
    person.press(person.step.previous)  # nothing drawn on this one: no question
    person.until(lambda: person.step.image and person.step.image.annotation_id == key)
    assert np.array_equal(person.labels, drawn)


def test_labels_a_person_does_not_want_are_not_saved(lab, monkeypatch):
    person = lab()
    key = person.step.image.annotation_id
    answers(monkeypatch, False)
    tool(person, "paint")
    person.draw((100, 100), (100, 150))
    person.press(person.step.skip)
    person.until(lambda: person.step.image and person.step.image.annotation_id != key)
    assert saved_labels(person, key) is None and not person.labels.any()


def test_a_polygon_that_is_not_finished_is_saved(lab):
    person = lab()
    key = person.step.image.annotation_id
    tool(person, "polygon")
    for corner in ((100, 100), (100, 150), (150, 150)):
        person.click(*corner)
    person.save()
    assert saved_labels(person, key) == [0, 1]
    person.until(lambda: person.step.image is not None)
    assert not person.viewer.layers["Labels"]._overlays["polygon"].points


def test_the_labels_layer_comes_back_when_it_is_thrown_away(lab):
    person = lab()
    layer = person.viewer.layers["Labels"]
    person.viewer.layers.remove(layer)
    person.until(lambda: layer in person.viewer.layers)
    tool(person, "paint")
    person.draw((100, 100), (100, 150))
    assert person.labels.any()


def test_an_excluded_image_is_not_counted(lab):
    person = lab()
    key, number = person.step.image.annotation_id, len(person.panel.ts.units())
    person.press(person.step.exclude)
    person.until(lambda: person.step.image and person.step.image.annotation_id != key)
    assert person.panel.states["label"].text() == f"0 of {number - 1}"
    assert person.step.list._items[key].text(0) == ""
