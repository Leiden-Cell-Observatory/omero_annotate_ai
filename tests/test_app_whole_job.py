"""One whole job in the app on the Docker OMERO, as a user does it: with the mouse and the
keys, in the real window. Two people, a plate, stand-in models in real processes.

Run: ``QT_QPA_PLATFORM=xcb xvfb-run -a pytest tests/test_app_whole_job.py -m docker``."""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip("napari")
pytest.importorskip("pytestqt")
pytest.importorskip("appose")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from omero_annotate_ai.app import envs, models, run_job, training  # noqa: E402
from omero_annotate_ai.app.background import Awake  # noqa: E402
from omero_annotate_ai.app.publish import PublishDialog  # noqa: E402
from omero_annotate_ai.app.step_label import LabelStep  # noqa: E402
from tests import app_lab  # noqa: E402
from tests.app_lab import ADA, BO, CENTRES, KEY, Person, outlines  # noqa: E402
from tests.conftest import _connect  # noqa: E402

pytestmark = [
    pytest.mark.docker,
    pytest.mark.integration,
    pytest.mark.napari,
    pytest.mark.canvas,
]

CTRL = Qt.KeyboardModifier.ControlModifier
IMAGES, CHOSEN = 24, 10

TRAINER = '''
"""The real command line with a stand-in for Cellpose."""
import logging, sys
from omero_annotate_ai import cli
from omero_annotate_ai.processing import trainers
log = logging.getLogger("cellpose.train").info

class StandIn(trainers.CellposeTrainer):
    def train(self, data, output_dir, **params):
        images = len(data.pairs("train"))
        log(">>> n_epochs=100, n_train=%d", images)
        log("0, train_loss=0.5, test_loss=0.4, LR=0.000000, time 3.10s")
        model = output_dir / "models" / "model"
        model.parent.mkdir(parents=True)
        model.write_text(f"trained on {images}")
        return trainers.TrainingResult(
            "cellpose", "4.2.1.1", model, output_dir, params, data.root,
            {"device": "cpu", "left_out": [], "pretrained_digest": "0" * 64})

trainers.TRAINERS["cellpose"] = StandIn
sys.exit(cli.main(sys.argv[3:]))
'''


@pytest.fixture
def plate(docker_omero_server):
    """A plate of Ada's with 24 images under three drugs; deleted at the end, with the
    sets made of it."""
    root = _connect(docker_omero_server)
    app_lab.people(root, docker_omero_server["password"])
    root.close()
    params = {**docker_omero_server, "user": ADA}
    conn = _connect(params)
    name, plate_id = app_lab.make_plate(conn, rows=3, columns=8)
    conn.close()
    yield name
    conn = _connect(params)
    app_lab.delete_plate(conn, plate_id)
    conn.close()


@pytest.fixture
def somebody(tmp_path, monkeypatch, qapp):
    """Opens a window for a person with a computer (a home folder) of their own."""
    monkeypatch.setattr(envs, "has_nvidia", lambda: True)
    monkeypatch.setattr(envs, "processor_only", lambda model: False)
    monkeypatch.setattr(envs, "prefix", lambda model: Path(sys.prefix))
    monkeypatch.setattr(Awake, "command", lambda self: ["true"])
    monkeypatch.setattr(run_job, "QUIET", 0.0)
    script, real = tmp_path / "trainer.py", training.arguments
    script.write_text(TRAINER)
    monkeypatch.setattr(training, "arguments", lambda *a: [str(script), *real(*a)])
    identify = dict.fromkeys(app_lab.MODELS, app_lab.IDENTIFY)
    monkeypatch.setattr(models, "IDENTIFY", identify)
    close = QMessageBox.StandardButton.Close
    monkeypatch.setattr(QMessageBox, "question", lambda *a: close)
    monkeypatch.setattr(LabelStep, "ask_to_save", lambda self: False)
    there: list[Person] = []

    def open_window(name: str) -> Person:
        there.append(Person(tmp_path / name))
        return there[-1]

    yield open_window
    for person in there:
        person.close()


def test_from_login_to_a_copy_to_share(
    plate, somebody, docker_omero_server, tmp_path, monkeypatch
):
    server = f"localhost:{docker_omero_server['port']}"
    password = docker_omero_server["password"]
    ada = somebody("ada")
    ada.log_in(server, ADA, password)

    # 1 Images: a new training set from the plate.
    ada.make_set(plate, CHOSEN)
    ts = ada.panel.ts

    # 2 Label: every object of the ten images, by clicking on them.
    ada.pulse.doing = "labelling"
    saved = {}
    for number in range(CHOSEN):
        ada.until(lambda: ada.image is not None)
        key = ada.step.image.annotation_id
        ada.label_all()
        if number == 1:  # two models next to each other, then one of them
            ada.press(ada.step.compare_button)
            compare = ada.step.compare
            ada.press(compare.run)
            items = [compare.list.topLevelItem(i) for i in range(4)]
            ada.until(lambda items=items: all(i.text(2) for i in items))
            assert {i.text(0): i.text(2) for i in items}["micro-SAM"] == "11 of 12"
            ada.press(compare.close_button)
        if number == 0:  # napari's undo takes back what micro-SAM did
            ada.key(KEY.Key_Z, CTRL)
            ada.until(lambda: len(np.unique(ada.labels)) == 12)
            ada.label_all()
        saved[key] = ada.labels.copy()
        assert app_lab.same_objects(saved[key], outlines(ada.image))
        ada.save()
    ada.until(lambda: ada.step.next_step.isVisible() and not ada.step.loop.n_unsaved)
    assert ada.step.note.text() == "All images are labelled."
    assert ada.panel.states["label"].text() == "10 of 10"

    # Bo, on another computer, takes a label out of one of Ada's images.
    bo = somebody("bo")
    bo.log_in(server, BO, password)
    bo.open_set(plate)
    bo.pulse.doing = "correcting an image of Ada"
    bo.until(lambda: bo.step.next_step.isVisible())
    corrected = next(iter(saved))
    bo.pick(bo.step.list, bo.step.list._items[corrected])
    bo.until(lambda: bo.image is not None)
    assert np.array_equal(bo.labels, saved[corrected])
    y, x = CENTRES[0]
    bo.click(y + bo.image % 13, x)
    bo.key(KEY.Key_Delete)
    assert len(np.unique(bo.labels)) == 12
    saved[corrected] = bo.labels.copy()
    bo.save()
    bo.until(lambda: bo.step.next_step.isVisible() and not bo.step.loop.n_unsaved)
    bo.close()

    # 3 Train.
    ada.pulse.doing = "training"
    ada.press(ada.step.next_step)
    ada.until(lambda: ada.panel.at == "train" and ada.step.facts is not None)
    ada.press(ada.step.train_button)
    ada.until(lambda: not ada.step.busy and ada.step.model is not None, 120)
    assert "Training helped." in ada.step.said.text()
    tested = ada.step.mistakes
    ada.pick(tested, tested.topLevelItem(0))
    ada.until(lambda: "Missed" in ada.viewer.layers)

    # 4 Run on all images: the model labels the other fourteen.
    ada.pulse.doing = "running on all images"
    ada.press(ada.step.run_all)
    ada.until(lambda: ada.panel.at == "run" and ada.step.plan is not None)
    ada.press(ada.step.start)
    ada.until(lambda: ada.panel.job is None and ada.step.export.isVisible(), 40)
    assert ada.step.about.text().startswith("All 24 images are labelled")
    whole = ada.step.target

    # One of them is corrected.
    by_model = next(r for r in whole.units() if r.n_objects == 11 and r.segmented_with)
    ada.pick(ada.step.list, ada.step.list._items[by_model.annotation_id])
    ada.press(ada.step.correct)
    ada.until(lambda: ada.panel.at == "label" and ada.image is not None)
    ada.label_all()
    mine = ada.labels.copy()
    ada.save()
    ada.until(lambda: ada.panel.at == "run" and ada.step.plan is not None)

    # 5 Export: labels and measurements.
    ada.pulse.doing = "saving the measurements"
    ada.press(ada.step.export)
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "saved")
    )
    ada.press(ada.step.save)
    message = ada.panel.message.text
    ada.until(lambda: ada.panel.job is None and "Saved" in message.text())
    (listed,) = (tmp_path / "saved").rglob("images.csv")
    listed = pd.read_csv(listed)
    assert len(listed) == IMAGES
    assert dict(listed["checked_by_person"].value_counts()) == {"no": 13, "yes": 11}
    everything = {}
    for row in whole.units():
        image = int(whole.image_source.get_image(row.image_uri).getName()[-3:])
        everything[row.annotation_id] = (image, row)

    # And a copy to share.
    ada.pulse.doing = "making the copy"
    ada.press(ada.step.share)
    dialog = ada.panel.findChild(PublishDialog)
    dialog.licence.setCurrentIndex(dialog.licence.findData("CC-BY-4.0"))
    ada.press(dialog.copy)
    ada.until(lambda: ada.panel.job is not None)
    ada.until(lambda: ada.panel.job is None)
    assert "The copy is in" in message.text()
    shared = ts.shared_dir()
    texts = [p for p in shared.rglob("*") if p.suffix in (".csv", ".json", ".yaml")]
    assert texts and not [
        p for p in texts if ADA in p.read_text() or BO in p.read_text()
    ]
    ada.until(lambda: ada.panel.io.quiet_for() > 1)

    # Everything saved is there exactly once, with the labels that were saved.
    assert app_lab.problems(ts, saved) == []
    final = {}
    by_name = {r.image_name: r.annotation_id for r in ts.units()}
    for key, (image, row) in everything.items():
        first = by_name.get(row.image_name)
        labels = outlines(image)
        if first is not None:
            labels = saved[first]
        elif key == by_model.annotation_id:
            labels = mine
        else:
            labels[labels == labels[labels > 0][0]] = 0  # what the model does not see
        found = tifffile.imread(
            whole.bundle_dir / "annotation_output" / f"{key}_mask.tif"
        )
        assert app_lab.same_objects(found, labels), row.image_name
        final[key] = found
    assert app_lab.problems(whole, final) == []

    longest, during = ada.pulse.longest
    print(f"\nThe window did not answer for at most {longest:.2f} s, {during}")
    assert longest < 3
    ada.close()
    assert app_lab.left_over([tmp_path / "ada", tmp_path / "bo"]) == []
    assert app_lab.processes() == []
