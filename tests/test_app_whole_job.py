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

from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from omero_annotate_ai.app import envs, models, run_page  # noqa: E402
from omero_annotate_ai.app.annotate_page import AnnotatePage  # noqa: E402
from omero_annotate_ai.app.background import Awake  # noqa: E402
from omero_annotate_ai.app.explore_page import ExplorePage  # noqa: E402
from omero_annotate_ai.app.glance import GlancePage  # noqa: E402
from omero_annotate_ai.app.overview import OverviewPage  # noqa: E402
from omero_annotate_ai.app.publish import PublishDialog  # noqa: E402
from omero_annotate_ai.app.run_page import RunPage  # noqa: E402
from omero_annotate_ai.app.sets_page import SetsPage  # noqa: E402
from omero_annotate_ai.app.train_page import TrainPage  # noqa: E402
from tests import app_lab  # noqa: E402
from tests.app_lab import ADA, BO, CENTRES, KEY, LEFT, Person, outlines  # noqa: E402
from tests.conftest import _connect  # noqa: E402
from tests.test_app_train import trainer  # noqa: E402, F401 - a fixture

pytestmark = [
    pytest.mark.docker,
    pytest.mark.integration,
    pytest.mark.napari,
    pytest.mark.canvas,
]

IMAGES, LEARN, ASIDE = 24, 6, 4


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
    monkeypatch.setattr(run_page, "QUIET", 0.0)
    identify = dict.fromkeys(app_lab.MODELS, app_lab.IDENTIFY)
    monkeypatch.setattr(models, "IDENTIFY", identify)
    close = QMessageBox.StandardButton.Close
    monkeypatch.setattr(QMessageBox, "question", lambda *a: close)
    there: list[Person] = []

    def open_window(name: str) -> Person:
        there.append(Person(tmp_path / name))
        return there[-1]

    yield open_window
    for person in there:
        person.close()


@pytest.mark.usefixtures("trainer")
def test_from_login_to_a_copy_for_others(
    plate, somebody, docker_omero_server, tmp_path, monkeypatch
):
    server = f"localhost:{docker_omero_server['port']}"
    password = docker_omero_server["password"]
    ada = somebody("ada")
    ada.log_in(server, ADA, password)

    # A new set from the plate.
    ada.make_set(plate, LEARN, ASIDE)

    # Ada outlines every object of the ten images.
    ada.pulse.doing = "outlining"
    ts, saved = ada.page.ts, {}
    for _ in range(LEARN + ASIDE):
        ada.until(lambda: ada.image is not None)
        key = ada.page.image.annotation_id
        ada.outline_all()
        saved[key] = ada.page.objects.labels.copy()
        assert app_lab.same_objects(saved[key], outlines(ada.image))
        ada.accept()
    ada.until(lambda: ada.page.step_button.isVisible() and not ada.page.loop.n_unsaved)
    assert "All images are outlined." in ada.page.cover_text.text()
    ada.press(ada.page.step_button)
    ada.until(lambda: isinstance(ada.page, OverviewPage) and ada.page.facts is not None)
    assert ada.page.summary.text().startswith("10 of 10")

    # Bo, on another computer, takes an object out of one image and agrees with the rest.
    bo = somebody("bo")
    bo.log_in(server, BO, password)
    bo.open_set(plate)
    bo.until(lambda: isinstance(bo.page, OverviewPage) and bo.page.facts is not None)
    bo.press(bo.page.check_others)
    bo.pulse.doing = "checking the outlines of Ada"
    corrected = ""
    for number in range(LEARN + ASIDE):
        bo.until(lambda: isinstance(bo.page, AnnotatePage) and bo.image is not None)
        page, key = bo.page, bo.page.image.annotation_id
        assert np.array_equal(page.objects.labels, saved[key])
        if number == 0:
            corrected, (y, x) = key, CENTRES[0]
            bo.click(y + bo.image % 13, x)
            bo.until(lambda page=page: page.selected)
            bo.canvas_key(KEY.Key_Delete)
            assert page.objects.count == 11
            saved[key] = page.objects.labels.copy()
        bo.accept()
    bo.until(lambda: not bo.page.loop.n_unsaved and bo.page.step_button.isVisible())
    bo.press(bo.page.back)
    bo.until(lambda: isinstance(bo.page, SetsPage))
    bo.close()

    # Ada looks through all objects.
    ada.pulse.doing = "exploring"
    ada.press(ada.page.back)
    ada.until(lambda: isinstance(ada.page, SetsPage) and ada.row(plate) is not None)
    ada.press(ada.row(plate)[1].explore)
    ada.until(lambda: isinstance(ada.page, ExplorePage) and ada.page.facts is not None)
    ada.press(ada.page.as_objects)
    ada.until(lambda: not ada.page.to_measure and not ada.page.unmeasured)
    assert len(ada.page.population) == 10 * 12 - 1
    assert sum(e.row.n_objects for e in ada.page.population.entries) == 119
    (seen,) = [e for e in ada.page.entries if e.id == corrected]
    assert "Bo Example" in seen.story

    # She trains a model on them.
    ada.pulse.doing = "training"
    ada.press(ada.page.back)
    ada.until(lambda: isinstance(ada.page, SetsPage))
    ada.open_set(plate)
    ada.until(lambda: isinstance(ada.page, OverviewPage) and ada.page.facts is not None)
    ada.press(ada.page.elsewhere["train"])
    ada.until(lambda: isinstance(ada.page, TrainPage) and ada.page.facts is not None)
    ada.press(ada.page.train_button)
    ada.until(lambda: not ada.page.busy and bool(ada.page.facts.models), 120)
    assert ada.page._message == ""

    # The model outlines the other fourteen images.
    ada.pulse.doing = "running on all images"
    ada.press(ada.page.run_all)
    ada.until(lambda: isinstance(ada.page, RunPage) and ada.page.run.isVisible())
    ada.until(ada.page.run.isEnabled)
    assert ada.page.summary.text() == "14 images to outline with this model"
    ada.press(ada.page.run)
    ada.until(lambda: ada.window.job is None and ada.page.check.isVisible(), 180)
    assert ada.page.summary.text() == "24 of 24 images outlined"
    whole = ada.page.ts

    # At a glance: one image is not good, the others are.
    ada.pulse.doing = "checking at a glance"
    ada.press(ada.page.check)
    ada.until(lambda: isinstance(ada.page, GlancePage))
    marked = ada.page.ids[2]
    ada.until(lambda: ada.page.good.isEnabled())
    QTest.mouseClick(ada.page.tiles[2], LEFT)
    ada.press(ada.page.good)
    ada.until(lambda: ada.page.first == 8)
    ada.press(ada.page.good)
    ada.until(lambda: isinstance(ada.page, AnnotatePage) and ada.image is not None)
    assert ada.page.image.annotation_id == marked and ada.page.objects.count == 11
    ada.outline_all()
    mine = ada.page.objects.labels.copy()
    ada.accept()
    ada.until(lambda: isinstance(ada.page, RunPage) and ada.page.save.isVisible())
    ada.until(lambda: "A person has checked all outlines" in ada.page.news.text())

    # For CellProfiler.
    ada.pulse.doing = "saving for CellProfiler"
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "cp")
    )
    ada.press(ada.page.save)
    ada.until(
        lambda: ada.window.job is None and "Saved" in ada.window.message.text.text()
    )
    (listed,) = (tmp_path / "cp").rglob("load_data.csv")
    listed = pd.read_csv(listed)
    assert len(listed) == IMAGES and set(listed["Metadata_Checked"]) == {"yes"}
    everything = {}
    for row in whole.units():
        image = int(whole.image_source.get_image(row.image_uri).getName()[-3:])
        everything[row.annotation_id] = (image, row)

    # And a copy for others.
    ada.pulse.doing = "making the copy for others"
    ada.window.overview(whole)
    ada.until(lambda: ada.page.facts is not None)
    ada.press(ada.page.publish)
    dialog = ada.dialog(PublishDialog)
    dialog.licence.setCurrentIndex(dialog.licence.findData("CC-BY-4.0"))
    ada.press(dialog.copy)
    ada.until(lambda: ada.window.job is not None)
    ada.until(lambda: ada.window.job is None)
    assert "The copy for others is in" in ada.window.message.text.text()
    shared = whole.shared_dir()
    texts = [p for p in shared.rglob("*") if p.suffix in (".csv", ".json", ".yaml")]
    assert texts and not [
        p for p in texts if ADA in p.read_text() or BO in p.read_text()
    ]
    ada.until(lambda: ada.window.io.quiet_for() > 1)

    # Everything accepted is there exactly once, with the outlines that were accepted.
    assert app_lab.problems(ts, saved) == []
    final = {}
    by_name = {r.image_name: r.annotation_id for r in ts.units()}
    for key, (image, row) in everything.items():
        first = by_name.get(row.image_name)
        labels = outlines(image)
        if first is not None:
            labels = saved[first]
        elif key == marked:
            labels = mine
        else:
            labels[labels == labels[labels > 0][0]] = 0  # what the model does not see
        found = tifffile.imread(
            whole.bundle_dir / "annotation_output" / f"{key}_mask.tif"
        )
        assert app_lab.same_objects(found, labels), row.image_name
        final[key] = found
    assert app_lab.problems(whole, final) == []
    masks = {
        np.unique(tifffile.imread(p)).size - 1 for p in shared.rglob("*mask*.tif*")
    }
    assert masks == {11, 12}

    longest, during = ada.pulse.longest
    print(f"\nThe window did not answer for at most {longest:.2f} s, {during}")
    assert longest < 3
    ada.close()
    assert app_lab.left_over([tmp_path / "ada", tmp_path / "bo"]) == []
    assert app_lab.processes() == []
