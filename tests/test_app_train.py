"""Training a model from the app: the page, its steps and what it says."""

import json
import subprocess
import sys
import zipfile
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest
import tifffile

pytest.importorskip("qtpy")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QFileDialog, QLabel, QMessageBox  # noqa: E402

from omero_annotate_ai.app import envs, training  # noqa: E402
from omero_annotate_ai.app.background import Awake  # noqa: E402
from omero_annotate_ai.app.models_dialog import ModelsDialog  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.bundle import mask_path  # noqa: E402
from omero_annotate_ai.omero import model_files  # noqa: E402
from omero_annotate_ai.processing.model_record import ModelInfo  # noqa: E402
from omero_annotate_ai.processing.scoring import Score  # noqa: E402
from omero_annotate_ai.rows import Row  # noqa: E402
from tests.fakes import annotate, create_set, omero_set  # noqa: E402

pytestmark = pytest.mark.napari

TRAINER = '''
"""The real command line with a stand-in for Cellpose: same settings, same output."""
import inspect, logging, sys, time
from pathlib import Path
from omero_annotate_ai import cli
from omero_annotate_ai.processing import trainers

MODE = sys.argv[1]
log = logging.getLogger("cellpose.train").info

class StandIn(trainers.CellposeTrainer):
    def train(self, data, output_dir, **params):
        inspect.signature(super().train).bind(data, output_dir, **params)
        images = len(data.pairs("train"))
        logging.getLogger("trainers").info(
            "Cellpose training model from x on cpu, %d training planes", images)
        log(">>> n_epochs=100, n_train=%d", images)
        log("0, train_loss=0.5, test_loss=0.4, LR=0.000000, time 3.10s")
        log("5, train_loss=0.4, test_loss=0.4, LR=0.000005, time 63.10s")
        if MODE == "wait":
            time.sleep(120)
        if MODE == "fail":
            raise ValueError("No training image has 1 or more objects")
        model = output_dir / "models" / "model"
        model.parent.mkdir(parents=True)
        model.write_text(f"trained on {images}")
        return trainers.TrainingResult(
            "cellpose", "4.2.1.1", model, output_dir, params, data.root,
            {"device": "cpu", "left_out": [], "pretrained_digest": "0" * 64})

trainers.TRAINERS["cellpose"] = StandIn
sys.exit(cli.main(sys.argv[4:]))
'''


class Models:
    """Stand-in for the model processes. The untrained model finds nothing, one
    trained on fewer than 6 images draws an object that is not there."""

    def __init__(self):
        self.asked = []
        self.released = 0

    def propose(self, model, pixels, params):
        own = params["own_model"]
        self.asked.append((model, {**params, "own_model": bool(own)}))
        found = np.zeros(pixels.shape, np.uint32)
        if own:
            found[:, :10] = 1  # overlaps more than half of the whole-image object
            if int(Path(own).read_text().split()[-1]) < 6:
                found[:, 12:] = 2
        return found

    def made_with(self, model, params):
        return f"{model}:{Path(params['own_model']).name} version=4.2.1.1 device=cpu"

    def release(self):
        self.released += 1

    def close(self):
        pass


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setenv("OMERO_ANNOTATE_AI_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(envs, "has_nvidia", lambda: True)
    monkeypatch.setattr(envs, "processor_only", lambda model: False)
    monkeypatch.setattr(envs, "prefix", lambda model: Path(sys.prefix))
    monkeypatch.setattr(Awake, "command", lambda self: ["true"])
    # A test that fails while training must not leave a question on the screen.
    close = QMessageBox.StandardButton.Close
    monkeypatch.setattr(QMessageBox, "question", lambda *a: close)
    win = MainWindow(home=tmp_path / "home", models=Models())
    qtbot.addWidget(win)
    win.asked = []
    win.annotate = lambda ts, **kwargs: win.asked.append(kwargs)
    yield win
    win.close()


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    """Train with the stand-in; call it with "wait" or "fail" to do that."""
    script = tmp_path / "trainer.py"
    script.write_text(TRAINER)
    mode = ["train"]
    real = training.args_here
    monkeypatch.setattr(
        training, "args_here", lambda *a: [str(script), mode[0], *real(*a)]
    )
    return lambda how: mode.__setitem__(0, how)


def make_set(tmp_path, learn=6, check=1, test=2, *, extra=0, done=None):
    """A local set in two conditions, outlined (the first ``done`` images)."""
    config, source, omero = omero_set(tmp_path, n_images=learn + check + test + extra)
    config.name = "Organoids"
    config.storage = "local"
    config.split.seed = 7
    counts = config.training
    counts.train_n, counts.validate_n, counts.test_n = learn + extra, check, test
    ts = create_set(config, source, omero, tmp_path / "home")
    for i, row in enumerate(ts.rows):
        row.well_metadata = {"drug": "DMSO" if i % 2 else "Nutlin"}
    ts.save_local_table()
    annotate(ts, limit=done if done is not None else learn + check + test)
    return ts


def shown(qtbot, window, ts):
    window.train(ts)
    page = window.page
    qtbot.waitUntil(lambda: page.facts is not None, timeout=10000)
    return page


def trained(qtbot, page):
    qtbot.waitUntil(lambda: not page.busy and bool(page.facts.models), timeout=60000)


def text(widget) -> str:
    """Every visible word of a widget."""
    labels = [w for w in widget.findChildren(QLabel) if w.isVisibleTo(widget)]
    return "\n".join(label.text() for label in labels)


def visible(page, name) -> bool:
    return getattr(page, name).isVisibleTo(page)


class TestReady:
    def test_refuses_too_few_images_and_offers_the_missing_ones(
        self, qtbot, window, tmp_path
    ):
        ts = make_set(tmp_path, done=0)
        annotate(ts, limit=3)
        learn, check = (
            sum(r.processed and r.category == c for r in ts.rows)
            for c in ("training", "validation")
        )
        page = shown(qtbot, window, ts)
        assert page.said.text() == (
            "Training needs at least 5 outlined images to learn from and 1 to "
            f"steer. This set has {learn} and {check}."
        )
        assert not visible(page, "form")
        page.outline.click()
        ((asked),) = window.asked
        by_id = {r.annotation_id: r.category for r in ts.rows}
        kinds = [by_id[key] for key in asked["ids"]]
        assert kinds.count("training") == 5 - learn
        assert kinds.count("validation") == 1 - check
        assert page.outline.text() == f"Outline {len(kinds)} images"

    def test_refuses_a_set_without_images_to_check_with(self, qtbot, window, tmp_path):
        page = shown(qtbot, window, make_set(tmp_path, check=0))
        assert "This set has 6 and 0." in page.said.text()
        assert "make a new set" in page.said.text()
        assert not visible(page, "outline") and not visible(page, "form")

    def test_refuses_what_the_app_cannot_train_on(self, tmp_path):
        ts = make_set(tmp_path)
        ts._config.sampling.input_channels = [0, 1]
        assert "one channel" in training.read(ts).problem
        ts._config.sampling.input_channels = [0]
        ts._config.sampling.volumetric = True
        assert "3D" in training.read(ts).problem

    def test_warns_when_nothing_is_left_to_test_on(self, qtbot, window, tmp_path):
        page = shown(qtbot, window, make_set(tmp_path, test=0))
        assert "nobody will know how well" in page.warning.text()
        assert visible(page, "train_button") and not visible(page, "halve")

    def test_without_a_gpu_it_explains_the_other_computer(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(envs, "has_nvidia", lambda: False)
        page = shown(qtbot, window, make_set(tmp_path))
        assert "NVIDIA graphics card, and this computer has none" in page.about.text()
        assert visible(page, "make") and page.make.property("primary") == "true"
        assert page.train_button.text() == "Train here anyway, slowly"
        assert visible(page, "train_button")
        assert page.train_button.property("primary") == "false"
        # an OMERO set can simply be opened there
        monkeypatch.setattr(type(page.ts), "is_local", property(lambda _: False))
        page._show_form(page.facts)
        assert "open this set in OMERO Annotate and press Train" in page.about.text()

    @pytest.mark.parametrize(
        "platform, nvidia, wrong, words",
        [
            ("linux", False, False, "this computer has none"),
            ("darwin", False, False, "does not train on the Mac's own graphics chip"),
            ("darwin", False, True, "gave wrong results on the one in this computer"),
            ("win32", True, True, "gave wrong results on the one in this computer"),
        ],
    )
    def test_says_why_training_here_is_slow(
        self, qtbot, window, tmp_path, monkeypatch, platform, nvidia, wrong, words
    ):
        ts = make_set(tmp_path)
        with monkeypatch.context() as patch:
            patch.setattr(training.sys, "platform", platform)
            patch.setattr(envs, "has_nvidia", lambda: nvidia)
            patch.setattr(envs, "processor_only", lambda model: wrong)
            facts = training.read(ts)
        assert words in facts.no_gpu
        page = shown(qtbot, window, ts)
        page._show_form(facts)
        assert words in page.about.text()
        assert page.train_button.text() == "Train here anyway, slowly"

    def test_without_cellpose_it_says_how_to_get_it(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(envs, "prefix", lambda model: None)
        page = shown(qtbot, window, make_set(tmp_path))
        assert "Cellpose 4 is not installed" in page.about.text()
        assert not visible(page, "train_button")
        assert page.add.text() == "Add Cellpose 4" and visible(page, "add")
        assert page.add.property("primary") == "true"
        assert visible(page, "make") and page.make.property("primary") == "false"
        page.add.click()
        dialog = window.findChild(ModelsDialog)
        assert dialog.isVisible()
        monkeypatch.setattr(envs, "prefix", lambda model: Path(sys.prefix))
        dialog.close()  # added meanwhile: the page sees it
        qtbot.waitUntil(lambda: visible(page, "train_button"), timeout=5000)
        assert not visible(page, "add")

    def test_which_images_do_what_before_and_after(
        self, qtbot, window, tmp_path, trainer
    ):
        page = shown(qtbot, window, make_set(tmp_path, learn=6, check=1, test=2))
        aside = "Set aside, and never learned from: 2 to test the model and 1 to steer."
        assert page.about.text().startswith("Cellpose 4 learns from 6 outlined images.")
        assert aside in page.about.text()
        page.train_button.click()
        trained(qtbot, page)
        assert f"It learned from 6 images. {aside}" in text(page.scores)


class TestTraining:
    def test_trains_tests_and_keeps_the_model(self, qtbot, window, tmp_path, trainer):
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        assert page.name.text() == "Organoids 1"
        page.train_button.click()
        assert page.busy and visible(page, "running") and not visible(page, "form")
        trained(qtbot, page)
        (model,) = page.facts.models
        assert page.title.text() == (
            "On 2 test images: 2 of 2 objects found; 0 drawn, but not there."
        )
        info = model.info
        assert (info.name, info.trained_on, info.score_half) == ("Organoids 1", 6, None)
        path = ts.bundle_dir / "models" / info.file_name
        assert path.read_text() == "trained on 6"
        # nothing else stays, and the app's own models gave up their memory first
        assert not training.folder_here(ts).exists()
        assert window.models.released == 2
        assert "Cellpose training" in (ts.bundle_dir / "training.log").read_text()

    def test_every_model_is_tested_with_the_same_settings(
        self, qtbot, window, tmp_path, trainer
    ):
        page = shown(qtbot, window, make_set(tmp_path))
        page.halve.setChecked(True)
        page.train_button.click()
        trained(qtbot, page)
        asked = window.models.asked
        # untrained, half and all on 2 images; all also on 5 it learned from
        assert len(asked) == 6 + 5
        settings = [{**p, "own_model": None} for _, p in asked]
        assert all(s == settings[0] for s in settings)
        assert [p["own_model"] for _, p in asked] == [False] * 2 + [True] * 9
        info = page.facts.models[0].info
        assert training.untrained(info) == {
            "images": 2,
            "truth": 2,
            "matched": 0,
            "extra": 0,
        }
        assert info.score_half["extra"] == 2 and info.score["extra"] == 0
        assert info.record["scoring"]["params"] == training.SETTINGS
        assert info.record["scoring"]["learned"]["images"] == 5
        assert info.record["scoring"]["model"] == (
            "cellpose4:model version=4.2.1.1 device=cpu"
        )
        kept = training.folder_of_models(page.ts) / f"{info.file_name}.found.zip"
        tested = {
            f"{i['annotation_id']}.tif" for i in info.record["images"] if "score" in i
        }
        with zipfile.ZipFile(kept) as found:
            assert set(found.namelist()) == tested and len(tested) == 2
        # what "before training" means: the model the training started from
        params = info.record["training"]["params"]
        assert params["pretrained_model"] == training.SETTINGS["variant"]
        assert "With half of the images: 2 of 2 found." in text(page)

    def test_progress_says_what_is_known(self, qtbot, window, tmp_path, trainer):
        trainer("wait")
        page = shown(qtbot, window, make_set(tmp_path))
        page.train_button.click()
        qtbot.waitUntil(lambda: page.bar.value() == 6, timeout=30000)
        # 5 rounds took a minute, and 94 are left
        assert page.how_far.text().startswith("6% done. About 19 minutes left, ready ")
        assert page.how_far.text().endswith("It runs on the processor, which is slow.")
        assert page.stage.text() == "Training on 6 images"
        assert page.bar.maximum() == 100
        page._read_at -= 9 * 60
        page._tick()
        assert "About 10 minutes left" in page.how_far.text()

    def test_half_of_the_images_first(self, qtbot, window, tmp_path, trainer):
        trainer("wait")
        page = shown(qtbot, window, make_set(tmp_path))
        page.halve.setChecked(True)
        page.train_button.click()
        qtbot.waitUntil(lambda: page.bar.value() == 6, timeout=30000)
        assert page.stage.text() == "Training on 3 images, half of them, to compare"
        assert "About 39 minutes left" in page.how_far.text()  # with the other training

    def test_space_does_not_stop_it_and_stop_says_what_is_lost(
        self, qtbot, window, tmp_path, trainer, monkeypatch
    ):
        trainer("wait")
        page = shown(qtbot, window, make_set(tmp_path))
        window.show()
        page.train_button.setFocus()
        qtbot.keyClick(page.train_button, Qt.Key.Key_Space)
        qtbot.waitUntil(lambda: page.bar.value() == 6, timeout=30000)
        focus = window.focusWidget()
        assert focus is page.bar
        for key in (Qt.Key.Key_Space, Qt.Key.Key_Return):
            qtbot.keyClick(focus, key)
        assert not page._stop.is_set()

        page._since -= 80 * 60
        asked, answer = [], [QMessageBox.StandardButton.Cancel]
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: asked.append(a[2]) or answer[0]
        )
        page.stop.click()
        assert "The 1 h 20 min of training so far are lost" in asked[0]
        assert page.job.running and not page._stop.is_set()
        answer[0] = QMessageBox.StandardButton.Yes
        page.stop.click()
        qtbot.waitUntil(lambda: not page.busy, timeout=10000)

    def test_the_computer_stays_awake_until_it_ends(
        self, qtbot, window, tmp_path, trainer, monkeypatch
    ):
        told = []
        monkeypatch.setattr(Awake, "start", lambda self: told.append("on") or True)
        monkeypatch.setattr(Awake, "stop", lambda self: told.append("off"))
        trainer("wait")
        page = shown(qtbot, window, make_set(tmp_path))
        page.train_button.click()
        assert told == ["on"] and page.clock_words.text().endswith("Keep the app open.")
        yes = QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, "question", lambda *a: yes)
        page.stop.click()
        qtbot.waitUntil(lambda: not page.busy, timeout=10000)
        assert told == ["on", "off"]

    def test_no_training_while_a_model_runs_on_all_images(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        page = shown(qtbot, window, make_set(tmp_path))
        window.job = Mock(words=lambda: "Running on Organoids")
        for button in (page.train_button, page.take):
            button.click()
            assert not page.busy
            assert "Wait until that is done" in window.message.text.text()
        window.job = None

    def test_stopping_ends_the_process_and_keeps_nothing(
        self, qtbot, window, tmp_path, trainer, monkeypatch
    ):
        yes = QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, "question", lambda *a: yes)
        trainer("wait")
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        page.train_button.click()
        qtbot.waitUntil(lambda: page.bar.value() == 6, timeout=30000)
        job = page.job
        page.stop.click()
        qtbot.waitUntil(lambda: not page.busy, timeout=10000)
        assert not job.running
        qtbot.waitUntil(lambda: not training.folder_here(ts).exists(), timeout=5000)
        assert model_files.local_models(training.folder_of_models(ts)) == []
        assert visible(page, "form") and page.title.text() == "Train a model"

    def test_a_failure_is_told_on_the_page_with_details(
        self, qtbot, window, tmp_path, trainer
    ):
        trainer("fail")
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        page.train_button.click()
        qtbot.waitUntil(lambda: not page.busy, timeout=30000)
        assert page.title.text() == "This did not finish"
        assert "No training image has 1 or more objects" in page.said.text()
        assert visible(page, "copy") and visible(page, "train_button")
        assert "train_loss" in page._details
        qtbot.waitUntil(lambda: not training.folder_here(ts).exists(), timeout=5000)

    @pytest.mark.parametrize("how", ["fails", "stopped"])
    def test_a_finished_training_outlives_a_failed_test(
        self, qtbot, window, tmp_path, trainer, monkeypatch, how
    ):
        """Hours of training are not thrown away because the last minute went wrong."""
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        propose = window.models.propose

        def broken(*args):
            if how == "fails":
                raise MemoryError("no memory left")
            page.cancel()
            return propose(*args)

        window.models.propose = broken
        page.train_button.click()
        qtbot.waitUntil(lambda: not page.busy, timeout=60000)
        assert model_files.local_models(training.folder_of_models(ts)) == []
        assert training.finished(training.folder_here(ts))
        assert page.take.text() == "Test and save the model" and visible(page, "away")

        window.models.propose = propose
        page = shown(qtbot, window, ts)  # also after a restart of the app
        page.take.click()
        trained(qtbot, page)
        assert "2 of 2 objects found" in page.title.text()
        assert not training.folder_here(ts).exists() and page._waiting() is None

    def test_closing_asks_first(self, qtbot, window, tmp_path, trainer, monkeypatch):
        trainer("wait")
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        page.train_button.click()
        qtbot.waitUntil(lambda: page.bar.value() == 6, timeout=30000)
        job, asked = page.job, []
        answer = [QMessageBox.StandardButton.Cancel]
        monkeypatch.setattr(
            QMessageBox,
            "question",
            lambda *a: asked.append(a[2]) or answer[0],
        )
        window.close()
        page.back.click()  # leaving the page would stop it too
        assert len(asked) == 2 and all("being trained" in a for a in asked)
        assert job.running and window.page is page
        answer[0] = QMessageBox.StandardButton.Close
        window.close()
        assert not job.running and not training.folder_here(ts).exists()

    @pytest.mark.parametrize(
        ("source", "busy", "stays"),
        [("omero", "", False), ("omero", "Training.", True), ("zarr", "", True)],
    )
    def test_another_login_leaves_a_set_with_images_on_omero(
        self, qtbot, window, tmp_path, source, busy, stays
    ):
        """Also one kept on this computer, but never a training."""
        ts = make_set(tmp_path)
        ts._config.zarr.uris = ["https://example.org/a.zarr"]
        ts._config.source = source
        page = shown(qtbot, window, ts)
        page.busy = busy
        window.set_connection(None, "")
        assert (window.page is page) == stays

    def test_a_lost_connection_costs_no_training(
        self, qtbot, window, tmp_path, trainer, monkeypatch
    ):
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        on_omero = []

        def attach(conn, table_id, path, info, *, progress):
            if not on_omero and not attach.works:
                raise ConnectionError("gone")
            progress(1, 2)
            on_omero.append(info)

        attach.works = False
        monkeypatch.setattr(model_files, "attach", attach)
        monkeypatch.setattr(model_files, "list_models", lambda *a: list(on_omero))
        monkeypatch.setattr(ts, "refresh", lambda: None)
        real = training.make_folder

        def as_omero_set(*args, **kwargs):  # exported from the folder, then on OMERO
            real(*args, **kwargs)
            monkeypatch.setattr(type(ts), "is_local", property(lambda _: False))

        monkeypatch.setattr(training, "make_folder", as_omero_set)
        page.train_button.click()
        trained(qtbot, page)
        assert "2 of 2 objects found" in page.title.text()
        assert "save the model on OMERO" in window.message.text.text()
        assert visible(page, "attach") and "only on this computer" in text(page)
        attach.works = True
        page.attach.click()
        qtbot.waitUntil(lambda: page.facts.models[0].on_omero, timeout=10000)
        assert not visible(page, "attach") and len(on_omero) == 1


class TestAnotherComputer:
    def folder(self, qtbot, window, page, tmp_path, monkeypatch) -> Path:
        chosen = [str(tmp_path / "drive")]
        Path(chosen[0]).mkdir(exist_ok=True)
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: chosen.pop()
        )
        page.make.click()
        qtbot.waitUntil(lambda: page._waiting() is not None, timeout=20000)
        qtbot.waitUntil(lambda: not page.busy, timeout=5000)
        return page._waiting()

    def train_there(self, folder: Path, there: Path) -> None:
        """What a person does: copy the folder, train there, copy the result back."""
        import shutil

        shutil.copytree(folder, there)
        for run in training.runs(there):
            script = folder.parents[1] / "trainer.py"
            command = [sys.executable, str(script), "train", *run.args]
            subprocess.run(command, cwd=there, check=True, capture_output=True)
        shutil.copytree(there / "result", folder / "result")

    def test_the_model_comes_back(self, qtbot, window, tmp_path, trainer, monkeypatch):
        monkeypatch.setattr(envs, "has_nvidia", lambda: False)
        ts = make_set(tmp_path)
        page = shown(qtbot, window, ts)
        folder = self.folder(qtbot, window, page, tmp_path, monkeypatch)
        assert folder.parent == tmp_path / "drive"
        assert visible(page, "away") and not visible(page, "form")
        assert f'scp -r "{folder}" USER@COMPUTER:' in text(page.away)
        # one by one: both pasted at once would train twice
        assert {"bash train.sh", "sbatch train.sh"} < set(text(page.away).split("\n"))

        # The app was closed meanwhile: the page still knows.
        self.train_there(folder, tmp_path / "cluster" / folder.name)
        page = shown(qtbot, window, ts)
        assert "still has to be tested" in page.arrived.text()
        assert "scp" not in text(page.away)
        page.take.click()
        trained(qtbot, page)
        assert "2 of 2 objects found" in page.title.text()
        assert page._waiting() is None and folder.exists()  # theirs to delete
        assert str(folder) in window.message.text.text()

    def test_a_folder_without_a_result_or_of_another_set_is_refused(
        self, tmp_path, trainer
    ):
        ts, other = make_set(tmp_path / "a"), make_set(tmp_path / "b")
        folder = tmp_path / "x" / "drive" / "f"
        training.make_folder(ts, folder, "m", halve=False)
        with pytest.raises(training.TrainingProblem, match="not a training folder"):
            training.returned(ts, tmp_path)
        with pytest.raises(training.TrainingProblem, match="no finished training"):
            training.returned(ts, folder)
        with pytest.raises(training.TrainingProblem, match="another set"):
            training.returned(other, folder)

    def test_a_model_cut_short_while_copying_is_refused(self, tmp_path):
        ts = make_set(tmp_path)
        folder = tmp_path / "f"
        training.make_folder(ts, folder, "m", halve=False)
        out = folder / "result" / "all"
        (out / "models").mkdir(parents=True)
        (out / "training_result.json").write_text("{}")
        (out / "models" / "model").write_text("half of it")
        (out / "model.sha256").write_text(f"{'0' * 64}  -\n")
        with pytest.raises(training.TrainingProblem, match="did not arrive complete"):
            training.returned(ts, out)  # also found from inside the folder

    @pytest.mark.skipif(sys.platform == "win32", reason="a script for Linux")
    def test_the_script_is_sound_and_carries_its_code(self, tmp_path):
        ts = make_set(tmp_path)
        folder = tmp_path / "with space" / "f"
        training.make_folder(ts, folder, 'x"; rm -rf ~; #\n', halve=True)
        training.write_script(folder)
        script = (folder / "train.sh").read_text()
        assert "rm -rf" not in script  # the name only as a slug
        subprocess.run(["bash", "-n", str(folder / "train.sh")], check=True)
        done = subprocess.run(
            ["bash", str(folder / "train.sh")],
            capture_output=True,
            text=True,
            env={"HOME": str(tmp_path), "PATH": "/usr/bin:/bin"},
        )
        assert done.returncode == 1 and "bash train.sh install" in done.stdout
        # The code in the folder is enough for the command line, without OMERO.
        code = (
            "import sys; sys.modules['omero'] = None; sys.modules['ezomero'] = None\n"
            "import omero_annotate_ai.cli as c; print(c.__file__)"
        )
        found = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            env={"PYTHONPATH": str(folder / "trainer.zip")},
        )
        assert "trainer.zip" in found.stdout, found.stderr


class TestHalf:
    def rows(self, *images):
        return [
            Row(image_id=i, image_name="", annotation_id=f"{i}_{p}", well_metadata=c)
            for i, (c, patches) in enumerate(images, 1)
            for p in range(patches)
        ]

    def test_half_of_every_condition_with_whole_images(self):
        a, b = {"drug": "A"}, {"drug": "B"}
        rows = self.rows(*[(a, 2)] * 4, *[(b, 1)] * 6)
        half = training.choose_half(rows, ["drug"], 7)
        images = {key.split("_")[0] for key in half}
        assert len(images) == 5
        assert len(images & {"1", "2", "3", "4"}) == 2
        assert len(half) == 2 * 2 + 3  # both patches of an image, or none
        assert half == training.choose_half(rows[::-1], ["drug"], 7)
        assert any(half != training.choose_half(rows, ["drug"], s) for s in range(5))

    def test_the_half_is_a_training_folder_with_as_many_steps(self, tmp_path):
        from omero_annotate_ai.processing.trainers import load_training_data

        ts = make_set(tmp_path)
        folder = tmp_path / "f"
        training.make_folder(ts, folder, "m", halve=True)
        everything = load_training_data(folder / "images")
        half = load_training_data(folder / "half")
        assert len(half.pairs("train")) == 3 and len(half.pairs("val")) == 1
        names = {image.name for image, _ in everything.pairs("train")}
        assert {image.name for image, _ in half.pairs("train")} < names
        first, second = training.runs(folder)
        assert (first.name, second.name) == ("half", "all")
        assert (
            "images_per_epoch=6" in first.args and "images_per_epoch=6" in second.args
        )


def model(score, /, half=None, before=None, images=(), **changes) -> ModelInfo:
    def counts(s, n=5):
        return None if s is None else {"images": n, **asdict(Score(*s))}

    record = {"images": list(images), "scoring": {"untrained": counts(before)}}
    created = "2026-12-21T10:00:00+00:00"
    info = ModelInfo(
        "m", None, created, 20, counts(score), counts(half), "0" * 64, record
    )
    return replace(info, **changes)


class TestWords:
    def test_the_sentence(self):
        assert training.sentence(model((91, 83, 6))) == (
            "On 5 test images: 83 of 91 objects found; 6 drawn, but not there."
        )
        none = replace(model((0, 0, 0)), score={"images": 0, **asdict(Score())})
        assert "nobody knows" in training.sentence(none)

    def test_half_of_the_images(self):
        words = training.advice(model((91, 83, 6), half=(91, 60, 20)), []).words
        assert (
            "With half of the images: 60 of 91 found. Twice as many images helped, so "
            "even more will probably help too."
        ) in words
        words = training.advice(model((91, 83, 6), half=(91, 82, 6)), []).words
        assert any("made no clear difference, so more of the same" in w for w in words)

    def test_whether_training_helped(self):
        def first(after, before):
            result = training.advice(model(after, before=before), [])
            return result.words[0], result.run

        assert first((91, 83, 6), (91, 40, 20)) == ("Training helped.", True)
        words, run = first((9, 8, 1), (9, 7, 1))
        assert "no clear difference" in words and run
        words, run = first((91, 40, 20), (91, 83, 6))
        assert "do not use it" in words and not run

    def test_a_model_that_finds_nothing_at_all_is_broken(self):
        def words(score, learned, before=(91, 50, 5)):
            info = model(score, before=before)
            info.record["scoring"]["learned"] = {
                "images": 5,
                **asdict(Score(*learned)),
            }
            result = training.advice(info, [])
            assert not result.run
            return result.words

        (broken,) = words((91, 0, 0), (88, 0, 0))
        assert "broken: it finds none of the 88 objects in 5 images it" in broken
        assert "some graphics cards compute wrongly" in broken
        (strange,) = words((91, 0, 3), (88, 80, 2))
        assert "In images it learned from it finds 80 of 88" in strange
        assert "broken" not in strange

    def test_the_verdict_is_the_same_for_every_page(self):
        def verdict(*args, **kwargs):
            return training.verdict(model(*args, **kwargs))

        assert verdict((91, 83, 6), before=(91, 40, 20)) == ("Training helped.", True)
        words, usable = verdict((91, 40, 20), before=(91, 83, 6))
        assert "worse than before training" in words and not usable
        words, usable = verdict((160, 0, 0), before=(160, 20, 0))
        assert "finds none" in words and not usable
        assert verdict((9, 8, 1)) == ("", True)  # nothing to compare with

    def test_a_broken_model_is_noticed_without_test_images(self):
        info = replace(model((0, 0, 0)), score={"images": 0, **asdict(Score())})
        assert training.advice(info, []).run
        info.record["scoring"]["learned"] = {"images": 5, **asdict(Score(9, 0, 0))}
        advice = training.advice(info, [])
        assert "broken" in advice.words[0] and not advice.run and not advice.outline

    def test_what_to_expect_gets_surer_with_more_objects(self):
        few = training.advice(model((9, 8, 1)), []).words[0]
        many = training.advice(model((910, 830, 60)), []).words[0]
        assert "miss 2 to 43 of every 100 objects" in few
        assert "miss 7 to 11 of every 100 objects" in many

    def test_offers_images_of_the_condition_it_does_worst_under(self):
        def image(drug, *score):
            return {
                "split": "test",
                "conditions": {"drug": drug},
                "score": asdict(Score(*score)),
            }

        images = [image("DMSO", 20, 20, 0)] * 2 + [image("Nutlin", 20, 8, 0)] * 2
        info = model((80, 56, 0), before=(80, 10, 0), images=images)
        rows = [
            Row(image_name="", annotation_id=str(i), well_metadata={"drug": drug})
            for i, drug in enumerate(("DMSO", "Nutlin", "Nutlin"))
        ]
        advice = training.advice(info, rows)
        assert advice.outline == ("1", "2") and not advice.run
        assert advice.outline_words == "Outline more images of Nutlin"
        # no range for all images: Nutlin is far outside it
        said = " ".join(advice.words)
        assert "misses most where drug is Nutlin: it found 16 of 40 objects" in said
        assert "come out too low there" in said and "of every 100" not in said
        advice = training.advice(info, rows[:1])
        assert (
            "All images of that condition in this set are outlined"
            in (advice.words[-1])
        )


class TestReading:
    def read(self, *lines, after=0):
        reading = training.Reading(after)
        for line in lines:
            reading.line(line)
        return reading

    def words(self, *lines):
        return self.read(*lines).words

    def test_what_cellpose_prints(self):
        """Lines of Cellpose 4.2.1.1, as the command line's log shows them."""
        download = " 12%|█▎        | 148M/1.15G [00:03<00:22, 46.2MB/s]"
        flows = " 33%|███▎      | 1/3 [00:00<00:00, 81.42it/s]"
        start = (
            "INFO cellpose.train: >>> n_epochs=100, n_train=6, n_test=1, bsize=256, "
            "batch_size=1, nimg_per_epoch=6"
        )
        step = (
            "INFO cellpose.train: {}, train_loss=0.9212, test_loss=0.8807, "
            "LR=0.000001, time {}s"
        )
        assert self.words(download) == "Downloading the model to start from: 12%"
        assert self.words(flows) == "Cellpose is starting"
        assert self.words(start) == "0% done"
        first = step.format(0, "8.25")
        assert self.words(start, first) == "1% done"
        assert self.read(start, first).left is None  # it also took what starting takes
        lines = start, first, step.format(5, "58.25")
        assert self.words(*lines) == "6% done"
        assert self.read(*lines).left == pytest.approx(94 * 10)
        assert self.read(*lines, after=1).left == pytest.approx(194 * 10)
        later = step.format(20, "508.25")  # it became slower
        assert self.read(*lines, later).left == pytest.approx(79 * 25)


class TestModels:
    def save(self, ts, content=b"weights", **changes) -> ModelInfo:
        import hashlib

        info = model((91, 83, 6), digest=hashlib.sha256(content).hexdigest(), **changes)
        path = ts.home / "m"
        path.write_bytes(content)
        model_files.save_model(training.folder_of_models(ts), path, info)
        return info

    def test_a_name_with_html_is_shown_as_it_is(self, qtbot, window, tmp_path):
        ts = make_set(tmp_path)
        name = '<img src="//evil/x">'
        self.save(ts, name=name)
        page = shown(qtbot, window, ts)
        labels = page.models.findChildren(QLabel)
        assert name in [label.text() for label in labels]
        assert all(
            label.textFormat() == Qt.TextFormat.PlainText
            for label in page.findChildren(QLabel)
        )

    def test_a_damaged_record_does_not_hide_the_others(self, tmp_path):
        ts = make_set(tmp_path)
        good = self.save(ts)
        self.save(ts, b"other", record={"images": [{"score": 3}]})
        self.save(ts, b"third", record={})
        assert [m.info for m in training.read(ts).models] == [good]

    def test_a_broken_model_offers_another_training(self, qtbot, window, tmp_path):
        ts = make_set(tmp_path, extra=2)
        learned = {"images": 5, **asdict(Score(9, 0, 0))}
        record = {"images": [], "scoring": {"learned": learned}}
        self.save(ts, record=record, score={"images": 2, **asdict(Score(9, 0, 0))})
        page = shown(qtbot, window, ts)
        assert "broken" in page.words.text()
        assert not visible(page, "more")
        assert page.again.property("primary") == "true"
        assert not visible(page, "run_all")

    def test_run_takes_the_model_that_is_shown(self, qtbot, window, tmp_path):
        ts = make_set(tmp_path)
        old = self.save(ts, created="2026-12-20T10:00:00+00:00")
        new = self.save(ts, b"newer")
        window.run_model = lambda ts, **kwargs: window.asked.append(kwargs)
        page = shown(qtbot, window, ts)
        page.run_all.click()
        page.show_model(next(m for m in page.facts.models if m.info == old))
        page.run_all.click()
        assert window.asked == [{"model": new.digest}, {"model": old.digest}]

    def test_delete_and_run(self, qtbot, window, tmp_path, monkeypatch):
        ts = make_set(tmp_path)
        self.save(ts)
        (model,) = training.model_files.local_models(training.folder_of_models(ts))
        (training.folder_of_models(ts) / f"{model.file_name}.found.zip").touch()
        window.run_model = lambda ts, model: window.asked.append("run")
        page = shown(qtbot, window, ts)
        assert page.run_all.property("primary") == "true"
        page.run_all.click()
        assert window.asked == ["run"]
        yes = QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, "question", lambda *a: yes)
        page.delete(page.facts.models[0])
        qtbot.waitUntil(lambda: page.facts.models == (), timeout=5000)
        assert list(training.folder_of_models(ts).iterdir()) == []
        assert visible(page, "form")


class TestMistakes:
    @pytest.fixture
    def shown_model(self, qtbot, window, tmp_path, trainer):
        """The result of a model with a mistake on both test images: it draws an
        object where there is none."""
        ts = make_set(tmp_path, learn=5)
        page = shown(qtbot, window, ts)
        page.train_button.click()
        trained(qtbot, page)
        return ts, page

    def test_shows_what_is_wrong_and_opens_it_there(self, qtbot, window, shown_model):
        ts, page = shown_model
        pictures = page.gallery.pictures
        assert len(pictures) == 2 and visible(page, "gallery_words")
        qtbot.waitUntil(lambda: all(p.drawing for p in pictures.values()), timeout=9000)
        (key, picture), _ = pictures.items()
        assert picture.words == "1 drawn, but not there"
        assert (len(picture.drawing.found), len(picture.drawing.missed)) == (1, 0)
        assert picture.grab().toImage().width() == picture.width()
        picture.click()
        asked = window.asked[-1]
        assert asked["review"] and asked["ids"] == [key]
        y, x = asked["at"][key]
        assert x >= 12  # in the object that is not there

    def test_outlines_changed_since_are_not_judged(self, qtbot, window, shown_model):
        ts, page = shown_model
        for key in page.gallery.pictures:
            path = mask_path(ts.bundle_dir, key)
            tifffile.imwrite(path, tifffile.imread(path) * 2)
        page = shown(qtbot, window, ts)
        states = [p for p in page.gallery.pictures.values()]
        qtbot.waitUntil(lambda: all("changed" in p.state for p in states), timeout=9000)
        assert not any(p.isEnabled() for p in states)

    def test_what_is_kept_of_the_mistakes(self):
        truth, found = np.zeros((2, 40, 60), np.uint16)
        truth[2:12, 2:12], truth[20:30, 2:12] = 3, 9
        found[2:12, 2:12], found[20:31, 30:51] = 5, 6
        kept = json.loads(json.dumps(training.mistakes_on(truth, found)))
        assert kept["missed"] == [9]
        (outline,) = kept["not_there"]
        assert sorted(map(tuple, outline)) == [(20, 30), (20, 50), (30, 30), (30, 50)]

    def test_most_mistakes_first_and_none_for_a_perfect_image(self):
        def image(key, missed, outlines=()):
            wrong = {"missed": missed, "not_there": list(outlines)}
            return {"annotation_id": key, "mask_digest": "", "mistakes": wrong}

        images = [image("a", [1]), image("b", []), image("c", [1, 2], [[[0, 0]]])]
        info = model((9, 6, 1), images=[*images, {"annotation_id": "old"}])
        assert [m.annotation_id for m in training.mistakes_of(info)] == ["c", "a"]
        assert training.mistakes_of(info)[0].words == "2 missed; 1 drawn, but not there"


def disc(shape, *centres, radius=6):
    y, x = np.indices(shape)
    mask = np.zeros(shape, np.uint16)
    for label, (cy, cx) in enumerate(centres, 1):
        mask[(y - cy) ** 2 + (x - cx) ** 2 <= radius**2] = label
    return mask


@pytest.fixture
def omero_training_set(omero_conn, omero_seed, tmp_path):
    """An outlined set of its own images on the Docker OMERO, removed afterwards."""
    from omero.gateway import DatasetWrapper
    from omero.model import DatasetI
    from omero.rtypes import rstring

    from omero_annotate_ai.annotators import ScriptedAnnotator
    from omero_annotate_ai.core.annotation_config import create_default_config
    from omero_annotate_ai.omero.omero_functions import delete_training_set
    from omero_annotate_ai.trainingset import TrainingSet
    from tests.omero_seed import _create_images

    dataset = DatasetWrapper(omero_conn, DatasetI())
    dataset._obj.name = rstring("oai_train_page")
    dataset.save()
    _create_images(omero_conn, dataset, "oai_train_page", 8)
    config = create_default_config()
    config.name = "Train page"
    config.omero.container_type = "dataset"
    config.omero.container_id = dataset.getId()
    config.training.train_n, config.training.validate_n = 5, 1
    config.training.test_n = 2
    ts = TrainingSet.create(config, omero_conn, home=tmp_path / "home")
    ts.annotate(
        ScriptedAnnotator(lambda p: disc(np.shape(p), (16, 16), (40, 40), (40, 64)))
    )
    try:
        yield ts
    finally:
        delete_training_set(omero_conn, ts.table_id, dry_run=False)
        omero_conn.deleteObjects(
            "Dataset",
            [dataset.getId()],
            deleteAnns=True,
            deleteChildren=True,
            wait=True,
        )


@pytest.mark.docker
@pytest.mark.integration
class TestOnOmero:
    def test_another_computer_gets_the_model_and_can_delete_it(
        self, qtbot, window, tmp_path, trainer, omero_training_set, monkeypatch
    ):
        ts = omero_training_set
        page = shown(qtbot, window, ts)
        assert page.facts.problem == ""
        page.train_button.click()
        trained(qtbot, page)
        (mine,) = page.facts.models
        assert mine.on_omero and mine.here

        # The same set on another computer: an own home folder.
        other = type(ts).open(ts.table_id, ts.conn, home=tmp_path / "elsewhere")
        page = shown(qtbot, window, other)
        (theirs,) = page.facts.models
        assert theirs.info == replace(mine.info, file_id=theirs.info.file_id)
        assert theirs.on_omero and not theirs.here
        assert page.title.text().startswith("On 2 test images: ")
        page.download(theirs)
        qtbot.waitUntil(lambda: page.facts.models[0].here, timeout=30000)
        path = training.folder_of_models(other) / theirs.info.file_name
        assert path.read_text() == "trained on 5"
        yes = QMessageBox.StandardButton.Yes
        monkeypatch.setattr(QMessageBox, "question", lambda *a: yes)
        page.delete(page.facts.models[0])
        qtbot.waitUntil(lambda: page.facts.models == (), timeout=30000)
        assert model_files.list_models(ts.conn, ts.table_id) == []
