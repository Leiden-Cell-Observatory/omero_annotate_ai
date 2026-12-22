"""Step 3, Train, with a stand-in for the models that is started like the real ones."""

import hashlib
import json
import sys
from dataclasses import asdict, replace
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from qtpy.QtWidgets import QMessageBox  # noqa: E402

from omero_annotate_ai.app import envs, training  # noqa: E402
from omero_annotate_ai.app.background import Awake  # noqa: E402
from omero_annotate_ai.app.models_dialog import ModelsDialog  # noqa: E402
from omero_annotate_ai.app.step_train import EXTRA, FOUND, MISSED, draw  # noqa: E402
from omero_annotate_ai.bundle import pixel_digest  # noqa: E402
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

def stand_in(trainer, version):
    def train(self, data, output_dir, **params):
        inspect.signature(trainer().train).bind(data, output_dir, **params)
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
        model.write_text(f"{params['epochs']} rounds on {images}")
        return trainers.TrainingResult(
            trainer.name, version, model, output_dir, params, data.root,
            {"device": "cpu", "left_out": [], "pretrained_digest": "0" * 64})

    return type("StandIn", (), {"train": train})

trainers.TRAINERS["cellpose"] = stand_in(trainers.CellposeTrainer, "4.2.1.1")
trainers.TRAINERS["microsam2"] = stand_in(trainers.MicroSam2Trainer, "2.0.2")
sys.exit(cli.main(sys.argv[4:]))
'''


class Models:
    """The model processes. The untrained model finds nothing, one trained on fewer
    than 6 images also labels something that is not there."""

    def __init__(self):
        self.asked = []
        self.released = 0
        self.starting = ""

    def available(self, model):
        return True

    def embed(self, *_):
        pass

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
def models():
    return Models()


@pytest.fixture(autouse=True)
def computer(monkeypatch):
    """One with an NVIDIA graphics card and Cellpose, that may go to sleep."""
    monkeypatch.setattr(envs, "has_nvidia", lambda: True)
    monkeypatch.setattr(envs, "processor_only", lambda model: False)
    monkeypatch.setattr(envs, "prefix", lambda model: Path(sys.prefix))
    monkeypatch.setattr(Awake, "command", lambda self: ["true"])


@pytest.fixture
def answer(monkeypatch):
    """``answer("Yes")`` to every question from now on; gives what was asked."""

    def give(name):
        asked, button = [], getattr(QMessageBox.StandardButton, name)
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: asked.append(a[2]) or button
        )
        return asked

    return give


@pytest.fixture
def trainer(tmp_path, monkeypatch):
    """Train with the stand-in; call it with "wait" or "fail" to do that."""
    script = tmp_path / "trainer.py"
    script.write_text(TRAINER)
    mode, real = ["train"], training.arguments
    monkeypatch.setattr(
        training, "arguments", lambda folder: [str(script), mode[0], *real(folder)]
    )
    return lambda how: mode.__setitem__(0, how)


def make_set(tmp_path, learn=6, check=1, test=3, *, extra=0, done=None):
    """A local set in two conditions, labelled (the first ``done`` images)."""
    config, source, omero = omero_set(tmp_path, n_images=learn + check + test + extra)
    config.name, config.storage = "Organoids", "local"
    config.split.seed = 7
    counts = config.training
    counts.train_n, counts.validate_n, counts.test_n = learn + extra, check, test
    ts = create_set(config, source, omero, tmp_path / "home")
    for i, row in enumerate(ts.rows):
        row.well_metadata = {"drug": "DMSO" if i % 2 else "Nutlin"}
    ts.save_local_table()
    annotate(ts, limit=done if done is not None else learn + check + test)
    return ts


@pytest.fixture
def opened(qtbot, panel):
    """Opens step 3 of a training set, once it is read."""

    def go(ts):
        panel.use_set(ts)
        panel.go_to("train")
        step = panel.step
        qtbot.waitUntil(lambda: step.facts is not None, timeout=10000)
        assert step.isVisibleTo(panel)
        return step

    return go


def trained(qtbot, step) -> None:
    qtbot.waitUntil(lambda: not step.busy and step.model is not None, timeout=60000)


def halfway(qtbot, step) -> None:
    """Wait until the stand-in has told how far it is."""
    qtbot.waitUntil(lambda: step.bar.value() == 6, timeout=30000)


class TestReady:
    def test_too_few_images_offers_those_to_label(self, qtbot, panel, tmp_path, opened):
        ts = make_set(tmp_path, done=0)
        annotate(ts, limit=3)
        learn, check = (
            sum(r.processed and r.category == c for r in ts.rows)
            for c in ("training", "validation")
        )
        more = 5 - learn + 1 - check
        step = opened(ts)
        assert step.note.text() == (
            f"Label {more} more images first: there are too few labelled images to "
            "train with."
        )
        assert not step.train_button.isEnabled()
        step.label.click()
        assert panel.at == "label"
        assert panel.step.list.topLevelItemCount() == more
        qtbot.waitUntil(lambda: panel.step.image is not None, timeout=5000)

    def test_a_set_that_is_too_small(self, tmp_path, opened):
        step = opened(make_set(tmp_path, check=0))
        assert "This training set is too small to train with." in step.note.text()
        assert step.label.isHidden() and not step.train_button.isEnabled()

    def test_refuses_what_the_app_cannot_train_on(self, tmp_path):
        ts = make_set(tmp_path)
        ts._config.sampling.input_channels = [0, 1]
        assert "one channel" in training.read(ts).problem
        ts._config.sampling.input_channels = [0]
        ts._config.sampling.volumetric = True
        assert "3D" in training.read(ts).problem

    @pytest.mark.parametrize(
        ("test", "words"),
        [(0, "No test image is labelled, so the model cannot be tested."), (3, "")],
    )
    def test_what_the_images_are_for(self, tmp_path, opened, test, words):
        step = opened(make_set(tmp_path, test=test))
        assert step.about.text() == (
            "1. The model learns from your labels.\n"
            "2. It is tested on images it has not seen.\n"
            "3. Use it in step 2 to label faster, or in step 4 on all images."
        )
        items = [step.images.topLevelItem(i) for i in range(7 + test)]
        assert sorted(i.text(1) for i in items) == sorted(
            6 * ["learning"] + ["checking"] + test * ["testing"]
        )
        assert step.note.text() == words and step.train_button.isEnabled()

    @pytest.mark.parametrize(
        ("platform", "nvidia", "wrong", "words"),
        [
            ("linux", False, False, "This computer has no NVIDIA graphics card."),
            ("darwin", False, False, "does not use the graphics chip of a Mac"),
            ("win32", True, True, "gave wrong results on the graphics card"),
        ],
    )
    def test_says_why_training_here_is_slow(
        self, tmp_path, monkeypatch, platform, nvidia, wrong, words
    ):
        ts = make_set(tmp_path)
        monkeypatch.setattr(training.sys, "platform", platform)
        monkeypatch.setattr(envs, "has_nvidia", lambda: nvidia)
        monkeypatch.setattr(envs, "processor_only", lambda model: wrong)
        assert words in training.read(ts).no_gpu

    def test_without_a_graphics_card_it_can_still_train(
        self, tmp_path, opened, monkeypatch
    ):
        monkeypatch.setattr(envs, "has_nvidia", lambda: False)
        step = opened(make_set(tmp_path))
        assert step.note.text().endswith("Training works, but takes hours.")
        assert step.train_button.isEnabled()

    def test_without_cellpose_it_can_be_added(
        self, qtbot, panel, tmp_path, opened, monkeypatch
    ):
        monkeypatch.setattr(envs, "prefix", lambda model: None)
        step = opened(make_set(tmp_path))
        assert step.note.text() == "Cellpose 4 is not on this computer yet."
        assert not step.train_button.isEnabled()
        step.install.click()
        dialog = panel.findChild(ModelsDialog)
        monkeypatch.setattr(envs, "prefix", lambda model: Path(sys.prefix))
        dialog.close()  # added meanwhile: the step sees it
        qtbot.waitUntil(step.train_button.isEnabled, timeout=5000)
        assert step.install.isHidden()


class TestTraining:
    def test_trains_tests_and_keeps_the_model(
        self, qtbot, panel, tmp_path, opened, trainer
    ):
        """The untrained model is tested with the same settings."""
        ts = make_set(tmp_path)
        step = opened(ts)
        step.train_button.click()
        assert step.busy and not step.stop.isHidden() and step.train_button.isHidden()
        trained(qtbot, step)
        assert step.said.text().startswith(
            "On 3 test images the model found 3 of the 3 objects you labelled, and 0 "
            "that you did not label."
        )
        info = step.model.info
        assert (info.name, info.trained_on) == ("Organoids 1", 6)
        path = ts.bundle_dir / "models" / info.file_name
        assert path.read_text() == "100 rounds on 6"
        # nothing else stays, and the app's own models gave up their memory first
        assert not training.folder_here(ts).exists()
        assert panel.models.released == 2
        assert "Cellpose training" in (ts.bundle_dir / "training.log").read_text()

        asked = panel.models.asked
        # untrained and trained on 3 images; trained also on 5 it learned from
        assert [p["own_model"] for _, p in asked] == [False] * 3 + [True] * 8
        assert len({str({**p, "own_model": None}) for _, p in asked}) == 1
        before = {"images": 3, "truth": 3, "matched": 0, "extra": 0}
        assert training.untrained(info) == before
        scoring = info.record["scoring"]
        assert scoring["params"] == training.Recipe("cellpose4").settings
        assert scoring["learned"]["images"] == 5
        assert scoring["model"] == "cellpose4:model version=4.2.1.1 device=cpu"
        # what "before training" means: the model the training started from
        params = info.record["training"]["params"]
        assert params["pretrained_model"] == scoring["params"]["variant"]

        step.run_all.click()
        assert panel.at == "run"

    def test_another_model_from_there_and_then_in_step_2(
        self, qtbot, panel, tmp_path, opened, trainer
    ):
        ts = make_set(tmp_path, extra=2)
        step = opened(ts)
        step.family.setCurrentIndex(step.family.findData("microsam"))
        assert step.start_from.itemText(0) == "hvit_t_cells"
        step.rounds.setValue(3)
        step.train_button.click()
        trained(qtbot, step)
        params = step.model.info.record["training"]["params"]
        assert (params["pretrained_model"], params["epochs"]) == ("hvit_t_cells", 3)
        assert {model for model, _ in panel.models.asked} == {"microsam"}

        step.other.click()  # train that one further
        step.family.setCurrentIndex(step.family.findData("microsam"))
        step.start_from.setCurrentIndex(step.start_from.findText("Organoids 1"))
        step.train_button.click()
        qtbot.waitUntil(lambda: step.models.topLevelItemCount() == 2, timeout=60000)
        # before training, it was as good as the one it started from
        info = step.model.info
        assert info.name == "Organoids 2" and "no clear difference" in step.said.text()

        step.more.click()
        assert panel.at == "label"
        wanted = str(ts.bundle_dir / "models" / info.file_name)
        label = panel.step
        qtbot.waitUntil(lambda: label.asking.model == wanted, timeout=5000)
        assert label.model_panel.model.currentText() == "Organoids 2"

    def test_stop_says_what_is_lost_and_keeps_nothing(
        self, qtbot, tmp_path, opened, trainer, answer
    ):
        trainer("wait")
        ts = make_set(tmp_path)
        step = opened(ts)
        step.train_button.click()
        halfway(qtbot, step)
        assert step.stage.text() == "Training on 6 images"
        words = step.how_far.text()  # 5 rounds took a minute, and 94 are left
        assert words.startswith("6% done. About 19 minutes left, ready ")
        assert words.endswith(". Keep the app open.")

        job = step.training
        step._since -= 80 * 60
        asked = answer("No")
        step.stop.click()
        assert asked == ["The 1 h 20 min of training so far are lost. Stop anyway?"]
        assert job.running
        answer("Yes")
        step.stop.click()
        qtbot.waitUntil(lambda: not step.busy, timeout=10000)
        assert not job.running and step.model is None
        assert model_files.local_models(training.folder_of_models(ts)) == []
        assert step.train_button.text() == "Train"

    def test_leaving_and_closing_ask_first(
        self, qtbot, panel, tmp_path, opened, trainer, answer
    ):
        trainer("wait")
        step = opened(make_set(tmp_path))
        step.train_button.click()
        halfway(qtbot, step)
        job, asked = step.training, answer("No")
        panel.buttons["label"].click()
        assert not panel.may_close()
        assert len(asked) == 2 and all("training so far are lost" in a for a in asked)
        assert job.running and panel.step is step
        answer("Yes")
        panel.buttons["label"].click()
        assert panel.at == "label" and not job.running

    def test_the_computer_stays_awake_until_it_ends(
        self, qtbot, tmp_path, opened, trainer, monkeypatch, answer
    ):
        told = []
        monkeypatch.setattr(Awake, "start", lambda self: told.append("on") or True)
        monkeypatch.setattr(Awake, "stop", lambda self: told.append("off"))
        trainer("wait")
        step = opened(make_set(tmp_path))
        step.train_button.click()
        assert told == ["on"]
        answer("Yes")
        step.stop.click()
        qtbot.waitUntil(lambda: not step.busy, timeout=10000)
        assert told == ["on", "off"]

    def test_no_training_while_a_model_runs_on_all_images(
        self, panel, tmp_path, opened
    ):
        step = opened(make_set(tmp_path))
        panel.job = Mock(words=lambda: "Running on Organoids")
        step.train_button.click()
        panel.job = None
        assert not step.busy
        assert "Wait until that is done" in panel.message.text.text()

    def test_a_failure_is_told_with_details(
        self, qtbot, panel, tmp_path, opened, trainer
    ):
        trainer("fail")
        step = opened(make_set(tmp_path))
        step.train_button.click()
        qtbot.waitUntil(lambda: not step.busy, timeout=30000)
        assert "No training image has 1 or more" in panel.message.text.text()
        assert "train_loss" in panel.message.details
        assert step.train_button.text() == "Train" and step.train_button.isEnabled()

    @pytest.mark.parametrize("how", ["fails", "stopped"])
    def test_a_finished_training_outlives_a_failed_test(
        self, qtbot, panel, tmp_path, opened, trainer, how
    ):
        """Hours of training are not thrown away because the last minute went wrong."""
        ts = make_set(tmp_path)
        step = opened(ts)
        propose = panel.models.propose

        def broken(*args):
            if how == "fails":
                raise MemoryError("no memory left")
            step.cancel()
            return propose(*args)

        panel.models.propose = broken
        step.train_button.click()
        qtbot.waitUntil(lambda: not step.busy, timeout=60000)
        assert step.model is None
        assert step.train_button.text() == "Test the trained model"

        panel.models.propose = propose
        step = opened(ts)  # also after a restart of the app
        step.train_button.click()
        trained(qtbot, step)
        assert "found 3 of the 3 objects" in step.said.text()
        assert not training.folder_here(ts).exists()

    @pytest.mark.parametrize(
        ("source", "busy", "stays"),
        [("omero", "", False), ("omero", "Training.", True), ("zarr", "", True)],
    )
    def test_another_login_leaves_a_set_with_images_on_omero(
        self, panel, tmp_path, opened, source, busy, stays
    ):
        """Also one kept on this computer, but never a training."""
        ts = make_set(tmp_path)
        ts._config.zarr.uris = ["https://example.org/a.zarr"]
        ts._config.source = source
        step = opened(ts)
        step.busy = busy
        panel.set_connection(None, "")
        assert (panel.step is step) == stays

    def test_a_lost_connection_costs_no_training(
        self, qtbot, panel, tmp_path, opened, trainer, monkeypatch
    ):
        ts = make_set(tmp_path)
        step = opened(ts)
        on_omero, works = [], []

        def attach(conn, table_id, path, info, *, progress):
            if not works:
                raise ConnectionError("gone")
            progress(1, 2)
            on_omero.append(info)

        monkeypatch.setattr(model_files, "attach", attach)
        monkeypatch.setattr(model_files, "list_models", lambda *a: list(on_omero))
        monkeypatch.setattr(ts, "refresh", lambda: None)
        real = training.make_folder

        def as_omero_set(*args):  # exported from the folder, then on OMERO
            images = real(*args)
            monkeypatch.setattr(type(ts), "is_local", property(lambda _: False))
            return images

        monkeypatch.setattr(training, "make_folder", as_omero_set)
        step.train_button.click()
        trained(qtbot, step)
        assert "found 3 of the 3 objects" in step.said.text()
        assert "save the model on OMERO" in panel.message.text.text()
        assert "only on this computer, not on OMERO yet" in step.said.text()
        works.append(True)
        step.attach.click()
        qtbot.waitUntil(lambda: step.model.on_omero, timeout=10000)
        assert step.attach.isHidden() and len(on_omero) == 1


TRAINING = {"trainer": "cellpose", "version": "4.2.1.1", "params": {"epochs": 100}}


def model(score, /, before=None, images=(), **changes) -> ModelInfo:
    def counts(s, n=5):
        return None if s is None else {"images": n, **asdict(Score(*s))}

    record = {
        "images": list(images),
        "scoring": {"untrained": counts(before)},
        "training": TRAINING,
    }
    created = "2026-12-21T10:00:00+00:00"
    info = ModelInfo("m", None, created, 20, counts(score), "0" * 64, record)
    return replace(info, **changes)


class TestWords:
    def test_the_sentence(self):
        assert training.sentence(model((91, 83, 6))) == (
            "On 5 test images the model found 83 of the 91 objects you labelled, and 6 "
            "that you did not label."
        )
        none = replace(model((0, 0, 0)), score={"images": 0, **asdict(Score())})
        assert "nobody knows" in training.sentence(none)

    @pytest.mark.parametrize(
        ("after", "before", "words", "usable"),
        [
            ((91, 83, 6), (91, 40, 20), "Training helped.", True),
            ((9, 8, 1), (9, 7, 1), "no clear difference", True),
            ((91, 40, 20), (91, 83, 6), "do not use it", False),
            ((160, 0, 0), (160, 20, 0), "finds none", False),
        ],
    )
    def test_whether_training_helped(self, after, before, words, usable):
        info = model(after, before=before)
        said, may = training.verdict(info)
        assert words in said and may == usable
        advice = training.advice(info, [])  # step 4 has the verdict, step 3 this
        assert advice.words.startswith(said) and advice.usable == usable

    @pytest.mark.parametrize("images", [0, 5])
    def test_one_that_does_not_find_what_it_learned_from_is_broken(self, images):
        """Also when there are no test images."""
        score = Score(91, 0, 0) if images else Score()
        info = replace(model((0, 0, 0)), score={"images": images, **asdict(score)})
        assert "broken" not in training.verdict(info)[0]
        info.record["scoring"]["learned"] = {"images": 5, **asdict(Score(88, 0, 0))}
        words, usable = training.verdict(info)
        assert words.startswith("This model is broken") and not usable

    def test_what_to_expect_gets_surer_with_more_objects(self):
        few = training.advice(model((9, 8, 1)), []).words
        many = training.advice(model((910, 830, 60)), []).words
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
        assert advice.label == ("1", "2", "0")
        # no range for all images: Nutlin is far outside it
        assert "drug is Nutlin: it found 16 of 40 objects" in advice.words
        assert "of every 100" not in advice.words


class TestReading:
    def test_what_cellpose_prints(self):
        """Lines of Cellpose 4.2.1.1, as the command line's log shows them."""

        def read(*lines):
            reading = training.Reading()
            for line in lines:
                reading.line(line)
            return reading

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
        assert read(download).words == "Downloading the model to start from: 12%"
        assert read(flows).words == "The training is starting"
        assert read(start).words == "0% done"
        first = step.format(0, "8.25")
        assert read(start, first).words == "1% done"
        assert read(start, first).left is None  # it also took what starting takes
        lines = start, first, step.format(5, "58.25")
        assert read(*lines).words == "6% done"
        assert read(*lines).left == pytest.approx(94 * 10)
        later = step.format(20, "508.25")  # it became slower
        assert read(*lines, later).left == pytest.approx(79 * 25)
        assert read(*lines).errors == [(1, 0.9212, 0.8807), (6, 0.9212, 0.8807)]

    def test_what_micro_sam_prints(self):
        reading = training.Reading()
        reading.line("Epoch 0:   4%|▍         | 12/300 [01:00<24:00,  5.00s/it]")
        assert (reading.words, reading.left) == ("4% done", 24 * 60)
        for steps in (100, 101):
            reading.line(
                "Epoch 1: average [s/it]: 5.1, current metric: 0.07, best metric: 0.07: "
                f" 33%|███▎      | {steps}/300 [08:20<1:16:40,  5.00s/it]"
            )
        assert reading.left == 76 * 60 + 40
        assert reading.errors == [(1, None, 0.07)]


class TestModelsOfASet:
    def save(self, ts, content=b"weights", **changes) -> ModelInfo:
        digest = hashlib.sha256(content).hexdigest()
        info = model((91, 83, 6), digest=digest, **changes)
        path = ts.home / "m"
        path.write_bytes(content)
        model_files.save_model(training.folder_of_models(ts), path, info)
        return info

    def test_a_damaged_record_does_not_hide_the_others(self, tmp_path):
        ts = make_set(tmp_path)
        good = self.save(ts)
        self.save(ts, b"other", record={"images": [{"score": 3}]})
        self.save(ts, b"third", record={})
        assert [m.info for m in training.read(ts).models] == [good]

    def test_the_newest_counts(self, tmp_path, opened):
        ts = make_set(tmp_path)
        new = self.save(ts, b"newer")
        self.save(ts, created="2026-12-20T10:00:00+00:00")
        assert opened(ts).model.info == new

    def test_a_broken_model_cannot_run(self, tmp_path, opened):
        ts = make_set(tmp_path, extra=2)
        learned = {"images": 5, **asdict(Score(9, 0, 0))}
        scoring = {"learned": learned}
        record = {"images": [], "scoring": scoring, "training": TRAINING}
        self.save(ts, record=record, score={"images": 2, **asdict(Score(9, 0, 0))})
        step = opened(ts)
        assert "broken" in step.said.text()
        assert not step.run_all.isEnabled()
        assert step.more.text() == "Label more images"  # not with this one
        step.other.click()
        assert step.train_button.isEnabled()


class TestMistakes:
    def test_every_test_image_with_what_is_wrong(
        self, qtbot, panel, tmp_path, opened, trainer
    ):
        """This model labels something that is not there."""
        ts = make_set(tmp_path, learn=5, test=2)
        step = opened(ts)
        step.train_button.click()
        trained(qtbot, step)
        items = [step.mistakes.topLevelItem(i) for i in range(2)]
        assert [item.text(1) for item in items] == ["1 extra"] * 2
        assert sorted(item.text(0) for item in items) == sorted(
            r.image_name for r in ts.rows if r.category == "test"
        )
        layers = panel.viewer.napari.layers  # the first one is open
        qtbot.waitUntil(lambda: EXTRA in layers, timeout=5000)
        assert np.asarray(layers[FOUND].data).all()
        assert not np.asarray(layers[MISSED].data).any()
        extra = np.asarray(layers[EXTRA].data)
        assert extra[:, 12:].all() and not extra[:, :12].any()

    def test_labels_changed_since_are_not_judged(self):
        labels = np.zeros((8, 8), np.uint32)
        labels[:2], labels[4:6] = 1, 2
        wrong = training.Mistakes("a", pixel_digest(labels), (2,), ())
        found, missed = (draw(wrong, labels)[name][0] for name in (FOUND, MISSED))
        assert found[0, 0] and not found[4, 0] and missed[4, 0]
        labels[7, 7] = 3
        assert not draw(wrong, labels)[MISSED][0].any()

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
        assert training.mistakes_of(info)[0].words == "2 missed, 1 extra"


def disc(shape, *centres, radius=6):
    y, x = np.indices(shape)
    mask = np.zeros(shape, np.uint16)
    for label, (cy, cx) in enumerate(centres, 1):
        mask[(y - cy) ** 2 + (x - cx) ** 2 <= radius**2] = label
    return mask


@pytest.fixture
def omero_training_set(omero_conn, omero_seed, tmp_path):
    """A labelled set of its own images on the Docker OMERO, removed afterwards."""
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
    def test_another_computer_gets_the_model(
        self, qtbot, tmp_path, opened, trainer, omero_training_set
    ):
        ts = omero_training_set
        step = opened(ts)
        assert step.facts.problem == ""
        step.train_button.click()
        trained(qtbot, step)
        mine = step.model
        assert mine.on_omero and mine.here

        # The same set on another computer: an own home folder.
        other = type(ts).open(ts.table_id, ts.conn, home=tmp_path / "elsewhere")
        step = opened(other)
        theirs = step.model
        assert theirs.info == replace(mine.info, file_id=theirs.info.file_id)
        assert theirs.on_omero and not theirs.here
        assert step.said.text().startswith("On 2 test images the model found ")
