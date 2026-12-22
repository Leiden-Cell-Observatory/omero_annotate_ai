"""Step 4, Run on all images: the steps of a run, what is on screen, and saving the
labels and measurements. The model is a stand-in, in a process like the real one."""

import sys
import threading
from collections import deque
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip("napari")
pytest.importorskip("pytestqt")
pytest.importorskip("appose")

from napari.components import ViewerModel  # noqa: E402
from qtpy.QtWidgets import QFileDialog, QMessageBox  # noqa: E402

from omero_annotate_ai import claims  # noqa: E402
from omero_annotate_ai.app import (  # noqa: E402
    envs,
    run_job,
    run_model,
    save_results,
    step_run,
)
from omero_annotate_ai.app.background import Awake, duration, ready_at  # noqa: E402
from omero_annotate_ai.app.models import (  # noqa: E402
    ModelError,
    ModelWorkers,
    Scripts,
)
from omero_annotate_ai.app.panel import Panel  # noqa: E402
from omero_annotate_ai.app.run_job import interrupted  # noqa: E402
from omero_annotate_ai.app.viewer import read_pixels  # noqa: E402
from omero_annotate_ai.errors import ConfigError, ConnectionFailed  # noqa: E402
from omero_annotate_ai.omero import model_files  # noqa: E402
from omero_annotate_ai.processing.model_record import (  # noqa: E402
    ModelInfo,
    file_sha256,
)
from omero_annotate_ai.rows import checked_by_person, unchecked  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.fakes import (  # noqa: E402
    annotate,
    create_set,
    omero_set,
    plate_uris,
    reopen,
)

pytestmark = pytest.mark.napari

# Outlines the plane as one object, or none where the pixels are 99; fails at 66. Every
# call is noted next to the model's file: the image and the settings.
STANDIN = {
    "cellpose4": Scripts(
        "",
        {
            "run": """
value = int(image.ndarray().max())
with open(own_model + ".log", "a") as log:
    log.write(f"{value} {diameter:g}" + chr(10))
if value == 66:
    raise ValueError("this image is too odd")
labels.ndarray()[:] = 0 if value == 99 else value
"""
        },
    )
}


@pytest.fixture(autouse=True)
def quick(monkeypatch):
    """No sleep inhibitor and no waiting in the tests; Cellpose is installed."""
    monkeypatch.setattr(Awake, "command", lambda self: ["true"])
    monkeypatch.setattr(run_job, "QUIET", 0.0)
    monkeypatch.setattr(envs, "prefix", lambda _: Path(sys.prefix))


@pytest.fixture
def workers():
    w = ModelWorkers(lambda _: Path(sys.prefix), STANDIN)
    yield w
    w.close()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A set on 3 of the 10 images of a plate, labelled by hand, with a trained model.

    Images 1-5 are DMSO, the others Nutlin. ``make(storage=...)`` makes it.
    """

    def make(
        storage="local", n=10, outlined=3, patches=False, values=None, stack=False
    ):
        config, source, omero = omero_set(tmp_path, n_images=n)
        config.storage = storage
        config.split.seed = 3
        if patches:
            config.sampling.patches = {"per_image": 1, "width": 8, "height": 8}
        for image, value in (values or {}).items():
            source.arrays[image][:] = value
        if stack:  # each slice has its own row of pixels
            config.projection = "max"
            for i in source.arrays:
                source.arrays[i] = np.zeros((1, 1, 3, 16, 16), np.uint16)
                source.arrays[i][0, 0, range(3), range(3)] = i
        config.training.train_n = outlined

        drugs = {
            i: {"drug": "DMSO" if i <= n // 2 else "Nutlin"} for i in source.arrays
        }
        monkeypatch.setattr(TrainingSet, "get_image_uris", plate_uris(drugs))
        ts = create_set(
            config,
            source,
            omero,
            tmp_path / "home",
            images=[source.get_image(i) for i in range(1, outlined + 1)],
        )
        for row in ts.rows:
            row.well_metadata = {"drug": "DMSO"}
        annotate(ts)
        info = train(ts)
        if storage == "omero":
            monkeypatch.setattr(model_files, "list_models", lambda conn, table: [info])
            monkeypatch.setattr(
                model_files,
                "fetch",
                lambda conn, table, info, folder, progress: (
                    ts.bundle_dir / "models" / info.file_name
                ),
            )
        return SimpleNamespace(ts=ts, source=source, omero=omero, info=info, n=n)

    return make


def score(truth, matched, extra=0, images=1) -> dict[str, int]:
    return {"images": images, "truth": truth, "matched": matched, "extra": extra}


def train(
    ts,
    name="Nuclei",
    weights=b"weights",
    day=21,
    counts=None,
    tests=(),
    **changes,
) -> ModelInfo:
    """A model file with its record, as step 3 leaves them; ``tests`` are more
    test images, as (drug, truth, matched, extra)."""
    folder = ts.bundle_dir / "models"
    folder.mkdir(exist_ok=True)
    trained = folder / "new"
    trained.write_bytes(weights)
    record = {
        "set": {"trained_channels": [0]},
        "training": {
            "trainer": "cellpose",
            "version": "4.2.1.1",
            "params": {"normalize": True},
        },
        "scoring": {"params": {"variant": "cpsam_v2", "diameter": 31.0}},
        "images": [
            {
                "annotation_id": r.annotation_id,
                "image": r.image_uri,
                "split": "test" if i == 2 else "training",
                "used": True,
                "conditions": dict(r.well_metadata),
                "mask_digest": r.mask_digest,
                **({"score": {"truth": 9, "matched": 8, "extra": 1}} if i == 2 else {}),
            }
            for i, r in enumerate(ts.units())
        ]
        + [
            {
                "annotation_id": f"test{i}",
                "image": f"test{i}",
                "split": "test",
                "used": True,
                "conditions": {"drug": drug},
                "mask_digest": "",
                "score": {"truth": truth, "matched": matched, "extra": extra},
            }
            for i, (drug, truth, matched, extra) in enumerate(tests)
        ],
        **changes,
    }
    info = ModelInfo(
        name=name,
        file_id=None,
        created=f"2026-12-{day}T10:00:00+00:00",
        trained_on=2,
        score=counts or score(9, 8, 1),
        digest=file_sha256(trained),
        record=record,
    )
    trained.rename(folder / info.file_name)
    (folder / f"{info.file_name}.json").write_text(info.to_json(), encoding="utf-8")
    return info


def model_path(lab):
    return lab.ts.bundle_dir / "models" / lab.info.file_name


def calls(lab) -> list[str]:
    """Pixel value (the image ID) and diameter of every image the model was run on."""
    log = Path(f"{model_path(lab)}.log")
    return log.read_text().splitlines() if log.exists() else []


def planned(lab) -> TrainingSet:
    settings = run_model.run_settings(lab.info, lab.ts.config)
    return run_model.plan(lab.ts, settings, [])


def run_all(run, limit=None):
    """Every step one after the other, as the job does; ``limit`` images."""
    run.start()
    while run.copying:
        run.copy_next()
    made = 0
    while run.todo and made != limit:
        item = run.load()
        if item is None:
            continue
        try:
            run.outline(item)
        except ModelError as error:
            run.give_back(item, error)
        else:
            run.save(item)
            made += 1
    run.end(stopped=bool(run.todo))


def make_run(lab, workers, target=None, **kwargs):
    target = target or planned(lab)
    settings = target.config.own_extension()["run"]
    return run_model.Run(target, lab.ts, settings, model_path(lab), workers, **kwargs)


class TestAllImagesConfig:
    def test_same_images_read_the_same_way_in_a_set_of_its_own(self, lab):
        lab = lab()
        before = lab.ts.config.to_yaml()
        config = run_model.all_images_config(lab.ts)
        assert config.name == "fake_set, all images"
        assert config.training.segment_all and config.training.train_fraction == 1.0
        assert config.omero.container_id == lab.ts.config.omero.container_id
        assert config.sampling == lab.ts.config.sampling
        assert config.split.seed == 3
        assert config.sessions == [] and config.identity.local_uuid is None
        own = config.own_extension()
        assert own == {"outlined_in": lab.ts.config.identity.local_uuid}
        assert lab.ts.config.to_yaml() == before

    def test_whole_images_also_when_the_first_set_has_patches(self, lab):
        config = run_model.all_images_config(lab(patches=True).ts)
        assert config.sampling.patches is None

    def test_a_name_in_use_is_not_used_again(self, lab):
        lab = lab()
        settings = run_model.run_settings(lab.info, lab.ts.config)
        target = run_model.plan(lab.ts, settings, ["fake_set, all images"])
        assert target.name == "fake_set, all images 2"

    def test_planning_writes_nothing(self, lab):
        lab = lab("omero")
        tables, folders = len(lab.omero.tables), set(lab.ts.home.glob("*/*"))
        target = planned(lab)
        assert len(target.rows) == 10 and run_model.is_planned(target)
        run_model.forget_plan(target)
        assert len(lab.omero.tables) == tables
        assert set(lab.ts.home.glob("*/*")) == folders


class TestSettings:
    def test_the_settings_the_model_was_tested_with(self, lab):
        lab = lab()
        settings = run_model.run_settings(lab.info, lab.ts.config)
        assert settings["params"]["diameter"] == 31.0
        assert settings["params"]["flow_threshold"] == 0.4  # not in this old record
        assert settings["family"] == "cellpose4" and settings["channel"] == 0

    def test_a_family_with_one_version_is_found_by_its_name(self, lab, monkeypatch):
        lab = lab()
        trained = {"trainer": "microsam2", "version": "2.0.2", "params": {}}
        info = train(lab.ts, weights=b"other", training=trained)
        settings = run_model.run_settings(info, lab.ts.config)
        assert settings["family"] == "microsam"

    @pytest.mark.parametrize(
        ("changes", "words"),
        [
            (
                {"training": {"trainer": "biapy", "version": "3", "params": {}}},
                "cannot run",
            ),
            (
                {
                    "training": {
                        "trainer": "cellpose",
                        "version": "4.2",
                        "params": {"normalize": False},
                    }
                },
                "normalised beforehand",
            ),
            ({"set": {"trained_channels": [0, 1]}}, "one channel"),
            ({"set": {"trained_channels": [1]}}, "one channel"),
        ],
    )
    def test_a_model_the_app_would_run_wrongly_is_refused(self, lab, changes, words):
        lab = lab()
        info = train(lab.ts, weights=b"other", **changes)
        with pytest.raises(ModelError, match=words):
            run_model.run_settings(info, lab.ts.config)


@pytest.mark.parametrize("storage", ["local", "omero"])
class TestRun:
    def test_hand_outlines_are_copied_and_the_model_does_the_rest(
        self, lab, workers, storage
    ):
        lab = lab(storage)
        run = make_run(lab, workers)
        run_all(run)
        target = run.target
        assert all(r.processed for r in target.rows) and run.failed == {}
        hand, model = target.config.sessions
        assert (hand.tool, hand.model, hand.n_annotated) == ("external tool", None, 3)
        assert model.tool.startswith("Cellpose") and model.n_annotated == 7
        assert model.model == lab.info.file_name
        by_model = [r for r in target.rows if r.session == model.id]
        assert {r.image_id for r in by_model} == set(range(4, 11))
        assert all(
            r.segmented_with.startswith(f"cellpose4:{lab.info.file_name} diameter=31")
            for r in by_model
        )
        checked = checked_by_person(target.config, target.history.checked())
        assert {r.image_id for r in target.rows if checked(r)} == {1, 2, 3}
        assert len(unchecked(target.rows, target.config, target.history.checked())) == 7
        assert sorted(calls(lab)) == sorted(f"{i} 31" for i in range(4, 11))

    def test_a_run_that_was_stopped_goes_on_and_makes_nothing_twice(
        self, lab, workers, storage
    ):
        lab = lab(storage)
        run = make_run(lab, workers)
        run_all(run, limit=4)
        assert sum(r.processed for r in run.target.rows) == 7
        assert run.target.config.sessions[-1].status == "interrupted"
        uploads = len(lab.omero.labels)

        (earlier,) = run_model.earlier_runs(lab.ts)
        assert earlier.digest == lab.info.digest
        again = make_run(lab, workers, run_model.open_like(lab.ts, earlier.ref))
        run_all(again)
        assert all(r.processed for r in again.target.rows)
        assert len(calls(lab)) == 7 and len(set(calls(lab))) == 7
        if storage == "omero":
            assert len(lab.omero.labels) == uploads + 3

    def test_patches_are_not_copied(self, lab, workers, storage):
        lab = lab(storage, patches=True)
        run = make_run(lab, workers)
        run_all(run)
        assert run.cover.by_hand == {}
        (session,) = run.target.config.sessions
        assert session.n_annotated == 10 and session.tool.startswith("Cellpose")

    def test_an_image_that_fails_is_told_and_the_rest_goes_on(
        self, lab, workers, storage
    ):
        lab = lab(storage, values={6: 66})
        run = make_run(lab, workers)
        run_all(run)
        ((key, why),) = run.failed.items()
        assert "this image is too odd" in why
        (open_,) = [r for r in run.target.rows if not r.processed]
        assert open_.annotation_id == key and open_.image_id == 6
        assert open_.claimed_by == ""  # others can take it

    def test_what_a_model_drew_or_a_person_left_out(self, lab, workers, storage):
        """Only what a person has seen is copied; what they left out stays out."""
        lab = lab(storage)
        first, second, _ = sorted(lab.ts.rows, key=lambda r: r.image_id or 0)
        first.mark_excluded(first.session)
        lab.ts._config.sessions[0].tool = "Cellpose 4.2"
        lab.ts.history.check([second.annotation_id])
        run = make_run(lab, workers)
        run_all(run)
        rows = {r.image_id: r for r in run.target.rows}
        assert rows[1].excluded and not rows[2].excluded
        assert calls(lab)[0] != "2 31" and "2 31" not in calls(lab)
        assert "3 31" in calls(lab)

    def test_changed_pixels_go_to_the_model(self, lab, workers, storage):
        lab = lab(storage)
        lab.source.arrays[2][:] = 42
        run = make_run(lab, workers)
        run_all(run)
        assert "42 31" in calls(lab) and all(r.processed for r in run.target.rows)

    def test_a_planned_image_looks_as_the_run_reads_it(self, lab, workers, storage):
        """In the viewer and when the model is tried: here the brightest of a stack."""
        lab = lab(storage, stack=True)
        run = make_run(lab, workers)
        row = next(r for r in run.target.units() if r.image_id == 7)
        shown = read_pixels(run.target, row)
        tried = run_model.read_for(run.target, row, run.settings).pixels
        assert shown.max() == 7 and shown.min() == 0 and row.projection == "max"
        run.start()
        run.todo = deque([row.annotation_id])
        item = run.load()
        run.end(stopped=True)
        np.testing.assert_array_equal(shown, item.pixels)
        np.testing.assert_array_equal(tried, item.pixels)

    def test_images_on_omero_do_not_fill_the_disk(self, lab, workers, storage):
        lab = lab(storage)
        run = make_run(lab, workers)
        run_all(run)
        kept = list((run.target.bundle_dir / "annotation_input").glob("*.tif"))
        assert len(kept) == (0 if storage == "omero" else 10)


class TestRunOnOmero:
    def test_two_computers_share_the_images(self, lab, workers, monkeypatch, tmp_path):
        lab = lab("omero")
        run = make_run(lab, workers)
        run.start()
        monkeypatch.setattr(claims, "host_id", lambda: "other-pc")
        other = reopen(
            run.target, lab.source, lab.omero, user="ben", home=tmp_path / "b"
        )
        while run.copying:
            run.copy_next()
        theirs = other.start_session(batch_size=1)
        held = theirs.next_batch()
        while run.todo:
            item = run.load()
            if item is not None:
                run.outline(item)
                run.save(item)
        run.end(stopped=False)
        (open_,) = [r for r in run.target.rows if not r.processed]
        assert open_.annotation_id == held.items[0].annotation_id

    def test_a_lost_connection_is_not_the_images_fault(self, lab, workers, monkeypatch):
        lab = lab("omero")
        run = make_run(lab, workers)
        run.start()
        run.copying.clear()
        todo = list(run.todo)

        def lost():
            raise ConnectionFailed("gone")

        with monkeypatch.context() as patch:
            patch.setattr(run.target, "ensure_connected", lost)
            for _ in range(5):
                with pytest.raises(ConnectionFailed):
                    run.load()
        assert sorted(run.todo) == sorted(todo) and run.failed == {}
        item = run.load()
        run.outline(item)
        with monkeypatch.context() as patch:
            patch.setattr(run.target, "ensure_connected", lost)
            with pytest.raises(ConnectionFailed):
                run.save(item)
        run.save(item)
        assert run._row(item.id).processed

    def test_an_upload_that_fails_is_repaired_at_the_end(self, lab, workers):
        lab = lab("omero")
        run = make_run(lab, workers)
        lab.omero.fail["label"] = lab.omero.calls["label"] + 5
        run_all(run)
        assert all(r.processed for r in run.target.rows) and run.failed == {}
        assert len(calls(lab)) == 7


class TestChecking:
    def test_accepted_and_corrected_outlines_are_checked(self, lab, workers):
        lab = lab()
        run = make_run(lab, workers)
        run_all(run)
        target = run.target
        left = [
            r.annotation_id
            for r in unchecked(target.rows, target.config, target.history.checked())
        ]
        session = target.start_session(review=True, ids=left, batch_size=1)
        for change in (False, True):
            batch = session.next_batch()
            (item,) = batch.items
            mask = np.array(item.initial_mask)
            mask[:4] *= not change
            path = batch.mask_dir / f"{item.annotation_id}.tif"
            tifffile.imwrite(path, mask)
            session.commit(batch, {item.annotation_id: path})
        session.finish()
        again = TrainingSet.open(
            target.bundle_dir, home=target.home, image_source=lab.source
        )
        assert len(unchecked(again.rows, again.config, again.history.checked())) == 5
        assert len(again.history.checked()) == 1

    def test_two_computers_checking_at_once_keep_both(
        self, lab, workers, monkeypatch, tmp_path
    ):
        lab = lab("omero")
        run = make_run(lab, workers)
        run_all(run)
        host = ["anna-pc"]
        monkeypatch.setattr(claims, "host_id", lambda: host[0])
        anna = reopen(run.target, lab.source, lab.omero, home=tmp_path / "a")
        host[0] = "ben-pc"
        ben = reopen(run.target, lab.source, lab.omero, user="ben", home=tmp_path / "b")
        left = [
            r.annotation_id
            for r in unchecked(anna.rows, anna.config, anna.history.checked())
        ]

        def check(ts, ids):
            session = ts.start_session(review=True, ids=ids)
            batch = session.next_batch()
            files = {}
            for item in batch.items:
                path = batch.mask_dir / f"{item.annotation_id}.tif"
                tifffile.imwrite(path, item.initial_mask)
                files[item.annotation_id] = path
            session.commit(batch, files)
            return session

        ours, theirs = check(anna, left[:2]), check(ben, left[2:4])
        # Ben publishes between Anna's reading and writing, and is overwritten.
        lab.omero.hooks["replace_config"] = theirs.finish
        ours.finish()
        assert set(left[:4]) <= lab.omero.checked(run.target.table_id)


class TestTheFirstSet:
    def test_what_was_deleted_is_said(self, lab, workers):
        lab = lab()
        target = planned(lab)
        lab.ts.bundle_dir.rename(lab.ts.home / "gone")
        assert run_model.models_of(target) == []
        for ask in (
            lambda: run_model.open_first(target),
            lambda: run_model.fetch_model(target, lab.info, lambda *_: None),
        ):
            with pytest.raises(ConfigError, match="is not on this computer"):
                ask()


class TestWords:
    @pytest.mark.parametrize(
        ("seconds", "words"),
        [
            (20, "less than a minute"),
            (60, "about 1 minute"),
            (700, "about 12 minutes"),
            (11_000, "about 3 hours"),
        ],
    )
    def test_duration(self, seconds, words):
        assert duration(seconds) == words

    def test_ready_at(self):
        now = datetime(2026, 12, 22, 23, 30)
        assert ready_at(600, now) == "23:40"
        assert ready_at(3600, now) == "tomorrow 0:30"
        assert ready_at(3 * 86400, now) == "Friday 23:30"


# --- On screen --------------------------------------------------------------------------


@pytest.fixture
def models(workers):
    return workers


@pytest.fixture
def opened(qtbot, panel):
    """Opens step 4 of a training set, once it is read."""

    def go(ts):
        panel.use_set(ts)
        panel.go_to("run")
        step = panel.step
        qtbot.waitUntil(lambda: step.plan is not None, timeout=20_000)
        return step

    return go


@pytest.fixture
def hold(workers, monkeypatch):
    """``hold(n)``: the model waits before its image ``n`` + 1, until ``hold.go()``."""
    gate, real, asked = threading.Event(), workers.propose, []

    def give(n):
        def propose(*args):
            asked.append(1)
            if len(asked) > n:
                assert gate.wait(20)
            return real(*args)

        monkeypatch.setattr(workers, "propose", propose)

    give.go = gate.set
    yield give
    gate.set()


def done(qtbot, panel, n) -> None:
    qtbot.waitUntil(
        lambda: panel.job is not None and panel.job.done == n, timeout=20_000
    )


def ended(qtbot, panel) -> None:
    qtbot.waitUntil(lambda: panel.job is None, timeout=30_000)


def on_screen(panel) -> tuple[int, int | None]:
    """The image that is shown (its pixels are its ID) and its labels; None without."""
    layers = panel.viewer.napari.layers
    image = int(np.max(layers["Image"].data)) if "Image" in layers else 0
    labels = panel.viewer.labels
    return image, None if labels is None else int(np.max(labels.data))


def shows(qtbot, panel, image, labels) -> None:
    qtbot.waitUntil(lambda: on_screen(panel) == (image, labels), timeout=10_000)


def pick(step, image) -> None:
    """Click on an image in the list."""
    row = next(r for r in step.target.rows if r.image_id == image)
    step.list.setCurrentItem(step.list._items[row.annotation_id])


def says(qtbot, step, words) -> None:
    qtbot.waitUntil(lambda: words in step.about.text(), timeout=10_000)


class TestRunStep:
    @pytest.mark.parametrize("storage", ["local", "omero"])
    def test_a_whole_run(self, qtbot, panel, lab, opened, storage):
        lab = lab(storage, values={7: 99})
        step = opened(lab.ts)
        assert step.about.text() == (
            "The model labels 7 images. The 3 you labelled stay as they are."
        )
        assert step.start.text() == "Run on all images"
        assert len(list(lab.ts.home.glob("*/*"))) == 1  # nothing made yet
        step.start.click()
        qtbot.waitUntil(lambda: panel.job is not None, timeout=5000)
        assert panel.job_line.isHidden() and not step.stop.isHidden()
        ended(qtbot, panel)
        says(qtbot, step, "All 10 images are labelled. Click on one to see it.")
        assert "1 image is without any label" in step.note.text()
        assert step.start.isHidden() and not step.export.isHidden()
        assert len(calls(lab)) == 7
        assert interrupted() is None

        step.list.chosen.emit(step.target.rows[-1].annotation_id)
        qtbot.waitUntil(lambda: panel.viewer.labels is not None, timeout=5000)
        assert not panel.viewer.labels.editable

    @pytest.mark.parametrize("storage", ["local", "omero"])
    def test_all_images_are_there_before_a_run(
        self, qtbot, panel, lab, opened, storage
    ):
        step = opened(lab(storage).ts)
        shown = {
            row.image_id: (item.text(0), item.text(3))
            for row in step.target.rows
            for item in [step.list._items[row.annotation_id]]
        }
        assert shown == {i: ("✓", "1") if i < 4 else ("", "") for i in range(1, 11)}
        shows(qtbot, panel, 1, 1)
        pick(step, 7)
        shows(qtbot, panel, 7, None)

    @pytest.mark.parametrize("storage", ["local", "omero"])
    def test_trying_the_model_saves_nothing(
        self, qtbot, panel, lab, opened, hold, storage
    ):
        lab = lab(storage, values={8: 66})
        step = opened(lab.ts)
        sets = set(lab.ts.home.glob("*/*")), dict(lab.omero.titles)
        pick(step, 7)
        step.trial.click()
        qtbot.waitUntil(lambda: "finds 1 object here." in step.tried.text())
        assert on_screen(panel) == (7, 7) and not panel.viewer.labels.editable
        step.trial.click()  # take them away
        shows(qtbot, panel, 7, None)
        pick(step, 2)
        step.trial.click()
        qtbot.waitUntil(lambda: "1 object here, you labelled 1" in step.tried.text())
        pick(step, 8)
        step.trial.click()
        said = panel.message.text
        qtbot.waitUntil(lambda: "this image is too odd" in said.text(), timeout=5000)
        assert step.tried.text() == "" and step.trial.isEnabled()
        assert (set(lab.ts.home.glob("*/*")), lab.omero.titles) == sets

        hold(0)  # the user goes on to another image before the model is done
        pick(step, 5)
        step.trial.click()
        qtbot.waitUntil(lambda: panel.compute.busy_since is not None, timeout=5000)
        pick(step, 6)
        shows(qtbot, panel, 6, None)
        hold.go()
        qtbot.waitUntil(lambda: calls(lab)[-1] == "5 31", timeout=5000)
        qtbot.wait(100)
        assert on_screen(panel) == (6, None) and step.tried.text() == ""

    def test_the_run_is_followed_until_an_image_is_clicked(
        self, qtbot, panel, lab, opened, hold, monkeypatch
    ):
        monkeypatch.setattr(step_run, "EVERY", 0.0)
        step = opened(lab().ts)
        hold(2)
        step.start.click()
        done(qtbot, panel, 5)
        last = panel.job.last
        image = int(last.labels.max())
        assert on_screen(panel) == (image, image)
        assert step.list._items[last.id].text(3) == "1"
        pick(step, 2)
        assert not step.follow.isChecked()
        shows(qtbot, panel, 2, 2)
        step.follow.click()
        assert on_screen(panel) == (image, image)
        pick(step, 2)
        hold.go()
        ended(qtbot, panel)
        says(qtbot, step, "All 10 images are labelled.")
        shows(qtbot, panel, 2, 2)

    def test_a_corrected_image_is_checked(self, qtbot, panel, lab, workers, opened):
        lab = lab()
        run = make_run(lab, workers)
        run_all(run)
        step = opened(lab.ts)
        row = next(r for r in step.target.rows if r.image_id == 8)
        step.list.chosen.emit(row.annotation_id)
        step.correct.click()
        assert panel.at == "label"
        qtbot.waitUntil(lambda: panel.viewer.labels is not None, timeout=5000)
        panel.viewer.labels.data_setitem(np.nonzero(np.tri(16)), 0)
        panel.step.save_button.click()
        qtbot.waitUntil(lambda: panel.at == "run", timeout=10_000)
        step = panel.step
        qtbot.waitUntil(lambda: step.plan is not None, timeout=10_000)
        target = step.target
        left = unchecked(target.rows, target.config, target.history.checked())
        assert {r.image_id for r in left} == {4, 5, 6, 7, 9, 10}

    def test_awake_while_it_runs_and_not_after(
        self, qtbot, panel, lab, opened, monkeypatch
    ):
        told = []
        monkeypatch.setattr(Awake, "start", lambda self: told.append("awake"))
        monkeypatch.setattr(Awake, "stop", lambda self: told.append("may sleep"))
        step = opened(lab().ts)
        step.start.click()
        qtbot.waitUntil(lambda: told == ["awake"], timeout=5000)
        ended(qtbot, panel)
        assert told == ["awake", "may sleep"]

    def test_other_steps_can_be_opened_meanwhile(
        self, qtbot, panel, lab, opened, hold, monkeypatch
    ):
        """What it labels is not opened again: that would end the session of the run
        and give its images to others."""
        lab, open_ = lab(), []
        step = opened(lab.ts)
        hold(2)
        step.start.click()
        done(qtbot, panel, 5)
        job, real = panel.job, TrainingSet.open
        monkeypatch.setattr(
            TrainingSet, "open", lambda *a, **k: (open_.append(a), real(*a, **k))[1]
        )
        panel.go_to("export")
        assert "Running on fake_set, all images" in panel.job_line.text.text()
        about = panel.step.about
        qtbot.waitUntil(lambda: "5 images with labels" in about.text(), timeout=5000)
        assert open_ == []
        panel.go_home()
        panel.job_line.go.click()
        assert panel.at == "run" and panel.ts is lab.ts
        assert panel.step.job is job and panel.job_line.isHidden()
        panel.open_set(job.target.bundle_dir)  # from a list that still has it
        assert open_ == [] and panel.step.job is job
        assert job.target.config.sessions[-1].status == "open"
        hold.go()
        ended(qtbot, panel)
        says(qtbot, panel.step, "All 10 images are labelled.")
        assert len(calls(lab)) == 7

    def test_stopping_and_going_on(self, qtbot, panel, lab, opened, hold):
        lab = lab()
        step = opened(lab.ts)
        hold(3)
        step.start.click()
        done(qtbot, panel, 6)
        assert step.how_far.text().startswith("6 of 10")
        step.stop.click()
        assert "Stopping after the image" in step.how_far.text()
        hold.go()
        ended(qtbot, panel)
        says(qtbot, step, "7 of 10 images are labelled.")
        qtbot.waitUntil(lambda: step.start.text() == "Go on with 3", timeout=5000)
        assert interrupted() is None  # on purpose: no offer at the next start
        step.start.click()
        qtbot.waitUntil(lambda: panel.job is not None, timeout=5000)
        ended(qtbot, panel)
        says(qtbot, step, "All 10 images are labelled.")
        assert len(calls(lab)) == 7

    def test_closing_asks_and_the_next_start_goes_on(
        self, qtbot, panel, lab, opened, hold, monkeypatch, tmp_path
    ):
        lab = lab()
        step = opened(lab.ts)
        hold(3)
        step.start.click()
        done(qtbot, panel, 6)
        asked = []
        close = QMessageBox.StandardButton.Close
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: asked.append(a[2]) or close
        )
        assert panel.may_close()
        assert asked == [
            "The model has done 6 of 10 images. It can go on with the others when you "
            "open the app again. Close anyway?"
        ]
        hold.go()
        panel.shut_down()

        real = TrainingSet.open
        monkeypatch.setattr(
            TrainingSet,
            "open",
            lambda ref, conn=None, **k: real(
                ref, conn, **{"image_source": lab.source, **k}
            ),
        )
        models = ModelWorkers(lambda _: Path(sys.prefix), STANDIN)
        second = Panel(ViewerModel(), home=tmp_path / "home", models=models)
        qtbot.addWidget(second)
        second.log_in = lambda then, host, user: then()  # its images are on OMERO
        second.go_home()
        second.offer_interrupted()
        assert "fake_set, all images" in second.job_line.text.text()
        second.job_line.go.click()
        qtbot.waitUntil(lambda: second.at == "run", timeout=10_000)
        says(qtbot, second.step, "All 10 images are labelled.")
        assert second.ts.name == "fake_set"
        made = calls(lab)  # again only the one the model was working on
        assert not set(made[:3]) & set(made[3:]) and len(set(made)) == 7
        assert interrupted() is None
        second.shut_down()

    def test_a_model_that_fails_on_every_image_stops_the_run(
        self, qtbot, panel, lab, opened
    ):
        lab = lab(values={i: 66 for i in range(6, 11)})
        step = opened(lab.ts)
        step.start.click()
        qtbot.waitUntil(lambda: panel.job is not None, timeout=5000)
        ended(qtbot, panel)
        said = panel.message.text.text()
        assert "the model failed on 3 images in a row" in said and "too odd" in said
        qtbot.waitUntil(lambda: step.start.text() == "Go on with 5", timeout=5000)

    def test_images_that_failed_are_told(self, qtbot, panel, lab, opened):
        step = opened(lab(values={6: 66}).ts)
        step.start.click()
        qtbot.waitUntil(lambda: panel.job is not None, timeout=5000)
        ended(qtbot, panel)
        assert panel.message.text.text().startswith("1 image is not labelled, because")
        assert "too odd" in panel.message.details
        qtbot.waitUntil(lambda: step.start.text() == "Go on with 1", timeout=5000)

    def test_another_model_gets_another_set(self, qtbot, panel, lab, workers, opened):
        """Or a difference between conditions could be one between models."""
        lab = lab()
        run_all(make_run(lab, workers))
        assert opened(lab.ts).about.text().startswith("All 10 images are labelled.")
        train(lab.ts, name="Better", weights=b"better", day=22)
        step = opened(lab.ts)
        assert step.about.text().startswith("The model labels 7 images.")
        assert step.plan.target.name == "fake_set, all images 2"
        names = [step.models.itemText(i) for i in range(step.models.count())]
        assert names == ["Better, finds 8 of 9", "Nuclei, finds 8 of 9"]
        step.models.setCurrentIndex(1)
        step.models.activated.emit(1)
        says(qtbot, step, "All 10 images are labelled.")
        pick(step, 8)  # and it is still this model after correcting an image
        step.correct.click()
        panel.go_to("run", first=step._chosen)
        says(qtbot, panel.step, "All 10 images are labelled.")

    @pytest.mark.parametrize(
        ("scoring", "words"),
        [
            ({"learned": score(88, 0, images=5)}, "This model is broken"),
            ({"untrained": score(160, 90)}, "worse than before training"),
        ],
    )
    def test_a_model_not_to_be_used_does_not_run(self, lab, opened, scoring, words):
        lab = lab()
        train(
            lab.ts,
            name="Bad",
            weights=b"bad",
            day=22,
            counts=score(160, 0 if "learned" in scoring else 20),
            scoring={"params": {"diameter": 31.0}, **scoring},
        )
        step = opened(lab.ts)
        assert words in step.note.text() and not step.start.isEnabled()
        assert step.trial.isEnabled()

    def test_without_a_model_it_says_what_to_do(self, qtbot, panel, lab):
        lab = lab()
        model_path(lab).unlink()
        panel.use_set(lab.ts)
        panel.go_to("run")
        says(qtbot, panel.step, "There is no model yet. Train one first, in step 3.")

    def test_it_waits_while_somebody_labels(
        self, qtbot, panel, lab, opened, monkeypatch
    ):
        """A slow model would make every click of the user wait for an image."""
        monkeypatch.setattr(run_job, "QUIET", 1000.0)
        monkeypatch.setattr(run_job, "SLOW", -1.0)
        step = opened(lab().ts)
        panel.compute.run(lambda: None, lambda _: None, print)
        step.start.click()
        qtbot.waitUntil(
            lambda: "Waiting while you label" in step.how_far.text(), timeout=10_000
        )
        step.stop.click()
        ended(qtbot, panel)


class TestSaveResults:
    @pytest.fixture(autouse=True)
    def folder(self, tmp_path, monkeypatch):
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        return tmp_path / "out" / "fake_set_results"

    def test_saves_and_offers_the_folder(self, qtbot, panel, lab, folder, monkeypatch):
        shown = []
        monkeypatch.setattr(save_results, "open_folder", shown.append)
        ts = lab().ts
        panel.use_set(ts)
        save_results.save_results(panel, ts)
        panel.go_home()
        panel.job_line.go.click()  # back to where it was started
        assert panel.at == "export" and panel.ts is ts
        ended(qtbot, panel)
        assert panel.message.text.text() == (
            f"Saved the labels and measurements of 3 images in {folder}. These are "
            "only the images of the training set."
        )
        panel.message.action.click()
        assert shown == [folder]
        assert len(pd.read_csv(folder / "images.csv")) == 3
        assert len(list((folder / "labels").glob("*.tif"))) == 3

    def test_says_what_is_missing_and_what_nobody_checked(
        self, qtbot, panel, lab, workers, tmp_path
    ):
        """And where the model is worst: that can pass for an effect."""
        lab = lab()
        lab.info = train(
            lab.ts,
            name="Weak",
            weights=b"weak",
            day=22,
            tests=[("DMSO", 20, 20, 0)] * 2 + [("Nutlin", 20, 8, 0)] * 2,
            counts=score(80, 56),
        )
        run = make_run(lab, workers)
        run_all(run, limit=5)
        panel.use_set(lab.ts)
        save_results.save_results(panel, run.target)
        ended(qtbot, panel)
        said = panel.message.text.text()
        assert said.startswith("Saved the labels and measurements of 8 images in ")
        assert "2 images are not labelled, so not in it." in said
        assert "checked the labels of 5 of them; the tables say" in said
        assert "drug is Nutlin: it found 16 of 40 objects" in said
        (csv,) = (tmp_path / "out").glob("*/images.csv")
        checked = pd.read_csv(csv)["checked_by_person"].tolist()
        assert (checked.count("yes"), checked.count("no")) == (3, 5)

    def test_stopping_and_a_full_disk(self, qtbot, panel, lab, monkeypatch):
        ts = lab(outlined=6).ts
        panel.use_set(ts)
        save_results.save_results(panel, ts)
        panel.job_line.no.click()
        ended(qtbot, panel)
        assert "Stopped after 1 of 6 images" in panel.message.text.text()
        monkeypatch.setattr(
            save_results.shutil, "disk_usage", lambda _: SimpleNamespace(free=100)
        )
        save_results.save_results(panel, ts)
        ended(qtbot, panel)
        assert "Choose a folder on another disk" in panel.message.text.text()

    def test_saving_again_needs_no_more_space(
        self, qtbot, panel, lab, folder, monkeypatch
    ):
        ts = lab(outlined=4).ts
        panel.use_set(ts)
        for free in (10**9, 100):
            usage = SimpleNamespace(free=free)
            monkeypatch.setattr(
                save_results.shutil, "disk_usage", lambda _, usage=usage: usage
            )
            save_results.save_results(panel, ts)
            ended(qtbot, panel)
            assert panel.message.text.text().startswith("Saved")

    def test_one_job_at_a_time(self, qtbot, panel, lab, opened, hold):
        ts = lab().ts
        step = opened(ts)
        hold(0)
        step.start.click()
        qtbot.waitUntil(lambda: panel.job is not None, timeout=5000)
        save_results.save_results(panel, ts)
        assert "Wait until that is done" in panel.message.text.text()
        hold.go()
        ended(qtbot, panel)
