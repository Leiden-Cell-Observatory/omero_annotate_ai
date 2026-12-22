"""A trained model on all images: the run, its page, and saving for CellProfiler."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import tifffile

pytest.importorskip("qtpy")
pytest.importorskip("appose")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QFileDialog, QMessageBox, QWidget  # noqa: E402

from omero_annotate_ai import claims  # noqa: E402
from omero_annotate_ai.annotators import ScriptedAnnotator  # noqa: E402
from omero_annotate_ai.app import (  # noqa: E402
    overview,
    run_job,
    run_model,
    run_page,
    save_cellprofiler,
    theme,
)
from omero_annotate_ai.app.background import Awake, duration, ready_at  # noqa: E402
from omero_annotate_ai.app.glance import GlancePage  # noqa: E402
from omero_annotate_ai.app.models import ModelError, ModelWorkers, Scripts  # noqa: E402
from omero_annotate_ai.app.run_job import interrupted  # noqa: E402
from omero_annotate_ai.app.run_page import RunPage  # noqa: E402
from omero_annotate_ai.app.train_page import TrainPage  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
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
from tests.layouts import wait_end  # noqa: E402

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
    """No sleep inhibitor and no waiting in the tests."""
    monkeypatch.setattr(Awake, "command", lambda self: ["true"])
    monkeypatch.setattr(run_job, "QUIET", 0.0)


@pytest.fixture
def workers():
    w = ModelWorkers(lambda _: Path(sys.prefix), STANDIN)
    yield w
    w.close()


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """A set on 3 of the 10 images of a plate, outlined by hand, with a trained model.

    Images 1-5 are DMSO, the others Nutlin. ``make(storage=...)`` makes it.
    """

    def make(storage="local", n=10, outlined=3, patches=False, values=None):
        config, source, omero = omero_set(tmp_path, n_images=n)
        config.storage = storage
        config.split.seed = 3
        if patches:
            config.sampling.patches = {"per_image": 1, "width": 8, "height": 8}
        for image, value in (values or {}).items():
            source.arrays[image][:] = value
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
    """A model file with its record, as the train page leaves them; ``tests`` are more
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
        score_half=None,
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
    """Every step one after the other, as the page's chain does; ``limit`` images."""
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

    def test_images_on_omero_do_not_fill_the_disk(self, lab, workers, storage):
        lab = lab(storage)
        run = make_run(lab, workers)
        run_all(run)
        kept = list((run.target.bundle_dir / "annotation_input").glob("*.tif"))
        assert len(kept) == (0 if storage == "omero" else 10)
        pictures = (run.target.bundle_dir / ".scratch" / "pictures").glob("*.jpg")
        assert len(list(pictures)) == 10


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


class TestLookFirst:
    def rows(self, counts, **changes):
        from omero_annotate_ai.rows import Row

        return [
            Row(
                image_id=i,
                image_name=f"img{i}",
                annotation_id=str(i),
                image_uri=f"omero:image:{i}",
                processed=True,
                n_objects=n,
                well_metadata={"drug": drug},
            )
            for i, (drug, n) in enumerate(counts)
        ]

    def test_far_more_than_others_in_the_same_condition(self):
        rows = self.rows(
            [("DMSO", n) for n in (20, 22, 19, 25, 21, 70)]
            + [("Nutlin", n) for n in (60, 66, 70, 71, 58, 64)]
        )
        assert run_model.far_more(rows, "drug") == ["5"]

    def test_a_small_condition_is_compared_with_all(self):
        rows = self.rows([("DMSO", 20)] * 6 + [("Nutlin", 90)])
        assert run_model.far_more(rows, "drug") == ["6"]

    def test_few_images_say_nothing(self):
        assert run_model.far_more(self.rows([("DMSO", 1), ("DMSO", 9)]), "drug") == []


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
        from datetime import datetime

        now = datetime(2026, 12, 22, 23, 30)
        assert ready_at(600, now) == "23:40"
        assert ready_at(3600, now) == "tomorrow 0:30"
        assert ready_at(3 * 86400, now) == "Friday 23:30"


# --- The page -------------------------------------------------------------------------


@pytest.fixture
def models(workers):
    return workers


@pytest.fixture
def window(window):
    window.show()
    return window


def ready(qtbot, window, ts):
    """The run page of ``ts`` once it has tried the model."""
    window.run_model(ts)
    page = window.page
    qtbot.waitUntil(
        lambda: page.run.isVisible() and page.run.isEnabled(), timeout=20_000
    )
    return page


def opens_from(lab, monkeypatch):
    """Sets opened by the window read the images of ``lab``."""
    real = TrainingSet.open

    def open_it(ref, conn=None, **kwargs):
        return real(ref, conn, **{"image_source": lab.source, **kwargs})

    monkeypatch.setattr(TrainingSet, "open", open_it)


def table(widget) -> list[list[str]]:
    """The texts of a table, row by row."""
    grid = widget.grid
    return [
        [
            grid.itemAtPosition(r, c).widget().text()
            for c in range(grid.columnCount())
            if grid.itemAtPosition(r, c) is not None
        ]
        for r in range(widget.used)
    ]


class TestRunPage:
    def test_before_the_run_it_says_what_it_covers(self, qtbot, window, lab):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        assert page.summary.text() == "7 images to outline with this model"
        assert "3 images outlined by a person are copied" in page.news.text()
        assert "On 1 test image: 8 of 9 objects found; 1 drawn" in page.score.text()
        assert table(page.conditions)[1:] == [
            ["DMSO", "5", "2", "3", "2", "1"],
            ["Nutlin", "5", "5", "none", "none", "none"],
        ]
        assert "seconds an image" in page.cost.text() and "free" in page.cost.text()
        assert page.shown.count() == 4  # three pictures and the room behind them
        assert page.run.text() == "Run on 7 images"
        assert len(list(lab.ts.home.glob("local/*"))) == 1  # nothing made yet

    @pytest.mark.parametrize("storage", ["local", "omero"])
    def test_a_whole_run(self, qtbot, window, lab, storage):
        lab = lab(storage, values={7: 99})
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        assert window.job is not None and window.job_line.isHidden()
        wait_end(qtbot, window)
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        assert page.summary.text() == "10 of 10 images outlined"
        # headed by the plate's own word
        assert (page.by.text(), page.key.currentText()) == ("By", "drug")
        assert page.check.text() == "Check at a glance (7)"
        assert len(calls(lab)) == 7  # the images tried are not outlined again
        assert table(page.groups)[0][:3] == [
            "No objects found",
            "1 image",
            "1 not checked",
        ]
        assert table(page.conditions)[2] == [
            "Nutlin",
            "5 of 5",
            "1 (median)",
            "1",
            "0 of 5",
        ]
        assert interrupted() is None

    def test_check_opens_a_review_and_comes_back(self, qtbot, window, lab, monkeypatch):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        wait_end(qtbot, window)
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        asked = {}
        monkeypatch.setattr(
            window, "annotate", lambda ts, **kw: asked.update(kw, ts=ts)
        )
        page.one.click()
        target = asked["ts"]
        assert asked["review"] and len(asked["ids"]) == 7
        assert set(asked["ids"]) == {
            r.annotation_id for r in target.rows if r.image_id > 3
        }
        target.history.check(asked["ids"][:2])
        target.save_config()
        asked["back"]()
        page = window.page
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        assert page.check.text() == "Check at a glance (5)"

    def test_awake_while_it_runs_and_not_after(self, qtbot, window, lab, monkeypatch):
        told = []
        monkeypatch.setattr(Awake, "start", lambda self: told.append("awake"))
        monkeypatch.setattr(Awake, "stop", lambda self: told.append("may sleep"))
        page = ready(qtbot, window, lab().ts)
        assert told == []
        page.run.click()
        assert told == ["awake"]
        wait_end(qtbot, window)
        assert told == ["awake", "may sleep"]

    def test_the_run_goes_on_when_another_page_is_opened(self, qtbot, window, lab):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        window.go_home()
        assert window.job_line.isVisible()
        assert "fake_set, all images" in window.job_line.text.text()
        target = window.job.target
        wait_end(qtbot, window)
        assert all(r.processed for r in target.rows)
        assert window.job_line.isHidden()

    def test_opening_the_set_that_runs_shows_the_run(self, qtbot, window, lab):
        page = ready(qtbot, window, lab().ts)
        page.run.click()
        qtbot.waitUntil(lambda: window.job is None or window.job.total > 0)
        target = window.job.target
        window.go_home()
        window.open_set(target.bundle_dir)
        assert window.page.job is window.job and window.page.ts is target
        wait_end(qtbot, window)

    def test_stopping_and_continuing(self, qtbot, window, lab):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        qtbot.waitUntil(lambda: window.job.done >= 6, timeout=10_000)
        page.stop.click()
        wait_end(qtbot, window)
        qtbot.waitUntil(lambda: page.run.isVisible(), timeout=10_000)
        assert page.run.text().startswith("Continue with")
        assert interrupted() is None  # stopped on purpose: no offer at the next start
        page.run.click()
        wait_end(qtbot, window)
        qtbot.waitUntil(
            lambda: page.summary.text() == "10 of 10 images outlined", timeout=10_000
        )
        assert len(calls(lab)) == 7

    def test_closing_asks_and_the_next_start_goes_on(
        self, qtbot, window, lab, monkeypatch, workers, tmp_path
    ):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        qtbot.waitUntil(lambda: window.job.done >= 6, timeout=10_000)
        asked = []

        def question(parent, title, text, buttons):
            asked.append(text)
            return answer

        monkeypatch.setattr(QMessageBox, "question", question)
        answer = QMessageBox.StandardButton.Cancel
        assert not window.close() and window.job is not None
        answer = QMessageBox.StandardButton.Close
        assert window.close()
        assert "images. It can go on with the others" in asked[0]

        opens_from(lab, monkeypatch)
        models = ModelWorkers(lambda _: Path(sys.prefix), STANDIN)
        second = MainWindow(home=tmp_path / "home", models=models)
        qtbot.addWidget(second)
        second.go_home()
        second.offer_interrupted()
        second.show()
        assert "fake_set, all images" in second.job_line.text.text()
        second.job_line.go.click()
        qtbot.waitUntil(
            lambda: (
                hasattr(second.page, "check")
                and second.page.summary.text() == "10 of 10 images outlined"
            ),
            timeout=30_000,
        )
        assert len(calls(lab)) == len(set(calls(lab))) == 7
        assert interrupted() is None
        second.close()

    def test_the_model_failing_on_every_image_stops_the_run(self, qtbot, window, lab):
        lab = lab(values={i: 66 for i in range(6, 11)})
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        wait_end(qtbot, window)
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        assert "failed on 3 images in a row" in page.news.text()
        assert "3 images could not be outlined" in page.failures.text()
        assert page.run.text() == "Continue with 5 images"

    def test_a_model_that_works_on_nothing_can_be_tried_again(self, qtbot, window, lab):
        lab = lab(values={i: 66 for i in range(4, 11)})
        window.run_model(lab.ts)
        page = window.page
        qtbot.waitUntil(lambda: page.again.isVisible(), timeout=20_000)
        assert "too odd" in window.message.text.text()
        assert not page.run.isEnabled()

    def test_another_model_gets_another_set(self, qtbot, window, lab):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        wait_end(qtbot, window)
        train(lab.ts, name="Better", weights=b"better", day=22)
        page = ready(qtbot, window, lab.ts)  # the newest is chosen
        assert page.plan.target.name == "fake_set, all images 2"
        assert page.summary.text() == "7 images to outline with this model"
        page.model.setCurrentIndex(1)  # the earlier model has its set already
        qtbot.waitUntil(
            lambda: page.summary.text() == "10 of 10 images outlined", timeout=20_000
        )
        assert page.plan.target.name == "fake_set, all images"

    def test_the_model_asked_for_not_the_newest(self, qtbot, window, lab):
        lab = lab()
        train(lab.ts, name="Newer", weights=b"newer", day=22, counts=score(91, 83))
        window.run_model(lab.ts, model=lab.info.digest)
        page = window.page
        qtbot.waitUntil(lambda: page.plan is not None, timeout=20_000)
        assert page.plan.info == lab.info
        assert page.model.currentText().startswith("Nuclei, 8 of 9 found, ")
        assert page.model.itemText(0).startswith("Newer, 83 of 91 found, ")
        window.run_model(lab.ts)  # none asked for: the newest
        qtbot.waitUntil(lambda: window.page.plan is not None, timeout=20_000)
        assert window.page.plan.info.name == "Newer"

    @pytest.mark.parametrize(
        ("scoring", "words"),
        [
            ({"learned": score(88, 0, images=5)}, "This model is broken"),
            ({"untrained": score(160, 90)}, "worse than before training"),
        ],
    )
    def test_a_model_not_to_be_used_is_not_offered(
        self, qtbot, window, lab, scoring, words
    ):
        lab = lab()
        bad = train(
            lab.ts,
            name="Bad",
            weights=b"bad",
            day=22,
            counts=score(160, 0 if "learned" in scoring else 20),
            scoring={"params": {"diameter": 31.0}, **scoring},
        )
        page = ready(qtbot, window, lab.ts)
        assert page.plan.info == lab.info  # the newest one that can be used
        assert page.run.property("primary") == "true" and page.train.isHidden()
        page.model.setCurrentIndex(0)
        qtbot.waitUntil(
            lambda: page.plan is not None and not page.plan.trying, timeout=20_000
        )
        assert page.plan.info == bad
        assert words in page.warning.text() and page.warning.isVisible()
        assert page.run.property("primary") == "false" and page.train.hasFocus()
        assert page.train.isVisible() and page.train.property("primary") == "true"

    def test_without_a_model_it_says_what_to_do(self, qtbot, window, lab):
        lab = lab()
        model_path(lab).unlink()
        window.run_model(lab.ts)
        page = window.page
        qtbot.waitUntil(lambda: page.summary.text() == "No model yet", timeout=5000)
        assert "Train a model on this set first" in page.news.text()
        page.train.click()
        assert isinstance(window.page, TrainPage)

    def test_not_enough_room_on_the_disk(self, qtbot, window, lab, monkeypatch):
        monkeypatch.setattr(
            run_page.shutil, "disk_usage", lambda _: SimpleNamespace(free=100)
        )
        window.run_model(lab().ts)
        page = window.page
        qtbot.waitUntil(lambda: "Free some space" in page.cost.text(), timeout=20_000)
        assert not page.run.isEnabled()

    def test_it_waits_while_somebody_outlines(self, qtbot, window, lab, monkeypatch):
        """A slow model would make every click of the user wait for an image."""
        monkeypatch.setattr(run_job, "QUIET", 1000.0)
        monkeypatch.setattr(run_job, "SLOW", -1.0)
        page = ready(qtbot, window, lab().ts)
        window.compute.run(lambda: None, lambda _: None, lambda _: None)
        page.run.click()
        qtbot.waitUntil(
            lambda: window.job.waiting == "Waiting while you outline", timeout=10_000
        )
        window.job.stop()
        wait_end(qtbot, window)


MISSES_NUTLIN = [("DMSO", 20, 20, 0)] * 2 + [("Nutlin", 20, 8, 0)] * 2
CHANCE = [("DMSO", 20, 19, 0)] * 2 + [("Nutlin", 20, 17, 1)] * 2


class TestWorseInOneCondition:
    """A model that misses more in treated wells can pass for an effect."""

    def run_it(self, qtbot, window, lab, tests, name="Weak"):
        lab.info = train(
            lab.ts,
            name=name,
            weights=b"weak",
            day=22,
            tests=tests,
            counts=score(80, 56),
        )
        page = ready(qtbot, window, lab.ts)
        before = page.warning.text()
        page.run.click()
        wait_end(qtbot, window)
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        return page, before

    def saved(self, qtbot, window, page, tmp_path, monkeypatch):
        """The message and methods.txt."""
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        window.save_for_cellprofiler(page.plan.target)
        wait_end(qtbot, window)
        (methods,) = (tmp_path / "out").glob("*/methods.txt")
        return window.message.text.text(), methods.read_text(encoding="utf-8")

    def test_it_is_said_wherever_the_numbers_are_read(
        self, qtbot, window, lab, tmp_path, monkeypatch
    ):
        lab = lab()
        page, before = self.run_it(qtbot, window, lab, MISSES_NUTLIN)
        words = page.weak.text()
        assert "misses most where drug is Nutlin: it found 16 of 40" in words
        assert "counts come out too low there" in words
        assert words in before and words not in page.warning.text()
        # between the heading of the table and the table
        layout = page.split.layout()
        assert layout.indexOf(page.weak) == layout.indexOf(page.conditions) - 1
        for text in self.saved(qtbot, window, page, tmp_path, monkeypatch):
            assert words in text

        # it stays known when the model is deleted, until a person checked them
        target = page.plan.target
        model_path(lab).unlink()
        window.run_model(target)
        page = window.page
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        assert page.weak.text() == words
        nutlin = [r for r in target.rows if r.well_metadata["drug"] == "Nutlin"]
        page.plan.target.save_checked([r.annotation_id for r in nutlin])
        page._show()
        assert page.weak.isHidden()
        for text in self.saved(qtbot, window, page, tmp_path, monkeypatch):
            assert words not in text

    def test_a_difference_by_chance_is_said_nowhere(
        self, qtbot, window, lab, tmp_path, monkeypatch
    ):
        page, before = self.run_it(qtbot, window, lab(), CHANCE)
        message, methods = self.saved(qtbot, window, page, tmp_path, monkeypatch)
        assert "run" in page.plan.target.config.own_extension()
        assert page.weak.isHidden()
        for text in (before, page.warning.text(), message, methods):
            assert "Nutlin" not in text and "counts" not in text


class TestOpening:
    """Where a set over all images opens, and what must not be opened twice."""

    def test_a_set_opened_to_look_at_is_opened_again_for_a_run(
        self, qtbot, window, lab, monkeypatch
    ):
        lab = lab()
        opens_from(lab, monkeypatch)
        looked = TrainingSet.open(lab.ts.bundle_dir, home=lab.ts.home, read_only=True)
        assert looked.read_only
        monkeypatch.setattr(window, "with_login", lambda config, then: then())
        window.run_model(looked)
        qtbot.waitUntil(lambda: isinstance(window.page, RunPage), timeout=10_000)
        assert not window.page.ts.read_only

    def test_images_asked_for_are_checked_instead_of_the_run_page(
        self, qtbot, window, lab, workers, monkeypatch
    ):
        lab = lab()
        opens_from(lab, monkeypatch)
        target = outlined_set(lab, workers)
        asked = []
        monkeypatch.setattr(window, "annotate", lambda ts, **kw: asked.append(kw))
        window.open_set(target.bundle_dir, review=True, ids=["a"])
        qtbot.waitUntil(lambda: bool(asked), timeout=10_000)
        assert asked[0]["review"] and asked[0]["ids"] == ["a"]
        window.open_set(target.bundle_dir)
        qtbot.waitUntil(lambda: isinstance(window.page, RunPage), timeout=10_000)

    def test_going_on_with_a_local_set_of_omero_images_asks_for_a_login(
        self, window, lab, monkeypatch
    ):
        lab = lab()
        assert lab.ts.is_local and lab.ts.config.source == "omero"
        run_job.remember_running(lab.ts, "maria @ omero.example.org")
        assert run_job.interrupted().ref == lab.ts.bundle_dir
        asked = []
        monkeypatch.setattr(window, "log_in", lambda then, *who: asked.append(who))
        window.offer_interrupted()
        window.job_line.go.click()
        assert asked == [("omero.example.org", "maria")]

    def test_going_on_does_not_stop_what_the_page_does(self, window, monkeypatch):
        found = run_job.Interrupted(Path("set"), "", "The model was not done.")
        monkeypatch.setattr(run_job, "interrupted", lambda: found)
        page = QWidget()
        page.busy_reason = lambda: "A model is being trained, and closing stops that."
        window.show_page(page)
        window.offer_interrupted()
        window.job_line.go.click()
        assert window.page is page
        assert "list of sets when it is done" in window.message.text.text()
        page.busy_reason = lambda: ""  # or closing the window asks


def outlined_set(lab, workers) -> TrainingSet:
    """The set over all images, after a run."""
    run = make_run(lab, workers)
    run_all(run)
    return run.target


class TestGlance:
    def test_names_are_sorted_as_people_do(self):
        names = ["img11", "img2", "a 10 b 3", "a 10 b 12", "a 9"]
        assert sorted(names, key=run_page._in_order) == [
            "a 9",
            "a 10 b 3",
            "a 10 b 12",
            "img2",
            "img11",
        ]

    @pytest.fixture
    def glance(self, qtbot, window, lab, workers, monkeypatch):
        """Opens the page on a set of 30 images, 27 of them outlined by the model."""
        left = []

        def open_it(storage="local", n=30, values=None, before=lambda target: None):
            target = outlined_set(lab(storage, n=n, values=values), workers)
            before(target)
            ids = [
                r.annotation_id
                for r in unchecked(target.rows, target.config, target.history.checked())
            ]
            page = GlancePage(
                window,
                target,
                ids,
                title="Outlines nobody has checked",
                key="drug",
                back=lambda: left.append(True),
            )
            window.show_page(page)
            qtbot.waitUntil(page.good.isEnabled, timeout=10_000)
            return page

        self.left = left
        return open_it

    def recorded(self, window, page) -> int:
        window.io.run(lambda: None, lambda _: None, lambda _: None).result(10)
        return len(page.ts.history.checked())

    def test_the_others_are_recorded_one_sheet_later(self, qtbot, window, glance):
        page = glance()
        assert page.heading.text().endswith("1 to 8 of 27")
        assert page.good.text() == "Save all 8 as checked"
        qtbot.keyClick(page.tiles[0], Qt.Key.Key_Right)
        assert page.tiles[1].hasFocus()
        qtbot.keyClick(page.tiles[1], Qt.Key.Key_Return)
        assert page.good.text() == "Save the other 7 as checked"
        marked = page.ids[1]
        page.good.click()
        assert self.recorded(window, page) == 0
        qtbot.waitUntil(page.good.isEnabled, timeout=10_000)
        page.good.click()
        assert self.recorded(window, page) == 7
        assert marked not in page.ts.history.checked()

    def test_back_takes_a_sheet_back(self, qtbot, window, glance):
        page = glance()
        page.good.click()
        page.before.click()
        page.tiles[0].click()
        window.go_home()
        assert self.recorded(window, page) == 0

    def test_leaving_records_what_was_said_to_be_good(self, window, glance):
        page = glance()
        page.good.click()
        window.go_home()
        assert self.recorded(window, page) == 8

    def test_the_marked_ones_are_corrected_at_the_end(
        self, qtbot, window, glance, monkeypatch
    ):
        asked = {}
        monkeypatch.setattr(window, "annotate", lambda ts, **kw: asked.update(kw))
        page = glance(n=8)
        page.tiles[2].click()
        assert page.correct.text() == "Correct 1 marked image"
        page.good.click()
        assert asked["ids"] == [page.ids[2]] and asked["review"]
        asked["back"]()
        assert self.left == [True]

    def test_marks_stay_and_the_run_page_leads_to_them(
        self, qtbot, window, glance, monkeypatch
    ):
        page = glance()
        ids = [page.ids[1], page.ids[4]]
        page.tiles[1].click()
        page.tiles[4].click()
        window.go_home()
        target = run_model.open_like(page.ts, page.ts.bundle_dir)  # another day
        window.run_model(target)
        page = window.page
        qtbot.waitUntil(lambda: page.correct.isVisible(), timeout=10_000)
        assert "2 images you marked still to correct." in page.news.text()
        assert page.correct.text() == "Correct 2 marked images"
        page.check.click()
        assert window.page.marked == ids
        window.run_model(target)
        page = window.page
        qtbot.waitUntil(lambda: page.correct.isVisible(), timeout=10_000)
        asked = {}
        monkeypatch.setattr(window, "annotate", lambda ts, **kw: asked.update(kw))
        page.correct.click()
        assert asked["ids"] == ids and asked["review"]

        # corrected, or found to be right after all: no longer marked
        target = page.plan.target
        target.review(
            ScriptedAnnotator(
                np.zeros_like, review_fn=lambda p, m: np.eye(*m.shape, dtype=m.dtype)
            ),
            ids=ids[:1],
        )
        assert run_model.marked(target) == ids[1:]
        target.save_checked(ids[1:])  # from the small picture: the mark wins
        assert run_model.marked(target) == ids[1:]
        target.review(
            ScriptedAnnotator(np.zeros_like, review_fn=lambda p, m: m), ids=ids[1:]
        )
        assert run_model.marked(target) == []

    def test_a_mark_wins_over_saved_as_checked(
        self, qtbot, window, glance, tmp_path, monkeypatch
    ):
        page = glance()
        wrong = page.ids[0]
        page.good.click()
        qtbot.waitUntil(page.good.isEnabled, timeout=10_000)
        page.good.click()
        assert self.recorded(window, page) == 8
        page.go_back()
        page.go_back()
        page.tiles[0].click()
        window.run_model(page.ts)
        page = window.page
        qtbot.waitUntil(lambda: page.correct.isVisible(), timeout=10_000)
        assert page.correct.text() == "Correct 1 marked image"
        assert page.check.text() == "Check at a glance (20)"  # 27 less the other 7
        target = page.plan.target
        assert overview.known(target).unchecked == 20

        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        window.save_for_cellprofiler(target)
        wait_end(qtbot, window)
        assert "1 you marked still needs correcting." in window.message.text.text()
        (table,) = (tmp_path / "out").glob("*/load_data.csv")
        assert pd.read_csv(table)["Metadata_Checked"].tolist().count("no") == 20

        target.review(
            ScriptedAnnotator(
                np.zeros_like, review_fn=lambda p, m: np.eye(*m.shape, dtype=m.dtype)
            ),
            ids=[wrong],
        )
        assert run_model.marked(target) == []
        assert overview.known(target).unchecked == 19

    def test_the_image_with_the_keyboard_has_the_focus_colour(
        self, qapp, window, glance
    ):
        tile = glance(n=8).tiles[0]
        theme.apply(qapp, "light")
        try:
            assert tile.hasFocus()
            picture = tile.grab().toImage()
            colours = {picture.pixelColor(5, y).name() for y in range(5, 60)}
            colours |= {picture.pixelColor(x, 30).name() for x in range(5)}
            assert theme.LIGHT.focus in colours
        finally:
            theme.apply(qapp, "dark")

    def test_a_marked_image_needs_correcting(self, qtbot, window, glance, monkeypatch):
        """Not "Correct: DMSO, img2", which reads as "is correct"."""
        page, drawn = glance(n=8), []
        monkeypatch.setattr(
            "omero_annotate_ai.app.glance.QPainter.drawText",
            lambda self, *a: drawn.append(a[-1]),
        )
        page.tiles[0].click()
        page.tiles[0].grab()
        assert drawn[-1].startswith("Needs correcting: ")

    def test_an_image_that_cannot_be_shown_is_not_checked(self, qtbot, window, glance):
        def lose_one(target):
            row = unchecked(target.rows, target.config, target.history.checked())[0]
            run_model.picture_path(target, row).unlink()
            next(
                target.bundle_dir.glob(f"annotation_output/{row.annotation_id}*")
            ).unlink()

        page = glance(n=8, before=lose_one)
        assert page.good.text() == "Save all 4 as checked"
        page.good.click()
        assert self.left == [True]
        window.go_home()
        assert self.recorded(window, page) == 4
        assert page.ids[0] not in page.ts.history.checked()

    def test_another_computer_draws_the_pictures(self, window, glance):
        def other_computer(target):
            for path in (target.bundle_dir / ".scratch" / "pictures").iterdir():
                path.unlink()
            for path in (target.bundle_dir / "annotation_output").glob("*.tif"):
                path.unlink()

        page = glance("omero", n=8, before=other_computer)
        assert page.good.text() == "Save all 5 as checked"
        page.good.click()
        window.go_home()
        assert self.recorded(window, page) == 5
        assert len(page.ts.omero_writes.checked(page.ts.table_id)) == 5

    def test_corrected_outlines_get_a_new_picture(self, lab, workers):
        target = outlined_set(lab(), workers)
        row = unchecked(target.rows, target.config, target.history.checked())[0]
        old = run_model.kept_picture(target, row)
        target.review(
            ScriptedAnnotator(
                np.zeros_like, review_fn=lambda p, m: np.eye(*m.shape, dtype=m.dtype)
            ),
            ids=[row.annotation_id],
        )
        row = next(r for r in target.rows if r.annotation_id == row.annotation_id)
        assert run_model.kept_picture(target, row) != old

    def test_space_shows_one_image_larger(self, qtbot, window, glance):
        page = glance(n=8)
        qtbot.keyClick(page.tiles[0], Qt.Key.Key_Space)
        assert page.sheet.currentWidget() is page.large
        qtbot.keyClick(page.large, Qt.Key.Key_Right)
        qtbot.keyClick(page.large, Qt.Key.Key_Return)
        assert page.marked == [page.ids[1]]
        qtbot.keyClick(page.large, Qt.Key.Key_Space)
        assert page.tiles[1].isChecked() and page.tiles[1].hasFocus()


class TestSample:
    def test_the_same_images_whatever_was_checked_before(self, lab, workers):
        target = outlined_set(lab(n=60), workers)
        before = run_model.random_sample(target)
        assert len(before.ids) == len(before.unchecked) == 20
        drawn = run_model.drawn_by_model(target.units(), target.config)
        assert set(before.ids) < {r.annotation_id for r in drawn}

        target.history.check(before.ids[:5])
        target.review(
            ScriptedAnnotator(
                np.zeros_like, review_fn=lambda p, m: np.eye(*m.shape, dtype=m.dtype)
            ),
            ids=before.ids[5:8],
        )
        after = run_model.random_sample(target)
        assert after.ids == before.ids
        assert len(after.unchecked) == 12 and after.corrected == 3

    def test_no_sample_of_a_few_images(self, lab, workers):
        target = outlined_set(lab(n=30), workers)
        assert run_model.random_sample(target) is None

    @pytest.mark.parametrize(
        ("corrected", "limits"), [(0, (0, 17)), (3, (5, 37)), (20, (83, 100))]
    )
    def test_between_how_many_of_100(self, corrected, limits):
        ids = tuple(str(i) for i in range(20))
        assert run_model.Sample(ids, (), corrected).of_100() == limits

    def test_the_page_says_it_once_all_are_checked(self, qtbot, window, lab, workers):
        target = outlined_set(lab(n=60), workers)
        window.run_model(target)
        page = window.page
        qtbot.waitUntil(lambda: page.check.isVisible(), timeout=10_000)
        assert table(page.groups)[-1][:3] == [
            "Drawn at random, to judge the whole run by",
            "20 images",
            "20 not checked",
        ]
        assert page.sampled.isHidden()
        sample = run_model.random_sample(target)
        target.history.check(sample.ids)
        page._show()
        assert "a person corrected none" in page.sampled.text()
        assert "between 0 and 17" in page.sampled.text()


class TestSaveForCellprofiler:
    def test_saves_and_offers_the_folder(
        self, qtbot, window, lab, tmp_path, monkeypatch
    ):
        lab = lab()
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        opened = []
        monkeypatch.setattr(save_cellprofiler, "open_folder", opened.append)
        window.save_for_cellprofiler(lab.ts)
        assert window.job_line.isVisible()
        wait_end(qtbot, window)
        folder = tmp_path / "out" / "fake_set_cellprofiler"
        assert (
            f"Saved 3 images for CellProfiler in {folder}."
            in window.message.text.text()
        )
        # a set of hand outlines is not the plate
        assert "need not be all of the plate" in window.message.text.text()
        assert "Run on all images outlines the others" in window.message.text.text()
        assert "need not be all of the plate" in (folder / "methods.txt").read_text()
        window.message.action.click()
        assert opened == [folder]
        (csv,) = folder.glob("*.csv")
        assert len(pd.read_csv(csv)) == 3

    def test_says_how_many_nobody_checked(
        self, qtbot, window, lab, tmp_path, monkeypatch, workers
    ):
        lab = lab()
        run = make_run(lab, workers)
        run_all(run)
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        window.save_for_cellprofiler(run.target)
        wait_end(qtbot, window)
        assert "checked the outlines of 7 of them" in window.message.text.text()
        (csv,) = (tmp_path / "out").glob("*/*.csv")
        assert pd.read_csv(csv)["Metadata_Checked"].tolist().count("yes") == 3
        assert "all of the plate" not in window.message.text.text()

    def test_says_what_is_missing(
        self, qtbot, window, lab, tmp_path, monkeypatch, workers
    ):
        run = make_run(lab(), workers)
        run_all(run, limit=2)
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        window.save_for_cellprofiler(run.target)
        wait_end(qtbot, window)
        said = window.message.text.text()
        assert said.startswith("Saved 5 of 10 images for CellProfiler in ")
        assert "5 are not outlined and not in the table." in said

    def test_stopping_and_a_full_disk(self, qtbot, window, lab, tmp_path, monkeypatch):
        lab = lab(outlined=6)
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *a: str(tmp_path / "out")
        )
        window.save_for_cellprofiler(lab.ts)
        window.job.stop()
        wait_end(qtbot, window)
        assert "Stopped after 1 of 6 images" in window.message.text.text()
        monkeypatch.setattr(
            save_cellprofiler.shutil, "disk_usage", lambda _: SimpleNamespace(free=100)
        )
        window.save_for_cellprofiler(lab.ts)
        wait_end(qtbot, window)
        assert "Choose a folder on another disk" in window.message.text.text()

    def test_one_job_at_a_time(self, qtbot, window, lab, tmp_path, monkeypatch):
        lab = lab()
        page = ready(qtbot, window, lab.ts)
        page.run.click()
        window.save_for_cellprofiler(lab.ts)
        assert "Wait until that is done" in window.message.text.text()
        wait_end(qtbot, window)
