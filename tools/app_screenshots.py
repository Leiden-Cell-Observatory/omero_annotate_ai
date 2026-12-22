"""Screenshots of every app page in both themes, with made-up data.

    pixi run -e dev python tools/app_screenshots.py [--out DIR]

Writes ``<page>-<theme>.png`` at 1240 x 800 (dialogs at their own size) to DIR,
default ``app-screenshots/``. Pages with the image canvas need OpenGL: run under
``xvfb-run -a`` with ``QT_QPA_PLATFORM=xcb`` on Linux without a display.
"""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMERO_ANNOTATE_AI_HOME", tempfile.mkdtemp(prefix="oai-shots-"))

sys.path.insert(0, str(Path(__file__).parents[1]))  # the tests' in-memory OMERO

import numpy as np  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QWidget  # noqa: E402

from omero_annotate_ai.app import theme  # noqa: E402
from omero_annotate_ai.app.models import ModelError, ModelWorkers  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.sources.base import ImageMeta  # noqa: E402

Shot = Callable[[MainWindow], QWidget]


def sets(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.sets_page import SetEntry, SetsPage

    page = SetsPage(window)
    page.account.setText("maria @ omero.example.org, Organoid lab")
    page._show(  # noqa: SLF001 - made-up data instead of a listing
        [
            SetEntry(
                Path("a"),
                "Organoids, brightfield",
                "on this computer",
                "14 of 60 images",
            ),
            SetEntry(
                812,
                "HeLa nuclei, plate 3",
                "OMERO omero.example.org",
                "30 of 30 images",
            ),
            SetEntry(
                790,
                "Liver sections, DAPI",
                "OMERO omero.example.org",
                "2 of 45 images",
            ),
            SetEntry(
                Path("b"),
                "Neurons, max projection",
                "on this computer",
                "0 of 24 images",
            ),
        ]
    )
    page.status.setText("")
    window.show_page(page)
    return window


def login(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.login import LoginDialog

    sets(window)
    dialog = LoginDialog(window)
    dialog.server.setCurrentIndex(0)
    dialog.host.setText("omero.example.org")
    dialog.user.setText("maria")
    dialog._show_error(  # noqa: SLF001 - how a failed login looks
        "Could not log in to OMERO: check the server, username and password"
    )
    return dialog


def account(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.account import Account, AccountButton, Group
    from omero_annotate_ai.omero.simple_connection import KnownServer
    from omero_annotate_ai.omero.tokens import SavedLogin

    host = "omero.example.org"
    button = AccountButton(window)
    window.conn, window.server = Mock(), f"maria @ {host}"
    lab = Group(3, "Organoid lab", "write")
    groups = (lab, Group(4, "Imaging course", "look"), Group(5, "Maria", "private"))
    button.account = Account("maria", "Maria de Boer", lab, groups)
    known = [
        KnownServer(host, None, name, None, SavedLogin(host, None, name, "key"))
        for name in ("maria", "ben")
    ]
    menu = button.build_menu(known)
    menu.setParent(None)
    return menu


def _made_up_set(window: MainWindow, *, look_only: bool = False) -> Any:
    """A set of Maria's and Ben's on the tests' in-memory OMERO."""
    from datetime import UTC, datetime, timedelta

    from omero_annotate_ai.core.annotation_config import SessionRecord
    from tests.fakes import create_set, omero_set

    config, source, omero = omero_set(None, n_images=36)
    config.name = "Organoids, brightfield"
    omero.owner, omero.writers = "maria", () if look_only else None
    ts = create_set(config, source, omero, Path(tempfile.mkdtemp()))
    now = datetime.now()
    ts._config.sessions = [  # noqa: SLF001 - made-up history
        SessionRecord(id=n, user=user, started=t, ended=t, note=note)
        for n, user, t, note in (
            (1, "maria", now - timedelta(days=1), None),
            (2, "ben", now - timedelta(hours=2), "I skipped the ones out of focus"),
        )
    ]
    compounds = ("DMSO", "Nutlin-3a 1 µM", "Nutlin-3a 10 µM")
    for i, row in enumerate(ts.rows):
        row.well = f"{'ABC'[i // 12]}{i % 12 + 1}"
        row.well_metadata = {"Compound": compounds[i // 12]}
        if i % 12 < 7 - 2 * (i // 12):
            ben = i // 12 == 1 or i in (24, 25)
            row.session, row.processed = 2 if ben else 1, True
            row.n_objects = 6 + (i * 7) % 9
            at = now - (timedelta(minutes=90) if ben else timedelta(days=1))
            row.annotation_updated_at = at.isoformat()
    for row, user, hours in (
        (ts.rows[8], "ben", 0.5),
        (ts.rows[9], "ben", 0.5),
        (ts.rows[20], "chris", 9.0),
        (ts.rows[21], "maria", 1.0),
    ):
        at = datetime.now(UTC) - timedelta(hours=hours)
        row.claimed_by, row.claimed_at = f"3@{user}/host", at.isoformat()
    ts.omero_writes.write_rows(ts.conn, ts.table_id, ts.rows)
    ts.publish_config()
    user = "ben" if look_only else "maria"
    ts.conn = omero.conn(user)
    ts.access = omero.access(ts.conn, ts.table_id, None)
    window.explore = lambda ts: None
    return ts


def overview(window: MainWindow, *, look_only: bool = False) -> QWidget:
    from omero_annotate_ai.app.overview import OverviewPage, read

    page = OverviewPage(window, _made_up_set(window, look_only=look_only))
    page.account.setText("maria @ omero.example.org, Organoid lab")
    names = {"maria": "Maria de Boer", "ben": "Ben Visser", "chris": "Chris Bakker"}
    page.facts = read(page.ts)
    page.facts.names = names
    page._show()  # noqa: SLF001 - without the IO worker
    window.show_page(page)
    return window


def publish(window: MainWindow) -> QWidget:
    from bioimage_annotation_schema import datamodel as bas

    from omero_annotate_ai.app.publish import PublishDialog

    ts = _made_up_set(window)
    ts.describe(
        description="Nuclei of HeLa cells after 24 hours of treatment.",
        authors=[
            bas.Person(first_name="Maria", last_name="de Boer"),
            bas.Person(first_name="Ben", last_name="Visser"),
        ],
    )
    dialog = PublishDialog(window, ts)
    dialog.fit()
    return dialog


class MadeUpStacks:
    """An image source with organoids in brightfield (sharp in slice 9) and GFP."""

    def get_image(self, image_id: int) -> int:
        return image_id

    def metadata(self, image: int) -> ImageMeta:
        return ImageMeta(f"omero:image:{image}", "well", 1, 2, 15, 900, 1200, "uint16")

    def read_plane(self, image: int, *, t: int, c: int, z: int, region=None):
        import cv2
        import numpy as np

        rng = np.random.default_rng(image)
        bright = np.full((900, 1200), 9000, np.float32)
        green = np.full((900, 1200), 200, np.float32)
        for _ in range(14):
            x, y = int(rng.integers(60, 1140)), int(rng.integers(60, 840))
            size = int(rng.integers(28, 70)), int(rng.integers(28, 70))
            for grey, scale in ((5200, 1.0), (7600, 0.88), (6900, 0.5)):
                axes = int(size[0] * scale), int(size[1] * scale)
                cv2.ellipse(bright, (x, y), axes, 0, 0, 360, grey, -1, cv2.LINE_AA)
            axes = size[0] // 2, size[1] // 2
            cv2.ellipse(green, (x, y), axes, 0, 0, 360, 3000, -1, cv2.LINE_AA)
        plane = cv2.GaussianBlur(green if c else bright, (0, 0), 1 + 1.8 * abs(z - 8))
        noise = np.random.default_rng(z).normal(0, 60, plane.shape)
        return np.clip(plane + noise, 0, 65535).astype(np.uint16)


def new_set(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app import new_set as module
    from omero_annotate_ai.planning import ImageInfo

    sets(window)
    module.OmeroImageSource = lambda conn: MadeUpStacks()  # type: ignore[assignment]
    drugs = ("DMSO", "Cisplatin", "Olaparib", "Paclitaxel", "Untreated")
    wells = {
        i: {"Treatment": drugs[(i // 2) % 5], "Dose": ("1 µM", "10 µM")[i % 2]}
        for i in range(96)
    }
    images = [
        ImageInfo(
            f"omero:image:{i * 4 + f}", "7", f"{'ABCDEFGH'[i // 12]}{i % 12 + 1}", kv
        )
        for i, kv in wells.items()
        for f in range(4)
    ]
    dialog = module.NewSetDialog(window)
    browser = dialog.browser
    browser._conn, browser._picks = object(), [812]  # noqa: SLF001 - made-up data
    browser._all = [
        ("Organoid screen, plate 1", 811),
        ("Organoid screen, plate 2", 812),
    ]  # noqa: SLF001
    browser.group.addItem("Organoids")
    browser.owner.addItem("Me")
    browser.container_type.setCurrentText("plate")
    browser._show()  # noqa: SLF001
    dialog._show_found(  # noqa: SLF001
        module.Found(
            "Organoid screen, plate 2", images, ["Brightfield", "GFP"], 15, 1, wells
        )
    )
    dialog.rows[1].show = True
    dialog._sync_channels()  # noqa: SLF001
    while dialog.sample.stack(1) is None:
        QApplication.processEvents()
    return dialog


def new_set_more(window: MainWindow) -> QWidget:
    dialog = new_set(window)
    dialog.show()
    dialog.more.click()
    dialog.patches.setChecked(True)
    dialog.wells.add.click()
    QTest.qWait(200)  # it scrolls to the options
    return dialog


def models(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.models_dialog import ModelsDialog

    def entry(model: str, test: dict | None, gb: float) -> dict:
        packages = {"micro-sam": "2.0.2", "cellpose": "4.2.1.1", "torch": "2.14.1"}
        record = {"test": test, "build_name": "NVIDIA", "packages": packages}
        record = record if test else None
        return {"model": model, "installed": record, "refusal": "", "gb": gb}

    fast = {"ok": True, "device": "cuda:0", "seconds": 0.3}
    dialog = ModelsDialog(window)
    dialog.show_status(
        {
            "why": "The models use the NVIDIA RTX A4000.",
            "writable": True,
            "app": {"python": "3.12", "packages": {"omero-annotate-ai": "0.6.1"}},
            "models": [
                entry("microsam", fast, 7.5),
                entry("cellpose4", {**fast, "seconds": 0.6}, 7.5),
                entry("cellpose3", None, 0.8),
                entry("stardist", None, 6.5),
            ],
        }
    )
    dialog._busy("Adding StarDist")  # noqa: SLF001 - how adding looks
    dialog.show_line("Installing StarDist: 2.3 of about 6.5 GB")
    return dialog


class StandInModel(ModelWorkers):
    """Finds the bright cells of :func:`_plate`, without any model."""

    def propose(self, model: str, pixels: Any, params: Any) -> Any:
        from scipy import ndimage

        time.sleep(0.05)
        if pixels[0, 0] == 0:
            raise ModelError("Cellpose 4 could not find objects: the image is empty")
        smooth = ndimage.gaussian_filter(pixels.astype(np.float32), 2)
        return ndimage.label(smooth > 1500)[0].astype(np.uint32)


def _cells(image_id: int, count: int) -> Any:
    """A 512 x 512 image with ``count`` cells."""
    import cv2

    rng = np.random.default_rng(image_id)
    image = np.full((512, 512), 300, np.float32)
    for _ in range(count):
        centre = int(rng.integers(20, 490)), int(rng.integers(20, 490))
        axes = int(rng.integers(10, 17)), int(rng.integers(8, 13))
        if count > 100:  # debris
            axes = 4, 3
        turn = float(rng.integers(0, 180))
        cv2.ellipse(image, centre, axes, turn, 0, 360, 4200, -1, cv2.LINE_AA)
    noise = rng.normal(0, 120, image.shape)
    return np.clip(cv2.GaussianBlur(image, (0, 0), 2) + noise, 1, 65535)


def _plate(window: MainWindow) -> tuple[Any, Any]:
    """A set on 12 of 60 images of a plate with four conditions, with a model."""
    from omero_annotate_ai.annotators import ScriptedAnnotator
    from omero_annotate_ai.processing.model_record import ModelInfo
    from omero_annotate_ai.trainingset import TrainingSet
    from tests.fakes import create_set, omero_set, plate_uris

    config, source, omero = omero_set(None, n_images=60)
    config.name, config.storage = "HeLa nuclei, plate 3", "local"
    compounds = ("DMSO", "Nutlin-3a 1 µM", "Nutlin-3a 10 µM", "Untreated")
    drugs = {i: {"Compound": compounds[(i - 1) // 15]} for i in source.arrays}
    for i in source.arrays:
        count = {31: 0, 44: 0, 8: 160}.get(i, 45 - 9 * ((i - 1) // 15 % 3) + i % 6)
        source.arrays[i] = _cells(i, count).astype(np.uint16)[None, None, None]
    source.arrays[57][:] = 0
    TrainingSet.get_image_uris = plate_uris(drugs)  # type: ignore[method-assign]
    window.models = StandInModel(prefix=lambda _: None)
    chosen = [i for i in source.arrays if i % 5 == 0]
    config.training.train_n, config.split.seed = len(chosen), 1
    ts = create_set(
        config, source, omero, window.home, images=list(map(source.get_image, chosen))
    )
    for row in ts.rows:
        row.well_metadata = drugs[row.image_id]
    ts.annotate(ScriptedAnnotator(lambda p: window.models.propose("", p, {})))
    images = [
        {
            "annotation_id": r.annotation_id,
            "image": r.image_uri,
            "split": "test" if n % 3 == 0 else "training",
            "used": True,
            "conditions": dict(r.well_metadata),
            "mask_digest": r.mask_digest,
            **(
                {"score": {"truth": 40, "matched": 36, "extra": 2}}
                if n % 3 == 0
                else {}
            ),
        }
        for n, r in enumerate(ts.rows)
    ]
    record = {
        "set": {"trained_channels": [0]},
        "training": {"trainer": "cellpose", "version": "4.2.1.1", "params": {}},
        "scoring": {"params": {"diameter": 0.0}},
        "images": images,
    }
    score = {"images": 4, "truth": 160, "matched": 144, "extra": 8}
    info = ModelInfo(
        "Nuclei", None, "2026-12-21T10:00:00", 8, score, None, "a" * 64, record
    )
    folder = ts.bundle_dir / "models"
    folder.mkdir()
    (folder / info.file_name).touch()
    (folder / f"{info.file_name}.json").write_text(info.to_json(), "utf-8")
    return ts, info


def _until(ready: Callable[[], bool]) -> None:
    for _ in range(3000):
        QApplication.processEvents()
        if ready():
            return
        time.sleep(0.01)
    raise TimeoutError("The page did not get there")


def run_ready(window: MainWindow) -> QWidget:
    ts, _ = _plate(window)
    window.run_model(ts)
    page: Any = window.page
    page.account.setText("maria @ omero.example.org, Organoid lab")
    _until(lambda: page.run.isEnabled() and page.plan and not page.plan.trying)
    return window


def run_running(window: MainWindow) -> QWidget:
    run_ready(window)
    page: Any = window.page
    page.run.click()
    _until(lambda: window.job is not None and window.job.done >= 24)
    return window


def run_elsewhere(window: MainWindow) -> QWidget:
    run_running(window)
    sets(window)
    return window


def run_stopped(window: MainWindow) -> QWidget:
    run_running(window)
    page: Any = window.page
    page.stop.click()
    _until(lambda: window.job is None and page.run.text().startswith("Continue"))
    return window


def run_done(window: MainWindow) -> QWidget:
    run_ready(window)
    page: Any = window.page
    page.run.click()
    _until(lambda: window.job is None and page.save.isVisibleTo(page))
    target = page.plan.target
    target.mark_checked([r.annotation_id for r in target.rows if r.image_id in (31, 8)])
    page._show()  # noqa: SLF001 - with some outlines checked
    return window


def run_judged(window: MainWindow) -> QWidget:
    from datetime import datetime

    from omero_annotate_ai.app import run_model
    from omero_annotate_ai.core.annotation_config import SessionRecord

    run_done(window)
    page: Any = window.page
    target = page.plan.target
    sample = run_model.random_sample(target.units(), target.config)
    assert sample is not None
    target._config.sessions.append(  # noqa: SLF001 - a person's corrections
        SessionRecord(id=99, user="maria", kind="review", started=datetime.now())
    )
    for row in target.rows:
        if row.annotation_id in sample.ids[:2]:
            row.session, row.segmented_with = 99, "Cellpose"
    target.mark_checked(sample.ids)
    page._show()  # noqa: SLF001
    return window


def run_glance(window: MainWindow) -> QWidget:
    run_done(window)
    page: Any = window.page
    page.check.click()
    page = window.page
    page.account.setText("maria @ omero.example.org, Organoid lab")
    _until(page.good.isEnabled)
    for i in (2, 5):
        page.tiles[i].click()
    page.tiles[5].setFocus()
    return window


def run_glance_large(window: MainWindow) -> QWidget:
    run_glance(window)
    page: Any = window.page
    page.tiles[5].enlarge.emit()
    return window


def run_no_model(window: MainWindow) -> QWidget:
    ts, info = _plate(window)
    (ts.bundle_dir / "models" / info.file_name).unlink()
    window.run_model(ts)
    page: Any = window.page
    _until(lambda: page.summary.text() == "No model yet")
    return window


def run_interrupted(window: MainWindow) -> QWidget:
    sets(window)
    window.job_line.offer(
        "The model was not done with HeLa nuclei, plate 3, all images when the app was "
        "closed.",
        lambda: None,
        lambda: None,
    )
    return window


SHOTS: dict[str, Shot] = {
    "run-ready": run_ready,
    "run-running": run_running,
    "run-elsewhere": run_elsewhere,
    "run-stopped": run_stopped,
    "run-done": run_done,
    "run-judged": run_judged,
    "run-glance": run_glance,
    "run-glance-large": run_glance_large,
    "run-no-model": run_no_model,
    "run-interrupted": run_interrupted,
    "sets": sets,
    "login": login,
    "account": account,
    "models": models,
    "overview": overview,
    "publish": publish,
    "overview-look-only": lambda window: overview(window, look_only=True),
    "new-set": new_set,
    "new-set-more": new_set_more,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("app-screenshots"))
    parser.add_argument("pages", nargs="*", default=list(SHOTS), help="pages to take")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    app = QApplication.instance() or QApplication([])
    for name in args.pages:
        for theme_name in ("dark", "light"):
            theme.apply(app, theme_name)
            window = MainWindow(models=ModelWorkers(prefix=lambda _: None))
            window.resize(1240, 800)
            widget = SHOTS[name](window)
            widget.show()
            for _ in range(5):
                app.processEvents()
            path = args.out / f"{name}-{theme_name}.png"
            widget.grab().save(str(path))
            print(path)
            if window.job is not None:
                window.job.close()  # the window would ask
                window.job = None
            widget.close()
            window.close()


if __name__ == "__main__":
    main()
