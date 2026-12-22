# pyright: reportArgumentType=false, reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# pyright: reportIndexIssue=false, reportOptionalMemberAccess=false
# (stand-ins; what the check is for: a function of the app that got other arguments)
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
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMERO_ANNOTATE_AI_HOME", tempfile.mkdtemp(prefix="oai-shots-"))

sys.path.insert(0, str(Path(__file__).parents[1]))  # the tests' in-memory OMERO

import numpy as np  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QWidget  # noqa: E402

from omero_annotate_ai.app import theme  # noqa: E402
from omero_annotate_ai.app.models import ModelError, ModelWorkers  # noqa: E402
from omero_annotate_ai.app.train_page import TrainPage  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.bundle import pixel_digest  # noqa: E402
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
            SetEntry(
                816,
                "HeLa nuclei, plate 3, all images",
                "OMERO omero.example.org",
                "384 of 384 images, outlined by a model, 354 not checked",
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


def _made_up_set(
    window: MainWindow, *, look_only: bool = False, outlined: bool = False
) -> Any:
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
        if outlined or i % 12 < 7 - 2 * (i // 12):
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
        if not outlined:
            row.claimed_by, row.claimed_at = f"3@{user}/host", at.isoformat()
    ts.omero_writes.write_rows(ts.conn, ts.table_id, ts.rows)
    ts.publish_config()
    user = "ben" if look_only else "maria"
    ts.conn = omero.conn(user)
    ts.access = omero.access(ts.conn, ts.table_id, None)
    return ts


def overview(window: MainWindow, **how: bool) -> QWidget:
    from omero_annotate_ai.app.overview import OverviewPage, read

    page = OverviewPage(window, _made_up_set(window, **how))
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
    dialog.resize(1160, 740)  # as on a screen with room for it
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


def _made_up_image(row: Any) -> tuple[Any, Any]:
    """Organoids, and the outlines somebody drew of them."""
    import cv2
    import numpy as np

    pixels = MadeUpStacks().read_plane(row.image_id, t=0, c=0, z=8)
    dark = cv2.GaussianBlur(pixels.astype(np.float32), (0, 0), 4) < 8300
    _, mask = cv2.connectedComponents(dark.astype(np.uint8))
    return pixels, mask.astype(np.uint16)


LEARNED = [{"split": "training"}] * 20 + [{"split": "validation"}] * 5


def _trained(name: str, score: tuple[int, int, int], **changes: Any) -> Any:
    """A made-up model: 5 test images, 2 of them under Nutlin-3a 10 µM."""
    from dataclasses import asdict, replace

    from omero_annotate_ai.processing.model_record import ModelInfo
    from omero_annotate_ai.processing.scoring import Score

    def counts(truth: int, matched: int, extra: int) -> dict[str, int]:
        return {"images": 5, **asdict(Score(truth, matched, extra))}

    images = [
        {
            "annotation_id": f"none{i}",
            "split": "test",
            "mask_digest": "",
            "conditions": {"Compound": "Nutlin-3a 10 µM" if i > 2 else "DMSO"},
            "score": asdict(Score(*found)),
        }
        for i, found in enumerate(
            ((20, 20, 1), (19, 19, 0), (17, 17, 2), (18, 14, 1), (17, 13, 2))
        )
    ]
    info = ModelInfo(
        name,
        None,
        "2026-12-21T14:05:00+01:00",
        20,
        counts(*score),
        counts(91, 70, 9),
        "0" * 64,
        {"images": images + LEARNED, "scoring": {"untrained": counts(91, 52, 21)}},
    )
    return replace(info, **changes)


def train(
    window: MainWindow, *, models: tuple[Any, ...] = (), **changes: Any
) -> QWidget:
    """The training page as it is for a set of Maria's; ``changes`` to its facts."""
    from dataclasses import replace

    from omero_annotate_ai.app import mistakes, training

    ts = _made_up_set(window)
    window.run_model = lambda ts, model: None  # type: ignore[attr-defined]
    page = TrainPage(window, ts)
    page._read = lambda do, then: then(do())  # noqa: SLF001 - without the IO worker
    facts = training.Facts(ts.units(), 20, 5, 5, "", "", (), True, "", True, models=())
    page.facts = replace(facts, models=models, **changes)
    page.shown = models[0].info.digest if models else ""
    page.name.setText(f"{ts.name} {len(models) + 1}")
    with patch.multiple(
        mistakes,
        read_pixels=lambda ts, row: _made_up_image(row)[0],
        read_mask=lambda ts, row: _made_up_image(row)[1],
    ):
        page._show()  # noqa: SLF001 - without the IO worker
    window.show_page(page)
    return window


NO_GPU = "That takes an NVIDIA graphics card, and this computer has none."


def train_refused(window: MainWindow) -> QWidget:
    return train(
        window,
        problem="Training needs at least 5 outlined images to learn from and 1 to "
        "steer. This set has 3 and 0.",
        outline=("a", "b", "c"),
    )


def train_running(window: MainWindow) -> QWidget:
    train(window)
    page: Any = window.page
    page._begin("Training Organoids, brightfield 1", Path(), ours=False)  # noqa: SLF001
    page.busy_reason = lambda: ""  # or closing the window would ask
    page._since -= 1520  # noqa: SLF001
    page._tick()  # noqa: SLF001
    page.stage.setText("Training on 20 images")
    page._line(">>> n_epochs=100,")  # noqa: SLF001
    for done, at in ((0, 14), (5, 88), (10, 160), (20, 312)):
        page._line(f"{done}, train_loss=0.1, time {at}.0s")  # noqa: SLF001
    return window


def train_failed(window: MainWindow) -> QWidget:
    train(window)
    page: Any = window.page
    page.refresh = lambda: None
    page._ours = True  # noqa: SLF001
    page._failed(  # noqa: SLF001
        "The graphics card ran out of memory. Close other programs that use it and "
        "train again.",
        "torch.OutOfMemoryError",
    )
    return window


def train_away(window: MainWindow) -> QWidget:
    folder = Path("/data/groups/organoids/organoids-brightfield-1-training-20261221")
    with patch.object(TrainPage, "_waiting", return_value=folder):
        return train(window, no_gpu=NO_GPU)


def train_result(
    window: MainWindow, score: tuple[int, int, int] = (91, 83, 6), **changes: Any
) -> QWidget:
    from omero_annotate_ai.app.training import Model

    second = _trained("Organoids, brightfield 2", score, **changes)
    rows = _made_up_set(window).units()
    wrong = ([2, 5, 9], [[560, 900], [540, 1000], [620, 1040], [650, 930]]), ([4], [])
    for image, row, (missed, extra) in zip(
        second.record["images"], rows, wrong, strict=False
    ):
        _, mask = _made_up_image(row)
        image["annotation_id"] = row.annotation_id
        image["mask_digest"] = pixel_digest(mask)
        image["mistakes"] = {"missed": missed, "not_there": [extra] if extra else []}
    first = _trained("Organoids, brightfield 1", (91, 61, 18), digest="1" * 64)
    return train(
        window, models=(Model(second, True, True, ""), Model(first, False, True, ""))
    )


def train_weak(window: MainWindow) -> QWidget:
    """A model that misses more in treated wells."""

    def image(drug: str, matched: int) -> dict[str, Any]:
        score = {"truth": 20, "matched": matched, "extra": 1}
        return {"split": "test", "conditions": {"Compound": drug}, "score": score}

    images = [image("DMSO", 19)] * 3 + [image("Nutlin-3a 10 µM", 10)] * 2
    before = {"images": 5, "truth": 100, "matched": 40, "extra": 9}
    record = {"images": images + LEARNED, "scoring": {"untrained": before}}
    return train_result(window, (100, 77, 5), record=record, score_half=None)


def train_broken(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.training import Model

    model = _trained("Organoids, brightfield 1", (91, 0, 0), score_half=None)
    learned = {"images": 5, "truth": 88, "matched": 0, "extra": 0}
    model.record["scoring"]["learned"] = learned
    return train(window, models=(Model(model, True, True, ""),))


def _organoids(seed: int) -> tuple[Any, Any]:
    """A made-up brightfield image of organoids, and their outlines."""
    import cv2

    rng = np.random.default_rng(seed)
    image, truth = np.full((900, 1400), 9000, np.float32), np.zeros((900, 1400), "u4")
    for i in range(12):
        x = 170 + (i % 4) * 340 + int(rng.integers(-40, 40))
        y = 150 + (i // 4) * 285 + int(rng.integers(-30, 30))
        size, turn = rng.integers(62, 100, 2), int(rng.integers(0, 180))
        for grey, scale in ((4600, 1.0), (7300, 0.9), (6700, 0.55)):
            axes = tuple(int(v * scale) for v in size)
            cv2.ellipse(image, (x, y), axes, turn, 0, 360, grey, -1, cv2.LINE_AA)
        outline = truth.view(np.int32)
        cv2.ellipse(outline, (x, y), tuple(map(int, size)), turn, 0, 360, i + 1, -1)
    image = cv2.GaussianBlur(image, (0, 0), 1.5) + rng.normal(0, 90, image.shape)
    return image.astype(np.uint16), truth


class _MadeUpModels:
    """Answers with the made-up outlines, at once."""

    def __init__(self, truth: Any) -> None:
        self.truth = truth

    starting = ""

    def available(self, model: str) -> bool:
        return model in ("microsam", "cellpose4")

    def embed(self, *_: Any) -> None: ...

    def outline(self, key: str, prompt: Any) -> Any:
        y, x, _ = prompt.points[0]
        return self.truth == self.truth[int(y), int(x)]

    def made_with(self, model: str, params: Any) -> str:
        return f"{model}:made-up"

    def close(self) -> None: ...


def _annotating(window: MainWindow, kept: tuple[int, ...]) -> Any:
    """The annotate screen with these objects kept, once nothing more happens."""
    ts = _made_up_set(window)
    image, truth = _organoids(4)
    for number in ts.image_source.arrays:
        ts.image_source.arrays[number] = image[None, None, None]
    window.models.close()
    window.models = _MadeUpModels(truth)  # type: ignore[assignment]
    window.show()
    window.annotate(ts)
    page: Any = window.page
    page.busy_reason = lambda: ""  # so that closing the window asks nothing
    _until(lambda: page.image is not None and len(set(page.asking.progress)) == 1)
    for number in kept:
        page._keep(truth == number)  # noqa: SLF001
    _until(lambda: not page.suggest.expects(page.image.annotation_id, len(kept)))
    QTest.qWait(500)
    return page


def _middle(mask: Any) -> tuple[float, float]:
    ys, xs = mask.nonzero()
    return float(int(ys.mean())), float(int(xs.mean()))


def annotate(window: MainWindow) -> QWidget:
    """Two objects kept, one of them selected, the mouse on a third."""
    page = _annotating(window, (1, 6))
    truth = page.window_.models.truth
    page.canvas.clicked.emit(*_middle(truth == 1), False)
    page.canvas.hovered.emit(*_middle(truth == 10))
    QTest.qWait(300)
    return window


def annotate_suggested(window: MainWindow) -> QWidget:
    """After three objects the others are suggested."""
    _annotating(window, (1, 3, 6))
    return window


def annotate_places(window: MainWindow) -> QWidget:
    """All but two objects outlined, and the first of those two looked at."""
    page = _annotating(window, (1, 2, 3, 4, 5, 6, 7, 8, 9, 12))
    page.escape()  # as if micro-SAM had not found them
    _until(lambda: page.places.found)
    page.rule = "Every organoid, also when it touches the edge. No debris."
    page.places.next()
    QTest.qWait(100)
    return window


def annotate_preparing(window: MainWindow) -> QWidget:
    """An image of which part can be clicked already."""
    page = _annotating(window, ())
    page._say("Preparing what you see for clicking, 3 of 9 parts")  # noqa: SLF001
    return window


def annotate_empty(window: MainWindow) -> QWidget:
    """Accept on an image without objects."""
    _annotating(window, ()).accept()
    return window


def annotate_done(window: MainWindow) -> QWidget:
    page = _annotating(window, ())
    page._on_finished()  # noqa: SLF001
    _until(page.step_button.isVisible)
    return window


def _panel(window: MainWindow, opened: str) -> QWidget:
    """A panel of the annotate screen."""
    page = _annotating(window, (1, 6))
    getattr(page, opened)()
    return next(
        w for w in QApplication.topLevelWidgets() if w.isVisible() and w is not window
    )


def annotate_history(window: MainWindow) -> QWidget:
    """Who drew this image, and two earlier outlines to go back to."""
    from omero_annotate_ai.app.history_panel import HistoryPanel
    from omero_annotate_ai.history import Event

    page = _annotating(window, (1, 6))
    events = [
        Event("u", "2027-02-12T10:00:00+01:00", "anna", 1, "drawn", "a"),
        Event("u", "2027-02-20T10:00:00+01:00", "ben", 2, "changed", "b"),
        Event("u", "2027-03-02T10:00:00+01:00", "ben", 3, "changed", "c"),
        Event("u", "2027-03-03T10:00:00+01:00", "cleo", 4, "checked", "c"),
    ]
    mine = Event("u", "2027-03-01T10:00:00+01:00", "anna", 3, "unsaved", "d")
    panel = HistoryPanel(events, [mine], {"cleo": "Cleo de Vries"}, page)
    page.open_in_corner(panel)
    return panel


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


def _plate(window: MainWindow, *, weak: bool = False) -> tuple[Any, Any]:
    """A set on 12 of 60 images of a plate with four conditions, with a model; a
    ``weak`` one misses many objects in one of them."""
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

    def counts(row: Any) -> dict[str, int]:
        missed = 18 if weak and "10 µM" in row.well_metadata["Compound"] else 4
        return {"truth": 40, "matched": 40 - missed, "extra": 2}

    tested = (0, 1) if weak else (0,)
    images = [
        {
            "annotation_id": r.annotation_id,
            "image": r.image_uri,
            "split": "test" if n % 3 in tested else "training",
            "used": True,
            "conditions": dict(r.well_metadata),
            "mask_digest": r.mask_digest,
            **({"score": counts(r)} if n % 3 in tested else {}),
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


def run_ready(window: MainWindow, *, weak: bool = False) -> QWidget:
    ts, _ = _plate(window, weak=weak)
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


def run_done(window: MainWindow, *, weak: bool = False) -> QWidget:
    run_ready(window, weak=weak)
    page: Any = window.page
    page.run.click()
    _until(lambda: window.job is None and page.save.isVisibleTo(page))
    target = page.plan.target
    target.save_checked([r.annotation_id for r in target.rows if r.image_id in (31, 8)])
    page._show()  # noqa: SLF001 - with some outlines checked
    return window


def run_marked(window: MainWindow) -> QWidget:
    """Two images were marked at a glance, in a set with one doubtful condition."""
    from omero_annotate_ai.app import run_model
    from omero_annotate_ai.app.run_model import looked_at
    from omero_annotate_ai.rows import unchecked

    run_done(window, weak=True)
    page: Any = window.page
    target = page.plan.target
    open_ = unchecked(target.rows, target.config, looked_at(target))
    run_model.keep_marked(target, [r.annotation_id for r in open_[:2]])
    page._show()  # noqa: SLF001
    return window


def run_broken(window: MainWindow) -> QWidget:
    from omero_annotate_ai.processing.model_record import ModelInfo

    ts, info = _plate(window)
    path = ts.bundle_dir / "models" / f"{info.file_name}.json"
    info = ModelInfo.from_json(path.read_text("utf-8"))
    info.score.update(matched=0, extra=0)
    learned = {"images": 5, "truth": 88, "matched": 0, "extra": 0}
    info.record["scoring"]["learned"] = learned
    path.write_text(info.to_json(), "utf-8")
    window.run_model(ts)
    page: Any = window.page
    _until(lambda: page.plan and not page.plan.trying)
    return window


def run_judged(window: MainWindow) -> QWidget:
    from datetime import datetime

    from omero_annotate_ai.app import run_model
    from omero_annotate_ai.core.annotation_config import SessionRecord

    run_done(window)
    page: Any = window.page
    target = page.plan.target
    sample = run_model.random_sample(target)
    assert sample is not None
    target._config.sessions.append(  # noqa: SLF001 - a person's corrections
        SessionRecord(id=99, user="maria", kind="review", started=datetime.now())
    )
    for row in target.rows:
        if row.annotation_id in sample.ids[:2]:
            row.session, row.segmented_with = 99, "Cellpose"
    target.save_checked(sample.ids)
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


def cells(rng: Any, n: int, size: float, side: int) -> tuple[Any, Any]:
    """A made-up field of ``n`` cells, about ``size`` pixels in radius, touching and
    uneven: ``(image, mask)``."""
    ramp = np.arange(side, dtype=np.float32) / side * rng.uniform(1, 3)
    image = np.tile(300 + 120 * np.sin(ramp + rng.uniform(0, 6)), (side, 1))
    mask = np.zeros((side, side), np.uint16)
    placed = 0
    for _ in range(n * 6):
        if placed == n:
            break
        cy, cx = rng.uniform(0, side, 2)
        r = size * rng.uniform(0.65, 1.35)
        box = tuple(
            slice(max(0, int(c - 2 * r)), min(side, int(c + 2 * r))) for c in (cy, cx)
        )
        y, x = np.mgrid[box]
        angle = np.arctan2(y - cy, x - cx)
        wobble = 1 + sum(
            rng.uniform(0, 0.16 / k) * np.cos(k * angle + rng.uniform(0, 6))
            for k in range(2, 6)
        )
        far = np.hypot(y - cy, (x - cx) * rng.uniform(0.75, 1.25)) / (r * wobble)
        inside = (far < 1) & (mask[box] == 0)
        if inside.sum() < 0.8 * np.pi * r * r:
            continue
        placed += 1
        mask[box][inside] = placed
        body = rng.uniform(900, 2600) * np.clip(1.15 - far**2, 0, 1) ** 0.6
        body[np.hypot(y - cy - r * 0.15, x - cx + r * 0.1) < r * 0.38] *= 1.35
        image[box][inside] = np.maximum(image[box], body)[inside]
    image += rng.normal(0, 90, image.shape)
    return np.clip(image, 0, 65535).astype(np.uint16), mask


def drug_screen(home: Path, n: int = 60, side: int = 512) -> Any:
    """A local set of ``n`` images from a drug screen, outlined by three people. Some
    mistakes are planted: a forgotten speck, two cells in one outline, a loose piece."""
    from datetime import datetime, timedelta

    import tifffile

    from omero_annotate_ai.bundle import (
        input_path,
        local_bundle,
        mask_path,
        pixel_digest,
    )
    from omero_annotate_ai.core.annotation_config import (
        SessionRecord,
        create_default_config,
    )
    from omero_annotate_ai.rows import Row
    from omero_annotate_ai.trainingset import TrainingSet

    rng = np.random.default_rng(7)
    start = datetime.now() - timedelta(days=20)
    config = create_default_config()
    config.name, config.storage = "Organoids, drug screen", "local"
    config.identity.local_uuid = "screen"
    config.split.stratify_by = ["Drug"]
    people = ("maria", "jonas", "wei")
    config.sessions = [
        SessionRecord(id=i, started=start, user=who, note=note)
        for i, (who, note) in enumerate(
            zip(people, ("", "Out of focus ones left out", ""), strict=True), 1
        )
    ]
    bundle = local_bundle(home, "screen", config.name)
    # Per drug: how many cells an image has, and how large they are.
    drugs = {"DMSO": (26, 34), "Olaparib": (14, 48), "Taxol": (38, 22)}
    rows = []
    for i in range(n):
        drug = list(drugs)[i * len(drugs) // n]
        usual, size = drugs[drug]
        count = int(rng.normal(usual, usual * 0.15))
        if i % 41 == 7:
            count = 3
        image, mask = cells(rng, count, size * side / 512, side)
        if i % 13 == 5:
            mask[6:9, 6:8] = mask.max() + 1
        elif i % 13 == 8:
            y, x = np.argwhere(mask == 1).mean(axis=0)
            _, dy, dx = min(
                (np.hypot(*away), *away)
                for k in range(2, mask.max() + 1)
                for away in [np.argwhere(mask == k).mean(axis=0) - (y, x)]
            )
            near = mask[int(y + dy), int(x + dx)]
            mask[mask == near] = 1
        elif i % 26 == 11:
            y, x = np.argwhere(mask == 2)[0]
            mask[max(0, y - 8) : max(3, y - 5), x : x + 4] = 2
        row = Row(
            image_name=f"screen_{i + 1:03}.tif",
            image_uri=f"omero:image:{i + 1}",
            annotation_id=f"u{i + 1:04}",
            well=f"{'ABCDEFGH'[i // 12 % 8]}{i % 12 + 1}",
            field=str(i // 96),
            well_metadata={"Drug": drug, "Dose": f"{(1, 5, 10)[i % 3]} nM"},
            category=("training", "training", "training", "validation", "test")[i % 5],
        )
        for path, pixels in (
            (input_path(bundle, row.annotation_id), image),
            (mask_path(bundle, row.annotation_id), mask),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            tifffile.imwrite(path, pixels, compression="zlib")
        if i % 23 == 11:
            row.mark_excluded(1 + i % 3)
        elif i % 9 != 4:
            row.mark_processed()
            row.session = 1 + i % 3
            row.n_objects = np.count_nonzero(np.unique(mask))
            row.mask_digest = pixel_digest(mask)
            if i % 4 == 1:
                row.segmented_with = "cellpose4:cpsam diameter=60"
        when = (start + timedelta(hours=i * 480 / n)).isoformat()
        row.annotation_updated_at = when if row.processed else None
        rows.append(row)
    ts = TrainingSet(config, None, rows=rows, home=home, bundle=bundle)
    ts.save_config()
    ts.save_local_table()
    return ts


def explore(window: MainWindow, *, objects: bool = False) -> QWidget:
    window.explore(drug_screen(window.home))
    window.show()
    page = window.page
    _until(lambda: page.entries and not page.reader.pending)
    if objects:
        page.show_view(objects=True)
        _until(lambda: not page.to_measure)
        _settle(page)
    else:
        page.image_wall.go(2)
        page.image_wall.go(4, extend=True)
    return window


def explore_filtered(window: MainWindow) -> QWidget:
    page = explore(window).page
    page._choose("well:Drug", "Taxol", True)  # noqa: SLF001
    page._choose("Person", "jonas", True)  # noqa: SLF001
    _settle(page)
    return window


def explore_preview(window: MainWindow) -> QWidget:
    page = explore(window).page
    page.image_wall.go(1)
    page.toggle_preview()
    _settle(page)
    return window


def explore_odd(window: MainWindow) -> QWidget:
    page = explore(window).page
    page.odd.setChecked(True)
    _settle(page)
    return window


def explore_menu(window: MainWindow) -> QWidget:
    page = explore_filtered(window).page
    menu = page.filters["Condition"].menu()
    menu.popup(window.mapToGlobal(window.rect().center()))
    return menu


def objects_chosen(window: MainWindow) -> QWidget:
    """A range dragged over the solidity (outlines with a dent), some put aside."""
    page = explore(window, objects=True).page
    page._activate("solidity")  # noqa: SLF001
    edges = page.population.edges("solidity")
    page._brushed("solidity", (float(edges[0]), float(edges[22])))  # noqa: SLF001
    wall = page.object_wall
    wall.go(1)
    wall.go(3, extend=True)
    _settle(page)
    return window


def objects_people(window: MainWindow) -> QWidget:
    page = explore(window, objects=True).page
    page._set_group("Person")  # noqa: SLF001
    page._pick_group("jonas")  # noqa: SLF001
    _settle(page)
    return window


def objects_preview(window: MainWindow) -> QWidget:
    page = explore(window, objects=True).page
    page.object_wall.go(4)
    page.toggle_preview()
    _settle(page)
    return window


def _settle(page: Any) -> None:
    """Until all that is on screen was read."""
    page.wall.viewport().repaint()  # asks for what it lacks
    _until(lambda: not page.reader.pending)


def _until(ready: Callable[[], object]) -> None:
    for _ in range(6000):
        QApplication.processEvents()
        if ready():
            return
        QTest.qWait(10)
    raise TimeoutError("The page did not finish")


SHOTS: dict[str, Shot] = {
    "run-ready": run_ready,
    "run-running": run_running,
    "run-elsewhere": run_elsewhere,
    "run-stopped": run_stopped,
    "run-weak": lambda window: run_ready(window, weak=True),
    "run-broken": run_broken,
    "run-done": run_done,
    "run-marked": run_marked,
    "run-judged": run_judged,
    "run-glance": run_glance,
    "run-glance-large": run_glance_large,
    "run-no-model": run_no_model,
    "run-interrupted": run_interrupted,
    "sets": sets,
    "login": login,
    "account": account,
    "models": models,
    "annotate": annotate,
    "annotate-suggested": annotate_suggested,
    "annotate-places": annotate_places,
    "annotate-preparing": annotate_preparing,
    "annotate-empty": annotate_empty,
    "annotate-done": annotate_done,
    "annotate-models": lambda window: _panel(window, "choose_model"),
    "annotate-history": annotate_history,
    "annotate-rule": lambda window: _panel(window, "open_rule"),
    "annotate-keys": lambda window: _panel(window, "show_keys"),
    "overview": overview,
    "publish": publish,
    "overview-look-only": lambda window: overview(window, look_only=True),
    "overview-outlined": lambda window: overview(window, outlined=True),
    "train-refused": train_refused,
    "train-ready": train,
    "train-no-gpu": lambda window: train(window, no_gpu=NO_GPU),
    "train-not-installed": lambda window: train(window, installed=False),
    "train-elsewhere": train_away,
    "train-running": train_running,
    "train-failed": train_failed,
    "train-result": train_result,
    "train-weak": train_weak,
    "train-broken": train_broken,
    "explore": explore,
    "explore-filtered": explore_filtered,
    "explore-preview": explore_preview,
    "explore-odd": explore_odd,
    "explore-menu": explore_menu,
    "objects": lambda window: explore(window, objects=True),
    "objects-chosen": objects_chosen,
    "objects-people": objects_people,
    "objects-preview": objects_preview,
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
