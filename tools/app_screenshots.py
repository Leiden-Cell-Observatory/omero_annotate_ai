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
from collections.abc import Callable
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMERO_ANNOTATE_AI_HOME", tempfile.mkdtemp(prefix="oai-shots-"))

sys.path.insert(0, str(Path(__file__).parents[1]))  # the tests' in-memory OMERO

from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QApplication, QWidget  # noqa: E402

from omero_annotate_ai.app import theme  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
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


def _made_up_image(row: Any, *, with_mask: bool) -> Any:
    """Organoids, and the outlines somebody drew of them."""
    import cv2
    import numpy as np

    pixels = MadeUpStacks().read_plane(row.image_id, t=0, c=0, z=8)
    dark = cv2.GaussianBlur(pixels.astype(np.float32), (0, 0), 4) < 8300
    count, mask = cv2.connectedComponents(dark.astype(np.uint8))
    return Mock(pixels=pixels, initial_mask=mask.astype(np.uint16), count=count)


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
        {"images": images, "scoring": {"untrained": counts(91, 52, 21)}},
    )
    return replace(info, **changes)


def train(
    window: MainWindow, *, models: tuple[Any, ...] = (), **changes: Any
) -> QWidget:
    """The training page as it is for a set of Maria's; ``changes`` to its facts."""
    from dataclasses import replace

    from omero_annotate_ai.app import training

    ts = _made_up_set(window)
    window.run_model = lambda ts: None  # type: ignore[attr-defined]
    ts.prepare_item = _made_up_image
    page = TrainPage(window, ts)
    page._read = lambda do, then: then(do())  # noqa: SLF001 - without the IO worker
    facts = training.Facts(ts.units(), 20, 5, 5, "", "", (), True, "", True, models=())
    page.facts = replace(facts, models=models, **changes)
    page.shown = models[0].info.digest if models else ""
    page.name.setText(f"{ts.name} {len(models) + 1}")
    page._show()  # noqa: SLF001 - without the IO worker
    window.show_page(page)
    return window


NO_GPU = "That takes an NVIDIA graphics card, and this computer has none."


def train_refused(window: MainWindow) -> QWidget:
    return train(
        window,
        problem="Training needs at least 5 outlined images to learn from and 1 to "
        "check itself with. This set has 3 and 0.",
        outline=("a", "b", "c"),
    )


def train_running(window: MainWindow) -> QWidget:
    train(window)
    page: Any = window.page
    page._begin("Training Organoids, brightfield 1", Path(), ours=False)  # noqa: SLF001
    page.busy_reason = lambda: ""  # or closing the window would ask
    page._since -= 1520  # noqa: SLF001
    page._tick()  # noqa: SLF001
    page.stage.setText("Training on all outlined images")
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


def train_result(window: MainWindow, **changes: Any) -> QWidget:
    from omero_annotate_ai.app.training import Model

    second = _trained("Organoids, brightfield 2", (91, 83, 6), **changes)
    rows = _made_up_set(window).units()
    wrong = ([2, 5, 9], [[560, 900], [540, 1000], [620, 1040], [650, 930]]), ([4], [])
    for image, row, (missed, extra) in zip(
        second.record["images"], rows, wrong, strict=False
    ):
        mask = _made_up_image(row, with_mask=True).initial_mask
        image["annotation_id"] = row.annotation_id
        image["mask_digest"] = pixel_digest(mask)
        image["mistakes"] = {"missed": missed, "not_there": [extra] if extra else []}
    first = _trained("Organoids, brightfield 1", (91, 61, 18), digest="1" * 64)
    return train(
        window, models=(Model(second, True, True, ""), Model(first, False, True, ""))
    )


def train_broken(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.training import Model

    model = _trained("Organoids, brightfield 1", (91, 0, 0), score_half=None)
    learned = {"images": 5, "truth": 88, "matched": 0, "extra": 0}
    model.record["scoring"]["learned"] = learned
    return train(window, models=(Model(model, True, True, ""),))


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


SHOTS: dict[str, Shot] = {
    "sets": sets,
    "login": login,
    "account": account,
    "models": models,
    "overview": overview,
    "overview-look-only": lambda window: overview(window, look_only=True),
    "train-refused": train_refused,
    "train-ready": train,
    "train-no-gpu": lambda window: train(window, no_gpu=NO_GPU),
    "train-elsewhere": train_away,
    "train-running": train_running,
    "train-failed": train_failed,
    "train-result": train_result,
    "train-broken": train_broken,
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
            widget.close()
            window.close()


if __name__ == "__main__":
    main()
