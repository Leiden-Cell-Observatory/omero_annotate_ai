"""Screenshots of every app page in both themes, with made-up data.

    pixi run -e dev python tools/app_screenshots.py [--out DIR]

Writes ``<page>-<theme>.png`` at 1240 x 800 (dialogs at their own size) to DIR,
default ``app-screenshots/``. Pages with the image canvas need OpenGL: run under
``xvfb-run -a`` with ``QT_QPA_PLATFORM=xcb`` on Linux without a display.
"""

from __future__ import annotations

import argparse
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("OMERO_ANNOTATE_AI_HOME", tempfile.mkdtemp(prefix="oai-shots-"))

from qtpy.QtWidgets import QApplication, QWidget  # noqa: E402

from omero_annotate_ai.app import theme  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402

Shot = Callable[[MainWindow], QWidget]


def sets(window: MainWindow) -> QWidget:
    from omero_annotate_ai.app.sets_page import SetEntry, SetsPage

    page = SetsPage(window)
    page.server.setText("maria @ omero.example.org")
    page.login.setText("Log out")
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


SHOTS: dict[str, Shot] = {"sets": sets, "login": login}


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
