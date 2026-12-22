"""Start the app: ``omero-annotate`` (or ``python -m omero_annotate_ai.app``).

``--home DIR`` keeps the training sets and settings in DIR instead of
``$OMERO_ANNOTATE_AI_HOME`` or ``~/omero_annotate_ai``.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omero-annotate", description=__doc__)
    parser.add_argument("--home", type=Path, help="folder of the training sets")
    args = parser.parse_args(argv)
    if args.home is not None:
        from ..bundle import HOME_ENV

        # One home for everything, the settings file included.
        os.environ[HOME_ENV] = str(args.home.expanduser())
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s"
    )
    # At INFO the gateway logs its session key, which is as good as a password.
    logging.getLogger("omero.gateway").setLevel(logging.WARNING)

    from qtpy.QtGui import QIcon
    from qtpy.QtWidgets import QApplication, QMessageBox

    from ..omero import certificates
    from .opengl import missing_opengl

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setDesktopFileName("omero-annotate")  # Wayland takes the icon from there
    if problem := missing_opengl():  # before napari is imported: it looks for OpenGL
        QMessageBox.critical(None, "OMERO Annotate", problem)
        return 1
    from napari import Viewer

    from .panel import APP_NAME, Panel, dock

    app.setApplicationName(APP_NAME)
    certificates.require()
    viewer = Viewer(title=APP_NAME, show=False, show_welcome_screen=False)
    app.setWindowIcon(QIcon(str(Path(__file__).parent / "assets" / "icon.png")))
    panel = Panel(viewer)
    dock(panel, viewer)
    sys.excepthook = panel.unexpected
    panel.go_to("images")
    panel.offer_interrupted()
    viewer.window.show()
    window = viewer.window._qt_window
    room = window.screen().availableSize()
    if window.width() > room.width() or window.height() > room.height():
        window.showMaximized()  # or the panel is partly beside a small screen
    code = app.exec()
    if panel.unfinished:
        # Python would wait at its end for the thread of a call that never returns.
        logging.shutdown()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
