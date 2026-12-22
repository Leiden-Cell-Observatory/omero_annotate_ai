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
    parser.add_argument(
        "--theme", choices=("dark", "light"), help="start with this theme"
    )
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
    from qtpy.QtWidgets import QApplication

    from ..omero import certificates
    from . import theme
    from .window import APP_NAME, MainWindow

    app = QApplication.instance() or QApplication(sys.argv[:1])
    app.setApplicationName(APP_NAME)
    app.setWindowIcon(QIcon(str(theme.ASSETS / "icon.png")))
    app.setDesktopFileName("omero-annotate")  # Wayland takes the icon from there
    theme.apply(app, args.theme)
    certificates.require()
    window = MainWindow()
    sys.excepthook = window.unexpected
    window.go_home()
    window.offer_interrupted()
    window.show()
    code = app.exec()
    if window.unfinished:
        # Python would wait at its end for the thread of a call that never returns.
        logging.shutdown()
        os._exit(code)
    return code


if __name__ == "__main__":
    sys.exit(main())
