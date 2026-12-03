"""``annotation.log`` in a training set's folder: what each session did, with times.

While an annotation session runs, the package's messages at INFO and above (session
and batch steps, saved units, failed uploads, a restored OMERO connection) are added
to the file. Nothing else in the Python session is changed: the handler is removed
and the logger's level restored when the session ends.
"""

from __future__ import annotations

import logging
from pathlib import Path

LOG_FILE = "annotation.log"

_package = logging.getLogger("omero_annotate_ai")


class SessionLog:
    """Writes the package's log to ``folder/annotation.log`` until :meth:`close`."""

    def __init__(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self._handler = logging.FileHandler(folder / LOG_FILE, encoding="utf-8")
        self._handler.setLevel(logging.INFO)
        self._handler.setFormatter(
            logging.Formatter(
                "%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S"
            )
        )
        self._level = _package.level
        if _package.getEffectiveLevel() > logging.INFO:
            _package.setLevel(logging.INFO)
        _package.addHandler(self._handler)

    def close(self) -> None:
        if self._handler not in _package.handlers:
            return
        _package.removeHandler(self._handler)
        self._handler.close()
        _package.setLevel(self._level)
