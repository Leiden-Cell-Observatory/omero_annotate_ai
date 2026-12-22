"""Files of this user that nobody else may read or replace, in ``~/.omero-annotate-ai``."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any


def private_folder(path: Path) -> Path:
    """``path``, made if needed, open to this user only (also one made before that)."""
    path.mkdir(mode=0o700, exist_ok=True)
    path.chmod(0o700)
    return path


def write_private(path: Path, data: Any) -> None:
    """Write ``data`` as JSON, readable by this user only from the first byte."""
    # A new file, never one that somebody else put there under the expected name.
    fd, name = tempfile.mkstemp(dir=private_folder(path.parent), prefix=path.stem)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(data, handle, indent=2)
        Path(name).replace(path)
    finally:
        Path(name).unlink(missing_ok=True)
