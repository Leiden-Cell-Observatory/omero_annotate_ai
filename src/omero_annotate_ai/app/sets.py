"""The training sets there are: with a folder on this computer, and on OMERO."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..core.annotation_config import AnnotationConfig
from ..omero.simple_connection import ensure_connected
from ..omero.tracking_table import find_tables
from ..trainingset import TrainingSetSummary, on_server, summarize

logger = logging.getLogger(__name__)

LISTED = 200
"""Training sets asked from OMERO, the newest: longer lists make the window slow."""


@dataclass
class SetEntry:
    """One row of the list. ``ref`` opens it: its folder, or for a set found only on
    the OMERO server logged in to its table ID."""

    ref: int | Path
    name: str
    place: str
    progress: str = ""
    config: AnnotationConfig | None = None
    """Of a set with a folder: tells which server it needs."""


def table_on(entry: SetEntry, conn: Any) -> int | None:
    """The tracking table of ``entry`` if it is on the server of ``conn``: the same
    number is another set elsewhere."""
    if isinstance(entry.ref, int):
        return entry.ref
    config = entry.config
    return config.identity.table_id if config and on_server(config, conn) else None


def progress_words(summary: TrainingSetSummary) -> str:
    """'14 of 60' images labelled, over training and test images."""
    done = sum(d for d, _ in summary.progress.values())
    total = sum(t for _, t in summary.progress.values())
    return f"{done:,} of {total:,}"


def local_sets(home: Path) -> list[SetEntry]:
    """Every set with a folder under ``home``, last used first.

    Of OMERO sets too the progress is read from the folder first, so it shows without
    logging in.
    """
    found: list[tuple[float, SetEntry]] = []
    for config_file in home.glob("*/*/config.yaml"):
        folder = config_file.parent
        try:
            config = AnnotationConfig.from_yaml(config_file)
            summary = summarize(folder)
        except Exception:  # noqa: BLE001 - one broken folder must not hide the rest
            logger.warning("Could not read the set in %s", folder, exc_info=True)
            continue
        place = "on this computer"
        if config.identity.table_id is not None:
            place = f"OMERO {config.omero_server.host if config.omero_server else ''}"
        if summary.by_model:  # the labels of a model on all images: step 4 has them
            continue
        entry = SetEntry(folder, config.name, place, progress_words(summary), config)
        table = folder / "tracking_table.csv"
        used = (table if table.exists() else config_file).stat().st_mtime
        found.append((used, entry))
    return [entry for _, entry in sorted(found, key=lambda x: -x[0])]


def omero_sets(conn: Any, known: Sequence[SetEntry]) -> list[SetEntry]:
    """The sets on OMERO not in ``known``, newest first (progress left empty)."""
    ensure_connected(conn)
    host = str(getattr(conn, "host", "") or "")
    here = {table_on(entry, conn) for entry in known}
    entries = []
    for table_id, file_name, _created in find_tables(conn, LISTED):
        if table_id in here:
            continue
        name = file_name.removesuffix(".csv").removesuffix(".h5")
        entries.append(SetEntry(table_id, name, f"OMERO {host}"))
    return entries
