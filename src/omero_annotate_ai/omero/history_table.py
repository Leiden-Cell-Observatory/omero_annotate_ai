"""The history of a training set on OMERO (see :mod:`omero_annotate_ai.history`).

Both parts hang on the annotation of the set's tracking table, not on images or
containers, so nobody who browses the data sees them:

- a table of events, made with the first one. Every computer appends its rows, which
  OMERO.tables does one by one, so nobody overwrites anybody;
- the label files of outlines replaced since, with the tag they had on the image.

Deleting the tracking table deletes them too.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from ..history import MOST_BYTES
from . import tracking_table
from ._untyped import omero_model, omero_sys

HISTORY_NS = "openmicroscopy.org/omero/annotate/history"


def attached(conn: Any, table_id: int) -> list[Any]:
    """The file annotations that hang on a set's table, oldest first."""
    params = omero_sys.ParametersI()
    params.addId(int(table_id))
    return conn.getQueryService().findAllByQuery(
        "select a from FileAnnotation a where a.id in (select l.child.id "
        "from AnnotationAnnotationLink l where l.parent.id = :id) order by a.id",
        params,
        conn.SERVICE_OPTS,
    )


def _event_tables(conn: Any, table_id: int) -> list[int]:
    """The tables of events: two, when two computers made the first one at once."""
    found = attached(conn, table_id)
    return [a.id.val for a in found if a.ns is not None and a.ns.val == HISTORY_NS]


def read_events(conn: Any, table_id: int) -> list[dict[str, Any]]:
    """Every event of the set; one whose reply got lost can be in it twice.

    Raises:
        ValueError: The tables are larger than a history can be.
    """
    return [
        event
        for i in _event_tables(conn, table_id)
        for event in tracking_table.read_any_table(conn, i, MOST_BYTES).to_dict(
            "records"
        )
    ]


def add_events(conn: Any, table_id: int, rows: list[dict[str, Any]]) -> None:
    """Append events; text too long for its column is cut."""
    events = pd.DataFrame(rows)
    for name in events.columns.drop("session"):
        events[name] = events[name].str.slice(0, tracking_table.STRING_WIDTHS[name])
    if tables := _event_tables(conn, table_id):
        tracking_table.append_rows(conn, tables[0], events)
        return
    new = tracking_table.new_table(
        conn,
        events,
        f"history_table_{int(table_id)}",
        HISTORY_NS,
        f"{tracking_table.tag_prefix(table_id)}history",
    )
    _attach(conn, table_id, new)


def retire_label(conn: Any, table_id: int, label_id: int) -> None:
    """Move a label file from its image to the set's table: first there, then off the
    image, so that it always hangs somewhere. One that is gone is no error."""
    if conn.getObject("FileAnnotation", int(label_id)) is None:
        return
    if label_id not in [a.id.val for a in attached(conn, table_id)]:
        _attach(conn, table_id, label_id)
    params = omero_sys.ParametersI()
    params.addId(int(label_id))
    links = conn.getQueryService().projection(
        "select l.id from ImageAnnotationLink l where l.child.id = :id",
        params,
        conn.SERVICE_OPTS,
    )
    if links:
        ids = [row[0].val for row in links]
        conn.deleteObjects("ImageAnnotationLink", ids, wait=True)


def retired_labels(conn: Any, table_id: int, tag: str) -> list[int]:
    """The label files on the set's table that carry exactly ``tag``, newest first."""
    return [
        a.id.val
        for a in reversed(attached(conn, table_id))
        if a.description is not None and a.description.val.split(" | ", 1)[0] == tag
    ]


def _attach(conn: Any, table_id: int, annotation_id: int) -> None:
    link = omero_model.AnnotationAnnotationLinkI()
    link.setParent(omero_model.FileAnnotationI(int(table_id), False))
    link.setChild(omero_model.FileAnnotationI(int(annotation_id), False))
    conn.getUpdateService().saveObject(link, conn.SERVICE_OPTS)
