"""What happened to each unit's outlines: who drew, changed or checked them, when, and
with what; and the earlier outlines themselves.

A row of the tracking table holds a unit as it is now. Its history is kept next to it:

- ``history.csv`` in the set's folder has one line per :class:`Event`. Lines are only
  ever added. For an OMERO set the events are also in a table of their own that hangs
  on the set's table, to which every computer adds its own; :meth:`History.pull` joins
  the two.
- ``history/{annotation_id}_{digest}.tif`` are the outlines a correction replaced. On
  OMERO the replaced label file moves from the image to the set's table: nobody
  browsing the images sees it, and nothing is uploaded twice. Its ROI is deleted; the
  label file holds the same outlines.

:meth:`History.note` writes down rows whose state has no event yet. A session calls it
once the tracking table has the rows, and opening a set for all rows. What a crash, a
lost connection or version 0.6 left out is therefore added later, and noting a row
twice, also on two computers, adds nothing.
"""

from __future__ import annotations

import contextlib
import csv
import io
import logging
import os
import re
import shutil
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, fields
from datetime import datetime
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, get_args

import numpy as np
import tifffile

from .bundle import (
    BY_HAND,
    all_beside,
    atomic_write,
    file_digest,
    mask_path,
    pixel_digest,
    read_accepted,
    read_tiff,
)
from .errors import IntegrityError
from .rows import EXTERNAL_TOOL, UNIT_ID, UNKNOWN, Row, as_moment

if TYPE_CHECKING:
    from .core.annotation_config import SessionRecord
    from .trainingset import TrainingSet

logger = logging.getLogger(__name__)

HISTORY_FILE = "history.csv"

Action = Literal["drawn", "changed", "checked", "excluded", "returned", "unsaved"]


@dataclass(frozen=True, slots=True)
class Event:
    """One thing that happened to a unit's outlines.

    ``time`` has its zone, except where a row written before 0.7 had none; it is empty
    when nobody recorded it. ``session`` is -1 for a check outside a session. ``mask``
    is the digest of the outlines after the event (``Row.mask_digest``), empty for an
    excluded unit; ``returned`` is an excluded unit that got outlines after all, and
    ``unsaved`` are outlines that never were the unit's (see :meth:`History.unsaved`).
    ``made_with`` names the models that took part in this change, :data:`BY_HAND`, or
    nothing when it was not recorded; ``tool`` the program that drew the outlines
    without a person, as in the session.
    """

    annotation_id: str
    time: str
    who: str
    session: int
    action: Action
    mask: str = ""
    made_with: str = ""
    tool: str = ""

    @property
    def key(self) -> tuple[str, str, int, str]:
        """What makes two records the same event, whoever wrote them down."""
        return (self.annotation_id, self.time, self.session, self.mask)


COLUMNS = tuple(f.name for f in fields(Event))

MOST_BYTES = 2**28
"""A larger history is not read: that is 200,000 events, or somebody's mistake."""

_DIGEST = re.compile("[0-9a-f]{64}")


def _sound(event: Event) -> bool:
    """Whether an event is one this package can have written. Everybody in an OMERO
    group can write the table, and the id and the mask become a file name."""
    return (
        UNIT_ID.fullmatch(event.annotation_id) is not None
        and event.action in get_args(Action)
        and (not event.mask or _DIGEST.fullmatch(event.mask) is not None)
        and (not event.time or as_moment(event.time) is not None)
    )


def from_records(records: Iterable[Mapping[str, Any]]) -> list[Event]:
    """The events in table rows; what is no event is left out."""
    found: list[Event] = []
    for record in records:
        try:
            values: dict[str, Any] = {name: str(record[name]) for name in COLUMNS}
            values["session"] = int(record["session"])
            event = Event(**values)
        except (KeyError, TypeError, ValueError, OverflowError):
            event = None
        if event is not None and _sound(event):
            found.append(event)
        else:
            logger.warning("Not an event of the history: %s", str(record)[:300])
    return found


def read_file(folder: Path) -> list[Event]:
    """The events in a set's folder."""
    path = folder / HISTORY_FILE
    if not path.exists():
        return []
    if path.stat().st_size > MOST_BYTES:
        logger.warning("%s is too large for a history and is not read", path)
        return []
    text = path.read_text(encoding="utf-8", errors="replace")
    whole = text[: text.rfind("\n") + 1]  # a crash can leave half a line at the end
    return from_records(_records(whole))


def to_csv(events: Iterable[Event]) -> str:
    """The events as ``history.csv`` has them."""
    return ",".join(COLUMNS) + "\n" + _lines(events)


def _lines(events: Iterable[Event]) -> str:
    text = io.StringIO(newline="")
    writer = csv.writer(text, lineterminator="\n")
    for event in events:
        values = asdict(event).values()
        writer.writerow([" ".join(str(v).splitlines()) for v in values])
    return text.getvalue()


def _records(text: str) -> Iterable[Mapping[str, Any]]:
    try:
        yield from csv.DictReader(io.StringIO(text))
    except csv.Error:  # e.g. a field of 100 kB: what comes before it can be read
        logger.warning("The history is damaged", exc_info=True)


def checked(rows: Iterable[Row], events: Iterable[Event]) -> set[str]:
    """The units whose outlines, as they are now, a person looked at and left."""
    seen = {(e.annotation_id, e.mask) for e in events if e.action == "checked"}
    return {
        r.annotation_id
        for r in rows
        if not r.excluded and (r.annotation_id, r.mask_digest or "") in seen
    }


_WORDS: dict[Action, str] = {
    "drawn": "drawn",
    "changed": "changed",
    "checked": "checked",
    "excluded": "left out",
    "returned": "put back",
    "unsaved": "not saved, only on this computer: accepted",
}


def in_words(events: Sequence[Event], names: Mapping[str, str] | None = None) -> str:
    """A unit's history (:meth:`History.of`) in a line: "Checked by cleo on 3 March
    2027, changed by ben, first drawn by anna". ``names`` gives people's full names.
    Names are text other people wrote."""
    if not events:
        return ""

    def by(event: Event) -> str:
        done, who = _WORDS[event.action], event.tool or event.who
        if event.tool == EXTERNAL_TOOL:  # drawn elsewhere: who is not known
            done, who = "brought in", event.who
        return f"{done} by {(names or {}).get(who, who)}"

    first, last = events[0], events[-1]
    text = by(last)
    if when := as_moment(last.time):
        text += f" on {when.day} {when:%B %Y}"
    earlier = [e for e in events[1:-1] if e.action != "checked"]
    if last.action == "checked" and earlier:
        text += f", {by(earlier[-1])}"
    if first is not last and first.action == "drawn":
        text += f", first {by(first)}"
    return text[0].upper() + text[1:]


class History:
    """The history of one training set (``TrainingSet.history``)."""

    def __init__(self, training_set: TrainingSet) -> None:
        self._set = training_set
        self._units: dict[str, list[Event]] | None = None
        self._waiting: list[Event] = []  # not known to be on OMERO

    # --- reading ------------------------------------------------------------------

    def of(self, annotation_id: str) -> tuple[Event, ...]:
        """What happened to a unit, oldest first (see :func:`in_words`)."""
        return tuple(sorted(self._load().get(annotation_id, ()), key=by_time))

    def unsaved(self, annotation_id: str) -> tuple[Event, ...]:
        """The outlines of a unit accepted on this computer that it never got: somebody
        else saved it first, or they could not be uploaded yet. Oldest first; they are
        in no history."""
        found: list[Event] = []
        saved = {e.mask for e in self._load().get(annotation_id, ())}
        people = {s.id: s.user for s in self._set.config.sessions}
        for path in self._unsaved_files(annotation_id):
            accepted = read_accepted(path)
            if accepted is None or (digest := file_digest(path)) in saved:
                continue
            found.append(
                Event(
                    annotation_id,
                    accepted.time,
                    people.get(accepted.session) or UNKNOWN,
                    accepted.session,
                    "unsaved",
                    digest,
                    accepted.made_with or "",
                )
            )
        return tuple(sorted(found, key=by_time))

    def _unsaved_files(self, annotation_id: str) -> list[Path]:
        bundle = self._set.bundle_dir
        lost, waiting = all_beside(bundle, "conflicts"), all_beside(bundle, "unsaved")
        return [*lost.get(annotation_id, ()), *waiting.get(annotation_id, ())]

    @property
    def events(self) -> tuple[Event, ...]:
        """Every event of the set."""
        units = list(self._load().values())  # another thread may be adding one
        return tuple(e for events in units for e in events)

    def checked(self) -> set[str]:
        """The units whose outlines a person looked at and left as they are."""
        return checked(self._set.rows, self.events)

    def models(self, session: int) -> str | None:
        """The models that took part in a session (``cellpose4:cpsam_v2; ...``)."""
        used = {
            part.split()[0]
            for e in self.events
            if e.session == session and e.made_with not in ("", BY_HAND)
            for part in e.made_with.split("; ")
        }
        return "; ".join(sorted(used)) or None

    def mask(self, annotation_id: str, digest: str) -> np.ndarray | None:
        """The outlines a unit had: ``digest`` is an event's ``mask``. From the set's
        folder, else from OMERO; None when nobody kept them."""
        row = next(
            (r for r in self._set.rows if r.annotation_id == annotation_id), None
        )
        if row is None or not _DIGEST.fullmatch(digest):
            return None
        kept = self._kept_path(annotation_id, digest)
        reads: list[Callable[[], np.ndarray | None]] = [
            partial(read_tiff, path, partial(self._set.most_pixels, row))
            for path in (
                mask_path(self._set.bundle_dir, annotation_id),
                kept,
                *self._unsaved_files(annotation_id),
            )
            if path.exists()
        ]
        for pixels in _readable(reads):
            if pixel_digest(pixels) == digest:
                return pixels
        table_id = self._set.table_id
        if table_id is None:
            return None
        labels = self._set.omero_writes.retired_labels(
            self._set.conn, table_id, self._set.upload_tag(annotation_id)
        )
        if row.label_id is not None:
            labels.append(row.label_id)
        for pixels in _readable(
            [partial(self._set.download_mask, row, i) for i in labels]
        ):
            if pixel_digest(pixels) == digest:
                return pixels
        return None

    # --- writing ------------------------------------------------------------------

    def note(
        self, rows: Iterable[Row], made: Mapping[str, str | None] | None = None
    ) -> None:
        """Write down the state of the annotated and excluded ``rows`` that no event
        has yet.

        ``made`` are the models that took part (``Row.segmented_with``), for rows saved
        just now; without it the file of the outlines says so: the one here, or the
        uploaded one when the session never ended. Else only what the row records.
        """
        units = self._load()
        sessions = {s.id: s for s in self._set.config.sessions}
        news: list[Event] = []
        for row in rows:
            earlier = units.get(row.annotation_id, [])
            time = row.annotation_updated_at or ""
            key = (row.annotation_id, time, row.session, row.mask_digest or "")
            if not row.processed or any(e.key == key for e in earlier):
                continue
            session = sessions.get(row.session)
            tool = (session.tool if session else None) or ""
            action: Action = "drawn"
            if row.excluded:
                action = "excluded"
            elif earlier and max(earlier, key=by_time).action == "excluded":
                action = "returned"
            elif earlier or (session is not None and session.kind == "review"):
                action = "changed"
            made_with = ""
            if not row.excluded:
                here = made if made is not None else self._made_in(row, session)
                made_with = _made_with(row, session, here)
            who = (session.user if session else None) or UNKNOWN
            news.append(
                Event(
                    annotation_id=row.annotation_id,
                    time=time,
                    who=who,
                    session=row.session,
                    action=action,
                    mask=row.mask_digest or "",
                    made_with=made_with,
                    tool=tool,
                )
            )
        self._add(news)

    def _made_in(
        self, row: Row, session: SessionRecord | None
    ) -> dict[str, str | None] | None:
        """The models that took part, from the file of the outlines a row has."""
        ts, accepted = self._set, None
        with contextlib.suppress(OSError, ValueError):  # none here, or damaged
            accepted = read_accepted(mask_path(ts.bundle_dir, row.annotation_id))
        if accepted is None or accepted.time != row.annotation_updated_at:
            if row.label_id is None or session is None or session.status != "open":
                return None
            accepted = ts.omero_writes.label_accepted(ts.conn, row.label_id)
        if accepted is None or accepted.time != row.annotation_updated_at:
            return None
        return {row.annotation_id: accepted.made_with}

    def check(self, annotation_ids: Collection[str], session: int = -1) -> None:
        """Write down that this user looked at the outlines of these units and left
        them as they are. Saying so twice in a row adds nothing."""
        if not annotation_ids:
            return
        who = self._set.user or UNKNOWN
        now = datetime.now().astimezone().isoformat()
        news: list[Event] = []
        for row in self._set.rows:
            if row.annotation_id not in annotation_ids or not row.processed:
                continue
            mask = row.mask_digest or ""
            last = self.of(row.annotation_id)[-1:]
            if [(e.who, e.session, e.mask) for e in last] != [(who, session, mask)]:
                news.append(
                    Event(row.annotation_id, now, who, session, "checked", mask)
                )
        self._add(news)

    def keep_mask(self, annotation_id: str, path: Path) -> Path | None:
        """Copy the outlines in ``path`` to where earlier ones are kept, before they are
        replaced; returns the copy (None: there is no such file)."""
        if not path.exists():
            return None
        kept = self._kept_path(annotation_id, file_digest(path))
        # A copy, not a link: the new mask may be written into the old file.
        atomic_write(kept, lambda temp: shutil.copyfile(path, temp))
        return kept

    # --- OMERO --------------------------------------------------------------------

    def pull(self) -> bool:
        """Take over the events other computers wrote on OMERO; False when they could
        not be read (then nothing is noted that they may know better)."""
        table_id = self._set.table_id
        if table_id is None:
            return True
        try:
            theirs = from_records(
                self._set.omero_writes.read_history(self._set.conn, table_id)
            )
        except Exception:  # noqa: BLE001 - the set itself can be used without it
            logger.warning("Could not read the history from OMERO", exc_info=True)
            return False
        known = {e.key for e in theirs}
        self._append([e for e in theirs if self._take(e)])
        self._waiting = [e for e in self.events if e.key not in known]
        return True

    def publish(self) -> None:
        """Add the events OMERO does not have yet to its table. A failure is logged:
        they stay in the set's folder and go along with the next ones."""
        table_id = self._set.table_id
        if table_id is None or self._set.read_only or not self._waiting:
            return
        try:
            self._set.omero_writes.add_history(
                self._set.conn, table_id, [asdict(e) for e in self._waiting]
            )
        except Exception:  # noqa: BLE001 - the outlines are saved; tried again later
            logger.warning("Could not add to the history on OMERO", exc_info=True)
            return
        self._waiting = []

    # --- helpers ------------------------------------------------------------------

    def _load(self) -> dict[str, list[Event]]:
        if self._units is None:
            self._units = {}
            if self._set.is_local or self._set.table_id is not None:
                for event in read_file(self._set.bundle_dir):
                    self._take(event)
        return self._units

    def _take(self, event: Event) -> bool:
        """Whether ``event`` is news: a second record of a known event is, when only
        that one tells what the outlines were made with."""
        events = self._load().setdefault(event.annotation_id, [])
        for position, known in enumerate(events):
            if known.key == event.key:
                if known.made_with or not event.made_with:
                    return False
                events[position] = event
                return True
        events.append(event)
        return True

    def _add(self, events: Sequence[Event]) -> None:
        news = [e for e in events if _sound(e) and self._take(e)]
        self._append(news)
        self._waiting += news

    def _append(self, events: Sequence[Event]) -> None:
        """Add lines to the file in the set's folder."""
        if not events or self._set.read_only:
            return
        path = self._set.bundle_dir / HISTORY_FILE
        try:
            with path.open("a+b") as handle:
                size = handle.seek(0, io.SEEK_END)
                start = handle.seek(max(0, size - 2**16))
                whole = start + handle.read().rfind(b"\n") + 1
                if whole < size:  # half a line, left by a crash
                    handle.truncate(whole)
                handle.write((_lines(events) if whole else to_csv(events)).encode())
                handle.flush()
                os.fsync(handle.fileno())
        except OSError:  # the outlines are saved; opening the set adds what lacks
            logger.warning("Could not write %s", path, exc_info=True)

    def _kept_path(self, annotation_id: str, digest: str) -> Path:
        folder = self._set.bundle_dir / "history"
        return folder / f"{annotation_id}_{digest[:16]}.tif"


def _readable(
    reads: Iterable[Callable[[], np.ndarray | None]],
) -> Iterator[np.ndarray]:
    """What ``reads`` give, one by one; a file that is no mask of the unit is left out:
    anybody in the group can have put it there."""
    for read in reads:
        try:
            pixels = read()
        except (IntegrityError, tifffile.TiffFileError):
            logger.warning("Not read as earlier outlines", exc_info=True)
            continue
        if pixels is not None:
            yield pixels


def _made_with(
    row: Row, session: SessionRecord | None, made: Mapping[str, str | None] | None
) -> str:
    """``Event.made_with`` of a row's outlines (see :meth:`History.note`)."""
    by_tool = session is not None and session.tool is not None
    model = (session.model if session else None) or ""
    if made is None:
        if session is not None and session.kind == "review":
            return ""  # the row's model may be the one of the outlines before
        # Versions before 0.7 gave every session a model, used or not.
        return row.segmented_with or (model if by_tool else "")
    return made.get(row.annotation_id) or model or ("" if by_tool else BY_HAND)


def by_time(event: Event) -> tuple[bool, float]:
    """Sort key: by time, those without one first."""
    when = as_moment(event.time)
    return (when is not None, 0.0 if when is None else when.timestamp())
