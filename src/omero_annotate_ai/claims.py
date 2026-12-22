"""Claims: several computers annotating one OMERO training set without collisions.

Before a session shows a unit in napari it claims the unit in the tracking table:
``claimed_by`` gets the session's token (``<session>@<user>/<host>``) and
``claimed_at`` the time (UTC). Other sessions skip units with a live claim. A claim
is released when the unit is committed or handed back, and expires after
``workflow.claim_hours`` - so a crashed session never blocks a unit for good.
Claims never block their owner: a session of the same user on the same computer
takes units an earlier session left claimed (a dropped connection, an exception),
and opening a set releases such leftovers.

OMERO.tables has no compare-and-swap, so claiming is a read-modify-write that
writes only the claim cells, and only those still holding what was read
(:func:`~omero_annotate_ai.omero.tracking_table.update_cells`), and that reads its
claims back a moment later. When a table update takes much longer on one computer
than on the other, two sessions could still both win. The commit check in
:mod:`omero_annotate_ai.session` (re-read the row, adopt an upload already carrying
the unit's tag, never upload over a unit another session saved) keeps that case from
duplicating uploads.

The set's config on OMERO has the same limit: publishing merges what other
computers published (sessions, notes, image counts) just before posting, and the
newest file wins. Two computers publishing within that instant can lose one
session record's latest change; the rows in the table are not affected. A session
number taken by two computers at once is detected after publishing and the later
one renumbered (:meth:`~omero_annotate_ai.trainingset.TrainingSet.begin_session`).
Local sets have no claims: their folder belongs to one computer.
"""

from __future__ import annotations

import hashlib
import socket
import time
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .trainingset import TrainingSet


def host_id() -> str:
    """Short, stable ID of this computer (a hash: the host name is not stored)."""
    return hashlib.sha256(socket.gethostname().encode()).hexdigest()[:8]


def owner(user: str | None) -> str:
    """``<user>/<host>``: whose claims a run on this computer may release."""
    return f"{user or 'unknown'}/{host_id()}"


def token(session: int, user: str | None) -> str:
    """The claim a session writes: ``<session>@<user>/<host>``."""
    return f"{session}@{owner(user)}"


def held_by_other(
    holder: Any, claimed_at: Any, session_token: str, hours: float
) -> bool:
    """Whether a live claim belongs to another user or computer than ``session_token``.

    Claims of the same owner (user and computer) never block: a session that died
    with its connection, or ended without releasing, hands its units to the next
    session of the same user on the same computer, whatever its number.
    """
    if not holder or str(holder).partition("@")[2] == session_token.partition("@")[2]:
        return False
    return is_live(holder, claimed_at, hours)


def now() -> str:
    """The current time as stored in ``claimed_at``."""
    return datetime.now(UTC).isoformat(timespec="seconds")


def session_of(claimed_by: str) -> int:
    """The session of a claim; -1 for none."""
    number = claimed_by.partition("@")[0]
    return int(number) if number.isdecimal() else -1


def user_of(claimed_by: str) -> str:
    """The user of a claim (``<session>@<user>/<host>``; user names may hold an @)."""
    return claimed_by.partition("@")[2].rpartition("/")[0]


def expires(claimed_at: Any, hours: float) -> datetime | None:
    """When a claim stops counting; None for an unreadable time."""
    try:
        return datetime.fromisoformat(str(claimed_at)) + timedelta(hours=hours)
    except ValueError:
        return None


def is_live(claimed_by: Any, claimed_at: Any, hours: float) -> bool:
    """Whether a claim is held and younger than ``hours`` (unreadable: expired)."""
    end = expires(claimed_at, hours) if claimed_by else None
    return end is not None and datetime.now(UTC) < end


def claim(
    training_set: TrainingSet,
    session_token: str,
    keys: Sequence[str],
    limit: int,
    *,
    annotated: bool = False,
) -> list[str]:
    """Claim up to ``limit`` of ``keys`` (in order) that are free; returns them.

    Free means: not annotated (annotated, for a review), and not claimed by a live
    session of another user or computer (see :func:`held_by_other`).

    They are read back after as long as writing them took: by then a computer that saw
    the units free at the same moment has written too, and the last one has them.
    """
    hours = training_set.config.workflow.claim_hours
    stamp = now()
    taken = 0

    def take(row: dict[str, Any]) -> dict[str, Any] | None:
        nonlocal taken
        if taken >= limit or bool(row.get("processed")) != annotated:
            return None
        if held_by_other(
            row.get("claimed_by"), row.get("claimed_at"), session_token, hours
        ):
            return None
        taken += 1
        return {"claimed_by": session_token, "claimed_at": stamp}

    started = time.monotonic()
    written = training_set.update_cells(keys, take)
    if not written:
        return []
    time.sleep(time.monotonic() - started)
    current = training_set.current_rows(written)
    kept: list[str] = []
    for row in training_set.rows:
        if (now_there := current.get(row.annotation_id)) is None:
            continue
        row.claimed_by, row.claimed_at = now_there.claimed_by, now_there.claimed_at
        if row.claimed_by == session_token:
            kept.append(row.annotation_id)
    return kept


def release(
    training_set: TrainingSet, holder: str, keys: Sequence[str], *, suffix: bool = False
) -> list[str]:
    """Clear the claims ``holder`` holds on ``keys``; returns the keys released.

    With ``suffix=True`` every claim ending in ``holder`` is cleared (an
    :func:`owner`: all sessions of one user on one computer).
    """

    def clear(row: dict[str, Any]) -> dict[str, Any] | None:
        held = str(row.get("claimed_by") or "")
        mine = held.endswith(f"@{holder}") if suffix else held == holder
        return {"claimed_by": "", "claimed_at": ""} if held and mine else None

    return training_set.update_cells(keys, clear)


def free(training_set: TrainingSet, keys: Sequence[str]) -> list[str]:
    """Clear the claims on ``keys`` this user may clear; returns the keys freed.

    That is every expired claim, and the user's own on any computer. A live claim of
    somebody else stays. Decided on the table as it is now, so a colleague who
    claimed an image a moment ago keeps it. The computer that held the claim can
    still commit: it finds the image saved elsewhere and does not overwrite it.
    """
    hours = training_set.config.workflow.claim_hours
    user = training_set.user

    def clear(row: dict[str, Any]) -> dict[str, Any] | None:
        held = str(row.get("claimed_by") or "")
        others = user_of(held) != user and is_live(held, row.get("claimed_at"), hours)
        return {"claimed_by": "", "claimed_at": ""} if held and not others else None

    return training_set.update_cells(keys, clear)
