"""What the explore page knows about the images of a set, without Qt: who outlined
which one, which a filter keeps, how they are grouped, and which ones stand out.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Any

import numpy as np

from .. import claims
from ..core.annotation_config import SessionRecord
from ..history import Event, in_words
from ..rows import Row, condition, drawn_by, natural
from ..words import count

if TYPE_CHECKING:
    from .overview import Facts

PERSON, STATE, PART, MADE = "Person", "State", "Part of the set", "Made by"
WELL = "well:"
"""Prefix of the facets that are a key of the wells (a condition)."""

DONE, NOW, OPEN, OUT = "Outlined", "Being outlined now", "Open", "Left out"
HAND, MODEL, MODEL_THEN_PERSON = "By hand", "Model only", "Model, then a person"
NOBODY, NOT_OUTLINED = "Nobody yet", "Not outlined"
PARTS = {
    "training": "To learn from",
    "validation": "To steer",
    "test": "To test",
}
_FIXED_ORDER = [
    *(DONE, NOW, OPEN, OUT),
    *PARTS.values(),
    *(HAND, MODEL_THEN_PERSON, MODEL),
]

MIN_GROUP = 5
"""Fewer counted images than this say nothing about what is usual."""


@dataclass(frozen=True, slots=True)
class Entry:
    """One image of the set (one annotation unit), as the page shows it."""

    row: Row
    person: str
    """Who outlined it or has it now, by the name shown; empty for an open image."""
    state: str
    made: str
    note: str = ""
    """The note of the session that outlined it."""
    story: str = ""
    """Who drew, changed and checked it, in a sentence."""
    seen_by: str = ""
    """Who looked at its outlines last and left them as they are."""

    @property
    def id(self) -> str:
        return self.row.annotation_id

    @property
    def when(self) -> str:
        return self.row.annotation_updated_at or ""

    @property
    def problem(self) -> str:
        """Why its outlines are not on OMERO yet (known on this computer only)."""
        return "" if self.row.processed else self.row.error or ""

    def value(self, facet: str) -> str:
        """What a filter or a group on ``facet`` goes by, as it is shown."""
        if facet.startswith(WELL):
            return condition(self.row, facet.removeprefix(WELL))
        return {
            "": "",
            PERSON: self.person or NOBODY,
            STATE: self.state,
            PART: PARTS[self.row.category],
            MADE: self.made,
        }[facet]

    @property
    def title(self) -> str:
        """Its well, else its name, and what part of the image it is."""
        row = self.row
        field = str(int(row.field) + 1) if row.field.isdigit() else row.field
        parts = [f"{row.well} · {field}" if field else row.well]
        if not row.well:
            parts = [row.image_name]
        if row.timepoint > 0:
            parts.append(f"t{row.timepoint + 1}")
        if row.z_slice > 0:
            parts.append(f"z{row.z_slice + 1}")
        if row.is_patch:
            parts.append(f"at {row.patch_x}, {row.patch_y}")
        return "  ".join(parts)

    @property
    def date(self) -> str:
        """``12 Dec`` (with the year when it is another one)."""
        try:
            day = datetime.fromisoformat(self.when)
        except ValueError:
            return ""
        this_year = day.year == datetime.now().year
        return f"{day.day} {day:%b}" + ("" if this_year else f" {day.year}")


@dataclass(frozen=True, slots=True)
class Group:
    name: str
    entries: tuple[Entry, ...]


def shown_names(facts: Facts) -> dict[str, str]:
    """``{login name: name to show}``, with the login where two people share a name."""
    twice = Counter(facts.names.values())
    return {
        user: f"{name} ({user})" if twice[name] > 1 else name
        for user, name in facts.names.items()
    }


def entries_of(facts: Facts) -> list[Entry]:
    names = shown_names(facts)
    return [
        entry_of(
            r,
            facts.sessions,
            facts.claim_hours,
            names,
            facts.history.get(r.annotation_id, ()),
        )
        for r in facts.rows
    ]


def entry_of(
    row: Row,
    sessions: Sequence[SessionRecord],
    claim_hours: float,
    names: dict[str, str] | None = None,
    history: Sequence[Event] = (),
) -> Entry:
    session = next((s for s in sessions if s.id == row.session), None)
    person, note, made = "", "", NOT_OUTLINED
    if row.processed:
        person, state = drawn_by(row, sessions), OUT if row.excluded else DONE
        note = (session.note if session is not None else None) or ""
    elif claims.is_live(row.claimed_by, row.claimed_at, claim_hours):
        person, state = claims.user_of(row.claimed_by), NOW
    else:
        state = OPEN
    if state == DONE:
        by_tool = session is not None and session.tool
        made = MODEL_THEN_PERSON if row.segmented_with else MODEL if by_tool else HAND
    names = names or {}
    last = history[-1] if history else None
    seen_by = names.get(last.who, last.who) if last and last.action == "checked" else ""
    return Entry(
        row,
        names.get(person, person),
        state,
        made,
        note,
        in_words(history, names),
        seen_by,
    )


def facet_label(name: str) -> str:
    return name.removeprefix(WELL)


def _value_order(value: str) -> tuple[Any, ...]:
    if value in _FIXED_ORDER:
        return (0, _FIXED_ORDER.index(value))
    return (1, value in (NOBODY, NOT_OUTLINED), natural(value))


def useful_facets(entries: Sequence[Entry], most: int = 40) -> list[str]:
    """The facets worth a filter: with at least two values, and not a value per well
    (such as a barcode)."""
    keys = dict.fromkeys(key for e in entries for key in e.row.well_metadata)
    return [
        name
        for name in (PERSON, STATE, PART, MADE, *(WELL + key for key in keys))
        if 2 <= len({e.value(name) for e in entries}) <= most
    ]


@dataclass(slots=True)
class Filter:
    """Which images to show: any of the chosen values within a facet, and all facets."""

    chosen: dict[str, set[str]] = field(default_factory=dict[str, set[str]])
    text: str = ""
    ids: frozenset[str] | None = None
    """Only these images (the ones that stand out, those of chosen objects)."""

    @property
    def active(self) -> bool:
        return bool(any(self.chosen.values()) or self.text or self.ids is not None)

    def keeps(self, entry: Entry, besides: str = "") -> bool:
        """Whether ``entry`` is shown; the facet ``besides`` is not looked at."""
        if self.ids is not None and entry.id not in self.ids:
            return False
        if self.text and self.text.lower() not in (
            f"{entry.row.image_name} {entry.row.well}".lower()
        ):
            return False
        return all(
            entry.value(name) in values
            for name, values in self.chosen.items()
            if values and name != besides
        )

    def counts(self, entries: Iterable[Entry], facet: str) -> dict[str, int]:
        """``{value: images}`` to show next to each choice of ``facet``: how many
        there would be with the other filters as they are."""
        entries = list(entries)
        found = Counter(e.value(facet) for e in entries if self.keeps(e, besides=facet))
        every = {e.value(facet) for e in entries}
        return {v: found[v] for v in sorted(every, key=_value_order)}


SORTS = ("Newest first", "Oldest first", "Most objects", "Fewest objects", "Well, name")


@dataclass
class View:
    """What the user chose on the page. The window keeps one per set, so coming back
    from an image continues where one was."""

    objects: bool = False
    """The view shown: the objects, or the images."""
    filter: Filter = field(default_factory=Filter)
    group_by: str | None = None
    """A facet, ``""`` for none, None until the set was read once."""
    odd: bool = False
    """Only images that stand out."""
    outlines: bool = True
    # The images
    order: str = SORTS[0]
    size_step: int = 2
    """How large the thumbnails are (an index of ``explore_images.SIZES``)."""
    image: str = ""
    """The current one, by its ID."""
    of_objects: dict[str, tuple[float, float]] | None = None
    """Only the images of objects chosen before: ``{ID: (y, x) of the first one}``."""
    # The objects
    ranges: dict[str, tuple[float, float]] = field(
        default_factory=dict[str, tuple[float, float]]
    )
    kind: str = "whole"
    """Which objects count (see ``Population.within``). An object the edge of the image
    cuts off is smaller than it was, so those are left out until one asks for them."""
    object_order: str = "unlike"
    measure: str = "area"
    scale: float = 0.0
    """Screen pixels per micrometre (or image pixel); 0 until it is chosen."""
    in_micrometres: bool = False
    object: tuple[str, int] | None = None
    """The current one: the ID of its image and its number there."""

    @property
    def narrowed(self) -> bool:
        """Whether objects are left out by what was chosen here. Whole objects only is
        how one starts, not a choice to undo."""
        return bool(self.ranges) or self.kind not in ("whole", "all")


def arrange(
    entries: Iterable[Entry], by: str, order: str, counts: dict[str, int]
) -> list[Group]:
    """``entries`` sorted by ``order`` and grouped by facet ``by`` (``""``: one group).

    ``counts`` holds the objects per image; images without a date or a count come last.
    """

    def key(entry: Entry) -> Any:
        place = (natural(entry.row.well), natural(entry.row.image_name), entry.id)
        if order == "Well, name":
            return place
        if order.endswith("objects"):
            n = counts.get(entry.id)
            sign = -1 if order == "Most objects" else 1
            return (n is None, sign * (n or 0), place)
        return entry.when

    if order in ("Newest first", "Oldest first"):
        dated = sorted((e for e in entries if e.when), key=key)
        rest = sorted((e for e in entries if not e.when), key=lambda e: e.id)
        ordered = (dated[::-1] if order == "Newest first" else dated) + rest
    else:
        ordered = sorted(entries, key=key)
    split: dict[str, list[Entry]] = {}
    for entry in ordered:
        split.setdefault(entry.value(by), []).append(entry)
    return [
        Group(value, tuple(split[value])) for value in sorted(split, key=_value_order)
    ]


def shared_conditions(entries: Iterable[Entry], by: str) -> tuple[set[str], set[str]]:
    """The conditions (values of ``by``) everybody outlined images of, and all."""
    met: dict[str, set[str]] = {}
    for entry in entries:
        if entry.state == DONE:
            met.setdefault(entry.person, set()).add(entry.value(by))
    if not met:
        return set(), set()
    return set.intersection(*met.values()), set.union(*met.values())


def far(
    values: np.ndarray, reference: np.ndarray, least: float
) -> tuple[np.ndarray, float]:
    """How far ``values`` are from what is usual in ``reference``, and that usual.

    Usual is the median; the distance is counted in the usual spread (the median
    absolute deviation, scaled to a standard deviation), taken as at least ``least``.
    It is a reason to look, not a verdict.
    """
    usual = float(np.median(reference))
    spread = 1.4826 * float(np.median(np.abs(reference - usual)))
    return np.abs(values - usual) / max(spread, least), usual


def others(grouped: bool) -> str:
    """Whom an image or object that stands out was compared with."""
    return "Others here" if grouped else "Others"


def unusual_counts(
    counts: Mapping[str, int], group_of: Mapping[str, str]
) -> dict[str, tuple[float, bool]]:
    """Of the images with far fewer or more objects than others in their group: what is
    usual there, and whether that is said of the group (or of all images, for a group of
    fewer than :data:`MIN_GROUP`).

    Explore and the page of a run both ask here, so they name the same images. Far is
    more than 3 usual spreads, and a spread is at least what counting alone gives (the
    square root of the count). So it follows how much the images of a group differ. A
    fixed factor, such as twice the median, does not: it misses an image with half as
    many again among very even ones.
    """
    groups: dict[str, list[str]] = {}
    for key in counts:
        groups.setdefault(group_of[key], []).append(key)
    found: dict[str, tuple[float, bool]] = {}
    for members in groups.values():
        enough = len(members) >= MIN_GROUP
        peers = members if enough else list(counts)
        if len(peers) < MIN_GROUP:
            continue
        reference = np.array([counts[key] for key in peers], float)
        least = max(float(np.median(reference)) ** 0.5, 1.0)
        n = np.array([counts[key] for key in members], float)
        distance, usual = far(n, reference, least)
        for key, off in zip(members, distance, strict=True):
            if off > 3:
                found[key] = usual, enough
    return found


def stand_out(
    entries: Iterable[Entry], by: str, counts: dict[str, int]
) -> dict[str, str]:
    """``{id: why}`` of the outlined images :func:`unusual_counts` names."""
    group_of = {
        e.id: e.value(by) for e in entries if e.state == DONE and e.id in counts
    }
    unusual = unusual_counts({key: counts[key] for key in group_of}, group_of)
    return {
        key: f"{others(bool(by) and grouped)} about {usual:.0f}"
        for key, (usual, grouped) in unusual.items()
    }


def tally(entries: Sequence[Entry], counts: dict[str, int]) -> str:
    """``24 images, 18 outlined, 312 objects, 17 per image``."""
    done = [e for e in entries if e.state == DONE]
    counted = [counts[e.id] for e in done if e.id in counts]
    words = [count(len(entries), "image")]
    if len(done) != len(entries):
        words.append(f"{len(done):,} outlined")
    if counted:
        # Colleagues' outlines are counted one by one after opening: say how far.
        known = "" if len(counted) == len(done) else f" in {len(counted):,} of them"
        words.append(f"{count(sum(counted), 'object')}{known}")
        if len(counted) > 1:
            words.append(f"{sum(counted) / len(counted):.0f} per image")
    return ", ".join(words)
