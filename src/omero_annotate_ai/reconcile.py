"""Finish what an interrupted run left when a training set is opened.

**Outlines accepted on this computer that the set does not have** come first, for local
sets too. Their files say who accepted them and what they replace
(:class:`~.bundle.Accepted`). When the unit still has the outlines they replace, or
others of the same session, they are saved as the work of that person. When somebody
changed the unit since, theirs stay; these are kept as a conflict file, reported
(``kept``), and offered in the unit's history. The newest of several counts.

**Then the local copy and OMERO are brought back in step.** The write order (see
:mod:`omero_annotate_ai.session`) means a crash leaves one of a few known states. On
resume each unit is compared across the OMERO table row, the local
``tracking_table.csv`` row and the mask file, and :func:`decide` picks a step:

=================  =========================================================
``excluded``       OMERO has the unit excluded: nothing to repair. Uploads or a
                   mask found for it are reported, never adopted - unless the
                   local copy shows the same session annotated it afterwards
                   (a commit after excluding, interrupted before the table
                   write): then the steps below repair it like any annotation.
``exclude``        Only the local copy has the unit excluded (the table write
                   failed): the exclusion is written to the table.
``mirror``         OMERO already has the unit: keep its row; report a local
                   mask whose pixels differ from the digest OMERO recorded -
                   unless a newer tagged upload holds exactly that mask (a
                   review that stopped halfway): then keep the newer upload,
                   take the older one off the image and update the table.
``verify``         Only the local copy has the upload IDs (the table update
                   failed): check the uploads still exist and match the mask,
                   then write them to the table.
``find_tagged``    A mask exists (or the local copy is gone) but no IDs: look
                   for uploads carrying the unit's tag, adopt them, upload what
                   is missing - never a second copy. An upload of a mask the
                   annotator replaced here since is deleted first; one that somebody
                   else made is theirs, and the mask here is kept as above.
``reset``          The local copy says done but has no mask and no IDs: the
                   unit goes back to pending.
``nothing``        Nothing to repair.
=================  =========================================================

Repairing never overwrites silently: a mask of another program whose pixels differ from
what OMERO has is reported (``divergent``) and left for the user, a damaged one is put
aside. Running it twice changes nothing.
An excluded unit (``annotation_type: excluded``) has no mask, uploads or tag by
design, so it is never "needs review".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import tifffile

from .bundle import (
    Accepted,
    all_beside,
    atomic_write,
    beside,
    file_digest,
    input_path,
    mask_path,
    pixel_digest,
    read_accepted,
)
from .claims import held_by_other, owner, session_of
from .events import Progress, ReconcileAction, RepairKind
from .provenance import describe_change, file_code
from .rows import EXCLUDED, as_moment, keep_local_values
from .session import (
    NEEDS_REVIEW,
    check_cancel,
    commit_unit,
    count_objects,
    delete_attempts,
    put_mask,
    replace_uploads,
    review_unit,
    upload_unit,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from .rows import Row
    from .trainingset import TrainingSet

logger = logging.getLogger(__name__)

Step = Literal[
    "excluded", "exclude", "mirror", "verify", "find_tagged", "reset", "nothing"
]


@dataclass(frozen=True, slots=True)
class Record:
    """What one side (the OMERO table or the local CSV) knows about a unit."""

    processed: bool
    label_id: int | None
    roi_id: int | None
    excluded: bool = False
    session: int = -1


def decide(
    remote: Record | None, local: Record | None, mask_present: bool, local_known: bool
) -> Step:
    """The repair step for one unit (see the module docstring).

    Args:
        remote: The unit's OMERO table row; None if the table lacks it.
        local: The unit's local CSV row; None if the CSV lacks it.
        mask_present: Whether ``annotation_output/{id}_mask.tif`` exists.
        local_known: Whether the bundle has a local CSV at all.
    """
    if remote is not None and remote.excluded:
        annotated_after = (
            local is not None
            and local.session == remote.session
            and (local.label_id is not None or mask_present)
        )
        if not annotated_after:
            return "excluded"
    if remote is not None and remote.processed and remote.label_id is not None:
        return "mirror"
    if (
        local is not None
        and local.excluded
        and (remote is None or not remote.processed)
        and not mask_present
    ):
        return "exclude"
    if local is not None and local.label_id is not None:
        return "verify"
    if mask_present or not local_known:
        return "find_tagged"
    if local is not None and local.processed:
        return "reset"
    return "nothing"


def _record(annotation: Row | None) -> Record | None:
    if annotation is None:
        return None
    return Record(
        annotation.processed,
        annotation.label_id,
        annotation.roi_id,
        annotation.excluded,
        annotation.session,
    )


def _read(path: Path) -> np.ndarray:
    return np.asarray(tifffile.imread(path))


def _with_change(message: str, change: str) -> str:
    """``message``, plus how much the content changed when ISCC codes tell."""
    return f"{message} ({change})" if change else message


@dataclass(frozen=True, slots=True)
class _Waiting:
    """Outlines accepted here that the set may not have."""

    accepted: Accepted
    digest: str
    path: Path

    @property
    def moment(self) -> float:
        when = as_moment(self.accepted.time)
        return 0.0 if when is None else when.timestamp()


@dataclass(slots=True)
class _Reconciler:
    training_set: TrainingSet
    prune_duplicates: bool
    unsaved: dict[str, list[Path]]
    changed: bool = False
    repaired: set[str] = field(default_factory=set[str])
    left: dict[str, str] = field(default_factory=dict[str, str])
    """Units that somebody else changed first, perhaps while this computer uploaded."""
    attempts: dict[str, tuple[int, set[str]]] = field(
        default_factory=dict[str, "tuple[int, set[str]]"]
    )
    """Units repaired here: whose session, and which outlines, may have other uploads.
    These go when it is known that nobody else saved the unit meanwhile."""
    made: dict[str, str | None] = field(default_factory=dict[str, "str | None"])
    """The models that took part in what is saved now, for the history."""

    def event(self, annotation_id: str, action: RepairKind, detail: str = "") -> None:
        self.training_set.events(ReconcileAction(annotation_id, action, detail))

    # --- outlines accepted here -----------------------------------------------------

    def waiting(self, unit: Row, mask: Path) -> tuple[list[_Waiting], str | None]:
        """The outlines of a unit that were accepted here and are not saved, the newest
        last, and the digest of ``mask``."""
        found: list[_Waiting] = []
        here: str | None = None
        for path in (mask, *self.unsaved.get(unit.annotation_id, ())):
            if not path.exists():
                continue
            try:
                accepted = read_accepted(path)
                if (  # the saved one, in a set nobody else writes to: not read in full
                    path == mask
                    and self.training_set.is_local
                    and unit.processed
                    and accepted is not None
                    and accepted.time == unit.annotation_updated_at
                ):
                    continue
                digest = file_digest(path)
            except Exception:  # noqa: BLE001 - one damaged file must not stop the others
                logger.warning("%s cannot be read", path, exc_info=True)
                aside = mask.parent / "conflicts" / f"{path.name}.damaged"
                aside.parent.mkdir(exist_ok=True)
                path.replace(aside)
                self.event(unit.annotation_id, "damaged", str(aside))
                continue
            if path == mask:
                here = digest
            current = unit.processed and digest == unit.mask_digest
            if accepted is None or current or self._was_made(unit, accepted):
                if path != mask and accepted is not None:
                    path.unlink()  # the set has them
                continue
            this = _Waiting(accepted, digest, path)
            if self._may_save(unit, this) or not self._was_saved(unit, digest):
                found.append(this)
            elif path != mask:  # put back from here, and replaced since
                self.training_set.history.keep_mask(unit.annotation_id, path)
                path.unlink()
        return sorted(found, key=lambda w: w.moment), here

    def _was_saved(self, unit: Row, digest: str) -> bool:
        """Whether a unit had these outlines once: somebody changed them since."""
        events = self.training_set.history.of(unit.annotation_id)
        return any(e.mask == digest for e in events)

    def _was_made(self, unit: Row, accepted: Accepted) -> bool:
        """Whether accepting these outlines reached the set: what the unit has now was
        chosen after it, also when that is what they replaced."""
        events = self.training_set.history.of(unit.annotation_id)
        made = (accepted.session, accepted.time)
        return any((e.session, e.time) == made for e in events)

    def _may_save(self, unit: Row, this: _Waiting) -> bool:
        """Whether nobody else changed the unit after these outlines were accepted."""
        if not unit.processed:
            return True
        saved = as_moment(unit.annotation_updated_at)
        later = saved is None or this.moment > saved.timestamp()
        if this.accepted.session == unit.session:
            return later
        same = not unit.excluded and this.accepted.replaces == (unit.mask_digest or "")
        events = self.training_set.history.of(unit.annotation_id)
        times = [e.time for e in events if e.mask and e.mask == unit.mask_digest]
        put_back = len(times) > 1  # perhaps after these were accepted
        return same and (later or not put_back)

    def save(
        self, unit: Row, local: Row | None, mask: Path, found: list[_Waiting]
    ) -> Accepted | None:
        """Save the newest of the outlines ``found``, or keep them as conflict files.

        Returns what is said about the ones that are now in ``mask`` and still have to
        be uploaded, for a unit OMERO has no outlines of.
        """
        if not found:
            return None
        *older, last = found
        if not self._may_save(unit, last):
            for this in found:
                self._lose(unit, this.path, this.accepted)
            self.left[unit.annotation_id] = "an upload may be left on the image"
            return None
        ts, bundle = self.training_set, self.training_set.bundle_dir
        for this in older:
            if this.accepted.session != last.accepted.session:
                self._lose(unit, this.path, this.accepted)
        self.made[unit.annotation_id] = last.accepted.made_with
        path = last.path
        if unit.processed and not unit.excluded:
            if path == mask:  # the outlines it replaces belong there until it is saved
                path = beside(bundle, "unsaved", unit.annotation_id, last.accepted)
                put_mask(mask, path, last.accepted)
            label_id = None if ts.is_local else self._newer_label(unit, last.digest)
            if label_id is not None:
                put_mask(path, mask, last.accepted)
                self._supersede(unit, local, mask, label_id, last.accepted)
            else:
                if review_unit(ts, unit, path, last.accepted) == "revised":
                    lost = {w.digest for w in older}
                    self.attempts[unit.annotation_id] = last.accepted.session, lost
                    self.changed = True
                    self.repaired.add(unit.annotation_id)
                    self.event(unit.annotation_id, "uploaded", "a correction")
                else:
                    ts.unsettled = True
            return None
        if path != mask:
            if mask.exists():  # an earlier attempt, perhaps half on OMERO
                earlier = read_accepted(mask) or Accepted(-1)
                aside = beside(bundle, "unsaved", unit.annotation_id, earlier)
                put_mask(mask, aside, earlier)
                self.unsaved[unit.annotation_id].append(aside)
            put_mask(path, mask, last.accepted)
        if ts.is_local:
            self.changed = commit_unit(ts, unit, mask, last.accepted)
            self.repaired.add(unit.annotation_id)
            return None
        return last.accepted

    def reserve(
        self, unit: Row, found: list[_Waiting], people: dict[int, str | None]
    ) -> None:
        """Outlines wait here that could not be uploaded now: tried again before the next
        session. Keep the unit from being drawn while they are somebody else's, on a
        shared computer."""
        others = {people.get(w.accepted.session) for w in found}
        others -= {None, self.training_set.user}
        self.training_set.unsettled |= bool(found)
        if others:
            unit.error = (
                NEEDS_REVIEW
                + f"outlines of {', '.join(sorted(map(str, others)))} wait "
                f"on this computer to be uploaded ({unit.error or 'reserved'})"
            )

    def clean(self, unit: Row) -> None:
        """Remove what the annotator replaced here, now that the unit is saved."""
        if unit.annotation_id in self.repaired:
            for path in self.unsaved.get(unit.annotation_id, ()):
                path.unlink(missing_ok=True)

    def _lose(self, unit: Row, path: Path, accepted: Accepted) -> None:
        """Somebody else changed the unit first: keep these outlines beside theirs."""
        bundle, unit_id = self.training_set.bundle_dir, unit.annotation_id
        kept = beside(bundle, "conflicts", unit_id, accepted)
        put_mask(path, kept, accepted)
        self.event(unit_id, "kept", str(kept))

    def give_way(self, before: dict[str, Record | None]) -> None:
        """Units somebody else saved while this went on (since ``before``) stay theirs."""
        ts = self.training_set
        rows = {r.annotation_id: i for i, r in enumerate(ts.rows)}
        for unit_id, theirs in ts.current_rows(sorted(self.repaired)).items():
            unit = ts.rows[rows[unit_id]]
            if _record(theirs) in (before[unit_id], _record(unit)):
                continue
            mask = mask_path(ts.bundle_dir, unit_id)
            if not unit.excluded and mask.exists():
                self._lose(unit, mask, read_accepted(mask) or Accepted(-1))
                delete_attempts(ts, theirs, {unit.mask_digest})
            ts.rows[rows[unit_id]] = theirs
            self.repaired.discard(unit_id)
            self.made.pop(unit_id, None)

    # --- the two copies ---------------------------------------------------------------

    def mirror(self, unit: Row, mask: Path, digest: str | None) -> None:
        """OMERO has the unit: report local files that differ (``digest``: the mask's)."""
        if digest is not None and digest == unit.mask_digest and unit.n_objects is None:
            unit.n_objects = count_objects(mask)  # the table has no column for it
        if (
            unit.mask_digest
            and digest not in (None, unit.mask_digest)
            and not self._was_saved(unit, digest)
        ):
            self.event(
                unit.annotation_id,
                "divergent",
                _with_change(
                    "the local mask differs from the one uploaded to OMERO; kept OMERO's",
                    describe_change(unit.mask_iscc, _read(mask), mask=True),
                ),
            )
        image = input_path(self.training_set.bundle_dir, unit.annotation_id)
        if (
            unit.input_digest
            and image.exists()
            and file_digest(image) != unit.input_digest
        ):
            self.event(
                unit.annotation_id,
                "divergent",
                _with_change(
                    "the local input image differs from the one annotated",
                    describe_change(unit.input_iscc, _read(image), mask=False),
                ),
            )

    def tidy(self, unit: Row, left: str) -> None:
        """Take what this computer could not take off the image before (``left``), or
        what a session uploaded before its last outlines."""
        lost = all_beside(self.training_set.bundle_dir, "conflicts")
        session, ours = self.attempts.get(unit.annotation_id, (None, set[str]()))
        ours |= {file_digest(p) for p in lost.get(unit.annotation_id, ())}
        try:
            delete_attempts(self.training_set, unit, ours, session)
        except Exception:  # noqa: BLE001 - tried again at the next open
            logger.warning("Uploads are left on the image", exc_info=True)
            unit.error = left

    def _newer_label(self, unit: Row, digest: str) -> int | None:
        """A tagged label file newer than the table's with the pixels of ``digest``."""
        if unit.image_id is None or unit.label_id is None:
            return None
        writes, conn = self.training_set.omero_writes, self.training_set.conn
        tag = self.training_set.upload_tag(unit.annotation_id)
        labels, _ = writes.find_tagged(conn, unit.image_id, tag)
        for label_id in sorted((i for i in labels if i > unit.label_id), reverse=True):
            pixels = self.training_set.download_mask(unit, label_id)  # IDs only grow
            if pixels is not None and pixel_digest(pixels) == digest:
                return label_id
        return None

    def _supersede(
        self,
        unit: Row,
        local: Row | None,
        mask: Path,
        label_id: int,
        accepted: Accepted,
    ) -> None:
        """Keep a review's newer upload; take the older ones off the image."""
        writes, conn = self.training_set.omero_writes, self.training_set.conn
        before = unit.model_copy()
        unit.label_id = label_id
        unit.roi_id = None  # uploaded now, unless it is known which one belongs to it
        known = local.roi_id if local and local.label_id == label_id else None
        if known is not None and writes.object_exists(conn, "Roi", known):
            unit.roi_id = known
        replace_uploads(self.training_set, unit, before)
        self.attempts[unit.annotation_id] = accepted.session, set()
        self.event(unit.annotation_id, "pruned", f"replaced label {before.label_id}")
        left = unit.error
        self._accept(unit, mask, "adopted", f"reviewed label {label_id}", accepted)
        unit.error = unit.error or left

    def excluded(self, unit: Row, local: Row | None, mask: Path, scan: bool) -> None:
        """Leave an excluded unit excluded; report uploads or a mask found for it.

        ``scan``: look for tagged uploads (the local copy is gone).
        """
        found: list[str] = []
        if local is not None and local.label_id is not None:
            found.append(f"label {local.label_id} (session {local.session})")
        if mask.exists():
            found.append(f"mask {mask.name}")
        if scan and unit.image_id is not None:
            tag = self.training_set.upload_tag(unit.annotation_id)
            labels, rois = self.training_set.omero_writes.find_tagged(
                self.training_set.conn, unit.image_id, tag
            )
            found += [f"label {i}" for i in labels] + [f"ROI {i}" for i in rois]
        if found:
            self.event(
                unit.annotation_id,
                "excluded",
                f"excluded in session {unit.session}; not adopted: {', '.join(found)}",
            )

    def verify(
        self, unit: Row, local: Row, mask: Path, accepted: Accepted | None
    ) -> None:
        """The local copy has upload IDs the table lacks: check them, then adopt."""
        assert local.label_id is not None and unit.image_id is not None
        writes, conn = self.training_set.omero_writes, self.training_set.conn
        tag = self.training_set.upload_tag(unit.annotation_id)
        labels, rois = writes.find_tagged(conn, unit.image_id, tag)
        pixels = None
        if local.label_id in labels:  # else it is gone, or the ID is of something else
            pixels = self.training_set.download_mask(unit, local.label_id)
        if pixels is None or not self._matches(mask, pixels):
            self.find_tagged(unit, mask, accepted)
            return
        unit.label_id = local.label_id
        if local.roi_id in rois:
            unit.roi_id = local.roi_id
        elif len(labels) == 1:  # the ROI may be posted but never recorded
            unit.roi_id = self._keep_first(unit, "Roi", rois)
        unit.session = local.session
        unit.segmented_with = local.segmented_with or unit.segmented_with
        unit.input_digest = local.input_digest or unit.input_digest
        unit.input_iscc = local.input_iscc or unit.input_iscc
        unit.annotation_created_at = local.annotation_created_at
        unit.annotation_updated_at = local.annotation_updated_at
        self._accept(unit, mask, "adopted", f"label {unit.label_id}", accepted)
        if len(labels) > 1:  # what the session uploaded before
            self.attempts[unit.annotation_id] = local.session, set()

    def find_tagged(self, unit: Row, mask: Path, accepted: Accepted | None) -> None:
        """Adopt uploads carrying the unit's tag; upload what is missing."""
        if unit.image_id is None:
            return
        writes, conn = self.training_set.omero_writes, self.training_set.conn
        tag = self.training_set.upload_tag(unit.annotation_id)
        labels, rois = writes.find_tagged(conn, unit.image_id, tag)
        label_id = self._keep_first(unit, "FileAnnotation", labels)
        roi_id = self._keep_first(unit, "Roi", rois)
        pixels = self.training_set.download_mask(unit, label_id) if label_id else None
        if pixels is None and not mask.exists():
            return  # nothing annotated, nothing uploaded
        said = writes.label_accepted(conn, label_id) if label_id else None
        same = said and accepted and said.session == accepted.session
        session = accepted.session if accepted and same else None
        if pixels is not None and self._delete_replaced(unit, mask, pixels, session):
            pixels = roi_id = None
        if pixels is None:
            unit.roi_id = roi_id
            self._accept(unit, mask, "uploaded", "", accepted)
            return
        if not self._matches(mask, pixels):  # somebody else was first
            self._lose(unit, mask, accepted or Accepted(-1))
            self._matches(mask, pixels)  # theirs is the mask now
            accepted = None
        if accepted is None:
            accepted = said
            if accepted is None:  # does not say: who had claimed it uploaded it
                unit.session = session_of(unit.claimed_by)
            else:
                self.made[unit.annotation_id] = accepted.made_with
        unit.label_id, unit.roi_id = label_id, roi_id
        self._accept(unit, mask, "adopted", f"label {label_id}", accepted)

    def _keep_first(self, unit: Row, kind: str, ids: list[int]) -> int | None:
        """The oldest tagged upload; later copies are reported (deleted if pruning)."""
        if len(ids) > 1:
            if self.prune_duplicates:
                self.training_set.omero_writes.delete_objects(
                    self.training_set.conn, kind, ids[1:]
                )
                self.event(unit.annotation_id, "pruned", f"{kind} {ids[1:]}")
            else:
                self.event(unit.annotation_id, "duplicate", f"{kind} {ids[1:]}")
        return ids[0] if ids else None

    def _delete_replaced(
        self, unit: Row, mask: Path, pixels: np.ndarray, session: int | None
    ) -> bool:
        """Delete an upload this computer made and the annotator then replaced with
        ``mask``, which could not be uploaded any more (see
        :meth:`~omero_annotate_ai.session.AnnotationSession.keep`) or only in part:
        both were then accepted in ``session``."""
        digest = pixel_digest(pixels)
        if not mask.exists() or file_digest(mask) == digest:
            return False
        ours = [
            path
            for path in self.unsaved.get(unit.annotation_id, ())
            if path.exists() and file_digest(path) == digest
        ]
        if not ours and session is None:
            return False
        delete_attempts(self.training_set, unit, {digest}, session)
        for path in ours:
            path.unlink()
        self.event(unit.annotation_id, "pruned", "an upload replaced since")
        return True

    def _matches(self, mask: Path, pixels: np.ndarray) -> bool:
        """Whether the mask here is the uploaded one, or missing: then it is written."""
        if mask.exists():
            return pixel_digest(pixels) == file_digest(mask)
        atomic_write(mask, lambda tmp: tifffile.imwrite(tmp, pixels))
        return True

    def _accept(
        self,
        unit: Row,
        mask: Path,
        action: RepairKind,
        detail: str,
        accepted: Accepted | None,
    ) -> None:
        """Mark the unit done and upload whatever is still missing."""
        unit.processed = True
        unit.claimed_by = unit.claimed_at = ""
        if unit.annotation_type == EXCLUDED:  # annotated after it was excluded
            unit.annotation_type = self.training_set.annotation_type
        if accepted is not None:
            unit.session = accepted.session
            unit.segmented_with = accepted.models or unit.segmented_with
            unit.stamp(accepted.time)
        unit.mask_digest = file_digest(mask)
        unit.mask_iscc = file_code(mask, mask=True)
        unit.n_objects = count_objects(mask)
        self.training_set.choose_slice(unit)
        self.training_set.save_local_table()
        if upload_unit(self.training_set, unit, mask):
            self.changed = True
            self.repaired.add(unit.annotation_id)
            self.event(unit.annotation_id, action, detail)


def reconcile(
    training_set: TrainingSet,
    local_rows: dict[str, Row] | None,
    *,
    prune_duplicates: bool = False,
    cancel: Callable[[], bool] | None = None,
) -> bool:
    """Repair an opened set's ``rows`` (loaded from the OMERO table, if it has one).

    ``local_rows`` is the local CSV as the last run left it (None: there is none),
    read before opening writes it. Rows only the local CSV has (e.g. images added
    when the table update failed) are added back. Changed rows are written to the
    table and the local CSV.

    Returns:
        Whether anything was repaired.
    """
    rows = training_set.rows
    local_known = local_rows is not None
    local_rows = local_rows or {}
    remote_ids = {a.annotation_id for a in rows}
    remote_flags = {a.annotation_id: _record(a) for a in rows}
    for annotation_id, row in local_rows.items():
        if annotation_id not in remote_ids:
            rows.append(row.model_copy(update={"processed": False}))
            remote_flags[annotation_id] = None

    unsaved = all_beside(training_set.bundle_dir, "unsaved")
    fixer = _Reconciler(training_set, prune_duplicates, unsaved)
    people = {s.id: s.user for s in training_set.config.sessions}
    hours = training_set.config.workflow.claim_hours
    me = f"@{owner(training_set.user)}"
    units = list(rows)
    for done, unit in enumerate(units, start=1):
        check_cancel(training_set, cancel, "reconcile")
        local = local_rows.get(unit.annotation_id)
        mask = mask_path(training_set.bundle_dir, unit.annotation_id)
        found, digest = fixer.waiting(unit, mask)
        here = {w.accepted.session for w in found} | {local.session if local else -1}
        if (
            not unit.processed
            and held_by_other(unit.claimed_by, unit.claimed_at, me, hours)
            and session_of(unit.claimed_by) not in here  # else: ended, on this computer
        ):  # another session is annotating it right now
            fixer.reserve(unit, found, people)
            continue
        keep_local_values(unit, local)
        accepted = fixer.save(unit, local, mask, found)
        if training_set.is_local:
            fixer.clean(unit)
            continue
        if found:
            digest = file_digest(mask) if mask.exists() else None
        known = _record(local)
        if accepted is not None:
            known = replace(
                known or Record(False, None, None), session=accepted.session
            )
        step = decide(
            remote_flags[unit.annotation_id], known, mask.exists(), local_known
        )
        if step == "excluded":
            fixer.excluded(unit, local, mask, scan=not local_known)
        elif step == "exclude":
            assert local is not None
            rows[done - 1] = local.model_copy()
            fixer.changed = True
            fixer.repaired.add(unit.annotation_id)
            fixer.event(unit.annotation_id, "adopted", "exclusion from the local copy")
        elif step == "mirror":
            fixer.mirror(unit, mask, digest)
        elif step == "verify":
            assert local is not None
            fixer.verify(unit, local, mask, accepted)
        elif step == "find_tagged":
            fixer.find_tagged(unit, mask, accepted)
        elif step == "reset":
            fixer.event(unit.annotation_id, "reset", "marked done locally, but no mask")
        left = fixer.left.get(unit.annotation_id) or (local.error if local else None)
        if left and step in ("mirror", "excluded"):
            if held_by_other(unit.claimed_by, unit.claimed_at, me, hours):
                unit.error = left  # not while a colleague changes it
            else:
                fixer.tidy(unit, left)
        fixer.clean(unit)
        if not unit.processed:
            if (
                not unit.error
                and local
                and not str(local.error).startswith(NEEDS_REVIEW)
            ):
                unit.error = local.error
            fixer.reserve(unit, found, people)
        training_set.events(Progress("reconcile", done, len(units)))

    if fixer.repaired and not training_set.is_local:
        fixer.give_way(remote_flags)
        for unit in rows:
            if unit.annotation_id in fixer.repaired & fixer.attempts.keys():
                fixer.tidy(unit, "an upload may be left on the image")
    training_set.save_local_table()
    changed = [r for r in rows if r.annotation_id in fixer.repaired]
    changed += [r for r in rows if r.annotation_id not in remote_ids]
    if changed and not training_set.is_local:
        training_set.write_table(changed)
    made = [r for r in changed if r.annotation_id in fixer.made]
    training_set.meet_sessions(made)
    training_set.history.note(made, fixer.made)
    return fixer.changed
