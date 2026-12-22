"""One annotation session, step by step: prepare a batch, commit its masks, finish.

Every front-end (the notebook training_set, the napari plugin, a script) drives the same
steps, so a mask is always saved in the same order:

1. the mask is moved into the bundle (``annotation_output/{id}_mask.tif``);
2. the unit is accepted locally: ``processed``, session and mask digest go to
   ``tracking_table.csv`` (written atomically);
3. for OMERO sets, the label file is uploaded and its ID saved, then the ROI and
   its ID - each ID straight after its own upload, both tagged with the set's tag;
4. once per commit, the tracking table rows are updated in place.

On OMERO sets a session claims the units of a batch before showing them and
re-reads each unit's row before saving it, so several computers can annotate one set
(see :mod:`omero_annotate_ai.claims`). A unit another session saved first is not
uploaded again: the mask drawn here is kept next to it as a conflict file.

A review session (``review=True``) hands out annotated units with their saved mask.
A changed mask replaces the old one: it is uploaded first (tagged like the first),
its IDs saved, then the old label file is moved off the image, its ROI deleted and the
table row updated. A crash in between leaves both, and resuming keeps the newer one
(see :mod:`omero_annotate_ai.reconcile`). An unchanged mask changes nothing.

What was drawn, changed, looked at or excluded goes into the set's history once the
table has it, and the replaced masks are kept (see :mod:`omero_annotate_ai.history`).

An annotator can also exclude a unit (:meth:`AnnotationSession.exclude`): it is
done, without a mask, uploads or claim (``annotation_type: excluded``), and is
never handed out, reviewed or exported. Committing a mask for it later in the
same session makes it a normal annotation.

A crash between any two steps loses at most one upload, and the tag finds that one
again when the set is resumed (see :mod:`omero_annotate_ai.reconcile`). A failed
upload leaves the unit unannotated, with the error in the local CSV, and the session
carries on with the next unit.

A front-end that lets the user go back and tries failed uploads again (the app) uses
:meth:`AnnotationSession.save` instead of ``commit`` and ``revise``: it finishes
whatever an earlier attempt left, also with a newer mask, and leaves no second copy
on OMERO unless OMERO refuses to delete the old one (reported as a duplicate; it is not
tried again). What cannot be saved is kept with :meth:`AnnotationSession.keep`.

Every mask file says who accepted it, when, and which outlines it replaces
(:class:`~omero_annotate_ai.bundle.Accepted`): opening the set saves what was accepted
and not saved, as the work of that person.
"""

from __future__ import annotations

import contextlib
import shutil
import weakref
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import tifffile

from . import claims
from .annotators import Batch, BatchItem
from .bundle import (
    BY_HAND,
    Accepted,
    beside,
    count_labels,
    file_digest,
    fresh_scratch,
    give_back_folder,
    input_path,
    mask_path,
    pixel_digest,
    read_accepted,
    write_mask,
)
from .errors import Cancelled, ConnectionFailed
from .events import (
    BatchPrepared,
    BatchReleased,
    Progress,
    ReconcileAction,
    RunCancelled,
    SessionFinished,
    SessionStarted,
    Stage,
    UnitCommitted,
    UnitConflict,
    UnitExcluded,
    UploadFailed,
)
from .logfile import SessionLog
from .provenance import file_code
from .rows import blind_order

if TYPE_CHECKING:
    from .rows import Row
    from .trainingset import TrainingSet


NEEDS_REVIEW = "needs review: "
"""Prefix of a unit's ``error`` when its local and uploaded masks differ. Sessions
skip such units until the user resolves them (delete the local mask to accept the
upload, or delete the upload to keep the local mask), then resumes the set."""


@dataclass(frozen=True, slots=True)
class BatchReport:
    """What a :meth:`AnnotationSession.commit` call did with each unit.

    ``committed``: saved (in a review: changed and saved); ``failed``: upload
    failed (stays as it was); ``conflicts``: another session saved it first (its
    upload is kept); ``unchanged``: reviewed without changes.
    """

    committed: tuple[str, ...]
    failed: tuple[str, ...]
    conflicts: tuple[str, ...] = ()
    unchanged: tuple[str, ...] = ()


def check_cancel(
    training_set: TrainingSet, cancel: Callable[[], bool] | None, stage: Stage
) -> None:
    """Raise :class:`~omero_annotate_ai.errors.Cancelled` if ``cancel()`` says so."""
    if cancel is not None and cancel():
        training_set.events(RunCancelled(stage))
        raise Cancelled(f"Cancelled during {stage}")


def upload_unit(training_set: TrainingSet, annotation: Row, mask_file: Path) -> bool:
    """Steps 3a/3b: upload what is missing (label file, then ROI), saving each ID.

    Uploads already carrying the unit's tag (a session that crashed before its table
    write, an upload whose reply was lost) are adopted instead of uploaded again; if
    their label differs from this mask nothing is uploaded and the unit is marked for
    review.

    Returns False, leaving the unit unannotated with the error recorded, if an
    upload fails or a tagged upload differs.
    """
    label_img = np.asarray(tifffile.imread(mask_file))
    common = training_set.upload_fields(annotation)
    writes = training_set.omero_writes
    try:
        if annotation.image_id is not None and annotation.roi_id is None:
            labels, rois = writes.find_tagged(
                training_set.conn, annotation.image_id, common["tag"]
            )
            if annotation.label_id is not None:
                if len(labels) == 1:  # else it may belong to another label file
                    annotation.roi_id = rois[0] if rois else None
            elif labels:
                pixels = training_set.download_mask(annotation, labels[0])
                if pixels is None or pixel_digest(pixels) != pixel_digest(label_img):
                    annotation.processed = False
                    annotation.error = (
                        NEEDS_REVIEW + "another session uploaded a different mask "
                        f"for this unit (label {labels[0]})"
                    )
                    training_set.save_local_table()
                    training_set.events(
                        UploadFailed(annotation.annotation_id, annotation.error)
                    )
                    return False
                annotation.label_id = labels[0]
                annotation.roi_id = rois[0] if rois else None
                training_set.save_local_table()
        if annotation.label_id is None:
            annotation.label_id = writes.upload_label(
                training_set.conn,
                annotation.image_id,
                label_img,
                accepted=read_accepted(mask_file),
                **common,
            )
            training_set.save_local_table()
        if annotation.roi_id is None:
            annotation.roi_id = writes.upload_roi(
                training_set.conn,
                annotation.image_id,
                label_img,
                is_volumetric=annotation.is_volumetric,
                **common,
            )
            training_set.save_local_table()
    except Exception as error:  # noqa: BLE001 - any failure leaves the unit for a retry
        annotation.processed = False
        annotation.error = f"{type(error).__name__}: {error}"
        training_set.save_local_table()
        training_set.events(UploadFailed(annotation.annotation_id, annotation.error))
        return False
    annotation.error = None
    training_set.events(
        UnitCommitted(annotation.annotation_id, annotation.label_id, annotation.roi_id)
    )
    return True


def delete_attempts(
    training_set: TrainingSet,
    annotation: Row,
    digests: Collection[str | None],
    session: int | None = None,
) -> None:
    """Delete what failed attempts to save a unit left on OMERO: the tagged label
    files holding one of the masks ``digests``, and those accepted in ``session`` (the
    unit's own, saved upload stays). Earlier outlines of the unit, which could not be
    taken off the image when they were replaced, move to the set's table.

    ROIs hold no pixels to compare: they go only when no other tagged label file is
    left that they could belong to (another computer's upload).
    """
    if training_set.is_local or annotation.image_id is None:
        return
    writes, conn = training_set.omero_writes, training_set.conn
    keep = (annotation.label_id, annotation.roi_id) if annotation.processed else ()
    tag = training_set.upload_tag(annotation.annotation_id)
    labels, rois = writes.find_tagged(conn, annotation.image_id, tag)
    others = False
    earlier = {e.mask for e in training_set.history.of(annotation.annotation_id)}
    for label_id in (i for i in labels if i not in keep):
        pixels = training_set.download_mask(annotation, label_id)
        digest = None if pixels is None else pixel_digest(pixels)
        if digest in earlier and training_set.table_id is not None:
            writes.retire_label(conn, training_set.table_id, label_id)
        elif digest in digests or (
            session is not None
            and (said := writes.label_accepted(conn, label_id)) is not None
            and said.session == session
        ):
            writes.delete_objects(conn, "FileAnnotation", [label_id])
        else:
            others = True
    for roi_id in (i for i in rois if i not in keep):
        if not others:
            writes.delete_objects(conn, "Roi", [roi_id])


def count_objects(mask_file: Path) -> int:
    """How many objects (distinct non-zero labels) a mask file holds."""
    return count_labels(np.asarray(tifffile.imread(mask_file)))


def put_mask(source: Path, target: Path, accepted: Accepted) -> None:
    """Move a mask to where the set keeps it, saying what accepting it meant."""
    if source.resolve() == target.resolve():
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    if read_accepted(source) == accepted:  # it says so already: it is in the folder
        source.replace(target)
    else:
        write_mask(target, np.asarray(tifffile.imread(source)), accepted)
        source.unlink()


def _saved_now(
    training_set: TrainingSet, annotation: Row, mask_file: Path, accepted: Accepted
) -> None:
    """Step 2: the row says that the unit has the outlines in ``mask_file``."""
    annotation.mask_digest = file_digest(mask_file)
    annotation.mask_iscc = file_code(mask_file, mask=True)
    annotation.n_objects = count_objects(mask_file)
    annotation.session = accepted.session
    annotation.segmented_with = accepted.models or annotation.segmented_with
    annotation.error = None
    annotation.claimed_by = annotation.claimed_at = ""  # the table write releases it
    annotation.mark_processed(training_set.annotation_type, accepted.time)
    training_set.save_local_table()


def commit_unit(
    training_set: TrainingSet, annotation: Row, mask_source: Path, accepted: Accepted
) -> bool:
    """Save one unit's mask: steps 1-3 of the write order (see the module docstring).

    Returns:
        True when the unit is saved (and, for OMERO sets, uploaded).
    """
    training_set.choose_slice(annotation)  # a mask made without prepare_item
    digest = file_digest(mask_source)
    if annotation.mask_digest not in (None, digest) and not annotation.processed:
        # An earlier attempt failed halfway with another mask: its label file would
        # be taken for this one's.
        delete_attempts(training_set, annotation, {annotation.mask_digest})
        annotation.label_id = annotation.roi_id = None
    target = mask_path(training_set.bundle_dir, annotation.annotation_id)
    put_mask(mask_source, target, accepted)
    _saved_now(training_set, annotation, target, accepted)
    if training_set.is_local:
        training_set.events(UnitCommitted(annotation.annotation_id))
        return True
    return upload_unit(training_set, annotation, target)


def replace_uploads(training_set: TrainingSet, row: Row, old: Row) -> None:
    """Take the uploads ``old`` names, now replaced by those of ``row``, off the image:
    the label file moves to the set's table, where the history finds it, and the ROI,
    which holds the same outlines, is deleted. What fails is reported and noted in the
    row: opening the set, or the next correction, tries it again."""
    writes, conn = training_set.omero_writes, training_set.conn
    table_id = training_set.table_id
    assert table_id is not None, "local sets have no uploads"
    left: list[str] = []
    if (label_id := old.label_id) is not None:
        try:
            writes.retire_label(conn, table_id, label_id)
        except Exception as error:  # noqa: BLE001 - a leftover is reported, not fatal
            left.append(f"old label file {label_id} not moved off the image: {error}")
    if (roi_id := old.roi_id) is not None:
        try:
            if writes.object_exists(conn, "Roi", roi_id):
                writes.delete_objects(conn, "Roi", [roi_id])
        except Exception as error:  # noqa: BLE001 - as above
            left.append(f"old Roi {roi_id} not deleted: {error}")
    for detail in left:
        training_set.events(ReconcileAction(row.annotation_id, "duplicate", detail))
    if left:
        row.error = "; ".join(left)
        training_set.save_local_table()


def _same_labels(reviewed: Path, saved: Path) -> bool:
    """Whether a reviewed mask holds the saved mask's labels, whatever its data type.

    The annotator may write the same labels with a wider type (micro-SAM uses
    uint32); that is not a revision.
    """
    if not saved.exists():
        return False
    a = np.squeeze(np.asarray(tifffile.imread(reviewed)))
    b = np.squeeze(np.asarray(tifffile.imread(saved)))
    return a.shape == b.shape and np.array_equal(a.astype(np.int64), b.astype(np.int64))


def review_unit(
    training_set: TrainingSet,
    annotation: Row,
    mask_source: Path,
    accepted: Accepted,
    failed: Collection[str] = (),
) -> Literal["revised", "unchanged", "failed"]:
    """Save a reviewed mask: replace the unit's mask and uploads if it changed.

    When that fails the unit stays as it was, and the correction waits in the folder
    "unsaved" (:func:`~omero_annotate_ai.bundle.beside`). ``failed`` are the digests of
    corrections earlier attempts may have left on OMERO.
    """
    digest = file_digest(mask_source)
    target = mask_path(training_set.bundle_dir, annotation.annotation_id)
    if annotation.error is not None:  # an earlier attempt failed: clear what it left
        delete_attempts(training_set, annotation, {digest, *failed})
        annotation.error = None
    # A file from before another computer's correction is no saved mask any more.
    current = target.exists() and annotation.mask_digest in (None, file_digest(target))
    if digest == annotation.mask_digest or (
        current and _same_labels(mask_source, target)
    ):
        if Path(mask_source).resolve() != target.resolve():
            Path(mask_source).unlink(missing_ok=True)
        return "unchanged"
    earlier = training_set.history.keep_mask(annotation.annotation_id, target)
    put_mask(mask_source, target, accepted)
    before = annotation.model_copy()
    writes, conn = training_set.omero_writes, training_set.conn
    try:  # new uploads first: a crash leaves the old ones, never none
        _saved_now(training_set, annotation, target, accepted)
        if training_set.is_local:
            training_set.events(UnitCommitted(annotation.annotation_id))
            return "revised"
        pixels = np.asarray(tifffile.imread(target))
        common = training_set.upload_fields(annotation)
        annotation.label_id = writes.upload_label(
            conn, annotation.image_id, pixels, accepted=accepted, **common
        )
        annotation.roi_id = None  # after a crash: not known
        training_set.save_local_table()
        annotation.roi_id = writes.upload_roi(
            conn,
            annotation.image_id,
            pixels,
            is_volumetric=annotation.is_volumetric,
            **common,
        )
        training_set.save_local_table()
    except Exception as error:  # noqa: BLE001 - the old uploads stay valid
        # The unit stays as it was: old mask, old uploads. The correction waits in a
        # file of its own, and a new label that did get uploaded is removed.
        if annotation.label_id not in (None, before.label_id):
            with contextlib.suppress(Exception):
                writes.delete_objects(conn, "FileAnnotation", [annotation.label_id])
        unsaved = beside(
            training_set.bundle_dir, "unsaved", annotation.annotation_id, accepted
        )
        put_mask(target, unsaved, accepted)
        if earlier is not None:
            earlier.replace(target)
        for name in (
            "label_id",
            "roi_id",
            "mask_digest",
            "mask_iscc",
            "n_objects",
            "session",
            "segmented_with",
            "annotation_updated_at",
            "claimed_by",
            "claimed_at",
        ):
            setattr(annotation, name, getattr(before, name))
        annotation.error = f"{type(error).__name__}: {error}"
        training_set.save_local_table()
        training_set.events(UploadFailed(annotation.annotation_id, annotation.error))
        return "failed"
    replace_uploads(training_set, annotation, before)
    training_set.events(
        UnitCommitted(annotation.annotation_id, annotation.label_id, annotation.roi_id)
    )
    return "revised"


class AnnotationSession:
    """Hands out batches of pending units and saves the masks that come back.

    Each pending unit is handed out at most once per session. Batches may be
    committed in parts and committed again (each unit is saved once); units never
    committed are handed back with :meth:`release` and stay pending for the next
    session. With ``review=True`` the annotated units (or those in ``ids``) are
    handed out instead, each with its saved mask. A session of another ``tool`` (a
    model that outlines image after image) records it, and gets no context channels.
    Not thread-safe: call it from one thread.
    """

    def __init__(
        self,
        training_set: TrainingSet,
        *,
        batch_size: int | None = None,
        model: str | None = None,
        cancel: Callable[[], bool] | None = None,
        review: bool = False,
        ids: Collection[str] | None = None,
        tool: str | None = None,
    ) -> None:
        self._set = training_set
        self.review = review
        self._tool = tool
        self._ids = None if ids is None else set(ids)
        self._batch_size = batch_size
        self._cancel = cancel
        self._open: dict[int, set[str]] = {}
        self._scratch: dict[int, Path] = {}
        self._handed_out: set[str] = set()  # each unit at most once per session
        self._counted: set[str] = set()  # units counted in ``annotated``
        self._excluded: set[str] = set()  # excluded by this session, not committed
        # Every label file a unit had in this session's hands (None: not annotated).
        # Another one in the table means that another computer changed the unit. Not
        # only the last: a table write may succeed although it reported a failure.
        self._known: dict[str, set[int | None]] = {}
        self._replaces: dict[str, str] = {}  # the mask digest a unit came with
        self._failed: dict[str, set[str]] = {}  # digests of corrections not saved
        self._held: set[str] = set()  # saved units claimed again (see hold())
        self._unwritten: set[str] = set()  # saved units whose table write failed
        self._made: dict[str, str | None] = {}  # the models that took part, by unit
        self._released: set[str] = set()  # handed back: only when asked for by name
        self._unreadable: set[str] = set()  # images that failed to load: tried last
        self._model = model
        self._kept = False  # something waits in the folder (see keep())
        self._finished = False
        training_set.take()
        # At finish(), or when nobody has the session any more.
        self._give_back = weakref.finalize(
            self, give_back_folder, training_set.bundle_dir
        )
        self._log = SessionLog(training_set.bundle_dir)
        self.session = training_set.begin_session(
            model, batch_size, kind="review" if review else "annotate", tool=tool
        )
        self.token = claims.token(self.session, training_set.user)
        training_set.events(SessionStarted(self.session, len(self._pending())))

    @property
    def annotated(self) -> int:
        """How many units this session saved."""
        return len(self._counted)

    def accepted(self, annotation_id: str, made_with: str | None = None) -> Accepted:
        """What accepting outlines of a unit now means, for their file; ``made_with``
        are the models that took part (``Row.segmented_with``)."""
        if made_with is None and self._tool is None and self._model is None:
            made_with = BY_HAND
        return Accepted(self.session, self._replaces[annotation_id], made_with)

    def _accepted(self, annotation_id: str, mask: Path, made: str | None) -> Accepted:
        """What the file of a mask says, when this package wrote it; else as of now."""
        folder = mask_path(self._set.bundle_dir, "").parent
        said = read_accepted(mask) if folder in mask.parents else None
        if said is not None and said.session == self.session:
            return said
        return self.accepted(annotation_id, made)

    def _pending(self, only: Collection[str] | None = None) -> list[Row]:
        hours = self._set.config.workflow.claim_hours
        return [
            a
            for a in self._set.rows
            if ((a.processed and not a.excluded) if self.review else not a.processed)
            and (self._ids is None or a.annotation_id in self._ids)
            and (only is None or a.annotation_id in only)
            and (
                a.annotation_id not in self._handed_out
                or (only is not None and a.annotation_id in self._released)
            )
            and not (a.error or "").startswith(NEEDS_REVIEW)
            and not claims.held_by_other(a.claimed_by, a.claimed_at, self.token, hours)
        ]

    def _choose(self, only: Collection[str] | None) -> list[Row]:
        """The next batch's units; on OMERO sets, claimed for this session."""
        if self._set.is_local:
            pending = self._in_order(only)
            return pending[: self._batch_size or len(pending)]
        for _ in self._set.rows:  # a colleague may be a moment earlier: then others
            self._set.refresh()
            pending = self._in_order(only)
            if not pending:
                break
            keys = [a.annotation_id for a in pending]
            size = self._batch_size or len(keys)
            taken = set(
                claims.claim(self._set, self.token, keys, size, annotated=self.review)
            )
            if taken:
                return [a for a in pending if a.annotation_id in taken]
        return []

    def _in_order(self, only: Collection[str] | None) -> list[Row]:
        """The pending units; those that could not be loaded come last."""
        pending, config = self._pending(only), self._set.config
        if config.display.blind:
            pending = blind_order(pending, config.split.seed)
        return sorted(pending, key=lambda a: a.annotation_id in self._unreadable)

    def next_batch(self, only: Collection[str] | None = None) -> Batch | None:
        """Load the next pending units (pixels, context channels, input images), or
        those of them in ``only``.

        Returns None when nothing is left to hand out. An image that cannot be loaded
        raises; calling this again hands out the others first.
        """
        self._set.ensure_connected()
        chosen = self._choose(only)
        if not chosen:
            return None
        items: list[BatchItem] = []
        try:
            for done, annotation in enumerate(chosen, start=1):
                check_cancel(self._set, self._cancel, "load")
                items.append(
                    self._set.prepare_item(
                        annotation,
                        with_mask=self.review,
                        with_context=self._tool is None,
                    )
                )
                self._set.events(Progress("load", done, len(chosen)))
        except BaseException as error:
            if not isinstance(error, Cancelled):
                failed = chosen[min(len(items), len(chosen) - 1)]
                self._unreadable.add(failed.annotation_id)
                error.add_note(f"Image: {failed.image_name}")
            # Claimed but never handed out: free them, or they block for claim_hours.
            self._unclaim({a.annotation_id for a in chosen})
            raise
        self._set.save_local_table()  # records the input digests
        index = self._set.next_batch_index()
        scratch = fresh_scratch(self._set.bundle_dir, self.session, index)
        batch = self._set.make_batch(index, items, scratch)
        ids = tuple(item.annotation_id for item in items)
        self._open[index] = set(ids)
        self._handed_out.update(ids)
        self._released.difference_update(ids)
        for a in chosen:
            self._known[a.annotation_id] = {a.label_id if self.review else None}
            if not self.review:
                self._put_aside(a.annotation_id)
            digest = a.mask_digest if self.review else None
            self._replaces[a.annotation_id] = digest or ""
        self._scratch[index] = scratch
        self._set.events(BatchPrepared(index, ids))
        return batch

    def _put_aside(self, annotation_id: str) -> None:
        """Outlines that wait here, because saving them failed, make place for the ones
        this session accepts: the next repair keeps both."""
        mask = mask_path(self._set.bundle_dir, annotation_id)
        said = read_accepted(mask) if mask.exists() else None
        if said is not None and said.session != self.session:
            aside = beside(self._set.bundle_dir, "unsaved", annotation_id, said)
            put_mask(mask, aside, said)

    def commit(
        self,
        batch: Batch,
        result: Mapping[str, Path],
        *,
        publish_config: bool = True,
        segmented_with: Mapping[str, str] | None = None,
    ) -> BatchReport:
        """Save the masks in ``result`` (``{annotation_id: file}``), then update the table.

        ``result`` may cover part of the batch, and a unit already committed is
        skipped, so calling this again is safe. A unit this session excluded is
        saved as a normal annotation. ``segmented_with`` (``{annotation_id: text}``)
        records which model proposed a saved mask; units without an entry keep
        their earlier value. With ``publish_config=False`` the config on
        OMERO is only replaced at :meth:`finish`.

        Raises:
            TableWriteError: The tracking table could not be updated (the uploads
                are saved locally and tagged; resuming repairs the table).
        """
        self._set.ensure_connected()
        waiting = self._open.get(batch.index, set())
        by_id = {a.annotation_id: a for a in self._set.rows}
        todo = [i.annotation_id for i in batch.items if i.annotation_id in result]
        todo = [i for i in todo if i in waiting or i in self._excluded]
        outcome: dict[str, list[str]] = {
            "revised": [],
            "failed": [],
            "conflict": [],
            "unchanged": [],
        }
        for done, annotation_id in enumerate(todo, start=1):
            check_cancel(self._set, self._cancel, "upload")
            row, mask = by_id[annotation_id], Path(result[annotation_id])
            proposed = (segmented_with or {}).get(annotation_id)
            self._made[annotation_id] = proposed
            accepted = self._accepted(annotation_id, mask, proposed)
            if self._saved_elsewhere(row, mask, accepted):
                outcome["conflict"].append(annotation_id)
            elif self.review:
                outcome[self._review(row, mask, accepted)].append(annotation_id)
            else:
                ok = commit_unit(self._set, row, mask, accepted)
                outcome["revised" if ok else "failed"].append(annotation_id)
            waiting.discard(annotation_id)
            self._set.events(Progress("upload", done, len(todo)))
        committed = outcome["revised"]
        self._counted.update(committed)
        self._excluded.difference_update(committed)
        self._unclaim({*outcome["unchanged"], *outcome["failed"], *outcome["conflict"]})
        if self._tool is None:  # a person looked at them
            self._set.history.check(outcome["unchanged"], self.session)

        for i in committed:
            self._known[i].add(by_id[i].label_id)
        lost = self._record(committed, publish_config)
        committed = [i for i in committed if i not in lost]
        outcome["conflict"] += lost
        if not waiting:
            self._close(batch)
        return BatchReport(
            tuple(committed),
            tuple(outcome["failed"]),
            tuple(outcome["conflict"]),
            tuple(outcome["unchanged"]),
        )

    def _review(
        self, row: Row, mask: Path, accepted: Accepted
    ) -> Literal["revised", "unchanged", "failed"]:
        failed = self._failed.setdefault(row.annotation_id, set())
        digest = file_digest(mask)
        outcome = review_unit(self._set, row, mask, accepted, failed)
        if outcome == "failed":
            failed.add(digest)
        return outcome

    def _saved_elsewhere(self, row: Row, mask: Path, accepted: Accepted) -> bool:
        """Whether another session saved the unit first (OMERO sets; re-reads the row).

        If so the table's row is taken over and the mask is kept as a conflict file.
        """
        if self._set.is_local:
            return False
        annotation_id = row.annotation_id
        theirs = self._set.current_rows([annotation_id]).get(annotation_id)
        if theirs is None or not self._is_theirs(theirs):
            return False
        self._take_theirs(theirs, mask, accepted)
        return True

    def _is_theirs(self, current: Row) -> bool:
        """Whether a unit's table row, read again, was saved by another session."""
        if not current.processed:
            return False
        if current.excluded:  # by this session: what is drawn now replaces that
            return current.session != self.session
        return current.label_id not in self._known[current.annotation_id]

    def _record(
        self, annotation_ids: Collection[str], publish_config: bool
    ) -> list[str]:
        """Record what was saved: the rows in the table, then in the history, then the
        config. Returns the units another session saved meanwhile (see :meth:`flush`)."""
        lost: list[str] = []
        if annotation_ids and not self._set.is_local:
            self._unwritten.update(annotation_ids)
            lost = self.flush()
            if publish_config:
                self._set.publish_config()
        elif annotation_ids:
            self._note(annotation_ids)
        self._set.history.publish()
        self._set.save_config()
        return lost

    def _note(self, annotation_ids: Collection[str]) -> None:
        rows = [a for a in self._set.rows if a.annotation_id in annotation_ids]
        self._set.history.note(rows, self._made)

    def flush(self) -> list[str]:
        """Write the table rows of what was saved, also those an earlier commit,
        revision or exclusion could not (it raised ``TableWriteError``).

        The rows are read again first: a unit another session saved since, perhaps
        while the upload here went on, keeps its row. The mask drawn here is then kept
        as a conflict file and its upload deleted. Returns those units.

        Raises:
            TableWriteError: The table still cannot be written; call it again later.
        """
        lost: list[str] = []
        if not self._unwritten:
            return lost
        self._set.ensure_connected()
        for theirs in self._set.current_rows(sorted(self._unwritten)).values():
            row = self._row(theirs.annotation_id)
            row.claimed_by = row.claimed_at = ""  # refresh() may have read ours back
            if self._is_theirs(theirs):
                mask = mask_path(self._set.bundle_dir, row.annotation_id)
                if row.label_id != theirs.label_id:  # refresh() may have read it
                    self._delete_uploads(row)
                if row.excluded:
                    self._take_theirs(theirs)
                else:
                    accepted = self._accepted(row.annotation_id, mask, None)
                    self._take_theirs(theirs, mask, accepted)
                self._unwritten.discard(row.annotation_id)
                self._counted.discard(row.annotation_id)
                lost.append(row.annotation_id)
            elif theirs.label_id == row.label_id and theirs.roi_id != row.roi_id:
                # A computer that opened the set meanwhile added the missing ROI.
                other = theirs.model_copy(update={"label_id": None})
                replace_uploads(self._set, row, other)
        if self._unwritten:
            self._set.write_table([self._row(i) for i in self._unwritten])
            self._note(self._unwritten)
            self._unwritten.clear()
        return lost

    def save(
        self,
        batch: Batch,
        annotation_id: str,
        mask: Path,
        *,
        segmented_with: str | None = None,
    ) -> Literal["revised", "unchanged", "failed", "conflict"]:
        """Save one mask, whatever happened to the unit in this session before.

        Commits a unit still open, revises a saved one, and finishes what a failed
        attempt left (an upload, the table row), so it can be called again with the
        same or a newer mask until it stops failing: ``failed`` or an exception. The
        config on OMERO is only replaced at :meth:`finish`.
        """
        waiting = self._open.get(batch.index, set())
        if annotation_id not in waiting and annotation_id not in self._excluded:
            row = self._row(annotation_id)
            if row.processed and not row.excluded:
                return self.revise(
                    annotation_id,
                    mask,
                    publish_config=False,
                    segmented_with=segmented_with,
                )
            self._open.setdefault(batch.index, set()).add(annotation_id)
        report = self.commit(
            batch,
            {annotation_id: mask},
            publish_config=False,
            segmented_with={annotation_id: segmented_with} if segmented_with else None,
        )
        if report.committed:
            return "revised"
        if report.unchanged:
            return "unchanged"
        return "conflict" if report.conflicts else "failed"

    def keep(
        self, annotation_id: str, mask: Path, *, segmented_with: str | None = None
    ) -> Path:
        """Keep a mask that could not be saved in the set's folder; needs no OMERO.

        Opening the set again saves it, unless somebody else changed the unit by then.
        Returns where it is.
        """
        row, bundle = self._row(annotation_id), self._set.bundle_dir
        accepted = self._accepted(annotation_id, mask, segmented_with)
        target = mask_path(bundle, annotation_id)
        others = target.exists() and target.resolve() != mask.resolve()
        if others or (row.processed and not row.excluded):
            target = beside(bundle, "unsaved", annotation_id, accepted)
        put_mask(mask, target, accepted)
        if not self._set.is_local and row.label_id is None:
            row.processed = False
            row.annotation_type = self._set.annotation_type  # was perhaps excluded
            row.error = row.error or "not uploaded yet"
        self._set.save_local_table()
        self._kept = True
        return target

    def hold(self, annotation_id: str) -> bool:
        """Claim a saved unit again: the annotator went back to it and may change it.
        False: a colleague is changing it right now."""
        if self._set.is_local:
            return True
        self._set.ensure_connected()
        if claims.claim(self._set, self.token, [annotation_id], 1, annotated=True):
            self._held.add(annotation_id)
            return True
        hours = self._set.config.workflow.claim_hours
        row = self._set.current_rows([annotation_id])[annotation_id]
        return not claims.held_by_other(
            row.claimed_by, row.claimed_at, self.token, hours
        )

    def _take_theirs(
        self, theirs: Row, mask: Path | None = None, accepted: Accepted | None = None
    ) -> None:
        """Adopt another session's save of a unit; keep ours (None: we excluded it)
        as a conflict file."""
        annotation_id = theirs.annotation_id
        keep = None
        if mask is not None and accepted is not None:
            keep = beside(self._set.bundle_dir, "conflicts", annotation_id, accepted)
            put_mask(mask, keep, accepted)
        rows = self._set.rows
        rows[[r.annotation_id for r in rows].index(annotation_id)] = theirs
        self._set.save_local_table()
        if keep is not None:
            self._set.events(UnitConflict(annotation_id, str(keep)))

    @property
    def scratch(self) -> Path:
        """A folder of this session inside the set's folder (the same filesystem as
        the masks, so files move into place), removed at :meth:`finish`."""
        path = self._set.bundle_dir / ".scratch" / f"s{self.session}-revise"
        path.mkdir(parents=True, exist_ok=True)
        return path

    def _row(self, annotation_id: str) -> Row:
        """The row of a unit this session handed out."""
        for row in self._set.rows:
            if row.annotation_id == annotation_id and annotation_id in self._handed_out:
                return row
        raise ValueError(f"{annotation_id} was not handed out in this session")

    def _saved_row(self, annotation_id: str) -> Row:
        row = self._row(annotation_id)
        if not row.processed or row.excluded:
            raise ValueError(f"{annotation_id} was not saved in this session")
        return row

    def saved_unit(self, annotation_id: str) -> tuple[np.ndarray, np.ndarray]:
        """The image and the saved mask of a unit saved in this session, from the
        set's folder, e.g. to show it again.

        Raises:
            ValueError: The unit was not handed out and saved in this session.
        """
        self._saved_row(annotation_id)
        bundle = self._set.bundle_dir
        return (
            np.asarray(tifffile.imread(input_path(bundle, annotation_id))),
            np.asarray(tifffile.imread(mask_path(bundle, annotation_id))),
        )

    def revise(
        self,
        annotation_id: str,
        mask: Path,
        *,
        publish_config: bool = True,
        segmented_with: str | None = None,
    ) -> Literal["revised", "unchanged", "failed", "conflict"]:
        """Replace the saved mask of a unit saved in this session (the annotator
        went back to it), as a review would: an unchanged mask keeps its upload.

        On OMERO sets the row is read again first: if another session changed the
        unit since, theirs is kept and ``mask`` is kept as a conflict file.

        Raises:
            ValueError: The unit was not handed out and saved in this session.
        """
        self._set.ensure_connected()
        row, mask = self._saved_row(annotation_id), Path(mask)
        accepted = self._accepted(annotation_id, mask, segmented_with)
        if self._saved_elsewhere(row, mask, accepted):
            self._unwritten.discard(annotation_id)
            return "conflict"
        outcome = self._review(row, mask, accepted)
        saved = outcome == "revised"
        if saved:
            self._made[annotation_id] = segmented_with
            self._known[annotation_id].add(row.label_id)
            self._counted.add(annotation_id)  # a review may have left it unchanged
        elif annotation_id in self._unwritten and annotation_id in self.flush():
            return "conflict"
        if outcome == "unchanged":
            self._set.history.check([annotation_id], self.session)
        if annotation_id in self._record(
            [annotation_id] if saved else [], publish_config
        ):
            return "conflict"
        return outcome

    def exclude(
        self,
        batch: Batch,
        annotation_ids: Collection[str],
        *,
        publish_config: bool = True,
        time: str | None = None,
    ) -> tuple[str, ...]:
        """Mark units of ``batch`` excluded (e.g. out of focus), then update the table.

        An excluded unit is done: it has no mask, uploads or claim, is not handed
        out again and is not exported. Units not open in the batch (committed,
        released, excluded already) are skipped, so calling this again is safe; on
        OMERO sets so is a unit another session saved first (its row is taken
        over). With ``publish_config=False`` the config on OMERO is only replaced
        at :meth:`finish`. ``time``: when the annotator did it, if that was before now.

        Returns:
            The units excluded by this call.

        Raises:
            ValueError: This is a review session (its units have uploads).
            TableWriteError: The tracking table could not be updated (the exclusion
                is saved locally; resuming writes it to the table).
        """
        self._set.ensure_connected()
        if self.review:
            raise ValueError("A review session cannot exclude units")
        waiting = self._open.get(batch.index, set())
        todo = [
            i.annotation_id
            for i in batch.items
            if i.annotation_id in annotation_ids and i.annotation_id in waiting
        ]
        if not todo:
            return ()
        rows = self._set.rows
        position = {r.annotation_id: n for n, r in enumerate(rows)}
        if not self._set.is_local:
            current = self._set.current_rows(todo)
            for annotation_id in list(todo):
                theirs = current.get(annotation_id)
                if theirs is not None and theirs.processed:
                    rows[position[annotation_id]] = theirs
                    waiting.discard(annotation_id)
                    todo.remove(annotation_id)
        for annotation_id in todo:
            row = rows[position[annotation_id]]
            if not self._set.is_local:
                self._delete_uploads(row)
            row.mark_excluded(self.session, time)
            # A mask left by an earlier failed upload would be taken for this unit's.
            mask_path(self._set.bundle_dir, annotation_id).unlink(missing_ok=True)
            waiting.discard(annotation_id)
        self._excluded.update(todo)
        self._set.save_local_table()
        lost = self._record(todo, publish_config)
        todo = [i for i in todo if i not in lost]
        for annotation_id in todo:
            self._set.events(UnitExcluded(annotation_id))
        if not waiting:
            self._close(batch)
        return tuple(todo)

    def _delete_uploads(self, row: Row) -> None:
        """Delete what this session uploaded of ``row`` and is not to be kept: of an
        earlier failed commit, or of a unit another session saved meanwhile.

        A failed delete is reported, not fatal: the upload stays tagged on OMERO.
        """
        writes, conn = self._set.omero_writes, self._set.conn
        for kind, object_id in (("FileAnnotation", row.label_id), ("Roi", row.roi_id)):
            if object_id is None:
                continue
            try:
                writes.delete_objects(conn, kind, [object_id])
            except Exception as error:  # noqa: BLE001 - a leftover is reported, not fatal
                self._set.events(
                    ReconcileAction(
                        row.annotation_id,
                        "duplicate",
                        f"{kind} {object_id} is not used and not deleted: {error}",
                    )
                )

    def release(self, batch: Batch) -> None:
        """Hand back the batch's uncommitted units (they stay pending) and clean up."""
        # Also offline: what the session did is recorded locally either way.
        with contextlib.suppress(ConnectionFailed):
            self._set.ensure_connected()
        left = self._open.get(batch.index, set())
        if left:
            self._unclaim(left)
            self._released |= left
            self._set.events(BatchReleased(batch.index, tuple(sorted(left))))
        self._close(batch)

    def _unclaim(self, annotation_ids: set[str]) -> None:
        if not self._set.is_local and annotation_ids:
            claims.release(self._set, self.token, sorted(annotation_ids))

    def _close(self, batch: Batch) -> None:
        self._open.pop(batch.index, None)
        self._scratch.pop(batch.index, None)
        shutil.rmtree(batch.mask_dir, ignore_errors=True)

    def finish(
        self,
        note: str | None = None,
        *,
        status: Literal["finished", "interrupted"] = "finished",
    ) -> int:
        """End the session: record it (with ``note``) in the config and publish it.

        Returns the number of units annotated. Calling it again does nothing.
        """
        # Also offline: what the session did is recorded locally either way.
        with contextlib.suppress(ConnectionFailed):
            self._set.ensure_connected()
        if self._finished:
            return self.annotated
        self._finished = True
        with contextlib.ExitStack() as at_the_end:  # whatever fails before
            at_the_end.callback(self._give_back)
            at_the_end.callback(self._end, note, status)
            left, self._set.unsettled = self._set.unsettled or self._kept, True
            self.flush()  # e.g. the connection was lost at the last table row
            self._set.unsettled = left
        return self.annotated

    def _end(
        self, note: str | None, status: Literal["finished", "interrupted"]
    ) -> None:
        self._unclaim(self._held)
        for index, scratch in list(self._scratch.items()):  # still-open batches
            self._unclaim(self._open.pop(index, set()))
            shutil.rmtree(scratch, ignore_errors=True)
        self._scratch.clear()
        shutil.rmtree(
            self._set.bundle_dir / ".scratch" / f"s{self.session}-revise",
            ignore_errors=True,
        )
        self._set.end_session(self.session, self.annotated, note, status)
        self._set.events(SessionFinished(self.session, self.annotated, note))
        self._log.close()
