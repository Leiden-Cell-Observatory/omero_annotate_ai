# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Going through the images of a set: show, accept, skip, leave out, go back.

:class:`AnnotateLoop` stands between the annotate screen and the core's
:class:`~omero_annotate_ai.session.AnnotationSession`. It guards what the user drew:

- **Accept writes the outlines to this computer before anything else happens**, with who
  accepted them, to a file from which opening the set again saves them. If that write
  fails the image stays on screen.
- **Saving never holds up the next image.** Images are asked for one at a time, up to
  ``batch_size`` ahead, and an accepted one waits its turn to be uploaded. The IO
  worker gets one job at a time, so an image nobody has yet goes before an upload.
- **What could not be uploaded is tried again** after a while, at once when OMERO
  answers again, after a new login (:meth:`AnnotateLoop.use`), and once more on
  :meth:`AnnotateLoop.close`. Accepting an image again replaces what still waits.
- **A colleague's work is never overwritten**: who saved an image first wins, and the
  other outlines are kept in a file the user is told about.

Everything public is called on the GUI thread and all signals arrive there. Methods
named ``_io_*`` run on the IO worker.
"""

from __future__ import annotations

import contextlib
import errno
import logging
import shutil
import time
import traceback
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from qtpy.QtCore import QObject, QTimer, Signal

from ..bundle import (
    Accepted,
    beside,
    mask_path,
    pixel_digest,
    read_accepted,
    read_tiff,
    write_mask,
)
from ..errors import ConnectionFailed, SessionEnded
from ..session import NEEDS_REVIEW
from ..words import count
from .account import enter_group_of
from .messages import sentence

if TYPE_CHECKING:
    from ..annotators import Batch, BatchItem
    from ..napari_plugin._workers import Worker
    from ..session import AnnotationSession
    from ..trainingset import TrainingSet

logger = logging.getLogger(__name__)

RETRY_SECONDS = (5.0, 15.0, 60.0)
"""How long to wait after a failure before trying again; the last one repeats. Without a
connection it stays at the first: trying is only a question whether OMERO answers."""

LOGIN_ENDED = "Your login to OMERO has ended. Log in again to go on."

KEEP_SKIPPED = 2
"""Skipped images that stay reserved, so that Previous can go back to them. Earlier
ones are handed back at once: a colleague can take them."""

KEEP_BYTES = 512 * 2**20
"""Saved images kept in memory to go back to; older ones are read from the folder."""

_NOT_WRITTEN = (errno.ENOSPC, errno.EROFS, errno.EACCES, errno.EPERM)
_DISK = "the disk is not full and that the training set's folder can be changed"
KEEP_READ = 10
"""Saved images of which the disk keeps what micro-SAM read, at least 14 MB each; older
ones are read again when they are clicked on."""


@dataclass(frozen=True, slots=True)
class Shown:
    """An image to outline. ``labels``: outlines to start from (saved, proposed in a
    review, or drawn before), a copy; None when there are none."""

    annotation_id: str
    name: str
    well: str
    condition: str
    pixels: np.ndarray
    context: Mapping[str, np.ndarray]
    labels: np.ndarray | None
    embedding: Path
    made_with: str | None = None
    """The models that took part in outlines an earlier run could not save."""


State = Literal["open", "skipped", "accepted", "excluded", "theirs"]


@dataclass(slots=True)
class _Image:
    """One image this session got, in the order they came."""

    id: str
    name: str
    well: str
    condition: str
    batch: Batch
    embedding: Path
    pixels: np.ndarray | None  # None: not in memory any more
    context: Mapping[str, np.ndarray]
    labels: np.ndarray | None = None  # as accepted last (or to start from)
    made_with: str | None = None
    draft: np.ndarray | None = None  # drawn, not accepted
    state: State = "open"
    saved: bool = False  # the set has outlines of it: the next ones are a correction
    tried: bool = False  # saving it began: the file may match what OMERO has by now


@dataclass(slots=True)
class _Job:
    """Outlines (or an exclusion: ``labels`` None) on their way to the set."""

    image: _Image
    labels: np.ndarray | None = None
    path: Path = Path()
    accepted: Accepted | None = None
    attempts: int = 0
    due: float = 0.0
    # Set on the IO worker by _io_save:
    outcome: str = ""  # revised, unchanged, excluded, conflict, failed, review
    details: str = ""
    error: BaseException | None = None
    marked: bool = False  # the set has (other) outlines of it, or: it is left out
    uploaded: bool = False  # these outlines are saved; only the table is not


@dataclass(slots=True)
class _Ended:
    """What closing could not do."""

    kept: list[_Job] = field(default_factory=list[_Job])
    theirs: list[_Job] = field(default_factory=list[_Job])
    problem: BaseException | None = None


class AnnotateLoop(QObject):
    """One annotation (or review) session on ``ts``, image by image.

    The user's position is one image; accept, skip and exclude go to the first image
    not dealt with yet, wherever :meth:`previous` had led. While there is nothing to
    show, accept and exclude do nothing.
    """

    shown = Signal(object)
    """A :class:`Shown`: this image is on now. Connect it directly (not queued): what
    is passed to :meth:`accept` belongs to the image shown last."""
    waiting = Signal(str)
    """Why nothing can be done right now. Ends with ``shown`` or ``finished``."""
    problem = Signal(str, str)
    """Something the user should know: sentence, details ("" if there are none). Also
    says when a problem told before is over; can still come after :meth:`close`."""
    finished = Signal()
    """No open image left, and nothing is being saved (:attr:`n_unsaved` may still
    count images OMERO did not take; they are tried again until :meth:`close`)."""
    prepared = Signal()
    """:meth:`next_up` has an image it did not have before."""
    unsaved = Signal(int)
    """How many accepted images are not in the set (on OMERO) yet; 0: all are."""

    def __init__(
        self,
        ts: TrainingSet,
        io: Worker,
        *,
        batch_size: int = 3,
        review: bool = False,
        ids: Sequence[str] | None = None,
    ) -> None:
        super().__init__()
        self._ts = ts
        self._io = io
        self._ahead = max(1, batch_size)  # 0 would claim every open image
        self._review = review
        self._ids = ids
        self._stratify = tuple(ts.config.split.stratify_by or ())
        self._session: AnnotationSession | None = None  # made on the IO worker
        self._embeddings = Path()
        self._images: dict[str, _Image] = {}
        self._at: _Image | None = None  # where the user is
        self._on_screen = False  # and whether it is shown (not still being read)
        self._jobs: dict[str, _Job] = {}  # one per image: the newest outlines
        self._saving: _Job | None = None
        self._hand_back: list[_Image] = []
        self._busy = True  # until start() got a session
        self._started = self._closed = False
        self._exhausted = self._told_finished = False
        self._wanted = ""  # the image the user chose and that is still to come
        self._failed_loads = 0
        self._load_due = 0.0
        self._count = 0  # as last emitted with `unsaved`
        self._told_unsaved = False
        self.login_ended = False
        """Only a new login, given to :meth:`use`, helps."""
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.timeout.connect(self._pump)

    # --- what the screen calls ----------------------------------------------------

    def start(self) -> None:
        """Start the session and show the first image."""
        if self._started:
            return
        if self._ts.config.sampling.volumetric:
            self.problem.emit(
                "These are 3D images, which cannot be labelled here yet. Use the "
                "napari plugin for it.",
                "",
            )
            return
        self._started = True
        self.waiting.emit("Getting the first image.")
        self._io.run(self._io_start, self._on_started, self._on_start_failed)

    def next_up(self) -> Shown | None:
        """The image that comes after this one, if it is here already (see
        :attr:`prepared`): to compute its embedding ahead."""
        upcoming = self._next_open(besides=self._at)
        return None if upcoming is None else self._shown(upcoming)

    def use(self, conn: Any) -> None:
        """Go on with a new connection of the same user, after the login ended."""

        def used(_: None) -> None:
            if self._closed:
                return
            self._on_answer()
            self._told_finished = False
            if self._started:
                self._pump()
                self._say_why()
            else:
                self.start()

        self._io.run(
            lambda: self._io_use(conn), used, lambda exc: self._tell(exc, "go on")
        )

    @property
    def saving_fails(self) -> bool:
        """Whether one of the :attr:`n_unsaved` images could not be saved so far."""
        jobs = [*self._jobs.values(), *([self._saving] if self._saving else [])]
        return any(j.attempts and j.labels is not None for j in jobs)

    @property
    def n_unsaved(self) -> int:
        """Accepted images that are not in the set (on OMERO) yet."""
        ids = {i for i, job in self._jobs.items() if job.labels is not None}
        if self._saving is not None and self._saving.labels is not None:
            ids.add(self._saving.image.id)
        return len(ids)

    def accept(self, labels: np.ndarray, segmented_with: str | None = None) -> None:
        """Save ``labels`` as the outlines of the image shown, and go on.

        ``segmented_with``: the models that took part, as ``Row.segmented_with`` has
        them; None when all is drawn by hand.
        """
        image = self._current()
        if image is None or image.pixels is None:
            return
        labels = np.asarray(labels)
        if labels.shape != image.pixels.shape[:2]:
            self.problem.emit(
                f"These labels do not fit {image.name}, so they were not saved. "
                "Open the image again.",
                f"Labels {labels.shape}, image {image.pixels.shape}",
            )
            return
        labels = labels.astype(np.uint32, copy=True)  # not the array on screen
        image.draft = None
        if (
            image.state == "accepted"
            and image.labels is not None
            and np.array_equal(labels, image.labels)
        ):
            self._advance()  # accepted before, and not changed since
            return
        replaced = self._jobs.get(image.id)
        assert self._session is not None
        accepted = self._session.accepted(image.id, segmented_with)
        if image.saved or image.tried:  # never a file the IO worker may be reading
            path = beside(self._ts.bundle_dir, "unsaved", image.id, accepted)
        else:
            path = mask_path(self._ts.bundle_dir, image.id)
        try:
            write_mask(path, labels, accepted)
        except Exception as exc:  # noqa: BLE001 - told; nothing is lost, it stays on screen
            logger.exception("Could not write %s", path)
            self.problem.emit(
                f"The labels of {image.name} could not be written to this computer "
                f"and are not saved. Check that {_DISK}, then save again.",
                "".join(traceback.format_exception(exc)),
            )
            return
        if replaced is not None:
            del self._jobs[image.id]  # the new one goes to the end of the queue
            if replaced.path != path:
                self._drop_file(replaced)
        image.labels, image.state = labels, "accepted"
        self._jobs[image.id] = _Job(image, labels, path, accepted)
        self._go_on()

    def skip(self, draft: np.ndarray | None = None) -> None:
        """Leave the image open for a later session (or a colleague), and go on. An
        image accepted before stays as it was accepted.

        ``draft``: what was drawn so far; shown again if the user comes back to it.
        """
        image = self._at
        if image is None:
            return
        if self._on_screen and image.state in ("open", "skipped"):
            image.state = "skipped"
            self._keep_draft(image, draft)
            skipped = [
                i
                for i in self._images.values()
                if i.state == "skipped" and i.draft is None
            ]
            for old in skipped[:-KEEP_SKIPPED]:
                if old is not image:
                    del self._images[old.id]
                    self._hand_back.append(old)
        else:
            image.draft = None
        self._go_on()

    def exclude(self) -> None:
        """Leave the image out for good: done, without outlines, never shown again."""
        image = self._current()
        if image is None:
            return
        if self._review or image.state in ("accepted", "theirs"):
            self.problem.emit(
                f"{image.name} has saved labels, so it cannot be excluded.", ""
            )
            return
        if image.state != "excluded":
            image.state, image.labels, image.draft = "excluded", None, None
            self._jobs[image.id] = _Job(image)
        self._go_on()

    def previous(self, draft: np.ndarray | None = None) -> None:
        """Back to the image before this one, with its outlines.

        ``draft``: what was drawn on this image so far, not accepted; it is shown
        again when the user comes back to it.
        """
        if self._closed:
            return
        images = list(self._images.values())
        at = len(images) if self._at is None else images.index(self._at)
        earlier = [i for i in images[:at] if i.state != "theirs"]
        if not earlier:
            return
        if self._on_screen and self._at is not None:
            self._keep_draft(self._at, draft)
        self._show(earlier[-1])
        if earlier[-1].saved:
            self._hold(earlier[-1])

    def go_to(self, annotation_id: str, draft: np.ndarray | None = None) -> bool:
        """Show this image of the set; False when this session cannot, because it was
        saved before the session began.

        ``draft``: as for :meth:`previous`.
        """
        image = self._images.get(annotation_id)
        done = {r.annotation_id for r in self._ts.rows if r.processed}
        if self._closed or (image is None and annotation_id in done):
            return False
        if image is not None and image is self._at:
            return True
        if self._on_screen and self._at is not None:
            self._keep_draft(self._at, draft)
        if image is None:
            self._at, self._on_screen, self._wanted = None, False, annotation_id
            self._told_finished = False
            self._load_due = 0.0
            self.waiting.emit("Opening the image.")
            self._pump()
        elif image.state != "theirs":
            self._wanted = ""
            self._show(image)
            if image.saved:
                self._hold(image)
        return True

    def _hold(self, image: _Image) -> None:
        """Keep a saved image from colleagues again: it may be changed now."""
        session = self._session
        assert session is not None

        def held(free: bool) -> None:
            if not free and self._at is image and not self._closed:
                self.problem.emit(
                    f"Somebody else is changing the labels of {image.name} right now. "
                    "If they save first, yours are kept in a file on this computer.",
                    "",
                )

        self._io.run(  # without a connection: found out when it is saved
            lambda: session.hold(image.id), held, lambda _: None
        )

    def close(self, note: str | None = None, interrupted: bool = False) -> None:
        """End the session: save what still waits, hand back the images not done.

        Returns at once; the work is queued on the IO worker. What cannot be saved
        stays on this computer and is uploaded when the set is opened again.
        """
        if self._closed:
            return
        self._closed = True
        self._timer.stop()
        self._at, self._on_screen = None, False
        jobs = list(self._jobs.values())
        if self._saving is not None:  # running now: tried again only if it fails
            jobs.insert(0, self._saving)
        batches = [i.batch for i in self._images.values()]
        batches += [i.batch for i in self._hand_back]
        self._io.run(
            lambda: self._io_end(jobs, batches, note, interrupted),
            self._on_ended,
            lambda exc: self._on_ended(_Ended(problem=exc)),
        )

    # --- where the user is ----------------------------------------------------------

    def _current(self) -> _Image | None:
        return self._at if self._on_screen else None

    def _next_open(self, besides: _Image | None = None) -> _Image | None:
        for image in self._images.values():
            if image.state == "open" and image is not besides:
                return image
        return None

    def _keep_draft(self, image: _Image, draft: np.ndarray | None) -> None:
        if draft is not None:
            image.draft = np.array(draft, np.uint32) if np.any(draft) else None

    def _go_on(self) -> None:
        self._pump()  # first: a slot of `shown` that fails must not stop the saving
        self._advance()

    def _advance(self) -> None:
        """To the first image not dealt with yet, or say what is waited for."""
        if self._closed:
            return
        self._wanted = ""
        image = self._next_open()
        if image is not None:
            self._show(image)
            return
        self._at, self._on_screen = None, False
        self._told_finished = False
        self._say_why()

    def _show(self, image: _Image) -> None:
        self._at, self._on_screen = image, image.pixels is not None
        if image.pixels is not None:
            self.shown.emit(self._shown(image))
            return
        self.waiting.emit("Opening the earlier image.")
        session = self._session
        assert session is not None

        def loaded(unit: tuple[np.ndarray, np.ndarray]) -> None:
            image.pixels, image.labels = unit[0], unit[1].astype(np.uint32)
            if self._at is image and not self._closed:
                self._show(image)

        def failed(exc: BaseException) -> None:
            if self._at is image and not self._closed:
                self._tell(exc, f"open {image.name} again")
                self._advance()

        self._io.run(lambda: session.saved_unit(image.id), loaded, failed)

    def _shown(self, image: _Image) -> Shown:
        assert image.pixels is not None
        labels = image.labels if image.draft is None else image.draft
        return Shown(
            annotation_id=image.id,
            name=image.name,
            well=image.well,
            condition=image.condition,
            pixels=image.pixels,
            context=image.context,
            labels=None if labels is None else labels.copy(),
            embedding=image.embedding,
            made_with=image.made_with,
        )

    def _say_why(self) -> None:
        """Nothing on screen: tell what is waited for, or that all is done."""
        if self._at is not None or self._closed or self._wanted:
            return
        if self.login_ended:
            self.waiting.emit(LOGIN_ENDED)
            return
        if self._told_finished:
            return
        saving = self._saving is not None or any(
            job.attempts == 0 for job in self._jobs.values()
        )
        if not self._exhausted:
            self.waiting.emit(
                "The next image could not be loaded. Trying again in a moment."
                if self._failed_loads
                else "Loading the next image."
            )
        elif saving:
            n = max(1, self.n_unsaved)
            self.waiting.emit(
                f"No open images left. Saving the last {count(n, 'image')}."
            )
        else:
            self._told_finished = True
            self.finished.emit()

    def _tell(self, exc: BaseException, doing: str) -> None:
        self.problem.emit(*sentence(exc, doing))

    # --- one IO job at a time ---------------------------------------------------------

    def _pump(self) -> None:
        """Give the IO worker its next job, the most urgent one first."""
        self._report_unsaved()
        if self._busy or self._closed:
            return
        now = time.monotonic()
        ahead = sum(i.state == "open" for i in self._images.values())
        want = bool(self._wanted) or (not self._exhausted and ahead < self._ahead)
        job = next((j for j in self._jobs.values() if j.due <= now), None)
        first = bool(self._wanted) or ahead == 0  # the user waits for it
        if want and first and self._load_due <= now:
            self._load()
        elif job is not None:
            self._save(job)
        elif self._hand_back:
            self._release(self._hand_back.pop(0))
        elif want and self._load_due <= now:
            self._load()
        else:
            due = [j.due for j in self._jobs.values()]
            due += [self._load_due] if want else []
            if due:
                self._timer.start(max(1, int(1000 * (min(due) - now)) + 1))

    def _on_answer(self) -> None:
        """OMERO answers: what failed before need not wait longer."""
        self.login_ended = False
        self._load_due = 0.0
        for job in self._jobs.values():
            job.due = 0.0

    def _run(self, fn: Callable[[], Any], done: Callable[[Any], None]) -> None:
        """Run ``fn``, which does not raise by itself, then ``done`` and the next job."""
        self._busy = True

        def after(value: Any) -> None:
            self._busy = False
            if self._closed:
                return
            done(value)
            self._pump()
            self._say_why()

        self._io.run(fn, after, lambda exc: self._on_lost_job(exc))

    def _on_lost_job(self, exc: BaseException) -> None:
        """A job died of something that is not an ``Exception``: treat it as failed."""
        job = self._saving
        self._busy = False
        if self._closed:
            return
        if job is not None:
            job.outcome, job.details = "failed", repr(exc)
            self._on_saved(job)
        else:
            self._on_loaded(exc)
        self._pump()

    def _report_unsaved(self) -> None:
        if self.n_unsaved != self._count:
            self._count = self.n_unsaved
            self.unsaved.emit(self._count)

    # --- getting images ---------------------------------------------------------------

    def _io_start(self) -> None:
        # Images one by one: each is shown as soon as it is there, and never more
        # than `batch_size` open ones are kept from colleagues.
        session = self._ts.start_session(
            batch_size=1, review=self._review, ids=self._ids
        )
        self._embeddings = session.scratch
        for left in self._embeddings.parent.glob("s*-revise/*.zarr"):  # after a crash
            shutil.rmtree(left, ignore_errors=True)
        self._session = session  # last: close() may come at any moment

    def _on_started(self, _: None) -> None:
        self._busy = False
        self._pump()

    def _io_use(self, conn: Any) -> None:
        if self._ts.table_id is not None:
            enter_group_of(conn, self._ts.table_id)
        self._ts.use_connection(conn)

    def _on_start_failed(self, exc: BaseException) -> None:
        self._started = False  # start() may be called again
        self.login_ended = isinstance(exc, SessionEnded)
        if not self._closed:
            self._tell(exc, "start going through the images")

    def _load(self) -> None:
        wanted = self._wanted

        def loaded(result: _Image | BaseException | None) -> None:
            if result is None and wanted:
                self._not_free(wanted)
            else:
                self._on_loaded(result)

        self._run(lambda: self._io_load(wanted), loaded)

    def _not_free(self, annotation_id: str) -> None:
        """The chosen image is with somebody else, who has it open or has saved it."""
        self._on_answer()
        if self._wanted == annotation_id:
            self._wanted = ""
            self.problem.emit("Somebody else is working on that image.", "")
            self._advance()

    def _io_load(self, wanted: str) -> _Image | Exception | None:
        assert self._session is not None
        try:
            batch = self._session.next_batch([wanted] if wanted else None)
            if batch is None:
                return None
            return self._io_image(batch, batch.items[0])
        except Exception as exc:  # noqa: BLE001 - told, and tried again
            logger.exception("Could not load the next image")
            return exc

    def _io_image(self, batch: Batch, item: BatchItem) -> _Image:
        labels, made_with = item.initial_mask, None
        if labels is None:
            # Accepted in an earlier run that could not save it: not to be drawn twice.
            left = mask_path(self._ts.bundle_dir, item.annotation_id)
            with contextlib.suppress(Exception):
                if left.exists():
                    labels = read_tiff(left, lambda: item.pixels.size)
                    accepted = read_accepted(left)
                    made_with = None if accepted is None else accepted.made_with
            if labels is not None and labels.shape != item.pixels.shape[:2]:
                labels = None
        name, well, condition = item.annotation_id, "", ""
        if item.unit is not None:
            identity = item.unit.identity
            name, well = identity.image_name, identity.well
            keys = self._stratify or tuple(identity.well_metadata)
            condition = ", ".join(
                identity.well_metadata[k] for k in keys if k in identity.well_metadata
            )
        return _Image(
            id=item.annotation_id,
            name=name,
            well=well,
            condition=condition,
            batch=batch,
            embedding=self._embeddings / f"{item.annotation_id}.zarr",
            pixels=item.pixels,
            context=item.context,
            labels=None if labels is None else labels.astype(np.uint32),
            made_with=made_with,
            saved=self._review,
        )

    def _on_loaded(self, result: _Image | BaseException | None) -> None:
        if isinstance(result, BaseException):
            self._failed_loads += 1
            self._load_due = self._later(self._failed_loads, result)
            if isinstance(result, SessionEnded):
                self._tell_login_ended("".join(traceback.format_exception(result)))
            elif self._failed_loads == 1:
                self._tell_not_loaded(result)
            return
        if self._failed_loads:
            self.problem.emit("Images load again.", "")
        self._failed_loads = 0
        self._on_answer()
        if result is None:
            self._exhausted = True
            return
        self._images[result.id] = result
        if self._wanted == result.id:
            self._wanted = ""
            self._hand_back_idle(besides=result)
            self._show(result)
        elif self._at is None and not self._wanted:
            self._show(result)
        else:
            self.prepared.emit()

    def _hand_back_idle(self, besides: _Image) -> None:
        """Images the user only looked at do not stay reserved."""
        idle = [
            i
            for i in self._images.values()
            if i.state == "open" and i.draft is None and i is not besides
        ]
        for old in idle[: -self._ahead]:
            del self._images[old.id]
            self._hand_back.append(old)

    def _tell_not_loaded(self, exc: BaseException) -> None:
        text, details = sentence(exc, "load the next image")
        if not isinstance(exc, ConnectionFailed):  # which says what to do itself
            here = isinstance(exc, OSError) and exc.errno in _NOT_WRITTEN
            check = f"that {_DISK}" if here else "the connection to OMERO"
            text = (
                "The next image could not be loaded. This is tried again by itself; if "
                f"it keeps failing, check {check}."
            )
        self.problem.emit(text, details)

    def _release(self, image: _Image) -> None:
        def release() -> None:
            assert self._session is not None
            try:
                self._session.release(image.batch)
            except Exception:  # noqa: BLE001 - closing hands it back too
                logger.warning("Could not hand back %s", image.id, exc_info=True)

        self._run(release, lambda _: None)

    def _tell_login_ended(self, details: str) -> None:
        if self.login_ended:
            return
        self.login_ended = True
        safe = " What you accepted is safe on this computer." if self.n_unsaved else ""
        self.problem.emit(LOGIN_ENDED + safe, details)

    @staticmethod
    def _later(attempts: int, error: BaseException | None) -> float:
        if isinstance(error, ConnectionFailed) and not isinstance(error, SessionEnded):
            attempts = 1
        wait = RETRY_SECONDS[min(attempts, len(RETRY_SECONDS)) - 1]
        return time.monotonic() + wait

    # --- saving -----------------------------------------------------------------------

    def _save(self, job: _Job) -> None:
        del self._jobs[job.image.id]
        self._saving, job.image.tried = job, True
        self._run(lambda: self._io_save(job), lambda _: self._on_saved(job))

    def _io_save(self, job: _Job) -> None:
        """Try to save ``job`` and note in it how that went; never raises."""
        session, image = self._session, job.image
        assert session is not None
        job.outcome, job.details, job.error = "failed", "", None
        try:
            if job.labels is None:
                done = session.exclude(image.batch, [image.id], publish_config=False)
                job.outcome = "excluded" if image.id in done else "conflict"
                if job.marked:  # by an earlier attempt, but not in the table
                    session.flush()
                    job.outcome = "excluded"
            else:
                assert job.accepted is not None
                if not job.path.exists():  # a failed attempt moved it
                    write_mask(job.path, job.labels, job.accepted)
                job.outcome = session.save(
                    image.batch,
                    image.id,
                    job.path,
                    segmented_with=job.accepted.made_with,
                )
        except Exception as exc:  # noqa: BLE001 - told, and tried again
            logger.exception("Could not save %s", image.id)
            job.details = "".join(traceback.format_exception(exc))
            job.error = exc
        row = next(r for r in self._ts.rows if r.annotation_id == image.id)
        if job.labels is None:
            job.marked = row.excluded
            return
        job.marked = row.processed and not row.excluded
        job.uploaded = (
            row.processed
            and row.mask_digest == pixel_digest(job.labels)
            and (self._ts.is_local or row.label_id is not None)
        )
        if job.outcome == "failed" and not job.details:
            job.details = row.error or ""
            if job.details.startswith(NEEDS_REVIEW):
                job.outcome = "review"  # trying again would not change it

    def _on_saved(self, job: _Job) -> None:
        self._saving = None
        image, newer = job.image, self._jobs.get(job.image.id)
        if job.labels is not None:
            image.saved = job.marked
        if newer is not None:  # accepted again meanwhile: only the newest counts
            self._drop_file(job)
            return
        if job.outcome == "failed":
            job.attempts += 1
            job.due = self._later(job.attempts, job.error)
            self._jobs[image.id] = job
            if isinstance(job.error, SessionEnded):
                self._tell_login_ended(job.details)
            elif job.attempts == 1:
                self._told_unsaved = True
                self._tell_failed(job)
            return
        self._on_answer()
        if job.outcome in ("conflict", "review"):
            image.state = "theirs"
            if image is not self._at:
                del self._images[image.id]
            self._tell_theirs(job)
        elif self._told_unsaved and not any(j.attempts for j in self._jobs.values()):
            self._told_unsaved = False
            self.problem.emit("What could not be saved before is saved now.", "")
        self._forget_old()

    def _drop_file(self, job: _Job) -> None:
        """Delete the file of outlines the user has replaced, if it is one of its own."""
        if job.labels is not None and job.path != mask_path(
            self._ts.bundle_dir, job.image.id
        ):
            job.path.unlink(missing_ok=True)

    def _tell_failed(self, job: _Job) -> None:
        name, n = job.image.name, self.n_unsaved
        if job.labels is None:
            text = f"{name} could not be marked as left out yet."
        elif job.uploaded:
            text = f"The labels of {name} are saved, but not in the table on OMERO yet."
        else:
            which = name if n == 1 else count(n, "image")
            saved = "saved" if self._ts.is_local else "uploaded"
            text = (
                f"The labels of {which} could not be {saved} yet. They are safe on "
                "this computer."
            )
        self.problem.emit(f"{text} This is tried again by itself.", job.details)

    def _tell_theirs(self, job: _Job) -> None:
        image, bundle = job.image, self._ts.bundle_dir
        if job.accepted is None:
            self.problem.emit(
                f"{image.name} was done on another computer meanwhile. That is kept.",
                "",
            )
            return
        assert self._session is not None
        if job.outcome == "review":
            self.problem.emit(
                f"Other labels of {image.name} are on OMERO already. Yours are kept "
                "on this computer, and the image is marked for checking.",
                f"{job.details}\nYours: {mask_path(bundle, image.id)}",
            )
            return
        kept = beside(bundle, "conflicts", image.id, job.accepted)
        self.problem.emit(
            f"{image.name} was saved on another computer first. Those labels are "
            "kept; yours are in a file on this computer (Copy details).",
            f"Yours: {kept}",
        )

    def _forget_old(self) -> None:
        """Keep the newest saved images in memory, up to ``KEEP_BYTES``, and what
        micro-SAM read of the last ``KEEP_READ`` on disk."""
        room, read, old = KEEP_BYTES, KEEP_READ, []
        for image in reversed(list(self._images.values())):
            if image.pixels is None or image.state in ("open", "skipped"):
                continue
            arrays = [image.pixels, image.labels, *image.context.values()]
            room -= sum(a.nbytes for a in arrays if a is not None)
            pending = image.id in self._jobs or (
                self._saving is not None and self._saving.image is image
            )
            read -= 1
            if pending or image is self._at or image.state != "accepted":
                continue
            if image.draft is not None:
                continue
            if room < 0:
                image.pixels, image.labels, image.context = None, None, {}
            if room < 0 or read < 0:
                old.append(image.embedding)

        def remove() -> None:
            for path in old:
                shutil.rmtree(path, ignore_errors=True)

        self._io.run(remove, lambda _: None, lambda _: None)

    # --- the end ----------------------------------------------------------------------

    def _io_end(
        self,
        jobs: Sequence[_Job],
        batches: Sequence[Batch],
        note: str | None,
        interrupted: bool,
    ) -> _Ended:
        ended, session = _Ended(), self._session
        if session is None:  # closed before it began, or it could not begin
            return ended
        newest = {job.image.id: job for job in jobs}
        offline = False
        for job in jobs:
            if job is not newest[job.image.id]:
                self._drop_file(job)  # accepted again while it was being saved
                continue
            if job.outcome in ("", "failed"):  # else: it was running, and went well
                if offline:
                    job.outcome = "failed"
                else:
                    self._io_save(job)
                    offline = isinstance(job.error, ConnectionFailed)
            if job.outcome in ("conflict", "review"):
                ended.theirs.append(job)
            if job.outcome != "failed":
                continue
            ended.kept.append(job)
            if job.labels is not None and job.accepted is not None:
                try:
                    if not job.path.exists():
                        write_mask(job.path, job.labels, job.accepted)
                    job.path = session.keep(job.image.id, job.path)
                except Exception:  # noqa: BLE001 - it stays in the file it is in
                    logger.exception("Could not file %s", job.path)
        for batch in batches:  # finish() does this too, but stops at the first error
            with contextlib.suppress(Exception):
                session.release(batch)
        try:
            session.finish(note, status="interrupted" if interrupted else "finished")
        except Exception as exc:  # noqa: BLE001 - told; opening the set repairs it
            logger.exception("Could not end the session")
            ended.problem = exc
        return ended

    def _on_ended(self, ended: _Ended) -> None:
        self._jobs, self._saving = {}, None
        for job in ended.theirs:
            self._tell_theirs(job)
        outlines = [j for j in ended.kept if j.labels is not None and not j.uploaded]
        details = "\n".join(
            [f"{j.image.name}: {j.path}\n{j.details}" for j in outlines]
            + (
                []
                if ended.problem is None
                else ["".join(traceback.format_exception(ended.problem))]
            )
        )
        if outlines and self._ts.is_local:
            self.problem.emit(
                f"The labels of {count(len(outlines), 'image')} could not be saved. "
                "They are safe on this computer: open the training set again, and they are "
                "saved.",
                details,
            )
        elif outlines:
            self.problem.emit(
                f"The labels of {count(len(outlines), 'image')} could not be "
                "uploaded. They are safe on this computer: open the training set again here "
                "when OMERO can be reached, and they are uploaded.",
                details,
            )
        elif ended.kept or ended.problem is not None:
            self.problem.emit(
                "OMERO could not be told that you stopped. Open the training set again here "
                "later; until then some images stay reserved for you.",
                details,
            )
