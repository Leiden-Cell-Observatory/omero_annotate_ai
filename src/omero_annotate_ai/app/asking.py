# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""What micro-SAM does next: it can do one thing at a time, and the user goes first.

:class:`Asking` gives the compute worker one job after another and chooses each only
when the one before is done, so nothing that was asked waits longer than one job:

1. clicks, each a promise: every one is answered, in turn;
2. objects from a whole-image model, when asked for;
3. the tiles (:mod:`~omero_annotate_ai.app.tiles`) in view, from its middle outwards,
   then the rest of the image;
4. the same for the next image.

Reading a tile takes seconds without a graphics card, and a click has to wait for it. So
3 and 4 begin when the user has asked nothing for a moment.
"""

from __future__ import annotations

import logging
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtCore import QObject, QTimer, Signal

from .loop import Shown
from .models import Prompt
from .tiles import Tile, nearest

if TYPE_CHECKING:
    from .panel import Panel

logger = logging.getLogger(__name__)

REST_MS, REST_MOST_MS = 300, 5000
"""How long the user has asked nothing before more is read: half the time a tile takes on
this computer, within these limits..."""
REST_AT_LATEST = 10.0
"""...or, for who never rests, once in this many seconds."""
TELL_SECONDS = 0.3
"""An image that is ready within this long needs no words."""

Done = Callable[[Any], None]


@dataclass(slots=True, eq=False)
class _Question:
    """Something about the image on screen that ``fn`` answers, on the compute worker,
    once micro-SAM has read ``tile`` (None: it need not)."""

    fn: Callable[[], Any]
    done: Done
    tile: Tile | None = None
    doing: str = "label the object"
    failed: Callable[[], None] = lambda: None
    tried: bool = False


class Asking(QObject):
    """The questions of one annotate screen. All calls and signals on the GUI thread."""

    changed = Signal()
    """What :meth:`words` says may have changed."""
    problem = Signal(object, str)
    """An exception, and what could not be done ("label the object")."""

    def __init__(
        self,
        panel: Panel,
        model: str,
        view: Callable[[], tuple[float, float, float, float]],
    ) -> None:
        super().__init__()
        self._compute, self._models = panel.compute, panel.models
        self.model, self._view = model, view
        self.made_with = ""
        """The micro-SAM that made the last label, as ``Row.segmented_with`` has it."""
        self.can_click = self._models.available("microsam")
        self.next_up: Shown | None = None
        """The image to read when this one is done."""
        self._image: Shown | None = None
        self._read: dict[str, set[int]] = {}  # tiles micro-SAM can answer on
        self._promises: deque[_Question] = deque()
        self._others: deque[_Question] = deque()
        self._running = False
        self._reading: tuple[str, int] | None = None  # the tile being read
        self._failures = 0  # of what nobody asked for, in a row
        self._stopped = False  # nothing more of that until the user asks something
        self._closed = False
        self._last_tile = 0.0
        self._rest = QTimer(self)
        self._rest.setSingleShot(True)
        self._rest.setInterval(REST_MS)
        self._rest.timeout.connect(self.go_on)
        self._shown_at = 0.0
        self._watch = QTimer(self)  # while a job runs: what it does may need words
        self._watch.setInterval(round(1000 * TELL_SECONDS))
        self._watch.timeout.connect(self.changed)

    # --- the image ------------------------------------------------------------------

    def show(self, image: Shown | None) -> None:
        """Another image is on screen, or none: what was asked before is not wanted."""
        self._image = image
        self.forget_all()
        self._failures, self._stopped = 0, False
        self._shown_at = time.monotonic()
        if image is not None and self._tiles(image):
            self._rest.start()  # the first click comes soon: nothing long before it
        self.go_on()

    def use(self, model: str) -> None:
        """Another micro-SAM answers from now on: its name, or the file of an own one."""
        if model != self.model:
            self.model = model
            self._read = {}  # an answer that comes still belongs to the old one
            self.show(self._image)

    def close(self) -> None:
        self.show(None)
        self._closed = True
        self._rest.stop()
        self._watch.stop()

    def _tiles(self, image: Shown) -> set[int]:
        return self._read.setdefault(image.annotation_id, set())

    # --- questions ------------------------------------------------------------------

    @property
    def owed(self) -> int:
        """Clicks that have no answer yet."""
        return len(self._promises)

    def outline(self, image: Shown, prompt: Prompt) -> np.ndarray:
        """micro-SAM's outline, on the compute worker."""
        mask = self._models.outline(image.annotation_id, prompt)
        key = "own_model" if Path(self.model).is_absolute() else "variant"
        self.made_with = self._models.made_with("microsam", {key: self.model})
        return mask

    def promise(self, prompt: Prompt, use: Done) -> None:
        """Hand the outline for ``prompt`` to ``use``."""
        image = self._image
        assert image is not None
        tile = prompt.tile(image.pixels.shape)
        self._promises.append(_Question(lambda: self.outline(image, prompt), use, tile))
        self._asked()

    def forget_all(self) -> None:
        """Nothing that was asked for this image is wanted any more."""
        self._promises.clear()
        self._others.clear()

    def run(
        self, fn: Callable[[], Any], done: Done, failed: Callable[[], None], doing: str
    ) -> None:
        """Another model's work on this image."""
        self._others.append(_Question(fn, done, None, doing, failed))
        self.go_on()

    def _asked(self) -> None:
        if self._stopped:  # it did not work before: try again
            self._failures, self._stopped = 0, False
        self._be_quiet()
        self.go_on()

    def _be_quiet(self) -> None:
        """The user is busy: nothing long for a moment."""
        if time.monotonic() - self._last_tile < REST_AT_LATEST:
            self._rest.start()

    # --- one job at a time ----------------------------------------------------------

    def go_on(self) -> None:
        """Give the compute worker its next job, unless it has one."""
        if not self._running and not self._closed:
            self._choose()
        if not self._closed:
            self.changed.emit()

    def _choose(self) -> None:
        image = self._image
        if image is None:
            return
        if self.can_click:
            read = self._tiles(image)
            for question in self._promises:
                if question.tile is not None and question.tile.number in read:
                    self._answer(image, question)
                    return
            if self._promises and self._promises[0].tile is not None:
                self._read_tile(image, self._promises[0].tile)
                return
        if self._others:
            self._answer(image, self._others[0])
            return
        if not self.can_click:
            return
        if self._stopped:
            return
        if self._rest.isActive():
            return
        for one, view in ((image, self._view()), (self.next_up, None)):
            if one is None:
                continue
            for tile in nearest(one.pixels.shape, view):
                if tile.number not in self._tiles(one):
                    self._read_tile(one, tile)
                    return

    def _answer(self, image: Shown, question: _Question) -> None:
        def waits() -> bool:
            """Whether it is still wanted; from here on it is not asked again."""
            for queue in (self._promises, self._others):
                if question in queue:
                    queue.remove(question)
                    return True
            return False

        def done(value: Any) -> None:
            if waits() and image is self._image:
                self._be_quiet()  # the next click comes soon
                question.done(value)

        def failed(exc: BaseException) -> None:
            if question.tile is not None and not question.tried:
                # Its process may have ended (no memory), and is then started again.
                logger.warning("Asking micro-SAM once more: %s", exc)
                question.tried = True
                return
            if not waits() or image is not self._image:
                return
            if question.tile is not None:
                self._stopped = True
                self._tiles(image).clear()
            question.failed()
            self.problem.emit(exc, question.doing)

        # Unless the user went on meanwhile: then the model is left free.
        self._start(
            lambda: question.fn() if image is self._image else None, done, failed
        )

    def _read_tile(self, image: Shown, tile: Tile) -> None:
        key, model, tiles = image.annotation_id, self.model, self._tiles(image)
        self._reading = key, tile.number

        def read() -> float:
            started = time.monotonic()
            folder = image.embedding / Path(model).name
            self._models.embed(key, image.pixels, folder, model, tile.number)
            return time.monotonic() - started

        def done(seconds: float) -> None:
            self._last_tile = time.monotonic()
            tiles.add(tile.number)
            rest = min(max(REST_MS, 500 * seconds), REST_MOST_MS)
            self._rest.setInterval(round(rest))
            ready, of = self.progress
            if ready == of and self._image is image:
                self._rest.start()  # the user can only begin now

        def failed(exc: BaseException) -> None:
            self._stop_if_it_goes_on()
            if self._stopped and image is self._image:
                self._promises.clear()  # none of them would do better
                self.problem.emit(exc, "prepare this image for clicking")

        self._start(read, done, failed)

    def _stop_if_it_goes_on(self) -> None:
        """Something nobody asked for failed: it is tried once more, then left."""
        self._failures += 1
        self._stopped = self._failures > 1

    def _start(
        self,
        fn: Callable[[], Any],
        done: Done,
        failed: Callable[[BaseException], None] = lambda _: None,
    ) -> None:
        self._running = True
        self._watch.start()

        def finished(tell: Callable[[Any], None], value: Any, good: bool) -> None:
            self._running, self._reading = False, None
            if self._closed:
                return
            self._watch.stop()
            if good:
                self._failures = 0
            tell(value)
            self.go_on()

        self._compute.run(
            lambda: None if self._closed else fn(),
            lambda value: finished(done, value, True),
            lambda exc: finished(failed, exc, False),
        )

    # --- words ------------------------------------------------------------------------

    @property
    def progress(self) -> tuple[int, int]:
        """How many of the tiles in view are read, and how many there are."""
        if self._image is None:
            return 0, 0
        seen = nearest(self._image.pixels.shape, self._view(), only=True)
        read = self._tiles(self._image)
        return sum(tile.number in read for tile in seen), len(seen)

    @property
    def starts_again(self) -> bool:
        """Whether micro-SAM's process ended and is on its way back."""
        return self._models.starting == "microsam" and any(self._read.values())

    def words(self) -> str:
        """What the user should know about clicking right now, often nothing."""
        image = self._image
        if image is None or not self.can_click or self._closed:
            return ""
        owed = self.owed
        what = "Your click is" if owed == 1 else f"Your {owed} clicks are"
        if self.starts_again:
            text = "micro-SAM stopped and is starting again. Your labels are kept"
            return f"{text}. {what} answered then" if owed else text
        ready, of = self.progress
        if ready < of:
            if self._stopped:
                return (
                    "micro-SAM does not work here now. Click to try again, or use the "
                    "brush"
                )
            text = "micro-SAM is reading this image"
            if of > 1:
                text = f"micro-SAM is reading what you see, {ready} of {of} parts"
            if owed:
                return f"{text}. {what} answered as soon as possible"
            if time.monotonic() - self._shown_at < TELL_SECONDS:
                return ""
            return text
        if owed and self._reading is not None:
            return f"micro-SAM is reading ahead. {what} answered right after"
        return ""
