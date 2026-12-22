# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""What micro-SAM does next: it can do one thing at a time, and the user goes first.

:class:`Asking` gives the compute worker one job after another and chooses each only
when the one before is done, so nothing that was asked waits longer than one job:

1. clicks and boxes, each a promise: every one is answered, in turn;
2. objects from a whole-image model, when asked for;
3. the outline under the mouse, only the newest;
4. the tile of the image (:mod:`~omero_annotate_ai.app.tiles`) under the mouse;
5. objects like the ones kept (:mod:`~omero_annotate_ai.app.similar`);
6. the tiles in view, from its middle outwards, then the rest of the image;
7. the same for the next image.

Reading a tile takes seconds without a graphics card, and a click has to wait for it. So
6 and 7 begin when the user has asked nothing for a moment.
"""

from __future__ import annotations

import logging
import statistics
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtCore import QObject, QTimer, Signal

from .loop import Shown
from .models import Prompt
from .objects import Objects
from .tiles import Tile, nearest, tile_at

if TYPE_CHECKING:
    from .similar import Suggesting
    from .window import MainWindow

logger = logging.getLogger(__name__)

SLOW_SECONDS, FAST_SECONDS = 0.15, 0.1
"""With a median above the first, outlines come on a click instead of under the mouse;
below the second they follow the mouse again (another program has stopped)."""
SAMPLES = 10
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
    doing: str = "outline the object"
    failed: Callable[[], None] = lambda: None
    tried: bool = False


class Asking(QObject):
    """The questions of one annotate screen. All calls and signals on the GUI thread."""

    changed = Signal()
    """What :meth:`words` says, or what is suggested, may have changed."""
    problem = Signal(object, str)
    """An exception, and what could not be done ("outline the object")."""
    paced = Signal()
    """:attr:`on_click` changed."""

    def __init__(
        self,
        window: MainWindow,
        model: str,
        view: Callable[[], tuple[float, float, float, float]],
        suggest: Suggesting,
        objects: Callable[[], Objects],
    ) -> None:
        super().__init__()
        self._compute, self._models = window.compute, window.models
        self.model, self._view = model, view
        self._suggest, self._objects = suggest, objects
        self.made_with = ""
        """The micro-SAM that drew the last outline, as ``Row.segmented_with`` has it."""
        self.can_click = self._models.available("microsam")
        self.on_click = False
        """Outlines come on a click, not under the mouse."""
        self.mouse: tuple[int, int] | None = None
        self.next_up: Shown | None = None
        """The image to read when this one is done."""
        self._image: Shown | None = None
        self._read: dict[str, set[int]] = {}  # tiles micro-SAM can answer on
        self._promises: deque[_Question] = deque()
        self._others: deque[_Question] = deque()
        self._newest: _Question | None = None  # under the mouse
        self._running = False
        self._reading: tuple[str, int] | None = None  # the tile being read
        self._failures = 0  # of what nobody asked for, in a row
        self._stopped = False  # nothing more of that until the user asks something
        self._closed = False
        self._times: deque[float] = deque(maxlen=SAMPLES)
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
        self.mouse = None
        self._failures, self._stopped = 0, False
        self._shown_at = time.monotonic()
        if image is not None and self._tiles(image):
            self._rest.start()  # the first click comes soon: nothing long before it
        self.go_on()

    def close(self) -> None:
        self.show(None)
        self._closed = True
        self._rest.stop()
        self._watch.stop()

    def is_read(self, at: tuple[int, int]) -> bool:
        """Whether micro-SAM can answer at a pixel of the image."""
        image = self._image
        if image is None:
            return False
        return tile_at(image.pixels.shape, *at).number in self._tiles(image)

    def _tiles(self, image: Shown) -> set[int]:
        return self._read.setdefault(image.annotation_id, set())

    @property
    def goes_on(self) -> bool:
        """Whether micro-SAM is asked for what nobody clicked on."""
        return self.can_click and not self._stopped

    # --- questions ------------------------------------------------------------------

    @property
    def owed(self) -> int:
        """Clicks and boxes that have no answer yet."""
        return len(self._promises)

    def outline(self, image: Shown, prompt: Prompt) -> np.ndarray:
        """micro-SAM's outline, on the compute worker."""
        started = time.monotonic()
        mask = self._models.outline(image.annotation_id, prompt)
        self._times.append(time.monotonic() - started)
        self.made_with = self._models.made_with("microsam", {"variant": self.model})
        return mask

    def promise(self, prompt: Prompt, use: Done) -> None:
        """Hand the outline for ``prompt`` to ``use``, whatever the mouse does
        meanwhile."""
        image = self._image
        assert image is not None
        tile = prompt.tile(image.pixels.shape)
        self._newest = None
        self._promises.append(_Question(lambda: self.outline(image, prompt), use, tile))
        self._asked()

    def look(self, prompt: Prompt, show: Done) -> None:
        """As :meth:`promise`, but forgotten when something else is asked."""
        image = self._image
        assert image is not None
        tile = prompt.tile(image.pixels.shape)
        self._newest = _Question(lambda: self.outline(image, prompt), show, tile)
        self._asked()

    def forget_all(self) -> None:
        """Nothing that was asked for this image is wanted any more."""
        self._promises.clear()
        self._others.clear()
        self._newest = None

    def forget_look(self) -> None:
        self._newest = None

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
        newest = self._newest
        if newest is not None and newest.tile is not None:
            if newest.tile.number in read:
                self._answer(image, newest)
            else:
                self._read_tile(image, newest.tile)
            return
        if self._stopped:
            return
        if self.mouse is not None and not self.is_read(self.mouse):
            self._read_tile(image, tile_at(image.pixels.shape, *self.mouse))
            return
        objects = self._objects()
        if self._propose(image, objects.labels, objects.count):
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
        if self.next_up is not None:
            labels = self.next_up.labels
            if labels is None:
                labels = np.zeros(self.next_up.pixels.shape, np.uint32)
            self._propose(self.next_up, labels, 0)

    def _propose(self, image: Shown, labels: np.ndarray, count: int) -> bool:
        read = self._tiles(image)
        step = self._suggest.step(image, labels, count, read, self.outline)
        if step is None:
            return False
        self._start(*step, lambda _: self._stop_if_it_goes_on())
        return True

    def _answer(self, image: Shown, question: _Question) -> None:
        def waits() -> bool:
            """Whether it is still wanted; from here on it is not asked again."""
            for queue in (self._promises, self._others):
                if question in queue:
                    queue.remove(question)
                    return True
            if question is self._newest:
                self._newest = None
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
                self._tiles(image).clear()  # until a click: the mouse need not ask
            question.failed()
            self.problem.emit(exc, question.doing)

        # Unless the user went on meanwhile: then the model is left free.
        self._start(
            lambda: question.fn() if image is self._image else None, done, failed
        )

    def _read_tile(self, image: Shown, tile: Tile) -> None:
        key = image.annotation_id
        self._reading = key, tile.number

        def read() -> float:
            started = time.monotonic()
            self._models.embed(
                key, image.pixels, image.embedding, self.model, tile.number
            )
            return time.monotonic() - started

        def done(seconds: float) -> None:
            self._last_tile = time.monotonic()
            self._tiles(image).add(tile.number)
            rest = min(max(REST_MS, 500 * seconds), REST_MOST_MS)
            self._rest.setInterval(round(rest))
            ready, of = self.progress
            if ready == of and self._image is image:
                self._rest.start()  # the user can only begin now

        def failed(exc: BaseException) -> None:
            self._stop_if_it_goes_on()
            if self._stopped and image is self._image:
                self._promises.clear()  # none of them would do better
                self._newest = None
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
            self._judge_pace()
            self.go_on()

        self._compute.run(
            lambda: None if self._closed else fn(),
            lambda value: finished(done, value, True),
            lambda exc: finished(failed, exc, False),
        )

    def _judge_pace(self) -> None:
        """Outlines that lag behind the mouse are a nuisance: then they wait for a
        click."""
        if len(self._times) < SAMPLES:
            return
        usual = statistics.median(self._times)
        if (usual < FAST_SECONDS) if self.on_click else (usual > SLOW_SECONDS):
            self.on_click = not self.on_click
            self._times.clear()
            self.paced.emit()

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
            text = "micro-SAM stopped and is starting again. Your outlines are kept"
            return f"{text}. {what} answered then" if owed else text
        ready, of = self.progress
        if ready < of:
            if self._stopped:
                return (
                    "Clicking does not work here now. Click to try again, or use the "
                    "brush"
                )
            text = "Preparing this image for clicking"
            if of > 1:
                text = f"Preparing what you see for clicking, {ready} of {of} parts"
            if owed:
                return f"{text}. {what} answered as soon as possible"
            if time.monotonic() - self._shown_at < TELL_SECONDS:
                return ""
            return text if ready else f"{text}. The brush works already"
        if owed and self._reading is not None:
            return f"micro-SAM is reading ahead. {what} answered right after"
        return ""
