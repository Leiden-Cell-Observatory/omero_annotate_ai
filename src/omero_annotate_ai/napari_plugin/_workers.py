# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# (conda's PyQt5 ships no type stubs, so Qt classes are unknown to pyright.)
"""Background threads for the plugin, with results delivered on the Qt main thread.

Two single-thread executors, so nothing runs concurrently that must not:

- the **IO worker** owns every call that touches the OMERO connection or the
  training-set folder (connect, list, open, next batch, commit, finish). A
  BlitzGateway must be used from one thread at a time; routing all calls through
  one thread guarantees that by construction.
- the **compute worker** loads the SAM model once and computes image embeddings,
  so napari stays responsive while an embedding is computed.

Callbacks (``on_done``/``on_error``) always run on the main thread: results travel
back through a Qt signal, which Qt queues onto the thread of the receiving object.
An answer for a widget that was deleted meanwhile is dropped (see :func:`is_gone`).
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from qtpy.compat import isalive
from qtpy.QtCore import QObject, Signal

from ..events import Event

logger = logging.getLogger(__name__)

T = TypeVar("T")
ErrorHandler = Callable[[BaseException], None]


def is_gone(callback: Callable[..., Any]) -> bool:
    """Whether a Qt object that ``callback`` works on was deleted: the object of a
    method, or one a nested function uses."""
    used = [getattr(callback, "__self__", None)]
    for cell in getattr(callback, "__closure__", None) or ():
        with contextlib.suppress(ValueError):  # a variable not assigned yet
            used.append(cell.cell_contents)
    return any(isinstance(o, QObject) and not isalive(o) for o in used)


class _Delivery(QObject):
    """Carries a finished job's callback and outcome to the main thread."""

    ready = Signal(object, object)

    def __init__(self) -> None:
        super().__init__()
        self.closed = False
        self.ready.connect(self._call)

    def _call(self, callback: Callable[[Any], None], value: Any) -> None:
        # Calling a deleted widget raises, and PyQt ends the process on that.
        if not self.closed and not is_gone(callback):
            callback(value)


class Worker:
    """A single background thread whose results are handled on the main thread."""

    def __init__(self, name: str) -> None:
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix=name)
        self._delivery = _Delivery()
        self._wanted = 0.0
        self._jobs: set[Future[Any]] = set()  # queued or running
        self.busy_since: float | None = None
        """When the running job started (``time.monotonic``); None between jobs."""

    def run(
        self,
        fn: Callable[[], T],
        on_done: Callable[[T], None],
        on_error: ErrorHandler,
        *,
        background: bool = False,
    ) -> Future[T]:
        """Run ``fn`` on the worker thread; ``on_done``/``on_error`` run on the main
        thread. ``background``: nobody waits for it (see :meth:`quiet_for`)."""
        if not background:
            self._wanted = time.monotonic()

        def job() -> T:
            self.busy_since = time.monotonic()
            try:
                value = fn()
            except BaseException as exc:
                logger.exception("Background job failed")
                self._delivery.ready.emit(on_error, exc)
                raise
            finally:
                self.busy_since = None
            self._delivery.ready.emit(on_done, value)
            return value

        future = self._executor.submit(job)
        self._jobs.add(future)
        future.add_done_callback(self._jobs.discard)
        return future

    def quiet_for(self) -> float:
        """Seconds since somebody last asked for something, background jobs apart."""
        return time.monotonic() - self._wanted

    def shutdown(self, timeout: float | None = None) -> bool:
        """Stop: drop queued jobs, ignore late results, and wait for the running one,
        at most ``timeout`` seconds. False if it runs on: Python then waits for it
        when it exits."""
        self._delivery.closed = True
        self._executor.shutdown(wait=False, cancel_futures=True)
        return not wait(list(self._jobs), timeout).not_done


class EventBridge(QObject):
    """Turns core events (emitted on the IO thread) into a main-thread Qt signal."""

    event = Signal(object)

    def sink(self, event: Event) -> None:
        """The ``EventSink`` handed to the core: returns at once and never raises."""
        self.event.emit(event)


@dataclass(frozen=True, slots=True)
class Embedding:
    """A computed image embedding, ready for micro-SAM's annotator."""

    path: Path
    predictor: Any
    decoder: Any


class Embedder:
    """Computes SAM embeddings on the compute worker, loading the model once."""

    def __init__(self, worker: Worker) -> None:
        self._worker = worker
        self._model: tuple[str, Any, Any] | None = None

    def compute(
        self,
        image: np.ndarray,
        save_path: Path,
        model_type: str,
        on_done: Callable[[Embedding], None],
        on_error: ErrorHandler,
    ) -> None:
        """Compute (or load, if ``save_path`` exists) the embedding of a 2D image."""
        self._worker.run(
            lambda: self._compute(image, save_path, model_type), on_done, on_error
        )

    def _compute(
        self, image: np.ndarray, save_path: Path, model_type: str
    ) -> Embedding:
        from micro_sam import util  # heavy import, only on the compute thread

        predictor, decoder = self._load(model_type)
        # SAM2 (hvit_*) and SAM1 (vit_*) models each have their own function.
        util.get_embedding_function(model_type)(
            predictor=predictor,
            input_=image,
            save_path=str(save_path),
            ndim=2,
            verbose=False,
        )
        return Embedding(save_path, predictor, decoder)

    def _load(self, model_type: str) -> tuple[Any, Any]:
        if self._model is not None and self._model[0] == model_type:
            return self._model[1], self._model[2]
        from micro_sam import util

        # micro-SAM's own loader for both model families (private; pinned by the
        # contract test). A SAM1 model brings its decoder state; micro-SAM loads a
        # SAM2 model's decoder itself when the predictor is handed over.
        loaded: Any = util._get_sam_model(model_type, 2, None, None, None, True)
        predictor, state = loaded
        decoder = None
        if "decoder_state" in state:
            from micro_sam.v1.instance_segmentation import get_decoder

            decoder = get_decoder(
                predictor.model.image_encoder, state["decoder_state"], predictor.device
            )
        self._model = (model_type, predictor, decoder)
        return predictor, decoder
