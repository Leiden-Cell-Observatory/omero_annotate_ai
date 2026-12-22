# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The annotate screen: one image at a time, its objects, and the tools to outline them.

The image comes from :class:`~omero_annotate_ai.app.loop.AnnotateLoop`, is shown by
:class:`~omero_annotate_ai.app.canvas.Canvas`, and what the user keeps is held by
:class:`~omero_annotate_ai.app.objects.Objects`. It shows at once and the brush works
from then on; :class:`~omero_annotate_ai.app.asking.Asking` decides what micro-SAM does,
so that outlines come where the user looks first.

Nothing the user does waits for a model. A click is a promise: it is answered when it
can be, and Accept waits for it. An answer never reaches another image than the one it
was asked for.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING

import numpy as np
from qtpy.QtWidgets import QMessageBox

from ..history import BY_HAND, Event
from ..omero.omero_utils import full_names
from ..words import are
from . import theme
from .history_panel import HistoryPanel
from .loop import LOGIN_ENDED, AnnotateLoop, Shown
from .objects import Objects
from .outlining import NO_SAM, Outlining

if TYPE_CHECKING:
    from ..trainingset import TrainingSet
    from .window import MainWindow

BURST_SECONDS = 0.4
"""Accept pressed again sooner than this does not answer what it asked: who presses N ten
times quickly has not read it."""


class AnnotatePage(Outlining):
    """Outline the images of ``ts`` one by one, or check saved ones (``review``). See
    :meth:`MainWindow.annotate`."""

    def __init__(
        self,
        window: MainWindow,
        ts: TrainingSet,
        *,
        review: bool = False,
        ids: Sequence[str] | None = None,
        at: Mapping[str, tuple[float, float]] | None = None,
        back: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(window, ts, "Sets" if back is None else "Back")
        self.review = review
        self._ids = None if ids is None else set(ids)
        self._at = dict(at or {})
        self._back = back
        self._closed = False
        self._worked = False  # an image was shown: what fails now is no failed start
        self._work: dict[str, Objects] = {}  # not accepted yet, by annotation ID
        self._accepted: set[str] = set()
        self._done: set[str] = set()  # by anyone
        self._total = 0
        self._last_accept = 0.0
        self._server = window.server  # as whom the set was opened
        self._step: Callable[[], None] = self.leave
        self.leave_out_action.setEnabled(not review)
        self.theme_changed()

        self.loop = AnnotateLoop(ts, window.io, review=review, ids=ids)
        self.loop.shown.connect(self._on_shown)
        self.loop.waiting.connect(self._on_waiting)
        self.loop.problem.connect(window.say)  # also after this page is gone
        self.loop.problem.connect(self._on_problem)
        self.loop.finished.connect(self._on_finished)
        self.loop.prepared.connect(self._on_prepared)
        self.loop.unsaved.connect(lambda _: self._show_progress())
        self._no_image("Getting the first image.")
        self._count(self._show_progress)
        self.loop.start()

    # --- the image ------------------------------------------------------------------

    def _on_shown(self, image: Shown) -> None:
        self._leave_image()
        key = image.annotation_id
        new = image.labels is None and key not in self._work
        objects = self._work.get(key) or Objects(image.pixels.shape[:2], image.labels)
        self.cover.hide()
        for part in (self.told, self.tools):
            part.show()
        self._enable(True)
        self.name.setText(", ".join(filter(None, (image.well, image.condition))))
        self.name.setVisible(bool(self.name.text()))  # no plate, no gap
        self.file.setText(image.name)
        self.asking.next_up = self.loop.next_up()
        if key not in self._made and image.made_with:
            self._made[key] = dict.fromkeys(objects.sizes, (image.made_with,))
        self._show_image(image, objects, self._at.get(key))
        if not self._worked and not self.asking.can_click:
            self._say(NO_SAM)
        self._worked = True
        if self.choice is not None and self.choice.every and new:
            self.propose()

    def _on_prepared(self) -> None:
        self.asking.next_up = self.loop.next_up()
        self.asking.go_on()

    def _leave_image(self) -> None:
        """Another image comes, or none: keep what was drawn and not accepted, and let
        nothing that was asked for this image reach the next one."""
        image = self.image
        if image is not None:
            key = image.annotation_id
            if key in self._accepted:
                self._work.pop(key, None)
                made, left = self._made.get(key, {}), self.objects.sizes
                self._made[key] = {i: made[i] for i in made if i in left}
                self.suggest.forget(key)
            elif self.objects.can_undo or self.objects.can_redo:
                self._work[key] = self.objects
            saved = image.labels is not None and not self._unsaved_changes()
            kept = key in self._accepted or saved
            self.places.leave(image, self.objects.labels, keep=kept)
        self._forget_image()

    def _on_waiting(self, why: str) -> None:
        if self._closed:
            return
        self._leave_image()
        self._no_image(why)
        if why == LOGIN_ENDED:
            self._offer(why, "Log in", self._log_in)

    def _log_in(self) -> None:
        user, _, host = self._server.partition(" @ ")
        self.window_.log_in(None, host, user)

    def connection_changed(self) -> None:
        if self.window_.server == self._server:
            self.loop.use(self.window_.conn)
        else:
            self.window_.say(
                f"These outlines belong to {self._server}. Log in as that user to go on.",
                action=("Log in", self._log_in),
            )

    def _on_problem(self, text: str, details: str) -> None:
        if self._closed:
            return
        self._show_progress()
        if self.loop.login_ended:
            self.window_.say(text, details, ("Log in", self._log_in))
        if self._worked:
            return  # else: not even the first image
        if self.loop.login_ended:
            self._offer(LOGIN_ENDED, "Log in", self._log_in)
        elif self.ts.config.sampling.volumetric:
            self._offer(text, "Back" if self._back else "Sets", self.leave)
        else:
            self._offer(text, "Try again", self.loop.start)

    def _on_finished(self) -> None:
        if self._closed:
            return
        self._leave_image()
        if self._back is not None and not self.loop.n_unsaved:
            self._back()
            return
        self._no_image("No open images left.")
        self._count(self._tell_finished)

    def _tell_finished(self) -> None:
        self._show_progress()
        left = self._total - len(self._done)
        if self.review:
            text = "No more images to check."
        elif left > 0:
            text = (
                f"No open images left for you. {are(left, 'image')} not outlined: skipped, or "
                "taken by a colleague."
            )
        else:
            text = "All images are outlined."
        if self.loop.n_unsaved:
            text += (
                f"\n{are(self.loop.n_unsaved, 'image')} not saved in the set yet; this is "
                "tried again by itself."
            )
        if self.image is None:  # or the user went back meanwhile
            if self._back is not None:
                self._offer(text, "Back", self.leave)
            else:
                self._offer(text, "Overview", self.open_overview)

    def _offer(self, text: str, name: str, step: Callable[[], None]) -> None:
        """Say why there is no image, with a button for what to do about it."""
        self.cover_text.setText(text)
        self.light_cover(True)
        self._step = step
        self.step_button.setText(name)
        self.step_button.show()
        self.step_button.setFocus()
        self.accept_button.hide()  # one filled button per screen

    def take_step(self) -> None:
        self._step()

    def _no_image(self, why: str) -> None:
        self.cover_text.setText(why)
        self.light_cover(False)
        self.step_button.hide()
        self.cover.show()
        self.cover.raise_()
        for part in (self.told, self.tools, self.popup, self.why):
            part.hide()
        self.name.setText("")
        self.file.setText("")
        self._enable(False)

    def _enable(self, on: bool) -> None:
        for button in (self.skip_button, self.more, self.accept_button):
            button.setEnabled(on)
            button.show()

    def _count(self, then: Callable[[], None]) -> None:
        """How many images there are and which are done, read on the IO worker."""
        ts, ids, review = self.ts, self._ids, self.review

        def read() -> tuple[int, set[str]]:
            rows = [r for r in ts.units() if ids is None or r.annotation_id in ids]
            if review:  # each time from the start: a set can be checked twice
                return sum(r.processed and not r.excluded for r in rows), set()
            return len(rows), {r.annotation_id for r in rows if r.processed}

        def counted(found: tuple[int, set[str]]) -> None:
            if not self._closed:
                self._total = found[0]
                self._done |= found[1]
                then()

        self.window_.run_io(read, counted, "count the images")

    def _show_progress(self) -> None:
        """'9 of 20 outlined': saved by anyone, or accepted here a moment ago."""
        if self._closed or not self._total:
            return
        verb = "checked" if self.review else "outlined"
        text = f"{len(self._done):,} of {self._total:,} {verb}"
        if self.loop.saving_fails:
            done = "saved" if self.ts.is_local else "uploaded"
            text += f", {self.loop.n_unsaved} not {done} yet but safe on this computer"
        elif self.loop.n_unsaved:
            text += f", saving {self.loop.n_unsaved}"
        self.progress.setText(text)

    # --- on to the next image -------------------------------------------------------

    def accept(self) -> None:
        """Save the outlines and go on; asks once when that may not be meant."""
        if self.image is None:
            return
        now = time.monotonic()
        burst = now - self._last_accept < BURST_SECONDS
        self._last_accept = now
        if self._takes_long() and not burst:
            self._go_on_without()
        elif self._proposing and self.choice is not None:
            self._waits_since = self._waits_since or now
            self._say(
                f"{self.choice.name} is still looking for objects. Accept when it is done"
            )
            return
        elif self.asking.owed:  # a clicked object must not be forgotten
            self._waits_since = self._waits_since or now
            self._accept_waits = True
            self._tell()
            return
        question, _ = self._question()
        if question and (self._asked != question or burst):
            self._asked = question
            self._tell()
            return
        self._save()

    def _save(self) -> None:
        image, objects = self.image, self.objects
        assert image is not None
        # Not copied: nobody draws on these objects after they are accepted.
        key, labels = image.annotation_id, objects.labels
        made = self._made.get(key, {})
        texts = [text for i in made if i in objects.sizes for text in made[i]]
        models = dict.fromkeys(t for text in texts for t in text.split("; "))
        self._accepted.add(key)
        self._done.add(key)
        self.loop.accept(labels, "; ".join(models) or None)
        if self.image is image:  # it could not be saved, which was said
            self._accepted.discard(key)
            self._done.discard(key)
        else:
            self.window_.compute.run(
                lambda: self.suggest.learn(image.pixels, labels),
                lambda _: None,
                lambda _: None,
            )
        self._show_progress()

    def skip(self) -> None:
        if self.image is not None:
            self.loop.skip(self._draft())

    def leave_out(self) -> None:
        image = self.image
        if image is None:
            return
        self.loop.exclude()
        if self.image is not image:
            self._accepted.discard(image.annotation_id)
            self._done.add(image.annotation_id)
            self._show_progress()
            self.window_.say(
                f"{image.name} is left out. Previous and Accept bring it back."
            )

    def previous(self) -> None:
        self.loop.previous(self._draft())

    def _draft(self) -> np.ndarray | None:
        """What was drawn and not accepted: with it the image stays reserved, also
        when it is skipped."""
        return self.objects.labels if self._unsaved_changes() else None

    # --- what the image was before ----------------------------------------------------

    def open_history(self) -> None:
        image, ts = self.image, self.ts
        if image is None:
            return

        def read() -> tuple[Sequence[Event], Sequence[Event], dict[str, str]]:
            history, names = ts.history, dict[str, str]()
            events = history.of(image.annotation_id)
            unsaved = history.unsaved(image.annotation_id)
            if not ts.is_local:
                with contextlib.suppress(Exception):  # else as they log in
                    names = full_names(ts.conn, {e.who for e in (*events, *unsaved)})
            return events, unsaved, names

        def show(
            found: tuple[Sequence[Event], Sequence[Event], dict[str, str]],
        ) -> None:
            if self.image is image:
                panel = HistoryPanel(*found, self)
                panel.chosen.connect(self._go_back_to)
                self.open_in_corner(panel)
                self.panel = panel

        self.window_.run_io(read, show, "read the history of this image")

    def _go_back_to(self, event: Event) -> None:
        """Put the outlines of ``event`` on screen, as a change like any other."""
        image, history = self.image, self.ts.history
        if image is None:
            return

        def show(labels: np.ndarray | None) -> None:
            if self.image is not image:
                return
            if labels is None or labels.shape != self.objects.shape:
                self._say("Those outlines were not kept")
                return
            self.objects.record_stroke(self.objects.labels, labels)
            if event.made_with not in ("", BY_HAND):
                self._made_by(event.made_with, self.objects.sizes)
            self._changed()
            self._say("Accept saves these earlier outlines, Undo takes them away")

        self.window_.run_io(
            lambda: history.mask(image.annotation_id, event.mask),
            show,
            "read the earlier outlines",
        )

    # --- leaving --------------------------------------------------------------------

    def leave(self) -> None:
        self._leave_to(self._back or self.window_.go_home)

    def open_overview(self) -> None:
        self._leave_to(lambda: self.window_.overview(self.ts))

    def _leave_to(self, go: Callable[[], None]) -> None:
        """Leave the page; outlines that are not accepted are not dropped silently."""
        if self._unsaved_changes():
            box = QMessageBox(self)
            box.setText("The outlines of this image are not accepted yet.")
            accept = box.addButton("Accept them", QMessageBox.ButtonRole.AcceptRole)
            box.addButton("Leave without them", QMessageBox.ButtonRole.DestructiveRole)
            stay = box.addButton("Stay", QMessageBox.ButtonRole.RejectRole)
            box.setDefaultButton(accept)
            box.exec()
            if box.clickedButton() is stay:
                return
            if box.clickedButton() is accept:
                image = self.image
                self._save()
                if self._closed or (image is not None and self.image is image):
                    return
        go()

    def _unsaved_changes(self) -> bool:
        image = self.image
        if image is None or not self.objects.can_undo:
            return False
        return self.objects.count > 0 or image.labels is not None

    def busy_reason(self) -> str:
        """For the window, before it closes."""
        if self._unsaved_changes():
            return "The outlines of this image are not accepted yet."
        unsaved = self.loop.n_unsaved
        if unsaved:
            return (
                f"{are(unsaved, 'image')} not saved in the set yet. Closing tries once more; "
                "what cannot be saved stays safe on this computer."
            )
        return ""

    def close_page(self) -> None:
        if self._closed:
            return
        self._leave_image()
        self._closed = True
        self.asking.close()
        self.loop.close()
        self.places.close_places()
        self.canvas.close()

    def theme_changed(self) -> None:
        self.theme.setText("Light" if theme.chosen() == "dark" else "Dark")
