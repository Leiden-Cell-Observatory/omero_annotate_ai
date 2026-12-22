# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""One image on the annotate screen: outlining its objects.

:class:`Outlining` is what the mouse, the tools and the models do to the objects of the
image shown. An answer never reaches another image than the one it was asked for:
:class:`~omero_annotate_ai.app.asking.Asking` drops what an earlier one asked. Which
image that is, and what becomes of the outlines, is up to
:class:`~omero_annotate_ai.app.annotate_page.AnnotatePage`.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterable, Sequence
from typing import TYPE_CHECKING, Any

import cv2
import numpy as np
from qtpy.QtCore import QTimer
from qtpy.QtGui import QKeySequence
from qtpy.QtWidgets import QMenu

from ..words import are, count
from .annotate_view import KEYS, AnnotateView
from .asking import Asking
from .canvas import Tool
from .labels import on_button
from .loop import Shown
from .model_choice import ModelChoice, ModelPanel, keep, recall, remember, remembered
from .models import DEFAULT_SAM, PARAMS, Prompt
from .objects import Objects, Proposal, one_object
from .places import WHY, Places
from .rule import RulePanel
from .second_look import Place
from .similar import Suggesting, Suggestion

if TYPE_CHECKING:
    from ..trainingset import TrainingSet
    from .window import MainWindow

HOVER_MS = 40
"""micro-SAM is asked for the outline under the mouse at most this often."""
PATIENCE_SECONDS = 30
"""After Accept has waited so long for a model, the user can go on without it."""

HOW_TO_ADD = "To add {}, open Models on the start page."
WHOLE = 0.8
"""An outline of more than this share of an object is that object, not a part of it."""
NO_SAM = f"Use the brush. {HOW_TO_ADD.format('outlines on a click')}"


class Outlining(AnnotateView):
    """The image on screen with its objects, and the tools."""

    def __init__(self, window: MainWindow, ts: TrainingSet, back: str) -> None:
        super().__init__()
        self.window_, self.ts = window, ts
        self.image: Shown | None = None
        self.objects = Objects((1, 1))
        self.selected = 0
        self.tool: Tool = "click"
        self._box: tuple[int, int, int, int] | None = None  # of the selected object
        self._made: dict[str, dict[int, tuple[str, ...]]] = {}
        """Per image and object the models that took part, as ``segmented_with`` names
        them. An object keeps them when it is changed by hand."""
        self._outline: np.ndarray | None = None  # what a click would keep
        self._waiting: list[Suggestion] = []  # suggested, and shown now
        self._proposing = self._accept_waits = False
        self._waits_since = 0.0  # when Accept first had to wait for a model
        self._asked = ""  # what kind of question Accept asked before it saves this
        self._note = ""  # about what the user did last

        self._models = [m for m in PARAMS if window.models.available(m)]
        self.choice = remembered(ts, self._models)
        self._hidden = set[str](recall(ts, "hidden", []))
        self._brush = int(recall(ts, "brush", 0))  # 0: from the size of the image
        self.rule = ts.config.methodology.criteria or ""
        self._colormaps = {name: c for _, name, c in ts.config.display.specs()}

        self._build(ts.name, back, window.toggle_theme)
        self.places = Places(self)
        self.suggest = Suggesting()
        pretrained = ts.config.ai_model.pretrained_from or ""
        self.asking = Asking(
            window,
            pretrained if pretrained.startswith("hvit_") else DEFAULT_SAM,
            lambda: self.canvas.view,
            self.suggest,
            lambda: self.objects,
        )
        self._pause = QTimer(self)
        self._pause.setSingleShot(True)
        self._pause.setInterval(HOVER_MS)
        self._pause.timeout.connect(self._ask_under_mouse)
        self._keys = {press: key for key in KEYS for press in key.press}
        self._connect()
        self._name_model()
        self.set_tool("click" if self.asking.can_click else "brush")

    def _connect(self) -> None:
        canvas, asking = self.canvas, self.asking
        canvas.hovered.connect(self._on_hovered)
        canvas.left.connect(self._on_left)
        canvas.clicked.connect(self._on_clicked)
        canvas.boxed.connect(self._on_boxed)
        canvas.discarded.connect(self._on_discarded)
        canvas.stroked.connect(self._on_stroked)
        canvas.view_changed.connect(self._on_view_changed)
        asking.changed.connect(self._refresh)
        asking.problem.connect(self.window_.problem)
        asking.paced.connect(self._on_paced)
        if self._colormaps:
            menu = QMenu(self)
            for name in self._colormaps:
                action = menu.addAction(on_button(name))
                action.setCheckable(True)
                action.setChecked(name not in self._hidden)
                action.toggled.connect(lambda on, n=name: self._show_channel(n, on))
            self.channels.setMenu(menu)
            self.channels.show()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        """The keys of the page, wherever the focus is on it."""
        press = event.text()
        if press not in ("[", "]", "?"):  # which need AltGr or Shift on some keyboards
            press = QKeySequence(event.keyCombination()).toString()
        key = self._keys.get(press)
        if key is None:
            super().keyPressEvent(event)
        elif key.repeats or not event.isAutoRepeat():
            getattr(self, key.do)(*key.given)

    def place(self) -> None:
        super().place()
        self.places.setGeometry(self.stage.rect())
        self.places.update()
        box = self._box if self.tool == "click" and not self.canvas.bare else None
        self.popup.setVisible(box is not None and self.image is not None)
        if box is not None:
            self.put_popup(box)

    def _on_view_changed(self) -> None:
        self.place()
        self.asking.go_on()  # other tiles are in view

    def fit(self) -> None:
        if self.image is not None:
            self.canvas.fit()

    def _show_image(
        self, image: Shown, objects: Objects, at: tuple[float, float] | None = None
    ) -> None:
        """Work on ``image`` from here on, beginning at pixel ``at``."""
        self.image, self.objects = image, objects
        self._note = ""
        self._brush = self._brush or max(4, round(min(objects.shape) / 40))
        self.canvas.set_brush_size(self._brush)
        self.canvas.show_image(image.pixels, self._visible_context(), self._colormaps)
        self._select(0 if at is None else objects.at(round(at[0]), round(at[1])))
        if at is not None:
            size = max(self._box[2:]) if self._box else min(objects.shape) / 8
            self.canvas.center_on(*at, size)
        self.places.changed()
        self.asking.show(image)

    def _forget_image(self) -> None:
        """Nothing that was asked for the image shown reaches the next one."""
        self.image, self.selected, self._box = None, 0, None
        self._waiting = []
        self._proposing = self._accept_waits = False
        self._waits_since = 0.0
        self._asked = ""
        self._drop_outline()
        self.asking.show(None)

    # --- words ----------------------------------------------------------------------

    def _say(self, note: str) -> None:
        """Something about what the user just did; gone with the next change."""
        self._note = note
        self._tell()

    def _tell(self) -> None:
        """The number of objects, and what goes on in this image."""
        if self.image is None:
            return
        if not (self._proposing or self.asking.owed):
            self._waits_since = 0.0
        kind, question = self._question()
        if self._asked != kind:
            self._asked = ""  # answered in another way
        owed = self.asking.owed
        if self._takes_long():
            text = f"{self._late_words()}. Accept again to go on without"
        elif self._accept_waits:
            clicks = "your click is" if owed == 1 else f"your {owed} clicks are"
            text = f"Accepted as soon as {clicks} answered"
        elif self._asked:
            text = question
        elif self._note and not self.asking.starts_again:
            text = self._note
        elif self._proposing and self.choice is not None:
            text = f"{self.choice.name} is looking for objects"
        else:
            text = self.asking.words()
        n, more = self.objects.count, len(self._waiting)
        yes = "Accept anyway" if n else "Save as empty"
        self.accept_button.setText(yes if self._asked else "Accept")
        self.count.setText(count(n, "object"))
        self.status.setText(text)
        self.status.setVisible(bool(text))
        self.keep_button.setText(f"Keep {more} more like these")
        self.keep_button.setVisible(more > 0)
        self.place()

    def _takes_long(self) -> bool:
        """Whether Accept has waited so long for a model that it need not any more."""
        waits = self._waits_since and (self._proposing or self.asking.owed)
        return bool(waits) and time.monotonic() - self._waits_since > PATIENCE_SECONDS

    def _late_words(self) -> str:
        if self._proposing and self.choice is not None:
            return f"{self.choice.name} is still looking for objects"
        clicks = "click" if self.asking.owed == 1 else "clicks"
        return f"micro-SAM has not answered your {clicks}"

    def _go_on_without(self) -> None:
        """Give up on a model, which may never answer: its process ends, so that the
        next question gets a new one."""
        by = self.choice.model if self._proposing and self.choice else "microsam"
        self._proposing = self._accept_waits = False
        self._waits_since = 0.0
        self.asking.forget_all()
        self.window_.models.stop(by)

    def _on_paced(self) -> None:
        self._drop_outline()
        self._say(
            "Outlines take a while on this computer: click to see one, click again to "
            "keep it"
            if self.asking.on_click
            else "Outlines follow the mouse again"
        )

    def _question(self) -> tuple[str, str]:
        """What Accept asks before it saves the image as it is: its kind, and the words.
        One more suggestion makes other words, not another question."""
        if n := len(self._waiting):
            what = are(n, "suggested object")
            return "suggested", f"{what} not kept. Accept again to go on without"
        if not self.objects.count:
            return "empty", "No objects here. Accept again to save the image as empty"
        return "", ""

    # --- objects --------------------------------------------------------------------

    def _changed(self) -> None:
        """The objects of this image changed: show them."""
        self._note = ""
        self._select(self.selected)
        self.places.changed()
        self.asking.go_on()

    def _select(self, object_id: int) -> None:
        self.selected = object_id if object_id in self.objects.sizes else 0
        self._box = None
        if self.selected:
            one = (self.objects.labels == self.selected).view(np.uint8)
            self._box = tuple(cv2.boundingRect(one))  # type: ignore[assignment]
        self.canvas.set_tool(self.tool, self.selected)
        objects = self.objects
        self.canvas.show_labels(objects.labels, self.selected, objects.new_id())
        self.undo_button.setEnabled(self.objects.can_undo)
        self._refresh()

    def _refresh(self) -> None:
        """Show what is suggested by now, and what goes on."""
        image = self.image
        if image is None:
            return
        suggested = self.suggest.on(image.annotation_id)
        waiting = suggested.waiting(self.objects.labels)
        if waiting != self._waiting:
            self._waiting = waiting
            self.canvas.show_waiting(self._waiting_labels())
        self.places.sift()
        self._tell()

    def set_tool(self, tool: Tool) -> None:
        """Brush and eraser work on the selected object, or on whatever they touch."""
        self.tool = tool
        self.tool_buttons[tool].setChecked(True)
        self._drop_outline()
        self.canvas.set_tool(tool, self.selected)
        self.place()

    def resize_brush(self, factor: float) -> None:
        size = round(self._brush * factor)
        if size == self._brush:
            size += 1 if factor > 1 else -1
        self._brush = min(max(size, 1), 1000)
        self.canvas.set_brush_size(self._brush)
        keep(self.ts, "brush", self._brush)
        self._say(f"Brush {self._brush} pixels")

    def delete(self) -> None:
        if self.image is not None and self.selected:
            self._remove(self.selected)

    def _remove(self, object_id: int) -> None:
        assert self.image is not None
        suggested = self.suggest.on(self.image.annotation_id)
        others = self.objects.labels != object_id
        for one in list(suggested.found):  # it does not come back as a suggestion
            if one.free(others) >= 0.5:
                suggested.refuse(one)
        self.objects.remove(object_id)
        self._changed()

    def _on_discarded(self, y: float, x: float) -> None:
        """Right click: away with whatever is there, kept or suggested."""
        if self.image is None:
            return
        at = int(y), int(x)
        if object_id := self.objects.at(*at):
            self._remove(object_id)
        elif (one := self._suggestion_at(at)) is not None:
            self.suggest.on(self.image.annotation_id).refuse(one)
            self._drop_outline()
            self._refresh()

    def undo(self) -> None:
        if self.image is not None:
            self.objects.undo()
            self._changed()

    def redo(self) -> None:
        if self.image is not None:
            self.objects.redo()
            self._changed()

    def escape(self) -> None:
        """Out of whatever is on: the brush, the selection, the suggestions."""
        if self.image is None:
            return
        if self.tool != "click":
            self.set_tool("click")
        elif self.places.now is not None or self.selected or self._outline is not None:
            self.places.stop()
            self._drop_outline()
            self._select(0)
        else:
            self.suggest.on(self.image.annotation_id).drop()
            self._refresh()

    def _on_stroked(self, before: np.ndarray, after: np.ndarray) -> None:
        if self.image is not None:
            self.objects.record_stroke(before, after)
            self._changed()

    # --- pointing -------------------------------------------------------------------

    def _on_hovered(self, y: float, x: float) -> None:
        at = self.asking.mouse = int(y), int(x)
        if self.image is None:
            return
        read = self.asking.is_read(at)
        if not read:
            self.asking.go_on()  # here first
        if self.asking.on_click:
            return
        one = None if self.objects.at(*at) else self._suggestion_at(at)
        if one is not None:
            if self._outline is None or not self._outline[at]:
                self._drop_outline()
                self._show_outline(one.whole(self.objects.shape))
        elif self.objects.at(*at) or not read:
            self._drop_outline()  # a click selects the object
        else:
            # Inside the outline shown it stays until the answer for here is in.
            if self._outline is not None and not self._outline[at]:
                self._show_outline(None)
            if not self._pause.isActive():
                self._pause.start()

    def _on_left(self) -> None:
        self.asking.mouse = None
        if not self.asking.on_click:
            self._drop_outline()

    def _ask_under_mouse(self) -> None:
        at = self.asking.mouse
        if self.image is None or at is None or self.tool != "click":
            return

        def show(mask: np.ndarray) -> None:
            # The mouse may be somewhere else by now; that is asked for next.
            at = self.asking.mouse
            if at is not None and mask[at]:
                self._show_outline(one_object(mask, at, self.objects.labels))

        self.asking.look(_point(at), show)

    def _show_outline(self, mask: np.ndarray | None) -> None:
        self._outline = mask
        self.canvas.show_outline(mask)

    def _drop_outline(self) -> None:
        self._pause.stop()
        self.asking.forget_look()
        self._show_outline(None)

    def _on_clicked(self, y: float, x: float, alt: bool) -> None:
        if self.image is None:
            return
        at = int(y), int(x)
        there, dashed = self.objects.at(*at), self._outline
        suggested = self._suggestion_at(at)
        self._note = ""
        self._drop_outline()
        if alt:
            if there:
                self._cut(there, at)
        elif there:
            self._select(there)
        elif dashed is not None and dashed[at]:
            self._keep(dashed)
        elif suggested is not None:
            self._keep(suggested.whole(self.objects.shape))
        elif not self.asking.can_click:
            self._say(NO_SAM)
        elif self.asking.on_click:
            self._select(0)

            def show(mask: np.ndarray) -> None:
                one = one_object(mask, at, self.objects.labels)
                self._show_outline(one)
                if one is None:
                    self._say_nothing_there()

            self.asking.look(_point(at), show)
        else:
            self._select(0)

            def use(mask: np.ndarray) -> None:
                if not self.objects.at(*at):  # clicked twice: the first one kept it
                    self._keep(one_object(mask, at, self.objects.labels))

            self._promise(_point(at), use)

    def _on_boxed(self, y0: float, x0: float, y1: float, x1: float) -> None:
        if self.image is None:
            return
        self._drop_outline()
        if not self.asking.can_click:
            self._say(NO_SAM)
            return
        self._select(0)
        self._promise(
            Prompt(box=(y0, x0, y1 + 1, x1 + 1)),
            lambda mask: self._keep(one_object(mask, None, self.objects.labels)),
        )

    def _cut(self, object_id: int, at: tuple[int, int]) -> None:
        if not self.asking.can_click:
            self._say(NO_SAM)
            return

        def cut(mask: np.ndarray) -> None:
            # Of two cells in one outline micro-SAM finds the one that was clicked. On
            # a single cell it finds that cell: cutting would delete it.
            whole = self.objects.labels == object_id
            if np.count_nonzero(mask & whole) > WHOLE * np.count_nonzero(whole):
                self._say("This looks like one object. The eraser takes a part off")
            else:
                self.objects.cut(object_id, mask)
                self._made_by(self.asking.made_with, [object_id])
                self._changed()

        self._promise(_point(at), cut)

    def _promise(self, prompt: Prompt, use: Callable[[np.ndarray], None]) -> None:
        def answered(mask: np.ndarray) -> None:
            use(mask)
            if self._accept_waits and not self.asking.owed:
                self._accept_waits = False
                self.accept()

        self.asking.promise(prompt, answered)

    def _made_by(self, words: str, ids: Iterable[int]) -> None:
        """A model took part in these objects of the image shown."""
        assert self.image is not None
        made = self._made.setdefault(self.image.annotation_id, {})
        for i in ids:
            made[i] = (*made.get(i, ()), words)

    def _keep(self, mask: np.ndarray | None) -> None:
        """Keep an outline of micro-SAM."""
        if mask is None:
            self._say_nothing_there()
        else:
            self._made_by(self.asking.made_with, [self.objects.add(mask)])
            self.selected = 0
            self._changed()

    def _say_nothing_there(self) -> None:
        self._say(
            "micro-SAM finds no object there. Drag a box around it, or use the brush"
        )

    # --- suggestions, and the second look -------------------------------------------

    def _suggestion_at(self, at: tuple[int, int]) -> Suggestion | None:
        assert self.image is not None
        one = self.suggest.on(self.image.annotation_id).at(*at)
        return one if one in self._waiting else None

    def _waiting_labels(self) -> np.ndarray:
        labels = np.zeros(self.objects.shape, np.uint32)
        for number, one in enumerate(self._waiting, start=1):
            labels[one.box][one.mask] = number
        return labels

    def keep_suggested(self) -> None:
        """Keep every object that is suggested; one undo takes them back."""
        if self.image is not None and self._waiting:
            self._add_proposal(Proposal(self._waiting_labels()), self.asking.made_with)

    def _add_proposal(self, proposal: Proposal, words: str) -> int:
        """Add objects of a model; how many there were."""
        before = set(self.objects.sizes)
        n = self.objects.add_proposal(proposal)
        self._made_by(words, set(self.objects.sizes) - before)
        self._drop_outline()
        self._changed()
        return n

    def not_suggested(self, places: Sequence[Place]) -> list[Place]:
        """Without the places of a missing object that is suggested, or may still be."""
        missing = [p for p in places if p.kind == "missing"]
        if self.image is None or not missing:
            return list(places)
        key, asking = self.image.annotation_id, self.asking
        if asking.goes_on and self.suggest.expects(key, self.objects.count):
            return [p for p in places if p.kind != "missing"]
        spots = np.array([(p.y, p.x, p.size) for p in missing])
        covered = self.suggest.on(key).covers(spots)
        left_out = {id(p) for p, on in zip(missing, covered, strict=True) if on}
        return [p for p in places if id(p) not in left_out]

    def next_place(self) -> None:
        self.places.next()

    def leave_place(self) -> None:
        self.places.leave_it()

    def show_place(self, place: Place) -> None:
        self._select(place.object_id)
        self.canvas.center_on(place.y, place.x, place.size)

    def tell_places(self) -> None:
        n, now = len(self.places.found), self.places.now
        if n > max(self.objects.count, 3):  # just begun: a number would only nag
            self.to_look_at.setText("More like these are not outlined")
        else:
            self.to_look_at.setText(f"{count(n, 'place')} to look at")
        self.to_look_at.setVisible(n > 0)
        self.why.setVisible(now is not None)
        if now is not None:
            self.why_text.setText(WHY[now.kind])
            self.rule_text.setText(f"What counts: {self.rule}")
            self.rule_text.setVisible(bool(self.rule) and now.kind == "missing")
        self.place()

    def open_rule(self) -> None:
        panel = RulePanel(self.rule, self)
        panel.changed.connect(self._change_rule)
        self.open_in_corner(panel)
        self.panel = panel

    def _change_rule(self, text: str) -> None:
        self.rule = text
        self.tell_places()

        def save() -> None:
            methodology = self.ts.config.methodology.model_dump()
            self.ts.describe(methodology={**methodology, "criteria": text})

        self.window_.run_io(save, lambda _: None, "save what counts as an object")

    # --- objects from a whole-image model -------------------------------------------

    def _name_model(self) -> None:
        for button in (self.find, self.find_more):
            button.setVisible(self.choice is not None)
        if self.choice is not None:
            self.find.setText(self.choice.name)

    def choose_model(self) -> None:
        if self.choice is not None:
            panel = ModelPanel(self.choice, self._models, self)
            panel.changed.connect(self._choose_model)
            self.open_above(panel)
            self.panel = panel

    def _choose_model(self, choice: ModelChoice) -> None:
        self.choice = choice
        remember(self.ts, choice)
        self._name_model()
        self.place()

    def propose(self) -> None:
        """Add the chosen model's objects where there are none."""
        image, choice, models = self.image, self.choice, self.window_.models
        if image is None or self._proposing:
            return
        if choice is None:
            add = HOW_TO_ADD.format("a model that finds objects by itself")
            self._say(add)
            return
        self._proposing = True
        self._say("")

        def find() -> tuple[Proposal, str]:
            labels = models.propose(choice.model, image.pixels, choice.params)
            return Proposal(labels), models.made_with(choice.model, choice.all_params)

        def done(found: tuple[Proposal, str]) -> None:
            self._proposing = False
            if not self._add_proposal(*found):
                self._say(f"{choice.name} found nothing that is not outlined already")

        def failed() -> None:
            self._proposing = False

        self.asking.run(find, done, failed, "find objects")

    # --- channels -------------------------------------------------------------------

    def _show_channel(self, name: str, on: bool) -> None:
        (self._hidden.discard if on else self._hidden.add)(name)
        keep(self.ts, "hidden", sorted(self._hidden))
        if self.image is not None:
            context = self._visible_context()
            self.canvas.show_image(self.image.pixels, context, self._colormaps)

    def _visible_context(self) -> dict[str, np.ndarray]:
        assert self.image is not None
        context = self.image.context.items()
        return {name: pixels for name, pixels in context if name not in self._hidden}


def _point(at: tuple[int, int]) -> Prompt:
    return Prompt(points=((float(at[0]), float(at[1]), True),))
