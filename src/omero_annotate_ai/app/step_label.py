# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 2, Label: the images of the training set one by one, or the one clicked on.

The labels are drawn in napari, with napari's tools. This step adds what napari does not
have: micro-SAM labels the object that is clicked on or has a box drawn around it, and a
model labels a whole image, or several do to be compared (:mod:`.compare`). All of them
change napari's Labels layer, so ``Ctrl+Z`` undoes them as it undoes the brush. What
becomes of the labels after *Save and next* is up to
:class:`~omero_annotate_ai.app.loop.AnnotateLoop`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtWidgets import (
    QButtonGroup,
    QFormLayout,
    QHBoxLayout,
    QMessageBox,
)

from ..words import are, count
from . import parts, viewer
from .asking import Asking
from .compare import Compare
from .image_list import ImageList, blind_names
from .labels import plain, wrapped
from .loop import LOGIN_ENDED, AnnotateLoop, Shown
from .model_choice import (
    WORDS,
    ModelChoice,
    ModelPanel,
    keep,
    recall,
    remember,
    remembered,
)
from .models import DEFAULT_SAM, PARAMS, Prompt
from .models_dialog import show_models
from .step import Step
from .tiles import CORE, HALO
from .trained import Trained, fetch, trained

if TYPE_CHECKING:
    from .panel import Panel

STILL = 4
"""A press that moves less than this many screen pixels is a click, else it moves the
image."""
CLICK, BOX, LASSO, LINE, DRAW = "click", "box", "lasso", "line", "draw"
"""The tools: micro-SAM at a click, in a box, in what is drawn around an object or under
a line across it; and napari's own. micro-SAM takes what is drawn around an object for
its shape: drawn 8 pixels from a disc of 80 it outlines the disc, drawn 25 away it
outlines half of what was drawn, where a box that large still gives the disc."""
HOW = {
    CLICK: "Click on one and micro-SAM labels it.",
    BOX: "Draw a box around one and micro-SAM labels it.",
    LASSO: "Draw closely around one and micro-SAM follows its edge.",
    LINE: "Draw a line across one and micro-SAM labels it.",
}
SAM = {
    **{name: WORDS[name] for name in PARAMS["microsam"]["variant"]},
    "hvit_t": "Everyday pictures, smallest (fast)",
    "hvit_s": "Everyday pictures, small",
    "hvit_b": "Everyday pictures, larger",
    "hvit_l": "Everyday pictures, largest (slow)",
}
"""The models micro-SAM has for one object: its own for microscopy and for electron
microscopy, and SAM 2 as it came, which never saw a microscope."""
LINE_POINTS = 16
"""A line across an object is at most this many points to micro-SAM."""
SAVE, REMOVE = "Enter", "Delete"
"""Keys of this step, in napari's viewer; all others are napari's own."""


def points_along(
    line: Sequence[Sequence[float]], shape: tuple[int, int]
) -> list[tuple[float, float]]:
    """Points on a line that was drawn, spread evenly as micro-SAM does it: one per 32
    of the 1024 pixels at which it sees an image or a part of one, both ends included.
    The middle one comes first: by the first point the part is chosen."""
    places = np.asarray(line, float)
    steps = np.hypot(*np.diff(places, axis=0).T)
    places = places[np.concatenate([[True], steps > 0])]
    far = np.concatenate([[0.0], np.cumsum(steps[steps > 0])])
    seen = min(max(shape), CORE + 2 * HALO)
    n = min(max(2, math.ceil(far[-1] / (seen / 32)) + 1), LINE_POINTS)
    at = np.linspace(0, far[-1], n)
    ys, xs = (np.interp(at, far, places[:, i]) for i in (0, 1))
    points = list(zip(ys.tolist(), xs.tolist(), strict=True))
    return [points[n // 2], *points[: n // 2], *points[n // 2 + 1 :]]


class LabelStep(Step):
    """Label the images of ``ts`` (default: the training set that is open), or only
    those in ``ids``; ``review``: these have labels already."""

    def __init__(
        self,
        panel: Panel,
        *,
        ts: Any = None,
        ids: Sequence[str] | None = None,
        review: bool = False,
        back: str = "",
    ) -> None:
        super().__init__(panel)
        self.ts = panel.ts if ts is None else ts
        self._ids, self._review, self._back = ids, review, back
        self._finding = ""  # the model that looks for objects
        self._warned = ""  # what Save asked about, before it does it anyway
        self._start = np.zeros((1, 1), np.uint32)  # the labels as they were shown
        self._one = bool(back) and ids is not None and len(ids) == 1
        self._picked = False  # the user clicked on the label that is selected
        self.tool = DRAW
        self._shown: dict[int, Prompt] = {}  # per label, what micro-SAM was shown of it
        self.compare: Compare | None = None
        self._trained: dict[str, Trained] = {}  # by the path of the file
        self._last = ""  # the image saved last
        self._told = ""  # what the note says about micro-SAM
        self._made: dict[
            str, dict[int, str]
        ] = {}  # per image and label, by which model
        self._saved: set[str] = set()  # a moment ago; the table follows
        self._excluded: set[str] = set()
        self._server = panel.server  # as whom the set was opened
        self.image: Shown | None = None
        self.loop: AnnotateLoop | None = None
        """None for a set that may only be looked at."""

        models = [m for m in PARAMS if panel.models.available(m)]
        self.choice = remembered(self.ts, models)
        pretrained = self.ts.config.ai_model.pretrained_from or ""
        usual = pretrained if pretrained.startswith("hvit_") else DEFAULT_SAM
        sam = self.panel.models.available("microsam")
        self._sam = str(recall(self.ts, "sam", usual)) if sam else usual
        # One of this training set may have to be downloaded: see _show_trained.
        first = usual if Path(self._sam).is_absolute() else self._sam
        self.asking = Asking(panel, first, self.viewer.view)
        self.asking.changed.connect(self._tell)
        self.asking.problem.connect(panel.problem)
        self._build(models)
        self.viewer.napari.mouse_drag_callbacks.append(self._on_press)

    def _build(self, models: list[str]) -> None:
        self.hint = parts.Hint()
        self.click = parts.tool("Click", "select", lambda: self.use_tool(CLICK))
        self.click.setToolTip("Click on an object, and micro-SAM labels it")
        self.box = parts.tool("Box", "rectangle", lambda: self.use_tool(BOX))
        self.box.setToolTip("Draw a box around an object, and micro-SAM labels it")
        self.lasso = parts.tool("Lasso", "polygon_lasso", lambda: self.use_tool(LASSO))
        self.lasso.setToolTip(
            "Draw closely around an object, and micro-SAM follows its edge: for an "
            "object with neighbours that a box would hold too"
        )
        self.line = parts.tool("Line", "path", lambda: self.use_tool(LINE))
        self.line.setToolTip("Draw a line across an object, and micro-SAM labels it")
        self.draw = parts.tool("Draw", "paint", lambda: self.use_tool(DRAW))
        self.draw.setToolTip("napari's brush, eraser and polygon")
        self.tools = QButtonGroup(self)
        self.install = parts.button("Add micro-SAM", self._add_model)
        self.install.setToolTip("Then you can label an object with one click")
        tools = QHBoxLayout()
        tools.setSpacing(4)
        self._sam_tools = (self.click, self.box, self.lasso, self.line)
        for button in (*self._sam_tools, self.draw):
            self.tools.addButton(button)
            tools.addWidget(button, 1)
        tools.addWidget(self.install, 1)
        self.find = parts.button("Label all objects", self.find_objects, "shuffle")
        self.find.setToolTip("Labels the objects that have no label yet")
        self.compare_button = parts.button("Compare models", self.open_compare)
        self.compare_button.setToolTip("Try several models on this image")
        whole = QHBoxLayout()
        whole.addWidget(self.find, 1)
        whole.addWidget(self.compare_button, 1)
        self.model_panel: ModelPanel | None = None
        self.sam = parts.choice()
        self.sam.setAccessibleName("Model for one object")
        self.list = ImageList()
        self.list.chosen.connect(self.open_image)
        self.note = wrapped()
        self.next_step = parts.button("", lambda: self._step_on())
        self._step_on: Callable[[], Any] = lambda: None
        parts.fill(self.next_step, True)
        self.next_step.hide()
        self.previous = parts.button("Previous", self.go_back, "left_arrow")
        self.skip = parts.button("Skip", self.skip_image, "right_arrow")
        self.exclude = parts.button("Exclude", self.exclude_image, "visibility_off")
        self.exclude.setToolTip("Leave this image out: nothing in it can be labelled")
        one = self._one
        self.save_button = parts.button(
            "Save and go back" if one else "Save and next", self.save, "check"
        )
        self.save_button.setToolTip(SAVE)
        parts.fill(self.save_button, True)
        self._moves = (self.previous, self.skip, self.exclude)
        buttons = QHBoxLayout()
        for button in self._moves:
            buttons.addWidget(button)
            button.setVisible(not one)
        column = self.column
        column.addWidget(self.hint)
        column.addLayout(tools)
        if self.choice is not None:
            self.model_panel = ModelPanel(self.choice, models, self)
            self.model_panel.gear.clicked.connect(self._make_room)
            column.addWidget(self.model_panel)
            column.addLayout(whole)
            if self.asking.can_click:
                for name, words in SAM.items():
                    if name in ("hvit_s_em_mito", "hvit_t"):  # another kind of image
                        self.sam.insertSeparator(self.sam.count())
                    self.sam.addItem(words, name)
                self.sam.setCurrentIndex(max(self.sam.findData(self.asking.model), 0))
                self.sam.activated.connect(lambda _: self._choose_sam())
                form = QFormLayout()
                form.addRow("For one object", self.sam)
                self.model_panel.settings.addLayout(form)
        self.progress = plain(role="muted")
        column.addWidget(self.list, 100)
        column.addStretch(1)
        self.list.setVisible(not one)
        column.addWidget(self.progress)
        column.addWidget(self.note)
        column.addWidget(self.next_step)
        column.addLayout(buttons)
        column.addWidget(self.save_button)
        for button in self._sam_tools:
            button.setVisible(self.asking.can_click)
        self.install.setVisible(not self.asking.can_click and not self._back)
        for button in (self.find, self.compare_button):
            button.setVisible(self.choice is not None)
        self._enable(False)

    # --- going through the images ----------------------------------------------------

    def refresh(self) -> None:
        # Not before: the step that was open gives the keys back when it closes.
        for key, do in ((SAVE, self.save), (REMOVE, self.remove_selected)):
            self.viewer.napari.bind_key(key, lambda _, do=do: do(), overwrite=True)
        self._show_list()
        if self.ts.read_only:
            self.hint.setText(
                "You can look at these labels, but not change them. Click on an image."
            )
            self.hint.set_keys(())
            for widget in (*self._tools(), self.install):
                widget.hide()
            for widget in (*self._moves, self.save_button):
                widget.hide()
            return
        self._go_through(self._ids, self._review)
        if self.model_panel is not None:
            self.panel.run_io(
                lambda: trained(self.ts),
                self._show_trained,
                "read the models of this training set",
            )

    def _tools(self) -> list[Any]:
        """What only makes sense with an image that can be labelled."""
        tools = [*self._sam_tools, self.draw, self.find, self.compare_button]
        return [*tools, self.model_panel] if self.model_panel is not None else tools

    def _show_trained(self, models: Sequence[Trained]) -> None:
        if self.closed or self.model_panel is None:
            return
        usable = [m for m in models if self.panel.models.available(m.family)]
        self._trained = {str(m.path): m for m in usable}
        self.model_panel.add_trained(usable)
        for model in usable:
            if model.family == "microsam" and self.asking.can_click:
                self.sam.addItem(model.info.name, str(model.path))
        if self._sam in self._trained:
            self.sam.setCurrentIndex(self.sam.findData(self._sam))
            self._choose_sam()

    def _choose_sam(self) -> None:
        """Another micro-SAM for clicks and boxes, downloaded first if it has to be."""
        self._sam = model = str(self.sam.currentData())
        keep(self.ts, "sam", model)

        def there(_: Any) -> None:
            if not self.closed and self._sam == model:
                self.asking.use(model)

        self.panel.run_io(
            lambda: fetch(self.ts, model, lambda *_: None), there, "get the model"
        )

    def _go_through(self, ids: Sequence[str] | None, review: bool) -> None:
        """Begin with the open images, or with chosen ones; ends what went on."""
        self._end_loop()
        self.loop = loop = AnnotateLoop(self.ts, self.panel.io, review=review, ids=ids)
        loop.problem.connect(self.panel.say)  # also after this step is gone
        loop.problem.connect(self._on_problem)
        loop.unsaved.connect(lambda _: self._show_progress())
        loop.shown.connect(self._on_shown)
        loop.waiting.connect(self._on_waiting)
        loop.finished.connect(self._on_finished)
        loop.prepared.connect(self._on_prepared)
        self.reviewing = review
        self._on_waiting("Getting the first image.")
        loop.start()

    def _end_loop(self) -> None:
        loop, self.loop = self.loop, None
        if loop is not None:
            for signal, slot in (
                (loop.problem, self._on_problem),
                (loop.shown, self._on_shown),
                (loop.waiting, self._on_waiting),
                (loop.finished, self._on_finished),
                (loop.prepared, self._on_prepared),
            ):
                signal.disconnect(slot)
            loop.close()

    def open_image(self, annotation_id: str) -> None:
        """The image clicked on in the list."""
        if self.loop is None:
            self.look_at(
                self.ts,
                next(r for r in self.ts.rows if r.annotation_id == annotation_id),
            )
        elif self.image is not None and self.image.annotation_id == annotation_id:
            return
        elif not self.may_leave():
            self._mark()
        elif not self.loop.go_to(annotation_id):  # it needs a session of its own
            row = next(r for r in self.ts.rows if r.annotation_id == annotation_id)
            if row.processed or annotation_id in self._saved:
                self._go_through([annotation_id], True)
            else:
                self._go_through(None if self._review else self._ids, False)
                self.loop.go_to(annotation_id)

    def _on_shown(self, image: Shown) -> None:
        self.image = image
        config = self.ts.config
        self.viewer.show(
            image.pixels,
            image.labels,
            channel=(viewer.IMAGE, config.display.label_colormap),
            context=image.context,
            colormaps={name: colour for _, name, colour in config.display.specs()},
            editable=True,
        )
        layer = self.viewer.labels
        assert layer is not None
        self._start = np.array(layer.data)
        layer.selected_label = int(self._start.max()) + 1
        layer.events.mode.connect(self._on_mode)
        self._warned, self._picked = "", False
        self._finding = ""  # a model that still works does it for the image before
        self._shown.clear()
        if self.compare is not None:
            self.compare.new_image()
        key = image.annotation_id
        if key not in self._made and image.made_with:
            numbers = np.unique(self._start[self._start > 0]).tolist()
            self._made[key] = dict.fromkeys(numbers, image.made_with)
        self._enable(True)
        self.next_step.hide()
        self.save_button.show()
        self.note.setText("")
        if layer.mode != "pan_zoom":
            self.use_tool(DRAW)
        elif self.tool == DRAW:
            self.use_tool(CLICK if self.asking.can_click else DRAW)
        else:
            self.use_tool(self.tool)
        assert self.loop is not None
        self.asking.next_up = self.loop.next_up()
        self.asking.show(image)
        self._mark()
        self._show_hint()
        self._show_progress()

    def _mark(self) -> None:
        self.list.mark(self.image.annotation_id if self.image is not None else "")

    def _on_prepared(self) -> None:
        if self.loop is not None:
            self.asking.next_up = self.loop.next_up()
            self.asking.go_on()

    def _on_waiting(self, why: str) -> None:
        self._no_image(why)
        if why == LOGIN_ENDED:
            self._offer(why, "Log in", self._log_in)

    def _no_image(self, why: str) -> None:
        self.image = None
        self._finding = ""
        self.asking.show(None)
        self.viewer.clear()
        self._enable(False)
        if self.compare is not None:
            self.compare.new_image()
        self.note.setText(why)

    def _offer(self, text: str, name: str, do: Callable[[], Any]) -> None:
        """Say why there is no image, with a button for what to do about it."""
        self.note.setText(text)
        self._step_on = do
        self.next_step.setText(name)
        self.next_step.show()
        self.save_button.hide()  # one main button

    def _enable(self, on: bool) -> None:
        for button in (*self._tools(), *self._moves[1:], self.save_button):
            button.setEnabled(on)
        self.exclude.setEnabled(on and not self.reviewing)

    def _on_problem(self, _text: str, _details: str) -> None:
        self._show_progress()
        if self.loop is None or self.image is not None:
            return
        if self.loop.login_ended:
            self._offer(LOGIN_ENDED, "Log in", self._log_in)
        elif self.ts.config.sampling.volumetric:
            self._no_image("3D images cannot be labelled in this app yet.")
        elif not self._saved:  # not even the first image
            self._offer("The image did not open.", "Try again", self.loop.start)

    def _on_finished(self) -> None:
        self._no_image("")
        if self._back:
            self.panel.go_to(self._back, self._last)
        elif self.reviewing:
            self._go_through(None, False)  # on with the images that are not done
        else:
            left = sum(
                not r.processed and r.annotation_id not in self._saved
                for r in self.ts.units()
            )
            text = (
                f"{are(left, 'image')} left: skipped, or a colleague is working on it."
                if left
                else "All images are labelled."
            )
            self._offer(text, "Go on: train a model", lambda: self.panel.go_to("train"))

    def _add_model(self) -> None:
        had = self.panel.models.available("microsam")

        def closed(_: int) -> None:
            if (
                not self.closed
                and self.panel.models.available("microsam") != had
                and self.may_leave()
            ):
                self.panel.go_to("label")

        show_models(self.panel).finished.connect(closed)

    # --- the list, and words ----------------------------------------------------------

    def _rows(self) -> list[Any]:
        ids = None if self._ids is None else set(self._ids)
        return [r for r in self.ts.units() if ids is None or r.annotation_id in ids]

    def _show_list(self) -> None:
        rows = self._rows()
        done = {r.annotation_id for r in rows if r.processed and not r.excluded}
        self.list.show_rows(
            rows,
            self.ts.config,
            done | self._saved,
            self._excluded,
            blind_names(self.ts.rows, self.ts.config),
        )

    def _show_progress(self) -> None:
        self._show_list()
        self._mark()
        if self.ts is self.panel.ts:
            self.panel.show_counts(self._saved, self._excluded)
        loop, text = self.loop, ""
        if loop is not None and loop.saving_fails:
            where = "saved" if self.ts.is_local else "on OMERO"
            text = (
                f"{are(loop.n_unsaved, 'image')} not {where} yet, but safe on this "
                "computer"
            )
        elif loop is not None and loop.n_unsaved:
            text = f"Saving {count(loop.n_unsaved, 'image')}"
        self.progress.setText(text)

    def _show_hint(self) -> None:
        """How to label with the tool that is chosen."""
        criteria = self.ts.config.methodology.criteria
        what = f"Label every object: {criteria}." if criteria else "Label every object."
        if self.tool != DRAW:
            how = HOW[self.tool]
            keys = (
                ("Shift+click", "add to it"),
                ("Ctrl+click", "take away"),
                ("Del", "remove it"),
                ("Enter", "save"),
            )
        else:
            how = (
                "Use the brush, the eraser or the polygon on the left (double-click "
                "ends it). To remove a label, click on it with the pipette first."
            )
            keys = (
                ("M", "next object"),
                ("Del", "remove it"),
                ("Ctrl+Z", "undo"),
                ("Enter", "save"),
            )
        self.hint.setText(f"{what} {how}")
        self.hint.set_keys(keys)

    def _tell(self) -> None:
        """What micro-SAM is doing, when that is worth knowing."""
        if self.image is None or self._warned:
            return
        words = self.asking.words()
        if self._finding and self.choice is not None:
            words = f"{self._finding} is looking for objects"
        if words or self.note.text() == self._told:  # what else it says stays
            self._told = f"{words}." if words else ""
            self.note.setText(self._told)

    # --- labelling -------------------------------------------------------------------

    def use_tool(self, tool: str) -> None:
        """While micro-SAM labels, napari only moves the image, and not even that while
        boxes are drawn."""
        self.tool = tool
        layer = self.viewer.labels
        if layer is not None:
            if tool != DRAW:
                layer.mode = "pan_zoom"
                layer.mouse_pan = tool == CLICK
            elif layer.mode == "pan_zoom":
                layer.mode = "paint"
        buttons = dict(zip((CLICK, BOX, LASSO, LINE), self._sam_tools, strict=True))
        {**buttons, DRAW: self.draw}[tool].setChecked(True)
        if tool == DRAW:
            self.viewer.show_prompt()
        self._show_hint()

    def _on_mode(self, _: Any = None) -> None:
        """A tool of napari was chosen."""
        layer = self.viewer.labels
        if layer is not None and layer.mode != "pan_zoom" and self.tool != DRAW:
            self.use_tool(DRAW)
            if not self._picked:  # not more of the label a click made
                viewer.new_label(layer)
        self._show_hint()

    def _on_press(self, _viewer: Any, event: Any) -> Generator[None, None, None]:
        layer, tool = self.viewer.labels, self.tool
        if tool == DRAW or self.image is None or event.button != 1 or layer is None:
            return
        began, first = event.pos, layer.world_to_data(event.position)
        held = set(event.modifiers)
        changes = "Shift" in held or "Control" in held
        moved = 0.0
        path = [self._on_image(first)]
        yield
        while event.type == "mouse_move":
            moved = max(moved, math.hypot(*(event.pos - began)))
            if tool != CLICK and moved >= STILL and layer is self.viewer.labels:
                last = layer.world_to_data(event.position)
                path.append(self._on_image(last))
                if tool == BOX:
                    self.viewer.show_prompt(box=self._corners(first, last))
                elif tool == LASSO:
                    self.viewer.show_prompt(around=path)
                else:
                    self.viewer.show_prompt(line=path)
            yield
        if layer is not self.viewer.labels or self.image is None:
            return
        last = layer.world_to_data(event.position)
        if moved >= STILL:
            if tool == BOX:
                self.box_around(self._corners(first, last))
            elif tool == LASSO and len(path) > 2:
                self._ask(Prompt.drawn_around(path))
            elif tool == LINE and changes:
                self.refine(points_along(path, self._start.shape), "Shift" in held)
            elif tool == LINE:
                self.line_across(path)
            return
        y, x = (math.floor(v + 0.5) for v in last)
        height, width = self._start.shape
        if not (0 <= y < height and 0 <= x < width):
            return
        if changes:
            self.refine([(y, x)], "Shift" in held)
        else:
            self.click_on((y, x))

    def _on_image(self, place: Any) -> tuple[float, float]:
        """The pixel of the image nearest to a place."""
        y, x = (
            float(min(max(math.floor(v + 0.5), 0), side - 1))
            for v, side in zip(place, self._start.shape, strict=True)
        )
        return y, x

    def _corners(self, one: Any, other: Any) -> tuple[float, float, float, float]:
        """The box between two places, as far as it is on the image."""
        (y0, y1), (x0, x1) = (
            sorted(min(max(float(v), 0), side) for v in pair)
            for pair, side in zip(
                zip(one, other, strict=True), self._start.shape, strict=True
            )
        )
        return y0, x0, y1, x1

    def click_on(self, at: tuple[int, int]) -> None:
        """A click on the image: select the label there, or have one made."""
        layer = self.viewer.labels
        if layer is None or self.image is None:
            return
        if number := int(np.asarray(layer.data)[at]):
            self._warned = ""
            self.note.setText("")
            layer.selected_label, self._picked = number, True
            self._show_shown(number)
        elif self.tool in (CLICK, LINE):
            self._ask(Prompt(points=((float(at[0]), float(at[1]), True),)), at)

    def box_around(self, box: tuple[float, float, float, float]) -> None:
        """Have the object in the box labelled."""
        self._ask(Prompt(box=box))

    def line_across(self, line: Sequence[Sequence[float]]) -> None:
        """Have the object under a line labelled."""
        points = points_along(line, self._start.shape)
        self._ask(Prompt(points=tuple((y, x, True) for y, x in points)))

    def _ask(self, prompt: Prompt, at: tuple[int, int] | None = None) -> None:
        """A new label from micro-SAM."""
        layer = self.viewer.labels
        if layer is None or self.image is None:
            return
        self._warned = ""
        self.note.setText("")
        viewer.new_label(layer)  # Delete does not remove what is not clicked on
        self._picked = False
        self.viewer.show_prompt(prompt.points, prompt.box, prompt.around)

        def add(mask: np.ndarray) -> None:
            if at is not None and int(np.asarray(layer.data)[at]):
                return  # clicked twice: the first one made it
            number = viewer.add_object(layer, mask, at)
            if number:
                self._made_by(self.asking.made_with, [number])
                self._shown[number] = prompt
            else:
                self.note.setText(
                    "micro-SAM finds no object there. Draw it with the brush."
                )

        self.asking.promise(prompt, add)

    def refine(self, at: Sequence[tuple[float, float]], belongs: bool) -> None:
        """More points for the label that is selected: these belong to it, or not."""
        layer = self.viewer.labels
        if layer is None or self.image is None:
            return
        number = int(layer.selected_label)
        own = np.nonzero(np.asarray(layer.data) == number)
        if not own[0].size:
            self.note.setText("Click on the label you want to correct first.")
            return
        known = self._shown.get(number)
        if known is None:  # not made by a click: micro-SAM is shown where it is
            ys, xs = own
            box = ys.min(), xs.min(), ys.max() + 1, xs.max() + 1
            known = Prompt(
                box=(float(box[0]), float(box[1]), float(box[2]), float(box[3]))
            )
        more = tuple((float(y), float(x), belongs) for y, x in at)
        prompt = replace(known, points=(*known.points, *more))
        # Of a label drawn by hand something is remembered now too.
        layer.metadata["used"] = max(layer.metadata["used"], number)
        self._shown[number] = prompt
        self._show_shown(number)

        def change(mask: np.ndarray) -> None:
            inside = [(round(y), round(x)) for y, x, good in prompt.points if good]
            seen = prompt.tile(mask.shape).crop
            viewer.change_object(layer, number, mask, inside, seen)
            self._made_by(self.asking.made_with, [number])

        self.asking.promise(prompt, change)

    def _show_shown(self, number: int) -> None:
        prompt = self._shown.get(number, Prompt())
        self.viewer.show_prompt(prompt.points, prompt.box, prompt.around)

    def remove_selected(self) -> None:
        layer = self.viewer.labels
        if layer is not None and self.image is not None:
            viewer.remove_label(layer, layer.selected_label)
            self._shown.pop(int(layer.selected_label), None)
            self.viewer.show_prompt()

    def _made_by(self, words: str, numbers: Sequence[int]) -> None:
        assert self.image is not None
        made = self._made.setdefault(self.image.annotation_id, {})
        made.update(dict.fromkeys(numbers, words))

    def _make_room(self) -> None:
        """In a low window there is no room for the list next to anything else."""
        panel = self.model_panel
        settings = panel is not None and panel.gear.isChecked()
        self.list.setVisible(not (self._one or settings or self.compare))
        for widget in (self.find, self.compare_button, *self._moves, self.save_button):
            widget.setVisible(self.compare is None)
        for button in self._moves:
            button.setVisible(self.compare is None and not self._one)
        if panel is not None:
            panel.setVisible(self.compare is None)

    def find_objects(self) -> None:
        """Let the chosen model label what has no label yet."""
        image, layer = self.image, self.viewer.labels
        if image is None or layer is None or self._finding or self.model_panel is None:
            return
        self.choice = choice = self.model_panel.choice()
        remember(self.ts, choice)
        name = self.model_panel.model.currentText()
        self._finding, self._warned = name, ""
        self.find.setEnabled(False)

        def ended() -> None:
            self._finding = ""
            self.find.setEnabled(True)

        def done(result: tuple[np.ndarray, str]) -> None:
            ended()
            self._take(name, *result)

        self.find_with(choice, done, ended)
        self._tell()

    def find_with(
        self,
        choice: ModelChoice,
        done: Callable[[tuple[np.ndarray, str]], None],
        failed: Callable[[], None],
        wanted: Callable[[], bool] = lambda: True,
    ) -> None:
        """What a model finds in the image on screen, and exactly which model that was.
        Nothing is told of an image that was left, or when it is not ``wanted`` now."""
        image, models = self.image, self.panel.models
        assert image is not None

        def waits() -> bool:
            return not self.closed and self.image is image and wanted()

        def find() -> tuple[np.ndarray, str] | None:
            if not waits():
                return None
            found = models.propose(choice.model, image.pixels, choice.params)
            return found, models.made_with(choice.model, choice.all_params)

        def there(_: Any) -> None:
            if waits():
                self.asking.run(find, tell, not_there, "find objects")

        def tell(result: tuple[np.ndarray, str] | None) -> None:
            if result is not None and waits():
                done(result)

        def not_there() -> None:
            if waits():
                failed()

        self.panel.run_io(
            lambda: fetch(
                self.ts, str(choice.params.get("own_model", "")), lambda *_: None
            ),
            there,
            "get the model",
            lambda _: not_there(),
        )

    def _take(self, name: str, found: np.ndarray, made_with: str) -> None:
        """Add what a model found where there are no labels yet."""
        layer = self.viewer.labels
        if layer is None:
            return
        numbers = viewer.add_found(layer, found)
        self._made_by(made_with, numbers)
        self.note.setText(
            f"{name} added {count(len(numbers), 'label')}. Check them, and correct "
            "what is wrong."
            if numbers
            else f"{name} found nothing that has no label yet."
        )

    def open_compare(self) -> None:
        if self.model_panel is None or self.compare is not None:
            return
        combo = self.model_panel.model
        choices = self.model_panel.choices()
        choices[combo.currentIndex()] = self.model_panel.choice()  # as it is set now
        models = [(str(combo.itemText(i)), choice) for i, choice in enumerate(choices)]
        self.compare = compare = Compare(self, models)
        compare.closed.connect(self.close_compare)
        compare.taken.connect(self._take_compared)
        self.column.insertWidget(self.column.indexOf(self.list), compare, 100)
        self._make_room()

    def _take_compared(self, name: str, found: np.ndarray, made_with: str) -> None:
        assert self.model_panel is not None
        self.model_panel.choose(name)  # the next images too, with one press
        self.close_compare()
        self._take(name, found, made_with)

    def close_compare(self) -> None:
        compare, self.compare = self.compare, None
        if compare is not None:
            self.viewer.clear_found()
            compare.hide()
            compare.deleteLater()
            self._make_room()

    # --- on to the next image ----------------------------------------------------------

    def save(self) -> None:
        """Save the labels and go on; asks once when that may not be meant."""
        image, layer, loop = self.image, self.viewer.labels, self.loop
        if image is None or layer is None or loop is None:
            return
        viewer.finish_polygon(layer)
        doubt = ""
        if self._finding or self.asking.owed:
            doubt = "A model is still working on this image."
        elif not np.asarray(layer.data).any():
            doubt = "There are no labels in this image."
        if doubt and self._warned != doubt:
            self._warned = doubt
            self.note.setText(f"{doubt} Press Save again to save it as it is.")
            return
        self._store(image, layer, loop, go_on=True)

    def _store(self, image: Shown, layer: Any, loop: AnnotateLoop, go_on: bool) -> bool:
        """Save the labels on screen; False when that did not work, which is told."""
        if self._drawn_elsewhere():
            return False
        labels, added = np.asarray(layer.data), 0
        if not np.array_equal(labels, self._start):
            labels, added = viewer.separate(labels)
        key = image.annotation_id
        made, present = self._made.get(key, {}), set(np.unique(labels).tolist())
        texts = [text for number, text in made.items() if number in present]
        models = dict.fromkeys(t for text in texts for t in text.split("; "))
        before, self._last = set(self._saved), key
        self._saved.add(key)
        if not loop.accept(labels, "; ".join(models) or None, go_on=go_on):
            self._saved = before
            self._show_progress()
            return False
        self._excluded.discard(key)
        self.list.set_labels(key, viewer.count(labels))
        if not go_on:
            self._start = labels
        self._show_progress()
        if added:
            self.panel.say(
                f"{image.name}: a label was in more than one place. Each place now has "
                "a number of its own."
            )
        return True

    def _drawn_elsewhere(self) -> bool:
        """Labels in a layer the user added would be lost: say so."""
        for layer in self.viewer.napari.layers:
            if (
                type(layer).__name__ == "Labels"
                and not layer.metadata.get("omero_annotate")
                and np.any(layer.data)
            ):
                self.note.setText(
                    f"There are labels in the layer {layer.name} too, and only those in "
                    f"the layer {viewer.LABELS} are saved. Delete that layer to go on."
                )
                return True
        return False

    def skip_image(self) -> None:
        if self.loop is not None and self.may_leave():
            self.loop.skip()

    def go_back(self) -> None:
        if self.loop is not None and self.may_leave():
            self.loop.previous()

    def exclude_image(self) -> None:
        image = self.image
        if image is None or self.loop is None:
            return
        self.loop.exclude()
        if self.image is not image:
            self._excluded.add(image.annotation_id)
            self._show_progress()
            self.panel.say(
                f"{image.name} is excluded. To undo that, label and save it."
            )

    # --- leaving -----------------------------------------------------------------------

    def may_leave(self, closing: bool = False) -> bool:
        """Before unsaved labels are left: save them, or not."""
        image, layer, loop = self.image, self.viewer.labels, self.loop
        if image is None or layer is None or loop is None:
            return True
        viewer.finish_polygon(layer)
        if np.array_equal(np.asarray(layer.data), self._start):
            return True
        save = self.ask_to_save()
        if save:
            return self._store(image, layer, loop, go_on=False)
        return save is not None

    def ask_to_save(self) -> bool | None:
        """None: neither, stay with this image."""
        box = QMessageBox(self)
        box.setText("The labels of this image are not saved yet.")
        keep = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Do not save", QMessageBox.ButtonRole.DestructiveRole)
        stay = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        chosen = box.clickedButton()
        return None if chosen is stay else chosen is keep

    def busy_reason(self) -> str:
        loop = self.loop
        if loop is None or not loop.saving_fails:
            return ""
        return (
            f"{are(loop.n_unsaved, 'image')} not on OMERO yet. Closing tries once more; "
            "what cannot be saved stays safe on this computer."
        )

    def close_step(self) -> None:
        if self.closed:
            return
        self.closed = True
        napari = self.viewer.napari
        if self._on_press in napari.mouse_drag_callbacks:
            napari.mouse_drag_callbacks.remove(self._on_press)
        for key in (SAVE, REMOVE):
            napari.bind_key(key, None, overwrite=True)
        self._end_loop()
        self.image = None
        self.asking.close()
        self.viewer.clear()

    # --- OMERO -------------------------------------------------------------------------

    def _log_in(self) -> None:
        user, _, host = self._server.partition(" @ ")
        self.panel.log_in(None, host, user)

    def connection_changed(self) -> None:
        if self.ts.is_local or self.loop is None:
            return
        if self.panel.server == self._server:
            self.loop.use(self.panel.conn)
        else:
            self.panel.say(
                f"These labels belong to {self._server}. Log in as that user to go on.",
                action=("Log in", self._log_in),
            )
