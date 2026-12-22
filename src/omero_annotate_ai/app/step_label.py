# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Step 2, Label: the images of the training set one by one, or the one clicked on.

The labels are drawn in napari, with napari's tools. This step adds the two things napari
does not have: micro-SAM labels the object that is clicked on, and Cellpose or StarDist
label a whole image. Both change napari's Labels layer, so ``Ctrl+Z`` undoes them as it
undoes the brush. What becomes of the labels after *Save and next* is up to
:class:`~omero_annotate_ai.app.loop.AnnotateLoop`.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
from qtpy.QtWidgets import QHBoxLayout, QMessageBox

from ..words import are, count
from . import envs, parts, viewer
from .asking import Asking
from .image_list import ImageList
from .labels import plain, wrapped
from .loop import LOGIN_ENDED, AnnotateLoop, Shown
from .model_choice import ModelPanel, remember, remembered
from .models import DEFAULT_SAM, PARAMS, Prompt
from .models_dialog import show_models
from .step import Step

if TYPE_CHECKING:
    from .panel import Panel

STILL = 4
"""A press that moves less than this many screen pixels is a click, else it moves the
image."""
SAVE, REMOVE = "Enter", "Delete"
"""Keys of this step, in napari's viewer; all others are napari's own."""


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
        self._finding = False
        self._warned = ""  # what Save asked about, before it does it anyway
        self._start = np.zeros((1, 1), np.uint32)  # the labels as they were shown
        self._one = bool(back) and ids is not None and len(ids) == 1
        self._picked = False  # the user clicked on the label that is selected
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
        self.asking = Asking(
            panel,
            pretrained if pretrained.startswith("hvit_") else DEFAULT_SAM,
            self.viewer.view,
        )
        self.asking.changed.connect(self._tell)
        self.asking.problem.connect(panel.problem)
        self._build(models)
        self.viewer.napari.mouse_drag_callbacks.append(self._on_press)

    def _build(self, models: list[str]) -> None:
        self.hint = wrapped()
        self.click = parts.button("Click to label", self._toggle_click)
        self.click.setCheckable(True)
        self.click.setToolTip(
            "Click on an object in the image, and micro-SAM labels it"
        )
        self.install = parts.button("Add micro-SAM", self._add_model)
        self.install.setToolTip("Then you can label an object with one click")
        self.find = parts.button("", self.find_objects)
        self.settings = parts.button("⚙", self._toggle_settings)
        self.settings.setCheckable(True)
        self.settings.setFixedWidth(32)
        self.settings.setToolTip("Which model, and its settings")
        self.settings.setAccessibleName("Settings of the model that finds objects")
        tools = QHBoxLayout()
        tools.addWidget(self.click, 1)
        tools.addWidget(self.install, 1)
        tools.addWidget(self.find, 1)
        tools.addWidget(self.settings)
        self.model_panel: ModelPanel | None = None
        self.list = ImageList()
        self.list.chosen.connect(self.open_image)
        self.note = wrapped()
        self.next_step = parts.button("", lambda: self._step_on())
        self._step_on: Callable[[], Any] = lambda: None
        parts.fill(self.next_step, True)
        self.next_step.hide()
        self.previous = parts.button("Previous", self.go_back)
        self.skip = parts.button("Skip", self.skip_image)
        self.exclude = parts.button("Exclude", self.exclude_image)
        self.exclude.setToolTip("Leave this image out: nothing in it can be labelled")
        one = self._one
        self.save_button = parts.button(
            "Save and go back" if one else "Save and next", self.save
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
            self.model_panel.hide()
            self.model_panel.model.currentIndexChanged.connect(self._name_model)
            column.addWidget(self.model_panel)
            self._name_model()
        self.progress = plain(role="muted")
        column.addWidget(self.list, 100)
        column.addStretch(1)
        self.list.setVisible(not one)
        column.addWidget(self.progress)
        column.addWidget(self.note)
        column.addWidget(self.next_step)
        column.addLayout(buttons)
        column.addWidget(self.save_button)
        self.click.setVisible(self.asking.can_click)
        self.install.setVisible(not self.asking.can_click and not self._back)
        self.find.setVisible(self.choice is not None)
        self.settings.setVisible(self.choice is not None)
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
            for widget in (self.click, self.install, self.find, self.settings):
                widget.hide()
            for widget in (*self._moves, self.save_button):
                widget.hide()
            return
        self._go_through(self._ids, self._review)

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
        key = image.annotation_id
        if key not in self._made and image.made_with:
            numbers = np.unique(self._start[self._start > 0]).tolist()
            self._made[key] = dict.fromkeys(numbers, image.made_with)
        self._enable(True)
        self.next_step.hide()
        self.save_button.show()
        self.note.setText("")
        if self.asking.can_click:
            if layer.mode == "pan_zoom":
                self._set_click(True)
        elif layer.mode == "pan_zoom":
            layer.mode = "paint"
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
        self._finding = False
        self.asking.show(None)
        self.viewer.clear()
        self._enable(False)
        self.note.setText(why)

    def _offer(self, text: str, name: str, do: Callable[[], Any]) -> None:
        """Say why there is no image, with a button for what to do about it."""
        self.note.setText(text)
        self._step_on = do
        self.next_step.setText(name)
        self.next_step.show()
        self.save_button.hide()  # one main button

    def _enable(self, on: bool) -> None:
        for button in (self.click, self.find, *self._moves[1:], self.save_button):
            button.setEnabled(on)
        self.exclude.setEnabled(on and not self.reviewing)

    def _on_problem(self, _text: str, _details: str) -> None:
        self._show_progress()
        if self.loop is None or self.image is not None:
            return
        if self.loop.login_ended:
            self._offer(LOGIN_ENDED, "Log in", self._log_in)
        elif self.ts.config.sampling.volumetric:
            self._no_image("3D images can be labelled with the napari plugin.")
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
        self.list.show_rows(rows, self.ts.config, done | self._saved, self._excluded)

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
        if self.click.isChecked():
            how = (
                "Click on one and micro-SAM labels it. To correct a label, click on it "
                "and take the brush or the eraser on the left. To remove it, click on it "
                "and press Delete."
            )
        else:
            how = (
                "Use napari's tools on the left: the brush, the eraser, or the polygon "
                "(double-click to finish it). Press M before you draw the next object. "
                "To remove a label, click on it with the pipette and press Delete."
            )
        self.hint.setText(f"{what} {how}")

    def _tell(self) -> None:
        """What micro-SAM is doing, when that is worth knowing."""
        if self.image is None or self._warned:
            return
        words = self.asking.words()
        if self._finding and self.choice is not None:
            words = f"{self._model_name()} is looking for objects"
        if words or self.note.text() == self._told:  # what else it says stays
            self._told = f"{words}." if words else ""
            self.note.setText(self._told)

    # --- labelling -------------------------------------------------------------------

    def _toggle_click(self) -> None:
        self._set_click(self.click.isChecked())

    def _set_click(self, on: bool) -> None:
        """While micro-SAM labels what is clicked on, napari only moves the image."""
        layer = self.viewer.labels
        if on and layer is not None:
            layer.mode = "pan_zoom"
        self.click.setChecked(on)
        self._show_hint()

    def _on_mode(self, _: Any = None) -> None:
        """A tool of napari was chosen."""
        layer = self.viewer.labels
        if layer is not None and layer.mode != "pan_zoom" and self.click.isChecked():
            self._set_click(False)
            if not self._picked:  # not more of the label a click made
                viewer.new_label(layer)
        self._show_hint()

    def _on_press(self, _viewer: Any, event: Any) -> Generator[None, None, None]:
        if not self.click.isChecked() or self.image is None or event.button != 1:
            return
        began = event.pos
        moved = 0.0
        yield
        while event.type == "mouse_move":
            moved = max(moved, math.hypot(*(event.pos - began)))
            yield
        layer = self.viewer.labels
        if moved < STILL and layer is not None:
            y, x = (math.floor(v + 0.5) for v in layer.world_to_data(event.position))
            height, width = self._start.shape
            if 0 <= y < height and 0 <= x < width:
                self.click_on((y, x))

    def click_on(self, at: tuple[int, int]) -> None:
        """A click on the image with micro-SAM on: select the label there, or make one."""
        layer, image = self.viewer.labels, self.image
        if layer is None or image is None:
            return
        self._warned = ""
        self.note.setText("")
        if number := int(np.asarray(layer.data)[at]):
            layer.selected_label, self._picked = number, True
            return
        viewer.new_label(layer)  # Delete does not remove what is not clicked on
        self._picked = False

        def add(mask: np.ndarray) -> None:
            if int(np.asarray(layer.data)[at]):  # clicked twice: the first one made it
                return
            number = viewer.add_object(layer, mask, at)
            if number:
                self._made_by(self.asking.made_with, [number])
            else:
                self.note.setText(
                    "micro-SAM finds no object there. Draw it with the brush."
                )

        self.asking.promise(Prompt(points=((float(at[0]), float(at[1]), True),)), add)

    def remove_selected(self) -> None:
        layer = self.viewer.labels
        if layer is not None and self.image is not None:
            viewer.remove_label(layer, layer.selected_label)

    def _made_by(self, words: str, numbers: Sequence[int]) -> None:
        assert self.image is not None
        made = self._made.setdefault(self.image.annotation_id, {})
        made.update(dict.fromkeys(numbers, words))

    def _model_name(self) -> str:
        assert self.model_panel is not None
        return envs.NAMES[str(self.model_panel.model.currentData())]

    def _name_model(self) -> None:
        self.find.setText(f"Run {self._model_name()}")
        self.find.setToolTip("Labels the objects that have no label yet")

    def _toggle_settings(self) -> None:
        if self.model_panel is not None:
            self.model_panel.setVisible(self.settings.isChecked())
            # In a low window there is no room for both.
            self.list.setVisible(not self.settings.isChecked() and not self._one)

    def find_objects(self) -> None:
        """Let the chosen model label what has no label yet."""
        image, layer = self.image, self.viewer.labels
        if image is None or layer is None or self._finding or self.model_panel is None:
            return
        self.choice = choice = self.model_panel.choice()
        remember(self.ts, choice)
        name, models = self._model_name(), self.panel.models
        self._finding, self._warned = True, ""
        self.find.setEnabled(False)

        def find() -> tuple[np.ndarray, str]:
            found = models.propose(choice.model, image.pixels, choice.params)
            return found, models.made_with(choice.model, choice.all_params)

        def ended() -> None:
            self._finding = False
            self.find.setEnabled(True)

        def done(result: tuple[np.ndarray, str]) -> None:
            ended()
            found, words = result
            numbers = viewer.add_found(layer, found)
            self._made_by(words, numbers)
            self.note.setText(
                f"{name} added {count(len(numbers), 'label')}. Check them, and correct "
                "what is wrong."
                if numbers
                else f"{name} found nothing that has no label yet."
            )

        self.asking.run(find, done, ended, "find objects")
        self._tell()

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
