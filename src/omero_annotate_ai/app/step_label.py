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
from qtpy.QtWidgets import QHBoxLayout, QMenu, QMessageBox, QPushButton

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
        self._told = ""  # what was said last about what micro-SAM is doing
        self._start = np.zeros((1, 1), np.uint32)  # the labels as they were shown
        self._made: dict[
            str, dict[int, str]
        ] = {}  # per image and label, by which model
        self._saved: set[str] = set()  # a moment ago; the table follows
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
        self.click = parts.button("micro-SAM: click", self._toggle_click)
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
        self.save_button = parts.button("Save and next", self.save)
        self.save_button.setToolTip(SAVE)
        parts.fill(self.save_button, True)
        self.more = QPushButton("⋯")
        self.more.setFixedWidth(32)
        self.more.setAccessibleName("More")
        menu = QMenu(self.more)
        self.exclude = menu.addAction("Exclude this image")
        self.exclude.triggered.connect(lambda _=False: self.exclude_image())
        self.more.clicked.connect(
            lambda: menu.popup(self.more.mapToGlobal(self.more.rect().bottomLeft()))
        )
        buttons = QHBoxLayout()
        for button in (self.previous, self.skip, self.more):
            buttons.addWidget(button)
        buttons.addWidget(self.save_button, 1)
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
        column.addWidget(self.list, 1)
        column.addWidget(self.progress)
        column.addWidget(self.note)
        column.addWidget(self.next_step)
        column.addLayout(buttons)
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
            for widget in (self.previous, self.skip, self.more, self.save_button):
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
        self.exclude.setEnabled(not review)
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
        elif self.loop.go_to(annotation_id, self._draft()):
            return
        elif self._draft() is None or self._ask_to_save():
            # Saved in an earlier session: changing it again is a session of its own.
            self._go_through([annotation_id], True)
        else:
            self._mark()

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
        self._warned = ""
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
        for button in (self.click, self.find, self.skip, self.more, self.save_button):
            button.setEnabled(on)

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
            self.panel.go_to(self._back)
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
            if not self.closed and self.panel.models.available("microsam") != had:
                self.leave_to(lambda: self.panel.go_to("label"))

        show_models(self.panel).finished.connect(closed)

    # --- the list, and words ----------------------------------------------------------

    def _rows(self) -> list[Any]:
        ids = None if self._ids is None else set(self._ids)
        return [r for r in self.ts.units() if ids is None or r.annotation_id in ids]

    def _show_list(self) -> None:
        self.list.show_rows(self._rows(), self.ts.config, self._saved)

    def _show_progress(self) -> None:
        self._show_list()
        self._mark()
        self.panel.show_counts()
        rows = self._rows()
        done = sum(r.processed or r.annotation_id in self._saved for r in rows)
        text = f"{done:,} of {count(len(rows), 'image')} labelled"
        loop = self.loop
        if loop is not None and loop.saving_fails:
            where = "saved" if self.ts.is_local else "on OMERO"
            text += f", {loop.n_unsaved} not {where} yet but safe on this computer"
        elif loop is not None and loop.n_unsaved:
            text += f", saving {loop.n_unsaved}"
        self.progress.setText(text)

    def _show_hint(self) -> None:
        """How to label with the tool that is chosen."""
        criteria = self.ts.config.methodology.criteria
        what = f"Label every object: {criteria}." if criteria else "Label every object."
        if self.click.isChecked():
            how = (
                "Click on one and micro-SAM labels it. Click on a label and press Delete "
                "to remove it. To correct one, take the brush or the eraser on the left."
            )
        else:
            how = (
                "Use napari's tools on the left: brush, polygon, fill, eraser. Press M "
                "before you draw the next object."
            )
        self.hint.setText(f"{what} {how}")

    def _tell(self) -> None:
        """What micro-SAM is doing, when that is worth knowing."""
        if self.image is None or self._warned:
            return
        words = self.asking.words()
        if self._finding and self.choice is not None:
            words = f"{self._model_name()} is looking for objects"
        if words or self.note.text() == self._told:  # an answer stays to be read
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
            layer.selected_label = number
            return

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
        labels = np.asarray(layer.data)
        if self._drawn_elsewhere():
            return
        doubt = ""
        if self._finding or self.asking.owed:
            doubt = "A model is still working on this image."
        elif not labels.any():
            doubt = "There are no labels in this image."
        if doubt and self._warned != doubt:
            self._warned = doubt
            self.note.setText(f"{doubt} Press Save again to save it as it is.")
            return
        added = 0
        if not np.array_equal(labels, self._start):
            labels, added = viewer.separate(labels)
        key = image.annotation_id
        made, present = self._made.get(key, {}), set(np.unique(labels).tolist())
        texts = [text for number, text in made.items() if number in present]
        models = dict.fromkeys(t for text in texts for t in text.split("; "))
        self._saved.add(key)
        number = viewer.count(labels)
        loop.accept(labels, "; ".join(models) or None)
        if (
            self.image is image and loop is self.loop
        ):  # it was not saved, which was said
            self._saved.discard(key)
            self._show_progress()
            return
        self.list.set_labels(key, number)
        self._show_progress()
        if added:
            self.panel.say(
                f"{image.name}: {count(added, 'separate piece')} with the number of "
                "another label became a label of its own."
                if added == 1
                else f"{image.name}: {added} separate pieces with the number of another "
                "label became labels of their own."
            )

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
        if self.loop is not None:
            self.loop.skip(self._draft())

    def exclude_image(self) -> None:
        image = self.image
        if image is None or self.loop is None:
            return
        self.loop.exclude()
        if self.image is not image:
            self._saved.add(image.annotation_id)
            self._show_progress()
            self.panel.say(
                f"{image.name} is excluded. To undo that, label and save it."
            )

    def go_back(self) -> None:
        if self.loop is not None:
            self.loop.previous(self._draft())

    def _draft(self) -> np.ndarray | None:
        """What was changed and not saved; None when nothing was."""
        layer = self.viewer.labels
        if self.image is None or layer is None:
            return None
        labels = np.asarray(layer.data)
        return None if np.array_equal(labels, self._start) else labels

    # --- leaving -----------------------------------------------------------------------

    def _ask_to_save(self) -> bool:
        """Before unsaved labels are left: save them, or not. False to stay."""
        box = QMessageBox(self)
        box.setText("The labels of this image are not saved yet.")
        keep = box.addButton("Save", QMessageBox.ButtonRole.AcceptRole)
        box.addButton("Do not save", QMessageBox.ButtonRole.DestructiveRole)
        stay = box.addButton("Cancel", QMessageBox.ButtonRole.RejectRole)
        box.setDefaultButton(keep)
        box.exec()
        if box.clickedButton() is stay:
            return False
        if box.clickedButton() is keep:
            image = self.image
            self._warned = "asked"
            self.save()
            return self.image is not image
        return True

    def leave_to(self, go: Callable[[], None]) -> None:
        if self._draft() is None or self._ask_to_save():
            go()

    def busy_reason(self) -> str:
        if self._draft() is not None:
            return "The labels of this image are not saved yet."
        unsaved = 0 if self.loop is None else self.loop.n_unsaved
        if unsaved:
            return (
                f"{are(unsaved, 'image')} not on OMERO yet. Closing tries once more; what "
                "cannot be saved stays safe on this computer."
            )
        return ""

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
