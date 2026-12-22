"""Step 2, Label, on the fakes: with napari's layers and made-up models, no OpenGL.

The mouse on the canvas is in ``test_app_whole_job.py``; here a click is
``LabelStep.click_on``."""

import threading

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from napari.layers import Labels  # noqa: E402
from napari.utils.key_bindings import KeymapHandler  # noqa: E402
from qtpy.QtWidgets import QDoubleSpinBox, QLabel, QMessageBox  # noqa: E402

from omero_annotate_ai import trainingset  # noqa: E402
from omero_annotate_ai.app import loop as loop_module  # noqa: E402
from omero_annotate_ai.app import viewer  # noqa: E402
from omero_annotate_ai.app.models import (  # noqa: E402
    ModelError,
    Prompt,
    defaults,
    describe,
)
from omero_annotate_ai.app.panel import WIDTH, left_over  # noqa: E402
from omero_annotate_ai.app.step_label import points_along  # noqa: E402
from omero_annotate_ai.bundle import Accepted, mask_path, write_mask  # noqa: E402
from omero_annotate_ai.errors import SessionEnded  # noqa: E402
from omero_annotate_ai.omero import model_files  # noqa: E402
from omero_annotate_ai.session import NEEDS_REVIEW  # noqa: E402
from tests.fakes import annotate, create_set, omero_set, reopen  # noqa: E402

pytestmark = pytest.mark.napari

SHAPE = (160, 240)
CENTRES = [(y, x) for y in (30, 80, 130) for x in (30, 90, 150, 210)]
CELLPOSE = describe("cellpose4", defaults("cellpose4")) + " version=1"
SAM = "microsam:hvit_t_cells version=1"


def truth(image: int) -> np.ndarray:
    """The objects of an image: twelve discs, a little different in each."""
    ys, xs = np.indices(SHAPE)
    labels = np.zeros(SHAPE, np.uint32)
    for i, (y, x) in enumerate(CENTRES, start=1):
        labels[(ys - y - image) ** 2 + (xs - x) ** 2 <= (13 + i % 4) ** 2] = i
    return labels


def picture(image: int) -> np.ndarray:
    pixels = (200 + 900 * (truth(image) > 0)).astype(np.uint16)
    pixels[0, 0] = image  # says which image it is
    return pixels


class Models:
    """What ``ModelWorkers`` does, on the discs of :func:`truth`."""

    def __init__(self) -> None:
        self.installed = {"microsam", "cellpose4", "stardist"}
        self.images: dict[str, int] = {}
        self.gates: dict[str, threading.Event] = {}  # a call waits for its gate
        self.fails: dict[str, list[Exception]] = {}  # raised by the next calls
        self.starting = ""
        self.prompts: list = []

    def available(self, model: str) -> bool:
        return model in self.installed

    def _call(self, name: str) -> None:
        if name in self.gates:
            assert self.gates[name].wait(10)
        if self.fails.get(name):
            raise self.fails[name].pop(0)

    def embed(self, key, pixels, path, model, tile) -> None:
        self._call("embed")
        self.images[key] = int(pixels[0, 0])

    def outline(self, key, prompt) -> np.ndarray:
        self._call("outline")
        labels = truth(self.images[key])
        self.prompts.append(prompt)
        if prompt.box is not None:
            y0, x0, y1, x1 = prompt.box
            wanted = {labels[int(y0 + y1) // 2, int(x0 + x1) // 2]}
        else:
            wanted = set()
        for y, x, belongs in prompt.points:
            number = labels[int(y), int(x)]
            wanted = wanted | {number} if belongs else wanted - {number}
        return np.isin(labels, list(wanted - {0}))

    def propose(self, model, pixels, params) -> np.ndarray:
        self._call("propose")
        return truth(int(pixels[0, 0]))

    def made_with(self, model, params) -> str:
        return f"{describe(model, params)} version=1"

    def close(self) -> None:
        for gate in self.gates.values():
            gate.set()


@pytest.fixture
def models():
    return Models()


class Somebody:
    """A person at the panel, who draws with the brush and clicks."""

    def __init__(self, qtbot, panel) -> None:
        self.qtbot, self.panel = qtbot, panel

    @property
    def step(self):
        return self.panel.step

    @property
    def image(self) -> int:
        """The image on screen: 1 is the first of the training set; 0: none."""
        shown = self.step.image
        ids = [r.annotation_id for r in self.step.ts.rows]
        return 0 if shown is None else 1 + ids.index(shown.annotation_id)

    @property
    def truth(self) -> np.ndarray:
        """What there is to label in the image on screen."""
        return truth(int(self.step.image.pixels[0, 0]))

    @property
    def labels(self) -> np.ndarray:
        return np.asarray(self.panel.viewer.labels.data)

    @property
    def count(self) -> int:
        return np.count_nonzero(np.unique(self.labels))

    @property
    def says(self) -> str:
        return self.step.note.text()

    def until(self, check) -> None:
        self.qtbot.waitUntil(check, timeout=8000)

    def see(self, number: int) -> None:
        self.until(lambda: self.image == number)

    def draw(self, *numbers: int, as_=None) -> None:
        """These objects of the image, by hand."""
        real, layer = self.truth, self.panel.viewer.labels
        for number in numbers:
            new = as_ or int(self.labels.max()) + 1
            layer.data_setitem(np.nonzero(real == number), new)

    def click(self, *numbers: int) -> None:
        for number in numbers:
            y, x = CENTRES[number - 1]
            self.step.click_on((y, x))

    def pick(self, number: int) -> None:
        """Click on an image in the list."""
        step = self.step
        step.open_image(step.ts.rows[number - 1].annotation_id)

    def key(self, name: str) -> None:
        handler = KeymapHandler()
        handler.keymap_providers = [self.panel.viewer.napari]
        handler.press_key(name)

    def saved(self) -> None:
        self.until(lambda: self.step.loop is None or not self.step.loop.n_unsaved)

    def at_the_end(self) -> None:
        self.until(lambda: not self.step.next_step.isHidden())


@pytest.fixture
def lab(tmp_path, monkeypatch):
    """Makes a training set: ``lab(n_images=4, local=False, context=False)``."""
    monkeypatch.setattr(model_files, "list_models", lambda *_: [])

    def make(n_images=4, local=False, context=False):
        config, source, omero = omero_set(tmp_path, n_images=n_images)
        if local:
            config.storage = "local"
        if context:
            config.display.context_channels = [1]
            config.display.context_channel_names = ["GFP"]
        for i in source.arrays:
            channels = [picture(i)] + context * [np.full(SHAPE, 5, np.uint16)]
            source.arrays[i] = np.stack(channels)[None, :, None]
        ts = create_set(config, source, omero, tmp_path / "home")
        ts.lab = source, omero
        return ts

    return make


@pytest.fixture
def start(qtbot, panel):
    """Opens step 2 of a training set."""

    def go(ts, *, wait=True) -> Somebody:
        panel.use_set(ts)
        panel.go_to("label")
        me = Somebody(qtbot, panel)
        if wait:
            me.until(lambda: me.image > 0)
        return me

    return go


@pytest.fixture
def answer(monkeypatch):
    """Press this button in every question from now on; gives what was asked."""

    def give(name: str) -> list[str]:
        asked = []

        def choose(box):
            asked.append(box.text())
            (button,) = [b for b in box.buttons() if b.text() == name]
            monkeypatch.setattr(QMessageBox, "clickedButton", lambda _: button)

        def question(_parent, _title, text, *_):
            asked.append(text)
            return getattr(QMessageBox.StandardButton, name)

        monkeypatch.setattr(QMessageBox, "exec", choose)
        monkeypatch.setattr(QMessageBox, "question", question)
        return asked

    return give


class TestGoingThrough:
    def test_the_step_is_not_wider_than_the_panel(self, start, lab, panel):
        """Or it is cut off at the side: the panel does not scroll sideways."""
        start(lab(context=True))
        panel.account.setText("somebody @ omero.a-long-name.example.org, Cell lab")
        panel.show()
        settings = panel.step.model_panel
        for at in range(settings.model.count()):  # the settings of each model, open
            settings.model.setCurrentIndex(at)
            settings.model.activated.emit(at)
            settings.gear.setChecked(True)
            settings.gear.clicked.emit(True)
            wide = panel.room.widget().minimumSizeHint().width()
            assert wide <= WIDTH, f"{settings.model.currentText()}: {wide}"
        for name in ("train", "run", "export", "images"):
            panel.go_to(name)
            wide = panel.room.widget().minimumSizeHint().width()
            assert wide <= WIDTH, f"{name}: {wide}"

    def test_what_is_drawn_is_saved_and_the_next_image_comes(self, start, lab):
        ts = lab()
        me = start(ts)
        me.draw(1, 2)
        drawn = me.labels.copy()
        me.key("Enter")
        me.see(2)
        assert me.count == 0
        me.saved()
        assert np.array_equal(ts.saved_mask(ts.rows[0]), drawn)
        assert (ts.rows[0].n_objects, ts.rows[0].segmented_with) == (2, None)
        assert me.panel.states["label"].text() == "1 of 4"

    def test_blind_shows_no_names(self, start, lab, tmp_path):
        ts = lab()
        ts._config.display.blind = True
        me = start(ts)
        texts = [me.step.list.topLevelItem(i).text(1) for i in range(4)]
        assert sorted(texts) == [f"Image {i}" for i in range(1, 5)]
        me.step.exclude_image()
        me.until(lambda: "is excluded" in me.panel.message.text.text())
        assert not any(r.image_name in me.panel.message.text.text() for r in ts.rows)

    def test_blind_also_when_labels_still_wait(self, lab):
        ts = lab()
        ts._config.display.blind = True
        ts.rows[0].error = f"{NEEDS_REVIEW}: no connection"
        said = " ".join(left_over([], ts))
        assert ts.rows[0].image_name not in said and "Labels of Image " in said

    def test_undo_never_reaches_the_image_before(self, start, lab):
        me = start(lab())
        me.draw(1)
        me.step.save()
        me.see(2)
        me.draw(2)
        for _ in range(3):
            me.panel.viewer.labels.undo()
        assert me.count == 0 and me.image == 2

    def test_an_image_without_labels_is_saved_after_asking_once(self, start, lab):
        ts = lab()
        me = start(ts)
        me.key("Enter")
        assert me.image == 1 and "no labels in this image" in me.says
        me.key("Enter")
        me.see(2)
        me.saved()
        assert ts.rows[0].processed and ts.rows[0].n_objects == 0

    def test_two_objects_drawn_with_one_number_are_two(self, start, lab):
        ts = lab()
        me = start(ts)
        me.draw(1, 2, as_=1)
        me.step.save()
        me.see(2)
        me.saved()
        assert ts.rows[0].n_objects == 2
        assert "in more than one place" in me.panel.message.text.text()

    def test_the_last_image_leads_to_training(self, start, lab):
        me = start(lab(n_images=1))
        me.draw(1)
        me.step.save()
        me.at_the_end()
        assert me.says == "All images are labelled."
        me.step.go_back()  # still possible
        me.see(1)
        assert me.step.next_step.isHidden()
        me.step.save()
        me.at_the_end()
        me.step.next_step.click()
        assert me.panel.at == "train"

    def test_what_is_left_at_the_end_is_said(self, start, lab):
        me = start(lab(n_images=2))
        me.step.skip_image()
        me.see(2)
        me.draw(1)
        me.step.save()
        me.at_the_end()
        assert me.says.startswith("1 image is left: skipped")

    def test_excluded_and_brought_back(self, start, lab):
        ts = lab()
        me = start(ts)
        me.step.exclude_image()
        me.see(2)
        assert f"{ts.rows[0].image_name} is excluded" in me.panel.message.text.text()
        me.until(lambda: ts.rows[0].excluded)
        me.step.go_back()
        me.see(1)
        me.draw(1)
        me.step.save()
        me.saved()
        assert ts.rows[0].processed and not ts.rows[0].excluded

    def test_other_channels_are_there_but_hidden(self, start, lab):
        me = start(lab(context=True))
        layers = me.panel.viewer.napari.layers
        assert not layers["GFP"].visible
        layers["GFP"].visible = True
        me.until(lambda: me.step.loop.next_up() is not None)
        me.draw(1)
        me.step.save()
        me.see(2)
        assert layers["GFP"].visible  # stays as the user set it

    def test_only_images_asked_for_and_then_back(self, start, lab):
        ts = lab()
        me = start(ts)
        me.panel.label([ts.rows[2].annotation_id], back="train")
        me.see(3)
        assert me.step.save_button.text() == "Save and go back"
        me.draw(1)
        me.step.save()
        me.until(lambda: me.panel.at == "train")
        assert ts.rows[2].processed

    def test_the_keys_work_when_the_step_is_opened_again(self, start, lab):
        """As after adding a model."""
        me = start(lab())
        me.panel.go_to("label")
        me.until(lambda: me.image > 0)
        me.draw(1, 2)
        me.click(1)
        me.key("Delete")
        assert me.count == 1
        me.key("Enter")
        me.see(2)


class TestNothingIsLost:
    @pytest.mark.parametrize("name", ["Cancel", "Save", "Do not save"])
    def test_leaving_asks(self, start, lab, answer, name):
        ts = lab()
        me = start(ts)
        me.draw(1)
        asked = answer(name)
        me.panel.buttons["train"].click()
        assert asked == ["The labels of this image are not saved yet."]
        assert me.panel.at == ("label" if name == "Cancel" else "train")
        assert me.panel.buttons[me.panel.at].isChecked()
        me.panel.io.run(lambda: None, lambda _: None, print).result(5)
        assert ts.rows[0].processed == (name == "Save")
        if name == "Cancel":
            assert me.count == 1
            answer("Do not save")

    def test_nothing_drawn_asks_nothing(self, start, lab, answer):
        me = start(lab())
        asked = answer("Cancel")
        me.panel.buttons["train"].click()
        assert asked == [] and me.panel.at == "train"

    def test_an_image_of_an_earlier_day_is_changed(self, start, lab):
        ts = lab()
        annotate(ts, limit=1)
        me = start(ts)
        me.see(2)
        me.pick(1)
        me.see(1)
        before = me.count
        me.draw(5)
        me.step.save()
        me.see(2)  # and on with what is not labelled
        assert ts.rows[0].n_objects == before + 1

    def test_labels_in_a_layer_of_the_user_are_not_forgotten(self, start, lab):
        me = start(lab())
        me.draw(1)
        me.panel.viewer.napari.add_labels(truth(1), name="mine")
        me.step.save()
        assert me.image == 1 and "in the layer mine too" in me.says
        me.panel.viewer.napari.layers.remove("mine")
        me.step.save()
        me.see(2)

    def test_not_on_omero_yet_is_told(self, start, lab):
        ts = lab()
        ts.lab[1].fail["label"] = 1
        me = start(ts)
        me.draw(1)
        me.step.save()
        me.see(2)
        message = me.panel.message.text
        me.until(lambda: "safe on this computer" in message.text())
        assert me.step.busy_reason().startswith("1 image is not on OMERO yet.")
        assert me.step.progress.text() == (
            "1 image is not on OMERO yet, but safe on this computer"
        )

    def test_a_full_disk_keeps_the_labels_on_screen(self, start, lab, monkeypatch):
        me = start(lab())
        me.draw(1)
        with monkeypatch.context() as patch:
            patch.setattr(loop_module, "write_mask", lambda *_: 1 / 0)
            me.step.save()
        assert me.image == 1 and me.count == 1
        assert "not saved" in me.panel.message.text.text()
        assert me.panel.states["label"].text() == "0 of 4"
        me.step.save()
        me.see(2)

    @pytest.mark.parametrize("what", ["step", "panel"])
    def test_closing_while_everything_is_running(self, start, lab, models, what):
        ts = lab()
        me = start(ts)
        gate, real = threading.Event(), ts.lab[1].upload_label

        def slow(*args, **kwargs):
            assert gate.wait(10)
            return real(*args, **kwargs)

        ts.lab[1].upload_label = slow
        me.draw(1)
        me.step.save()
        me.see(2)
        assert me.step.progress.text() == "Saving 1 image"
        models.gates["outline"] = models.gates["propose"] = threading.Event()
        me.click(1)
        me.step.find_objects()
        threading.Timer(0.2, gate.set).start()
        threading.Timer(0.3, models.close).start()
        if what == "step":
            me.panel.go_home()
        else:
            me.panel.shut_down()
        me.until(lambda: ts.rows[0].processed)
        me.until(lambda: not any(ts.lab[1].tables[ts.table_id]["claimed_by"]))
        assert not me.panel.viewer.napari.layers


class TestColleagues:
    def test_a_colleague_who_saved_first_wins(self, start, lab, tmp_path):
        ts = lab()
        me = start(ts)
        me.until(lambda: me.step.loop.next_up() is not None)
        theirs = reopen(ts, *ts.lab, user="ben", home=tmp_path / "ben")
        theirs.lab = None
        ts.lab[1].tables[ts.table_id]["claimed_by"] = ""
        annotate(theirs)

        def went_on() -> bool:
            if me.image:
                me.draw(1, 2)
                me.step.save()
            return not me.step.next_step.isHidden()

        me.until(went_on)
        assert all(ts.lab[1].tables[ts.table_id]["processed"])
        ts.refresh()  # an image they saved before it was opened here is only left out
        first = {r.label_id for r in theirs.rows if r.label_id}
        assert first and first <= {r.label_id for r in ts.rows}
        assert "on another computer first" in me.panel.message.text.text()
        kept = list((ts.bundle_dir / "annotation_output" / "conflicts").glob("*.tif"))
        assert kept  # what was drawn here

    def test_an_image_a_colleague_has_open(self, start, lab, tmp_path):
        ts = lab(n_images=6)
        theirs = reopen(ts, *ts.lab, user="ben", home=tmp_path / "ben")
        session = theirs.start_session(batch_size=1)
        session.next_batch()
        me = start(ts)
        me.see(2)
        me.pick(1)
        me.until(lambda: "Somebody else" in me.panel.message.text.text())
        me.see(2)

    def test_a_set_that_may_only_be_looked_at(self, start, lab, tmp_path):
        ts = lab()
        annotate(ts, limit=1)
        ts.lab[1].writers = ()
        theirs = reopen(ts, *ts.lab, user="ben", home=tmp_path / "ben")
        me = start(theirs, wait=False)
        assert "not change them" in me.step.hint.text()
        assert me.step.save_button.isHidden()
        me.pick(1)
        me.until(lambda: me.panel.viewer.labels is not None)
        assert me.count == 1 and not me.panel.viewer.labels.editable


class TestModels:
    def test_clicks_become_labels_and_undo_takes_one_back(self, start, lab):
        me = start(lab())
        me.click(1, 2, 2)  # the last one twice
        me.until(lambda: me.count == 2 and not me.step.asking.owed)
        assert np.array_equal(me.labels > 0, np.isin(me.truth, (1, 2)))
        me.panel.viewer.labels.undo()
        assert me.count == 1

    def test_a_click_on_a_label_selects_it_and_delete_removes_it(self, start, lab):
        me = start(lab())
        me.draw(1, 2)
        me.click(1)
        me.key("Delete")
        assert np.array_equal(me.labels > 0, me.truth == 2)

    def test_a_click_beside_the_objects_is_said(self, start, lab):
        me = start(lab())
        me.step.click_on((55, 60))
        me.until(lambda: "finds no object there" in me.says)
        assert me.count == 0

    def test_a_click_never_lands_on_the_next_image(self, start, lab, models):
        models.gates["outline"] = threading.Event()
        me = start(lab())
        me.click(1)
        me.step.skip_image()
        me.see(2)
        models.gates["outline"].set()
        me.panel.compute.run(lambda: None, lambda _: None, print).result(5)
        me.qtbot.wait(50)
        assert me.count == 0

    @pytest.mark.parametrize("what", ["outline", "propose"])
    def test_save_asks_once_while_a_model_works(self, start, lab, models, what):
        models.gates[what] = threading.Event()
        me = start(lab())
        me.draw(1)
        me.click(2) if what == "outline" else me.step.find_objects()
        me.step.save()
        assert me.image == 1 and "still working on this image" in me.says
        me.step.save()
        me.see(2)
        models.gates[what].set()
        me.panel.compute.run(lambda: None, lambda _: None, print).result(5)
        me.qtbot.wait(50)
        assert me.count == 0

    def test_a_whole_image_model_adds_to_what_is_there(self, start, lab):
        me = start(lab())
        me.draw(1)
        before = me.labels == 1
        me.step.find_objects()
        me.until(lambda: me.count == 12)
        assert np.array_equal(me.labels == 1, before)
        assert me.says.startswith("Cellpose 4 added 11 labels.")
        me.panel.viewer.labels.undo()
        assert me.count == 1

    def test_the_model_and_its_settings_are_kept_with_the_set(self, start, lab):
        ts = lab()
        me = start(ts)
        chosen = me.step.model_panel.model
        chosen.setCurrentIndex(chosen.findText("StarDist"))
        me.step.find_objects()
        me.until(lambda: me.count == 12)
        me.panel.viewer.labels.undo()
        me.panel.go_to("label")
        assert me.step.choice.model == "stardist"

    def test_the_history_names_the_models_that_took_part(self, start, lab):
        """Those of which a label is left: not what was removed or undone."""
        ts = lab()
        me = start(ts)
        me.click(1)
        me.until(lambda: me.count == 1)
        me.step.find_objects()
        me.until(lambda: me.count == 12)
        me.step.save()
        me.see(2)
        me.step.find_objects()
        me.until(lambda: me.count == 12)
        me.panel.viewer.labels.undo()
        me.click(1)
        me.until(lambda: me.count == 1)
        me.step.save()
        me.see(3)
        me.draw(5)
        me.click(1)
        me.until(lambda: me.count == 2)
        me.key("Delete")
        me.step.save()
        me.see(4)
        me.saved()
        assert [r.segmented_with for r in ts.rows[:2]] == [f"{SAM}; {CELLPOSE}", SAM]
        assert not ts.rows[2].segmented_with

    def test_going_back_does_not_forget_the_model(self, start, lab):
        ts = lab()
        me = start(ts)
        me.click(1)
        me.until(lambda: me.count == 1)
        me.step.save()
        me.see(2)
        me.step.go_back()
        me.see(1)
        me.draw(5)
        me.step.save()
        me.saved()
        assert ts.rows[0].segmented_with == SAM and ts.rows[0].n_objects == 2

    def test_labels_from_before_a_crash_come_back(self, start, lab):
        ts = lab(local=True)
        path = mask_path(ts.bundle_dir, ts.rows[0].annotation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_mask(path, truth(1), Accepted(1, made_with=CELLPOSE))
        me = start(ts)
        assert me.count == 12
        me.step.save()
        me.saved()
        assert ts.rows[0].segmented_with == CELLPOSE

    def test_without_a_model_there_is_the_brush(self, start, lab, models):
        models.installed.clear()
        me = start(lab())
        assert me.panel.viewer.labels.mode == "paint"
        assert me.step.click.isHidden() and me.step.find.isHidden()
        assert not me.step.install.isHidden()

    def test_micro_sam_that_keeps_failing_keeps_the_labels(self, start, lab, models):
        me = start(lab())
        me.click(1)
        me.until(lambda: me.count == 1)
        models.fails["outline"] = 2 * [ModelError("micro-SAM stopped.", "killed")]
        me.click(2)
        message = me.panel.message.text
        me.until(lambda: "micro-SAM stopped" in message.text())
        assert me.count == 1
        me.click(2)  # starts it again
        me.until(lambda: me.count == 2)

    def test_a_tool_of_napari_turns_clicking_off(self, start, lab):
        me = start(lab())
        assert me.step.click.isChecked()
        me.panel.viewer.labels.mode = "paint"
        assert not me.step.click.isChecked()
        me.step.click.click()
        assert me.panel.viewer.labels.mode == "pan_zoom"

    def test_a_box_and_points_that_correct_it(self, start, lab, models):
        me = start(lab())
        me.step.box.click()
        y, x = CENTRES[0]
        me.step.box_around((y - 4, x - 4, y + 4, x + 4))
        me.until(lambda: me.count == 1)
        assert np.array_equal(me.labels > 0, me.truth == 1)
        layers = me.panel.viewer.napari.layers
        assert len(layers["Box"].data) == 1
        me.step.refine([CENTRES[1]], True)
        me.until(lambda: np.array_equal(me.labels == 1, np.isin(me.truth, (1, 2))))
        me.step.refine([CENTRES[1]], False)
        me.until(lambda: np.array_equal(me.labels > 0, me.truth == 1))
        assert [p[2] for p in models.prompts[-1].points] == [True, False]
        assert len(layers["Points"].data) == 2 and me.count == 1
        me.panel.viewer.labels.undo()
        assert np.array_equal(me.labels > 0, np.isin(me.truth, (1, 2)))

    def test_a_lasso_and_a_line_and_a_line_that_corrects(self, start, lab, models):
        me = start(lab())
        (y, x), (y2, x2) = CENTRES[0], CENTRES[1]
        around = [
            (y - 20, x - 20),
            (y - 20, x + 20),
            (y + 25, x + 20),
            (y + 25, x - 20),
        ]
        me.step._ask(Prompt.drawn_around(around))
        me.until(lambda: me.count == 1)
        assert np.array_equal(me.labels > 0, me.truth == 1)
        assert len(models.prompts[-1].around) == 4
        shown = me.panel.viewer.napari.layers["Box"]
        assert list(shown.shape_type) == ["polygon"]  # what was drawn, not its box

        me.step.line_across([(y2 - 8, x2 - 8), (y2 + 8, x2 + 8)])
        me.until(lambda: me.count == 2)
        assert np.array_equal(me.labels == 2, me.truth == 2)
        points = models.prompts[-1].points
        assert len(points) > 2 and all(p[2] for p in points)
        (y3, x3) = CENTRES[2]
        me.step.refine(points_along([(y3, x3 - 5), (y3, x3 + 5)], SHAPE), True)
        me.until(lambda: np.array_equal(me.labels == 2, np.isin(me.truth, (2, 3))))

    def test_the_hint_names_the_keys_of_the_tool(self, start, lab):
        me = start(lab())
        keys = lambda: [  # noqa: E731
            x.text()
            for x in me.step.hint.findChildren(QLabel)
            if x.property("role") == "key"
        ]
        assert keys() == ["Shift+click", "Ctrl+click", "Del", "Enter"]
        assert "Click on one" in me.step.hint.text()
        me.step.use_tool("lasso")
        assert "closely" in me.step.hint.text()
        me.step.use_tool("draw")
        me.until(lambda: keys() == ["M", "Del", "Ctrl+Z", "Enter"])

    def test_a_line_is_points_spread_evenly_the_middle_one_first(self):
        points = points_along([(10, 10), (10, 10), (10, 50), (40, 50)], (160, 240))
        assert points[0] == (10.0, 45.0) and len(points) == 11
        assert set(points) >= {(10.0, 10.0), (40.0, 50.0)}
        steps = np.abs(np.diff(sorted(points), axis=0)).sum(axis=1)
        assert np.allclose(steps, 7)
        long = points_along([(0, 0), (0, 5000)], (6000, 6000))
        assert len(long) == 16  # more would not help micro-SAM

    def test_a_drawn_label_can_be_corrected_with_a_click(self, start, lab, models):
        me = start(lab())
        me.step.refine([CENTRES[1]], True)
        assert "Click on the label" in me.says and not models.prompts
        me.draw(1)
        me.click(1)
        me.step.refine([CENTRES[1]], True)
        me.until(lambda: np.array_equal(me.labels > 0, np.isin(me.truth, (1, 2))))
        assert models.prompts[-1].box is not None

    def test_models_are_compared_before_one_is_used(self, start, lab):
        me = start(lab())
        me.draw(1, 2)
        me.step.compare_button.click()
        compare = me.step.compare
        assert me.step.list.isHidden() and me.step.find.isHidden()
        items = [compare.list.topLevelItem(i) for i in range(3)]
        compare.run.click()
        me.until(lambda: all(i.text(1) == "12" for i in items))
        assert [i.text(2) for i in items] == 3 * ["2 of 2"]
        assert me.count == 2  # only shown
        compare.list.setCurrentItem(items[2])
        layers = me.panel.viewer.napari.layers
        shown = [x.name for x in layers if x.metadata.get("found") and x.visible]
        assert shown == [items[2].text(0)]
        compare.take.click()
        assert me.count == 12 and me.step.compare is None
        assert not [x for x in layers if x.metadata.get("found")]
        assert me.step.model_panel.model.currentText() == shown[0]
        assert not me.step.find.isHidden() and not me.step.list.isHidden()

    def test_compared_with_the_settings_that_are_used(self, start, lab, models):
        ran, propose = [], models.propose
        models.propose = lambda m, p, params: ran.append(params) or propose(m, p, {})
        me = start(lab())
        panel = me.step.model_panel
        panel._rows.findChildren(QDoubleSpinBox)[0].setValue(85)
        chosen = panel.choice().params
        assert 85 in chosen.values()
        me.step.compare_button.click()
        compare = me.step.compare
        compare.run.click()
        me.until(lambda: not compare._waiting)
        compare.list.setCurrentItem(compare.list.topLevelItem(0))
        compare.take.click()
        assert ran[0] == panel.choice().params == chosen

    def test_compare_is_closed_while_models_work(self, start, lab, models):
        models.gates["propose"] = threading.Event()
        me = start(lab())
        me.step.compare_button.click()
        me.step.compare.run.click()
        me.qtbot.wait(50)
        me.step.compare.close_button.click()
        models.gates["propose"].set()
        me.step.find_objects()
        me.until(lambda: me.count == 12)
        layers = me.panel.viewer.napari.layers
        assert not [x for x in layers if x.metadata.get("found")]

    def test_leaving_an_image_while_a_model_works(self, start, lab, models):
        models.gates["propose"] = threading.Event()
        me = start(lab())
        me.until(lambda: me.step.loop.next_up() is not None)
        me.step.find_objects()
        me.step.skip_image()
        me.see(2)
        models.gates["propose"].set()
        me.step.find.click()
        me.until(lambda: me.count == 12)
        assert me.step.find.isEnabled() and "Check them" in me.says

    def test_another_micro_sam_while_a_model_works(self, start, lab, models):
        models.gates["propose"] = threading.Event()
        me = start(lab())
        me.step.find_objects()
        me.qtbot.wait(50)
        me.step.asking.use("hvit_l_cells")
        models.gates["propose"].set()
        me.until(lambda: me.count == 12)
        assert me.step.find.isEnabled()

    def test_what_was_undone_is_not_another_object(self, start, lab, models):
        ts = lab()
        me = start(ts)
        me.click(1)
        me.until(lambda: me.count == 1)
        me.panel.viewer.labels.undo()
        me.click(7)
        me.until(lambda: me.count == 1)
        me.panel.viewer.labels.undo()
        me.panel.viewer.labels.selected_label = 1
        me.step.draw.click()
        viewer.new_label(me.panel.viewer.labels)
        number = me.panel.viewer.labels.selected_label
        me.panel.viewer.labels.data_setitem(np.nonzero(me.truth == 6), number)
        assert number == 3
        me.step.save()
        me.see(2)
        me.saved()
        assert ts.rows[0].segmented_with is None  # by hand

    def test_a_label_larger_than_what_micro_sam_sees(self):
        labels = np.zeros((40, 100), np.uint32)
        labels[10:30, 10:80] = 1
        layer = Labels(labels)
        mask = np.zeros(labels.shape, bool)
        mask[10:30, 40:90] = True
        seen = slice(0, 40), slice(40, 100)
        viewer.change_object(layer, 1, mask, [(20, 85)], seen)
        assert layer.data[20, 10:90].all() and (layer.data > 0).sum() == 20 * 80


class TestOmeroGoesAway:
    def test_a_login_that_ended_is_asked_for_and_all_goes_on(
        self, start, lab, panel, monkeypatch
    ):
        new, asked = object(), []

        def ensure(conn):
            if conn is not new:
                raise SessionEnded("its session has ended")

        ts = lab()
        panel.server = "ada @ omero.example"
        me = start(ts)
        me.until(lambda: me.step.loop.next_up() is not None)
        monkeypatch.setattr(trainingset, "ensure_connected", ensure)
        monkeypatch.setattr(loop_module, "enter_group_of", lambda *_: None)
        monkeypatch.setattr(panel, "log_in", lambda *a: asked.append(a))
        saved = 0

        def out_of_images() -> bool:
            nonlocal saved
            if me.image:
                me.draw(1)
                me.step.save()
                saved += 1
            return me.step.next_step.text() == "Log in"

        me.until(out_of_images)
        assert f"{saved} images are not on OMERO yet" in me.step.progress.text()
        me.step.next_step.click()
        assert asked == [(None, "omero.example", "ada")]

        panel.set_connection(None, "bo @ omero.example")
        assert "belong to ada @ omero.example" in panel.message.text.text()
        assert not ts.lab[1].labels
        panel.set_connection(new, "ada @ omero.example")
        me.until(lambda: me.image > 0)
        me.saved()
        assert len(ts.lab[1].labels) == saved
        assert "safe" not in me.step.progress.text()
        panel.conn = None

    def test_the_first_image_can_be_tried_again(self, start, lab, monkeypatch):
        ts = lab()
        with monkeypatch.context() as patch:
            patch.setattr(ts, "start_session", lambda **_: 1 / 0)
            me = start(ts, wait=False)
            me.until(lambda: me.step.next_step.text() == "Try again")
        me.step.next_step.click()
        me.see(1)
