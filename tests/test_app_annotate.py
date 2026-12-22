"""The annotate screen on the fakes: its keys and the mouse, with made-up models."""

import os
import threading
import time

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QLabel, QMessageBox  # noqa: E402

from omero_annotate_ai import claims, trainingset  # noqa: E402
from omero_annotate_ai.app import annotate_page as module  # noqa: E402
from omero_annotate_ai.app import asking, outlining, places, second_look  # noqa: E402
from omero_annotate_ai.app import loop as loop_module  # noqa: E402
from omero_annotate_ai.app.annotate_page import AnnotatePage  # noqa: E402
from omero_annotate_ai.app.model_choice import ModelChoice  # noqa: E402
from omero_annotate_ai.app.models import ModelError, defaults, describe  # noqa: E402
from omero_annotate_ai.app.second_look import Place  # noqa: E402
from omero_annotate_ai.app.similar import Suggestion  # noqa: E402
from omero_annotate_ai.app.tiles import nearest  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.bundle import (  # noqa: E402
    Accepted,
    beside,
    mask_path,
    write_mask,
)
from omero_annotate_ai.errors import SessionEnded  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.fakes import annotate as annotate_all  # noqa: E402
from tests.fakes import create_set, omero_set, reopen  # noqa: E402
from tests.test_app_canvas import ALT, Mouse  # noqa: E402
from tests.test_functional_workflow import make_config  # noqa: E402

pytestmark = pytest.mark.napari
on_canvas = pytest.mark.canvas

SHAPE = (160, 240)
CENTRES = [(y, x) for y in (30, 80, 130) for x in (30, 90, 150, 210)]
KEY = Qt.Key
CELLPOSE = describe("cellpose4", defaults("cellpose4")) + " version=1"
SAM = "microsam:hvit_t_cells version=1"


def truth(image: int) -> np.ndarray:
    """The objects of an image: discs, a little different in each."""
    ys, xs = np.indices(SHAPE)
    labels = np.zeros(SHAPE, np.uint32)
    for i, (y, x) in enumerate(CENTRES, start=1):
        labels[(ys - y - image) ** 2 + (xs - x) ** 2 <= (13 + i % 4) ** 2] = i
    return labels


def picture(image: int) -> np.ndarray:
    noise = np.random.default_rng(image).integers(0, 40, SHAPE)
    # The first pixel says which image it is.
    pixels = (200 + 900 * (truth(image) > 0) + noise).astype(np.uint16)
    pixels[0, 0] = image
    return pixels


class FakeModels:
    """What :class:`ModelWorkers` does, on the discs of :func:`truth`."""

    def __init__(self, *installed: str) -> None:
        self.installed = installed
        self.images: dict[str, int] = {}  # embedded: key -> image
        self.embedded: list[str] = []
        self.prompts: list = []
        self.proposals: list = []
        self.gates: dict[str, threading.Event] = {}  # a call waits for its gate
        self.fails: dict[str, list[Exception]] = {}  # raised by the next calls
        self.running: list[str] = []
        self.stopped: list[str] = []
        self.delay = 0.0
        self.answer: np.ndarray | None = None  # this, whatever is asked
        self.starting = ""
        self.threads: set[str] = set()

    def available(self, model: str) -> bool:
        return model in self.installed

    def _call(self, name: str) -> None:
        self.threads.add(threading.current_thread().name)
        self.running.append(name)
        if name in self.gates:
            assert self.gates[name].wait(10)
        if self.fails.get(name):
            raise self.fails[name].pop(0)

    def embed(self, key, pixels, path, model, tile) -> None:
        self._call("embed")
        self.images[key] = int(pixels[0, 0])
        self.embedded.append(key)

    def outline(self, key, prompt) -> np.ndarray:
        self._call("outline")
        time.sleep(self.delay)
        self.prompts.append((key, prompt))
        if self.answer is not None:
            return self.answer.copy()
        labels = truth(self.images[key])
        if prompt.box is not None:
            y0, x0, y1, x1 = (int(v) for v in prompt.box)
            part = labels[y0:y1, x0:x1]
            return (
                (labels == np.bincount(part[part > 0]).argmax())
                if part.any()
                else (labels < 0)
            )
        inside = [int(labels[int(y), int(x)]) for y, x, _ in prompt.points]
        return (labels == inside[0]) if inside[0] else labels < 0

    def propose(self, model, pixels, params) -> np.ndarray:
        self._call("propose")
        self.proposals.append((model, dict(params)))
        return truth(int(pixels[0, 0]))

    def made_with(self, model, params) -> str:
        assert self.running, "It did nothing yet"
        return f"{describe(model, params)} version=1"

    def stop(self, model) -> None:
        """The call that hangs fails, as when its process ends."""
        self.stopped.append(model)
        for name, gate in self.gates.items():
            self.fails[name] = [ModelError(f"{model} stopped")]
            gate.set()

    def close(self) -> None:
        for gate in self.gates.values():
            gate.set()


class Someone:
    """A person at the screen: moves the mouse, clicks and presses keys."""

    def __init__(self, qtbot, window, page) -> None:
        self.qtbot, self.window = qtbot, window
        self.go_to(page)

    def go_to(self, page) -> None:
        """Another annotate screen in the same window."""
        assert isinstance(page, AnnotatePage)
        self.page, self.mouse = page, Mouse(page.canvas)

    def right_click(self, y: float, x: float) -> None:
        self.mouse.press(self.at(y, x), Qt.MouseButton.RightButton)
        self.mouse.release(self.at(y, x))

    def key(self, key, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        QTest.keyClick(self.page.canvas.focusProxy(), key, modifiers)

    def undo(self) -> None:
        self.key(KEY.Key_Z, Qt.KeyboardModifier.ControlModifier)

    def at(self, y, x):
        return self.page.canvas.to_widget(y, x)

    def hover(self, y, x) -> None:
        self.mouse.move(self.at(y, x))

    def click(self, y, x, modifiers=Qt.KeyboardModifier.NoModifier) -> None:
        self.mouse.click(self.at(y, x), modifiers)

    def until(self, check) -> None:
        self.qtbot.waitUntil(check, timeout=8000)

    @property
    def labels(self) -> np.ndarray:
        return self.page.objects.labels

    @property
    def count(self) -> int:
        return self.page.objects.count

    @property
    def image(self) -> int:
        """The image on screen: 1 is the set's first; 0: none."""
        image = self.page.image
        ids = [row.annotation_id for row in self.page.ts.rows]
        return 0 if image is None else 1 + ids.index(image.annotation_id)

    @property
    def truth(self) -> np.ndarray:
        return truth(int(self.page.image.pixels[0, 0]))

    def wait_image(self, number=None) -> None:
        self.until(lambda: self.image == number if number else self.image > 0)

    def wait_ready(self) -> None:
        self.until(lambda: self.page.asking.is_read((1, 1)))

    @property
    def says(self) -> str:
        """What stands next to the number of objects."""
        return self.page.status.text() if self.page.status.isVisible() else ""

    def outline(self, *numbers: int) -> None:
        """Keep these objects as they are, without the mouse."""
        for number in numbers:
            self.page._keep(self.truth == number)

    def rest(self) -> None:
        """Long enough to read what Accept asks."""
        self.settle(int(1000 * module.BURST_SECONDS) + 50)

    def settle(self, milliseconds=120) -> None:
        self.qtbot.wait(milliseconds)


def make_set(tmp_path, n_images=4, local=False, context=False):
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    if local:
        config.storage = "local"
    for i in source.arrays:
        channels = (
            [picture(i), np.full(SHAPE, 5, np.uint16)] if context else [picture(i)]
        )
        source.arrays[i] = np.stack(channels)[None, :, None]
    if context:
        config.display.context_channels = [1]
        config.display.context_channel_names = ["GFP"]
    return create_set(config, source, omero, tmp_path / "home"), source, omero


def answer_with(monkeypatch, name) -> list[str]:
    """Press this button in the next questions; what they asked."""
    asked = []

    def choose(box):
        asked.append(box.text())
        button = next(b for b in box.buttons() if b.text() == name)
        monkeypatch.setattr(QMessageBox, "clickedButton", lambda _: button)

    monkeypatch.setattr(QMessageBox, "exec", choose)
    return asked


@pytest.fixture
def start(qtbot, tmp_path, monkeypatch):
    """Opens the annotate screen: ``start(models, ts=None, **what annotate takes)``."""
    windows = []
    close = QMessageBox.StandardButton.Close
    monkeypatch.setattr(QMessageBox, "question", lambda *_: close)

    def open_page(models=None, ts=None, wait=True, **kwargs) -> Someone:
        models = models if models is not None else FakeModels("microsam")
        if ts is None:
            ts, _, _ = make_set(tmp_path)
        window = MainWindow(home=tmp_path / "home", models=models)
        windows.append(window)
        qtbot.addWidget(window)
        window.show()
        qtbot.waitExposed(window)
        window.annotate(ts, **kwargs)
        someone = Someone(qtbot, window, window.page)
        if wait:
            someone.wait_image()
        someone.settle(20)
        return someone

    yield open_page
    for window in windows:
        window.models.close()
        window.close()


@on_canvas
class TestClicking:
    def test_hover_then_click_keeps_exactly_the_hovered_outline(self, start):
        me = start()
        me.wait_ready()
        me.hover(31, 31)
        me.until(lambda: me.page._outline is not None)
        hovered = me.page._outline.copy()
        me.click(31, 31)
        assert me.count == 1  # at once: nothing is asked again
        assert np.array_equal(me.labels > 0, hovered)
        assert np.array_equal(hovered, me.truth == 1)

    def test_a_click_before_the_outline_is_there_is_kept(self, start):
        me = start()
        me.wait_ready()
        for y, x in CENTRES:  # faster than any hover
            me.click(y + 1, x)
        me.until(lambda: me.count == len(CENTRES))
        assert np.array_equal(me.labels > 0, me.truth > 0)

    def test_clicking_twice_keeps_one_object(self, start):
        me = start()
        me.wait_ready()
        me.click(31, 31)
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.settle()
        assert me.count == 1

    def test_clicks_while_the_image_is_prepared_are_answered_then(self, start):
        models = FakeModels("microsam")
        models.gates["embed"] = threading.Event()
        me = start(models)
        me.until(lambda: "Preparing this image for clicking" in me.says)
        me.hover(31, 31)
        me.click(31, 31)
        me.click(81, 90)
        assert "2 clicks" in me.says
        assert me.count == 0
        models.gates["embed"].set()
        me.until(lambda: me.count == 2)
        assert me.says == ""

    def test_fifty_moves_during_one_slow_call_give_two_calls(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.wait_ready()
        me.settle(asking.REST_MS + 100)  # the next image is prepared
        models.gates["outline"] = threading.Event()
        me.hover(20, 20)
        me.until(lambda: "outline" in models.running)
        for i in range(50):
            me.hover(22 + i % 9, 24 + i // 5)
            me.settle(2)
        me.settle(outlining.HOVER_MS + 20)
        models.gates.pop("outline").set()
        me.until(lambda: me.page._outline is not None)
        me.settle()
        assert models.running.count("outline") == 2
        assert models.prompts[-1][1].points == ((26.0, 33.0, True),) or (
            models.prompts[-1][1].points == ((26, 33, True),)
        )

    def test_alt_click_cuts(self, start):
        me = start()
        me.wait_ready()
        me.key(KEY.Key_B)
        me.page.canvas.set_brush_size(60)
        me.click(31, 60)  # paints over the first two objects
        me.key(KEY.Key_S)
        before = me.labels.copy()
        me.click(31, 42, ALT)
        me.until(lambda: not np.array_equal(me.labels, before))
        gone = (before > 0) & (me.labels == 0)
        assert np.array_equal(gone, (before > 0) & (me.truth == 1))
        me.undo()
        assert np.array_equal(me.labels, before)

    def test_alt_click_never_cuts_the_whole_object(self, start):
        me = start()
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.click(31, 38, ALT)  # one object to the model, whatever the click
        me.until(lambda: "one object" in me.says)
        assert np.array_equal(me.labels > 0, me.truth == 1)

    def test_alt_click_beside_an_object_does_nothing(self, start):
        me = start()
        me.wait_ready()
        me.click(31, 31, ALT)
        me.settle()
        assert me.count == 0 and not me.page.objects.can_undo

    def test_dragging_a_box_outlines_what_is_in_it(self, start):
        me = start()
        me.wait_ready()
        me.mouse.drag(me.at(12, 12), me.at(30, 30), me.at(50, 48))
        me.until(lambda: me.count == 1)
        assert np.array_equal(me.labels > 0, me.truth == 1)

    def test_nothing_there_is_said(self, start):
        me = start()
        me.wait_ready()
        me.click(55, 60)
        me.until(lambda: "finds no object" in me.says)
        assert me.count == 0

    def test_selecting_editing_and_deleting(self, start):
        me = start()
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        assert not me.page.popup.isVisible()
        me.click(31, 31)
        assert me.page.popup.isVisible()
        size = me.labels.astype(bool).sum()
        me.key(KEY.Key_B)  # extends the selected object
        me.click(31, 48)
        assert me.count == 1 and me.labels.astype(bool).sum() > size
        me.key(KEY.Key_S)
        me.key(KEY.Key_Delete)
        assert me.count == 0 and not me.page.popup.isVisible()
        me.undo()
        assert me.count == 1

    def test_a_slow_computer_gets_outlines_on_a_click(self, start, monkeypatch):
        monkeypatch.setattr(asking, "SLOW_SECONDS", 0.01)
        monkeypatch.setattr(asking, "FAST_SECONDS", 0.0)
        models = FakeModels("microsam")
        models.delay = 0.02
        me = start(models)
        me.wait_ready()
        for i in range(asking.SAMPLES):
            me.hover(24 + i, 30)
            me.until(lambda i=i: len(models.prompts) > i)
        me.until(lambda: "click again to keep it" in me.says)
        me.click(81, 90)
        me.until(lambda: me.page._outline is not None)
        assert me.count == 0
        me.hover(140, 200)
        assert me.page._outline is not None  # stays until it is kept
        me.click(81, 90)
        assert me.count == 1
        assert me.says == ""  # said once


@on_canvas
class TestAnswersAndImages:
    def test_a_late_outline_never_shows_on_the_next_image(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.wait_ready()
        me.outline(1)
        models.gates["outline"] = gate = threading.Event()
        me.hover(81, 90)
        me.until(lambda: "outline" in models.running)
        me.key(KEY.Key_N)
        me.wait_image(2)
        gate.set()
        me.settle(200)
        assert me.count == 0 and me.page._outline is None

    def test_a_click_for_a_skipped_image_never_lands_on_the_next(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.wait_ready()
        models.gates["outline"] = gate = threading.Event()
        me.click(31, 31)
        me.click(81, 90)
        me.key(KEY.Key_N, Qt.KeyboardModifier.ShiftModifier)
        me.wait_image(2)
        gate.set()
        me.settle(200)
        assert me.count == 0

    def test_accept_waits_for_an_object_just_clicked(self, start, tmp_path):
        ts, source, _ = make_set(tmp_path)
        models = FakeModels("microsam")
        me = start(models, ts)
        me.wait_ready()
        models.gates["outline"] = threading.Event()
        me.click(31, 31)
        me.key(KEY.Key_N)
        me.settle()
        assert me.image == 1 and "as soon as your click is answered" in me.says
        models.gates["outline"].set()
        me.wait_image(2)
        me.until(lambda: ts.rows[0].processed)
        assert ts.rows[0].n_objects == 1

    def test_an_image_shows_before_it_is_prepared(self, start):
        models = FakeModels("microsam")
        models.gates["embed"] = threading.Event()
        me = start(models)
        assert me.image == 1 and not me.page.cover.isVisible()
        me.key(KEY.Key_B)
        me.click(31, 31)
        assert me.count == 1

    def test_the_next_image_is_prepared_meanwhile(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.until(lambda: len(models.embedded) == 2)
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.key(KEY.Key_N)
        me.wait_image(2)
        assert me.page.asking.is_read((1, 1))  # no waiting at all

    def test_models_run_on_the_compute_thread_only(self, start):
        models = FakeModels("microsam", "cellpose4")
        me = start(models)
        me.wait_ready()
        me.click(31, 31)
        me.key(KEY.Key_C)
        me.until(lambda: me.count == len(CENTRES))
        assert {name.rsplit("_", 1)[0] for name in models.threads} == {"oai-compute"}


@on_canvas
class TestProposals:
    def test_c_adds_and_one_undo_removes(self, start):
        me = start(FakeModels("microsam", "cellpose4"))
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.key(KEY.Key_C)
        me.until(lambda: me.count == len(CENTRES))
        me.undo()
        assert me.count == 1

    def test_segmented_with_only_names_what_was_used(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        me = start(FakeModels("microsam", "cellpose4"), ts)
        me.wait_ready()
        me.key(KEY.Key_C)
        me.until(lambda: me.count == len(CENTRES))
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.wait_ready()
        me.key(KEY.Key_C)
        me.until(lambda: me.count == len(CENTRES))
        me.undo()  # not used after all
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.key(KEY.Key_Escape)  # no suggestions
        me.key(KEY.Key_N)
        me.wait_image(3)
        me.until(lambda: sum(r.processed for r in ts.rows) == 2)
        first, second = ts.rows[0], ts.rows[1]
        assert first.segmented_with == CELLPOSE
        assert second.segmented_with == SAM

    def test_runs_on_every_new_image_and_is_remembered(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        me = start(FakeModels("microsam", "cellpose4", "stardist"), ts)
        me.page.find_more.click()
        panel = me.page.panel
        panel.model.setCurrentIndex(1)
        panel._read["prob_thresh"].__self__.setValue(0.3)
        panel.every.setChecked(True)
        panel.close()
        assert me.page.find.text() == "StarDist"
        me.key(KEY.Key_B)
        me.click(31, 31)
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.until(lambda: me.count == len(CENTRES))
        assert me.window.models.proposals == [("stardist", {"prob_thresh": 0.3})]
        me.window.go_home()
        me.window.annotate(ts)
        choice = me.window.page.choice
        assert choice == ModelChoice("stardist", {"prob_thresh": 0.3}, True)

    def test_accept_waits_while_the_model_looks(self, start):
        models = FakeModels("microsam", "cellpose4")
        models.gates["propose"] = threading.Event()
        me = start(models)
        me.outline(1)
        me.key(KEY.Key_C)
        me.key(KEY.Key_N)
        assert me.image == 1 and "still looking" in me.says
        models.gates["propose"].set()
        me.until(lambda: me.count == len(CENTRES))
        assert me.says == ""

    @pytest.mark.parametrize("what", ["propose", "outline"])
    def test_accept_goes_on_without_a_model_that_never_answers(
        self, start, monkeypatch, what
    ):
        models = FakeModels("microsam", "cellpose4")
        me = start(models)
        me.wait_ready()
        me.outline(1)
        models.gates[what] = threading.Event()
        if what == "propose":
            me.key(KEY.Key_C)
        else:
            me.click(81, 90)
        me.key(KEY.Key_N)
        me.rest()
        me.key(KEY.Key_N)
        assert me.image == 1 and "go on without" not in me.says and not models.stopped
        monkeypatch.setattr(outlining, "PATIENCE_SECONDS", 0.1)
        me.rest()
        me.until(lambda: "Accept again to go on without" in me.says)
        me.key(KEY.Key_N)
        assert models.stopped == ["cellpose4" if what == "propose" else "microsam"]
        me.wait_image(2)
        me.wait_ready()
        me.settle(200)
        assert me.count == 0 and not me.window.message.isVisible()
        me.click(31, 31)  # and it answers again
        me.until(lambda: me.count == 1)
        me.key(KEY.Key_N)
        me.wait_image(3)

    def test_a_proposal_for_an_earlier_image_is_dropped(self, start):
        models = FakeModels("microsam", "cellpose4")
        models.gates["propose"] = threading.Event()
        me = start(models)
        me.wait_ready()
        me.key(KEY.Key_B)
        me.click(31, 31)
        me.key(KEY.Key_C)
        me.until(lambda: "looking for objects" in me.says)
        me.key(KEY.Key_N, Qt.KeyboardModifier.ShiftModifier)
        me.wait_image(2)
        models.gates["propose"].set()
        me.settle(200)
        assert me.count == 0


@on_canvas
class TestWhatWasUsed:
    """What the set's history says about each image."""

    def accept(self, me) -> None:
        me.key(KEY.Key_Escape)  # no suggestions
        me.page._save()

    def made_with(self, me, number=1) -> list[str]:
        ts, unit = me.page.ts, me.page.ts.rows[number - 1].annotation_id
        me.until(lambda: not me.page.loop.n_unsaved)
        return [e.made_with for e in ts.history.of(unit) if e.action != "checked"]

    def paint(self, me, y, x) -> None:
        me.key(KEY.Key_Escape)
        me.key(KEY.Key_B)
        me.click(y, x)
        me.key(KEY.Key_S)

    def test_an_outline_changed_by_hand_is_still_the_models(self, start):
        me = start()
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.click(31, 31)  # select it
        me.key(KEY.Key_B)
        me.click(31, 46)  # and extend it
        assert me.count == 1
        self.accept(me)
        assert self.made_with(me) == [SAM]

    def test_by_hand_when_nothing_of_a_model_is_left(self, start):
        me = start(FakeModels("microsam", "cellpose4"))
        me.wait_ready()
        me.key(KEY.Key_C)
        me.until(lambda: me.count == len(CENTRES))
        me.undo()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        me.right_click(31, 31)
        self.paint(me, 55, 60)
        assert me.count == 1
        self.accept(me)
        assert self.made_with(me) == ["by hand"]

    def test_every_model_once(self, start):
        me = start(FakeModels("microsam", "cellpose4"))
        me.wait_ready()
        for y, x in CENTRES[:2]:
            me.click(y, x)
        me.until(lambda: me.count == 2)
        me.key(KEY.Key_C)
        me.until(lambda: me.count == len(CENTRES))
        self.accept(me)
        assert self.made_with(me) == [f"{SAM}; {CELLPOSE}"]

    def test_going_back_does_not_forget_it(self, start):
        me = start()
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        self.accept(me)
        me.wait_image(2)
        me.key(KEY.Key_P)
        me.wait_image(1)
        self.paint(me, 55, 60)
        self.accept(me)
        assert self.made_with(me)[-1] == SAM

    def test_a_number_used_again_is_not_the_models(self, start):
        me = start()
        me.wait_ready()
        self.paint(me, 55, 60)
        me.click(31, 31)
        me.until(lambda: me.count == 2)
        me.right_click(31, 31)
        self.accept(me)
        me.wait_image(2)
        me.key(KEY.Key_P)
        me.wait_image(1)
        self.paint(me, 105, 60)  # gets the number of the one that was removed
        assert me.count == 2
        self.accept(me)
        assert self.made_with(me)[-1] == "by hand"

    def test_outlines_from_before_a_crash(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, local=True)
        path = mask_path(ts.bundle_dir, ts.rows[0].annotation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_mask(path, truth(1), Accepted(1, made_with=CELLPOSE))
        me = start(ts=ts)
        me.wait_ready()
        me.right_click(31, 31)
        self.accept(me)
        assert self.made_with(me) == [CELLPOSE]


@on_canvas
class TestHistory:
    def open(self, me):
        me.page.panel = None
        me.page.open_history()
        me.until(lambda: me.page.panel is not None)
        return me.page.panel

    def test_a_check_is_recorded_and_adds_no_model(self, start, tmp_path):
        ts, _, omero = make_set(tmp_path, n_images=1)
        annotate_all(ts)
        me = start(ts=ts, review=True)
        me.page.accept()
        me.until(lambda: not me.page.loop.n_unsaved)
        *_, last = ts.history.of(ts.rows[0].annotation_id)
        assert last.action == "checked" and not last.made_with
        assert omero.calls["label"] == 1

    def test_back_to_earlier_outlines(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, n_images=1)
        annotate_all(ts)
        unit = ts.rows[0].annotation_id
        me = start(ts=ts, review=True)
        assert not self.open(me).buttons  # nothing to go back to
        before = me.labels.copy()
        me.page.panel.close()
        me.page._remove(int(before.max()))
        me.page._save()
        me.until(lambda: len(ts.history.of(unit)) == 2)

        me.window.annotate(ts, review=True)
        me.go_to(me.window.page)
        me.wait_image(1)
        changed = me.labels.copy()
        panel = self.open(me)
        assert "first drawn by tester" in panel.text.text()
        assert len(panel.buttons) == 1
        panel.buttons[0].click()
        me.until(lambda: "earlier outlines" in me.says)
        assert np.array_equal(me.labels, before)
        me.page.undo()
        assert np.array_equal(me.labels, changed)
        me.page.redo()
        me.page._save()
        me.until(lambda: len(ts.history.of(unit)) == 3)
        assert np.array_equal(ts.saved_mask(ts.rows[0]), before)
        assert [e.action for e in ts.history.of(unit)] == [
            "drawn",
            "changed",
            "changed",
        ]

    def test_back_to_outlines_that_were_not_saved(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, n_images=1)
        annotate_all(ts)
        row = ts.rows[0]
        lost = ts.saved_mask(row).copy()
        lost[lost == lost.max()] = 0
        about = Accepted(1)
        write_mask(
            beside(ts.bundle_dir, "conflicts", row.annotation_id, about), lost, about
        )
        me = start(ts=ts, review=True)
        panel = self.open(me)
        assert "not saved" in panel.findChildren(QLabel)[1].text().lower()
        panel.buttons[0].click()
        me.until(lambda: "earlier outlines" in me.says)
        assert np.array_equal(me.labels, lost)

    def test_names_are_shown_as_typed(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, n_images=1)
        ts.rows[0].image_name = "<img src=x>"
        me = start(ts=ts)
        assert me.page.file.text() == "<img src=x>"
        for label in (me.page.file, me.page.name, me.page.status, me.page.cover_text):
            assert label.textFormat() == Qt.TextFormat.PlainText


@on_canvas
class TestSuggestions:
    def outline_three(self, me) -> None:
        me.wait_ready()
        for i, (y, x) in enumerate(CENTRES[:3], start=1):
            me.click(y + 2, x)
            me.until(lambda i=i: me.count == i)

    def test_three_clicks_then_f_outlines_all(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        me = start(ts=ts)
        self.outline_three(me)
        me.until(lambda: len(me.page._waiting) == 9)
        assert me.count == 3  # nothing is kept unasked
        assert me.page.keep_button.isVisible()
        me.key(KEY.Key_F)
        assert me.count == 12 and not me.page._waiting
        assert np.array_equal(me.labels > 0, me.truth > 0)
        me.undo()
        assert me.count == 3 and len(me.page._waiting) == 9  # and they are back
        me.key(KEY.Key_F)
        me.key(KEY.Key_N)
        me.until(lambda: ts.rows[0].processed)
        assert ts.rows[0].segmented_with == SAM

    def test_the_next_image_opens_with_suggestions(self, start):
        me = start()
        self.outline_three(me)
        me.until(lambda: len(me.page._waiting) == 9)
        me.key(KEY.Key_F)
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.until(lambda: len(me.page._waiting) == 12)
        me.settle(asking.REST_MS + 300)  # the third is prepared while they look at it
        me.key(KEY.Key_F)
        me.key(KEY.Key_N)
        me.wait_image(3)
        assert len(me.page._waiting) == 12  # at once
        me.key(KEY.Key_F)
        assert np.array_equal(me.labels > 0, me.truth > 0)

    def test_hover_and_click_keep_one_without_asking_the_model(self, start):
        me = start()
        self.outline_three(me)
        me.until(lambda: len(me.page._waiting) == 9)
        me.until(lambda: not me.page.suggest.on(me.page.image.annotation_id).places)
        key, prompts = me.page.image.annotation_id, me.window.models.prompts
        asked = sum(k == key for k, _ in prompts)
        y, x = CENTRES[7]
        me.hover(y + 1, x)
        assert np.array_equal(me.page._outline, me.truth == 8)
        me.click(y + 1, x)
        assert me.count == 4 and len(me.page._waiting) == 8
        me.settle()
        assert sum(k == key for k, _ in prompts) == asked

    def test_what_is_deleted_or_dismissed_does_not_come_back(self, start):
        me = start()
        self.outline_three(me)
        me.until(lambda: len(me.page._waiting) == 9)
        me.key(KEY.Key_F)
        y, x = CENTRES[7]
        me.click(y + 1, x)
        me.key(KEY.Key_Delete)
        assert me.count == 11 and not me.page._waiting
        me.undo()
        me.undo()
        assert me.count == 3 and len(me.page._waiting) == 8
        me.key(KEY.Key_Escape)
        assert not me.page._waiting and not me.page.keep_button.isVisible()

    def test_right_click_removes_what_is_there_with_any_tool(self, start):
        me = start()
        self.outline_three(me)
        me.until(lambda: len(me.page._waiting) == 9)
        me.right_click(*CENTRES[7])  # suggested
        assert me.count == 3 and len(me.page._waiting) == 8
        me.right_click(*CENTRES[0])  # kept
        assert me.count == 2 and len(me.page._waiting) == 8
        me.undo()
        me.key(KEY.Key_B)
        me.right_click(*CENTRES[1])
        assert me.count == 2 and me.page.tool == "brush"
        me.right_click(2, 2)  # nothing there
        assert me.count == 2

    def test_accept_asks_once_about_suggestions_not_kept(self, start):
        me = start()
        self.outline_three(me)
        me.until(lambda: len(me.page._waiting) == 9)
        me.key(KEY.Key_N)
        assert me.image == 1 and "9 suggested objects" in me.says
        me.rest()
        me.key(KEY.Key_N)
        me.wait_image(2)


@on_canvas
class TestGoingOn:
    def test_accept_does_not_ask_again_for_every_new_suggestion(self, start):
        """They come in for half a minute: each press asked again about one more."""
        me = start()
        me.wait_ready()
        me.outline(1, 2, 3)
        me.until(lambda: len(me.page._waiting) == 9)
        suggested = me.page.suggest.on(me.page.image.annotation_id)
        last = suggested.found.pop()
        me.page._refresh()
        me.key(KEY.Key_N)
        assert me.says.startswith("8 suggested objects are not kept")
        suggested.found.append(last)
        me.page._refresh()
        assert me.says.startswith("9 suggested objects are not kept")
        me.rest()
        me.key(KEY.Key_N)
        me.wait_image(2)

    def test_accept_without_objects_asks_once(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        me = start(ts=ts)
        me.key(KEY.Key_N)
        assert me.image == 1 and "No objects here" in me.says
        me.rest()
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.until(lambda: ts.rows[0].processed)
        assert ts.rows[0].n_objects == 0

    def test_n_ten_times_quickly_saves_nothing_unseen(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, n_images=6)
        me = start(ts=ts)
        me.key(KEY.Key_B)
        me.click(31, 31)
        for _ in range(10):
            me.key(KEY.Key_N)
            me.settle(20)
        me.settle(200)
        assert me.image == 2
        assert [r.processed for r in ts.rows] == [True] + 5 * [False]

    def test_progress_previous_and_skip(self, start):
        me = start()
        me.until(lambda: me.page.progress.text() == "0 of 4 outlined")
        me.key(KEY.Key_B)
        me.click(31, 31)
        drawn = me.labels.copy()
        me.key(KEY.Key_N)
        me.wait_image(2)
        assert me.page.progress.text().startswith("1 of 4 outlined")
        me.click(81, 90)  # drawn, not accepted: still there afterwards
        me.key(KEY.Key_P)
        me.wait_image(1)
        assert np.array_equal(me.labels, drawn)
        me.key(KEY.Key_N)
        me.wait_image(2)
        assert me.count == 1
        me.key(KEY.Key_N, Qt.KeyboardModifier.ShiftModifier)
        me.wait_image(3)

    def test_leaving_asks_about_outlines_not_accepted(
        self, start, tmp_path, monkeypatch
    ):
        ts, _, _ = make_set(tmp_path)
        me = start(ts=ts)
        page = me.page
        me.key(KEY.Key_B)
        me.click(31, 31)
        assert "not accepted" in page.busy_reason()
        asked = answer_with(monkeypatch, "Stay")
        page.leave()
        assert me.window.page is page and len(asked) == 1
        answer_with(monkeypatch, "Accept them")
        page.back.click()
        assert me.window.page is not page
        me.until(lambda: ts.rows[0].processed)

    def test_leave_out(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        me = start(ts=ts)
        me.page.leave_out()
        me.wait_image(2)
        assert "left out" in me.window.message.text.text()
        me.until(lambda: ts.rows[0].excluded)
        me.key(KEY.Key_P)
        me.wait_image(1)

    def test_previous_brings_back_unfinished_work_with_its_undo(self, start):
        me = start()
        me.outline(1)
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.outline(1, 2)
        me.key(KEY.Key_P)
        me.wait_image(1)
        me.key(KEY.Key_N)
        me.wait_image(2)
        assert me.count == 2
        me.undo()
        assert me.count == 1

    def test_ten_quick_accepts_of_checked_images(self, start, tmp_path):
        ts, _, omero = make_set(tmp_path, n_images=6)
        annotate_all(ts)
        me = start(ts=ts, review=True)
        me.until(lambda: me.page.progress.text() == "0 of 6 checked")
        for _ in range(200):
            me.key(KEY.Key_N)
            me.settle(20)
            if me.page.step_button.isVisible():
                break
        assert me.page.progress.text() == "6 of 6 checked"
        assert omero.calls["label"] == 6  # nothing is uploaded again

    def test_a_volumetric_set_is_refused_with_a_way_out(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        ts._config.sampling.volumetric = True
        me = start(ts=ts, wait=False)
        window, page = me.window, me.page
        me.until(page.step_button.isVisible)
        assert page.step_button.isVisible() and page.step_button.text() == "Sets"
        page.step_button.click()
        assert window.page is not page

    def test_not_saved_yet_is_told(self, start, tmp_path):
        ts, _, omero = make_set(tmp_path)
        omero.fail["label"] = 1
        me = start(ts=ts)
        me.until(lambda: me.page.progress.text() == "0 of 4 outlined")
        assert me.page.busy_reason() == ""
        me.outline(1)
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.until(lambda: "safe on this computer" in me.window.message.text.text())
        assert me.page.busy_reason().startswith("1 image is not saved")
        safe = "1 not uploaded yet but safe on this computer"
        assert me.page.progress.text() == f"1 of 4 outlined, {safe}"

    def test_the_last_image_leads_to_the_overview(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, n_images=1)
        me = start(ts=ts)
        me.key(KEY.Key_B)
        me.click(31, 31)
        me.key(KEY.Key_N)
        me.until(me.page.step_button.isVisible)
        assert me.page.cover_text.text() == "All images are outlined."
        assert me.page.progress.text() == "1 of 1 outlined"
        assert not me.page.accept_button.isVisible()
        me.key(KEY.Key_P)  # still possible to go back
        me.wait_image(1)
        assert me.page.accept_button.isVisible()
        me.key(KEY.Key_N)
        me.until(me.page.step_button.isVisible)
        me.page.step_button.click()
        assert type(me.window.page).__name__ == "OverviewPage"

    def test_a_set_somebody_else_finishes_meanwhile(self, start, tmp_path):
        ts, source, omero = make_set(tmp_path)
        me = start(ts=ts)
        me.until(lambda: me.page.loop.next_up() is not None)
        me.settle(100)
        theirs = reopen(ts, source, omero, user="ben", home=tmp_path / "ben")
        annotate_all(theirs)
        me.key(KEY.Key_B)
        for _ in range(3):
            me.click(31, 31)
            me.key(KEY.Key_N)
            me.settle(100)
        me.until(me.page.step_button.isVisible)
        assert all(omero.tables[ts.table_id]["processed"])

    def test_back_is_called_at_the_end_instead_of_going_home(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, n_images=2)
        annotate_all(ts)
        back = []
        first = ts.rows[1].annotation_id
        me = start(
            ts=ts,
            review=True,
            ids=[first],
            at={first: (40.0, 60.0)},
            back=lambda: back.append(1),
        )
        assert me.page.back.text() == "Back"
        middle = me.page.canvas._viewer.scene.camera.center[-2:]
        assert middle == pytest.approx((40, 60))
        assert me.page.selected  # the object pointed at
        me.until(lambda: me.page.progress.text() == "0 of 1 checked")
        me.key(KEY.Key_N)
        me.until(lambda: back == [1])

    def test_channels_can_be_hidden(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path, context=True)
        me = start(ts=ts)
        assert me.page.channels.isVisible()
        layers = me.page.canvas._viewer.layers
        assert len(layers) == 2
        me.outline(1)
        (action,) = me.page.channels.menu().actions()
        action.setChecked(False)
        assert len(layers) == 1 and me.count == 1
        me.key(KEY.Key_N)
        me.wait_image(2)
        assert len(layers) == 1  # and stays hidden
        action.setChecked(True)
        assert len(layers) == 2

    def test_the_brush_size_is_kept_with_the_set(self, start, tmp_path):
        ts, _, _ = make_set(tmp_path)
        me = start(ts=ts)
        size = me.page.canvas._brush_size
        QTest.keyClicks(me.page.canvas.focusProxy(), "]")
        larger = me.page.canvas._brush_size
        assert larger > size and f"Brush {larger} pixels" in me.says
        me.window.go_home()
        me.window.annotate(ts)
        me.until(lambda: me.window.page.image is not None)
        assert me.window.page.canvas._brush_size == larger
        QTest.keyClicks(me.window.page.canvas.focusProxy(), 20 * "[")
        assert me.window.page.canvas._brush_size == 1

    def test_the_popup_follows_the_object(self, start):
        me = start()
        me.outline(6)
        me.click(*CENTRES[5])
        before = me.page.popup.pos()
        me.page.canvas.center_on(45, 30, 40)
        assert me.page.popup.isVisible() and me.page.popup.pos() != before
        me.page.canvas._show_bare(True)
        assert not me.page.popup.isVisible()

    def test_every_key_and_button_does_something(self, start):
        """The tables of keys and buttons name methods of the page."""
        from omero_annotate_ai.app.annotate_view import KEYS, AnnotateView

        me = start()
        for name in {key.do for key in KEYS if key.do} | set(
            AnnotateView.__annotations__
        ):
            assert callable(getattr(me.page, name)), name
        pressed = [press for key in KEYS for press in key.press]
        assert len(pressed) == len(set(pressed))


@on_canvas
class TestWhatGoesWrong:
    def test_without_any_model_the_brush_works(self, start):
        me = start(FakeModels())
        assert me.page.tool == "brush"
        assert "open Models on the start page" in me.says
        assert not me.page.find.isVisible()
        me.click(31, 31)
        assert me.count == 1
        me.key(KEY.Key_S)
        me.click(31, 31)
        assert me.page.selected and me.says == ""  # said once
        me.click(81, 90)  # until it is asked for
        assert me.count == 1 and "open Models on the start page" in me.says
        me.key(KEY.Key_C)
        assert "finds objects by itself, open Models" in me.says

    def test_a_model_that_dies_is_asked_once_more(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.wait_ready()
        models.fails["outline"] = [ModelError("micro-SAM stopped.", "killed")]
        models.starting = "microsam"
        me.page._say("Brush 12 pixels")
        me.click(81, 90)
        assert "starting again" in me.says and "outlines are kept" in me.says
        me.until(lambda: me.count == 1)
        assert not me.window.message.isVisible()

    def test_a_model_that_keeps_dying_keeps_the_outlines(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.wait_ready()
        me.click(31, 31)
        me.until(lambda: me.count == 1)
        models.fails["outline"] = 2 * [ModelError("micro-SAM stopped.", "killed")]
        me.click(81, 90)
        me.until(lambda: "micro-SAM stopped" in me.window.message.text.text())
        assert me.count == 1
        me.click(81, 90)  # starts it again
        me.until(lambda: me.count == 2)

    def test_an_image_that_cannot_be_prepared_can_be_tried_again(self, start):
        models = FakeModels("microsam")
        models.fails["embed"] = 2 * [ModelError("Not enough memory.")]
        me = start(models)
        me.until(lambda: "Not enough memory" in me.window.message.text.text())
        assert "Click to try again" in me.says
        me.click(31, 31)
        me.until(lambda: me.count == 1)

    def test_a_login_that_ended_is_asked_for_and_all_goes_on(
        self, start, tmp_path, monkeypatch
    ):
        new, asked = object(), []

        def ensure(conn):
            if conn is not new:
                raise SessionEnded("its session has ended")

        ts, _, omero = make_set(tmp_path)
        me = start(FakeModels(), ts)
        me.page._server = "ada @ omero.example"
        me.until(lambda: me.page.loop.next_up() is not None)
        monkeypatch.setattr(trainingset, "ensure_connected", ensure)
        monkeypatch.setattr(loop_module, "enter_group_of", lambda *_: None)
        monkeypatch.setattr(me.window, "log_in", lambda *a: asked.append(a))

        def out_of_images() -> bool:
            if me.page.image is not None:
                me.outline(1)
                me.page._save()
            return me.page.step_button.text() == "Log in"

        me.until(out_of_images)
        n = me.page.loop.n_unsaved
        assert f", {n} not uploaded yet but safe on this" in me.page.progress.text()
        line = me.window.message
        assert "Log in again" in line.text.text() and line.action.text() == "Log in"
        line.action.click()
        me.page.step_button.click()
        assert asked == 2 * [(None, "omero.example", "ada")]
        me.window.set_connection(object(), "bo @ omero.example")
        me.settle()
        assert "belong to ada @ omero.example" in line.text.text()
        assert not omero.labels
        me.window.set_connection(new, "ada @ omero.example")
        me.wait_image()
        me.until(lambda: not me.page.loop.n_unsaved)
        assert len(omero.labels) == len(me.page._accepted) and omero.labels
        assert "safe" not in me.page.progress.text()

    @pytest.mark.parametrize("what", ["page", "window"])
    def test_closing_while_everything_is_running(self, start, tmp_path, what):
        models = FakeModels("microsam", "cellpose4")
        ts, _, omero = make_set(tmp_path)
        me = start(models, ts)
        me.wait_ready()
        gate = threading.Event()
        real = omero.upload_label

        def slow(*args, **kwargs):
            assert gate.wait(10)
            return real(*args, **kwargs)

        omero.upload_label = slow
        me.key(KEY.Key_B)
        me.click(31, 31)
        me.key(KEY.Key_N)
        me.wait_image(2)
        models.gates["outline"] = threading.Event()
        me.key(KEY.Key_S)
        me.click(31, 31)
        me.key(KEY.Key_C)
        threading.Timer(0.2, gate.set).start()
        threading.Timer(0.3, models.close).start()
        page = me.page
        if what == "page":
            me.window.go_home()
        else:
            assert "not saved in the set yet" in page.busy_reason()
            me.window.close()
        me.until(lambda: ts.rows[0].processed)
        me.until(lambda: not any(omero.tables[ts.table_id]["claimed_by"]))
        me.settle(300)
        assert page._closed


LARGE = (1500, 2100)  # 3 x 5 tiles


@pytest.fixture
def large_set(tmp_path):
    """Images whose discs are ten times as large, so in different tiles."""
    ts, source, _ = make_set(tmp_path, n_images=2)
    for i in source.arrays:
        pixels = np.full(LARGE, 200, np.uint16)
        pixels[:160, :240], pixels[600:760, 1100:1340] = picture(i), picture(i)
        source.arrays[i] = pixels[None, None, None]
    return ts


class LargeModels(FakeModels):
    """Outlines the disc under the prompt, wherever it is; notes the tiles."""

    def __init__(self, *installed):
        super().__init__(*installed)
        self.tiles: list[int] = []

    def embed(self, key, pixels, path, model, tile) -> None:
        self._call("embed")
        self.tiles.append(tile)

    def outline(self, key, prompt):
        self._call("outline")
        y, x, _ = prompt.points[0]
        ys, xs = np.ogrid[: LARGE[0], : LARGE[1]]
        self.prompts.append((key, prompt))
        return (ys - y) ** 2 + (xs - x) ** 2 <= 200


@on_canvas
class TestLargeImages:
    def test_brush_clicks_and_accept_do_not_wait_for_the_tiles(self, start, large_set):
        models = LargeModels("microsam")
        models.gates["embed"] = threading.Event()
        me = start(models, large_set)
        me.until(lambda: "0 of 15 parts" in me.says)
        me.key(KEY.Key_B)
        me.click(700, 1200)
        assert me.count == 1
        me.key(KEY.Key_N)
        me.wait_image(2)

    def test_the_part_that_is_clicked_goes_first(self, start, large_set):
        models = LargeModels("microsam")
        models.gates["embed"] = threading.Event()
        me = start(models, large_set)
        me.until(lambda: "embed" in models.running)
        me.click(1400, 2050)
        assert "Your click is answered" in me.says
        models.gates["embed"].set()
        me.until(lambda: me.count == 1)
        assert models.tiles[1] == 14 and me.page.objects.at(1400, 2050)
        me.until(lambda: len(set(models.tiles)) == 15 and me.says == "")

    def test_nothing_is_said_when_the_view_is_ready(self, start, large_set):
        models = LargeModels("microsam")
        me = start(models, large_set)
        me.page.canvas.center_on(750, 1300, 100)
        seen = {t.number for t in nearest(LARGE, me.page.canvas.view, only=True)}
        me.until(lambda: seen <= me.page.asking._tiles(me.page.image))
        assert len(seen) < 15 and me.says == ""  # whatever is still read elsewhere

    def test_keeping_an_object_in_a_5000_pixel_image_is_quick(self, start, tmp_path):
        ts, source, _ = make_set(tmp_path, n_images=2)
        for i in source.arrays:
            source.arrays[i] = np.zeros((1, 1, 1, 5000, 5000), np.uint16) + 7
        me = start(FakeModels(), ts)
        disc = np.zeros((5000, 5000), bool)
        disc[2000:3000, 2000:3000] = True
        started = time.perf_counter()
        me.page._keep(disc)
        assert me.count == 1 and time.perf_counter() - started < 1.0


@on_canvas
class TestSecondLook:
    """Without micro-SAM nothing is suggested, so what is missing is a place."""

    @pytest.fixture
    def drawn(self, start):
        """All objects but the last two are outlined."""
        me = start(FakeModels())
        me.outline(*range(1, 11))
        me.until(lambda: len(me.page.places.found) == 2)
        return me

    def test_a_number_and_nothing_else_until_it_is_asked_for(self, drawn):
        page = drawn.page
        assert page.to_look_at.isVisible()
        assert page.to_look_at.text() == "2 places to look at"
        assert not page.places.isVisible() and not page.why.isVisible()

    def test_no_number_while_most_is_still_to_do(self, start):
        me = start(FakeModels())
        me.outline(1, 2, 3)
        me.until(me.page.to_look_at.isVisible)
        assert me.page.to_look_at.text() == "More like these are not outlined"

    def test_l_goes_round_and_an_outline_settles_a_place(self, drawn):
        page = drawn.page
        drawn.key(KEY.Key_L)
        first = page.places.now
        assert page.why.isVisible() and "no outline" in page.why_text.text()
        middle = page.canvas.to_widget(first.y, first.x)
        assert abs(middle.x() - page.stage.width() / 2) < 2
        drawn.key(KEY.Key_L)
        assert page.places.now not in (None, first)
        drawn.key(KEY.Key_L)
        assert page.places.now == first
        drawn.outline(int(drawn.truth[round(first.y), round(first.x)]))
        drawn.until(lambda: len(page.places.found) == 1)
        assert page.places.now is None and not page.why.isVisible()
        assert page.to_look_at.text() == "1 place to look at"

    def test_a_place_that_is_left_does_not_come_back(self, drawn):
        page = drawn.page
        drawn.key(KEY.Key_L)
        drawn.key(KEY.Key_X)
        assert page.places.now is not None  # the other one
        drawn.key(KEY.Key_X)
        assert not page.to_look_at.isVisible() and not page.why.isVisible()
        page.undo()
        drawn.until(lambda: len(page.places.found) == 1)  # the one undone, only
        drawn.key(KEY.Key_X)  # not on a place: does nothing
        assert len(page.places.found) == 1

    def test_two_cells_in_one_outline_are_selected(self, start):
        me = start(FakeModels("microsam"))
        both = np.isin(me.truth, (1, 2))
        both[28:33, 30:90] = True
        me.page._keep(both)
        me.outline(*range(3, 13))
        me.until(lambda: [p.kind for p in me.page.places.found] == ["two"])
        me.key(KEY.Key_L)
        assert me.page.selected == me.page.objects.at(30, 30)
        assert not me.page.popup.geometry().intersects(me.page.why.geometry())

    def test_accept_does_not_wait_or_ask(self, drawn):
        drawn.key(KEY.Key_L)
        drawn.key(KEY.Key_N)
        drawn.wait_image(2)
        assert not drawn.page.why.isVisible() and not drawn.page.to_look_at.isVisible()

    def test_the_next_image_and_the_next_day_are_compared_with_this_one(self, drawn):
        page, ts = drawn.page, drawn.page.ts
        drawn.key(KEY.Key_N)
        drawn.wait_image(2)
        drawn.outline(1)  # one is enough now
        drawn.until(lambda: len(page.places.found) >= 9)
        page.undo()
        drawn.window.go_home()
        assert list(page.places._lesson.images) == [ts.rows[0].annotation_id]
        drawn.window.annotate(ts)
        drawn.go_to(drawn.window.page)
        drawn.wait_image(2)
        drawn.outline(1)
        drawn.until(lambda: len(drawn.page.places.found) >= 9)

    def test_an_image_that_was_skipped_teaches_nothing(self, drawn):
        drawn.key(KEY.Key_N, Qt.KeyboardModifier.ShiftModifier)
        drawn.wait_image(2)
        look = drawn.page.places
        look._worker.run(lambda: None, lambda _: None, print).result()
        assert look._lesson.images == {}

    def test_a_failure_is_not_shown(self, start, monkeypatch):
        monkeypatch.setattr(places, "look", lambda *_: 1 / 0)
        me = start(FakeModels())
        me.outline(1, 2, 3, 4)
        me.settle(700)
        assert not me.page.to_look_at.isVisible()
        assert me.window.message.text.text() == ""

    def test_the_rule_is_there_when_in_doubt(self, drawn):
        page, ts = drawn.page, drawn.page.ts
        drawn.key(KEY.Key_L)
        assert not page.rule_text.isVisible()  # nothing was written down yet
        drawn.key(KEY.Key_W)
        page.panel.text.setPlainText("Round cells. No debris.")
        page.panel.close()
        assert page.rule_text.isVisible()
        assert page.rule_text.text() == "What counts: Round cells. No debris."
        kept = "Round cells. No debris."
        drawn.until(lambda: ts.config.methodology.criteria == kept)

    def test_the_rule_is_kept_with_the_set(self, start, tmp_path):
        ts, source, omero = make_set(tmp_path)
        me = start(FakeModels(), ts)
        me.page._change_rule("Round cells")
        me.window.go_home()
        me.window.io.run(lambda: None, lambda _: None, print).result()
        again = reopen(ts, source, omero, user="ben")
        assert again.config.methodology.criteria == "Round cells"

    def test_reading_the_rule_saves_nothing(self, drawn, monkeypatch):
        monkeypatch.setattr(drawn.page.ts, "describe", lambda **_: pytest.fail("saved"))
        drawn.key(KEY.Key_W)
        drawn.page.panel.close()
        drawn.window.io.run(lambda: None, lambda _: None, print).result()


@on_canvas
class TestSuggestionsAndPlaces:
    """Both can point at an object without an outline: it is shown once."""

    def places_seen(self, me) -> list[str]:
        """What the second look found, shown or not."""
        me.until(lambda: bool(me.page.places._seen))
        return [p.kind for p in me.page.places.found]

    def test_a_suggestion_wins(self, start):
        me = start()
        me.wait_ready()
        me.outline(1, 2, 3)
        me.until(lambda: len(me.page._waiting) == 9)
        assert self.places_seen(me) == []
        assert not me.page.to_look_at.isVisible()

    def test_a_suggestion_that_was_refused_is_no_place_either(self, start):
        me = start()
        me.wait_ready()
        me.outline(1, 2, 3)
        me.until(lambda: len(me.page._waiting) == 9)
        me.right_click(*CENTRES[7])
        me.key(KEY.Key_F)
        me.settle(500)
        assert self.places_seen(me) == [] and me.count == 11

    def test_what_micro_sam_does_not_find_is_a_place(self, start):
        class Blind(FakeModels):
            def outline(self, key, prompt):
                mask = super().outline(key, prompt)
                return mask & ~(truth(self.images[key]) == 12)

        me = start(Blind("microsam"))
        me.wait_ready()
        me.outline(1, 2, 3)
        me.until(lambda: len(me.page._waiting) == 8)
        me.key(KEY.Key_F)
        me.until(lambda: len(me.page.places.found) == 1)
        (place,) = me.page.places.found
        assert me.truth[round(place.y), round(place.x)] == 12

    def test_places_wait_until_nothing_more_is_suggested(self, start):
        models = FakeModels("microsam")
        me = start(models)
        me.wait_ready()
        models.gates["outline"] = threading.Event()
        me.outline(1, 2, 3)
        assert self.places_seen(me) == []
        models.gates["outline"].set()
        me.until(lambda: len(me.page._waiting) == 9)
        assert self.places_seen(me) == []

    def test_thousands_of_places_do_not_hold_up_the_mouse(self, start):
        """An image with 3000 objects still to do: gone through on every move."""
        me = start()
        page = me.page
        box = slice(50, 60), slice(100, 110)
        suggested = page.suggest.on(page.image.annotation_id)
        suggested.found = [Suggestion(box, np.ones((10, 10), bool)) for _ in range(150)]
        suggested.places, suggested.own = [], True
        there, elsewhere = Place("missing", 55, 105, 10), Place("missing", 20, 20, 10)
        started = time.monotonic()
        page.places._show_found([there] + [elsewhere] * 3000)
        assert time.monotonic() - started < 0.25
        assert page.places.found == [elsewhere] * 3000

    def test_leaving_does_not_wait_for_the_second_look(self, start, monkeypatch):
        """With thousands of objects it takes many seconds."""
        looking = threading.Event()

        def in_two(mask, typical):
            looking.set()
            time.sleep(0.4)
            return False

        monkeypatch.setattr(second_look, "_in_two", in_two)
        me = start()
        me.wait_ready()
        me.outline(*range(1, 13))
        me.until(looking.is_set)
        started = time.monotonic()
        me.page.close_page()
        assert time.monotonic() - started < 1.5

    def test_esc_takes_the_suggestions_away_for_good(self, start):
        me = start()
        me.wait_ready()
        me.outline(*range(1, 13))
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.until(lambda: len(me.page._waiting) == 12)
        me.key(KEY.Key_Escape)
        me.outline(1, 2, 3)
        me.settle(300)
        assert not me.page._waiting


@on_canvas
class TestFromAnotherPage:
    def test_explore_check_accept_and_back(self, start, tmp_path):
        """The page opens at the object chosen, and accepting it leads back."""
        ts, _, omero = make_set(tmp_path)
        annotate_all(ts)
        me = start(FakeModels(), ts, review=True)  # any page of the window
        window = me.window
        window.explore(ts)
        explore = window.page
        me.until(lambda: bool(explore.entries))
        explore.show_view(objects=True)
        explore._set_kind("all")  # the one object is cut off by the edge
        me.until(lambda: not explore.to_measure and bool(explore.wall.keys))
        chosen = explore.wall.keys[0]
        explore.wall.selected = {chosen}
        ids, review, at = explore._to_check()
        assert review and len(ids) == 1
        explore.check_chosen()
        me.go_to(window.page)
        me.wait_image()
        assert me.page.image.annotation_id == ids[0]
        assert me.page.selected == me.page.objects.at(*map(round, at[ids[0]])) != 0
        middle = me.page.canvas._viewer.scene.camera.center[-2:]
        assert middle == pytest.approx(at[ids[0]], abs=1)
        me.page._select(0)
        me.key(KEY.Key_E)
        me.click(*at[ids[0]])  # a real change, which is saved before going back
        uploads = omero.calls["label"]
        me.key(KEY.Key_N)
        me.until(lambda: type(window.page).__name__ == "ExplorePage")
        assert omero.calls["label"] == uploads + 1
        me.until(lambda: bool(window.page.entries))

    def test_the_training_page_opens_it_for_more_images_and_mistakes(
        self, start, tmp_path
    ):
        ts, _, _ = make_set(tmp_path, n_images=3)
        me = start(FakeModels(), ts)
        me.outline(1)
        me.key(KEY.Key_N)
        me.wait_image(2)
        me.window.train(ts)
        train, back = me.window.page, "TrainPage"
        train._annotate((ts.rows[2].annotation_id,))
        me.go_to(me.window.page)
        me.wait_image(3)
        me.page.leave()
        assert type(me.window.page).__name__ == back
        me.window.page._look_closer(ts.rows[0].annotation_id, (31, 30))
        me.go_to(me.window.page)
        me.wait_image(1)
        assert me.page.selected and me.page.review
        me.key(KEY.Key_N)
        me.until(lambda: type(me.window.page).__name__ == back)


class Discs(FakeModels):
    """A disc wherever it is asked, on images of any size."""

    def embed(self, key, pixels, path, model, tile) -> None:
        self.embedded.append((key, pixels.shape))
        self._call("embed")

    def outline(self, key, prompt) -> np.ndarray:
        self._call("outline")
        ys, xs = np.indices(dict(self.embedded)[key])
        y, x, _ = prompt.points[0]
        return (ys - y) ** 2 + (xs - x) ** 2 <= 64


@on_canvas
@pytest.mark.docker
@pytest.mark.integration
@pytest.mark.skipif(
    os.environ["QT_QPA_PLATFORM"] == "offscreen", reason="Needs OpenGL: use xvfb-run"
)
class TestOnOmero:
    def test_outline_accept_correct_and_check(
        self, start, omero_conn, omero_seed, tmp_path, monkeypatch
    ):
        """Two sessions on two computers, and what a third one reads afterwards."""
        config = make_config(omero_seed, "app", train_n=2, validate_n=0, test_n=0)
        first = TrainingSet.create(config, omero_conn, home=tmp_path / "a")
        units = [r.annotation_id for r in first.rows]

        def save(me) -> None:
            me.page.escape()
            me.page._save()

        def paint(me, value: int) -> None:
            after = me.labels.copy()
            after[50:55, 60:70] = value
            me.page._on_stroked(me.labels.copy(), after)

        me = start(Discs("microsam"), first)
        for number in (1, 2):
            me.wait_image(number)
            me.wait_ready()
            me.page.canvas.clicked.emit(20.0, 20.0, False)
            me.until(lambda: me.count == 1)
            save(me)
        me.qtbot.waitUntil(me.page.step_button.isVisible, timeout=60000)
        me.page.previous()
        me.wait_image(2)
        paint(me, me.page.objects.new_id())  # a correction, in the same session
        save(me)
        me.qtbot.waitUntil(lambda: not me.page.loop.n_unsaved, timeout=60000)
        before = me.page.ts.saved_mask(first.rows[1])
        me.window.close()

        def computer(name: str) -> TrainingSet:
            monkeypatch.setattr(claims, "host_id", lambda: name)
            return TrainingSet.open(first.table_id, omero_conn, home=tmp_path / name)

        second = computer("b")
        assert [r.segmented_with for r in second.rows] == [SAM, SAM]
        me = start(Discs("microsam"), second, review=True)
        me.wait_image(1)
        assert me.count == 1
        save(me)  # as it is
        me.wait_image(2)
        assert me.count == 2
        paint(me, 0)  # erased again, by hand
        save(me)
        me.qtbot.waitUntil(me.page.step_button.isVisible, timeout=60000)
        me.window.close()

        third = computer("c")
        history = [
            [(e.action, e.session, e.made_with) for e in third.history.of(unit)]
            for unit in units
        ]
        assert history == [
            [("drawn", 1, SAM), ("checked", 2, "")],
            [("drawn", 1, SAM), ("changed", 1, SAM), ("changed", 2, "by hand")],
        ]
        assert [s.model for s in third.config.sessions] == [SAM.split()[0], None]
        me = start(Discs("microsam"), third, review=True, ids=units[1:])
        me.wait_image(2)
        me.page.open_history()
        me.qtbot.waitUntil(lambda: hasattr(me.page, "panel"), timeout=60000)
        me.page.panel.buttons[0].click()
        me.qtbot.waitUntil(lambda: me.count == 2, timeout=60000)
        assert np.array_equal(me.labels, before)
        assert not me.window.message.text.text()
