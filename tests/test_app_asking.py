"""What micro-SAM does next (``app/asking.py``), on a worker with made-up models."""

import threading
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytestqt")

from omero_annotate_ai.app import asking as module  # noqa: E402
from omero_annotate_ai.app.asking import Asking  # noqa: E402
from omero_annotate_ai.app.loop import Shown  # noqa: E402
from omero_annotate_ai.app.models import ModelError, Prompt  # noqa: E402
from omero_annotate_ai.app.objects import Objects  # noqa: E402
from omero_annotate_ai.app.similar import Suggesting  # noqa: E402
from omero_annotate_ai.napari_plugin._workers import Worker  # noqa: E402

pytestmark = pytest.mark.napari

SHAPE = (1200, 1200)  # 3 x 3 tiles


class FakeModels:
    """Notes what it is asked; every job waits for ``gate``."""

    def __init__(self):
        self.did: list = []
        self.gate = threading.Event()
        self.gate.set()
        self.fails: list[Exception] = []  # raised by the next jobs
        self.starting = ""

    def available(self, model):
        return True

    def _do(self, what):
        self.did.append(what)
        assert self.gate.wait(10)
        if self.fails:
            raise self.fails.pop(0)

    def embed(self, key, pixels, path, model, tile):
        self._do((key, tile))

    def outline(self, key, prompt):
        self._do((key, prompt.points[0][:2]))
        return prompt.points[0][0]

    def made_with(self, model, params):
        return f"{model}:{params['variant']}"


def shown(name, shape=SHAPE):
    pixels = np.zeros(shape, np.uint16)
    return Shown(name, name, "", "", pixels, {}, None, Path(name))


def at(y, x):
    return Prompt(points=((y, x, True),))


@pytest.fixture
def desk(qtbot, monkeypatch):
    """The scheduler with its worker; ``view`` is what is on screen."""
    monkeypatch.setattr(module, "REST_MS", 20)
    monkeypatch.setattr(module, "REST_MOST_MS", 20)
    worker, models = Worker("test-asking"), FakeModels()
    window = SimpleNamespace(compute=worker, models=models)
    made = SimpleNamespace(models=models, view=(0, 0, *SHAPE), told=[], answers=[])
    made.asking = Asking(
        window, "sam", lambda: made.view, Suggesting(), lambda: Objects(SHAPE)
    )
    made.asking.problem.connect(lambda exc, doing: made.told.append(doing))
    made.until = lambda check: qtbot.waitUntil(check, timeout=5000)
    made.wait = qtbot.wait
    yield made
    models.gate.set()
    made.asking.close()
    worker.shutdown()


def begin(desk):
    """Nothing is read yet, and the first job (the middle tile) hangs."""
    desk.models.gate.clear()
    desk.asking.show(shown("a"))
    desk.until(lambda: len(desk.models.did) == 1)


class TestOrder:
    def test_the_view_then_the_rest_then_the_next_image(self, desk):
        desk.view = (600, 600, 1200, 1200)  # tiles 4, 5, 7, 8
        desk.asking.next_up = shown("b", (100, 100))
        desk.asking.show(shown("a"))
        desk.until(lambda: len(desk.models.did) == 10)
        read = [tile for key, tile in desk.models.did if key == "a"]
        assert set(read[:4]) == {4, 5, 7, 8} and sorted(read) == list(range(9))
        assert desk.models.did[-1] == ("b", 0)

    def test_the_tile_under_the_mouse_goes_first(self, desk):
        begin(desk)
        desk.asking.mouse = (1100, 50)
        desk.models.gate.set()
        desk.until(lambda: len(desk.models.did) > 2)
        assert desk.models.did[1] == ("a", 6)

    def test_a_click_where_nothing_is_read_is_answered_first(self, desk):
        begin(desk)
        assert not desk.asking.is_read((10, 1100))
        desk.asking.promise(at(10, 1100), desk.answers.append)
        assert desk.asking.owed == 1 and "1 of" not in desk.asking.words()
        assert "Your click is answered" in desk.asking.words()
        desk.models.gate.set()
        desk.until(lambda: desk.answers == [10])
        assert desk.models.did[1:3] == [("a", 2), ("a", (10, 1100))]
        assert desk.asking.owed == 0

    def test_clicks_go_between_tiles_and_ready_ones_first(self, desk):
        desk.asking.show(shown("a"))
        desk.until(lambda: desk.asking.is_read((600, 600)))
        desk.models.gate.clear()
        desk.until(lambda: not desk.models.gate.is_set())
        for y, x in ((10, 1100), (600, 600), (601, 600)):
            desk.asking.promise(at(y, x), desk.answers.append)
        desk.models.gate.set()
        desk.until(lambda: len(desk.answers) == 3)
        clicks = [what[1] for what in desk.models.did if isinstance(what[1], tuple)]
        assert set(clicks) == {(600, 600), (601, 600), (10, 1100)}
        assert clicks.index((600, 600)) < clicks.index((601, 600))

    def test_an_image_that_is_read_already_waits_for_the_first_click(self, desk):
        """Reading ahead would keep the model busy just then."""
        desk.asking.next_up = shown("b", (100, 100))
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: bool(desk.asking._read.get("b")))
        desk.asking._rest.setInterval(200)
        desk.asking.next_up = shown("c", (100, 100))
        desk.asking.show(shown("b", (100, 100)))
        desk.wait(100)
        assert len(desk.models.did) == 2
        desk.until(lambda: desk.models.did[2:] == [("c", 0)])

    def test_after_an_answer_the_next_click_need_not_wait(self, desk, monkeypatch):
        """However long the click before had to wait for its tile."""
        monkeypatch.setattr(module, "REST_MS", 300)
        monkeypatch.setattr(module, "REST_MOST_MS", 300)
        begin(desk)
        desk.asking.promise(at(10, 1100), desk.answers.append)
        desk.wait(50)
        desk.models.gate.set()
        desk.until(lambda: desk.answers == [10])
        desk.wait(100)
        assert desk.models.did[-1] == ("a", (10, 1100))  # no other tile yet
        desk.asking.promise(at(11, 1100), desk.answers.append)
        desk.until(lambda: desk.answers == [10, 11])
        desk.until(lambda: len(desk.asking._read["a"]) == 9)

    def test_only_the_newest_look_is_asked(self, desk):
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: desk.asking.is_read((1, 1)))
        desk.models.gate.clear()
        for n in range(50):
            desk.asking.look(at(n, n), desk.answers.append)
        desk.until(lambda: len(desk.models.did) == 2)
        for n in range(50):
            desk.asking.look(at(n, n + 1), desk.answers.append)
        desk.models.gate.set()
        desk.until(lambda: desk.answers == [49])
        assert len(desk.models.did) == 3  # the tile, the first look, the last look

    def test_a_forgotten_look_is_not_answered(self, desk):
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: desk.asking.is_read((1, 1)))
        desk.models.gate.clear()
        desk.asking.look(at(1, 1), desk.answers.append)
        desk.until(lambda: len(desk.models.did) == 2)
        desk.asking.forget_look()
        desk.models.gate.set()
        desk.asking.promise(at(2, 2), desk.answers.append)
        desk.until(lambda: desk.answers == [2])

    def test_nothing_reaches_another_image(self, desk):
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: desk.asking.is_read((1, 1)))
        desk.models.gate.clear()
        desk.asking.promise(at(1, 1), desk.answers.append)
        desk.asking.promise(at(2, 2), desk.answers.append)
        desk.until(lambda: len(desk.models.did) == 2)
        desk.asking.show(shown("b", (100, 100)))
        desk.models.gate.set()
        desk.until(lambda: desk.asking.is_read((1, 1)))
        assert desk.answers == [] and ("a", (2, 2)) not in desk.models.did


class TestWords:
    def test_only_what_is_in_view_counts(self, desk, monkeypatch):
        monkeypatch.setattr(module, "TELL_SECONDS", 0.0)
        begin(desk)
        assert "0 of 9 parts" in desk.asking.words()
        assert "brush works" in desk.asking.words()
        desk.view = (0, 0, 400, 400)
        assert desk.asking.progress == (0, 1)
        desk.models.gate.set()
        desk.until(lambda: desk.asking.progress == (1, 1))
        assert desk.asking.words() == ""

    def test_a_click_while_it_reads_ahead(self, desk):
        desk.view = (600, 600, 700, 700)
        desk.asking.show(shown("a"))
        desk.until(lambda: desk.asking.is_read((600, 600)))
        desk.models.gate.clear()
        desk.until(lambda: desk.asking._reading is not None)
        desk.asking.promise(at(610, 610), desk.answers.append)
        assert "reading ahead" in desk.asking.words()

    def test_a_process_that_starts_again(self, desk):
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: desk.asking.is_read((1, 1)))
        desk.models.starting = "microsam"
        assert "starting again" in desk.asking.words()
        assert "outlines are kept" in desk.asking.words()


class TestFailures:
    def test_a_click_is_asked_once_more(self, desk):
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: desk.asking.is_read((1, 1)))
        desk.models.fails = [ModelError("stopped")]
        desk.asking.promise(at(1, 1), desk.answers.append)
        desk.until(lambda: desk.answers == [1])
        assert desk.told == []

    def test_then_it_is_told_and_the_next_click_tries_again(self, desk):
        desk.asking.show(shown("a", (100, 100)))
        desk.until(lambda: desk.asking.is_read((1, 1)))
        desk.models.fails = 2 * [ModelError("stopped")]
        desk.asking.promise(at(1, 1), desk.answers.append)
        desk.until(lambda: desk.told == ["outline the object"])
        assert desk.asking.owed == 0
        desk.asking.promise(at(2, 2), desk.answers.append)
        desk.until(lambda: desk.answers == [2])

    def test_reading_that_fails_twice_waits_for_the_user(self, desk):
        desk.models.fails = 9 * [ModelError("no memory")]
        desk.asking.show(shown("a"))
        desk.until(lambda: desk.told == ["prepare this image for clicking"])
        desk.wait(100)
        assert len(desk.models.did) == 2  # it does not go on by itself
        assert "Click to try again" in desk.asking.words()
        desk.models.fails.clear()
        desk.asking.promise(at(1, 1), desk.answers.append)
        desk.until(lambda: desk.answers == [1])


class TestPace:
    def test_outlines_wait_for_a_click_while_they_are_slow(self, desk):
        paced = []
        desk.asking.paced.connect(lambda: paced.append(desk.asking.on_click))
        desk.asking._times.extend(9 * [0.05] + [0.4])
        desk.asking._judge_pace()  # one slow one is no reason
        desk.asking._times.extend(10 * [0.2])
        desk.asking._judge_pace()
        desk.asking._times.extend(10 * [0.12])  # between the two: as it is
        desk.asking._judge_pace()
        desk.asking._times.extend(10 * [0.05])
        desk.asking._judge_pace()
        assert paced == [True, False]
