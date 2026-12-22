"""The second look at the outlines, on made-up images with planted mistakes (no Qt)."""

import cv2
import numpy as np
import pytest

from omero_annotate_ai.app.second_look import Lesson, look, reduced

pytestmark = pytest.mark.unit


def cells(seed, large=9, small=6, shape=(400, 480)):
    """A fluorescence image with 9 large and 6 small nuclei on a grid, and their
    outlines: 1 to 9 the large ones, 10 to 15 the small ones."""
    rng = np.random.default_rng(seed)
    labels = np.zeros(shape, np.int32)
    spots = [(50 + 100 * r, 50 + 95 * c) for r in range(4) for c in range(5)]
    rng.shuffle(spots)
    for n, (y, x) in enumerate(spots[: large + small], 1):
        axes = rng.integers(17, 22, 2) if n <= large else rng.integers(9, 11, 2)
        turn = int(rng.integers(180))
        cv2.ellipse(labels, (x, y), tuple(map(int, axes)), turn, 0, 360, n, -1)
    image = np.full(shape, 300, np.float32)
    for n in range(1, large + small + 1):
        image[labels == n] = rng.uniform(1500, 4000)
    image = cv2.GaussianBlur(image, (0, 0), 2) + rng.normal(0, 60, shape)
    return np.clip(image, 0, 65535).astype(np.uint16), labels.astype(np.uint32)


def places(image, labels, lesson=None, key="now"):
    lesson = lesson or Lesson()
    small = reduced(labels)
    assert lesson.start(image, small)
    return look(lesson, key, lesson.view(image), small)


def on(place, labels):
    return int(labels[round(place.y), round(place.x)])


class TestLook:
    @pytest.mark.parametrize("seed", range(5))
    def test_says_nothing_about_good_outlines(self, seed):
        assert places(*cells(seed)) == []

    @pytest.mark.parametrize("seed", range(5))
    def test_finds_forgotten_objects(self, seed):
        image, truth = cells(seed)
        mine = np.where(np.isin(truth, (2, 5, 12)), 0, truth)
        found = places(image, mine)
        assert {p.kind for p in found} == {"missing"}
        assert sorted(on(p, truth) for p in found) == [2, 5, 12]

    def test_four_outlines_are_enough_to_find_most_of_their_kind(self):
        large = other = 0
        for seed in range(5):
            image, truth = cells(seed)
            found = places(image, np.where(truth > 4, 0, truth))
            numbers = {on(p, truth) for p in found}
            large += len(numbers & {5, 6, 7, 8, 9})
            other += len(numbers - {5, 6, 7, 8, 9})
        assert large >= 20  # of 25
        assert other <= 1  # the small ones may be left out on purpose

    @pytest.mark.parametrize("seed", range(5))
    def test_finds_two_objects_in_one_outline(self, seed):
        image, truth = cells(seed)
        (ay, ax), (by, bx) = (
            np.argwhere(truth == n).mean(0).astype(int) for n in (1, 2)
        )
        mine = np.where(truth == 2, 1, truth).astype(np.int32)
        bridge = np.zeros(truth.shape, np.uint8)
        cv2.line(bridge, (int(ax), int(ay)), (int(bx), int(by)), 1, 6)
        mine[(bridge > 0) & (mine == 0)] = 1
        assert ("two", 1) in {(p.kind, p.object_id) for p in places(image, mine)}

    def test_finds_an_outline_that_takes_in_background(self):
        image, truth = cells(3)
        body = (truth == 4).view(np.uint8)
        wide = body | np.roll(body, (10, 10), (0, 1))
        mine = np.where((wide > 0) & (truth == 0), 4, truth)
        assert [(p.kind, p.object_id) for p in places(image, mine)] == [("wide", 4)]

    def test_finds_an_outline_of_half_an_object(self):
        image, truth = cells(4)
        y = int(np.argwhere(truth == 4)[:, 0].mean())
        mine = truth.copy()
        mine[:y][mine[:y] == 4] = 0
        (found,) = places(image, mine)
        assert (found.kind, found.object_id) == ("short", 4)  # and not also "missing"

    def test_a_large_image_is_looked_at_reduced(self):
        image, truth = cells(2)
        image, truth = (np.kron(a, np.ones((6, 6), a.dtype)) for a in (image, truth))
        assert max(reduced(truth).shape) == 800
        (found,) = places(image, np.where(truth == 3, 0, truth))
        assert on(found, truth) == 3


class TestLesson:
    def test_notices_that_the_rule_changed(self):
        """Small nuclei were outlined in the first images, and then no longer."""
        lesson = Lesson()
        for n in range(4):
            assert places(*cells(n), lesson, str(n)) == []
        image, truth = cells(9)
        found = places(image, np.where(truth > 9, 0, truth), lesson)
        assert sorted(on(p, truth) for p in found) == list(range(10, 16))

    def test_follows_a_rule_that_does_not_change(self):
        """Never outlined, so never asked about: small nuclei are not objects here."""
        lesson = Lesson()
        for n in range(4):
            image, truth = cells(n)
            found = places(image, np.where(truth > 9, 0, truth), lesson, str(n))
        assert all(on(p, truth) > 9 for p in found)

    def test_says_nothing_before_there_is_something_to_learn_from(self):
        image, truth = cells(0)
        assert not Lesson().start(image, reduced(np.where(truth > 2, 0, truth)))

    def test_is_the_same_the_next_day(self, tmp_path):
        lesson = Lesson()
        for n in range(3):
            places(*cells(n), lesson, str(n))
        lesson.save(tmp_path / "lesson.npz")
        kept = Lesson.load(tmp_path / "lesson.npz")
        image, truth = cells(9)
        mine = np.where(truth > 9, 0, truth)
        assert places(image, mine, kept) == places(image, mine, lesson)

    @pytest.mark.parametrize("content", [None, b"", b"PK\x03\x04 broken"])
    def test_a_damaged_file_is_a_new_start(self, tmp_path, content):
        path = tmp_path / "lesson.npz"
        if content is not None:
            path.write_bytes(content)
        assert Lesson.load(path) == Lesson()
