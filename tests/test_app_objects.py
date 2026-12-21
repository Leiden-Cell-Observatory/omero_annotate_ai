"""The objects of one image and their undo history (no Qt)."""

import numpy as np
import pytest

from omero_annotate_ai.app.objects import Objects

pytestmark = pytest.mark.unit


def box(shape, y0, x0, y1, x1):
    mask = np.zeros(shape, bool)
    mask[y0:y1, x0:x1] = True
    return mask


class TestAdd:
    def test_add_keeps_existing_objects_and_returns_a_new_id(self):
        objects = Objects((20, 20))
        first = objects.add(box((20, 20), 0, 0, 10, 10))
        second = objects.add(box((20, 20), 5, 5, 15, 15))
        assert first != second and first and second
        assert (objects.labels[0:10, 0:10] == first).all()
        assert objects.labels[12, 12] == second
        assert objects.count == 2

    def test_nothing_free_adds_nothing(self):
        objects = Objects((10, 10))
        objects.add(box((10, 10), 0, 0, 10, 10))
        assert objects.add(box((10, 10), 2, 2, 4, 4)) == 0
        assert objects.count == 1

    def test_labels_are_read_only(self):
        objects = Objects((4, 4))
        with pytest.raises(ValueError):
            objects.labels[0, 0] = 3

    def test_starts_from_given_labels(self):
        start = np.zeros((6, 6), np.uint16)
        start[:2, :2], start[4:, 4:] = 3, 8
        objects = Objects((6, 6), start)
        assert objects.count == 2
        assert objects.add(box((6, 6), 2, 2, 3, 3)) == 9
        assert objects.labels.dtype == np.uint32
        start[0, 0] = 0
        assert objects.at(0, 0) == 3  # a copy, not the caller's array


class TestAt:
    def test_outside_and_background_are_zero(self):
        objects = Objects((10, 10))
        objects.add(box((10, 10), 0, 0, 5, 5))
        assert objects.at(-1, 5) == 0
        assert objects.at(5, 10) == 0
        assert objects.at(8, 8) == 0
        assert objects.at(1, 1) == 1


class TestProposal:
    def test_three_over_one_existing_adds_two_and_one_undo_removes_both(self):
        objects = Objects((30, 30))
        objects.add(box((30, 30), 0, 0, 10, 10))
        proposal = np.zeros((30, 30), np.uint32)
        proposal[1:9, 1:9] = 1  # on the existing object
        proposal[12:18, 12:18] = 2
        proposal[20:28, 20:28] = 3
        assert objects.add_proposal(proposal) == 2
        assert objects.count == 3
        objects.undo()
        assert objects.count == 1
        assert (objects.labels[12:, 12:] == 0).all()

    def test_partly_covered_object_adds_its_free_part(self):
        objects = Objects((10, 20))
        objects.add(box((10, 20), 0, 0, 10, 4))
        proposal = np.zeros((10, 20), np.uint32)
        proposal[:, 2:12] = 5  # 80 % free
        assert objects.add_proposal(proposal) == 1
        assert (objects.labels[:, :4] == 1).all()
        new = objects.at(0, 6)
        assert new not in (0, 1) and (objects.labels[:, 4:12] == new).all()

    def test_shape_mismatch_is_refused(self):
        with pytest.raises(ValueError, match="shape"):
            Objects((4, 4)).add_proposal(np.zeros((5, 5)))


class TestCutAndRemove:
    def test_cut_splitting_an_object_keeps_one_id(self):
        objects = Objects((10, 30))
        object_id = objects.add(box((10, 30), 0, 0, 10, 30))
        objects.cut(object_id, box((10, 30), 0, 10, 10, 20))
        assert set(np.unique(objects.labels)) == {0, object_id}
        assert objects.count == 1
        assert objects.labels[5, 15] == 0

    def test_cut_never_touches_another_object(self):
        objects = Objects((10, 10))
        a = objects.add(box((10, 10), 0, 0, 10, 5))
        b = objects.add(box((10, 10), 0, 5, 10, 10))
        objects.cut(a, box((10, 10), 0, 0, 10, 10))
        assert objects.count == 1 and objects.at(0, 7) == b

    def test_remove(self):
        objects = Objects((10, 10))
        a = objects.add(box((10, 10), 0, 0, 5, 5))
        objects.remove(a)
        assert objects.count == 0
        objects.undo()
        assert objects.at(0, 0) == a


class TestStroke:
    def test_stroke_is_recorded_and_undone(self):
        objects = Objects((10, 10))
        a = objects.add(box((10, 10), 0, 0, 5, 5))
        before = objects.labels.copy()
        after = before.copy()
        after[5:7, 0:5] = a  # extend
        after[8:, 8:] = objects.new_id()  # a new object
        objects.record_stroke(before, after)
        assert objects.count == 2
        assert objects.new_id() > int(after.max())
        objects.undo()
        assert np.array_equal(objects.labels, before)


class TestHistory:
    def test_undo_and_redo_over_many_random_operations(self):
        rng = np.random.default_rng(1)
        shape = (40, 50)
        objects = Objects(shape)
        states = [objects.labels.copy()]
        for _ in range(200):
            kind = rng.integers(5)
            y0, x0 = rng.integers(0, 35), rng.integers(0, 45)
            mask = box(
                shape, y0, x0, y0 + rng.integers(1, 15), x0 + rng.integers(1, 15)
            )
            ids = [int(i) for i in np.unique(objects.labels) if i]
            if kind == 0 or not ids:
                objects.add(mask)
            elif kind == 1:
                objects.cut(int(rng.choice(ids)), mask)
            elif kind == 2:
                objects.remove(int(rng.choice(ids)))
            elif kind == 3:
                proposal = np.zeros(shape, np.uint32)
                proposal[mask] = 1
                objects.add_proposal(proposal)
            else:
                after = objects.labels.copy()
                after[mask] = 0 if rng.integers(2) else objects.new_id()
                objects.record_stroke(objects.labels.copy(), after)
            if not np.array_equal(objects.labels, states[-1]):
                states.append(objects.labels.copy())
        for state in reversed(states[:-1]):
            objects.undo()
            assert np.array_equal(objects.labels, state)
        assert not objects.can_undo
        for state in states[1:]:
            objects.redo()
            assert np.array_equal(objects.labels, state)
        assert not objects.can_redo

    def test_a_new_change_clears_redo(self):
        objects = Objects((10, 10))
        objects.add(box((10, 10), 0, 0, 2, 2))
        objects.undo()
        assert objects.can_redo
        objects.add(box((10, 10), 5, 5, 7, 7))
        assert not objects.can_redo

    def test_a_change_that_changes_nothing_is_not_recorded(self):
        objects = Objects((10, 10))
        objects.remove(4)
        objects.cut(1, box((10, 10), 0, 0, 3, 3))
        assert not objects.can_undo
