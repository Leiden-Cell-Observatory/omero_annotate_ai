"""The objects of one image and their undo history (no Qt)."""

import time
from functools import partial

import numpy as np
import pytest

from omero_annotate_ai.app.objects import Objects, Proposal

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
        assert objects.add_proposal(Proposal(proposal)) == 2
        assert objects.count == 3
        objects.undo()
        assert objects.count == 1
        assert (objects.labels[12:, 12:] == 0).all()

    def test_partly_covered_object_adds_its_free_part(self):
        objects = Objects((10, 20))
        objects.add(box((10, 20), 0, 0, 10, 4))
        proposal = np.zeros((10, 20), np.uint32)
        proposal[:, 2:12] = 5  # 80 % free
        assert objects.add_proposal(Proposal(proposal)) == 1
        assert (objects.labels[:, :4] == 1).all()
        new = objects.at(0, 6)
        assert new not in (0, 1) and (objects.labels[:, 4:12] == new).all()

    def test_sizes_stay_right_when_a_proposal_is_undone_and_done_again(self):
        objects = Objects((10, 20))
        objects.add(box((10, 20), 0, 0, 10, 4))
        proposal = np.zeros((10, 20), np.uint32)
        proposal[:, 2:12] = 5
        proposal[:, 15:17] = 9
        objects.add_proposal(Proposal(proposal))
        done = dict(objects.sizes)
        assert sorted(done.values()) == [20, 40, 80]
        objects.undo()
        assert objects.sizes == {1: 40}
        objects.redo()
        assert objects.sizes == done

    def test_sixty_thousand_objects_are_added_without_a_loop_over_them(self):
        """On the GUI thread of the app; one by one took 5 s on a large image."""
        proposal = np.zeros((1000, 1000), np.uint32)
        proposal[::4, ::4] = np.arange(1, 250 * 250 + 1).reshape(250, 250)
        objects, ready = Objects((1000, 1000)), Proposal(proposal)
        started = time.process_time()
        assert objects.add_proposal(ready) == 250 * 250
        assert time.process_time() - started < 0.4

    def test_shape_mismatch_is_refused(self):
        with pytest.raises(ValueError, match="shape"):
            Objects((4, 4)).add_proposal(Proposal(np.zeros((5, 5))))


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
                objects.add_proposal(Proposal(proposal))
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


class TestArraysFromElsewhere:
    """Labels and masks from files and models: any memory order, type or numbering."""

    @pytest.mark.parametrize("order", ["C", "F"])
    def test_edits_on_transposed_labels_are_kept(self, order):
        start = np.zeros((6, 4), np.uint32, order=order)
        start[0, 0] = 3
        objects = Objects((6, 4), start)
        added = objects.add(box((6, 4), 2, 1, 5, 3))
        assert (objects.labels[2:5, 1:3] == added).all() and objects.count == 2
        objects.undo()
        assert np.array_equal(objects.labels, start)
        objects.redo()
        assert objects.at(2, 1) == added
        objects.remove(3)
        assert objects.at(0, 0) == 0

    def test_a_transposed_stroke_lands_where_it_was_drawn(self):
        objects = Objects((6, 4))
        after = np.zeros((4, 6), np.uint32)
        after[1, 5] = 2
        objects.record_stroke(objects.labels.copy(), after.T)
        assert objects.at(5, 1) == 2 and objects.count == 1

    def test_ids_too_large_for_the_label_image_stay_apart(self):
        start = np.zeros((4, 4), np.int64)
        start[0, 0], start[1, 1], start[3, 3] = 5, 2**32 + 5, 2**40
        objects = Objects((4, 4), start)
        assert objects.count == 3
        assert len({objects.at(0, 0), objects.at(1, 1), objects.at(3, 3)}) == 3

    def test_the_largest_id_leaves_room_for_new_ones(self):
        start = np.zeros((4, 4), np.uint32)
        start[0, 0] = 2**32 - 1
        objects = Objects((4, 4), start)
        added = objects.add(box((4, 4), 2, 2, 3, 3))
        assert added and objects.at(2, 2) == added and objects.count == 2

    @pytest.mark.parametrize("bad", [-1, 0.5, np.nan, np.inf])
    def test_values_that_are_no_labels_are_refused(self, bad):
        labels = np.zeros((4, 4), np.float64)
        labels[0, 0] = bad
        with pytest.raises(ValueError, match="whole numbers"):
            Objects((4, 4), labels)
        with pytest.raises(ValueError, match="whole numbers"):
            Proposal(labels)
        objects = Objects((4, 4))
        with pytest.raises(ValueError, match="whole numbers"):
            objects.record_stroke(objects.labels.copy(), labels)
        assert objects.count == 0 and not objects.can_undo

    @pytest.mark.parametrize(
        ("dtype", "ids"),
        [(np.int64, (3_000_000_000, 2**40)), (np.float32, (1, 2)), (bool, (1, 1))],
    )
    def test_a_proposal_of_any_type_and_numbering(self, dtype, ids):
        proposal = np.zeros((8, 8), dtype)
        proposal[0:2, 0:2], proposal[5:7, 5:7] = ids
        objects = Objects((8, 8))
        assert objects.add_proposal(Proposal(proposal)) == len(set(ids))
        assert objects.count == len(set(ids))
        assert objects.at(1, 1) and objects.at(6, 6) and not objects.at(3, 3)

    def test_masks_of_another_shape_are_refused(self):
        objects = Objects((5, 5))
        added = objects.add(box((5, 5), 0, 0, 2, 2))
        for wrong in (np.ones((1, 5), bool), np.ones((6, 6), bool)):
            with pytest.raises(ValueError, match="shape"):
                objects.add(wrong)
            with pytest.raises(ValueError, match="shape"):
                objects.cut(added, wrong)
            with pytest.raises(ValueError, match="shape"):
                objects.record_stroke(objects.labels, wrong)
        assert objects.count == 1


class TestCount:
    def test_the_count_follows_every_change(self):
        rng = np.random.default_rng(1)
        objects = Objects((40, 40), rng.integers(0, 4, (40, 40)))
        for step in range(60):
            y, x = rng.integers(0, 30, 2)
            mask = np.zeros((40, 40), bool)
            mask[y : y + 10, x : x + 10] = True
            (
                partial(objects.add, mask),
                partial(objects.remove, int(rng.integers(1, 8))),
                partial(objects.cut, int(rng.integers(1, 8)), mask),
                objects.undo,
                objects.redo,
            )[step % 5]()
            assert objects.count == np.count_nonzero(np.unique(objects.labels))
