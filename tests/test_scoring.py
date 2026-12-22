"""Counting the objects a model finds against the ones a person outlined."""

import numpy as np
import pytest

from omero_annotate_ai.processing.scoring import (
    Score,
    chance,
    compare,
    match_objects,
    unmatched,
)


def labels(*boxes, shape=(40, 60)):
    """A label image with object ``i + 1`` filling box ``(y0, x0, y1, x1)``."""
    image = np.zeros(shape, np.uint16)
    for value, (y0, x0, y1, x1) in enumerate(boxes, start=1):
        image[y0:y1, x0:x1] = value
    return image


@pytest.mark.unit
class TestMatchObjects:
    def test_identical_masks_match_whatever_the_numbers(self):
        truth = labels((0, 0, 10, 10), (20, 20, 30, 40))
        assert match_objects(truth, truth) == Score(truth=2, matched=2, extra=0)
        renumbered = np.where(truth > 0, 70_000 - truth.astype(np.uint32), 0)
        assert match_objects(truth, renumbered) == Score(2, 2, 0)

    def test_one_object_split_in_two_is_one_match_and_one_extra(self):
        truth = labels((0, 0, 10, 20))
        found = labels((0, 0, 10, 13), (0, 13, 10, 20))
        assert match_objects(truth, found) == Score(truth=1, matched=1, extra=1)

    def test_two_objects_joined_into_one_are_not_both_found(self):
        truth = labels((0, 0, 10, 14), (0, 14, 10, 20))
        assert match_objects(truth, labels((0, 0, 10, 20))) == Score(2, 1, 0)

    def test_nothing_drawn_and_nothing_found_gives_zeros(self):
        nothing = labels()
        assert match_objects(nothing, nothing) == Score(0, 0, 0)
        assert match_objects(nothing, labels((0, 0, 5, 5))) == Score(0, 0, 1)
        assert match_objects(labels((0, 0, 5, 5)), nothing) == Score(1, 0, 0)

    def test_overlap_of_exactly_half_counts(self):
        truth = labels((0, 0, 10, 10))
        assert match_objects(truth, labels((0, 0, 10, 5))) == Score(1, 1, 0)
        assert match_objects(truth, labels((0, 0, 9, 5))) == Score(1, 0, 1)

    def test_pairs_are_one_to_one_and_as_many_as_possible(self):
        # At a low threshold both found objects overlap object 1, only the first
        # overlaps object 2: taking the best overlap first would leave one unpaired.
        truth = labels((0, 0, 1, 10), (0, 10, 1, 20))
        found = labels((0, 2, 1, 16), (0, 0, 1, 2))
        assert match_objects(truth, found, iou=0.2) == Score(2, 2, 0)

    def test_volumes_and_shapes(self):
        volume = np.stack([labels((0, 0, 5, 5))] * 3)
        assert match_objects(volume, volume) == Score(1, 1, 0)
        with pytest.raises(ValueError, match="same size"):
            match_objects(volume, volume[0])


@pytest.mark.unit
class TestScore:
    def test_scores_add_up_over_images(self):
        scores = [Score(5, 4, 1), Score(3, 3, 0)]
        assert sum(scores, Score()) == Score(truth=8, matched=7, extra=1)

    def test_says_which_objects(self):
        truth = labels((0, 0, 10, 10), (20, 20, 30, 40), (0, 40, 10, 50))
        found = labels((20, 20, 30, 40), (32, 0, 38, 9))
        assert unmatched(truth, found) == ([1, 3], [2])
        assert unmatched(truth, truth) == ([], [])


@pytest.mark.unit
class TestCompare:
    def test_better_worse_or_too_close(self):
        good, bad = Score(91, 83, 6), Score(91, 50, 6)
        assert (compare(good, bad), compare(bad, good)) == (1, -1)
        assert compare(good, Score(91, 80, 7)) == 0
        assert compare(good, good) == 0

    def test_objects_that_are_not_there_count_too(self):
        assert compare(Score(91, 83, 6), Score(91, 83, 80)) == 1

    def test_few_objects_prove_nothing(self):
        assert compare(Score(3, 3, 0), Score(3, 1, 0)) == 0
        assert compare(Score(), Score()) == 0
        assert chance((0, 0), (5, 1)) == 1
