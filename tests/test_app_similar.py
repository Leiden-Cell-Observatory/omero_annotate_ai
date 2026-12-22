"""Where more objects like the ones already outlined are (``app/similar.py``)."""

from __future__ import annotations

import numpy as np
import pytest

from omero_annotate_ai.app.similar import Likeness, Suggested
from tests.test_app_annotate import CENTRES, SHAPE, picture, truth

pytestmark = pytest.mark.unit


class TestLikeness:
    def test_three_objects_point_at_the_others(self):
        pixels, labels = picture(1), truth(1)
        likeness = Likeness()
        likeness.learn(pixels, np.where(labels <= 2, labels, 0))
        assert not likeness.enough and likeness.places(pixels, labels > 0) == []
        likeness.learn(pixels, np.where(labels == 3, labels, 0))
        places = likeness.places(pixels, (labels > 0) & (labels <= 3))
        assert {int(labels[at]) for at in places[:9]} == set(range(4, 13))

    def test_it_works_on_another_image_with_other_contrast(self):
        likeness = Likeness()
        likeness.learn(picture(1), truth(1))
        darker = (picture(2) / 3).astype(np.uint16)
        places = likeness.places(darker, np.zeros(SHAPE, bool))
        assert {int(truth(2)[at]) for at in places[:12]} == set(range(1, 13))
        assert (
            likeness.places(np.full(SHAPE, 7, np.uint16), np.zeros(SHAPE, bool)) == []
        )

    def test_only_outlines_like_the_known_ones_fit(self):
        pixels, labels = picture(1), truth(1)
        likeness = Likeness()
        likeness.learn(pixels, labels)
        assert likeness.fits(pixels, labels == 5) is not None
        ys, xs = np.indices(SHAPE)
        between = (ys - 56) ** 2 + (xs - 60) ** 2 <= 13**2
        assert likeness.fits(pixels, between) is None  # background
        assert likeness.fits(pixels, (labels > 0) | (ys < 100)) is None  # too large
        assert likeness.fits(pixels, (ys < 5) & (xs < 5)) is None  # too small

    def test_the_same_object_is_suggested_once(self):
        labels, suggested = truth(1), Suggested()
        likeness = Likeness()
        likeness.learn(picture(1), labels)
        one = likeness.fits(picture(1), labels == 5)
        assert suggested.add(one) and not suggested.add(one)
        assert suggested.add(likeness.fits(picture(1), labels == 6))
        assert suggested.at(*CENTRES[4]) is one and suggested.at(0, 0) is None
        assert (
            suggested.waiting(np.where(labels == 5, labels, 0)) == suggested.found[1:]
        )
