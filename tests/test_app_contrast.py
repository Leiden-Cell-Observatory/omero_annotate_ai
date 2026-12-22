"""Which grey values are black and white on screen (no Qt)."""

import numpy as np
import pytest

from omero_annotate_ai.app.contrast import contrast_limits

pytestmark = pytest.mark.unit


def seen(pixels: np.ndarray, value: float) -> float:
    """How bright ``value`` is shown, 0 to 1."""
    low, high = contrast_limits(pixels)
    return min(max((value - low) / (high - low), 0), 1)


@pytest.mark.parametrize("value", [700, 0, 1e-9, 1e12, -3.5])
def test_one_value_is_a_mid_grey(value):
    assert seen(np.full((20, 20), value), value) == pytest.approx(0.5)


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16])
def test_a_saturated_image_is_white(dtype):
    most = np.iinfo(dtype).max
    pixels = np.full((40, 40), most, dtype)
    assert seen(pixels, most) == 1
    pixels[3, 3:6] = most // 2  # fewer than one in a hundred
    assert seen(pixels, most) == 1 and seen(pixels, most // 2) == 0


def test_a_few_bright_pixels_are_seen_on_an_even_background():
    pixels = np.full((100, 100), 10, np.uint16)
    pixels[5, 5:15] = 300
    assert seen(pixels, 10) == 0 and seen(pixels, 300) == 1


def test_infinities_and_missing_values_do_not_count():
    pixels = np.random.default_rng(1).normal(100, 5, (100, 100)).astype(np.float32)
    expected = contrast_limits(pixels)
    pixels[:20], pixels[20:30], pixels[30:40] = np.inf, -np.inf, np.nan
    assert contrast_limits(pixels) == pytest.approx(expected, rel=0.03)
    assert contrast_limits(np.full((5, 5), np.nan)) == (0, 1)


def test_an_image_with_one_bit():
    pixels = np.eye(50, dtype=bool)
    assert contrast_limits(pixels) == (0, 1)
