"""Which grey values of an image are black and white on screen."""

from __future__ import annotations

import math

import numpy as np


def contrast_limits(pixels: np.ndarray) -> tuple[float, float]:
    """1st and 99.8th percentile of a plane, from about a million pixels of a large one.

    Infinities do not count. When almost all pixels have one value the few others decide;
    when all have, it is a mid grey, or white if it is the largest a camera can write.
    """
    step = max(1, round(math.sqrt(pixels.size / 1e6)))
    sample = pixels[::step, ::step].astype(float)  # 1-bit images have no percentiles
    sample = sample[np.isfinite(sample)]
    if not sample.size:
        return 0.0, 1.0
    low, high = np.percentile(sample, (1, 99.8))
    if low == high:
        low, high = sample.min(), sample.max()
    if high - low > 1e-6 * max(abs(low), abs(high)):
        return float(low), float(high)
    if pixels.dtype.kind == "u" and high == np.iinfo(pixels.dtype).max:
        return 0.0, float(high)
    half = abs(float(high)) or 1.0
    return high - half, high + half
