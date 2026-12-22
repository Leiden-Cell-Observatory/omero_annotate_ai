"""How well a model finds objects: counted in objects, not in pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import fisher_exact


@dataclass(frozen=True, slots=True)
class Score:
    """Objects a person outlined (``truth``), how many of them the model found
    (``matched``) and how many it found that are not there (``extra``)."""

    truth: int = 0
    matched: int = 0
    extra: int = 0

    def __add__(self, other: Score) -> Score:
        return Score(
            self.truth + other.truth,
            self.matched + other.matched,
            self.extra + other.extra,
        )


def chance(a: tuple[int, int], b: tuple[int, int]) -> float:
    """How likely two (yes, no) counts differ this much by chance alone (Fisher's
    exact test). Objects of one image resemble each other, so it is a lower limit."""
    result: Any = fisher_exact([a, b])  # its type does not say what it has
    return float(result.pvalue)


def compare(ours: Score, theirs: Score) -> int:
    """Which of two models did better on the same images: 1 (ours), -1 (theirs), or 0
    when the difference may be chance.

    Counts what went right (objects found) against what went wrong (objects missed, and
    found where there are none).
    """
    a, b = ((s.matched, s.truth - s.matched + s.extra) for s in (ours, theirs))
    if chance(a, b) >= 0.05:
        return 0
    return 1 if a[0] * sum(b) > b[0] * sum(a) else -1


def match_objects(truth: np.ndarray, found: np.ndarray, iou: float = 0.5) -> Score:
    """Pair the objects of two label images one to one.

    Two objects are the same when their intersection over union is at least ``iou``.
    Of all possible pairings the one with the most pairs is taken.
    """
    if truth.shape != found.shape:
        raise ValueError(
            f"The two label images need the same size, not {truth.shape} and "
            f"{found.shape}"
        )
    truth_ids, truth_index = np.unique(truth, return_inverse=True)
    found_ids, found_index = np.unique(found, return_inverse=True)
    overlap = np.bincount(
        truth_index.ravel() * len(found_ids) + found_index.ravel(),
        minlength=len(truth_ids) * len(found_ids),
    ).reshape(len(truth_ids), len(found_ids))
    union = overlap.sum(axis=1, keepdims=True) + overlap.sum(axis=0) - overlap
    objects = np.ix_(truth_ids != 0, found_ids != 0)
    ratio = overlap[objects] / np.maximum(union[objects], 1)
    n_truth, n_found = ratio.shape
    same = ratio >= iou
    # The overlap itself only decides between pairings of the same size.
    rows, columns = linear_sum_assignment(
        same + ratio / (2 * max(n_truth, n_found, 1)), maximize=True
    )
    matched = int(same[rows, columns].sum())
    return Score(truth=n_truth, matched=matched, extra=n_found - matched)
