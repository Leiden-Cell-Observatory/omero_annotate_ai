"""How well a model finds objects: counted in objects, not in pixels."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.stats import fisher_exact

from ..bundle import count_labels

IOU = 0.5
"""The part of two objects together that both cover, from which they are the same."""

RULE = {
    "version": 1,  # raise it when the same outlines would get another score
    "same_object_iou": IOU,
    "pairs": "one to one, as many as possible",
}
"""How objects are compared, as a model's record tells it."""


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


def match_objects(truth: np.ndarray, found: np.ndarray, iou: float = IOU) -> Score:
    """Count the objects of two label images that are the same (see
    :func:`unmatched`)."""
    missed, extra = unmatched(truth, found, iou)
    n_truth = count_labels(truth)
    return Score(truth=n_truth, matched=n_truth - len(missed), extra=len(extra))


def unmatched(
    truth: np.ndarray, found: np.ndarray, iou: float = IOU
) -> tuple[list[int], list[int]]:
    """The labels in ``truth`` that ``found`` misses, and those in ``found`` that are
    not in ``truth``, when the objects are paired one to one.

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
    paired = same[rows, columns]
    missed = np.delete(truth_ids[truth_ids != 0], rows[paired])
    extra = np.delete(found_ids[found_ids != 0], columns[paired])
    return missed.tolist(), extra.tolist()
