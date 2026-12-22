"""What travels with a trained model: which images it learned from, how, and how well
it did, so that somebody else can judge it and train it again.

:func:`describe_model` puts this together after a training; the result is a
:class:`ModelInfo`, kept as a JSON file next to the model on disk and on OMERO (see
:mod:`omero_annotate_ai.omero.model_files`).
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tifffile
from scipy.stats import binomtest

from ..bundle import pixel_digest, slug
from ..core.annotation_config import AnnotationConfig
from ..rows import Row, rows_from_frame
from ..sharing import without_paths
from ..words import count
from .scoring import RULE, Score, chance
from .trainers import load_training_data

FORMAT = "omero-annotate-ai model record 1"

DIGESTS = {
    "model": "SHA-256 of the model file",
    "images": "SHA-256 of an image's data type, shape and pixel values, as "
    "omero_annotate_ai.bundle.pixel_digest computes it",
}

_COUNTED = ("images", "truth", "matched", "extra")

_SPLITS = {"training": "train", "validation": "val", "test": "test"}


@dataclass(frozen=True)
class ModelInfo:
    """A model trained on a training set.

    ``score`` counts objects on the test images: ``images``, ``truth`` (outlined by a
    person), ``matched`` (found) and ``extra`` (found, but not there); ``score_half``
    is the same for a model trained on half of the images. ``record`` holds the rest,
    see :func:`describe_model`. ``file_id`` is the model's file on OMERO.
    """

    name: str
    file_id: int | None
    created: str
    trained_on: int
    score: dict[str, int]
    score_half: dict[str, int] | None
    digest: str
    record: dict[str, Any] = field(default_factory=dict, compare=False, repr=False)

    @property
    def file_name(self) -> str:
        """The model's file name everywhere: two models never share one, and an
        outline's ``segmented_with`` says exactly which file drew it."""
        return f"{slug(self.name)[:80]}_{self.digest[:8]}"

    def to_json(self) -> str:
        """The record as people and programs read it."""
        return json.dumps(
            {"format": FORMAT, **asdict(self), "digests": DIGESTS},
            indent=1,
            ensure_ascii=False,
        )

    @classmethod
    def from_json(cls, text: str) -> ModelInfo:
        """Read :meth:`to_json`; raises ``ValueError`` for anything else.

        Everybody in an OMERO group can attach a record, and name and digest become a
        file name on the computers of the others, so they are checked here.
        """
        try:
            data = json.loads(text)
            if data["format"] != FORMAT:
                raise ValueError(f"Not a model record this version reads: {data}")
            info = cls(**{name: data[name] for name in cls.__dataclass_fields__})
            if not re.fullmatch("[0-9a-f]{64}", info.digest):
                raise ValueError(f"Not a SHA-256 digest: {info.digest!r}")
            datetime.fromisoformat(info.created)
            half = info.score if info.score_half is None else info.score_half
            for score in (info.score, half):
                counts = [score[key] for key in _COUNTED]
                if not all(type(n) is int and 0 <= n < 2**31 for n in counts):
                    raise ValueError(f"Not a score: {score!r}")
            kinds = (info.name, str), (info.trained_on, int), (info.record, dict)
            if not all(isinstance(value, kind) for value, kind in kinds):
                raise ValueError("Not a model record: name, trained_on or record")
            return info
        except (KeyError, TypeError, RecursionError) as error:
            raise ValueError(f"Not a model record: {error!r}") from error


def file_sha256(path: Path) -> str:
    """SHA-256 of a file, whatever its size."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _total_if(scores: Mapping[str, Score] | None) -> dict[str, int] | None:
    return None if scores is None else total(scores)


def total(scores: Mapping[str, Score]) -> dict[str, int]:
    """The scores of several images as one (see :class:`ModelInfo`)."""
    return {"images": len(scores), **asdict(sum(scores.values(), Score()))}


def describe_model(
    name: str,
    config: AnnotationConfig,
    export_dir: Path,
    result: Mapping[str, Any],
    scores: Mapping[str, Score],
    scores_half: Mapping[str, Score] | None = None,
    *,
    scores_untrained: Mapping[str, Score] | None = None,
    scores_learned: Mapping[str, Score] | None = None,
    scored_with: Mapping[str, Any] | None = None,
    scored_by: str | None = None,
    found: Mapping[str, np.ndarray] | None = None,
    mistakes: Mapping[str, Mapping[str, Any]] | None = None,
) -> ModelInfo:
    """Describe a model right after its training.

    Args:
        name: What people call the model.
        config: The training set's config.
        export_dir: The folder trained on, as ``export_training_set`` wrote it.
        result: The content of ``training_result.json``.
        scores: The model's score on each test image, by annotation ID.
        scores_half: The same for a model trained on half of the images.
        scores_untrained: The same for the model the training started from.
        scores_learned: The model's score on some images it learned from.
        scored_with: The settings all of them were run with on the test images.
        scored_by: The model that was run, as ``ModelWorkers.made_with`` tells it: with
            its package's version, device and number type.
        found: The outlines it found on each test image, by annotation ID. Their
            digests go into the record; ``model_files.save_model`` keeps them.
        mistakes: What the model got wrong on each test image, by annotation ID; kept
            with the image in the record.

    The ``record`` has the ``set`` (with its server, channels and seed), every image
    with where it is, how it was used and the digests of the pixels trained on, the
    ``training`` (settings, seed, starting weights, a ``command`` to repeat it) and
    its ``environment``. Paths on this computer are left out.
    """
    extras = dict(result["extras"])
    images = _images(
        export_dir,
        set(extras.get("left_out", ())),
        scores,
        found or {},
        mistakes or {},
    )
    params = dict(result["params"])
    return ModelInfo(
        name=name,
        file_id=None,
        created=datetime.now(UTC).isoformat(timespec="seconds"),
        trained_on=sum(i["split"] == "training" and i["used"] for i in images),
        score=total(scores),
        score_half=_total_if(scores_half),
        digest=file_sha256(Path(result["model_path"])),
        record=without_paths(
            {
                "set": {
                    "name": config.name,
                    "table_id": config.identity.table_id,
                    "local_id": config.identity.local_uuid,
                    "omero_server": None
                    if config.omero_server is None
                    else config.omero_server.model_dump(mode="json", exclude_none=True),
                    "annotated_channel": config.label_channel(),
                    "trained_channels": config.training_channels(),
                    "seed": config.split.seed,
                },
                "training": {
                    "trainer": result["trainer"],
                    "version": result["package_version"],
                    "params": params,
                    "command": _command(str(result["trainer"]), params),
                    **{
                        key: extras[key]
                        for key in (
                            "device",
                            "pretrained_digest",
                            "train_losses",
                            "test_losses",
                        )
                        if key in extras
                    },
                },
                "environment": result["environment"],
                "scoring": {
                    "rule": RULE,
                    "software": f"omero-annotate-ai {version('omero-annotate-ai')}",
                    "model": scored_by,
                    "params": dict(scored_with or {}),
                    "untrained": _total_if(scores_untrained),
                    "learned": _total_if(scores_learned),
                },
                "images": images,
            }
        ),
    )


def _command(trainer: str, params: Mapping[str, Any]) -> str:
    """The shell command that repeats a training on the exported images."""
    settings = [
        word
        for key, value in params.items()
        if key != "normalize"  # follows from the export
        for word in ("--set", f"{key}={json.dumps(value)}")
    ]
    return shlex.join(
        [
            *("omero-annotate-ai", "train", "EXPORT_FOLDER"),
            *("--trainer", trainer, "--output", "OUTPUT_FOLDER"),
            *settings,
        ]
    )


def _images(
    export_dir: Path,
    left_out: set[str],
    scores: Mapping[str, Score],
    found: Mapping[str, np.ndarray],
    mistakes: Mapping[str, Mapping[str, Any]],
) -> list[dict[str, Any]]:
    tables = [*export_dir.glob("table_*.csv"), export_dir / "tracking_table.csv"]
    frame = pd.read_csv(tables[0], keep_default_na=False)
    rows = {row.annotation_id: row for row in rows_from_frame(frame)}
    data = load_training_data(export_dir)
    return [
        {
            "split": split,
            "used": image_path.stem not in left_out,
            **_where(rows[image_path.stem]),
            "image_digest": pixel_digest(np.asarray(tifffile.imread(image_path))),
            "mask_digest": pixel_digest(mask := np.asarray(tifffile.imread(mask_path))),
            "n_objects": int(np.count_nonzero(np.unique(mask))),
            **(
                {"score": asdict(scores[image_path.stem])}
                if image_path.stem in scores
                else {}
            ),
            **(
                {"found_digest": pixel_digest(found[image_path.stem])}
                if image_path.stem in found
                else {}
            ),
            **(
                {"mistakes": dict(mistakes[image_path.stem])}
                if image_path.stem in mistakes
                else {}
            ),
        }
        for split, short in _SPLITS.items()
        for image_path, mask_path in data.pairs(short)
    ]


def _where(row: Row) -> dict[str, Any]:
    """Which pixels a unit is: enough to find them again on the server."""
    return {
        "annotation_id": row.annotation_id,
        "image": row.image_uri,
        "image_name": row.image_name,
        "well": row.well,
        "field": row.field,
        "conditions": row.well_metadata,
        "level": row.level,
        "timepoint": row.timepoint,
        "z": [row.z_start, row.z_end] if row.z_start >= 0 else row.z_slice,
        "projection": row.projection,
        "patch": [row.patch_x, row.patch_y, row.patch_width, row.patch_height]
        if row.is_patch
        else None,
    }


def outdated(info: ModelInfo, rows: Iterable[Row]) -> str:
    """What changed in the set (its ``rows`` now) since the model was trained, as a
    sentence for the user; empty when the model still fits it.

    The record's mask digests are the ones the set keeps, so every corrected outline
    counts, whoever drew it.
    """
    now = {r.annotation_id: r for r in rows if r.processed and not r.excluded}
    then = {i["annotation_id"]: i for i in info.record["images"]}
    learned = {k for k, i in then.items() if i["split"] != "test"}
    new = sum(r.category != "test" for k, r in now.items() if k not in then)
    changed = {
        k
        for k, i in then.items()
        if k in now and now[k].mask_digest != i["mask_digest"]
    }
    parts = [
        text.format(count(number, "image"))
        for text, number in (
            ("{} added", new),
            ("outlines changed in {}", len(changed & learned)),
            ("{} left out", len(learned - now.keys())),
        )
        if number
    ]
    told = [f"Since this model was trained: {', '.join(parts)}."] if parts else []
    if changed - learned or (then.keys() - learned) - now.keys():
        told.append("Test images changed, so its score is out of date.")
    return " ".join(told)


@dataclass(frozen=True)
class Weakest:
    """The condition a model does worst under, if the test images show one."""

    words: str = ""
    condition: tuple[str, str] | None = None

    def concerns(self, rows: Iterable[Row]) -> bool:
        """Whether one of ``rows`` (the ones nobody has checked) has the condition."""
        if self.condition is None:
            return False
        key, value = self.condition
        return any(row.well_metadata.get(key) == value for row in rows)


def weakest_kept(config: AnnotationConfig) -> Weakest:
    """What a set outlined by a model keeps of :func:`weakest_condition`: whoever saves
    or opens it need not have the model's record."""
    kept = config.own_extension().get("run", {}).get("weakest") or {}
    if not kept.get("condition"):
        return Weakest()
    key, value = kept["condition"]
    return Weakest(str(kept["words"]), (str(key), str(value)))


ENOUGH_IMAGES, ENOUGH_OBJECTS = 2, 10
"""Test images and objects a condition needs before it is compared with the others."""

_TOO_FEW = (
    "Too few test images to tell whether the model does worse under some conditions "
    "than under others."
)


def _missed(score: Score) -> tuple[int, int]:
    """Objects that went wrong, and right."""
    return score.truth - score.matched, score.matched


def _not_there(score: Score) -> tuple[int, int]:
    return score.extra, score.matched


def _worse(
    images: Sequence[Score],
    others: Score,
    count: Callable[[Score], tuple[int, int]],
    tests: int,
) -> tuple[float, bool]:
    """How much larger the part that goes wrong is on ``images`` than on the ``others``
    (0 when chance may explain it), and whether that is so without any one of them.

    Objects of one image go wrong together. Counted as if they were independent, one odd
    image is enough to make a condition look bad.
    """

    def gap(scores: Sequence[Score]) -> float:
        here, there = count(sum(scores, Score())), count(others)
        if not sum(here) or not sum(there) or chance(here, there) * tests >= 0.05:
            return 0.0
        return max(here[0] / sum(here) - there[0] / sum(there), 0.0)

    rest = [[*images[:i], *images[i + 1 :]] for i in range(len(images))]
    return gap(images), all(gap(scores) for scores in rest)


def weakest_condition(info: ModelInfo) -> Weakest:
    """The condition under which the model does worse than under the others: it misses
    more of the objects, or more of what it draws is not there. In sentences with the
    numbers, and with what it does to counts when the test images show that.

    A model that misses more objects in treated wells than in untreated ones looks like
    an effect of the treatment, and the score over all test images does not show it.
    Only a gap that chance hardly gives is named (corrected for the number of
    comparisons), and only when no single image makes it; with too few test images it
    says that instead.
    """
    groups: dict[tuple[str, str], list[Score]] = {}
    tested = [
        (i["conditions"], Score(**i["score"]))
        for i in info.record["images"]
        if "score" in i
    ]
    for conditions, score in tested:
        for condition in conditions.items():
            groups.setdefault(condition, []).append(score)
    everything = sum((score for _, score in tested), Score())
    compared = {c: scores for c, scores in groups.items() if len(scores) < len(tested)}
    worst, largest, too_few = Weakest(), 0.0, False
    for condition, scores in compared.items():
        here = sum(scores, Score())
        others = Score(
            everything.truth - here.truth,
            everything.matched - here.matched,
            everything.extra - here.extra,
        )
        too_few |= min(here.truth, others.truth) < ENOUGH_OBJECTS
        if min(len(scores), len(tested) - len(scores)) < ENOUGH_IMAGES:
            too_few = True
            continue
        gaps: dict[Callable[[Score], tuple[int, int]], float] = {}
        for kind in (_missed, _not_there):
            if min(sum(kind(here)), sum(kind(others))) < ENOUGH_OBJECTS:
                continue
            gap, sure = _worse(scores, others, kind, 2 * len(compared))
            if gap and sure:
                gaps[kind] = gap
            too_few |= bool(gap) and not sure
        if gaps and max(gaps.values()) > largest:
            largest = max(gaps.values())
            words = _weak_words(
                condition,
                len(scores),
                here,
                others,
                _missed in gaps,
                _not_there in gaps,
            )
            worst = Weakest(words, condition)
    return worst if worst.condition or not too_few else Weakest(_TOO_FEW)


def _weak_words(
    condition: tuple[str, str],
    images: int,
    here: Score,
    others: Score,
    misses: bool,
    draws: bool,
) -> str:
    key, value = condition
    where, tests = f"where {key} is {value}", f"in {images} test images"
    said: list[str] = []
    if misses:
        said.append(
            f"The model misses most {where}: it found {here.matched} of {here.truth} "
            f"objects {tests}, against {others.matched} of {others.truth} in the others."
        )
    if draws:
        said.append(
            f"{'It also' if misses else 'The model'} draws most objects that are not "
            f"there {'under that condition' if misses else where}: {here.extra} of the "
            f"{here.matched + here.extra} it drew {tests}, against {others.extra} of "
            f"{others.matched + others.extra} in the others."
        )
    off = _counts_off(here, others)
    said.append(
        f"Its counts come out too {'low' if off < 0 else 'high'} there, which can look "
        "like a real difference."
        if off
        else "A difference in counts there can come from the model."
    )
    return " ".join(said)


def _counts_off(here: Score, others: Score) -> int:
    """Whether counts come out too low (-1) or too high (1) compared with the others; 0
    when the test images do not show it: what is missed and what is drawn, but not
    there, make up for each other."""
    missed, extra = here.truth - here.matched, here.extra
    if binomtest(extra, missed + extra).pvalue >= 0.05:
        return 0
    ratio, usual = ((s.matched + s.extra) / max(s.truth, 1) for s in (here, others))
    off = 1 if extra > missed else -1
    return off if (ratio - usual) * off > 0 else 0
