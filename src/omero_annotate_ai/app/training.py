"""Training a model on a training set, from its labels to a model kept with it (no Qt).

:mod:`omero_annotate_ai.app.step_train` runs these steps, each on the right thread:

1. :func:`make_folder` writes everything a training needs into one folder.
2. A ``Job`` with :func:`arguments` trains in it.
3. :func:`score` counts what the model finds on the test images, before and after
   training, with the same settings.
4. :func:`keep` puts the model and its record with the set, :func:`publish` on OMERO.

The rest puts results in words (:func:`advice`).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import binomtest
from tifffile import imread

from ..omero import model_files
from ..processing.model_record import (
    ModelInfo,
    describe_model,
    outdated,
    weakest_condition,
)
from ..processing.scoring import Score, compare, match_objects, unmatched
from ..processing.trainers import load_training_data
from ..processing.training_functions import default_export_dir, export_training_set
from ..rows import Row
from ..words import are, count
from . import envs
from .models import ModelWorkers, defaults

logger = logging.getLogger(__name__)

TRAINERS = {"cellpose4": "cellpose", "cellpose3": "cellpose", "microsam": "microsam2"}
"""The models that can be trained, and what ``omero-annotate-ai train`` calls that."""
ROUNDS = {"cellpose4": 100, "cellpose3": 100, "microsam": 10}
"""How often a training goes over the images; a round of micro-SAM takes 100 cut-outs."""


@dataclass(frozen=True)
class Recipe:
    """What to train, and from which model."""

    family: str
    start: str = ""
    """A version of the model, or the file of one trained on this training set."""
    rounds: int = 0

    @property
    def settings(self) -> dict[str, Any]:
        """How the model is run on the test images, before and after the training."""
        usual = defaults(self.family)
        if Path(self.start).is_absolute():
            return {**usual, "own_model": self.start}
        return {**usual, "variant": self.start or usual["variant"]}


LEAST_TRAINING = 5
LEARNED = 5
"""How many of the images it learned from a new model is also run on: one that finds
nothing in those either is broken, not just in need of more images."""
FEW_TESTS = 3
"""With fewer test images than this, the page says that the score means little."""

MANIFEST, IMAGES, RESULT = "training.json", "images", "result"


class Stopped(Exception):
    """The user stopped the training."""


Told = Callable[[str, int, int], None]
"""Told what is done, how many of how many; raises :class:`Stopped` to end it."""


# --- What the step needs to know -----------------------------------------------------


@dataclass(frozen=True)
class Model:
    """A model of the set, and where it is."""

    info: ModelInfo
    here: bool
    on_omero: bool
    outdated: str
    """What changed in the set since, in words."""


@dataclass(frozen=True)
class Facts:
    """The set as far as training goes, read on the IO worker."""

    rows: Sequence[Row]
    learn: int
    check: int
    test: int
    problem: str
    """Why no model can be trained; empty when one can."""
    warning: str
    label: tuple[str, ...]
    """Images to label to solve the problem or the warning."""
    no_gpu: str
    """Why training here would be slow; empty with an NVIDIA GPU that computes well."""
    installed: frozenset[str]
    """The models that can be trained on this computer."""
    models: tuple[Model, ...]


def read(ts: Any) -> Facts:
    if not ts.is_local:
        ts.refresh()
    rows = ts.units()
    drawn = [r for r in rows if r.processed and not r.excluded]
    learn, check, test = (
        sum(r.category == category for r in drawn)
        for category in ("training", "validation", "test")
    )
    problem, label = _refusal(ts, rows, learn, check)
    warning = ""
    if not problem:
        warning, label = _test_warning(rows, test)
    return Facts(
        rows,
        learn,
        check,
        test,
        problem,
        warning,
        label,
        _no_gpu(),
        frozenset(family for family in TRAINERS if envs.prefix(family) is not None),
        tuple(models(ts, rows)),
    )


def _no_gpu() -> str:
    """The trainers use NVIDIA GPUs only. Cellpose could train on a Mac's GPU too (in
    32 bits, unlike its default for running), but nobody has checked what it learns."""
    if envs.processor_only("cellpose4"):
        return "Models gave wrong results on the graphics card of this computer."
    if envs.has_nvidia():
        return ""
    if sys.platform == "darwin":
        return "Training does not use the graphics chip of a Mac."
    return "This computer has no NVIDIA graphics card."


def _open(rows: Sequence[Row], category: str) -> list[str]:
    return [r.annotation_id for r in rows if not r.processed and r.category == category]


def _refusal(
    ts: Any, rows: Sequence[Row], learn: int, check: int
) -> tuple[str, tuple[str, ...]]:
    config = ts.config
    if not ts.may_write:
        return "You can look at this training set, but not keep a model with it.", ()
    if config.sampling.volumetric:
        return "These are 3D labels. The app trains on flat images only.", ()
    if len(config.training_channels()) > 1:
        return "The app trains on one channel, and this training set has more.", ()
    more = max(LEAST_TRAINING - learn, 0), max(1 - check, 0)
    if not any(more):
        return "", ()
    text = (
        f"Label {count(sum(more), 'more image')} first: there are too few labelled "
        "images to train with."
    )
    ids = (
        *_open(rows, "training")[: more[0]],
        *_open(rows, "validation")[: more[1]],
    )
    if len(ids) < sum(more):
        return (
            "This training set is too small to train with. Make a new one with more "
            "images.",
            (),
        )
    return text, ids


def _test_warning(rows: Sequence[Row], test: int) -> tuple[str, tuple[str, ...]]:
    ids = tuple(_open(rows, "test"))
    if test >= FEW_TESTS or (test and not ids):
        return "", ()
    text = (
        f"Only {are(test, 'test image')} labelled: that says little about how good "
        "the model is."
        if test
        else "No test image is labelled, so the model cannot be tested."
    )
    return text, ids


def family_of(info: ModelInfo) -> str:
    """Which model it is a trained version of, as the app calls them; "" for one the app
    cannot run."""
    trained = info.record["training"]
    major = str(trained["version"]).partition(".")[0]
    for family in TRAINERS:
        if trained["trainer"] == TRAINERS[family] and (
            family == "microsam" or family.endswith(major)
        ):
            return family
    return ""


def folder_of_models(ts: Any) -> Path:
    return ts.bundle_dir / "models"


def models(ts: Any, rows: Sequence[Row]) -> list[Model]:
    """The set's models, newest first: those on OMERO and those only on this computer
    (trained here, and not attached because the connection was lost)."""
    here = {m.digest: m for m in model_files.local_models(folder_of_models(ts))}
    there = (
        {}
        if ts.is_local
        else {m.digest: m for m in model_files.list_models(ts.conn, ts.table_id)}
    )
    found: list[Model] = []
    for digest, info in {**here, **there}.items():
        try:
            changed = outdated(info, rows)
            advice(info, rows)  # reads what the page will show of it
            about(info)
            mistakes_of(info)
        except (KeyError, TypeError, ValueError, AttributeError):
            logger.warning("The record of model %s is damaged", info.name)
            continue
        found.append(Model(info, digest in here, digest in there, changed))
    return sorted(found, key=lambda m: m.info.created, reverse=True)


# --- One folder with everything a training needs ----------------------------------------


def folder_here(ts: Any) -> Path:
    """Where this computer trains; emptied before and after."""
    ref = ts.bundle_dir if ts.is_local else ts.table_id
    return default_export_dir(ref, ts.name, ts.home) / "training"


def make_folder(ts: Any, folder: Path, name: str, recipe: Recipe) -> int:
    """Export the training set's labelled images into ``folder`` (new); how many the
    model learns from."""
    folder.mkdir(parents=True)
    # First, so that remove() also knows a folder whose making was stopped.
    (folder / MANIFEST).write_text("{}", encoding="utf-8")
    images = folder / IMAGES
    export_training_set(
        ts.bundle_dir if ts.is_local else ts.table_id,
        images,
        ts.conn,
        apply_normalization=False,  # the models do it, in training as in the app
        home=ts.home,
    )
    # The export leaves its log file open, which on Windows stops the folder's removal.
    for handler in logging.getLogger("omero_annotate_ai.training").handlers:
        handler.close()
    pairs = load_training_data(images).pairs("train")
    learn = sum(bool(np.any(imread(mask))) for _, mask in pairs)
    manifest = {"name": name, "images": learn, "recipe": asdict(recipe)}
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return learn


def _manifest(folder: Path) -> dict[str, Any]:
    return json.loads((folder / MANIFEST).read_text(encoding="utf-8"))


def recipe_of(folder: Path) -> Recipe:
    return Recipe(**_manifest(folder)["recipe"])


def arguments(folder: Path) -> list[str]:
    """For Python, to train on the images in ``folder``."""
    recipe = recipe_of(folder)
    start = recipe.settings["own_model"] or recipe.settings["variant"]
    return [
        *("-m", "omero_annotate_ai.cli", "train", str(folder / IMAGES)),
        *("--trainer", TRAINERS[recipe.family], "--output", str(folder / RESULT)),
        *("--set", "model_name=model"),
        *("--set", f"pretrained_model={start}"),
        *("--set", f"epochs={recipe.rounds or ROUNDS[recipe.family]}"),
    ]


def remove(folder: Path) -> None:
    """Delete a folder :func:`make_folder` made; anything else is left alone."""
    if (folder / MANIFEST).is_file():
        shutil.rmtree(folder, ignore_errors=True)


def finished(folder: Path) -> bool:
    """Whether the training in ``folder`` has ended well."""
    return (folder / RESULT / "training_result.json").is_file()


# --- The result --------------------------------------------------------------------------


def result(folder: Path) -> dict[str, Any]:
    text = (folder / RESULT / "training_result.json").read_text(encoding="utf-8")
    return json.loads(text)


Wrong = dict[str, dict[str, Any]]
"""What the new model got wrong on each test image (:func:`mistakes_on`)."""
Scores = dict[str, dict[str, Score]]
"""The score of each test image before (``untrained``) and after training (``trained``);
under ``learned`` that of some of the images the model learned from."""


@dataclass(frozen=True)
class Tested:
    """What :func:`score` found out."""

    scores: Scores
    wrong: Wrong
    found: dict[str, np.ndarray]
    """What the new model outlined on each test image."""
    made_with: str
    """Exactly which model that was, and how it was run."""


def score(folder: Path, workers: ModelWorkers, told: Told) -> Tested:
    """Run every model on the test images, with the same settings, and count."""
    data = load_training_data(folder / IMAGES)
    tests = data.pairs("test")
    learned = [pair for pair in data.pairs("train") if np.any(imread(pair[1]))]
    recipe = recipe_of(folder)
    path = str(result(folder)["model_path"])
    todo = [
        ("untrained", recipe.settings["own_model"], tests),
        ("trained", path, tests),
        ("learned", path, learned[:LEARNED]),
    ]
    total = sum(len(pairs) for _, _, pairs in todo)
    done, made_with = 0, ""
    scores: Scores = {}
    wrong: Wrong = {}
    kept: dict[str, np.ndarray] = {}
    for name, path, pairs in todo:
        settings = {**recipe.settings, "own_model": path}
        scores[name] = {}
        for image, mask in pairs:
            told("Testing the model", done, total)
            found = workers.propose(recipe.family, imread(image), settings)
            truth = imread(mask)
            scores[name][image.stem] = match_objects(truth, found)
            if name == "trained":
                wrong[image.stem] = mistakes_on(truth, found)
                kept[image.stem] = found
            done += 1
        if name == "trained":
            made_with = workers.made_with(recipe.family, settings)
    return Tested(scores, wrong, kept, made_with)


def mistakes_on(truth: np.ndarray, found: np.ndarray) -> dict[str, Any]:
    """The mistakes of a model on one image, for its record: the numbers of the missed
    objects in the person's mask, and the outlines, as (y, x), of what is not there."""
    missed, extra = unmatched(truth, found)
    outlines: list[list[list[int]]] = []
    for value in extra:
        shape = (found == value).astype(np.uint8)
        parts, _ = cv2.findContours(shape, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        largest = max(parts, key=cv2.contourArea)
        outlines.append(cv2.approxPolyDP(largest, 1, True)[:, 0, ::-1].tolist())
    return {"missed": missed, "not_there": outlines}


@dataclass(frozen=True)
class Mistakes:
    """The mistakes on one test image."""

    annotation_id: str
    mask_digest: str
    missed: tuple[int, ...]
    not_there: tuple[Sequence[Sequence[float]], ...]

    @property
    def words(self) -> str:
        parts = (
            f"{len(self.missed)} missed" if self.missed else "",
            f"{len(self.not_there)} extra" if self.not_there else "",
        )
        return ", ".join(part for part in parts if part)


def mistakes_of(info: ModelInfo) -> list[Mistakes]:
    """The test images with mistakes, most mistakes first; none for a record without
    them. Raises ``ValueError`` or ``TypeError`` for a damaged record."""
    found = [
        Mistakes(
            image["annotation_id"],
            image["mask_digest"],
            tuple(int(value) for value in image["mistakes"]["missed"]),
            tuple(
                [(float(y), float(x)) for y, x in outline]
                for outline in image["mistakes"]["not_there"]
            ),
        )
        for image in info.record["images"]
        if "mistakes" in image
    ]
    wrong = [m for m in found if m.missed or m.not_there]
    return sorted(wrong, key=lambda m: -len(m.missed) - len(m.not_there))


def keep(ts: Any, folder: Path, tested: Tested) -> ModelInfo:
    """Save the model with its record in the set's folder on this computer. First of
    all here: a lost connection then costs an upload, not a training."""
    done, scores = result(folder), tested.scores
    info = describe_model(
        _manifest(folder)["name"],
        ts.config,
        folder / IMAGES,
        done,
        scores["trained"],
        scores_untrained=scores["untrained"],
        scores_learned=scores["learned"],
        scored_with={**recipe_of(folder).settings, "own_model": ""},
        scored_by=tested.made_with,
        found=tested.found,
        mistakes=tested.wrong,
    )
    path = Path(done["model_path"])
    model_files.save_model(folder_of_models(ts), path, info, tested.found)
    return info


def publish(ts: Any, info: ModelInfo, told: Told) -> None:
    """Attach a model of this computer to its set on OMERO."""
    ts.ensure_connected()  # hours may have passed
    model_files.attach(
        ts.conn,
        ts.table_id,
        folder_of_models(ts) / info.file_name,
        info,
        progress=lambda done, size: told("Saving the model on OMERO", done, size),
    )


# --- Words ---------------------------------------------------------------------------------


def as_score(counts: Mapping[str, int]) -> Score:
    return Score(counts["truth"], counts["matched"], counts["extra"])


def untrained(info: ModelInfo) -> dict[str, int] | None:
    """The score of the model the training started from."""
    return info.record.get("scoring", {}).get("untrained")


def about(info: ModelInfo) -> str:
    """Of what a model was made, for its tooltip."""
    made = info.record["training"]
    start, rounds = (made["params"].get(k) for k in ("pretrained_model", "epochs"))
    name = envs.NAMES.get(family_of(info), str(made["trainer"]))
    return (
        f"{name}, from {start}, trained for {rounds} rounds on "
        f"{count(info.trained_on, 'image')}, {info.created[:10]}"
    )


def sentence(info: ModelInfo) -> str:
    counts = info.score
    if not counts["images"]:
        return "No test images were labelled, so nobody knows how well this model does."
    return (
        f"On {count(counts['images'], 'test image')} the model found "
        f"{counts['matched']:,} of the {count(counts['truth'], 'object')} you labelled, "
        f"and {counts['extra']:,} that you did not label."
    )


def verdict(info: ModelInfo) -> tuple[str, bool]:
    """What training did to a model, and whether it can be used at all. Steps 3 and 4
    both say this."""
    if nothing := _finds_nothing(info):
        return nothing, False
    before = untrained(info)
    if before is None or not info.score["images"]:
        return "", True
    change = compare(as_score(info.score), as_score(before))
    return {
        1: "Training helped.",
        0: "Training made no clear difference.",
        -1: "The model does worse than before training, so do not use it. Check the "
        "labels it was trained on.",
    }[change], change >= 0


@dataclass(frozen=True)
class Advice:
    """What the score means, and what can be done next."""

    words: str
    usable: bool
    """See :func:`verdict`; running a model that is not can only mislead."""
    label: tuple[str, ...]
    """Images to label to make the model better, those of its weakest condition first."""


def advice(info: ModelInfo, rows: Sequence[Row]) -> Advice:
    """What a person needs to decide between running the model and labelling more.

    There is no number that is good enough for every study, so none is given: the
    words say what to expect on the other images, and how sure that is.
    """
    waiting = [r for r in rows if not r.processed]
    said, usable = verdict(info)
    words, weakest = [said], weakest_condition(info)
    if usable and weakest.condition is not None:
        key, value = weakest.condition
        waiting.sort(key=lambda r: r.well_metadata.get(key) != value)
        words.append(weakest.words)
    elif usable:
        words.append(_expect(as_score(info.score)))
    return Advice(
        " ".join(w for w in words if w),
        usable,
        tuple(r.annotation_id for r in waiting),
    )


def _finds_nothing(info: ModelInfo) -> str:
    """What to say of a model that finds none of the objects; one that does not even
    find those it was trained on is broken."""
    learned = info.record.get("scoring", {}).get("learned") or {"images": 0}
    known = as_score(learned) if learned["images"] else Score()
    if known.truth and not known.matched:
        return (
            "This model is broken: it does not even find the objects it was trained "
            "on. Do not use it. Check those labels, and train again, on another "
            "computer if you can: some graphics cards compute wrongly without an error."
        )
    if as_score(info.score).truth and not info.score["matched"]:
        return (
            "This model finds none of the objects in the test images, so do not use it. "
            "Label more images."
        )
    return ""


def _expect(score: Score) -> str:
    """What the score means for other images, as a range: a few test images cannot
    promise more."""
    if not score.truth or not score.matched + score.extra:
        return ""
    missed = _range(score.truth - score.matched, score.truth)
    wrong = _range(score.extra, score.matched + score.extra)
    return (
        f"On other images like these, expect it to miss {missed} of every 100 objects, "
        f"and {wrong} of every 100 labels to be wrong."
    )


def _range(number: int, of: int) -> str:
    """The 95% confidence interval of a proportion, in objects per hundred."""
    interval = binomtest(number, of).proportion_ci(method="wilson")
    low, high = round(100 * interval.low), round(100 * interval.high)
    return f"{low} to {high}"


def lasting(seconds: float) -> str:
    minutes = int(seconds // 60)
    if not minutes:
        return f"{int(seconds)} s"
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02} min"


class Reading:
    """How far a training is, from the lines Cellpose or micro-SAM prints.

    Cellpose goes over the images many times and reports only now and then. The first
    report counts what it took to start, so the time left is known from the second on.
    """

    def __init__(self) -> None:
        self.done = 0
        self.rounds = 0
        self.words = "The training is starting"
        self.left: float | None = None
        """Seconds until the training is done, counted from the last report."""
        self.errors: list[tuple[int, float | None, float | None]] = []
        """After how many rounds, how wrong the model is on the images it learns from,
        and on those that check it; micro-SAM tells only the last."""
        self._first: tuple[int, float] | None = None
        self._epoch = 0

    def line(self, text: str) -> None:
        if found := re.search(r"(\d+)%\|.*B/s", text):
            self.words = f"Downloading the model to start from: {found[1]}%"
        elif found := re.search(r"n_epochs=(\d+)", text):
            self.rounds = int(found[1])
            self.words = "0% done"
        elif found := re.search(r"\b(\d+), train_loss=.* time ([\d.]+)s", text):
            done, at = int(found[1]) + 1, float(found[2])
            self.done = done
            self.words = f"{100 * done // max(self.rounds, 1)}% done"
            losses = [
                float(v) for v in re.findall(r"(?:train|test)_loss=([\d.]+)", text)
            ]
            self.errors.append(
                (done, losses[0], losses[1] if any(losses[1:]) else None)
            )
            if self._first is None:
                self._first = done, at
            elif done > self._first[0]:
                pace = (at - self._first[1]) / (done - self._first[0])
                self.left = pace * (self.rounds - done)
        elif text.startswith("Epoch "):
            self._micro_sam(text)

    def _micro_sam(self, text: str) -> None:
        """Its progress bar: steps done of all, and the time that took and is left."""
        if found := re.search(r"(\d+)/(\d+) \[[\d:]+<([\d:]+)", text):
            self.done, self.rounds = int(found[1]), int(found[2])
            self.words = f"{100 * self.done // max(self.rounds, 1)}% done"
            seconds = 0
            for part in found[3].split(":"):
                seconds = 60 * seconds + int(part)
            self.left = seconds
        found = re.match(r"Epoch (\d+): .*current metric: ([\d.]+)", text)
        if found and int(found[1]) > self._epoch:
            self._epoch = int(found[1])
            self.errors.append((self._epoch, None, float(found[2])))
