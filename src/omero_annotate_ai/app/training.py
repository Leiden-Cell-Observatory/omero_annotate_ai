"""Training a model on a set, from its outlines to a model kept with it (no Qt).

:mod:`omero_annotate_ai.app.train_page` runs these steps, each on the right thread:

1. :func:`make_folder` writes everything a training needs into one folder.
2. The commands of :func:`runs` train in it: here as a ``Job``, or on another computer
   with the ``train.sh`` that :func:`write_script` adds to the folder.
3. :func:`score` counts what the model, the one trained on half of the images and the
   untrained one find on the test images, all three with the same settings.
4. :func:`keep` puts the model and its record with the set, :func:`publish` on OMERO.

The rest puts results in words (:func:`advice`).
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import sys
import zipfile
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.stats import binomtest
from tifffile import imread

from ..bundle import slug
from ..errors import OmeroAnnotateAIError
from ..omero import model_files
from ..planning import rng_for
from ..processing.model_record import (
    ModelInfo,
    describe_model,
    file_sha256,
    outdated,
    weakest_condition,
)
from ..processing.scoring import Score, compare, match_objects, unmatched
from ..processing.trainers import load_training_data
from ..processing.training_functions import default_export_dir, export_training_set
from ..rows import Row
from . import envs
from .models import ModelWorkers, defaults

logger = logging.getLogger(__name__)

MODEL = "cellpose4"
SETTINGS = defaults(MODEL)
"""How every model is run on the test images. Its ``variant`` is also the model the
training starts from, so that "before training" is what the app proposes with."""

LEAST_TRAINING = 5
LEARNED = 5
"""How many of the images it learned from a new model is also run on: one that finds
nothing in those either is broken, not just in need of more images."""
FEW_TESTS = 3
"""With fewer test images than this, the page says that the score means little."""

MANIFEST = "training.json"
SCRIPT = "train.sh"


class TrainingProblem(OmeroAnnotateAIError):
    """Something the user can put right; the message says how."""


class Stopped(Exception):
    """The user stopped the training."""


Told = Callable[[str, int, int], None]
"""Told what is done, how many of how many; raises :class:`Stopped` to end it."""


# --- What the page needs to know -----------------------------------------------------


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
    outline: tuple[str, ...]
    """Images to outline to solve the problem or the warning."""
    can_halve: bool
    no_gpu: str
    """Why training here would be slow; empty with an NVIDIA GPU that computes well."""
    installed: bool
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
    problem, outline = _refusal(ts, rows, learn, check)
    warning = ""
    if not problem:
        warning, outline = _test_warning(rows, test)
    return Facts(
        rows,
        learn,
        check,
        test,
        problem,
        warning,
        outline,
        len({r.image_uri for r in drawn if r.category == "training"}) > 3,
        _no_gpu(),
        envs.prefix(MODEL) is not None,
        tuple(_models(ts, rows)),
    )


def _no_gpu() -> str:
    """The trainer uses NVIDIA GPUs only. Cellpose could train on a Mac's GPU too (in
    32 bits, unlike its default for running), but nobody has checked what it learns."""
    if envs.processor_only(MODEL):
        return (
            "That takes a graphics card, and Cellpose 4 gave wrong results on the one "
            "in this computer."
        )
    if envs.has_nvidia():
        return ""
    if sys.platform == "darwin":
        return (
            "That takes an NVIDIA graphics card, which a Mac does not have. The app "
            "does not train on the Mac's own graphics chip."
        )
    return "That takes an NVIDIA graphics card, and this computer has none."


def _open(rows: Sequence[Row], category: str) -> list[str]:
    return [r.annotation_id for r in rows if not r.processed and r.category == category]


def _refusal(
    ts: Any, rows: Sequence[Row], learn: int, check: int
) -> tuple[str, tuple[str, ...]]:
    config = ts.config
    if not ts.may_write:
        return "You can look at this set, but not keep a model with it on OMERO.", ()
    if config.sampling.volumetric:
        return "This set has outlines in 3D. The app trains on single planes only.", ()
    if len(config.training_channels()) > 1:
        return "The app trains on one channel, and this set has more.", ()
    more = max(LEAST_TRAINING - learn, 0), max(1 - check, 0)
    if not any(more):
        return "", ()
    text = (
        f"Training needs at least {LEAST_TRAINING} outlined images to learn from and "
        f"1 to steer. This set has {learn} and {check}."
    )
    ids = (
        *_open(rows, "training")[: more[0]],
        *_open(rows, "validation")[: more[1]],
    )
    if len(ids) < sum(more):
        return f"{text} It has not enough images left; make a new set with more.", ()
    return text, ids


def _test_warning(rows: Sequence[Row], test: int) -> tuple[str, tuple[str, ...]]:
    if test >= FEW_TESTS:
        return "", ()
    text = (
        f"With {_images(test, 'test image')} outlined, the score will say little."
        if test
        else "No test images are outlined, so nobody will know how well the model does."
    )
    return text, tuple(_open(rows, "test"))


def folder_of_models(ts: Any) -> Path:
    return ts.bundle_dir / "models"


def _models(ts: Any, rows: Sequence[Row]) -> list[Model]:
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
            mistakes_of(info)
        except (KeyError, TypeError, ValueError, AttributeError):
            logger.warning("The record of model %s is damaged", info.name)
            continue
        found.append(Model(info, digest in here, digest in there, changed))
    return sorted(found, key=lambda m: m.info.created, reverse=True)


# --- One folder with everything a training needs ----------------------------------------


@dataclass(frozen=True)
class Run:
    """One training: ``args`` for Python, with paths relative to the folder."""

    name: str
    args: tuple[str, ...]
    images: int
    """How many it learns from."""


def folder_here(ts: Any) -> Path:
    """Where this computer trains; emptied before and after."""
    ref = ts.bundle_dir if ts.is_local else ts.table_id
    return default_export_dir(ref, ts.name, ts.home) / "training"


def _set_id(ts: Any) -> str:
    ref = ts.config.identity.local_uuid if ts.is_local else ts.table_id
    return f"{ts.bundle_dir.parent.name}/{ref}"


def make_folder(ts: Any, folder: Path, name: str, *, halve: bool) -> None:
    """Export the set's outlined images into ``folder`` (new), and, to ``halve``, half
    of the training images once more."""
    folder.mkdir(parents=True)
    # First, so that remove() also knows a folder whose making was stopped.
    (folder / MANIFEST).write_text("{}", encoding="utf-8")
    images = folder / "images"
    export_training_set(
        ts.bundle_dir if ts.is_local else ts.table_id,
        images,
        ts.conn,
        apply_normalization=False,  # Cellpose does it, in training as in the app
        home=ts.home,
    )
    # The export leaves its log file open, which on Windows stops the folder's removal.
    for handler in logging.getLogger("omero_annotate_ai.training").handlers:
        handler.close()
    data = load_training_data(images)
    learn = [image.stem for image, mask in data.pairs("train") if np.any(imread(mask))]
    if halve:
        rows = {r.annotation_id: r for r in ts.units()}
        keys = ts.config.split.stratify_by or []
        half = choose_half([rows[key] for key in learn], keys, ts.config.split.seed)
        for part in ("val_input", "val_label"):
            shutil.copytree(images / part, folder / "half" / part)
        for part in ("train_input", "train_label"):
            (folder / "half" / part).mkdir()
            for key in half:
                shutil.copy2(images / part / f"{key}.tif", folder / "half" / part)
        shutil.copy2(images / "normalization.json", folder / "half")
    manifest = {
        "set": _set_id(ts),
        "name": name,
        "images_per_epoch": len(learn),
        "runs": ["half", "all"] if halve else ["all"],
    }
    (folder / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")


def choose_half(
    rows: Sequence[Row], keys: Sequence[str], seed: int | None
) -> list[str]:
    """Half of the images (with all their patches), as evenly as possible from every
    condition: what the set was spread over (``keys``), else everything known of a well."""
    strata: dict[tuple[str, ...], dict[str, list[str]]] = {}
    for row in rows:
        about = row.well_metadata
        condition = tuple(about.get(k, "") for k in keys or sorted(about))
        image = strata.setdefault(condition, {}).setdefault(row.image_uri, [])
        image.append(row.annotation_id)
    rng = rng_for(seed or 0, "half")
    drawn: list[list[str]] = []
    for condition in sorted(strata):
        images = [strata[condition][uri] for uri in sorted(strata[condition])]
        rng.shuffle(images)
        drawn += images
    return sorted(key for image in drawn[::2] for key in image)  # every second one


def _manifest(folder: Path) -> dict[str, Any]:
    return json.loads((folder / MANIFEST).read_text(encoding="utf-8"))


def runs(folder: Path) -> list[Run]:
    """The trainings of a folder, in order. Both take the same number of steps, or half
    of the images would also mean half of the training."""
    manifest = _manifest(folder)
    return [
        Run(
            name,
            (
                *("-m", "omero_annotate_ai.cli", "train"),
                "images" if name == "all" else "half",
                *("--trainer", "cellpose", "--output", f"result/{name}"),
                *("--set", "model_name=model"),
                *("--set", f"pretrained_model={SETTINGS['variant']}"),
                *("--set", f"images_per_epoch={manifest['images_per_epoch']}"),
            ),
            manifest["images_per_epoch"]
            if name == "all"
            else len(list((folder / "half" / "train_input").glob("*.tif"))),
        )
        for name in manifest["runs"]
    ]


def args_here(folder: Path, run: Run) -> list[str]:
    """``run.args`` with the folder's own path, for a process started anywhere."""
    *start, images, trainer, cellpose, option, output = run.args[:8]
    here = [str(folder / images), trainer, cellpose, option, str(folder / output)]
    return [*start, *here, *run.args[8:]]


def remove(folder: Path) -> None:
    """Delete a folder :func:`make_folder` made; anything else is left alone."""
    if (folder / MANIFEST).is_file():
        shutil.rmtree(folder, ignore_errors=True)


# --- On another computer ---------------------------------------------------------------

_SCRIPT = """\
#!/bin/bash
#SBATCH --job-name={job}
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=12:00:00
#SBATCH --output=training.log
# Trains Cellpose 4 on the images in this folder, on Linux with an NVIDIA GPU.
#   bash train.sh install     once per computer: Python packages and the model to
#                             start from, about 8 GB, from the internet
#   bash train.sh             train on this computer
#   sbatch train.sh           or as a job of a Slurm cluster; some clusters also want
#                             --partition=... or --account=...
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
[ -f "$here/{manifest}" ] || here="$SLURM_SUBMIT_DIR"  # Slurm runs a copy of this file
cd "$here"
env="${{OMERO_ANNOTATE_ENV:-$HOME/omero-annotate-cellpose}}"
export PYTHONPATH="$here/trainer.zip" PYTHONUNBUFFERED=1

if [ "${{1:-}}" = install ]; then
  python="${{PYTHON:-python3}}"
  "$python" -c 'import sys; sys.exit(sys.version_info < (3, 11))' || {{
    echo "This needs Python 3.11 or newer. On a cluster, load it first (module avail" \\
      "python); or run: PYTHON=/path/to/python3.12 bash train.sh install"
    exit 1
  }}
  "$python" -m venv "$env"
  "$env/bin/python" -m pip install {packages}
  "$env/bin/python" -c 'from cellpose.models import cache_model_path as get; get("{start}")'
  touch "$env/ready"
  echo "Ready to train: bash train.sh, or sbatch train.sh"
  exit 0
fi
[ -f "$env/ready" ] || {{ echo "First run: bash train.sh install"; exit 1; }}
"$env/bin/python" -c 'import sys, torch; sys.exit(not torch.cuda.is_available())' || {{
  echo "PyTorch finds no NVIDIA graphics card on this computer."
  exit 1
}}
{commands}
echo "Finished. Take the model back in OMERO Annotate, on the page Train a model."
"""

# The versions of installer/uv.lock; its tifffile needs Python 3.12, the script 3.11.
_PACKAGES = (
    "cellpose==4.2.1.1",
    "torch==2.14.1",
    "torchvision==0.29.1",
    "bioimage-annotation-schema==0.1.0",
    "pandas==3.1.2",
    "pydantic==2.13.5",
    "pyyaml==6.0.5",
    "tifffile",
)


def write_script(folder: Path) -> None:
    """Add what another computer needs to train in ``folder``: a script, and this
    package's own code, so that nothing of OMERO has to be installed there."""
    lines: list[str] = []
    for run in runs(folder):
        out = f"result/{run.name}"
        lines += [
            f'"$env/bin/python" {" ".join(run.args)}',
            f"sha256sum < {out}/models/model > {out}/model.sha256",
        ]
    text = _SCRIPT.format(
        job=slug(_manifest(folder)["name"]),
        manifest=MANIFEST,
        packages=" ".join(f'"{package}"' for package in _PACKAGES),
        start=SETTINGS["variant"],
        commands="\n".join(lines),
    )
    (folder / SCRIPT).write_text(text, encoding="utf-8", newline="\n")
    package = Path(__file__).parents[1]
    with zipfile.ZipFile(folder / "trainer.zip", "w", zipfile.ZIP_DEFLATED) as code:
        for path in sorted(package.rglob("*.py")):
            inside = path.relative_to(package)
            if inside.parts[0] not in ("app", "widgets", "napari_plugin"):
                code.write(path, Path(package.name) / inside)


def folder_name(name: str) -> str:
    return f"{slug(name)[:60]}-training-{datetime.now():%Y%m%d-%H%M%S}"


def steps(folder: Path) -> list[tuple[str, str]]:
    """What to do with a folder made for another computer: words and commands."""
    return [
        (
            "Copy the folder to that computer. Skip this if it can open the folder "
            "itself, on a network drive for example.",
            f'scp -r "{folder}" USER@COMPUTER:',
        ),
        (
            "On that computer, the first time only:",
            f"cd {folder.name}\nbash {SCRIPT} install",
        ),
        ("Then train:", f"bash {SCRIPT}"),
        (
            "On a computing cluster, instead of step 3. This is for clusters where "
            "Slurm hands out the computers; whoever runs yours can tell:",
            f"sbatch {SCRIPT}",
        ),
        (
            "When it has finished, copy the result back into the folder on this "
            "computer.",
            f'scp -r USER@COMPUTER:{folder.name}/result "{folder}"',
        ),
    ]


def finished(folder: Path) -> bool:
    """Whether every training of the folder has ended well."""
    try:
        return all(
            (folder / run.args[7] / "training_result.json").is_file()
            for run in runs(folder)
        )
    except (OSError, ValueError, KeyError):
        return False


def returned(ts: Any, chosen: Path) -> Path:
    """The training folder of this set at ``chosen`` (or just above it), complete.

    Raises:
        TrainingProblem: It is not one, of another set, or has no whole model yet.
    """
    folder = next(
        (f for f in (chosen, *chosen.parents[:2]) if (f / MANIFEST).is_file()), None
    )
    if folder is None:
        raise TrainingProblem(
            f"{chosen.name} is not a training folder. Choose the folder that has "
            f"{SCRIPT} and the images in it."
        )
    if _manifest(folder).get("set") != _set_id(ts):
        raise TrainingProblem(
            f"{folder.name} was made for another set. Open that set to take the "
            "model back."
        )
    if not finished(folder):
        raise TrainingProblem(
            f"There is no finished training in {folder} yet. Copy the folder “result” "
            "from the other computer into it when the training is done."
        )
    for name, result in results(folder).items():
        model = Path(result["model_path"])
        noted = folder / "result" / name / "model.sha256"
        if not model.is_file() or (
            noted.is_file() and noted.read_text().split()[0] != file_sha256(model)
        ):
            raise TrainingProblem(
                "The model did not arrive complete. Copy the folder “result” from the "
                "other computer again."
            )
    return folder


# --- The result --------------------------------------------------------------------------


def results(folder: Path) -> dict[str, dict[str, Any]]:
    """``training_result.json`` of each training, with the model's path on this
    computer (it may have been trained on another)."""
    found: dict[str, dict[str, Any]] = {}
    for run in runs(folder):
        output = folder / run.args[7]
        text = (output / "training_result.json").read_text(encoding="utf-8")
        found[run.name] = {
            **json.loads(text),
            "model_path": str(output / "models" / "model"),
        }
    return found


Wrong = dict[str, dict[str, Any]]
"""What the new model got wrong on each test image (:func:`mistakes_on`)."""
Scores = dict[str, dict[str, Score]]
"""Per model (``untrained``, ``half``, ``all``): the score of each test image; under
``learned`` that of the model ``all`` on some of the images it learned from."""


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
    data = load_training_data(folder / "images")
    tests = data.pairs("test")
    learned = [pair for pair in data.pairs("train") if np.any(imread(pair[1]))]
    paths = {name: result["model_path"] for name, result in results(folder).items()}
    todo = [
        ("untrained", "", tests),
        *((name, path, tests) for name, path in paths.items()),
        ("learned", paths["all"], learned[:LEARNED]),
    ]
    total = sum(len(pairs) for _, _, pairs in todo)
    done, made_with = 0, ""
    scores: Scores = {}
    wrong: Wrong = {}
    kept: dict[str, np.ndarray] = {}
    for name, path, pairs in todo:
        settings = {**SETTINGS, "own_model": path}
        scores[name] = {}
        for image, mask in pairs:
            told("Testing", done, total)
            found = workers.propose(MODEL, imread(image), settings)
            truth = imread(mask)
            scores[name][image.stem] = match_objects(truth, found)
            if name == "all":
                wrong[image.stem] = mistakes_on(truth, found)
                kept[image.stem] = found
            done += 1
        if name == "all":
            made_with = workers.made_with(MODEL, settings)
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
            f"{len(self.not_there)} drawn, but not there" if self.not_there else "",
        )
        return "; ".join(part for part in parts if part)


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
    result, scores = results(folder)["all"], tested.scores
    info = describe_model(
        _manifest(folder)["name"],
        ts.config,
        folder / "images",
        result,
        scores["all"],
        scores.get("half"),
        scores_untrained=scores["untrained"],
        scores_learned=scores["learned"],
        scored_with=SETTINGS,
        scored_by=tested.made_with,
        found=tested.found,
        mistakes=tested.wrong,
    )
    path = Path(result["model_path"])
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


def download(ts: Any, info: ModelInfo, told: Told) -> Path:
    ts.ensure_connected()
    return model_files.fetch(
        ts.conn,
        ts.table_id,
        info,
        folder_of_models(ts),
        progress=lambda done, size: told("Downloading the model", done, size),
    )


def delete(ts: Any, model: Model) -> None:
    if model.on_omero:
        ts.ensure_connected()
        model_files.delete(ts.conn, ts.table_id, model.info)
    model_files.delete_local(folder_of_models(ts), model.info)


# --- Words ---------------------------------------------------------------------------------


def _images(number: int, noun: str = "image") -> str:
    return f"{number} {noun}" if number == 1 else f"{number} {noun}s"


def as_score(counts: Mapping[str, int]) -> Score:
    return Score(counts["truth"], counts["matched"], counts["extra"])


def untrained(info: ModelInfo) -> dict[str, int] | None:
    """The score of the model the training started from."""
    return info.record.get("scoring", {}).get("untrained")


def sentence(info: ModelInfo) -> str:
    counts = info.score
    if not counts["images"]:
        return "No test images were outlined, so nobody knows how well this model does."
    return (
        f"On {_images(counts['images'], 'test image')}: {counts['matched']} of "
        f"{counts['truth']} objects found; {counts['extra']} drawn, but not there."
    )


def learned_from(info: ModelInfo) -> str:
    """Which images made and tested a model, in the words used before a training."""
    images = info.record["images"]
    splits = Counter(i["split"] for i in images)
    empty = splits["training"] - info.trained_on
    return (
        f"It learned from {_images(info.trained_on)}"
        + (f" ({empty} more had no objects in them)" if empty > 0 else "")
        + f". {set_aside(splits['validation'], splits['test'])}"
    )


def set_aside(steer: int, test: int) -> str:
    """What the images are for that a model does not learn from. Cellpose only writes
    down how it does on those to steer: they do not choose the model."""
    return (
        f"Set aside, and never learned from: {test} to test the model and {steer} to "
        "steer."
    )


def verdict(info: ModelInfo) -> tuple[str, bool]:
    """What training did to a model, and whether it can be used at all. The pages that
    show a model and that run it both say this."""
    if nothing := _finds_nothing(info)[0]:
        return nothing, False
    before = untrained(info)
    if before is None or not info.score["images"]:
        return "", True
    change = compare(as_score(info.score), as_score(before))
    return {
        1: "Training helped.",
        0: "Training made no clear difference: the scores before and after are too "
        "close to tell apart.",
        -1: "The model does worse than before training, so do not use it. Check the "
        "outlines it learned from.",
    }[change], change >= 0


@dataclass(frozen=True)
class Advice:
    """What the score means, and which step to offer first."""

    words: tuple[str, ...]
    usable: bool
    """See :func:`verdict`; running a model that is not can only mislead."""
    run: bool
    """Running it on all images is the first step to offer, not outlining more."""
    outline: tuple[str, ...]
    """The images to outline next; none when only another training helps."""
    outline_words: str


def advice(info: ModelInfo, rows: Sequence[Row]) -> Advice:
    """What a person needs to decide between running the model and outlining more.

    There is no number that is good enough for every study, so none is given: the
    words say what to expect on the other images, and how sure that is.
    """
    waiting = [r for r in rows if not r.processed]
    more = tuple(r.annotation_id for r in waiting)
    said, usable = verdict(info)
    nothing, broken = _finds_nothing(info)
    if broken:
        return Advice((said,), False, False, (), "")
    if nothing:
        return Advice((said,), False, False, more, "Outline more images")
    if not info.score["images"]:
        tests = tuple(_open(rows, "test"))
        label = "Outline test images" if tests else "Outline more images"
        return Advice((), True, not tests, tests or more, label)
    ours, words, run, half = as_score(info.score), [said], usable, info.score_half
    weakest = weakest_condition(info)
    # A range over all images would hide that one condition falls outside it.
    words.append(weakest.words if weakest.condition else _expect(ours))
    if half is not None:
        change = compare(ours, as_score(half))
        run = run and change <= 0
        words.append(
            f"With half of the images: {half['matched']} of {half['truth']} found. "
            + (
                "Twice as many images helped, so even more will probably help too."
                if change > 0
                else "Twice as many images made no clear difference, so more of the "
                "same kind may not help much."
            )
        )
    label = "Outline more images"
    if weakest.condition is None:
        words.append(weakest.words)
    else:
        key, value = weakest.condition
        same = [r for r in waiting if r.well_metadata.get(key) == value]
        if same:
            run, label = False, f"Outline more images of {value}"
            more = tuple(r.annotation_id for r in same)
        else:
            words.append(
                "All images of that condition in this set are outlined. To teach the "
                "model more about it, make a set with more of them."
            )
    return Advice(tuple(w for w in words if w), usable, run, more, label)


def _finds_nothing(info: ModelInfo) -> tuple[str, bool]:
    """What to say of a model that finds none of the objects, and whether it does not
    even find those it learned from."""
    learned = info.record.get("scoring", {}).get("learned") or {"images": 0}
    known = as_score(learned) if learned["images"] else Score()
    if known.truth and not known.matched:
        return (
            f"This model is broken: it finds none of the {known.truth} objects in "
            f"{_images(learned['images'])} it learned from either. Do not use it. Look "
            "at the outlines it learned from, and train again, on another computer if "
            "you can: some graphics cards compute wrongly without an error.",
            True,
        )
    if as_score(info.score).truth and not info.score["matched"]:
        text = "This model finds none of the objects, so do not use it."
        if known.truth:
            text += (
                f" In images it learned from it finds {known.matched} of "
                f"{known.truth}, so it did learn: the test images look different to "
                "it. Outline more images, of more kinds."
            )
        return text, False
    return "", False


def _expect(score: Score) -> str:
    """What the score means for other images, as a range: a few test images cannot
    promise more."""
    if not score.truth or not score.matched + score.extra:
        return ""
    missed = _range(score.truth - score.matched, score.truth)
    wrong = _range(score.extra, score.matched + score.extra)
    return (
        f"On images like these, expect it to miss {missed} of every 100 objects, and "
        f"{wrong} of every 100 outlines it draws to be wrong."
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
    """How far a training is, from the lines Cellpose prints.

    It goes over the images many times and reports only now and then. The first report
    counts what it took to start, so the time left is known from the second one on.
    ``after`` is how many trainings of as many steps follow this one.
    """

    def __init__(self, after: int = 0) -> None:
        self.done = 0
        self.rounds = 0
        self.words = "Cellpose is starting"
        self.slow = False
        """It runs on the processor, not on the graphics card."""
        self.left: float | None = None
        """Seconds until the last training is done, counted from the last report."""
        self._after = after
        self._first: tuple[int, float] | None = None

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
            if self._first is None:
                self._first = done, at
            elif done > self._first[0]:
                pace = (at - self._first[1]) / (done - self._first[0])
                rounds = self.rounds - done + self._after * self.rounds
                self.left = pace * rounds
        elif re.search(r"Cellpose training .* on cpu,", text):
            self.slow = True
