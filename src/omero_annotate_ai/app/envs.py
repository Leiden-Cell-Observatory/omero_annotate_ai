"""Where the model environments are: one Python environment per model family.

The installer puts them in ``<install folder>/envs/<model>`` next to the app's own
environment; ``$OMERO_ANNOTATE_ENVS`` points elsewhere. A model whose package is
importable in the app's own environment (a developer setup) runs on this Python.

The models' weights are in ``<install folder>/weights/<model>`` when the installer made
that folder: removed with the app, and there for everybody in a shared install.
Otherwise each library keeps them where it always does, under the user's home.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import json
import os
import sys
from pathlib import Path

MODELS = ("microsam", "cellpose4", "cellpose3", "stardist")
"""Model families, each in its own environment and process."""

NAMES = {
    "microsam": "micro-SAM",
    "cellpose4": "Cellpose 4",
    "cellpose3": "Cellpose 3",
    "stardist": "StarDist",
}
"""What the interface calls them."""

_PACKAGE = {
    "microsam": "micro_sam",
    "cellpose4": "cellpose",
    "cellpose3": "cellpose",
    "stardist": "stardist",
}


def root() -> Path:
    """The folder holding one environment per model."""
    configured = os.environ.get("OMERO_ANNOTATE_ENVS")
    if configured:
        return Path(configured)
    return Path(sys.prefix).parent / "envs"


def python_in(prefix: Path) -> Path | None:
    """The Python executable of an environment (venv, conda or pixi layout)."""
    for candidate in ("bin/python", "Scripts/python.exe", "python.exe", "bin/python3"):
        path = prefix / candidate
        if path.is_file():
            return path
    return None


def _here(model: str) -> bool:
    """Whether the model's package is installed in this (the app's) environment,
    found without importing it."""
    package = _PACKAGE[model]
    if importlib.util.find_spec(package) is None:
        return False
    if package != "cellpose":
        return True
    try:
        major = importlib.metadata.version("cellpose").split(".")[0]
    except importlib.metadata.PackageNotFoundError:
        return False
    return major == model.removeprefix("cellpose")


def prefix(model: str) -> Path | None:
    """The environment ``model`` runs in, or None when it is not installed."""
    if model not in MODELS:
        raise ValueError(f"Unknown model {model!r}; known: {', '.join(MODELS)}")
    own = root() / model
    if python_in(own) is not None:
        return own
    return Path(sys.prefix) if _here(model) else None


def processor_only(model: str) -> bool:
    """Whether ``model`` gave wrong results on this computer's GPU when the installer
    tried it, and good ones on the processor."""
    try:
        record = json.loads((root() / model / "installed.json").read_text("utf-8"))
    except (OSError, ValueError):
        return False
    return bool(record.get("processor_only"))


_WEIGHTS_VARIABLE = {
    "microsam": "MICROSAM_CACHEDIR",
    "cellpose4": "CELLPOSE_LOCAL_MODELS_PATH",
    "cellpose3": "CELLPOSE_LOCAL_MODELS_PATH",
    "stardist": "KERAS_HOME",
}


def weights(model: str) -> dict[str, str]:
    """The environment variable that tells ``model``'s library where its weights are;
    empty when the installer did not make a folder for them, or the user set one."""
    folder, variable = root().parent / "weights", _WEIGHTS_VARIABLE.get(model)
    if variable is None or variable in os.environ or not folder.is_dir():
        return {}
    return {variable: str(folder / model)}


def version(model: str) -> str:
    """The version of the model's package in its environment, "" when unknown."""
    base = prefix(model)
    if base is None:
        return ""
    folders = [*base.glob("lib/python*/site-packages"), base / "Lib" / "site-packages"]
    found = importlib.metadata.distributions(
        name=_PACKAGE[model], path=[str(f) for f in folders]
    )
    return next((d.version for d in found), "")


def installed() -> tuple[str, ...]:
    """The models that can run on this computer, in the order of :data:`MODELS`."""
    return tuple(m for m in MODELS if prefix(m) is not None)


def has_nvidia() -> bool:
    """Whether an NVIDIA GPU answers (``nvidia-smi`` runs and lists one)."""
    import shutil
    import subprocess

    exe = shutil.which("nvidia-smi")
    if exe is None:
        return False
    try:
        done = subprocess.run(
            [exe, "-L"], capture_output=True, text=True, timeout=10, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return done.returncode == 0 and "GPU" in done.stdout
