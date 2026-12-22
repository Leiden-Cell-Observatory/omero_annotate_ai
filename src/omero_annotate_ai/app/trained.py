"""The models trained on a training set, as steps 2 and 3 list and run them (no Qt)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..processing.model_record import ModelInfo
from . import training
from .models import defaults
from .run_model import fetch_model


@dataclass(frozen=True)
class Trained:
    """A model of the set, for the lists of models in steps 2 and 3."""

    info: ModelInfo
    family: str
    path: Path
    """Its file on this computer, which may still have to be downloaded."""

    @property
    def params(self) -> dict[str, Any]:
        """How it is run: with the settings it was tested with."""
        tested = self.info.record.get("scoring", {}).get("params") or {}
        usual = defaults(self.family)
        known = {k: v for k, v in tested.items() if k in usual}
        return {**known, "own_model": str(self.path)}


def trained(ts: Any) -> list[Trained]:
    """The set's models that the app can run, newest first."""
    folder = training.folder_of_models(ts)
    return [
        Trained(m.info, family, folder / m.info.file_name)
        for m in training.models(ts, ts.units())
        if (family := training.family_of(m.info))
    ]


def fetch(ts: Any, path: str, told: training.Told) -> None:
    """Get the model with this path from OMERO, unless it is on this computer."""
    if path and not Path(path).exists():
        for model in trained(ts):
            if str(model.path) == path:
                fetch_model(ts, model.info, lambda *n: told("Getting the model", *n))
