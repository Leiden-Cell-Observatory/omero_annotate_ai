# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Which model labels whole images, with which settings: a drop-down list and a small
panel. What is chosen in step 2 is remembered per set (:func:`recall`, :func:`keep`)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from . import envs, look, parts, viewer
from .models import PARAMS, defaults
from .settings import settings

if TYPE_CHECKING:
    from ..trainingset import TrainingSet
    from .trained import Trained

LABELS = {
    "variant": "Version",
    "own_model": "Model file",
    "diameter": "Diameter in pixels",
    "flow_threshold": "Flow threshold",
    "cellprob_threshold": "Cell probability threshold",
    "prob_thresh": "Probability threshold",
    "nms_thresh": "Overlap threshold",
    "pmin": "Darkest, percentile",
    "pmax": "Brightest, percentile",
    "method": "Method",
    "foreground_threshold": "Object threshold",
    "min_size": "Smallest object",
}
AUTOMATIC = (
    "diameter",
    "prob_thresh",
    "nms_thresh",
    "foreground_threshold",
    "min_size",
)
"""Parameters for which 0 means: the model decides."""
WORDS = {
    "sparse": "Standard",
    "apg": "Thorough (slower)",
    "dense": "Tightly packed objects",
    "hvit_t_cells": "Microscopy, smallest (fast)",
    "hvit_s_cells": "Microscopy, small",
    "hvit_b_cells": "Microscopy, larger",
    "hvit_l_cells": "Microscopy, largest (slow)",
    "hvit_s_em_mito": "Mitochondria in EM",
    "hvit_s_em_nuclei": "Nuclei in EM",
}
"""What a choice is called, where its name in the model's package says little."""


@dataclass
class ModelChoice:
    model: str
    params: dict[str, Any] = field(default_factory=dict[str, Any])

    @property
    def all_params(self) -> dict[str, Any]:
        """The settings, also those left as they are."""
        return {**defaults(self.model), **self.params}


def _key(ts: TrainingSet, name: str) -> str:
    folder = Path(ts.bundle_dir)
    return f"annotate/{folder.parent.name} {folder.name}/{name}"


def recall(ts: TrainingSet, name: str, default: Any) -> Any:
    """What :func:`keep` stored under ``name`` for this set."""
    try:
        return json.loads(str(settings().value(_key(ts, name), "")))
    except ValueError:
        return default


def keep(ts: TrainingSet, name: str, value: Any) -> None:
    settings().setValue(_key(ts, name), json.dumps(value))


def remembered(ts: TrainingSet, available: Sequence[str]) -> ModelChoice | None:
    """What was chosen for this set last; else the first model there is, if any."""
    if not available:
        return None
    try:
        choice = ModelChoice(**recall(ts, "model", {}))
    except TypeError:
        choice = ModelChoice(available[0])
    return choice if choice.model in available else ModelChoice(available[0])


def remember(ts: TrainingSet, choice: ModelChoice) -> None:
    keep(ts, "model", asdict(choice))


class ModelPanel(QFrame):
    """Which model labels all objects, and its settings behind a small button."""

    def __init__(
        self, choice: ModelChoice, available: Sequence[str], parent: QWidget
    ) -> None:
        super().__init__(parent)
        self._first = choice
        self.model = parts.choice()
        self.model.setAccessibleName("Model")
        for model in available:
            self._add(envs.NAMES[model], ModelChoice(model))
        self.gear = parts.button(
            "⚙", lambda: self.opened.setVisible(self.gear.isChecked())
        )
        self.gear.setCheckable(True)
        self.gear.setFixedWidth(32)
        self.gear.setToolTip("Settings of this model")
        self.gear.setAccessibleName("Settings of this model")
        self.opened = QWidget()
        self.opened.hide()
        defaults_button = parts.link(
            "Defaults", lambda: self._fill(self.model.currentData().params)
        )
        self._rows = QWidget()
        self._rows.setProperty("role", "")
        self._form = QFormLayout(self._rows)
        self._form.setContentsMargins(0, 0, 0, 0)
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self._read: dict[str, Callable[[], Any]] = {}

        head = QHBoxLayout()
        head.addWidget(self.model, 1)
        head.addWidget(self.gear)
        self.settings = QVBoxLayout(self.opened)
        self.settings.setContentsMargins(0, 0, 0, 0)
        self.settings.addWidget(self._rows)
        self.settings.addWidget(defaults_button, 0, Qt.AlignmentFlag.AlignLeft)
        column = QVBoxLayout(self)
        column.setContentsMargins(0, 0, 0, 0)
        column.addLayout(head)
        column.addWidget(self.opened)
        self.model.setCurrentIndex(
            next(i for i, c in enumerate(self.choices()) if c.model == choice.model)
        )
        self.model.currentIndexChanged.connect(
            lambda _: self._fill(self.model.currentData().params)
        )
        self._fill(choice.params)

    def _add(self, title: str, choice: ModelChoice) -> None:
        """With the colour its labels have when models are compared."""
        colour = viewer.found_colour(self.model.count())
        self.model.addItem(look.dot(colour), title, choice)

    def choices(self) -> list[ModelChoice]:
        """All that can be chosen, with the settings each starts from."""
        return [self.model.itemData(i) for i in range(self.model.count())]

    def add_trained(self, trained: Sequence[Trained]) -> None:
        """List the models of this training set too; one chosen before is chosen."""
        for model in trained:
            self._add(model.info.name, ModelChoice(model.family, model.params))
            if model.params["own_model"] == self._first.params.get("own_model"):
                self.model.setCurrentIndex(self.model.count() - 1)
                self._fill(self._first.params)

    def choose(self, title: str) -> None:
        self.model.setCurrentIndex(self.model.findText(title))

    def choice(self) -> ModelChoice:
        """What the panel says, holding only settings that are not the default."""
        model = self.model.currentData().model
        usual = defaults(model)
        params = {k: read() for k, read in self._read.items()}
        return ModelChoice(
            model,
            {k: v for k, v in params.items() if v != usual[k]},
        )

    def _fill(self, params: dict[str, Any]) -> None:
        while self._form.rowCount():
            self._form.removeRow(0)
        self._read.clear()
        model = self.model.currentData().model
        for key, kind in PARAMS[model].items():
            value = params.get(key, defaults(model)[key])
            self._form.addRow(QLabel(LABELS[key]), self._field(key, kind, value))
        self.adjustSize()

    def _field(self, key: str, kind: Any, value: Any) -> QWidget:
        if isinstance(kind, list):
            box = parts.choice()
            for name in kind:
                box.addItem(WORDS.get(name, name), name)
            box.setCurrentIndex(max(box.findData(str(value)), 0))
            self._read[key] = box.currentData
            return box
        if isinstance(kind, str):
            return self._path_field(key, kind, str(value))
        _, low, high = kind
        spin = QDoubleSpinBox()
        spin.setDecimals(0 if high >= 10000 else 1 if high >= 100 else 2)
        spin.setSingleStep(5 if high >= 500 else 0.1)
        spin.setRange(low, high)
        spin.setValue(float(value))
        spin.setSuffix(" pixels" if key == "min_size" else "")
        if key in AUTOMATIC:
            spin.setSpecialValueText("auto")
        self._read[key] = spin.value
        return spin

    def _path_field(self, key: str, kind: str, value: str) -> QWidget:
        box = QWidget()
        box.setProperty("role", "")
        row = QHBoxLayout(box)
        row.setContentsMargins(0, 0, 0, 0)
        edit = QLineEdit(value)
        edit.setPlaceholderText("none")
        browse = QPushButton("Browse")

        def pick() -> None:
            window = self.parentWidget()
            title = "Choose a model"
            path = (
                QFileDialog.getExistingDirectory(window, title)
                if kind == "folder"
                else QFileDialog.getOpenFileName(window, title)[0]
            )
            if path:
                edit.setText(path)

        browse.clicked.connect(pick)
        row.addWidget(edit, 1)
        row.addWidget(browse)
        self._read[key] = lambda: edit.text().strip()
        return box
