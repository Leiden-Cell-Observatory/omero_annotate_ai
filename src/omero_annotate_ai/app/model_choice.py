# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Which model proposes objects, with which settings: a small panel. What is chosen on
the annotate screen is remembered per set (:func:`recall`, :func:`keep`)."""

from __future__ import annotations

import json
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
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

from . import envs, theme
from .models import PARAMS, defaults, describe

if TYPE_CHECKING:
    from ..trainingset import TrainingSet

LABELS = {
    "variant": "Network",
    "own_model": "Own model",
    "diameter": "Diameter in pixels",
    "flow_threshold": "Flow threshold",
    "cellprob_threshold": "Cell probability threshold",
    "prob_thresh": "Probability threshold",
    "nms_thresh": "Overlap threshold",
    "pmin": "Darkest, percentile",
    "pmax": "Brightest, percentile",
}
AUTOMATIC = ("diameter", "prob_thresh", "nms_thresh")
"""Parameters for which 0 means: the model decides."""


@dataclass
class ModelChoice:
    model: str
    params: dict[str, Any] = field(default_factory=dict[str, Any])
    every: bool = False
    """Run it on every new image."""

    @property
    def name(self) -> str:
        """'Cellpose' for all its versions: the button names the method."""
        return envs.NAMES[self.model].split()[0]

    def describe(self) -> str:
        """As a row's ``segmented_with`` stores it."""
        return describe(self.model, {**defaults(self.model), **self.params})


def _key(ts: TrainingSet, name: str) -> str:
    folder = Path(ts.bundle_dir)
    return f"annotate/{folder.parent.name} {folder.name}/{name}"


def recall(ts: TrainingSet, name: str, default: Any) -> Any:
    """What :func:`keep` stored under ``name`` for this set."""
    try:
        return json.loads(str(theme.settings().value(_key(ts, name), "")))
    except ValueError:
        return default


def keep(ts: TrainingSet, name: str, value: Any) -> None:
    theme.settings().setValue(_key(ts, name), json.dumps(value))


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
    """The settings of a proposal model. Opens over the page; a click outside closes it."""

    changed = Signal(object)
    """A :class:`ModelChoice`, when the panel closes."""

    def __init__(
        self, choice: ModelChoice, available: Sequence[str], parent: QWidget
    ) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setProperty("role", "float")
        self.model = QComboBox()
        self.model.setAccessibleName("Model")
        for model in available:
            self.model.addItem(envs.NAMES[model], model)
        self.every = QCheckBox("Run on every new image")
        self.every.setChecked(choice.every)
        defaults_button = QPushButton("Defaults")
        defaults_button.setProperty("role", "link")
        defaults_button.clicked.connect(lambda: self._fill({}))
        self._rows = QWidget()
        self._rows.setProperty("role", "panel")
        self._form = QFormLayout(self._rows)
        self._form.setContentsMargins(0, 0, 0, 0)
        self._form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self._read: dict[str, Callable[[], Any]] = {}

        head = QHBoxLayout()
        head.addWidget(self.model, 1)
        head.addWidget(defaults_button)
        column = QVBoxLayout(self)
        column.setContentsMargins(12, 12, 12, 12)
        column.setSpacing(10)
        column.addLayout(head)
        column.addWidget(self._rows)
        column.addWidget(self.every)
        self.model.setCurrentIndex(self.model.findData(choice.model))
        self.model.currentIndexChanged.connect(lambda _: self._fill({}))
        self._fill(choice.params)
        self.model.setFocus()

    def choice(self) -> ModelChoice:
        """What the panel says, holding only settings that are not the default."""
        model = str(self.model.currentData())
        usual = defaults(model)
        params = {k: read() for k, read in self._read.items()}
        return ModelChoice(
            model,
            {k: v for k, v in params.items() if v != usual[k]},
            self.every.isChecked(),
        )

    def _fill(self, params: dict[str, Any]) -> None:
        while self._form.rowCount():
            self._form.removeRow(0)
        self._read.clear()
        model = str(self.model.currentData())
        for key, kind in PARAMS[model].items():
            value = params.get(key, defaults(model)[key])
            self._form.addRow(QLabel(LABELS[key]), self._field(key, kind, value))
        self.adjustSize()

    def _field(self, key: str, kind: Any, value: Any) -> QWidget:
        if isinstance(kind, list):
            box = QComboBox()
            box.addItems(kind)
            box.setCurrentText(str(value))
            self._read[key] = box.currentText
            return box
        if isinstance(kind, str):
            return self._path_field(key, kind, str(value))
        _, low, high = kind
        spin = QDoubleSpinBox()
        spin.setDecimals(1 if high >= 100 else 2)
        spin.setSingleStep(5 if high >= 500 else 0.1)
        spin.setRange(low, high)
        spin.setValue(float(value))
        if key in AUTOMATIC:
            spin.setSpecialValueText("automatic")
        self._read[key] = spin.value
        return spin

    def _path_field(self, key: str, kind: str, value: str) -> QWidget:
        box = QWidget()
        box.setProperty("role", "panel")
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
            if path:  # the panel closed when the file dialog opened
                edit.setText(path)
                self.changed.emit(self.choice())

        browse.clicked.connect(pick)
        row.addWidget(edit, 1)
        row.addWidget(browse)
        self._read[key] = lambda: edit.text().strip()
        return box

    def hideEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        self.changed.emit(self.choice())
        super().hideEvent(event)
