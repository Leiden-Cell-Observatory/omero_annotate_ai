"""The panel that chooses which model proposes objects (no OpenGL needed)."""

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("qtpy")
pytest.importorskip("pytestqt")

from qtpy.QtWidgets import QWidget  # noqa: E402

from omero_annotate_ai.app import theme  # noqa: E402
from omero_annotate_ai.app.model_choice import (  # noqa: E402
    ModelChoice,
    ModelPanel,
    remember,
    remembered,
)
from omero_annotate_ai.app.models import PARAMS, defaults  # noqa: E402

pytestmark = pytest.mark.napari


class TestModelPanel:
    @pytest.mark.parametrize("model", PARAMS)
    def test_shows_every_setting_and_keeps_only_what_was_changed(self, qtbot, model):
        parent = QWidget()
        qtbot.addWidget(parent)
        panel = ModelPanel(ModelChoice(model), tuple(PARAMS), parent)
        assert panel._form.rowCount() == len(PARAMS[model])
        assert panel.choice() == ModelChoice(model)
        assert set(panel._read) == set(defaults(model))

    def test_another_model_starts_from_its_defaults(self, qtbot):
        parent = QWidget()
        qtbot.addWidget(parent)
        choice = ModelChoice("cellpose4", {"diameter": 60.0, "variant": "cpsam"}, True)
        panel = ModelPanel(choice, ("cellpose4", "stardist"), parent)
        assert panel.choice() == choice
        panel.model.setCurrentIndex(1)
        assert panel.choice() == ModelChoice("stardist", {}, True)


class TestRemembered:
    def test_per_set_and_only_while_the_model_is_installed(self, tmp_path):
        ts = SimpleNamespace(bundle_dir=tmp_path / "server" / "7_nuclei")
        other = SimpleNamespace(bundle_dir=tmp_path / "server" / "8_cells")
        choice = ModelChoice("stardist", {"pmin": 2.0}, True)
        remember(ts, choice)
        assert remembered(ts, ("cellpose4", "stardist")) == choice
        assert remembered(other, ("cellpose4", "stardist")) == ModelChoice("cellpose4")
        assert remembered(ts, ("cellpose4",)) == ModelChoice("cellpose4")
        assert remembered(ts, ()) is None

    def test_a_damaged_entry_is_ignored(self, tmp_path):
        ts = SimpleNamespace(bundle_dir=tmp_path / "server" / "7_nuclei")
        remember(ts, ModelChoice("stardist"))
        store = theme.settings()
        (key,) = store.allKeys()
        store.setValue(key, json.dumps({"colour": "blue"}))
        store.sync()
        assert remembered(ts, ("cellpose4",)) == ModelChoice("cellpose4")
