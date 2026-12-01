"""The optional Segment with model dock (napari-multi-segmenter) next to micro-SAM.

These tests use the real widget with a stub model runner, so no model environment is
needed. They need a checkout of napari-multi-segmenter on PYTHONPATH and are skipped
without one.
"""

from __future__ import annotations

import threading

import numpy as np
import pytest

from omero_annotate_ai import presegment

# Tests that need no napari-multi-segmenter: test_presegment_optional.py


pytestmark = pytest.mark.napari

segmenter = pytest.importorskip("napari_multi_segmenter")
widget_module = pytest.importorskip("napari_multi_segmenter._widget")


class StubRunner:
    """Stands in for the Appose workers: one object, labelled 1, in every block."""

    gate: threading.Event | None = None
    closed = 0

    def run(self, name, pixels, params):
        if StubRunner.gate is not None:
            StubRunner.gate.wait(timeout=10)
        labels = np.zeros(pixels.shape, np.uint32)
        labels[2:6, 2:6] = 1
        return labels

    def close(self):
        StubRunner.closed += 1


@pytest.fixture
def viewer(make_napari_viewer, monkeypatch):
    monkeypatch.setattr(widget_module, "Presegmenter", StubRunner)
    StubRunner.gate = None
    v = make_napari_viewer()
    v.add_image(np.zeros((16, 16), np.float32), name="image")
    v.add_labels(np.zeros((16, 16), np.uint32), name="auto_segmentation")
    return v


IMAGES = {"a1": np.zeros((16, 16), np.float32), "a2": np.ones((16, 16), np.float32)}


def _attach(viewer):
    ids = {id(pixels): name for name, pixels in IMAGES.items()}
    viewer.layers["image"].data = IMAGES["a1"]
    tracker = presegment.PresegmentTracker()
    tracker.attach(viewer, ids.get)
    return tracker


def _expected(tracker):
    widget = tracker.widget
    return segmenter.describe(widget.model.value, widget._params())


def test_attach_docks_the_widget_on_the_image_layer(viewer):
    tracker = _attach(viewer)
    assert tracker.widget.image.value is viewer.layers["image"]
    assert presegment.DOCK_NAME == "Segment with model"
    assert "Segment with model" in viewer.window._dock_widgets


def test_widget_offers_only_installed_models(make_napari_viewer, monkeypatch):
    monkeypatch.setattr(widget_module, "Presegmenter", StubRunner)
    monkeypatch.setattr(widget_module, "installed", lambda: ["stardist"])
    widget = widget_module.PresegmentWidget(make_napari_viewer())
    assert list(widget.model.choices) == ["stardist"]
    assert widget.button.text == "Run model"


def test_widget_without_models_says_where_to_install_them(
    make_napari_viewer, monkeypatch
):
    monkeypatch.setattr(widget_module, "Presegmenter", StubRunner)
    monkeypatch.setattr(widget_module, "installed", lambda: [])
    widget = widget_module.PresegmentWidget(make_napari_viewer())
    assert not widget.button.enabled
    assert "SEGMENTER_ENVS" in widget.status.value


def test_settings_are_folded_by_default(viewer):
    tracker = _attach(viewer)
    assert not tracker.widget.settings.isExpanded()


def test_proposal_is_recorded_for_the_shown_image(viewer, qtbot):
    tracker = _attach(viewer)
    tracker.widget._clicked()
    qtbot.waitUntil(lambda: tracker.segmented_with("a1") is not None, timeout=10_000)
    assert tracker.segmented_with("a1") == _expected(tracker)
    assert viewer.layers["auto_segmentation"].data.max() == 1
    assert tracker.collected() == {"a1": _expected(tracker)}


def test_proposal_follows_the_image_it_was_made_on(viewer, qtbot):
    tracker = _attach(viewer)
    tracker.widget._clicked()
    qtbot.waitUntil(lambda: tracker.segmented_with("a1") is not None, timeout=10_000)
    viewer.layers["image"].data = IMAGES["a2"]
    assert tracker.segmented_with("a2") is None
    viewer.layers["image"].data = IMAGES["a1"]
    assert tracker.segmented_with("a1") == _expected(tracker)


def test_late_proposal_is_discarded(viewer, qtbot):
    # The user moves on before a slow run returns: its objects belong to the image
    # left behind and must not land on the one shown now, nor count for either.
    tracker = _attach(viewer)
    StubRunner.gate = threading.Event()
    tracker.widget._clicked()
    viewer.layers["image"].data = IMAGES["a2"]
    StubRunner.gate.set()
    qtbot.waitUntil(lambda: tracker.widget.button.enabled, timeout=10_000)
    assert viewer.layers["auto_segmentation"].data.max() == 0
    assert tracker.collected() == {}
    assert "discarded" in tracker.widget.status.value


def test_auto_segmentation_is_emptied_on_image_change(viewer):
    tracker = _attach(viewer)
    viewer.layers["auto_segmentation"].data[3, 3] = 5
    viewer.layers["image"].data = IMAGES["a2"]
    assert viewer.layers["auto_segmentation"].data.max() == 0
    tracker.detach()


def test_detach_twice_is_safe(viewer):
    tracker = _attach(viewer)
    tracker.detach()
    tracker.detach()
    assert presegment.DOCK_NAME not in viewer.window._dock_widgets
    presegment.PresegmentTracker().detach()  # never attached


def test_detach_closes_the_model_workers(viewer):
    tracker = _attach(viewer)
    before = StubRunner.closed
    tracker.detach()
    assert StubRunner.closed == before + 1


def test_attach_starts_without_earlier_values(viewer, qtbot):
    tracker = _attach(viewer)
    tracker.widget._clicked()
    qtbot.waitUntil(lambda: tracker.collected() != {}, timeout=10_000)
    tracker.detach()
    tracker.attach(viewer, {}.get)  # the same tracker, a new session
    assert tracker.collected() == {}


def test_a_long_status_wraps_instead_of_widening_the_dock(viewer):
    tracker = _attach(viewer)
    from qtpy.QtWidgets import QSizePolicy

    label = tracker.widget.status.native
    assert label.wordWrap()
    # Ignored: the layout may make the label narrower than its text (a long path).
    assert label.sizePolicy().horizontalPolicy() == QSizePolicy.Policy.Ignored
