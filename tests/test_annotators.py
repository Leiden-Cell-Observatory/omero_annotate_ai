"""Annotation tools behind the Annotator protocol (annotators.py)."""

from pathlib import Path
from unittest.mock import MagicMock, Mock

import numpy as np
import pytest
import tifffile

from omero_annotate_ai.annotators import (
    Annotator,
    Batch,
    BatchItem,
    MicroSamAnnotator,
    ScriptedAnnotator,
    install_context_channel_hook,
)


def _batch(tmp_path: Path, n: int = 3) -> Batch:
    items = tuple(
        BatchItem(annotation_id=f"a{i}", pixels=np.full((8, 10), i, dtype=np.uint16))
        for i in range(n)
    )
    return Batch(index=1, items=items, mask_dir=tmp_path / "masks")


def _label(image: np.ndarray) -> np.ndarray:
    return (image + 1).astype(np.uint16)


@pytest.mark.unit
class TestAnnotatorProtocol:
    def test_annotators_satisfy_the_protocol(self):
        assert isinstance(ScriptedAnnotator(_label), Annotator)
        assert isinstance(MicroSamAnnotator(), Annotator)


@pytest.mark.unit
class TestScriptedAnnotator:
    def test_writes_one_mask_per_item(self, tmp_path):
        annotator = ScriptedAnnotator(_label)
        masks = annotator.annotate(_batch(tmp_path))

        assert sorted(masks) == ["a0", "a1", "a2"]
        for i in range(3):
            mask = tifffile.imread(masks[f"a{i}"])
            assert mask.shape == (8, 10) and (mask == i + 1).all()
        call = annotator.calls[0]
        assert (call.n_images, call.written, call.skipped) == (3, (0, 1, 2), ())

    def test_limit_stops_early(self, tmp_path):
        annotator = ScriptedAnnotator(_label, limit=1)
        masks = annotator.annotate(_batch(tmp_path))
        assert list(masks) == ["a0"]
        assert annotator.calls[0].written == (0,)

    def test_skips_existing_files_like_micro_sam(self, tmp_path):
        batch = _batch(tmp_path)
        batch.mask_dir.mkdir()
        tifffile.imwrite(batch.mask_dir / "seg_00000.tif", np.zeros((8, 10)))
        annotator = ScriptedAnnotator(_label)
        annotator.annotate(batch)
        assert annotator.calls[0].skipped == (0,)
        assert annotator.calls[0].written == (1, 2)


def _viewer(image_layer):
    layers = MagicMock()
    viewer = Mock()
    viewer.layers = layers
    return viewer, layers, image_layer


@pytest.mark.unit
class TestContextChannelHook:
    def test_no_op_without_context_channels(self):
        viewer = Mock()
        install_context_channel_hook(viewer, [np.zeros((64, 64))], [{}], {})
        viewer.add_image.assert_not_called()

    def test_adds_layer_for_initial_image(self):
        label = np.zeros((64, 64), dtype=np.uint16)
        dapi = np.ones((64, 64), dtype=np.uint16) * 50
        image_layer = Mock()
        image_layer.data = label
        viewer, layers, _ = _viewer(image_layer)
        layers.__getitem__ = Mock(return_value=image_layer)
        layers.__contains__ = Mock(return_value=False)

        install_context_channel_hook(
            viewer, [label], [{"DAPI": dapi}], {"DAPI": "blue"}
        )

        viewer.add_image.assert_called_once_with(
            dapi, name="DAPI", colormap="blue", blending="additive", visible=True
        )

    def test_follows_the_annotator_to_the_next_image(self):
        labels = [
            np.zeros((64, 64), dtype=np.uint16),
            np.ones((64, 64), dtype=np.uint16),
        ]
        dapi = [np.full((64, 64), 10, np.uint16), np.full((64, 64), 20, np.uint16)]
        dapi_layer = Mock()
        image_layer = Mock()
        image_layer.data = labels[0]
        callbacks = []

        class Events:
            def connect(self, callback):
                callbacks.append(callback)

        image_layer.events = Mock()
        image_layer.events.data = Events()

        def getitem(name):
            return {"image": image_layer, "DAPI": dapi_layer}[name]

        viewer, layers, _ = _viewer(image_layer)
        layers.__getitem__ = Mock(side_effect=getitem)
        layers.__contains__ = Mock(side_effect=lambda name: name == "DAPI")

        install_context_channel_hook(
            viewer, labels, [{"DAPI": d} for d in dapi], {"DAPI": "blue"}
        )
        image_layer.data = labels[1]
        assert len(callbacks) == 1
        callbacks[0](Mock())

        assert dapi_layer.data is dapi[1]


@pytest.mark.napari
def test_context_layer_sits_right_above_the_image():
    # At the bottom, the additive context layer had nothing to add to and the opaque
    # image above hid it. Above the image it is blended in; micro-SAM's label layers
    # stay on top.
    # The viewer model has the layer list and needs no OpenGL, which Qt 6 lacks headless.
    from napari.components import ViewerModel

    viewer = ViewerModel()
    label = np.zeros((16, 16), np.uint16)
    viewer.add_image(label, name="image")
    viewer.add_labels(np.zeros((16, 16), np.uint32), name="committed_objects")
    install_context_channel_hook(
        viewer, [label], [{"phase": np.ones((16, 16), np.uint16)}], {"phase": "gray"}
    )
    assert [layer.name for layer in viewer.layers] == [
        "image",
        "phase",
        "committed_objects",
    ]


@pytest.mark.unit
class TestMicroSamAnnotator:
    def test_missing_micro_sam_raises_annotator_unavailable(
        self, tmp_path, monkeypatch
    ):
        import importlib

        from omero_annotate_ai.errors import AnnotatorUnavailable

        real_import_module = importlib.import_module

        def import_module(name, *args, **kwargs):
            if name == "napari" or name.startswith("micro_sam"):
                raise ImportError(name)
            return real_import_module(name, *args, **kwargs)

        monkeypatch.setattr(importlib, "import_module", import_module)
        with pytest.raises(AnnotatorUnavailable, match="micro-SAM"):
            MicroSamAnnotator().annotate(_batch(tmp_path))

    @staticmethod
    def _fake_micro_sam(monkeypatch) -> Mock:
        import importlib

        sam = Mock()
        sam.batch_annotator.return_value = MagicMock()  # the viewer
        modules = {"napari": MagicMock(), "micro_sam.sam_annotator": sam}
        monkeypatch.setattr(importlib, "import_module", lambda name: modules[name])
        return sam

    def test_initial_masks_go_to_micro_sam_as_initial_segmentations(
        self, tmp_path, monkeypatch
    ):
        sam = self._fake_micro_sam(monkeypatch)
        saved = np.ones((8, 10), np.uint16)
        items = (
            BatchItem("a0", np.zeros((8, 10), np.uint16), initial_mask=saved),
            BatchItem("a1", np.zeros((8, 10), np.uint16)),
        )

        MicroSamAnnotator().annotate(Batch(1, items, tmp_path / "masks"))

        initial = sam.batch_annotator.call_args.kwargs["initial_segmentations"]
        assert initial[0] is saved
        assert initial[1].shape == (8, 10) and not initial[1].any()

    def test_placeholder_mask_has_no_channel_axis(self, tmp_path, monkeypatch):
        sam = self._fake_micro_sam(monkeypatch)
        items = (
            BatchItem("a0", np.zeros((8, 10, 3), np.uint8), initial_mask=None),
            BatchItem(
                "a1", np.zeros((8, 10, 3), np.uint8), initial_mask=np.ones((8, 10))
            ),
        )

        MicroSamAnnotator().annotate(Batch(1, items, tmp_path / "masks"))

        initial = sam.batch_annotator.call_args.kwargs["initial_segmentations"]
        assert initial[0].shape == (8, 10)

    class FakeTracker:
        """Stands in for presegment.PresegmentTracker."""

        def __init__(self):
            self.attached = None
            self.detached = False

        def attach(self, viewer, annotation_id_of):
            self.attached = (viewer, annotation_id_of)

        def collected(self):
            return {"a1": "stardist:2D_versatile_fluo pmin=1"}

        def detach(self):
            self.detached = True

    def _presegment(self, monkeypatch, available):
        from omero_annotate_ai import annotators

        tracker = self.FakeTracker()
        monkeypatch.setattr(annotators.presegment, "available", lambda: available)
        monkeypatch.setattr(annotators.presegment, "PresegmentTracker", lambda: tracker)
        return tracker

    def test_microsam_annotator_attaches_a_tracker_when_available(
        self, tmp_path, monkeypatch
    ):
        sam = self._fake_micro_sam(monkeypatch)
        tracker = self._presegment(monkeypatch, available=True)
        batch = _batch(tmp_path)
        annotator = MicroSamAnnotator()

        annotator.annotate(batch)

        viewer, annotation_id_of = tracker.attached
        assert viewer is sam.batch_annotator.return_value
        for item in batch.items:
            assert annotation_id_of(id(item.pixels)) == item.annotation_id
        copy = np.array(batch.items[2].pixels)  # micro-SAM may hold a copy
        assert annotation_id_of(id(copy)) is None  # unknown id, never shown
        assert tracker.detached
        assert annotator.segmented_with == {"a1": "stardist:2D_versatile_fluo pmin=1"}

    def test_proposal_on_a_context_channel_belongs_to_its_unit(
        self, tmp_path, monkeypatch
    ):
        # Incucyte: annotate phase contrast, run StarDist on the H2B context layer.
        self._fake_micro_sam(monkeypatch)
        tracker = self._presegment(monkeypatch, available=True)
        h2b = np.ones((8, 10), np.uint16)
        items = (BatchItem("a0", np.zeros((8, 10), np.uint16), context={"H2B": h2b}),)

        MicroSamAnnotator().annotate(Batch(1, items, tmp_path / "masks"))

        _, annotation_id_of = tracker.attached
        assert annotation_id_of(id(h2b)) == "a0"

    def test_microsam_annotator_without_the_package_does_not_attach(
        self, tmp_path, monkeypatch
    ):
        self._fake_micro_sam(monkeypatch)
        tracker = self._presegment(monkeypatch, available=False)
        annotator = MicroSamAnnotator()

        annotator.annotate(_batch(tmp_path))

        assert tracker.attached is None
        assert annotator.segmented_with == {}

    def test_a_sam1_model_is_refused_with_a_way_out(self, tmp_path, monkeypatch):
        from omero_annotate_ai.errors import ConfigError

        sam = self._fake_micro_sam(monkeypatch)
        batch = Batch(
            0,
            (BatchItem("a0", np.zeros((8, 10), np.uint16)),),
            tmp_path,
            model_type="vit_b_lm",
        )
        with pytest.raises(ConfigError, match="napari plugin"):
            MicroSamAnnotator().annotate(batch)
        sam.batch_annotator.assert_not_called()

    def test_no_initial_segmentations_when_annotating(self, tmp_path, monkeypatch):
        sam = self._fake_micro_sam(monkeypatch)

        MicroSamAnnotator().annotate(_batch(tmp_path))

        kwargs = sam.batch_annotator.call_args.kwargs
        assert kwargs["initial_segmentations"] is None


@pytest.mark.unit
class TestScriptedReview:
    @staticmethod
    def _review_batch(tmp_path):
        saved = np.full((8, 10), 5, np.uint16)
        item = BatchItem("a0", np.zeros((8, 10), np.uint16), initial_mask=saved)
        return Batch(1, (item,), tmp_path / "masks")

    def test_initial_mask_is_kept_without_review_fn(self, tmp_path):
        masks = ScriptedAnnotator(_label).annotate(self._review_batch(tmp_path))

        assert (tifffile.imread(masks["a0"]) == 5).all()

    def test_review_fn_edits_the_initial_mask(self, tmp_path):
        annotator = ScriptedAnnotator(_label, review_fn=lambda p, m: m * 2)

        masks = annotator.annotate(self._review_batch(tmp_path))

        assert (tifffile.imread(masks["a0"]) == 10).all()
