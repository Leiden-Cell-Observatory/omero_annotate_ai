"""Tests for the napari plugin: headless Qt, the real core on fake OMERO and images."""

import inspect
import os
import threading
from pathlib import Path

import numpy as np
import pytest
import tifffile

napari = pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from omero_annotate_ai.napari_plugin._workers import Embedding  # noqa: E402
from omero_annotate_ai.trainingset import summarize  # noqa: E402
from tests.fakes import annotate, create_set, omero_set, reopen  # noqa: E402

pytestmark = pytest.mark.napari


def _require_real_micro_sam() -> None:
    """Skip unless OAI_REAL_MICRO_SAM=1 and the vit_b_lm weights are cached.

    These tests run SAM on the CPU (~3 GB peak), so they are opt-in: parallel test
    runs on a laptop otherwise push it into the OOM killer.
    """
    if os.environ.get("OAI_REAL_MICRO_SAM") != "1":
        pytest.skip("real micro-SAM test; set OAI_REAL_MICRO_SAM=1 to run it")
    from micro_sam import util

    if not (Path(util.get_cache_directory()) / "models" / "vit_b_lm").exists():
        pytest.skip("vit_b_lm weights not cached; this test does not download them")


class FakeController:
    """Stands in for micro-SAM's annotator: the test edits the mask the user 'drew'.

    Like the real viewer it keeps the array it is given (no copy) and the test edits
    it in place, so a widget that hands over its saved mask would see it change.
    """

    def __init__(self) -> None:
        self.shown: list[np.ndarray] = []
        self.contexts: list[tuple[dict, dict]] = []
        self.colormaps: list[str] = []
        self.held: list[np.ndarray | None] = []
        self.initial: list[np.ndarray | None] = []
        self.mask = np.zeros((16, 16), np.uint32)
        self.torn_down = False
        self.conflict: str | None = None
        self.tracker = None  # the Segment with model tracker, when a test gives one

    def check_layers(self) -> None:
        # A fresh exception each time: a stored one keeps its traceback (and with it
        # the widget) in a reference cycle that the GC may free off the GUI thread.
        if self.conflict is not None:
            from omero_annotate_ai.napari_plugin._controller import LayerConflict

            raise LayerConflict(self.conflict)

    def hold(self, pixels) -> None:
        self.held.append(pixels)

    def show(
        self,
        pixels,
        embedding,
        model_type,
        mask=None,
        context=None,
        colormaps=None,
        colormap="gray",
    ) -> None:
        self.colormaps.append(colormap)
        self.shown.append(pixels)
        self.contexts.append((dict(context or {}), dict(colormaps or {})))
        self.initial.append(None if mask is None else mask.copy())
        self.mask = mask if mask is not None else np.zeros(pixels.shape, np.uint32)

    def current_mask(self) -> np.ndarray:
        return self.mask.copy()

    def teardown(self) -> None:
        self.torn_down = True


class InstantEmbedder:
    """Skips SAM: reports an embedding as ready straight away; records the paths."""

    def __init__(self) -> None:
        self.paths: list[Path] = []

    def compute(self, image, save_path, model_type, on_done, on_error) -> None:
        self.paths.append(Path(save_path))
        on_done(Embedding(Path(save_path), None, None))


def _make_set(tmp_path, storage: str, n_images: int = 3, batch_size: int = 2):
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    config.storage = storage
    config.workflow.batch_size = batch_size
    home = tmp_path / "home"
    ts = create_set(config, source, omero, home)
    return ts, source, omero, home


@pytest.fixture
def make_dock(qtbot):
    from napari.components import ViewerModel

    from omero_annotate_ai.napari_plugin._widget import OMEROAnnotateDock

    def make(home, source, omero=None, conn=None, *, has_sets=True):
        # A viewer model without a canvas: the widget only binds keys, micro-SAM is
        # faked, and an OpenGL canvas crashes on headless CI runners (macOS).
        viewer = ViewerModel()
        controller = FakeController()
        options = {"image_source": source}
        if omero is not None:
            options["omero_writes"] = omero
        widget = OMEROAnnotateDock(
            viewer,
            home=home,
            core_options=options,
            controller=controller,  # type: ignore[arg-type]
            embedder=InstantEmbedder(),  # type: ignore[arg-type]
        )
        widget._conn = conn
        qtbot.addWidget(widget)
        if has_sets:  # the local sets are listed
            qtbot.waitUntil(lambda: widget.open_button.isEnabled(), timeout=5000)
        return widget, controller, viewer

    return make


def _start(widget, qtbot) -> None:
    widget.open_button.click()
    qtbot.waitUntil(
        lambda: widget._pages.currentIndex() == 1 and widget._ready, timeout=10000
    )


class TestDock:
    """The annotate loop end to end on the real core; only micro-SAM is faked."""

    def test_local_set_accept_skip_empty_and_finish_with_note(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        assert "Training: 0/3" in widget.summary.text()
        _start(widget, qtbot)
        assert "Training 0/3" in widget.progress_label.text()

        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()  # image 1: saved
        qtbot.waitUntil(
            lambda: "Training 1/3" in widget.progress_label.text(), timeout=5000
        )
        widget.skip_button.click()  # image 2: skipped, back for a later session
        controller.mask[:] = 0
        qtbot.waitUntil(lambda: widget._ready, timeout=5000)  # image 3 (next batch)
        widget.accept_button.click()  # empty: needs confirmation
        assert "Press Accept again" in widget.status.text()
        widget.accept_button.click()
        qtbot.waitUntil(
            lambda: "Training 2/3" in widget.progress_label.text(), timeout=5000
        )

        widget.note.setText("nuclei only, skipped debris")
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)
        qtbot.waitUntil(lambda: "nuclei only" in widget.summary.text(), timeout=5000)

        summary = summarize(ts.bundle_dir)
        assert summary.progress["training"] == (2, 3)
        assert summary.sessions[-1].note == "nuclei only, skipped debris"
        assert summary.sessions[-1].status == "finished"
        saved = sorted((ts.bundle_dir / "annotation_output").glob("*_mask.tif"))
        assert len(saved) == 2
        assert controller.torn_down
        # Each image is held (shown dimmed) until its embedding is ready; while a
        # next batch loads, the last image is held (None: no new pixels yet).
        assert [h is None for h in controller.held] == [False, False, True, False, True]
        for held, shown in zip(
            [h for h in controller.held if h is not None], controller.shown, strict=True
        ):
            assert held is shown

    class FakeTracker:
        """Stands in for presegment.PresegmentTracker: proposals per annotation ID."""

        def __init__(self, values):
            self.values = values
            self.detached = False

        def segmented_with(self, annotation_id):
            return self.values.get(annotation_id)

        def detach(self):
            self.detached = True

    def test_accept_passes_segmented_with_for_the_accepted_image(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        first = widget._batch.items[0].annotation_id
        controller.tracker = self.FakeTracker({first: "stardist:x pmin=1"})

        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        controller.mask[2:6, 2:6] = 2
        widget.accept_button.click()

        def saved() -> bool:
            return sum(r.processed for r in widget._session._set.rows) == 2

        qtbot.waitUntil(saved, timeout=5000)
        values = {r.annotation_id: r.segmented_with for r in widget._session._set.rows}
        assert values[first] == "stardist:x pmin=1"
        assert sorted(v or "" for v in values.values()) == ["", "", "stardist:x pmin=1"]

    def test_revised_image_records_segmented_with(self, tmp_path, make_dock, qtbot):
        ts, source, omero, home = _make_set(tmp_path, "omero")
        widget, controller, _ = make_dock(home, source, omero, conn=omero.conn())
        _start(widget, qtbot)
        first = widget._batch.items[0].annotation_id
        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        controller.tracker = self.FakeTracker({first: "cellpose4:pretrained"})

        widget.prev_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 0, timeout=5000)
        controller.mask[2:6, 2:6] = 3
        widget.accept_button.click()

        def recorded() -> bool:
            row = next(r for r in widget._session._set.rows if r.annotation_id == first)
            return row.segmented_with == "cellpose4:pretrained"

        qtbot.waitUntil(recorded, timeout=5000)

    def test_shown_context_channels_map_to_their_unit(self, tmp_path, make_dock):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, _, _ = make_dock(home, source)
        pixels, h2b = np.zeros((4, 4)), np.ones((4, 4))
        widget._register_shown(pixels, "u1", {"H2B": h2b})
        assert widget._shown_ids[id(pixels)] == "u1"
        assert widget._shown_ids[id(h2b)] == "u1"

    def test_accept_without_tracker_passes_nothing(self, tmp_path, make_dock, qtbot):
        ts, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()
        qtbot.waitUntil(
            lambda: any(r.processed for r in widget._session._set.rows), timeout=5000
        )
        assert all(r.segmented_with is None for r in widget._session._set.rows)

    def test_omero_set_uploads_each_accepted_image_once(
        self, tmp_path, make_dock, qtbot
    ):
        _, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        widget, controller, _ = make_dock(home, source, omero, conn=omero.conn())
        _start(widget, qtbot)
        controller.mask[1:4, 1:4] = 7
        widget.accept_button.click()
        qtbot.waitUntil(
            lambda: "Training 1/2" in widget.progress_label.text(), timeout=5000
        )
        widget.finish_button.click()  # image 2 stays pending for a later session
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)

        tags = omero.uploads_per_tag()
        assert list(tags.values()) == [(1, 1)]  # one label and one ROI, tagged
        qtbot.waitUntil(lambda: "Training: 1/2" in widget.summary.text(), timeout=5000)

    def test_the_dock_shrinks_to_the_annotate_page(self, tmp_path, make_dock, qtbot):
        _, source, _, home = _make_set(tmp_path, "local")
        widget = make_dock(home, source)[0]
        start = widget.minimumSizeHint().height()
        _start(widget, qtbot)
        # micro-SAM's dock sits below: the short annotate page must not keep the
        # start page's height.
        assert widget.minimumSizeHint().height() < start

    def test_prev_goes_back_to_an_uncommitted_image(self, tmp_path, make_dock, qtbot):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        widget.skip_button.click()
        assert widget._cursor == 1
        widget.prev_button.click()
        assert widget._cursor == 0
        assert len(controller.shown) == 3

    def test_the_next_embedding_is_computed_while_annotating(
        self, tmp_path, make_dock, qtbot
    ):
        _, source, _, home = _make_set(tmp_path, "local")
        widget = make_dock(home, source)[0]
        _start(widget, qtbot)
        names = [p.name for p in widget._embedder.paths]
        assert names == ["embedding_00000.zarr", "embedding_00001.zarr"]

    def test_prev_reopens_a_saved_image_and_saves_corrections(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, omero, home = _make_set(tmp_path, "omero")
        widget, controller, _ = make_dock(home, source, omero, conn=omero.conn())
        _start(widget, qtbot)
        first = widget._batch.items[0].annotation_id
        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)

        widget.prev_button.click()  # back to the saved image, with its mask
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 0, timeout=5000)
        assert controller.initial[-1].max() == 1
        label = next(r.label_id for r in ts.units() if r.annotation_id == first)
        controller.mask[2:6, 2:6] = 3  # a correction
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)

        def replaced() -> bool:
            row = next(r for r in widget._session._set.rows if r.annotation_id == first)
            return row.label_id != label

        qtbot.waitUntil(replaced, timeout=5000)
        assert list(omero.uploads_per_tag().values()) == [(1, 1)]

    def test_prev_reaches_images_saved_in_earlier_batches(
        self, tmp_path, make_dock, qtbot
    ):
        _, source, _, home = _make_set(tmp_path, "local")  # batches of 2
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        first_batch = widget._batch.index
        for value in (1, 2):
            controller.mask[2:6, 2:6] = value
            widget.accept_button.click()
            qtbot.waitUntil(lambda: widget._ready, timeout=5000)
        assert widget._batch.index == first_batch + 1 and widget._cursor == 0

        widget.prev_button.click()
        qtbot.waitUntil(
            lambda: widget._ready and widget._revisit is not None, timeout=5000
        )
        assert controller.initial[-1].max() == 2  # the last saved image
        widget.prev_button.click()
        qtbot.waitUntil(lambda: controller.initial[-1].max() == 1, timeout=5000)
        widget.skip_button.click()  # unchanged: back to the image still to do
        qtbot.waitUntil(lambda: widget._ready and widget._revisit is None, timeout=5000)
        assert widget._batch.index == first_batch + 1 and widget._cursor == 0

    def test_a_correction_from_an_earlier_batch_is_saved_and_counted_once(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, _, home = _make_set(tmp_path, "local")  # batches of 2
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        for value in (1, 2):
            controller.mask[2:6, 2:6] = value
            widget.accept_button.click()
            qtbot.waitUntil(lambda: widget._ready, timeout=5000)
        assert len(widget._history) == 2

        widget.prev_button.click()
        qtbot.waitUntil(
            lambda: widget._ready and widget._revisit is not None, timeout=5000
        )
        corrected = widget._revisit
        controller.mask[:] = 0
        controller.mask[8:12, 8:12] = 9
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._revisit is None, timeout=5000)

        def saved() -> np.ndarray:
            from omero_annotate_ai.bundle import mask_path

            return tifffile.imread(mask_path(ts.bundle_dir, corrected))

        qtbot.waitUntil(lambda: saved().max() == 9, timeout=5000)
        assert "Training 2/3" in widget.progress_label.text()  # not counted twice
        assert not list((ts.bundle_dir / ".scratch").glob("*/*_mask.tif"))

    def test_exclude_marks_the_image_done_without_a_mask(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, omero, home = _make_set(tmp_path, "omero")
        widget, _, _ = make_dock(home, source, omero, conn=omero.conn())
        _start(widget, qtbot)
        excluded = widget._batch.items[0].annotation_id
        widget.exclude_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        assert "Training 1/3 (1 excluded)" in widget.progress_label.text()

        def row():
            return next(
                r for r in widget._session._set.rows if r.annotation_id == excluded
            )

        qtbot.waitUntil(lambda: row().excluded, timeout=5000)
        assert omero.uploads_per_tag() == {}
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)
        qtbot.waitUntil(lambda: "(1 excluded)" in widget.summary.text(), timeout=5000)
        table = omero.tables[ts.table_id].set_index("annotation_id")
        assert table.loc[excluded, "annotation_type"] == "excluded"

    def test_an_excluded_image_can_be_saved_after_all(self, tmp_path, make_dock, qtbot):
        ts, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        widget.exclude_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        widget.prev_button.click()  # back to the excluded image
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 0, timeout=5000)
        assert "excluded" in widget.current_label.text()
        assert not widget.exclude_button.isEnabled()
        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        qtbot.waitUntil(
            lambda: (
                "Training 1/3" in widget.progress_label.text()
                and "excluded" not in widget.progress_label.text()
            ),
            timeout=5000,
        )
        output = ts.bundle_dir / "annotation_output"
        qtbot.waitUntil(lambda: len(list(output.glob("*_mask.tif"))) == 1, timeout=5000)

    def test_an_excluded_image_is_not_shown_again(self, tmp_path, make_dock, qtbot):
        _, source, _, home = _make_set(tmp_path, "local", batch_size=3)
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        widget.skip_button.click()  # A: later
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        widget.exclude_button.click()  # B
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 2, timeout=5000)
        widget.prev_button.click()
        widget.prev_button.click()  # back to A, past B
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 0, timeout=5000)
        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()  # A saved: on to C, not B
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 2, timeout=5000)

    def test_an_image_done_elsewhere_meanwhile_is_left_alone(
        self, tmp_path, make_dock, qtbot
    ):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        widget._session.exclude = lambda batch, ids, **kwargs: ()  # theirs won
        widget.exclude_button.click()
        qtbot.waitUntil(lambda: "theirs is kept" in widget.notice.text(), timeout=5000)
        assert "Training 1/3" in widget.progress_label.text()  # done, by them
        assert "excluded" not in widget.progress_label.text()
        widget.prev_button.click()  # nothing before it is offered
        assert widget._cursor == 1 and widget._ready
        assert 0 in widget._committed

    def test_a_failed_exclude_leaves_the_image_to_do(self, tmp_path, make_dock, qtbot):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, _, _ = make_dock(home, source)
        _start(widget, qtbot)

        def offline(batch, ids, **kwargs):
            raise ConnectionError("server gone")

        widget._session.exclude = offline
        widget.exclude_button.click()
        qtbot.waitUntil(lambda: "server gone" in widget.status.text(), timeout=5000)
        assert "Training 0/3" in widget.progress_label.text()
        assert not widget._excluded

    def test_review_sessions_cannot_exclude(self, tmp_path, make_dock, qtbot):
        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        annotate(ts)
        widget, _, _ = make_dock(home, source, omero, conn=omero.conn())
        widget.review.setChecked(True)
        _start(widget, qtbot)
        assert not widget.exclude_button.isEnabled()

    def test_a_saved_image_cannot_be_excluded(self, tmp_path, make_dock, qtbot):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        assert widget.exclude_button.isEnabled()
        controller.mask[2:6, 2:6] = 1
        widget.accept_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 1, timeout=5000)
        widget.prev_button.click()
        qtbot.waitUntil(lambda: widget._ready and widget._cursor == 0, timeout=5000)
        assert not widget.exclude_button.isEnabled()

    def test_skip_does_nothing_while_the_next_batch_loads(
        self, tmp_path, make_dock, qtbot
    ):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)
        _start(widget, qtbot)
        for value in (1, 2):
            qtbot.waitUntil(lambda: widget._ready, timeout=5000)
            controller.mask[2:6, 2:6] = value
            widget.accept_button.click()
        widget._skip()  # the next batch is still loading
        widget._prev()
        qtbot.waitUntil(lambda: widget._ready, timeout=5000)
        assert len(widget._history) == 2  # added once
        assert widget._cursor == 0 and widget._revisit is None

    def test_keys_are_bound_only_while_annotating(self, tmp_path, make_dock, qtbot):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, _, viewer = make_dock(home, source)
        _start(widget, qtbot)
        assert "N" in {str(k) for k in viewer.keymap}
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)
        assert "N" not in {str(k) for k in viewer.keymap}

    def test_quitting_mid_session_records_it_as_interrupted(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, _, home = _make_set(tmp_path, "local")
        widget, _, _ = make_dock(home, source)
        _start(widget, qtbot)
        widget._interrupt()
        assert summarize(ts.bundle_dir).sessions[-1].status == "interrupted"

    def test_review_starts_from_saved_masks_and_saves_only_changes(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        annotate(ts)
        before = omero.uploads_per_tag()
        widget, controller, _ = make_dock(home, source, omero, conn=omero.conn())
        widget.review.setChecked(True)
        _start(widget, qtbot)

        first = controller.initial[-1]
        assert first is not None and first.any()  # the saved mask, to correct
        controller.mask[:2, :2] = 0  # a correction
        widget.accept_button.click()
        qtbot.waitUntil(
            lambda: "revised 1" in widget.progress_label.text(), timeout=5000
        )
        qtbot.waitUntil(lambda: widget._ready, timeout=5000)
        assert controller.initial[-1] is not None
        widget.accept_button.click()  # second image accepted unchanged
        qtbot.waitUntil(lambda: not widget._ready, timeout=5000)
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)

        record = summarize(ts.bundle_dir).sessions[-1]
        assert (record.kind, record.n_annotated) == ("review", 1)
        assert "1 image(s) revised" in widget.status.text()
        after = omero.uploads_per_tag()
        assert list(after.values()) == [(1, 1), (1, 1)]  # replaced, not duplicated
        assert set(after) == set(before)
        revised = [u for u in omero.labels.values() if not u.pixels[:2, :2].any()]
        assert len(revised) == 1

    def test_units_needing_review_and_claims_elsewhere_are_announced(
        self, tmp_path, make_dock, qtbot
    ):
        from datetime import UTC, datetime

        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=3)
        anna = reopen(ts, source, omero, user="anna", home=home)
        waiting = ts.rows[1].annotation_id
        session = anna.start_session(ids=[waiting])  # she could not upload it
        session.next_batch()
        mask = tmp_path / "mask.tif"
        tifffile.imwrite(mask, np.ones((16, 16), np.uint16))
        session.keep(waiting, mask)
        session.finish()
        omero.fail = {"label": omero.calls.get("label", 0) + 1}
        table = omero.tables[ts.table_id]
        table.loc[0, "claimed_by"] = "1@someone/elsewhere"
        table.loc[0, "claimed_at"] = datetime.now(UTC).isoformat()
        widget, _, _ = make_dock(home, source, omero, conn=omero.conn())
        _start(widget, qtbot)

        assert "1 image(s) are skipped" in widget.notice.text()
        assert "another computer" in widget.notice.text()
        assert widget._batch is not None
        shown = {item.annotation_id for item in widget._batch.items}
        assert shown == {ts.rows[2].annotation_id}

    def test_closing_the_viewer_window_releases_claims(
        self, tmp_path, make_dock, qtbot
    ):
        from qtpy.QtWidgets import QMainWindow

        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        widget, _, _ = make_dock(home, source, omero, conn=omero.conn())
        window = QMainWindow()  # stands in for napari's window, which hosts the dock
        window.setCentralWidget(widget)
        window.show()
        _start(widget, qtbot)
        table = omero.tables[ts.table_id]
        assert (table["claimed_by"].astype(str) != "").all()  # both shown are claimed

        window.close()  # napari keeps running (e.g. Jupyter); the session must end
        assert summarize(ts.bundle_dir).sessions[-1].status == "interrupted"
        assert (omero.tables[ts.table_id]["claimed_by"].fillna("") == "").all()

    def test_finish_stops_accepting_and_handing_out_batches(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, _, home = _make_set(tmp_path, "local")
        widget, controller, viewer = make_dock(home, source)
        _start(widget, qtbot)
        controller.mask[2:6, 2:6] = 1
        widget.finish_button.click()
        assert "N" not in {str(k) for k in viewer.keymap}  # unbound at once
        widget._accept()  # a late key press or click does nothing
        widget._skip()
        widget._advance()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)

        summary = summarize(ts.bundle_dir)
        assert summary.progress["training"] == (0, 3)
        assert summary.sessions[-1].status == "finished"
        assert not list((ts.bundle_dir / "annotation_output").glob("*_mask.tif"))

    def test_a_failing_first_batch_interrupts_the_session(
        self, tmp_path, make_dock, qtbot, monkeypatch
    ):
        from omero_annotate_ai.session import AnnotationSession

        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        widget, _, _ = make_dock(home, source, omero, conn=omero.conn())

        def broken(self):
            raise OSError("image server unreachable")

        monkeypatch.setattr(AnnotationSession, "next_batch", broken)
        widget.open_button.click()
        assert not widget.folder_button.isEnabled()  # nothing else starts meanwhile
        assert not widget.review.isEnabled()
        qtbot.waitUntil(lambda: "unreachable" in widget.status.text(), timeout=5000)

        assert summarize(ts.bundle_dir).sessions[-1].status == "interrupted"
        assert widget.open_button.isEnabled() and widget.folder_button.isEnabled()
        assert widget.review.isEnabled() and widget._session is None

    def test_a_layer_conflict_is_reported_before_anything_is_claimed(
        self, tmp_path, make_dock, qtbot
    ):
        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        widget, controller, _ = make_dock(home, source, omero, conn=omero.conn())
        controller.conflict = "Rename or remove the layers 'image'"
        widget.open_button.click()

        assert "Rename or remove" in widget.status.text()
        assert summarize(ts.bundle_dir).sessions == ()
        assert (omero.tables[ts.table_id]["claimed_by"].fillna("") == "").all()

    def test_review_edits_never_change_the_saved_mask(self, tmp_path, make_dock, qtbot):
        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        annotate(ts)
        widget, controller, _ = make_dock(home, source, omero, conn=omero.conn())
        widget.review.setChecked(True)
        _start(widget, qtbot)
        saved = controller.initial[-1]
        assert saved is not None
        controller.mask[:] = 0  # edits in the viewer, not accepted
        widget.skip_button.click()
        qtbot.waitUntil(lambda: widget._ready, timeout=5000)
        widget.prev_button.click()  # back to the first image: its saved mask again
        qtbot.waitUntil(lambda: widget._ready, timeout=5000)
        np.testing.assert_array_equal(controller.initial[-1], saved)
        widget.accept_button.click()  # unchanged: the upload stays
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=5000)
        assert summarize(ts.bundle_dir).sessions[-1].n_annotated == 0

    def test_an_image_that_fails_to_show_can_be_skipped(
        self, tmp_path, make_dock, qtbot
    ):
        _, source, _, home = _make_set(tmp_path, "local")
        widget, controller, _ = make_dock(home, source)

        def broken(*args, **kwargs):
            raise RuntimeError("embedding failed")

        controller.show = broken
        widget.open_button.click()
        qtbot.waitUntil(
            lambda: "embedding failed" in widget.status.text(), timeout=5000
        )
        assert widget.skip_button.isEnabled() and not widget.accept_button.isEnabled()
        widget.skip_button.click()
        assert widget._cursor == 1

    def test_closing_the_window_is_ignored_when_the_close_is_cancelled(
        self, tmp_path, make_dock, qtbot
    ):
        from qtpy.QtWidgets import QMainWindow

        class AskingWindow(QMainWindow):  # napari asks; here the user says "no"
            def closeEvent(self, event):
                event.ignore()

        ts, source, _, home = _make_set(tmp_path, "local")
        widget, _, _ = make_dock(home, source)
        window = AskingWindow()
        window.setCentralWidget(widget)
        window.show()
        _start(widget, qtbot)
        window.close()
        qtbot.wait(50)  # the deferred check runs
        assert widget._session is not None
        assert summarize(ts.bundle_dir).sessions[-1].status == "open"

    def test_removing_the_dock_ends_the_session(self, tmp_path, make_dock, qtbot):
        from qtpy.QtWidgets import QWidget

        ts, source, omero, home = _make_set(tmp_path, "omero", n_images=2)
        widget, controller, viewer = make_dock(home, source, omero, conn=omero.conn())
        holder = QWidget()  # napari's dock widget
        widget.setParent(holder)
        _start(widget, qtbot)
        widget.setParent(None)  # napari removes the dock
        assert summarize(ts.bundle_dir).sessions[-1].status == "interrupted"
        assert (omero.tables[ts.table_id]["claimed_by"].fillna("") == "").all()
        assert controller.torn_down
        assert "N" not in {str(k) for k in viewer.keymap}

    def test_deleting_the_dock_ends_the_session(self, tmp_path, qtbot):
        from napari.components import ViewerModel
        from qtpy.QtWidgets import QWidget

        from omero_annotate_ai.napari_plugin._widget import OMEROAnnotateDock

        ts, source, _, home = _make_set(tmp_path, "local")
        holder = QWidget()
        widget = OMEROAnnotateDock(
            ViewerModel(),
            home=home,
            core_options={"image_source": source},
            controller=FakeController(),  # type: ignore[arg-type]
            embedder=InstantEmbedder(),  # type: ignore[arg-type]
        )
        widget.setParent(holder)
        qtbot.waitUntil(lambda: widget.open_button.isEnabled(), timeout=5000)
        _start(widget, qtbot)
        holder.deleteLater()  # napari deletes the dock with the widget in it
        qtbot.waitUntil(
            lambda: summarize(ts.bundle_dir).sessions[-1].status == "interrupted",
            timeout=5000,
        )

    def test_failed_connection_is_reported(
        self, tmp_path, make_dock, qtbot, monkeypatch
    ):
        from omero_annotate_ai.errors import ConnectionFailed
        from omero_annotate_ai.omero.simple_connection import SimpleOMEROConnection

        _, source, _, home = _make_set(tmp_path, "local")
        widget = make_dock(home, source)[0]

        def refuse(self, *args, **kwargs):
            raise ConnectionFailed("login failed")

        monkeypatch.setattr(SimpleOMEROConnection, "connect", refuse)
        widget.host.setText("omero.example.org")
        widget.user.setText("someone")
        widget.password.setText("secret")
        widget.connect_button.click()
        qtbot.waitUntil(lambda: "login failed" in widget.status.text(), timeout=5000)
        assert widget.password.text() == ""
        assert widget.connect_button.isEnabled()
        assert not widget.list_button.isEnabled()

    def test_a_session_key_joins_without_user_or_password(
        self, tmp_path, make_dock, qtbot, monkeypatch
    ):

        from omero_annotate_ai.omero.simple_connection import SimpleOMEROConnection

        _, source, _, home = _make_set(tmp_path, "local")
        widget = make_dock(home, source)[0]
        joined = []
        monkeypatch.setattr(
            SimpleOMEROConnection,
            "join_session",
            lambda self, host, key: joined.append((host, key)) or _fake_gateway(),
        )
        widget.host.setText("omero.example.org")
        widget.user.setText("")
        widget.session_key.setText("abc-123")
        widget.connect_button.click()
        assert widget.session_key.text() == ""
        qtbot.waitUntil(lambda: widget.list_button.isEnabled(), timeout=5000)
        assert joined == [("omero.example.org", "abc-123")]

    def test_stay_logged_in_saves_a_login_that_connects_next_time(
        self, tmp_path, make_dock, qtbot, monkeypatch
    ):
        from unittest.mock import MagicMock

        from omero_annotate_ai.omero import tokens
        from omero_annotate_ai.omero.simple_connection import SimpleOMEROConnection

        _, source, _, home = _make_set(tmp_path, "local")
        gateway = _fake_gateway()
        gateway.getEventContext.return_value.userName = "someone"
        gateway.getSessionService.return_value.createUserSession.return_value.getUuid.return_value.getValue.return_value = "tok-1"  # noqa: E501
        monkeypatch.setattr(
            SimpleOMEROConnection, "connect", lambda self, *a, **kw: gateway
        )
        joined = []
        monkeypatch.setattr(
            SimpleOMEROConnection,
            "join_session",
            lambda self, *args: joined.append(args) or MagicMock(),
        )
        monkeypatch.setattr(tokens, "_end_session", lambda login: None)

        widget = make_dock(home, source)[0]
        assert widget.server.currentData() is None  # only "New server"
        widget.host.setText("omero.example.org")
        widget.user.setText("someone")
        widget.password.setText("secret")
        widget.connect_button.click()
        qtbot.waitUntil(lambda: "Login saved" in widget.status.text(), timeout=5000)
        server = widget.server.currentData()
        assert server.login is not None and server.host == "omero.example.org"
        assert widget.password.placeholderText() == "not needed: saved login"

        widget.connect_button.click()  # no password: the saved login is used
        qtbot.waitUntil(lambda: bool(joined), timeout=5000)
        assert joined == [("omero.example.org", "tok-1", None, True)]

        widget.forget_button.click()
        qtbot.waitUntil(lambda: widget.server.currentData() is None, timeout=5000)
        assert tokens.saved_logins() == []

    def test_the_password_is_never_stored(
        self, tmp_path, make_dock, qtbot, monkeypatch
    ):
        """The real connect() runs against a fake gateway; the password does not
        reach the connection history, and the field is cleared."""
        from unittest.mock import MagicMock

        from omero_annotate_ai.omero import simple_connection as sc

        _, source, _, home = _make_set(tmp_path, "local")
        widget = make_dock(home, source)[0]
        history = sc.SimpleOMEROConnection()._get_connections_file()
        gateway_class = MagicMock()
        gateway_class.return_value = _fake_gateway()
        monkeypatch.setattr(sc, "CheckedGateway", gateway_class)
        widget.host.setText("omero.example.org")
        widget.user.setText("someone")
        widget.password.setText("secret")
        widget.connect_button.click()
        assert widget.password.text() == ""
        qtbot.waitUntil(lambda: widget.list_button.isEnabled(), timeout=5000)
        assert b"secret" not in history.read_bytes()


class TestContextLayers:
    """Context channels the set asks for are shown next to the annotated image."""

    def test_context_layers_follow_the_image_and_sit_above_it(self):
        from napari.components import ViewerModel

        from omero_annotate_ai.napari_plugin._controller import MicroSamController

        viewer = ViewerModel()
        viewer.add_image(np.zeros((8, 8)), name="image")
        viewer.add_labels(np.zeros((8, 8), np.uint32), name="committed_objects")
        controller = MicroSamController(viewer)  # type: ignore[arg-type]
        gfp = np.full((8, 8), 7.0)
        controller._show_context({"GFP": gfp}, {"GFP": "magenta"})
        names = [layer.name for layer in viewer.layers]
        assert names == ["image", "GFP (context)", "committed_objects"]
        layer = viewer.layers["GFP (context)"]
        assert layer.colormap.name == "magenta" and layer.blending == "additive"
        controller._show_context({"GFP": gfp + 1}, {"GFP": "magenta"})
        assert layer.data.max() == 8 and layer.visible
        controller._show_context(None, {"GFP": "magenta"})  # an earlier batch's image
        assert not layer.visible
        controller.teardown()
        assert "GFP (context)" not in viewer.layers


def _fake_gateway():
    """A logged-in gateway with one empty group, for tests that only connect."""
    from unittest.mock import MagicMock

    gateway = MagicMock()
    gateway.getObject.side_effect = lambda kind, oid: None
    return _browsable(gateway, containers=())


def _browsable(conn, containers=((1, "nuclei dataset"), (2, "other data"))):
    """Give a fake connection one group (3) with user 1, and these datasets."""
    from unittest.mock import Mock

    group = Mock()
    group.getName.return_value = "lab"
    group.getId.return_value = 3
    me, bob = Mock(), Mock()
    me.getFullName.return_value, me.getId.return_value = "Me Myself", 1
    bob.getFullName.return_value, bob.getId.return_value = "Bob B", 2
    group.groupSummary.return_value = ([bob], [me])
    conn.isAdmin.return_value = False
    conn.getGroupsMemberOf.return_value = [group]
    conn.getEventContext.return_value.groupId = 3
    conn.getUserId.return_value = 1
    found = []
    for cid, name in containers:
        item = Mock()
        item.getId.return_value, item.getName.return_value = cid, name
        found.append(item)
    conn.getObjects.return_value = found
    lookup = conn.getObject.side_effect
    conn.getObject.side_effect = lambda kind, oid: (
        group if kind == "ExperimenterGroup" else lookup(kind, oid)
    )
    return conn


class TestWizard:
    """Server -> Data -> New training set -> annotate, on the fakes."""

    INFO = {
        "container_name": "nuclei dataset",
        "total_images": 2,
        "dimensions": {"X": 16, "Y": 16, "Z": 1, "C": 2, "T": 1},
        "channel_names": ["DAPI", "GFP"],
        "sample_image_id": 1,
    }

    @pytest.fixture
    def wizard(self, tmp_path, make_dock, qtbot, monkeypatch):
        from omero_annotate_ai import trainingset
        from omero_annotate_ai.napari_plugin import _widget

        config, source, omero = omero_set(tmp_path, n_images=2)
        conn = _browsable(omero.conn())
        monkeypatch.setattr(_widget, "get_container_info", lambda *a: self.INFO)
        monkeypatch.setattr(_widget, "list_training_sets", lambda *a: [])
        monkeypatch.setattr(
            trainingset.ezomero, "get_image_ids", lambda *a, **kw: [1, 2]
        )
        widget, controller, viewer = make_dock(
            tmp_path / "home", source, omero, has_sets=False
        )
        widget._conn = conn
        widget.browser.set_connection(conn)
        qtbot.waitUntil(lambda: widget.browser.list.count() == 2, timeout=5000)
        return widget, controller, omero, conn

    def test_browser_lists_my_data_and_filters_it(self, wizard, qtbot):
        widget, _, _, conn = wizard
        browser = widget.browser
        assert [browser.owner.itemText(i) for i in range(browser.owner.count())] == [
            "Me",
            "All members",
            "Bob B",
        ]
        assert conn.getObjects.call_args.kwargs == {"opts": {"owner": 1}}
        assert "2 datasets" in browser.count.text()
        browser.search.setText("nuc")
        assert browser.list.count() == 1
        assert "1 of 2" in browser.count.text()
        browser.search.setText("2")  # an ID
        assert browser.list.item(0).text() == "other data (ID 2)"
        assert browser.find.isEnabled()

    def test_picks_survive_the_search_and_fill_the_form(self, wizard, qtbot):
        widget, _, _, _ = wizard
        browser = widget.browser
        assert not widget.next_button.isEnabled()
        browser.list.item(0).setSelected(True)
        assert browser.selected == [1]
        qtbot.waitUntil(
            lambda: widget.new_set.channels.label.count() == 2, timeout=5000
        )
        assert widget.new_set.name.text() == "nuclei dataset"
        assert "DAPI" in widget.container_info.text()
        assert widget.next_button.isEnabled()
        browser.search.setText("other")
        assert browser.list.item(0).text() == "nuclei dataset (ID 1)"  # still picked
        browser.list.item(1).setSelected(True)
        assert browser.selected == [1, 2]
        assert "Picked:" in browser.picked_info.text()

    def test_go_to_id_switches_group_and_picks(self, wizard, qtbot, monkeypatch):
        from omero_annotate_ai.napari_plugin import _wizard

        widget, _, _, conn = wizard
        monkeypatch.setattr(_wizard, "find_container", lambda *a: 5)
        conn.getGroupFromContext.return_value.getName.return_value = "other lab"
        widget.browser.search.setText("2")
        widget.browser.find.click()
        qtbot.waitUntil(lambda: widget.browser.selected == [2], timeout=5000)
        conn.setGroupForSession.assert_called_with(5)
        assert widget.browser.group.currentText() == "other lab"
        assert widget.browser.owner.currentText() == "All members"

    def test_a_superscript_is_not_an_id(self, wizard):
        """A digit to Python, but int() refuses it."""
        browser = wizard[0].browser
        browser.search.setText("\N{SUPERSCRIPT TWO}")
        assert not browser.find.isEnabled()

    @pytest.fixture
    def slow_browser(self, qtbot, monkeypatch):
        """A browser whose OMERO calls answer when the test says so."""
        from unittest.mock import MagicMock

        from omero_annotate_ai.napari_plugin import _wizard

        lists = {"dataset": [("nuclei", 1)], "plate": [("screen A", 1)]}
        monkeypatch.setattr(_wizard, "list_groups", lambda conn: [("lab", 1)])
        monkeypatch.setattr(
            _wizard, "list_group_members", lambda conn, gid: [("Bob", 9)]
        )
        monkeypatch.setattr(
            _wizard,
            "list_containers",
            lambda conn, kind, owner=None: [
                (f"{name} of {owner}", cid) for name, cid in lists[kind]
            ],
        )
        waiting = []
        browser = _wizard.ContainerBrowser(lambda fn, done: waiting.append((fn, done)))
        qtbot.addWidget(browser)
        conn = MagicMock()
        conn.getEventContext.return_value.groupId = 1
        conn.getUserId.return_value = 2

        def answer(n=1):
            for _ in range(n):
                fn, done = waiting.pop(0)
                done(fn())

        def switch(kind):
            browser.container_type.setCurrentText(kind)
            browser._on_type()

        def listed():
            return [browser.list.item(i).text() for i in range(browser.list.count())]

        browser.set_connection(conn)
        return browser, waiting, answer, switch, listed

    def test_an_answer_for_the_previous_type_is_dropped(self, slow_browser):
        """Its containers would be picked as plates: another image with the same ID."""
        browser, waiting, answer, switch, listed = slow_browser
        answer()
        browser._load()
        switch("plate")
        answer()
        assert listed() == []
        answer()
        assert listed() == ["screen A of 2 (ID 1)"] and not waiting

    def test_the_type_changed_before_the_groups_were_there(self, slow_browser):
        browser, waiting, answer, switch, listed = slow_browser
        switch("plate")
        answer(len(waiting))
        while waiting:
            answer()
        assert browser.group.currentText() == "lab"
        assert browser.owner.currentText() == "Me"
        assert listed() == ["screen A of 2 (ID 1)"]

    def test_the_type_changed_while_an_id_is_looked_up(self, slow_browser, monkeypatch):
        from omero_annotate_ai.napari_plugin import _wizard

        browser, waiting, answer, switch, listed = slow_browser
        answer()
        monkeypatch.setattr(_wizard, "find_container", lambda *a: 1)
        browser.search.setText("1")
        browser._find()
        switch("plate")
        while waiting:
            answer()
        assert browser.selected == []  # dataset 1 is not plate 1
        assert "screen A" in listed()[0]

    def test_channel_table_follows_the_annotated_channel(self, wizard, qtbot):
        widget, _, _, _ = wizard
        widget.browser.list.item(0).setSelected(True)
        table = widget.new_set.channels
        qtbot.waitUntil(lambda: table.label.count() == 2, timeout=5000)
        assert [r.train for r in table.rows] == [True, False]
        table.label.setCurrentIndex(1)
        assert [r.train for r in table.rows] == [False, True]
        table._widgets[0][2].setChecked(True)  # show DAPI in napari
        colour = table._widgets[1][3]  # the annotated channel's colour
        assert colour.isEnabled() and colour.currentText() == "gray"
        assert table._widgets[0][3].isEnabled()  # shown: its colour can be picked
        colour.setCurrentText("green")
        form = widget.new_set.form("dataset", [1], "vit_b_lm", 0)
        display = form.to_config().display
        assert display.specs() == [(0, "DAPI", "blue")]
        assert display.label_colormap == "green"

    def test_create_and_annotate_a_new_set(self, wizard, qtbot):
        widget, controller, omero, _ = wizard
        widget.browser.list.item(0).setSelected(True)
        qtbot.waitUntil(
            lambda: widget.new_set.channels.label.count() == 2, timeout=5000
        )
        widget.steps.setCurrentIndex(2)
        assert widget.new_button.isEnabled()
        widget.new_button.click()
        dialog = widget.new_dialog
        assert dialog.isVisible() and "nuclei dataset (ID 1)" in dialog.heading.text()
        widget.new_set.name.setText("wizard_set")
        widget.new_set.counts["training"].setValue(2)
        widget.new_set.counts["validation"].setValue(0)
        widget.batch_size.setValue(2)
        dialog.create_button.click()
        assert not dialog.isVisible()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 1, timeout=10000)
        for _ in range(2):
            qtbot.waitUntil(lambda: widget._ready, timeout=10000)
            controller.mask = np.ones(controller.shown[-1].shape, np.uint32)
            widget.accept_button.click()
        qtbot.waitUntil(lambda: not widget._ready, timeout=10000)
        widget.note.setText("made in the wizard")
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=10000)
        [table] = omero.tables.values()
        assert len(table) == 2 and table["processed"].astype(bool).all()
        assert "wizard_set" in next(iter(omero.config_text.values()))
        # The new set is listed and selected, ready for the next session.
        qtbot.waitUntil(lambda: widget.set_list.count() == 1, timeout=5000)
        assert widget.set_list.currentItem().text().startswith("wizard_set")
        assert widget.open_button.text() == "Annotate"

    def test_a_bad_field_is_reported_and_nothing_is_created(self, wizard, qtbot):
        widget, _, omero, _ = wizard
        widget.browser.list.item(0).setSelected(True)
        widget.new_button.click()
        widget.new_set.timepoints.listed.setText("3-1")
        widget.new_dialog.create_button.click()
        assert "Timepoints" in widget.new_dialog.error.text()
        assert widget.new_dialog.isVisible()  # to fix the field
        assert not omero.tables

    def test_new_needs_a_connection_and_a_container(self, tmp_path, make_dock):
        _, source, _, home = _make_set(tmp_path, "local")
        widget = make_dock(home, source)[0]
        assert not widget.new_button.isEnabled()
        assert "Connect" in widget.new_button.toolTip()

    def test_plates_show_the_well_filter(self, wizard, qtbot, monkeypatch):
        from omero_annotate_ai.napari_plugin import _widget

        widget, _, _, _ = wizard
        wells = {i: {"CellLine": "HeLa" if i % 2 else "U2OS"} for i in range(4)}
        monkeypatch.setattr(
            _widget, "plate_well_metadata", lambda *a: (wells, {"CellLine"})
        )
        widget.browser.container_type.setCurrentText("plate")
        widget.browser._on_type()
        qtbot.waitUntil(lambda: widget.browser.list.count() == 2, timeout=5000)
        widget.browser.list.item(0).setSelected(True)
        box = widget.new_set.wells
        qtbot.waitUntil(lambda: box.add.isEnabled(), timeout=5000)
        assert not box.isHidden()
        box.add.click()
        condition = box._conditions[0]
        assert condition.key.currentText() == "CellLine (MIHCSME)"
        condition.accepted.item(0).setSelected(True)  # HeLa
        assert "2 of 4 wells kept" in box.summary.text()
        form = widget.new_set.form("plate", [1], "vit_b_lm", 0)
        assert form.well_filters == {"CellLine": ["HeLa"]}


@pytest.mark.docker
class TestDockOnOmero:
    """The dock against the Docker test OMERO: annotate, then review, same set."""

    def test_annotate_then_review_on_omero(
        self, omero_conn, omero_seed, qtbot, tmp_path
    ):
        from napari.components import ViewerModel

        from omero_annotate_ai import TrainingSet, create_default_config
        from omero_annotate_ai.napari_plugin._widget import OMEROAnnotateDock

        config = create_default_config()
        config.name = f"{omero_seed.tag}_napari"
        config.omero.container_type = "dataset"
        config.omero.container_id = omero_seed.dataset_id
        config.training.train_n, config.training.validate_n = 2, 0
        config.training.test_n = 0
        config.split.seed = 7
        home = tmp_path / "home"
        ts = TrainingSet.create(config, omero_conn, home=home)

        controller = FakeController()
        widget = OMEROAnnotateDock(
            ViewerModel(),
            home=home,
            controller=controller,  # type: ignore[arg-type]
            embedder=InstantEmbedder(),  # type: ignore[arg-type]
        )
        widget._conn = omero_conn
        qtbot.addWidget(widget)
        qtbot.waitUntil(lambda: widget.open_button.isEnabled(), timeout=20000)

        def session(review: bool, draw) -> None:
            qtbot.waitUntil(lambda: widget.open_button.isEnabled(), timeout=60000)
            widget.review.setChecked(review)
            widget.open_button.click()
            for _ in range(2):
                qtbot.waitUntil(lambda: widget._ready, timeout=60000)
                controller.mask = draw(controller)
                widget.accept_button.click()
            qtbot.waitUntil(lambda: not widget._ready, timeout=60000)
            widget.note.setText("review pass" if review else "first pass")
            widget.finish_button.click()
            qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=60000)

        def first(c):
            mask = np.zeros(c.shown[-1].shape, np.uint32)
            mask[4:12, 4:12] = 1
            return mask

        def corrected(c):
            mask = c.initial[-1].astype(np.uint32)  # the saved mask came back
            mask[20:28, 20:28] = 2
            return mask

        session(False, first)
        annotated = TrainingSet.open(ts.table_id, omero_conn, home=home)
        rows = {r.annotation_id: r for r in annotated.units()}
        assert all(r.processed and r.label_id and r.roi_id for r in rows.values())

        session(True, corrected)
        reviewed = TrainingSet.open(ts.table_id, omero_conn, home=home)
        for row in reviewed.units():
            old = rows[row.annotation_id]
            assert row.label_id != old.label_id and row.roi_id != old.roi_id
            image = omero_conn.getObject("Image", row.image_id)
            assert old.label_id not in [a.getId() for a in image.listAnnotations()]
            earlier = reviewed.history.mask(row.annotation_id, old.mask_digest)
            assert earlier is not None and earlier.max() == 1  # it hangs on the set
            assert omero_conn.getObject("Roi", old.roi_id) is None
        kinds = [(s.kind, s.n_annotated, s.note) for s in reviewed.config.sessions]
        assert kinds == [("annotate", 2, "first pass"), ("review", 2, "review pass")]
        assert all(not r.claimed_by for r in reviewed.units())

    def test_wizard_creates_and_annotates_a_set_on_omero(
        self, omero_conn, omero_seed, qtbot, tmp_path
    ):
        """Browse the real server, pick the dataset, create a set from the form,
        annotate it and find it listed afterwards."""
        from napari.components import ViewerModel
        from qtpy.QtCore import Qt

        from omero_annotate_ai import TrainingSet
        from omero_annotate_ai.napari_plugin._widget import OMEROAnnotateDock

        controller = FakeController()
        widget = OMEROAnnotateDock(
            ViewerModel(),
            home=tmp_path / "home",
            controller=controller,  # type: ignore[arg-type]
            embedder=InstantEmbedder(),  # type: ignore[arg-type]
        )
        qtbot.addWidget(widget)
        widget._conn = omero_conn
        widget.browser.set_connection(omero_conn)
        qtbot.waitUntil(lambda: widget.browser.list.count() > 0, timeout=30000)
        widget.browser.owner.setCurrentIndex(1)  # all members
        widget.browser._load()
        widget.browser.search.setText(str(omero_seed.dataset_id))
        listed = widget.browser.list

        def seeded():  # the search also matches names containing the digits
            for i in range(listed.count()):
                if (
                    listed.item(i).data(Qt.ItemDataRole.UserRole)
                    == omero_seed.dataset_id
                ):
                    return listed.item(i)
            return None

        qtbot.waitUntil(lambda: seeded() is not None, timeout=30000)
        seeded().setSelected(True)
        channels = widget.new_set.channels
        qtbot.waitUntil(lambda: channels.label.count() > 1, timeout=30000)
        widget.new_button.click()
        widget.new_set.name.setText(f"{omero_seed.tag}_wizard")
        widget.new_set.counts["training"].setValue(2)
        widget.new_set.counts["validation"].setValue(0)
        channels._widgets[1][2].setChecked(True)  # second channel as context
        widget.new_dialog.create_button.click()
        for _ in range(2):
            qtbot.waitUntil(lambda: widget._ready, timeout=60000)
            assert set(controller.contexts[-1][1]) == {channels.rows[1].name}
            assert controller.colormaps[-1] == "gray"
            controller.mask = np.zeros(controller.shown[-1].shape, np.uint32)
            controller.mask[2:6, 2:6] = 1
            widget.accept_button.click()
        qtbot.waitUntil(lambda: not widget._ready, timeout=60000)
        widget.finish_button.click()
        qtbot.waitUntil(lambda: widget._pages.currentIndex() == 0, timeout=60000)
        name = f"{omero_seed.tag}_wizard"

        def new_set_selected() -> bool:  # the list refreshes in the background
            item = widget.set_list.currentItem()
            return item is not None and name in item.text()

        qtbot.waitUntil(new_set_selected, timeout=30000)

        ref = widget._last_ref
        ts = TrainingSet.open(ref, omero_conn, home=tmp_path / "home")
        rows = ts.units()
        assert len(rows) == 2 and all(r.processed and r.label_id for r in rows)
        assert ts.config.display.context_channels == [1]


def _synthetic_image(seed: int, shape: tuple[int, int] = (256, 256)) -> np.ndarray:
    """A uint16 image with a few bright round 'nuclei' on a noisy background."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[: shape[0], : shape[1]]
    image = rng.normal(200, 20, shape)
    for _ in range(8):
        cy, cx = rng.integers(20, shape[0] - 20), rng.integers(20, shape[1] - 20)
        image[(yy - cy) ** 2 + (xx - cx) ** 2 < rng.integers(8, 18) ** 2] += 1500
    return np.clip(image, 0, 65535).astype(np.uint16)


class TestMicroSamContract:
    """The micro-SAM internals the controller drives. If this fails after a micro-SAM
    upgrade, update napari_plugin/_controller.py and the version pin of the `napari`
    extra together."""

    def test_private_api_still_exists(self):
        from micro_sam import util
        from micro_sam.sam_annotator._annotator import _AnnotatorBase
        from micro_sam.sam_annotator._state import AnnotatorState
        from micro_sam.sam_annotator.annotator import Annotator
        from micro_sam.v1.instance_segmentation import get_decoder

        params = inspect.signature(AnnotatorState.initialize_predictor).parameters
        for name in (
            "image_data",
            "model_type",
            "ndim",
            "save_path",
            "predictor",
            "decoder",
            "prefer_decoder",
            "use_cli",
        ):
            assert name in params, f"AnnotatorState.initialize_predictor lost '{name}'"
        for name in ("image_shape", "image_scale", "decoder", "annotator"):
            assert hasattr(AnnotatorState(), name), f"AnnotatorState lost '{name}'"
        init = inspect.signature(Annotator.__init__).parameters
        assert "ndim" in init and "reset_state" in init
        assert (
            "segmentation_result"
            in inspect.signature(_AnnotatorBase._update_image).parameters
        )
        loader = inspect.signature(util._get_sam_model).parameters
        assert list(loader)[:2] == ["model_type", "ndim"]
        assert callable(util.get_embedding_function("hvit_t_cells"))
        assert callable(util.get_embedding_function("vit_b_lm"))
        assert "decoder_state" in inspect.signature(get_decoder).parameters

    def test_other_micro_sam_versions_are_refused(self, monkeypatch):
        import micro_sam

        from omero_annotate_ai.napari_plugin._controller import (
            check_micro_sam_version,
        )

        check_micro_sam_version()  # the installed one is supported
        monkeypatch.setattr(micro_sam, "__version__", "1.8.2")
        with pytest.raises(RuntimeError, match="needs micro-SAM 2.0"):
            check_micro_sam_version()

    def test_layer_names_already_in_the_viewer_are_a_conflict(self):
        from napari.components import ViewerModel

        from omero_annotate_ai.napari_plugin._controller import (
            LayerConflict,
            MicroSamController,
        )

        viewer = ViewerModel()
        viewer.add_labels(np.zeros((8, 8), np.uint32), name="committed_objects")
        with pytest.raises(LayerConflict):
            MicroSamController(viewer).check_layers()

    @pytest.mark.slow
    def test_controller_shows_an_image_and_reads_the_mask(
        self, make_napari_viewer, qtbot, tmp_path
    ):
        _require_real_micro_sam()
        from micro_sam import util

        from omero_annotate_ai.napari_plugin._controller import (
            MASK_LAYER,
            MicroSamController,
        )
        from omero_annotate_ai.napari_plugin._workers import Embedder, Worker

        viewer = make_napari_viewer()
        images = [_synthetic_image(1), _synthetic_image(2)]
        results: list[Embedding] = []
        embedder = Embedder(Worker("test-compute"))
        for i, image in enumerate(images):
            path = tmp_path / f"embedding_{i:05}.zarr"
            embedder.compute(image, path, "vit_b_lm", results.append, pytest.fail)
        qtbot.waitUntil(lambda: len(results) == 2, timeout=600_000)

        # A saved embedding is loaded, never computed again.
        predictor = results[0].predictor

        def no_recompute():
            raise AssertionError("embedding computed again")

        reset, predictor.reset_image = predictor.reset_image, no_recompute
        util.get_embedding_function("vit_b_lm")(
            predictor=predictor,
            input_=images[0],
            save_path=str(results[0].path),
            ndim=2,
            verbose=False,
        )
        predictor.reset_image = reset

        viewer.add_image(images[1], name="mine")  # the user's own layer
        controller = MicroSamController(viewer)
        controller.show(images[0], results[0], "vit_b_lm")
        assert MASK_LAYER in viewer.layers and "image" in viewer.layers
        viewer.add_image(images[0], name="added mid-session")
        viewer.layers[MASK_LAYER].data[5:9, 5:9] = 3
        assert controller.current_mask().max() == 3
        # While the next embedding computes: the next image, dimmed; no old objects.
        viewer.layers["image"].opacity = 0.8  # the user's choice survives holds
        controller.hold(images[1])
        np.testing.assert_array_equal(viewer.layers["image"].data, images[1])
        assert viewer.layers["image"].opacity < 1
        assert not viewer.layers[MASK_LAYER].visible
        assert viewer.layers["mine"].visible  # the user's layers stay as they are
        controller.show(images[1], results[1], "vit_b_lm")  # fresh empty mask
        assert not controller.current_mask().any()
        assert viewer.layers[MASK_LAYER].visible
        assert viewer.layers["image"].opacity == 0.8
        saved = np.zeros(images[0].shape, np.uint16)
        saved[30:60, 30:60] = 4
        controller.show(images[0], results[0], "vit_b_lm", saved)  # a review
        np.testing.assert_array_equal(controller.current_mask(), saved)
        controller.teardown()
        assert [layer.name for layer in viewer.layers] == ["mine", "added mid-session"]
        controller.show(images[1], results[1], "vit_b_lm")  # a next session starts
        controller.teardown()


@pytest.mark.slow
def test_dock_with_real_micro_sam_annotates_and_reviews(
    make_napari_viewer, qtbot, tmp_path
):
    """The whole plugin with real micro-SAM in a real viewer (no human: the test
    writes the committed objects a user would draw)."""
    _require_real_micro_sam()
    from omero_annotate_ai.napari_plugin._controller import MASK_LAYER
    from omero_annotate_ai.napari_plugin._widget import OMEROAnnotateDock
    from tests.fakes import FakeImageSource

    source = FakeImageSource({i: _synthetic_image(i)[None, None, None] for i in (1, 2)})
    config, _, omero = omero_set(tmp_path, n_images=2)
    config.storage = "local"
    home = tmp_path / "home"
    ts = create_set(config, source, omero, home)
    viewer = make_napari_viewer()
    widget = OMEROAnnotateDock(viewer, home=home, core_options={"image_source": source})
    viewer.window.add_dock_widget(widget)

    def wait(condition, timeout: int) -> None:
        try:
            qtbot.waitUntil(condition, timeout=timeout)
        except qtbot.TimeoutError:
            pytest.fail(f"timed out; dock status: {widget.status.text()!r}")

    wait(lambda: widget.open_button.isEnabled(), 20000)

    def run(review: bool) -> None:
        wait(lambda: widget.open_button.isEnabled(), 60000)  # the list is refreshed
        widget.review.setChecked(review)
        widget.open_button.click()
        for label in (1, 2):
            wait(lambda: widget._ready, 180_000)
            layer = viewer.layers[MASK_LAYER]
            if review:
                assert layer.data.max() == label  # the saved mask is shown
            data = np.zeros(layer.data.shape, layer.data.dtype)
            data[10:40, 10:40] = label
            if review and label == 1:
                data[100:120, 100:120] = 9  # one correction
            layer.data = data
            widget.accept_button.click()
        wait(lambda: not widget._ready, 60000)
        widget.finish_button.click()
        wait(lambda: widget._pages.currentIndex() == 0, 60000)

    run(review=False)
    run(review=True)
    sessions = summarize(ts.bundle_dir).sessions
    assert [(s.kind, s.n_annotated) for s in sessions] == [
        ("annotate", 2),
        ("review", 1),  # the unchanged second image kept its mask
    ]


def test_manifest_is_valid_and_points_at_the_widget():
    from npe2 import PluginManifest

    import omero_annotate_ai.napari_plugin as plugin

    manifest = PluginManifest.from_file(Path(plugin.__file__).with_name("napari.yaml"))
    commands = manifest.contributions.commands or []
    assert len(commands) == 2  # the app's panel, and this plugin
    for command in commands:
        module, _, attr = (command.python_name or "").partition(":")
        widget_cls = getattr(__import__(module, fromlist=[attr]), attr)
        assert "napari_viewer" in inspect.signature(widget_cls.__init__).parameters


def test_teardown_detaches_the_tracker(make_napari_viewer):
    from omero_annotate_ai.napari_plugin._controller import MicroSamController

    class Tracker:
        detached = 0

        def detach(self):
            Tracker.detached += 1

    controller = MicroSamController(make_napari_viewer(), tracker=Tracker())
    assert controller.tracker is not None
    controller.teardown()
    assert Tracker.detached == 1


def test_micro_sam_dock_gets_the_spare_height(make_napari_viewer, qtbot):
    # napari stretches every side dock, so the OMERO dock above micro-SAM took half
    # the column (an empty area) and micro-SAM's widget had to scroll.
    from qtpy.QtWidgets import QLabel

    from omero_annotate_ai.napari_plugin._controller import give_spare_height

    viewer = make_napari_viewer(show=True)
    above = viewer.window.add_dock_widget(QLabel("buttons"), name="top", area="right")
    below = viewer.window.add_dock_widget(QLabel("micro"), name="micro", area="right")
    give_spare_height(viewer, below)  # straight after docking, as the controller does
    qtbot.waitUntil(lambda: below.height() > 3 * above.height(), timeout=2000)


def test_spare_height_after_the_dock_above_got_shorter(make_napari_viewer, qtbot):
    # The OMERO dock's start page is tall; Qt keeps a dock's minimum height at the
    # tallest content it had, so after switching to the short annotate page the dock
    # could not shrink and micro-SAM still got only half the column.
    from qtpy.QtWidgets import QLabel, QVBoxLayout, QWidget

    from omero_annotate_ai.napari_plugin._controller import give_spare_height

    viewer = make_napari_viewer(show=True)
    viewer.window._qt_window.resize(1200, 1000)
    content = QWidget()
    page = QLabel("start page")
    page.setMinimumHeight(450)
    QVBoxLayout(content).addWidget(page)
    above = viewer.window.add_dock_widget(content, name="top", area="right")
    qtbot.wait(100)
    page.setMinimumHeight(20)  # the short annotate page
    below = viewer.window.add_dock_widget(QLabel("micro"), name="micro", area="right")
    give_spare_height(viewer, below)
    qtbot.waitUntil(lambda: below.height() > 3 * above.height(), timeout=2000)


class TestWorker:
    @pytest.mark.parametrize("fails", [False, True])
    def test_an_answer_for_a_deleted_widget_is_dropped(self, qtbot, fails):
        from qtpy.compat import isalive
        from qtpy.QtWidgets import QLabel

        from omero_annotate_ai.napari_plugin._workers import Worker

        class Page(QLabel):
            def show_answer(self, value):
                self.setText(str(value))

        gone, here = Page(), Page()
        qtbot.addWidget(here)
        asked, answered = threading.Event(), []

        def ask():
            asked.wait(5)
            if fails:
                raise ValueError("no answer")
            return "answer"

        worker = Worker("test-io")
        for show in (gone.show_answer, lambda value: gone.setText(str(value))):
            worker.run(ask, show, show)
        worker.run(ask, here.show_answer, here.show_answer)
        worker.run(lambda: None, answered.append, answered.append)
        gone.deleteLater()
        qtbot.waitUntil(lambda: not isalive(gone), timeout=5000)
        with qtbot.capture_exceptions() as errors:
            asked.set()
            qtbot.waitUntil(lambda: bool(answered), timeout=5000)
        assert errors == []
        assert here.text() == ("no answer" if fails else "answer")
        worker.shutdown()
