"""The step API (AnnotationSession) and the write order of one unit (fakes only)."""

import numpy as np
import pandas as pd
import pytest
import tifffile
import yaml

from omero_annotate_ai import provenance
from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.bundle import all_beside, file_digest, mask_path
from omero_annotate_ai.errors import Cancelled, TableWriteError
from omero_annotate_ai.events import (
    BatchReleased,
    RunCancelled,
    SessionFinished,
    SessionStarted,
    UnitCommitted,
    UnitExcluded,
    UploadFailed,
)
from omero_annotate_ai.rows import unchecked
from tests.fakes import annotate, create_set, image_mask, omero_set, reopen


def ready_pipeline(tmp_path, n_images=3, events=None, **kwargs):
    """An OMERO set with its schema and table, ready for a session."""
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    pipeline = create_set(config, source, omero, tmp_path / "home", events, **kwargs)
    return pipeline, omero


def masks_for(batch, positions=None):
    """Draw masks like micro-SAM for the given batch positions (default: all)."""
    batch.mask_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for position, item in enumerate(batch.items):
        if positions is not None and position not in positions:
            continue
        path = batch.mask_dir / f"seg_{position:05}.tif"
        tifffile.imwrite(path, np.full(item.pixels.shape, 1, np.uint16))
        result[item.annotation_id] = path
    return result


@pytest.mark.unit
class TestAnnotationSession:
    def test_partial_commits_save_each_unit_once(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path)
        session = pipeline.start_session()
        batch = session.next_batch()

        first = session.commit(batch, masks_for(batch, {0}))
        assert batch.mask_dir.exists()  # two units still open
        again = session.commit(batch, masks_for(batch, {0, 1, 2}))

        assert first.committed == (batch.items[0].annotation_id,)
        assert len(again.committed) == 2  # unit 0 is not saved twice
        assert len(omero.labels) == 3
        assert not batch.mask_dir.exists()  # removed once every unit is in
        assert session.next_batch() is None

    def test_a_dropped_connection_is_restored_before_remote_work(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path)
        session = pipeline.start_session()
        pipeline.conn.keepAlive.return_value = False  # the network dropped
        pipeline.conn.connect.return_value = True

        batch = session.next_batch()
        session.commit(batch, masks_for(batch))

        assert pipeline.conn._resetOmeroClient.called
        assert len(omero.labels) == 3

    def test_finish_records_the_session_also_when_offline(self, tmp_path):
        pipeline, _ = ready_pipeline(tmp_path)
        session = pipeline.start_session()
        pipeline.conn.keepAlive.return_value = False
        pipeline.conn.connect.return_value = False  # cannot be restored
        pipeline.conn.getLastError.return_value = None

        session.finish("offline", status="interrupted")

        assert pipeline.config.sessions[-1].status == "interrupted"

    def test_release_keeps_units_pending_for_the_next_session(self, tmp_path):
        events = []
        pipeline, _ = ready_pipeline(tmp_path, events=events)
        session = pipeline.start_session()
        batch = session.next_batch()
        session.commit(batch, masks_for(batch, {0}))

        session.release(batch)

        assert not batch.mask_dir.exists()
        released = [e for e in events if isinstance(e, BatchReleased)]
        assert len(released[0].annotation_ids) == 2
        assert session.next_batch() is None  # not handed out twice in one session
        assert sum(not a.processed for a in pipeline.rows) == 2
        assert pipeline.start_session().next_batch() is not None

    def test_batch_size_splits_the_pending_units(self, tmp_path):
        pipeline, _ = ready_pipeline(tmp_path)
        session = pipeline.start_session(batch_size=2)

        sizes = []
        while (batch := session.next_batch()) is not None:
            sizes.append(len(batch.items))
            session.commit(batch, masks_for(batch))

        assert sizes == [2, 1]

    def test_unit_is_saved_locally_before_upload(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path)
        omero.fail = {"label": 1}
        session = pipeline.start_session()
        batch = session.next_batch()
        unit_id = batch.items[0].annotation_id

        session.commit(batch, masks_for(batch, {0}))

        mask = pipeline.bundle_dir / "annotation_output" / f"{unit_id}_mask.tif"
        local = pd.read_csv(pipeline.bundle_dir / "tracking_table.csv")
        row = local.set_index("annotation_id").loc[unit_id]
        assert mask.exists() and row["mask_digest"] == file_digest(mask)
        assert row["input_digest"]  # recorded when the batch was prepared
        if provenance.available():  # the ISCC codes come with the provenance extra
            assert row["mask_iscc"] == provenance.file_code(mask, mask=True)
            assert str(row["input_iscc"]).startswith("ISCC:")

    def test_failed_upload_is_recorded_and_the_session_goes_on(self, tmp_path):
        events = []
        pipeline, omero = ready_pipeline(tmp_path, events=events)
        omero.fail = {"label": 2}
        session = pipeline.start_session()
        batch = session.next_batch()

        report = session.commit(batch, masks_for(batch))

        assert len(report.committed) == 2 and len(report.failed) == 1
        failed = next(a for a in pipeline.rows if a.annotation_id in report.failed)
        assert not failed.processed and "simulated label failure" in failed.error
        assert [type(e) for e in events].count(UploadFailed) == 1
        local = pd.read_csv(pipeline.bundle_dir / "tracking_table.csv")
        assert (
            local["error"].fillna("").str.contains("simulated label failure").sum() == 1
        )
        assert "error" not in omero.tables[pipeline.table_id].columns

    def test_cancel_stops_between_units(self, tmp_path):
        events = []
        asked = {"n": 0}

        def cancel():
            asked["n"] += 1
            return asked["n"] > 1

        pipeline, _ = ready_pipeline(tmp_path, events=events, cancel=cancel)
        session = pipeline.start_session()

        with pytest.raises(Cancelled):
            session.next_batch()
        assert any(isinstance(e, RunCancelled) for e in events)

    def test_config_published_per_commit_or_at_finish(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path)
        session = pipeline.start_session(batch_size=1)
        published = len(omero.configs)  # at creation, and the session's start
        for _ in range(2):
            batch = session.next_batch()
            session.commit(batch, masks_for(batch), publish_config=False)
        assert len(omero.configs) == published

        session.finish("done for today")

        assert omero.configs[published:] == [pipeline.table_id]
        assert pipeline.config.sessions[-1].note == "done for today"
        assert pipeline.config.sessions[-1].status == "finished"

    def test_events_frame_the_session(self, tmp_path):
        events = []
        pipeline, _ = ready_pipeline(tmp_path, events=events)
        session = pipeline.start_session()
        batch = session.next_batch()
        session.commit(batch, masks_for(batch))
        session.finish("nuclei only")

        assert isinstance(events[0], SessionStarted)
        assert events[-1] == SessionFinished(session.session, 3, "nuclei only")
        assert [type(e) for e in events].count(UnitCommitted) == 3

    def test_read_only_set_keeps_masks_locally(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        pipeline = create_set(config, source, omero, tmp_path / "home")

        annotate(pipeline)

        assert omero.labels == {} and omero.tables == {}
        masks = list((pipeline.bundle_dir / "annotation_output").glob("*_mask.tif"))
        assert len(masks) == 2
        assert all(a.processed and a.mask_digest for a in pipeline.rows)


@pytest.mark.unit
class TestOtherTool:
    def test_records_the_tool_and_hands_out_the_units_asked_for(self, tmp_path):
        ts, omero = ready_pipeline(tmp_path)
        session = ts.start_session(tool="Cellpose 4.2", model="m", batch_size=1)
        wanted = ts.rows[2].annotation_id
        batch = session.next_batch(only=[wanted])
        assert [i.annotation_id for i in batch.items] == [wanted]
        assert session.next_batch(only=[wanted]) is None
        session.commit(batch, masks_for(batch))
        session.finish()
        record = omero.read_config(None, ts.table_id).sessions[-1]
        assert (record.tool, record.model, record.n_annotated) == (
            "Cellpose 4.2",
            "m",
            1,
        )
        assert [
            r.annotation_id for r in unchecked(ts.rows, ts.config, ts.history.checked())
        ] == [wanted]

    def test_reads_no_channels_a_program_does_not_look_at(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        source.arrays = {i: np.repeat(a, 2, axis=1) for i, a in source.arrays.items()}
        config.display.context_channels = [1]
        ts = create_set(config, source, omero, tmp_path / "home")
        (item,) = ts.start_session(batch_size=1).next_batch().items
        assert list(item.context) == ["ch1"]
        (item,) = ts.start_session(batch_size=1, tool="Cellpose").next_batch().items
        assert item.context == {}


@pytest.mark.unit
class TestRevise:
    """Going back to a unit saved earlier in the same session."""

    def _saved(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path, n_images=2)
        session = pipeline.start_session()
        batch = session.next_batch()
        session.commit(batch, masks_for(batch, {0}))
        return pipeline, omero, session, batch, batch.items[0].annotation_id

    def test_a_changed_mask_replaces_the_upload(self, tmp_path):
        pipeline, omero, session, _, unit = self._saved(tmp_path)
        old_label = next(r.label_id for r in pipeline.rows if r.annotation_id == unit)
        saved = session.saved_unit(unit)[1]
        changed = tmp_path / "changed.tif"
        tifffile.imwrite(changed, np.where(saved > 0, 2, 0).astype(np.uint32))

        assert session.revise(unit, changed) == "revised"

        row = next(r for r in pipeline.rows if r.annotation_id == unit)
        assert row.label_id != old_label and old_label not in omero.on_images
        assert session.saved_unit(unit)[1].max() == 2
        table = omero.tables[pipeline.table_id].set_index("annotation_id")
        assert table.loc[unit, "label_id"] == row.label_id
        assert session.annotated == 1  # still one unit annotated

    def test_an_unchanged_mask_keeps_the_upload(self, tmp_path):
        pipeline, omero, session, _, unit = self._saved(tmp_path)
        before = dict(omero.labels)
        same = tmp_path / "same.tif"
        tifffile.imwrite(same, session.saved_unit(unit)[1].astype(np.uint32))

        assert session.revise(unit, same) == "unchanged"
        assert omero.labels.keys() == before.keys()

    def test_a_unit_changed_elsewhere_since_is_not_overwritten(self, tmp_path):
        pipeline, omero, session, _, unit = self._saved(tmp_path)
        table = omero.tables[pipeline.table_id]
        theirs = 999_999
        table.loc[table["annotation_id"] == unit, "label_id"] = theirs
        mask = tmp_path / "mine.tif"
        tifffile.imwrite(mask, np.full((4, 4), 5, np.uint32))

        assert session.revise(unit, mask) == "conflict"
        row = next(r for r in pipeline.rows if r.annotation_id == unit)
        assert row.label_id == theirs  # theirs kept, ours aside as a conflict file
        assert not mask.exists()

    def test_a_mask_from_another_filesystem_is_moved_into_place(
        self, tmp_path, monkeypatch
    ):
        import errno
        import os

        pipeline, _, session, _, unit = self._saved(tmp_path)
        saved = session.saved_unit(unit)[1]
        changed = tmp_path / "changed.tif"
        tifffile.imwrite(changed, np.where(saved > 0, 2, 0).astype(np.uint32))
        for name in ("rename", "replace"):  # a rename cannot cross filesystems
            original = getattr(os, name)

            def no_cross_device(src, dst, *args, _original=original, **kwargs):
                if str(src) == str(changed):
                    raise OSError(errno.EXDEV, "Invalid cross-device link")
                return _original(src, dst, *args, **kwargs)

            monkeypatch.setattr(os, name, no_cross_device)
        assert session.revise(unit, changed) == "revised"
        assert session.saved_unit(unit)[1].max() == 2

    def test_local_set_and_counts(self, tmp_path):
        ts, _, _ = annotated_set(tmp_path, n_images=1, storage="local")
        session = ts.start_session(review=True)
        batch = session.next_batch()
        unit = batch.items[0].annotation_id
        same = batch.mask_dir / "same.tif"
        tifffile.imwrite(same, batch.items[0].initial_mask)
        session.commit(batch, {unit: same})  # reviewed: unchanged
        assert session.annotated == 0
        changed = tmp_path / "changed.tif"
        tifffile.imwrite(changed, np.zeros_like(batch.items[0].initial_mask))

        assert session.revise(unit, changed) == "revised"  # corrected with Prev
        assert session.annotated == 1
        assert not session.saved_unit(unit)[1].any()

    def test_only_units_saved_by_this_session(self, tmp_path):
        _, _, session, batch, _ = self._saved(tmp_path)
        with pytest.raises(ValueError, match="not saved in this session"):
            session.revise(batch.items[1].annotation_id, tmp_path / "x.tif")


@pytest.mark.unit
class TestSaveAgain:
    """``save``, ``flush`` and ``keep``: finishing what a failed attempt left."""

    def start(self, tmp_path):
        ts, omero = ready_pipeline(tmp_path, n_images=2)
        session = ts.start_session(batch_size=1)
        batch = session.next_batch()
        return ts, omero, session, batch, batch.items[0].annotation_id

    def mask(self, tmp_path, value):
        path = tmp_path / f"mask{value}.tif"
        tifffile.imwrite(path, np.full((16, 16), value, np.uint32))
        return path

    def uploaded(self, omero, ts, unit):
        table = omero.tables[ts.table_id].set_index("annotation_id")
        return int(omero.labels[table.loc[unit, "label_id"]].pixels[0, 0])

    def test_what_a_session_kept_is_saved_before_the_next_one(self, tmp_path):
        """OMERO was away when the session ended; the user starts again in the same
        window, without opening the set again."""
        ts, omero, session, batch, unit = self.start(tmp_path)
        omero.fail = {"label": 1}
        assert session.save(batch, unit, self.mask(tmp_path, 7)) == "failed"
        session.keep(unit, self.mask(tmp_path, 7))
        session.finish()
        assert not omero.labels

        (item,) = ts.start_session(batch_size=1).next_batch().items
        assert item.annotation_id != unit
        assert self.uploaded(omero, ts, unit) == 7

    def test_what_still_waits_is_not_overwritten(self, tmp_path):
        """Nor could it be uploaded before the next session, and the image is drawn
        again: both are kept."""
        ts, omero, session, batch, unit = self.start(tmp_path)
        session.keep(unit, self.mask(tmp_path, 7))
        session.finish()
        omero.fail = {"label": 1}
        session = ts.start_session(batch_size=1)
        assert (
            session.save(session.next_batch(), unit, self.mask(tmp_path, 8))
            == "revised"
        )
        session.finish()
        ts.reconcile()
        assert self.uploaded(omero, ts, unit) == 8
        (kept,) = ts.history.unsaved(unit)
        assert (ts.history.mask(unit, kept.mask) == 7).all()

    def test_not_while_another_session_of_this_program_goes_on(self, tmp_path):
        ts, omero, session, batch, unit = self.start(tmp_path)
        other = ts.start_session(batch_size=1)
        session.keep(unit, self.mask(tmp_path, 7))
        session.finish()
        ts.start_session(batch_size=1).finish()
        assert not omero.labels
        other.finish()
        ts.start_session(batch_size=1)
        assert self.uploaded(omero, ts, unit) == 7

    @pytest.mark.parametrize("call", ["label", "label_after", "roi", "roi_after"])
    @pytest.mark.parametrize("second", [1, 2])
    def test_after_a_failed_commit(self, tmp_path, call, second):
        ts, omero, session, batch, unit = self.start(tmp_path)
        omero.fail = {call: omero.calls.get(call, 0) + 1}
        assert session.save(batch, unit, self.mask(tmp_path, 1)) == "failed"

        assert session.save(batch, unit, self.mask(tmp_path, second)) == "revised"

        assert self.uploaded(omero, ts, unit) == second
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert session.annotated == 1

    @pytest.mark.parametrize("call", ["label_after", "roi", "roi_after"])
    def test_after_a_failed_revision(self, tmp_path, call):
        ts, omero, session, batch, unit = self.start(tmp_path)
        assert session.save(batch, unit, self.mask(tmp_path, 1)) == "revised"
        omero.fail = {call: omero.calls[call] + 1}
        if call != "label_after":  # nor can its half upload be deleted at once
            omero.fail["delete"] = omero.calls.get("delete", 0) + 1
        assert session.save(batch, unit, self.mask(tmp_path, 2)) == "failed"

        assert session.save(batch, unit, self.mask(tmp_path, 3)) == "revised"

        assert self.uploaded(omero, ts, unit) == 3
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}

    @pytest.mark.parametrize("second", [1, 2])
    def test_after_a_failed_table_write(self, tmp_path, second):
        ts, omero, session, batch, unit = self.start(tmp_path)
        omero.fail = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(TableWriteError):
            session.save(batch, unit, self.mask(tmp_path, 1))

        session.save(batch, unit, self.mask(tmp_path, second))

        assert self.uploaded(omero, ts, unit) == second
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}

    def test_after_table_writes_whose_reply_was_lost(self, tmp_path, monkeypatch):
        """The table then names this session's upload, not another computer's."""
        ts, omero, session, batch, unit = self.start(tmp_path)
        write, lost = omero.write_rows, [True, False, True, False]

        def write_rows(*args, **kwargs):
            result = write(*args, **kwargs)
            if lost.pop(0):
                raise ConnectionError("no reply")
            return result

        monkeypatch.setattr(omero, "write_rows", write_rows)
        for value in (1, 3):  # each time: the write is lost, a newer mask follows
            with pytest.raises(TableWriteError):
                session.save(batch, unit, self.mask(tmp_path, value))
            newer = self.mask(tmp_path, value + 1)
            assert session.save(batch, unit, newer) == "revised"
            assert self.uploaded(omero, ts, unit) == value + 1
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}

    def test_a_copy_that_could_not_be_moved_away_never_becomes_the_saved_one(
        self, tmp_path
    ):
        ts, omero, session, batch, unit = self.start(tmp_path)
        session.save(batch, unit, self.mask(tmp_path, 1))
        omero.fail = {"retire": omero.calls.get("retire", 0) + 1}
        session.save(batch, unit, self.mask(tmp_path, 2))
        omero.fail = {"roi_after": omero.calls["roi_after"] + 1}
        assert session.save(batch, unit, self.mask(tmp_path, 3)) == "failed"
        assert self.uploaded(omero, ts, unit) == 2

        assert session.save(batch, unit, self.mask(tmp_path, 4)) == "revised"

        assert self.uploaded(omero, ts, unit) == 4
        # Trying again took the first one away, and with it what the third attempt left.
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}

    @pytest.mark.parametrize("call", ["label", "label_after", "roi", "roi_after"])
    def test_a_unit_excluded_here_then_drawn_in_two_attempts(self, tmp_path, call):
        """The next batch reads the table in between, which still says excluded."""
        ts, omero, session, batch, unit = self.start(tmp_path)
        session.exclude(batch, [unit])
        omero.fail = {call: omero.calls.get(call, 0) + 1}
        assert session.save(batch, unit, self.mask(tmp_path, 1)) == "failed"
        session.next_batch()

        assert session.save(batch, unit, self.mask(tmp_path, 2)) == "revised"

        assert self.uploaded(omero, ts, unit) == 2
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}

    def test_the_next_commit_writes_rows_an_earlier_one_could_not(self, tmp_path):
        ts, omero, session, batch, first = self.start(tmp_path)
        omero.fail = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(TableWriteError):
            session.commit(batch, masks_for(batch))
        second = session.next_batch()
        session.commit(second, masks_for(second))
        table = omero.tables[ts.table_id]
        assert table["processed"].all() and not table["claimed_by"].any()

    def test_flush_leaves_a_unit_saved_elsewhere_since(self, tmp_path):
        ts, omero, session, batch, unit = self.start(tmp_path)
        omero.fail = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(TableWriteError):
            session.save(batch, unit, self.mask(tmp_path, 1))
        table = omero.tables[ts.table_id]
        at = table.index[table["annotation_id"] == unit][0]
        table.loc[at, ["processed", "label_id", "session"]] = [True, 999, 7]

        session.flush()

        assert table.loc[at, "label_id"] == 999
        (kept,) = all_beside(ts.bundle_dir, "conflicts")[unit]
        assert (tifffile.imread(kept) == 1).all()

    def test_a_correction_while_the_table_file_is_locked(self, tmp_path, monkeypatch):
        """Another program has tracking_table.csv open for a moment (Excel)."""
        ts, omero, session, batch, unit = self.start(tmp_path)
        session.save(batch, unit, self.mask(tmp_path, 1))
        real, locked = ts.save_local_table, [True]

        def save():
            if locked:
                locked.pop()
                raise PermissionError("used by another process")
            real()

        monkeypatch.setattr(ts, "save_local_table", save)
        assert session.save(batch, unit, self.mask(tmp_path, 2)) == "failed"
        assert session.save(batch, unit, self.mask(tmp_path, 2)) == "revised"
        assert self.uploaded(omero, ts, unit) == 2

    def test_saved_elsewhere_while_ours_was_uploading(self, tmp_path):
        ts, omero, session, batch, unit = self.start(tmp_path)
        real, table = omero.upload_label, omero.tables[ts.table_id]

        def upload(*args, **fields):
            at = table.index[table["annotation_id"] == unit][0]
            table.loc[at, ["processed", "label_id", "session"]] = [True, 999, 7]
            return real(*args, **fields)

        omero.upload_label = upload
        assert session.save(batch, unit, self.mask(tmp_path, 1)) == "conflict"

        at = table.index[table["annotation_id"] == unit][0]
        assert table.loc[at, "label_id"] == 999
        assert omero.uploads_per_tag() == {}  # ours is not left beside theirs
        (kept,) = all_beside(ts.bundle_dir, "conflicts")[unit]
        assert (tifffile.imread(kept) == 1).all()
        assert session.annotated == 0

    def test_the_last_table_row_is_written_at_the_end(self, tmp_path):
        ts, omero, session, batch, unit = self.start(tmp_path)
        omero.fail = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(TableWriteError):
            session.save(batch, unit, self.mask(tmp_path, 1))
        session.finish()
        assert self.uploaded(omero, ts, unit) == 1

    def test_kept_masks_are_uploaded_when_the_set_is_opened(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        ts = create_set(config, source, omero, tmp_path / "home")
        session = ts.start_session()
        batch = session.next_batch()
        one, two = (i.annotation_id for i in batch.items)
        session.save(batch, one, self.mask(tmp_path, 1))
        correction = session.keep(one, self.mask(tmp_path, 2))
        session.keep(two, self.mask(tmp_path, 3), segmented_with="cellpose")
        session.finish()

        again = reopen(ts, source, omero)

        assert self.uploaded(omero, ts, one) == 2
        assert not correction.exists()
        assert self.uploaded(omero, ts, two) == 3
        row = next(r for r in again.rows if r.annotation_id == two)
        assert (row.session, row.segmented_with) == (session.session, "cellpose")

    def test_an_image_that_cannot_be_read_comes_last(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=3)
        ts = create_set(config, source, omero, tmp_path / "home")
        session = ts.start_session(batch_size=1)
        lost = ts.rows[0]
        pixels = source.arrays.pop(lost.image_id)
        with pytest.raises(LookupError) as error:
            session.next_batch()
        assert lost.image_name in error.value.__notes__[0]
        source.arrays[lost.image_id] = pixels
        order = [session.next_batch().items[0].annotation_id for _ in range(3)]
        assert order[-1] == lost.annotation_id


def local_rows(ts):
    """The set's tracking_table.csv, by annotation ID."""
    return pd.read_csv(ts.bundle_dir / "tracking_table.csv").set_index("annotation_id")


PROPOSAL = "stardist:2D_versatile_fluo prob_thresh=0.5"


@pytest.mark.unit
class TestSegmentedWith:
    def test_commit_records_segmented_with(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path)
        session = pipeline.start_session()
        batch = session.next_batch()
        first = batch.items[0].annotation_id

        session.commit(batch, masks_for(batch), segmented_with={first: PROPOSAL})

        by_id = {r.annotation_id: r for r in pipeline.rows}
        assert by_id[first].segmented_with == PROPOSAL
        assert by_id[batch.items[1].annotation_id].segmented_with is None
        assert local_rows(pipeline).loc[first, "segmented_with"] == PROPOSAL
        table = omero.tables[pipeline.table_id].set_index("annotation_id")
        assert table.loc[first, "segmented_with"] == PROPOSAL

    def test_commit_without_proposal_keeps_earlier_value(self, tmp_path):
        ts, _, _ = annotated_set(tmp_path, n_images=1)
        (row,) = ts.rows
        row.segmented_with = PROPOSAL
        session = ts.start_session(review=True)
        batch = session.next_batch()
        result = {}
        batch.mask_dir.mkdir(parents=True, exist_ok=True)
        for position, item in enumerate(batch.items):
            path = batch.mask_dir / f"seg_{position:05}.tif"
            tifffile.imwrite(path, edited(item.pixels, item.initial_mask))
            result[item.annotation_id] = path
        session.commit(batch, result)
        assert ts.rows[0].segmented_with == PROPOSAL

    def _review(self, ts, change, segmented_with):
        session = ts.start_session(review=True)
        batch = session.next_batch()
        batch.mask_dir.mkdir(parents=True, exist_ok=True)
        result = {}
        for position, item in enumerate(batch.items):
            path = batch.mask_dir / f"seg_{position:05}.tif"
            mask = (
                edited(item.pixels, item.initial_mask) if change else item.initial_mask
            )
            tifffile.imwrite(path, mask)
            result[item.annotation_id] = path
        ids = {item.annotation_id: segmented_with for item in batch.items}
        return session.commit(batch, result, segmented_with=ids)

    def test_revise_records_segmented_with(self, tmp_path):
        pipeline, _ = ready_pipeline(tmp_path)
        session = pipeline.start_session()
        batch = session.next_batch()
        first = batch.items[0].annotation_id
        session.commit(batch, masks_for(batch, {0}))
        corrected = tmp_path / "corrected.tif"
        tifffile.imwrite(corrected, np.full(batch.items[0].pixels.shape, 2, np.uint16))

        outcome = session.revise(first, corrected, segmented_with=PROPOSAL)

        assert outcome == "revised"
        row = next(r for r in pipeline.rows if r.annotation_id == first)
        assert row.segmented_with == PROPOSAL

    def test_unchanged_review_keeps_segmented_with(self, tmp_path):
        ts, _, _ = annotated_set(tmp_path, n_images=1)
        report = self._review(ts, change=False, segmented_with=PROPOSAL)
        assert report.unchanged and not report.committed
        assert ts.rows[0].segmented_with is None

    def test_revised_review_records_segmented_with(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path, n_images=1)
        report = self._review(ts, change=True, segmented_with=PROPOSAL)
        assert report.committed
        assert ts.rows[0].segmented_with == PROPOSAL
        table = omero.tables[ts.table_id].set_index("annotation_id")
        assert table.loc[ts.rows[0].annotation_id, "segmented_with"] == PROPOSAL


@pytest.mark.unit
class TestExclude:
    def test_excluded_unit_is_done_without_uploads(self, tmp_path):
        events = []
        pipeline, omero = ready_pipeline(tmp_path, events=events)
        session = pipeline.start_session()
        batch = session.next_batch()
        bad = batch.items[0].annotation_id

        assert session.exclude(batch, [bad], publish_config=False) == (bad,)

        table = omero.tables[pipeline.table_id].set_index("annotation_id")
        for rows in (table, local_rows(pipeline)):
            row = rows.loc[bad]
            assert row["processed"] and row["annotation_type"] == "excluded"
            assert (row["label_id"], row["roi_id"]) == (0, 0)
            assert row["session"] == session.session
            assert pd.isna(row["claimed_by"]) or row["claimed_by"] == ""
        others = table.drop(index=bad)
        assert (others["claimed_by"] == session.token).all()  # still held
        assert UnitExcluded(bad) in events
        assert pipeline.upload_tag(bad) not in omero.uploads_per_tag()

        assert session.exclude(batch, [bad]) == ()  # idempotent
        session.commit(batch, masks_for(batch, {1, 2}))
        assert session.next_batch() is None
        session.finish()
        assert pipeline.config.sessions[-1].n_annotated == 2  # excluded not counted
        assert pipeline.start_session().next_batch() is None

    def test_config_keeps_the_schema_older_versions_read(self, tmp_path):
        # 0.5.0-0.5.2 refuse unknown keys (extra="forbid"): nothing new may appear.
        released = {
            "id", "kind", "started", "ended", "status", "user", "host",
            "software_version", "model", "batch_size", "n_annotated", "note",
        }  # fmt: skip
        pipeline, omero = ready_pipeline(tmp_path, n_images=2)
        session = pipeline.start_session()
        batch = session.next_batch()
        session.exclude(batch, [batch.items[0].annotation_id])
        session.finish("one bad image")

        published = yaml.safe_load(omero.config_text[pipeline.table_id])
        for record in published["sessions"]:
            assert set(record) <= released

    @pytest.mark.parametrize("delete_fails", [False, True])
    def test_upload_of_an_earlier_failed_commit_is_deleted(
        self, tmp_path, delete_fails
    ):
        events = []
        pipeline, omero = ready_pipeline(tmp_path, n_images=1, events=events)
        omero.fail = {"roi": omero.calls.get("roi", 0) + 1}  # label posts, ROI fails
        first = pipeline.start_session()
        first.commit(batch := first.next_batch(), masks_for(batch))
        first.finish()
        (row,) = pipeline.rows
        assert row.label_id is not None and not row.processed
        assert mask_path(pipeline.bundle_dir, row.annotation_id).exists()
        if delete_fails:
            omero.fail = {"delete": omero.calls.get("delete", 0) + 1}
        session = pipeline.start_session()
        batch = session.next_batch()

        assert session.exclude(batch, [row.annotation_id]) == (row.annotation_id,)

        assert row.excluded and row.label_id is None
        assert not mask_path(pipeline.bundle_dir, row.annotation_id).exists()
        reported = [e for e in events if getattr(e, "action", "") == "duplicate"]
        if delete_fails:
            assert len(omero.labels) == 1 and len(reported) == 1
        else:
            assert omero.uploads_per_tag() == {} and not reported

    def test_unit_saved_elsewhere_meanwhile_is_taken_over(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path, n_images=2)
        session = pipeline.start_session()
        batch = session.next_batch()
        unit = batch.items[0].annotation_id
        table = omero.tables[pipeline.table_id]
        at = table.index[table["annotation_id"] == unit][0]
        table.loc[at, ["processed", "label_id", "session"]] = [True, 999, 77]

        assert session.exclude(batch, [unit]) == ()

        row = next(r for r in pipeline.rows if r.annotation_id == unit)
        assert (row.excluded, row.label_id, row.session) == (False, 999, 77)
        assert omero.tables[pipeline.table_id].loc[at, "annotation_type"] != "excluded"

    def test_local_set(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        session = ts.start_session()
        batch = session.next_batch()
        bad = batch.items[1].annotation_id

        session.exclude(batch, [bad, "not-in-batch"])

        row = local_rows(ts).loc[bad]
        assert row["processed"] and row["annotation_type"] == "excluded"
        assert not mask_path(ts.bundle_dir, bad).exists()
        session.release(batch)
        assert [r.annotation_id for r in ts.rows if not r.processed] == [
            batch.items[0].annotation_id
        ]
        assert ts.start_session().next_batch().items[0].annotation_id != bad

    def test_commit_after_exclude_once_the_batch_is_closed(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path, n_images=2)
        session = pipeline.start_session()
        batch = session.next_batch()
        first, last = (i.annotation_id for i in batch.items)
        session.commit(batch, masks_for(batch, {1}))
        session.exclude(batch, [first])
        assert not batch.mask_dir.exists()  # nothing waits: the batch is closed

        redo = pipeline.bundle_dir / "redo.tif"
        tifffile.imwrite(redo, np.ones(batch.items[0].pixels.shape, np.uint16))
        report = session.commit(batch, {first: redo})

        assert report.committed == (first,)
        assert not redo.exists() and mask_path(pipeline.bundle_dir, first).exists()
        assert {pipeline.upload_tag(first), pipeline.upload_tag(last)} == set(
            omero.uploads_per_tag()
        )

    def test_commit_after_exclude_makes_a_normal_annotation(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path, n_images=1)
        session = pipeline.start_session()
        batch = session.next_batch()
        unit = batch.items[0].annotation_id
        session.exclude(batch, [unit])

        report = session.commit(batch, masks_for(batch))

        assert report.committed == (unit,)
        (row,) = pipeline.rows
        assert not row.excluded and row.annotation_type == "segmentation_mask"
        assert omero.uploads_per_tag() == {pipeline.upload_tag(unit): (1, 1)}
        table = omero.tables[pipeline.table_id].set_index("annotation_id")
        assert table.loc[unit, "label_id"] == row.label_id
        assert table.loc[unit, "annotation_type"] == "segmentation_mask"
        session.finish()
        assert pipeline.config.sessions[-1].n_annotated == 1

    def test_failed_table_write_keeps_the_exclusion_locally(self, tmp_path):
        pipeline, omero = ready_pipeline(tmp_path, n_images=2)
        session = pipeline.start_session()
        batch = session.next_batch()
        bad = batch.items[0].annotation_id
        omero.fail = {"table": omero.calls.get("table", 0) + 1}

        with pytest.raises(TableWriteError):
            session.exclude(batch, [bad])

        assert local_rows(pipeline).loc[bad, "annotation_type"] == "excluded"

    def test_review_does_not_offer_excluded_units(self, tmp_path):
        pipeline, _ = ready_pipeline(tmp_path)
        session = pipeline.start_session()
        batch = session.next_batch()
        bad = batch.items[0].annotation_id
        session.exclude(batch, [bad])
        session.commit(batch, masks_for(batch, {1, 2}))
        session.finish()

        review = pipeline.start_session(review=True)
        offered = review.next_batch()

        assert bad not in [i.annotation_id for i in offered.items]
        assert len(offered.items) == 2
        with pytest.raises(ValueError, match="review"):
            review.exclude(offered, [offered.items[0].annotation_id])


def edited(pixels, mask):
    """A reviewer's correction: one pixel less of the object."""
    out = np.array(mask, copy=True)
    out[..., 0, 0] = 0
    return out


def annotated_set(tmp_path, n_images=2, storage="omero"):
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    config.storage = storage
    ts = create_set(config, source, omero, tmp_path / "home")
    annotate(ts)
    return ts, source, omero


def masks_of(batch):
    """The saved masks of a review batch, as they are."""
    result = {}
    for item in batch.items:
        path = batch.mask_dir / f"{item.annotation_id}.tif"
        tifffile.imwrite(path, item.initial_mask)
        result[item.annotation_id] = path
    return result


@pytest.mark.unit
class TestReview:
    def test_annotated_units_come_with_their_saved_masks(self, tmp_path):
        ts, _, _ = annotated_set(tmp_path)
        session = ts.start_session(review=True)
        batch = session.next_batch()

        assert len(batch.items) == 2
        for item in batch.items:
            saved = tifffile.imread(mask_path(ts.bundle_dir, item.annotation_id))
            assert np.array_equal(item.initial_mask, saved)

    def test_unchanged_masks_change_nothing(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path)
        before = dict(omero.labels)

        revised = ts.review(ScriptedAnnotator(image_mask), note="all fine")

        assert revised == 0
        assert omero.labels.keys() == before.keys()
        record = ts.config.sessions[-1]
        assert (record.kind, record.n_annotated, record.note) == (
            "review",
            0,
            "all fine",
        )
        assert (omero.tables[ts.table_id]["claimed_by"] == "").all()

    def test_looking_at_outlines_is_recorded_for_everybody(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path)
        first, second = ts.rows
        ts.review(ScriptedAnnotator(image_mask), ids=[first.annotation_id])
        ts.review(
            ScriptedAnnotator(image_mask, review_fn=edited), ids=[second.annotation_id]
        )
        assert omero.checked(ts.table_id) == {first.annotation_id}

    def test_what_was_checked_outlives_a_config_that_got_lost(self, tmp_path):
        """Another computer read the config before this one and wrote after it."""
        ts, _, omero = annotated_set(tmp_path)
        without = omero.config_text[ts.table_id]
        session = ts.start_session(review=True)
        batch = session.next_batch()
        session.commit(batch, masks_of(batch))

        replace = omero.replace_config

        def overwritten(conn, table_id, *args):
            replace(conn, table_id, *args)
            omero.config_text[table_id] = without
            omero.replace_config = replace

        omero.replace_config = overwritten
        session.finish()
        assert len(omero.checked(ts.table_id)) == 2

    def test_same_labels_in_a_wider_type_are_unchanged(self, tmp_path):
        # micro-SAM writes masks as uint32; the saved ones here are uint16.
        ts, _, omero = annotated_set(tmp_path)
        before = dict(omero.labels)

        def widened(pixels, initial):
            return np.asarray(initial).astype(np.uint32)

        revised = ts.review(ScriptedAnnotator(image_mask, review_fn=widened))

        assert revised == 0
        assert omero.labels.keys() == before.keys()

    def test_changed_mask_replaces_label_and_roi(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path)
        old = {r.annotation_id: (r.label_id, r.roi_id) for r in ts.rows}

        revised = ts.review(ScriptedAnnotator(image_mask, review_fn=edited))

        assert revised == 2
        assert all(n == (1, 1) for n in omero.uploads_per_tag().values())
        table = omero.tables[ts.table_id].set_index("annotation_id")
        for row in ts.rows:
            assert (row.label_id, row.roi_id) != old[row.annotation_id]
            assert old[row.annotation_id][0] not in omero.on_images
            mask = mask_path(ts.bundle_dir, row.annotation_id)
            assert tifffile.imread(mask)[0, 0] == 0
            assert table.loc[row.annotation_id, "mask_digest"] == file_digest(mask)
            assert table.loc[row.annotation_id, "label_id"] == row.label_id
            assert omero.labels[row.label_id].pixels[0, 0] == 0

    def test_failed_review_upload_leaves_the_unit_as_it_was(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path, n_images=1)
        (row,) = ts.rows
        before = (row.label_id, row.roi_id, row.mask_digest)
        mask = mask_path(ts.bundle_dir, row.annotation_id)
        saved = tifffile.imread(mask)
        omero.fail = {"roi": omero.calls.get("roi", 0) + 1}  # label posts, ROI fails

        assert ts.review(ScriptedAnnotator(image_mask, review_fn=edited)) == 0

        assert (row.label_id, row.roi_id, row.mask_digest) == before
        assert np.array_equal(tifffile.imread(mask), saved)
        assert omero.uploads_per_tag() == {ts.upload_tag(row.annotation_id): (1, 1)}
        (kept,) = all_beside(ts.bundle_dir, "unsaved")[row.annotation_id]
        assert tifffile.imread(kept)[0, 0] == 0
        assert not list(mask.parent.glob("*.previous.tif"))

    def test_ids_limit_the_review(self, tmp_path):
        ts, _, _ = annotated_set(tmp_path, n_images=3)
        chosen = ts.rows[1].annotation_id

        batch = ts.start_session(review=True, ids=[chosen]).next_batch()

        assert [i.annotation_id for i in batch.items] == [chosen]

    def test_mask_is_downloaded_when_the_folder_lacks_it(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path, n_images=1)
        row = ts.rows[0]
        mask_path(ts.bundle_dir, row.annotation_id).unlink()

        batch = ts.start_session(review=True).next_batch()

        assert np.array_equal(
            batch.items[0].initial_mask, omero.labels[row.label_id].pixels
        )
        assert mask_path(ts.bundle_dir, row.annotation_id).exists()

    def test_failed_upload_keeps_the_old_uploads(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path, n_images=1)
        old = (ts.rows[0].label_id, ts.rows[0].roi_id)
        omero.fail = {"label": omero.calls["label"] + 1}

        revised = ts.review(ScriptedAnnotator(image_mask, review_fn=edited))

        assert revised == 0
        assert old[0] in omero.labels and old[1] in omero.rois
        assert "simulated label failure" in ts.rows[0].error

    def test_local_set_review_replaces_the_mask_only(self, tmp_path):
        ts, _, omero = annotated_set(tmp_path, storage="local")

        revised = ts.review(ScriptedAnnotator(image_mask, review_fn=edited))

        assert revised == 2 and omero.labels == {}
        for row in ts.rows:
            mask = mask_path(ts.bundle_dir, row.annotation_id)
            assert row.mask_digest == file_digest(mask)


@pytest.mark.unit
class TestObjectCount:
    def test_n_objects_is_set_on_commit(self, tmp_path):
        ts, _ = ready_pipeline(tmp_path, n_images=1)
        session = ts.start_session()
        batch = session.next_batch()
        path = batch.mask_dir / "seg_00000.tif"
        batch.mask_dir.mkdir(parents=True, exist_ok=True)
        mask = np.zeros((16, 16), np.uint32)
        mask[:4, :4], mask[8:, 8:], mask[0, 15] = 3, 7, 9
        tifffile.imwrite(path, mask)
        session.commit(batch, {batch.items[0].annotation_id: path})
        assert ts.rows[0].n_objects == 3

    def test_n_objects_follows_a_review(self, tmp_path):
        ts, _, _ = annotated_set(tmp_path, n_images=1)

        def three_then_two(pixels, initial):
            out = np.zeros(np.asarray(initial).shape, np.uint32)
            out[:4, :4], out[8:, 8:] = 1, 2
            return out

        ts.review(ScriptedAnnotator(image_mask, review_fn=three_then_two))
        assert ts.rows[0].n_objects == 2

    def test_excluded_unit_has_no_count(self, tmp_path):
        ts, _ = ready_pipeline(tmp_path, n_images=1)
        session = ts.start_session()
        batch = session.next_batch()
        session.exclude(batch, [batch.items[0].annotation_id])
        assert ts.rows[0].n_objects is None
