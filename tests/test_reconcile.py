"""Resume repairs: the decision table, and a crash at every write step (fakes only)."""

import gc
import shutil
from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest
import tifffile

from omero_annotate_ai import provenance
from omero_annotate_ai import session as session_module
from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.bundle import (
    Accepted,
    all_beside,
    beside,
    file_digest,
    mask_path,
    pixel_digest,
    write_mask,
)
from omero_annotate_ai.errors import TableWriteError
from omero_annotate_ai.events import ReconcileAction
from omero_annotate_ai.history import BY_HAND, in_words
from omero_annotate_ai.reconcile import Record, decide
from omero_annotate_ai.session import NEEDS_REVIEW
from omero_annotate_ai.trainingset import TrainingSet
from tests.fakes import (
    Crash,
    Upload,
    annotate,
    create_set,
    image_mask,
    omero_set,
    reopen,
)
from tests.test_session import annotated_set, edited, masks_for

DONE = Record(processed=True, label_id=5, roi_id=6)
ACCEPTED = Record(processed=True, label_id=None, roi_id=None)
PENDING = Record(processed=False, label_id=None, roi_id=None)
UPLOADED = Record(processed=True, label_id=5, roi_id=None)
EXCLUDED = Record(processed=True, label_id=None, roi_id=None, excluded=True, session=2)
# The same session (2) annotated the unit after excluding it; or another one (1).
ACCEPTED_AFTER = Record(processed=True, label_id=None, roi_id=None, session=2)
UPLOADED_AFTER = Record(processed=True, label_id=5, roi_id=None, session=2)
UPLOADED_BEFORE = Record(processed=True, label_id=5, roi_id=None, session=1)


def drawn_by(ts, row) -> str:
    """The person of the session that drew a row."""
    return next(s.user for s in ts.config.sessions if s.id == row.session)


@pytest.mark.unit
class TestDecide:
    @pytest.mark.parametrize(
        ("remote", "local", "mask", "local_known", "step"),
        [
            (DONE, DONE, True, True, "mirror"),
            (DONE, None, False, False, "mirror"),
            (PENDING, UPLOADED, True, True, "verify"),
            (PENDING, ACCEPTED, True, True, "find_tagged"),
            (PENDING, PENDING, True, True, "find_tagged"),  # crash before accept
            (PENDING, None, False, False, "find_tagged"),  # local copy lost
            (PENDING, ACCEPTED, False, True, "reset"),
            (PENDING, PENDING, False, True, "nothing"),
            (None, PENDING, False, True, "nothing"),
            (EXCLUDED, EXCLUDED, False, True, "excluded"),
            (EXCLUDED, None, False, False, "excluded"),
            (EXCLUDED, EXCLUDED, True, True, "find_tagged"),  # crash before accept
            (EXCLUDED, ACCEPTED_AFTER, True, True, "find_tagged"),
            (EXCLUDED, UPLOADED_AFTER, True, True, "verify"),
            (EXCLUDED, UPLOADED_BEFORE, True, True, "excluded"),
            (PENDING, EXCLUDED, False, True, "exclude"),  # table write failed
            (PENDING, EXCLUDED, True, True, "find_tagged"),  # and then annotated
            (None, EXCLUDED, False, True, "exclude"),
            (DONE, EXCLUDED, False, True, "mirror"),
        ],
    )
    def test_steps(self, remote, local, mask, local_known, step):
        assert decide(remote, local, mask, local_known) == step


def run_first(tmp_path, n_images=3, crash=None, **kwargs):
    """A new set on the fakes; ``crash`` fires during its first annotation."""
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    ts = create_set(config, source, omero, tmp_path / "home", **kwargs)
    if crash:
        omero.crash = crash
    return ts, source, omero


def resume(ts, source, omero, events=None, **kwargs):
    """Open the set again (it is repaired) and annotate what is left."""
    reopened = reopen(ts, source, omero, events=events, **kwargs)
    annotate(reopened)
    return reopened


def assert_consistent(omero, pipeline, table_id, n_units):
    """No duplicate uploads, every unit published, table rows == local CSV rows."""
    assert all(n == (1, 1) for n in omero.uploads_per_tag().values())
    assert len(omero.uploads_per_tag()) == n_units
    table = omero.tables[table_id].set_index("annotation_id").sort_index()
    local = pd.read_csv(pipeline.bundle_dir / "tracking_table.csv").set_index(
        "annotation_id"
    )
    local = local.sort_index()
    assert table["processed"].all()
    for column in ("processed", "label_id", "roi_id", "mask_digest"):
        assert list(table[column]) == list(local[column]), column


@pytest.mark.unit
class TestCrashMatrix:
    """Kill the process after each write step of the second unit, then resume."""

    @pytest.mark.parametrize(
        "crash",
        [
            {"label": 2},  # mask accepted locally, nothing uploaded
            {"label_after": 2},  # label posted, its ID never saved
            {"roi": 2},  # label saved, ROI not posted
            {"roi_after": 2},  # ROI posted, its ID never saved
            {"table": 1},  # every upload done, table never updated
        ],
    )
    def test_resume_repairs_without_duplicates(self, tmp_path, crash):
        first, source, omero = run_first(tmp_path, crash=crash)
        with pytest.raises(Crash):
            annotate(first)
        table_id = first.table_id
        omero.crash = {}

        pipeline = resume(first, source, omero)

        assert_consistent(omero, pipeline, table_id, 3)

    def test_crash_between_mask_move_and_accept(self, tmp_path, monkeypatch):
        first, source, omero = run_first(tmp_path)
        real = session_module.file_digest
        calls = {"n": 0}

        def dying_digest(path):
            calls["n"] += 1
            if calls["n"] == 2:
                raise Crash("after step 1")
            return real(path)

        monkeypatch.setattr(session_module, "file_digest", dying_digest)
        with pytest.raises(Crash):
            annotate(first)
        monkeypatch.setattr(session_module, "file_digest", real)

        pipeline = resume(first, source, omero)

        assert_consistent(omero, pipeline, first.table_id, 3)

    def test_reconcile_twice_changes_nothing(self, tmp_path):
        first, source, omero = run_first(tmp_path, crash={"table": 1})
        with pytest.raises(Crash):
            annotate(first)
        omero.crash = {}
        pipeline = resume(first, source, omero)
        uploads = dict(omero.uploads_per_tag())

        assert pipeline.reconcile() is False
        assert omero.uploads_per_tag() == uploads


@pytest.mark.unit
class TestRepairs:
    def _finished(self, tmp_path, n_images=2):
        first, source, omero = run_first(tmp_path, n_images=n_images)
        annotate(first)
        return first, source, omero, first.table_id

    def test_edited_local_mask_is_reported_and_kept_off_omero(self, tmp_path):
        first, source, omero, table_id = self._finished(tmp_path)
        unit = first.rows[0]
        mask = first.bundle_dir / "annotation_output" / f"{unit.annotation_id}_mask.tif"
        tifffile.imwrite(mask, np.full((16, 16), 9, np.uint16))
        events = []

        resume(first, source, omero, events)

        divergent = [e for e in events if getattr(e, "action", "") == "divergent"]
        assert [e.annotation_id for e in divergent] == [unit.annotation_id]
        assert len(omero.labels) == 2
        # The fakes' masks are uniform planes, which all share one ISCC code: the
        # message then rests on the digest alone (no near-duplicate claim).
        assert "ISCC" not in divergent[0].detail

    def test_an_upload_somebody_else_made_first_is_theirs(self, tmp_path):
        """The outlines drawn here are kept and told, and not uploaded beside it."""
        first, source, omero = run_first(tmp_path, crash={"table": 1})
        with pytest.raises(Crash):
            annotate(first)
        omero.crash = {}
        unit = first.rows[0]
        label_id = next(
            i for i, u in omero.labels.items() if u.tag.endswith(unit.annotation_id)
        )
        omero.labels[label_id].pixels = np.zeros((16, 16), np.uint16)
        omero.labels[label_id].accepted = None
        events = []

        resume(first, source, omero, events)

        row = omero.tables[first.table_id].set_index("annotation_id")
        assert row.loc[unit.annotation_id, "label_id"] == label_id
        assert row.loc[unit.annotation_id, "mask_digest"] == pixel_digest(
            np.zeros((16, 16), np.uint16)
        )
        assert [e.annotation_id for e in events if getattr(e, "action", "") == "kept"]
        (kept,) = all_beside(first.bundle_dir, "conflicts")[unit.annotation_id]
        assert tifffile.imread(kept).any()
        assert len(omero.labels) == 3  # not annotated and uploaded a second time

    @pytest.mark.parametrize("prune", [False, True])
    def test_duplicate_uploads_are_reported_or_pruned(self, tmp_path, prune):
        first, source, omero = run_first(tmp_path, crash={"table": 1})
        with pytest.raises(Crash):
            annotate(first)
        omero.crash = {}
        (first.bundle_dir / "tracking_table.csv").unlink()  # force a tag lookup
        unit = first.rows[0]
        label_id = next(
            i for i, u in omero.labels.items() if u.tag.endswith(unit.annotation_id)
        )
        copy_id = max(omero.labels) + 1
        omero.labels[copy_id] = omero.labels[label_id]
        events = []
        reopen(first, source, omero, events=events, prune_duplicates=prune)

        action = "pruned" if prune else "duplicate"
        assert [e.action for e in events if getattr(e, "action", "") == action] == [
            action
        ]
        assert (copy_id in omero.labels) is not prune
        row = omero.tables[first.table_id].set_index("annotation_id")
        assert row.loc[unit.annotation_id, "label_id"] == label_id

    def test_rows_only_the_local_copy_has_are_added_back(self, tmp_path):
        first, source, omero, table_id = self._finished(tmp_path, n_images=2)
        table = omero.tables[table_id]
        dropped = table.iloc[-1]["annotation_id"]
        omero.tables[table_id] = table.iloc[:-1]

        resume(first, source, omero)

        assert dropped in set(omero.tables[table_id]["annotation_id"])


@pytest.mark.unit
class TestExcludedUnits:
    def _excluded(self, tmp_path, n_images=2):
        """A set whose first unit is excluded, the others annotated."""
        first, source, omero = run_first(tmp_path, n_images=n_images)
        session = first.start_session()
        batch = session.next_batch()
        bad = batch.items[0].annotation_id
        session.exclude(batch, [bad])
        session.commit(batch, masks_for(batch, set(range(1, n_images))))
        session.finish()
        return first, source, omero, bad

    def test_excluded_unit_is_left_alone(self, tmp_path):
        first, source, omero, bad = self._excluded(tmp_path)
        before = omero.tables[first.table_id].copy()
        events = []

        reopened = reopen(first, source, omero, events=events)

        assert not [e for e in events if hasattr(e, "action")]
        assert next(r for r in reopened.rows if r.annotation_id == bad).excluded
        pd.testing.assert_frame_equal(omero.tables[first.table_id], before)
        assert reopened.reconcile() is False

    def test_tagged_upload_of_another_session_is_reported_not_adopted(self, tmp_path):
        first, source, omero, bad = self._excluded(tmp_path)
        unit = next(r for r in first.rows if r.annotation_id == bad)
        assert unit.image_id is not None
        orphan = max(omero.labels) + 1
        omero.labels[orphan] = Upload(
            unit.image_id, first.upload_tag(bad), np.ones((16, 16), np.uint16)
        )
        (first.bundle_dir / "tracking_table.csv").unlink()  # force a tag lookup
        events = []

        reopened = reopen(first, source, omero, events=events)

        reported = [e for e in events if getattr(e, "action", "") == "excluded"]
        assert [e.annotation_id for e in reported] == [bad]
        assert f"label {orphan}" in reported[0].detail
        row = omero.tables[first.table_id].set_index("annotation_id").loc[bad]
        assert row["annotation_type"] == "excluded" and row["label_id"] == 0
        assert next(r for r in reopened.rows if r.annotation_id == bad).excluded

    def test_exclusion_the_table_missed_is_written_on_resume(self, tmp_path):
        first, source, omero = run_first(tmp_path, n_images=2)
        session = first.start_session()
        batch = session.next_batch()
        bad = batch.items[0].annotation_id
        omero.fail = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(TableWriteError):
            session.exclude(batch, [bad])
        omero.fail = {}

        reopened = resume(first, source, omero)

        row = omero.tables[first.table_id].set_index("annotation_id").loc[bad]
        assert row["processed"] and row["annotation_type"] == "excluded"
        assert row["claimed_by"] == ""
        assert next(r for r in reopened.rows if r.annotation_id == bad).excluded
        assert first.upload_tag(bad) not in omero.uploads_per_tag()

    @pytest.mark.parametrize(
        "crash", ["label", "label_after", "roi", "roi_after", "table"]
    )
    def test_crash_in_a_commit_after_exclude(self, tmp_path, crash):
        first, source, omero = run_first(tmp_path, n_images=2)
        session = first.start_session()
        batch = session.next_batch()
        unit = batch.items[0].annotation_id
        session.exclude(batch, [unit])
        omero.crash = {crash: omero.calls.get(crash, 0) + 1}
        with pytest.raises(Crash):
            session.commit(batch, masks_for(batch, {0}))
        omero.crash = {}

        pipeline = resume(first, source, omero)

        row = next(r for r in pipeline.rows if r.annotation_id == unit)
        assert not row.excluded and row.annotation_type == "segmentation_mask"
        assert_consistent(omero, pipeline, first.table_id, 2)
        table = omero.tables[first.table_id].set_index("annotation_id")
        assert table.loc[unit, "annotation_type"] == "segmentation_mask"


@pytest.mark.unit
@pytest.mark.skipif(not provenance.available(), reason="needs the provenance extra")
class TestTableWithoutIsccColumns:
    """A table made by 0.5.0 has no ISCC columns; the codes live in the local CSV."""

    def test_opening_and_refreshing_keep_the_local_codes(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        omero.missing_columns = ("input_iscc", "mask_iscc")
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        codes = {r.annotation_id: (r.input_iscc, r.mask_iscc) for r in ts.rows}
        assert all(a and b for a, b in codes.values())
        assert "mask_iscc" not in omero.tables[ts.table_id].columns

        reopened = reopen(ts, source, omero)
        reopened.refresh()

        again = reopened.read_local_table() or {}
        for annotation_id, (input_iscc, mask_iscc) in codes.items():
            assert again[annotation_id].input_iscc == input_iscc
            assert again[annotation_id].mask_iscc == mask_iscc


@pytest.mark.unit
class TestTableWithoutObjectCounts:
    """Tables 0.6 can save to have no n_objects; the counts live in the local CSV."""

    def _annotated(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        assert "n_objects" not in omero.tables[ts.table_id].columns
        return ts, source, omero

    def test_opening_and_refreshing_keep_the_counts(self, tmp_path):
        ts, source, omero = self._annotated(tmp_path)
        reopened = reopen(ts, source, omero)
        reopened.refresh()
        assert [r.n_objects for r in reopened.rows] == [1, 1]
        again = reopened.read_local_table() or {}
        assert [r.n_objects for r in again.values()] == [1, 1]

    def test_a_missing_count_is_taken_from_the_mask(self, tmp_path):
        """Counts lost earlier (or never made, by an older version) come back."""
        ts, source, omero = self._annotated(tmp_path)
        for row in ts.rows:
            row.n_objects = None
        ts.save_local_table()
        assert [r.n_objects for r in reopen(ts, source, omero).rows] == [1, 1]

    def test_no_count_for_a_mask_that_is_not_the_recorded_one(self, tmp_path):
        ts, source, omero = self._annotated(tmp_path)
        name = ts.rows[0].annotation_id
        mask = np.zeros((16, 16), np.uint16)
        mask[0, 0], mask[5, 5] = 1, 2
        tifffile.imwrite(ts.bundle_dir / "annotation_output" / f"{name}_mask.tif", mask)
        for row in ts.rows:
            row.n_objects = None
        ts.save_local_table()
        assert [r.n_objects for r in reopen(ts, source, omero).rows] == [None, 1]


@pytest.mark.unit
class TestFocusSlice:
    def test_an_adopted_upload_gets_its_slice(self, tmp_path):
        """The local copy is lost before the table was written: the slice is chosen
        again, on the same channel, so the record says which plane was drawn on."""
        from tests.test_trainingset import focus_set

        ts, source, omero = focus_set(tmp_path)
        omero.crash = {"table": 1}
        with pytest.raises(Crash):
            annotate(ts)
        omero.crash = {}
        shutil.rmtree(ts.bundle_dir)
        (row,) = reopen(ts, source, omero).rows
        assert row.processed and row.z_slice == 1
        assert list(omero.tables[ts.table_id]["z_slice"]) == [1]


class TestReviewCrashes:
    """Kill the process at each step of replacing a reviewed mask, then resume."""

    def _reviewed_with_crash(self, tmp_path, crash):

        first, source, omero = run_first(tmp_path, n_images=1)
        annotate(first)
        omero.crash = {name: omero.calls.get(name, 0) + 1 for name in crash}
        with pytest.raises(Crash):
            first.review(ScriptedAnnotator(image_mask, review_fn=edited))
        omero.crash = {}
        return first, source, omero

    @pytest.mark.parametrize(
        "crash",
        [
            ["label_after"],  # new label posted, its ID never saved
            ["roi"],  # new label saved, ROI not posted
            ["roi_after"],  # new ROI posted, its ID never saved
            ["delete"],  # new uploads saved, old ones not deleted
            ["table"],  # old ones deleted, table never updated
        ],
    )
    def test_resume_keeps_the_newer_upload_only(self, tmp_path, crash):
        first, source, omero = self._reviewed_with_crash(tmp_path, crash)

        reopened = reopen(first, source, omero)

        row = reopened.rows[0]
        assert omero.uploads_per_tag() == {first.upload_tag(row.annotation_id): (1, 1)}
        assert omero.labels[row.label_id].pixels[0, 0] == 0  # the reviewed mask
        table = omero.tables[first.table_id].set_index("annotation_id")
        mask = first.bundle_dir / "annotation_output" / f"{row.annotation_id}_mask.tif"
        assert table.loc[row.annotation_id, "mask_digest"] == file_digest(mask)
        assert table.loc[row.annotation_id, "label_id"] == row.label_id
        assert table.loc[row.annotation_id, "roi_id"] == row.roi_id

    def test_crash_before_the_upload_is_uploaded_now(self, tmp_path):
        first, source, omero = self._reviewed_with_crash(tmp_path, ["label"])
        events = []

        reopened = reopen(first, source, omero, events=events)

        row = reopened.rows[0]
        assert omero.uploads_per_tag() == {first.upload_tag(row.annotation_id): (1, 1)}
        assert omero.labels[row.label_id].pixels[0, 0] == 0  # the correction
        assert [e.action for e in events if hasattr(e, "action")] == ["uploaded"]


@pytest.mark.unit
class TestAcceptedHere:
    """What was accepted on this computer and is not in the set, when it is opened."""

    def keep(self, tmp_path, ts, values, made_with=None):
        """A session that accepts outlines, one image after the other, and can save
        none of them (``keep``: OMERO is away); returns the units."""
        session = ts.start_session()
        batch = session.next_batch()
        for item, value in zip(batch.items, values, strict=False):
            path = tmp_path / "accepted.tif"
            tifffile.imwrite(path, np.full((16, 16), value, np.uint32))
            session.keep(item.annotation_id, path, segmented_with=made_with)
        session.finish()
        return [i.annotation_id for i in batch.items]

    def test_they_are_of_who_accepted_them(self, tmp_path):
        """anna's outlines wait on a shared computer, and ben opens the set."""
        ts, source, omero = run_first(tmp_path, n_images=2)
        anna = reopen(ts, source, omero, user="anna")
        first, _ = self.keep(tmp_path, anna, [7], made_with="cellpose4:cpsam_v2")

        ben = reopen(ts, source, omero, user="ben")

        row = next(r for r in ben.rows if r.annotation_id == first)
        assert drawn_by(ben, row) == "anna"
        (event,) = ben.history.of(first)
        assert (event.who, event.made_with) == ("anna", "cellpose4:cpsam_v2")
        assert (omero.labels[row.label_id].pixels == 7).all()

    def test_nobody_draws_an_image_somebody_elses_wait_for(self, tmp_path):
        ts, source, omero = run_first(tmp_path, n_images=2)
        anna = reopen(ts, source, omero, user="anna")
        first, other = self.keep(tmp_path, anna, [7])
        omero.upload_label = Mock(side_effect=ConnectionError)
        ben = reopen(ts, source, omero, user="ben")
        batch = ben.start_session().next_batch()
        assert [i.annotation_id for i in batch.items] == [other]
        row = next(r for r in ben.rows if r.annotation_id == first)
        assert row.error.startswith(NEEDS_REVIEW) and "anna" in row.error
        ben.prepare_external()
        tifffile.imwrite(
            ben.bundle_dir / "external_output" / f"{first}_mask.tif",
            np.ones((16, 16), np.uint16),
        )
        assert ben.collect_masks() == 0
        del omero.upload_label
        anna = reopen(ts, source, omero, user="anna")
        row = next(r for r in anna.rows if r.annotation_id == first)
        assert drawn_by(anna, row) == "anna"

    @pytest.mark.parametrize("changed", [False, True])
    def test_a_correction_unless_somebody_changed_the_image(self, tmp_path, changed):
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        (row,) = ts.rows
        session = ts.start_session(review=True)
        session.next_batch()
        path = tmp_path / "accepted.tif"
        tifffile.imwrite(path, np.full((16, 16), 7, np.uint32))
        session.keep(row.annotation_id, path)
        session.finish()
        if changed:
            other = reopen(ts, source, omero, user="ben", home=tmp_path / "other")
            other.review(ScriptedAnnotator(image_mask, review_fn=edited))
        events = []
        again = reopen(ts, source, omero, events)
        actions = [e.action for e in events if isinstance(e, ReconcileAction)]
        pixels = omero.labels[again.rows[0].label_id].pixels
        if not changed:
            assert actions == ["uploaded"] and (pixels == 7).all()
            return
        assert actions == ["kept"] and pixels[0, 0] == 0 and pixels.any()
        (event,) = again.history.unsaved(row.annotation_id)
        assert "not saved, only on this computer" in in_words([event]).lower()
        assert (again.history.mask(row.annotation_id, event.mask) == 7).all()
        reopen(ts, source, omero, events)  # told once
        assert len([e for e in events if getattr(e, "action", "") == "kept"]) == 1
        again.restore(row.annotation_id, event.mask)
        assert again.history.unsaved(row.annotation_id) == ()

    def test_in_a_local_set(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        unit = ts.rows[0].annotation_id
        # Accepted, and the program ends before it is in the table
        about = Accepted(1, ts.rows[0].mask_digest)
        path = beside(ts.bundle_dir, "unsaved", unit, about)
        write_mask(path, np.full((16, 16), 7, np.uint32), about)
        for _ in range(2):
            again = TrainingSet.open(ts.bundle_dir, home=ts.home)
            assert (again.saved_mask(again.rows[0]) == 7).all()
            assert [e.action for e in again.history.of(unit)] == ["drawn", "changed"]
        assert not path.exists()

    def test_a_damaged_file_is_put_aside(self, tmp_path):
        ts, source, omero = run_first(tmp_path, n_images=3)
        first, *_ = self.keep(tmp_path, ts, [1, 2, 3])
        path = mask_path(ts.bundle_dir, first)
        path.write_bytes(path.read_bytes()[:40])
        events = []
        again = reopen(ts, source, omero, events)
        assert sorted(int(u.pixels[0, 0]) for u in omero.labels.values()) == [2, 3]
        (damaged,) = [e for e in events if getattr(e, "action", "") == "damaged"]
        assert damaged.annotation_id == first and Path(damaged.detail).exists()
        assert not next(r for r in again.rows if r.annotation_id == first).processed

    def test_an_id_given_to_another_file_is_not_ours(self, tmp_path):
        """The server was put back from a backup, and went on counting from there."""
        ts, source, omero = run_first(tmp_path, n_images=1)
        before = omero.tables[ts.table_id].copy()
        annotate(ts)
        (label_id,) = omero.labels
        omero.tables[ts.table_id] = before
        omero.rois.clear()
        theirs = Upload(77, "of-another-set", omero.labels[label_id].pixels)
        omero.labels[label_id] = theirs
        again = reopen(ts, source, omero)
        assert again.rows[0].processed and again.rows[0].label_id != label_id
        assert omero.uploads_per_tag()[ts.upload_tag(ts.rows[0].annotation_id)] == (
            1,
            1,
        )

    def test_an_upload_found_by_its_tag_is_of_who_had_claimed_it(self, tmp_path):
        """anna's computer died before the table row; ben opens the set on another."""
        ts, source, omero = run_first(tmp_path, n_images=1)
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        omero.crash = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(Crash):
            annotate(anna)
        omero.crash = {}
        table = omero.tables[ts.table_id]
        table["claimed_at"] = "2020-01-01T00:00:00+00:00"  # long ago
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        assert drawn_by(ben, ben.rows[0]) == "anna"

    def test_so_is_one_that_nobody_claims_any_more(self, tmp_path):
        """ben took the image over before he opened the set again: anna's file says
        whose outlines they are, when they were accepted and with what."""
        ts, source, omero = run_first(tmp_path, n_images=1)
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        session = anna.start_session()
        batch = session.next_batch()
        unit = anna.rows[0].annotation_id
        about = session.accepted(unit, "cellpose4:cpsam_v2")
        write_mask(
            mask_path(anna.bundle_dir, unit), np.ones((16, 16), np.uint32), about
        )
        omero.crash = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(Crash):
            session.save(batch, unit, mask_path(anna.bundle_dir, unit))
        omero.crash = {}
        omero.tables[ts.table_id][["claimed_by", "claimed_at"]] = ""
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        (event,) = ben.history.of(unit)
        assert (event.who, event.time) == ("anna", about.time)
        assert event.made_with == "cellpose4:cpsam_v2"

    def test_by_hand_in_a_session_that_used_a_model_too(self, tmp_path):
        """The answer to the upload was lost; ben's computer finds the label file."""
        ts, source, omero = run_first(tmp_path, n_images=2)
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        session = anna.start_session()
        batch = session.next_batch()
        one, two = (i.annotation_id for i in batch.items)
        masks = masks_for(batch)
        session.save(batch, one, masks[one], segmented_with="cellpose4:cpsam_v2")
        omero.fail = {"label_after": omero.calls["label_after"] + 1}
        assert session.save(batch, two, masks[two]) == "failed"
        session.finish()
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        (event,) = ben.history.of(two)
        assert (event.who, event.made_with) == ("anna", BY_HAND)

    @pytest.mark.parametrize("drawn", [True, False])
    def test_nor_what_somebody_saves_while_they_are_uploaded(self, tmp_path, drawn):
        """anna corrected (or drew) offline; while opening uploads that, ben saves."""
        ts, source, omero = run_first(tmp_path, n_images=1)
        if drawn:
            annotate(ts)
        unit = ts.rows[0].annotation_id
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        session = anna.start_session(review=drawn)
        session.next_batch()
        path = tmp_path / "accepted.tif"
        tifffile.imwrite(path, np.full((16, 16), 7, np.uint32))
        session.keep(unit, path)
        session.finish()
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        upload = omero.upload_label

        def meanwhile(*args, **fields):
            omero.upload_label = upload
            other = ben.start_session(review=drawn)
            tifffile.imwrite(tmp_path / "bens.tif", np.full((16, 16), 8, np.uint32))
            other.commit(other.next_batch(), {unit: tmp_path / "bens.tif"})
            other.finish()
            return upload(*args, **fields)

        omero.upload_label = meanwhile
        events = []
        again = reopen(ts, source, omero, events, user="anna", home=tmp_path / "a")
        assert drawn_by(again, again.rows[0]) == "ben"
        assert "unknown" not in {e.who for e in again.history.of(unit)}
        assert (again.saved_mask(again.rows[0]) == 8).all()
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert [e.action for e in events if isinstance(e, ReconcileAction)][
            -1
        ] == "kept"
        (event,) = again.history.unsaved(unit)
        assert (again.history.mask(unit, event.mask) == 7).all()

    def test_their_upload_goes_when_somebody_was_first(self, tmp_path):
        """anna's computer died when the label file was sent; ben went on meanwhile."""
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit = ts.rows[0].annotation_id
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        session = anna.start_session(review=True)
        batch = session.next_batch()
        path = tmp_path / "accepted.tif"
        tifffile.imwrite(path, np.full((16, 16), 7, np.uint32))
        omero.crash = {"label_after": omero.calls["label_after"] + 1}
        with pytest.raises(Crash):
            session.save(batch, unit, path)
        omero.crash = {}
        omero.tables[ts.table_id][["claimed_by", "claimed_at"]] = ""  # long ago
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        ben.review(ScriptedAnnotator(image_mask, review_fn=edited))
        again = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert len(again.history.unsaved(unit)) == 1 and not again.rows[0].error

    def test_outlines_put_back_by_somebody_stay(self, tmp_path):
        """anna's correction, saved long ago, is still in her folder and says that it
        replaces ben's outlines. ben put those back; anna opens the set again."""
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit, first = ts.rows[0].annotation_id, ts.rows[0].mask_digest
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        anna.review(ScriptedAnnotator(image_mask, review_fn=edited))
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        ben.restore(unit, first)
        for user, home in (("anna", "a"), ("ben", "b"), ("anna", "a")):
            again = reopen(ts, source, omero, user=user, home=tmp_path / home)
            assert again.rows[0].mask_digest == first
        assert len(again.history.of(unit)) == 3

    def test_also_when_anna_never_saw_that(self, tmp_path):
        """She corrected them offline before ben changed them and put them back."""
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit, first = ts.rows[0].annotation_id, ts.rows[0].mask_digest
        anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        session = anna.start_session(review=True)
        session.next_batch()
        path = tmp_path / "accepted.tif"
        tifffile.imwrite(path, np.full((16, 16), 7, np.uint32))
        session.keep(unit, path)
        session.finish()
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
        ben.review(ScriptedAnnotator(image_mask, review_fn=edited))
        ben.restore(unit, first)
        again = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
        assert again.rows[0].mask_digest == first
        assert len(again.history.unsaved(unit)) == 1

    def test_outlines_accepted_as_they_were_leave_no_file(self, tmp_path):
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        (row,) = ts.rows
        about = Accepted(2, row.mask_digest)
        path = beside(ts.bundle_dir, "unsaved", row.annotation_id, about)
        write_mask(path, ts.saved_mask(row), about)
        again = reopen(ts, source, omero)
        assert not path.exists() and again.saved_mask(again.rows[0]) is not None

    def test_two_computers_repairing_at_once_leave_one_upload(self, tmp_path):
        """Both died before the table row of their correction; anna opens the set again
        and ben does so too, faster: his upload stays at the image."""
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit = ts.rows[0].annotation_id
        homes = {"ben": tmp_path / "b", "anna": tmp_path / "a"}
        for value, (who, home) in enumerate(homes.items(), start=7):
            session = reopen(ts, source, omero, user=who, home=home).start_session(
                review=True
            )
            path = tmp_path / f"{who}.tif"
            tifffile.imwrite(path, np.full((16, 16), value, np.uint32))
            omero.crash = {"roi_after": omero.calls["roi_after"] + 1}
            with pytest.raises(Crash):
                session.save(session.next_batch(), unit, path)
            omero.crash = {}
            omero.tables[ts.table_id][["claimed_by", "claimed_at"]] = ""

        def opened_meanwhile(*args):
            del omero.read_history
            reopen(ts, source, omero, user="ben", home=homes["ben"])
            return omero.read_history(*args)

        omero.read_history = opened_meanwhile
        anna = reopen(ts, source, omero, user="anna", home=homes["anna"])
        assert (anna.saved_mask(anna.rows[0]) == 7).all()
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert len(anna.history.unsaved(unit)) == 1

    def test_outlines_put_back_and_replaced_wait_no_more(self, tmp_path):
        """Their upload failed; anna put them back herself and corrected them again."""
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit = ts.rows[0].annotation_id
        review = ScriptedAnnotator(image_mask, review_fn=edited)
        omero.fail = {"label": omero.calls["label"] + 1}
        ts.review(review)
        (waits,) = ts.history.unsaved(unit)
        ts.restore(unit, waits.mask)
        shift = ScriptedAnnotator(image_mask, review_fn=lambda pixels, mask: mask * 2)
        ts.review(shift)
        now = ts.rows[0].mask_digest
        again = reopen(ts, source, omero)
        assert again.rows[0].mask_digest == now != waits.mask
        assert not all_beside(again.bundle_dir, "unsaved")
        assert again.history.mask(unit, waits.mask) is not None

    @pytest.mark.parametrize("review", [True, False])
    def test_so_does_one_that_never_got_into_the_table(self, tmp_path, review):
        """Its table row failed, and the program ends while the next correction of the
        same session is uploaded: its ROI cannot be told from the first one's."""
        if review:
            ts, source, omero = annotated_set(tmp_path, n_images=1)
        else:
            config, source, omero = omero_set(tmp_path, n_images=1)
            ts = create_set(config, source, omero, tmp_path / "home")
        unit = ts.rows[0].annotation_id
        session = ts.start_session(review=review)
        batch = session.next_batch()
        path = tmp_path / "accepted.tif"
        tifffile.imwrite(path, np.full((16, 16), 7, np.uint32))
        omero.fail = {"table": omero.calls.get("table", 0) + 1}
        with pytest.raises(TableWriteError):
            session.save(batch, unit, path)
        path = beside(ts.bundle_dir, "unsaved", unit, about := session.accepted(unit))
        write_mask(path, np.full((16, 16), 8, np.uint32), about)
        omero.crash = {"roi_after": omero.calls.get("roi_after", 0) + 1}
        with pytest.raises(Crash):
            session.save(batch, unit, path)
        omero.crash = {}
        del session
        gc.collect()
        again = reopen(ts, source, omero)
        row = again.rows[0]
        assert (again.saved_mask(row) == 8).all()
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert (omero.rois[row.roi_id].pixels == 8).all()

    def test_the_roi_another_computer_added_goes(self, tmp_path):
        """It opened the set when only the label file was there, and the claim old."""
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path / "home")
        unit = ts.rows[0].annotation_id
        session = ts.start_session()
        path = tmp_path / "accepted.tif"
        tifffile.imwrite(path, np.full((16, 16), 7, np.uint32))

        def opened_meanwhile(*args, **kwargs):
            del omero.upload_roi
            omero.tables[ts.table_id][["claimed_by", "claimed_at"]] = ""
            reopen(ts, source, omero, user="ben", home=tmp_path / "b")
            return omero.upload_roi(*args, **kwargs)

        omero.upload_roi = opened_meanwhile
        assert session.save(session.next_batch(), unit, path) == "revised"
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert omero.tables[ts.table_id]["roi_id"].iloc[0] in omero.rois

    @pytest.mark.parametrize("recorded", [True, False])
    def test_half_an_upload_of_a_correction_changed_since_goes(
        self, tmp_path, recorded
    ):
        """Two corrections, and the program ends while the first one is uploaded."""
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit = ts.rows[0].annotation_id
        session = ts.start_session(review=True)
        session.next_batch()
        for value in (7, 8):
            about = session.accepted(unit)
            path = beside(ts.bundle_dir, "unsaved", unit, about)
            write_mask(path, np.full((16, 16), value, np.uint32), about)
            if value == 7:
                omero.crash = {"roi" if recorded else "label_after": 2}
                with pytest.raises(Crash):
                    session.revise(unit, path)
                omero.crash = {}
        del session
        gc.collect()
        again = reopen(ts, source, omero)
        assert (again.saved_mask(again.rows[0]) == 8).all()
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}


@pytest.mark.unit
class TestLeftOnTheImage:
    """Replaced uploads that could not be taken off the image at once."""

    @pytest.mark.parametrize("call", ["retire", "delete"])
    def test_go_when_the_set_is_opened_again(self, tmp_path, call):
        ts, source, omero = annotated_set(tmp_path, n_images=1)
        unit, first = ts.rows[0].annotation_id, ts.rows[0].mask_digest
        omero.fail = {call: 1}
        ts.review(ScriptedAnnotator(image_mask, review_fn=edited))
        assert omero.uploads_per_tag() != {ts.upload_tag(unit): (1, 1)}
        omero.fail = {call: 2}  # once more in vain
        assert reopen(ts, source, omero).rows[0].error
        again = reopen(ts, source, omero)
        assert omero.uploads_per_tag() == {ts.upload_tag(unit): (1, 1)}
        assert not again.rows[0].error
        other = reopen(ts, source, omero, home=tmp_path / "other")
        assert other.history.mask(unit, first) is not None
