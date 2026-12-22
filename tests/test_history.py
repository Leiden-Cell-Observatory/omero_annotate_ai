"""Who drew, changed and checked each outline, and the outlines there were before."""

import csv
from dataclasses import replace
from datetime import datetime
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

from omero_annotate_ai import bundle, claims, history
from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.bundle import pixel_digest
from omero_annotate_ai.errors import IntegrityError, TableWriteError
from omero_annotate_ai.history import (
    BY_HAND,
    Event,
    from_records,
    in_words,
    read_file,
)
from omero_annotate_ai.rows import EXTERNAL_TOOL
from omero_annotate_ai.trainingset import TrainingSet
from tests.fakes import (
    Crash,
    annotate,
    create_set,
    image_mask,
    omero_set,
    reopen,
)

pytestmark = pytest.mark.unit


def make(tmp_path, storage="omero", n_images=1):
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    config.storage = storage
    ts = create_set(config, source, omero, tmp_path / "home")
    return ts, source, omero


def outlines(value):
    return np.full((16, 16), value, np.uint16)


def drawn(batch, value):
    """A mask file for the first unit of a batch."""
    path = batch.mask_dir / "new.tif"
    path.parent.mkdir(parents=True, exist_ok=True)
    tifffile.imwrite(path, outlines(value))
    return path


def correct(ts, value, model=None):
    """Replace the first unit's outlines in a review session."""
    session = ts.start_session(review=True, ids=[ts.rows[0].annotation_id])
    batch = session.next_batch()
    outcome = session.save(
        batch, ts.rows[0].annotation_id, drawn(batch, value), segmented_with=model
    )
    session.finish()
    return outcome


def look(ts):
    ts.review(ScriptedAnnotator(image_mask), ids=[ts.rows[0].annotation_id])


def told(ts):
    """The first unit's history: ``(action, who, outlines are at hand)``."""
    unit = ts.rows[0].annotation_id
    return [
        (e.action, e.who, not e.mask or ts.history.mask(unit, e.mask) is not None)
        for e in ts.history.of(unit)
    ]


@pytest.fixture
def two(tmp_path, monkeypatch):
    """The same set opened by anna and by ben, on their own computers, outlined by
    anna; ``at(name)`` moves to a computer."""
    host = ["anna-pc"]
    monkeypatch.setattr(claims, "host_id", lambda: host[0])
    ts, source, omero = make(tmp_path)
    anna = reopen(ts, source, omero, user="anna", home=tmp_path / "a")
    annotate(anna)
    host[0] = "ben-pc"
    ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
    return anna, ben, omero, source


class TestEvents:
    @pytest.mark.parametrize("storage", ["local", "omero"])
    def test_every_accepted_version_stays(self, tmp_path, storage):
        ts, _, omero = make(tmp_path, storage)
        annotate(ts)
        unit = ts.rows[0].annotation_id
        first = ts.saved_mask(ts.rows[0])
        look(ts)
        correct(ts, 7)
        correct(ts, 8)

        events = ts.history.of(unit)
        assert [e.action for e in events] == ["drawn", "checked", "changed", "changed"]
        assert [e.session for e in events] == [1, 2, 3, 4]
        assert all(datetime.fromisoformat(e.time).tzinfo for e in events)
        assert np.array_equal(ts.history.mask(unit, events[0].mask), first)
        assert np.array_equal(ts.history.mask(unit, events[2].mask), outlines(7))
        assert events[3].mask == ts.rows[0].mask_digest

        with (ts.bundle_dir / "history.csv").open(encoding="utf-8") as handle:
            lines = list(csv.DictReader(handle))
        assert from_records(lines) == list(events)
        if storage == "omero":
            assert from_records(omero.history[ts.table_id]) == list(events)
            assert len(omero.on_images) == len(omero.rois) == 1

    def test_left_out_and_put_back(self, tmp_path):
        ts, _, _ = make(tmp_path)
        unit = ts.rows[0].annotation_id
        session = ts.start_session()
        batch = session.next_batch()
        session.exclude(batch, [unit])
        session.save(batch, unit, drawn(batch, 7))
        session.finish()
        assert [(e.action, bool(e.mask)) for e in ts.history.of(unit)] == [
            ("excluded", False),
            ("returned", True),
        ]

    def test_says_by_hand_only_when_no_model_took_part(self, tmp_path):
        ts, _, _ = make(tmp_path)
        unit = ts.rows[0].annotation_id
        annotate(ts)
        correct(ts, 7, "cellpose4:cpsam_v2 weights=ab12cd34")
        correct(ts, 8)
        ts.review(ScriptedAnnotator(image_mask), model="vit_b_lm")
        correct(ts, 9)
        assert [e.made_with for e in ts.history.of(unit)] == [
            BY_HAND,
            "cellpose4:cpsam_v2 weights=ab12cd34",
            BY_HAND,
            "",  # looked at, nothing made
            BY_HAND,
        ]
        assert [s.model for s in ts.config.sessions] == [
            None,
            "cellpose4:cpsam_v2",
            None,
            "vit_b_lm",
            None,
        ]

    def test_a_program_is_named_not_called_a_person(self, tmp_path):
        ts, _, _ = make(tmp_path)
        ts.prepare_external()
        unit = ts.rows[0].annotation_id
        folder = ts.bundle_dir / "external_output"
        tifffile.imwrite(folder / f"{unit}_mask.tif", outlines(7))
        ts.collect_masks(tool="Cellpose 4.2", model="cpsam")
        (event,) = ts.history.of(unit)
        assert (event.tool, event.made_with) == ("Cellpose 4.2", "cpsam")
        assert in_words([event]).startswith("Drawn by Cellpose 4.2 on ")

    def test_checking_twice_is_one_event(self, tmp_path):
        ts, _, _ = make(tmp_path, "local")
        annotate(ts)
        unit = ts.rows[0].annotation_id
        ts.history.check([unit])
        ts.history.check([unit])
        assert [e.action for e in ts.history.of(unit)] == ["drawn", "checked"]
        assert ts.history.checked() == {unit}
        correct(ts, 7)
        assert ts.history.checked() == set()  # nobody looked at these outlines

    def test_in_words(self):
        def event(action, who, time):
            return Event("u", time, who, 1, action, "x")

        drawn = event("drawn", "anna", "2027-02-01T10:00:00+01:00")
        changed = event("changed", "ben", "2027-03-03T10:00:00+01:00")
        assert in_words([]) == ""
        assert in_words([drawn]) == "Drawn by anna on 1 February 2027"
        assert (
            in_words([drawn, changed], {"anna": "Anna Visser"})
            == "Changed by ben on 3 March 2027, first drawn by Anna Visser"
        )
        assert in_words([event("drawn", "anna", "")]) == "Drawn by anna"
        checked = event("checked", "cleo", "2027-03-04T10:00:00+00:00")
        assert in_words([drawn, changed, checked]) == (
            "Checked by cleo on 4 March 2027, changed by ben, first drawn by anna"
        )
        elsewhere = replace(drawn, tool=EXTERNAL_TOOL)
        assert in_words([elsewhere]) == "Brought in by anna on 1 February 2027"


class TestWhatOthersWrote:
    """Everybody in an OMERO group can write the table of events."""

    @pytest.mark.parametrize(
        "wrong",
        [
            {"annotation_id": "../../elsewhere"},
            {"mask": "../../../elsewhere"},
            {"mask": "a" * 63},
            {"action": "deleted"},
            {"time": "yesterday"},
            {"session": float("inf")},
        ],
    )
    def test_what_is_no_event_is_left_out(self, tmp_path, wrong):
        ts, source, omero = make(tmp_path)
        annotate(ts)
        (sound,) = omero.history[ts.table_id]
        omero.history[ts.table_id].append({**sound, "session": 9, **wrong})
        again = reopen(ts, source, omero, home=tmp_path / "other")
        assert [e.session for e in again.history.events] == [1]
        assert list((tmp_path).glob("**/elsewhere*")) == []

    def test_a_damaged_file_gives_what_can_be_read(self, tmp_path, monkeypatch):
        ts, source, omero = make(tmp_path, "local")
        annotate(ts)
        path = ts.bundle_dir / "history.csv"
        with path.open("ab") as file:
            file.write(b"\xff" + b"x" * 200_000 + b"\n")
        assert len(read_file(ts.bundle_dir)) == 1
        monkeypatch.setattr(history, "MOST_BYTES", 1000)
        assert read_file(ts.bundle_dir) == []

    def test_a_file_too_large_for_the_image_is_not_unfolded(self, two, monkeypatch):
        anna, ben, omero, _ = two
        unit = anna.rows[0].annotation_id
        first = anna.history.of(unit)[0].mask
        correct(anna, 7)
        kept = next(iter(omero.retired))
        monkeypatch.setattr(bundle, "_ALWAYS_FINE", 1)
        download = omero.download_label

        def checked(conn, label_id, most):
            if label_id != kept:
                raise IntegrityError("holds too many pixels")
            return download(conn, label_id, most)

        monkeypatch.setattr(omero, "download_label", checked)
        ben.refresh(sessions=True)
        omero.retired[99] = ben.table_id
        omero.labels[99] = omero.labels[kept]
        assert pixel_digest(ben.history.mask(unit, first)) == first
        assert ben.history.mask("../" + unit, first) is None


class TestOrder:
    def test_left_out_then_outlined_before_that_was_saved(self, tmp_path):
        """The app saves one after the other: each has the time the user did it."""
        ts, _, _ = make(tmp_path)
        session, unit = ts.start_session(), ts.rows[0].annotation_id
        batch = session.next_batch()
        left_out = datetime.now().astimezone().isoformat()
        path = bundle.mask_path(ts.bundle_dir, unit)
        about = session.accepted(unit)
        session.exclude(batch, [unit], time=left_out)
        bundle.write_mask(path, outlines(7), about)
        session.save(batch, unit, path)
        assert [e[0] for e in told(ts)] == ["excluded", "returned"]


class TestInterrupted:
    """No event and no outline is lost or doubled, wherever the work stops."""

    CALLS = ("label", "label_after", "roi", "roi_after", "table", "history")

    @pytest.mark.parametrize("call", [*CALLS, "history_after", "retire", "delete"])
    def test_a_crash_while_correcting(self, tmp_path, call):
        ts, source, omero = make(tmp_path)
        annotate(ts)
        first = ts.rows[0].mask_digest
        omero.crash = {call: omero.calls.get(call, 0) + 1}
        with pytest.raises(Crash):
            correct(ts, 7)
        omero.crash = {}

        for _ in range(2):  # opening again finds nothing more
            again = reopen(ts, source, omero)
            assert told(again) == [
                ("drawn", "tester", True),
                ("changed", "tester", True),
            ]
        old, new = again.history.of(again.rows[0].annotation_id)
        assert (old.mask, new.mask) == (first, pixel_digest(outlines(7)))
        assert again.rows[0].mask_digest == new.mask
        other = reopen(ts, source, omero, home=tmp_path / "other")
        assert told(other) == told(again)

    @pytest.mark.parametrize("call", CALLS)
    def test_a_crash_while_drawing(self, tmp_path, call):
        ts, source, omero = make(tmp_path)
        omero.crash = {call: 1}
        with pytest.raises(Crash):
            annotate(ts)
        omero.crash = {}
        again = reopen(ts, source, omero)
        assert told(again) == [("drawn", "tester", True)]

    def test_a_crash_after_the_table_seen_from_another_computer(self, two):
        """The session used a model, but not for the last outlines."""
        anna, ben, omero, source = two
        session = anna.start_session(review=True)
        batch = session.next_batch()
        unit = anna.rows[0].annotation_id
        session.save(batch, unit, drawn(batch, 7), segmented_with="cellpose4:cpsam_v2")
        omero.crash = {"history": omero.calls["history"] + 1}
        with pytest.raises(Crash):
            session.save(batch, unit, drawn(batch, 8))
        omero.crash = {}
        again = reopen(ben, source, omero, user="ben", home=ben.home)
        last = again.history.of(unit)[-1]
        assert (last.who, last.made_with) == ("anna", BY_HAND)

    @pytest.mark.parametrize("model", [None, "cellpose4:cpsam_v2"])
    def test_a_crash_before_the_history_knows_the_models(
        self, tmp_path, monkeypatch, model
    ):
        def crash(*_):
            raise Crash

        ts, _, _ = make(tmp_path, "local")
        annotate(ts)
        with monkeypatch.context() as patch, pytest.raises(Crash):
            patch.setattr(history.History, "note", crash)
            correct(ts, 7, model)
        again = TrainingSet.open(ts.bundle_dir, home=ts.home)
        last = again.history.of(ts.rows[0].annotation_id)[-1]
        assert (last.action, last.made_with) == ("changed", model or BY_HAND)

    @pytest.mark.parametrize("call", ["label", "label_after", "roi", "roi_after"])
    def test_a_correction_that_failed_is_an_event_once_it_is_saved(
        self, tmp_path, call
    ):
        ts, source, omero = make(tmp_path)
        annotate(ts)
        omero.fail = {call: omero.calls.get(call, 0) + 1}
        assert correct(ts, 7) == "failed"
        assert told(ts) == [("drawn", "tester", True)]
        again = reopen(ts, source, omero)
        assert told(again) == [("drawn", "tester", True), ("changed", "tester", True)]
        assert np.array_equal(again.saved_mask(again.rows[0]), outlines(7))

    @pytest.mark.parametrize("call", ["history", "history_after"])
    def test_what_could_not_be_shared_goes_along_later(self, tmp_path, call):
        ts, _, omero = make(tmp_path)
        omero.fail = {call: 1}
        annotate(ts)
        correct(ts, 7)
        keys = {(e["annotation_id"], e["time"]) for e in omero.history[ts.table_id]}
        assert len(keys) == 2

    def test_a_table_that_failed_is_told_once_it_is_written(self, tmp_path):
        ts, _, omero = make(tmp_path)
        session = ts.start_session()
        batch = session.next_batch()
        omero.fail = {"table": 1}
        with pytest.raises(TableWriteError):
            session.save(batch, ts.rows[0].annotation_id, drawn(batch, 7))
        assert told(ts) == []
        session.flush()
        assert told(ts) == [("drawn", "tester", True)]

    def test_half_a_line_does_not_spoil_the_next(self, tmp_path):
        ts, _, _ = make(tmp_path, "local")
        annotate(ts)
        path = ts.bundle_dir / "history.csv"
        whole = path.read_bytes()
        path.write_bytes(whole + whole.splitlines()[1][:30])
        again = TrainingSet.open(ts.bundle_dir, home=ts.home)
        assert told(again) == told(ts)
        again.history.check([ts.rows[0].annotation_id])
        assert path.read_bytes().startswith(whole)
        reread = TrainingSet.open(ts.bundle_dir, home=ts.home)
        assert [e[0] for e in told(reread)] == ["drawn", "checked"]

    def test_a_full_disk_does_not_stop_the_work(self, tmp_path, monkeypatch):
        def full(_):
            raise OSError("No space left on device")

        ts, _, omero = make(tmp_path)
        monkeypatch.setattr("omero_annotate_ai.history.os", SimpleNamespace(fsync=full))
        annotate(ts)
        assert len(omero.history[ts.table_id]) == 1


class TestTwoPeople:
    def test_each_sees_what_the_other_did(self, two):
        anna, ben, omero, _ = two
        correct(ben, 7)
        anna.refresh(sessions=True)
        look(anna)
        expected = [
            ("drawn", "anna", True),
            ("changed", "ben", True),
            ("checked", "anna", True),
        ]
        ben.refresh(sessions=True)
        assert told(anna) == told(ben) == expected
        assert len(omero.history[anna.table_id]) == 3

    def test_both_find_the_same_old_work(self, two, tmp_path):
        """A set without a history: two computers write it down at the same time."""
        anna, _, omero, source = two
        omero.history.clear()
        (anna.bundle_dir / "history.csv").unlink()

        def ben_opens():
            ben = reopen(anna, source, omero, user="ben", home=tmp_path / "c")
            assert told(ben) == [("drawn", "anna", True)]

        omero.hooks["read_history"] = ben_opens
        again = reopen(anna, source, omero, user="anna", home=anna.home)
        again.refresh(sessions=True)
        assert told(again) == [("drawn", "anna", True)]

    def test_old_outlines_come_back_on_another_computer(self, two):
        anna, ben, omero, _ = two
        unit = anna.rows[0].annotation_id
        first = anna.history.of(unit)[0].mask
        correct(ben, 7)
        anna.refresh(sessions=True)

        # Anna's folder still has the first outlines, which are not current any more.
        anna.restore(unit, first)

        assert anna.rows[0].mask_digest == first
        assert len(omero.on_images) == 1
        ben.refresh(sessions=True)
        assert [e[0] for e in told(ben)] == ["drawn", "changed", "changed"]
        assert pixel_digest(ben.saved_mask(ben.rows[0])) == first
        with pytest.raises(LookupError, match="were not kept"):
            ben.restore(unit, "0" * 64)

    def test_somebody_who_may_only_look_reads_it(self, two, tmp_path):
        anna, _, omero, source = two
        omero.writers = ("anna",)
        guest = reopen(anna, source, omero, user="guest", home=tmp_path / "g")
        assert guest.read_only
        assert told(guest) == [("drawn", "anna", True)]
        assert not (guest.bundle_dir / "history.csv").exists()


class TestOlderSets:
    def test_work_of_older_versions_is_written_down(self, tmp_path):
        ts, source, omero = make(tmp_path)
        annotate(ts)
        (ts.bundle_dir / "history.csv").unlink()
        omero.history.clear()
        naive = "2026-03-01T10:00:00.123456"
        omero.tables[ts.table_id]["annotation_updated_at"] = naive

        again = reopen(ts, source, omero)

        (event,) = again.history.of(ts.rows[0].annotation_id)
        assert (event.action, event.time, event.made_with) == ("drawn", naive, "")
        assert in_words([event]) == "Drawn by tester on 1 March 2026"

    def test_outlines_an_older_version_replaced(self, two):
        """It deletes the old label and tells no history."""
        anna, ben, omero, _ = two
        label = anna.rows[0].label_id
        history = [dict(e) for e in omero.history[anna.table_id]]
        correct(ben, 7)
        omero.history[anna.table_id] = history
        del omero.labels[label], omero.retired[label]

        again = reopen(anna, two[3], omero, user="anna", home=anna.home)

        assert told(again) == [("drawn", "anna", True), ("changed", "ben", True)]
