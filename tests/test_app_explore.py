"""The explore page: what it reads and keeps, its two walls, and the way to checking."""

import shutil
import subprocess
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import tifffile

pytest.importorskip("qtpy")

from qtpy.QtCore import QPoint, QPointF, Qt  # noqa: E402
from qtpy.QtWidgets import QWidget  # noqa: E402
from scipy import ndimage  # noqa: E402

from omero_annotate_ai.annotators import ScriptedAnnotator  # noqa: E402
from omero_annotate_ai.app import (  # noqa: E402
    explore_cache,
    explore_objects,
    explore_reader,
    theme,
)
from omero_annotate_ai.app.explore_cache import (  # noqa: E402
    count_objects,
    drop_outdated,
    load_cuts,
    load_objects,
    load_thumb,
    make_thumb,
    objects_path,
    picture,
    thumb_path,
)
from omero_annotate_ai.app.explore_data import (  # noqa: E402
    DONE,
    HAND,
    MODEL,
    MODEL_THEN_PERSON,
    NOW,
    OPEN,
    OUT,
    PERSON,
    STATE,
    WELL,
    Filter,
    Group,
    arrange,
    entries_of,
    entry_of,
    shared_conditions,
    stand_out,
    tally,
    useful_facets,
)
from omero_annotate_ai.app.explore_images import Layout, Skyline, second_line  # noqa: E402
from omero_annotate_ai.app.explore_reader import Reader  # noqa: E402
from omero_annotate_ai.app.overview import Facts, read  # noqa: E402
from omero_annotate_ai.app.page import Page  # noqa: E402
from omero_annotate_ai.app.population import (
    NotMeasurable,  # noqa: E402
    Population,  # noqa: E402
)
from omero_annotate_ai.app.run_model import far_more  # noqa: E402
from omero_annotate_ai.bundle import input_path, mask_path  # noqa: E402
from omero_annotate_ai.claims import now, owner  # noqa: E402
from omero_annotate_ai.core.annotation_config import (  # noqa: E402
    AnnotationConfig,
    SessionRecord,
)
from omero_annotate_ai.errors import ConnectionFailed, IntegrityError  # noqa: E402
from omero_annotate_ai.rows import Row  # noqa: E402
from omero_annotate_ai.sources.base import UNKNOWN_SIZE  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.fakes import (  # noqa: E402
    FakeImageSource,
    annotate,
    create_set,
    omero_set,
    reopen,
)
from tests.layouts import SIZES, cut_off, letters  # noqa: E402

KEY = Qt.Key
LEFT = Qt.MouseButton.LeftButton
CONTROL = Qt.KeyboardModifier.ControlModifier
SIDE = 160
pytestmark = pytest.mark.napari


@pytest.fixture
def window(window, qapp):
    theme.apply(qapp, "dark")
    window.show()
    return window


def session(number, user="maria", **fields):
    return SessionRecord(id=number, started="2026-12-01T10:00:00", user=user, **fields)


def entry(name="a", n=None, session_id=1, sessions=None, **fields):
    """An outlined image with ``n`` objects, or an open one."""
    row = Row(image_name=name, annotation_id=name, **fields)
    if n is not None:
        row.mark_processed()
        row.n_objects, row.session = n, session_id
    return entry_of(row, sessions or [session(1)], claim_hours=1)


def explore(qtbot, window, ts):
    """The page with its images, once those on screen are there."""
    window.explore(ts)
    page = window.page
    qtbot.waitUntil(lambda: bool(page.entries), timeout=5000)
    qtbot.waitUntil(
        lambda: not page.reader.pending and not page._recount.isActive(), timeout=5000
    )
    return page


def cells(pixels):
    """The scripted user outlines what is bright."""
    return ndimage.label(np.asarray(pixels) > 1000)[0].astype(np.uint16)


def annotate_rest(ts, limit=None):
    ts.annotate(ScriptedAnnotator(cells, limit=limit))


def cell_set(tmp_path, n_images=6, annotated=None, *, cut=False):
    """A set on the fake OMERO with 9 cells per image; image 2 has a speck as well, and
    with ``cut`` image 1 one that its edge cuts off."""
    config, _, omero = omero_set(tmp_path, n_images)
    yy, xx = np.mgrid[:SIDE, :SIDE]
    arrays = {}
    for i in range(1, n_images + 1):
        rng = np.random.default_rng(i)
        plane = rng.integers(90, 110, (SIDE, SIDE)).astype(np.uint16)
        for k in range(9):
            y, x = 28 + 52 * (k // 3), 28 + 52 * (k % 3)
            plane[np.hypot(yy - y, xx - x) < rng.uniform(13, 17)] = 2000
        if i == 2:
            plane[53:55, 53:55] = 2000
        if i == 1 and cut:
            plane[:6, :6] = 2000
        arrays[i] = plane[None, None, None]
    source = FakeImageSource(arrays)
    source.pixel_size = UNKNOWN_SIZE
    ts = create_set(config, source, omero, tmp_path / "home")
    annotate_rest(ts, annotated)
    return ts, source, omero


def objects_shown(qtbot, window, ts):
    """The page with its objects, once all are measured and the visible ones there."""
    window.explore(ts)
    page = window.page
    qtbot.waitUntil(lambda: page.facts is not None, timeout=5000)
    page.show_view(objects=True)
    qtbot.waitUntil(lambda: not page.to_measure, timeout=20000)
    cuts_there(qtbot, page)
    return page


def cuts_there(qtbot, page):
    wall = page.object_wall
    wall.viewport().repaint()  # says which images are in view now

    def there():
        ids = {page.population.entries[u].id for u in wall.visible_units}
        return ids <= set(wall.cuts)

    qtbot.waitUntil(there, timeout=10000)


def centre(wall, index) -> QPoint:
    return wall.rect(index).center() - QPoint(0, wall.verticalScrollBar().value())


def of_image(page, key) -> int:
    """The OMERO image an object is on."""
    return page.population.entry(key).row.image_id


@pytest.fixture
def opened(window, monkeypatch):
    """What the page asks to check: the keywords of each call."""
    calls = []
    monkeypatch.setattr(window, "annotate", lambda ts, **kw: calls.append(kw))
    return calls


def everything_on(omero, home):
    """All that exploring must leave alone: OMERO and the files of the set."""
    files = {
        p: p.read_bytes()
        for p in home.rglob("*")
        if p.is_file() and ".scratch" not in p.parts
    }
    tables = {i: t.to_csv() for i, t in omero.tables.items()}
    history = {i: list(events) for i, events in omero.history.items()}
    uploads = dict(omero.config_text), set(omero.labels), set(omero.rois)
    return tables, *uploads, history, files


class TestState:
    def test_the_states_of_an_image(self):
        claimed = {"claimed_by": f"3@{owner('jonas')}", "claimed_at": now()}
        assert entry(n=4).state == DONE
        assert entry().state == OPEN
        held = entry(**claimed)
        assert (held.state, held.person) == (NOW, "jonas")
        expired = entry(**{**claimed, "claimed_at": "2020-01-01T00:00:00+00:00"})
        assert expired.state == OPEN
        row = Row(image_name="x", annotation_id="x")
        row.mark_excluded(1)
        out = entry_of(row, [session(1)], 1)
        assert (out.state, out.person) == (OUT, "maria")

    def test_by_hand_or_by_a_model(self):
        tool = [session(2, tool="Cellpose 4.0")]
        assert entry(n=1).made == HAND
        assert entry(n=1, session_id=2, sessions=tool).made == MODEL
        proposed = entry(n=1, segmented_with="cellpose4:cpsam")
        assert proposed.made == MODEL_THEN_PERSON

    def test_a_colleagues_work_is_read_from_omero(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "home")
        theirs = reopen_elsewhere(ts, source, omero, tmp_path, "jonas")
        annotate(theirs, limit=1)
        states = [(e.state, e.person) for e in entries_of(read(ts))]
        assert states.count((DONE, "jonas")) == 1

    def test_who_drew_and_who_checked_it(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        (drawn,) = entries_of(read(ts))
        assert second_line(drawn) == f"tester, {drawn.date}"
        theirs = reopen_elsewhere(ts, source, omero, tmp_path, "jonas")
        theirs.save_checked([theirs.rows[0].annotation_id])
        (seen,) = entries_of(read(ts))
        assert second_line(seen) == f"tester, {drawn.date}, checked by jonas"
        assert seen.story.startswith("Checked by jonas on ")
        assert seen.story.endswith(", first drawn by tester")

    def test_an_upload_that_failed_is_said(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        ts = create_set(config, source, omero, tmp_path / "home")
        omero.fail["label"] = 1
        annotate(ts)
        problems = [e.problem for e in entries_of(read(ts))]
        assert sum("simulated label failure" in p for p in problems) == 1

    def test_full_names_and_two_people_with_the_same_one(self):
        rows = [Row(image_name=n, annotation_id=n) for n in "abc"]
        for row in rows:
            row.mark_processed()
            row.session = "abc".index(row.annotation_id) + 1
        sessions = [session(1, "jdb"), session(2, "jdb2"), session(3, "wei")]
        names = {"jdb": "Jonas de Boer", "jdb2": "Jonas de Boer", "wei": "Wei Li"}
        facts = Facts("wei", rows, sessions, 1.0, names)
        assert [e.person for e in entries_of(facts)] == [
            "Jonas de Boer (jdb)", "Jonas de Boer (jdb2)", "Wei Li",
        ]  # fmt: skip


def reopen_elsewhere(ts, source, omero, tmp_path, user):
    """The same set on a colleague's computer."""
    return reopen(ts, source, omero, user=user, home=tmp_path / user)


class TestFilter:
    ENTRIES = (
        entry("a1", 3, well="A1", well_metadata={"Drug": "Taxol", "Dose": "5 nM"}),
        entry("a2", 9, well="A2", well_metadata={"Drug": "Taxol", "Dose": "10 nM"}),
        entry("b1", well="B1", well_metadata={"Drug": "DMSO", "Dose": "5 nM"}),
    )

    def kept(self, **chosen):
        picked = Filter({k.replace("_", ":"): set(v) for k, v in chosen.items()})
        return [e.id for e in self.ENTRIES if picked.keeps(e)]

    def test_values_of_one_facet_add_up_and_facets_narrow(self):
        assert self.kept(well_Drug=["Taxol", "DMSO"]) == ["a1", "a2", "b1"]
        assert self.kept(well_Drug=["Taxol"], well_Dose=["5 nM"]) == ["a1"]
        assert self.kept(State=[OPEN]) == ["b1"]
        assert self.kept(well_Drug=[]) == ["a1", "a2", "b1"]  # none ticked: all

    def test_text_finds_names_and_wells(self):
        assert [e.id for e in self.ENTRIES if Filter(text="A").keeps(e)] == ["a1", "a2"]

    def test_counts_tell_what_a_choice_would_show(self):
        picked = Filter({WELL + "Drug": {"Taxol"}})
        assert picked.counts(self.ENTRIES, WELL + "Dose") == {"5 nM": 1, "10 nM": 1}
        assert picked.counts(self.ENTRIES, WELL + "Drug") == {"DMSO": 1, "Taxol": 2}

    def test_only_facets_that_differ_are_offered(self):
        facets = useful_facets(self.ENTRIES)
        assert WELL + "Drug" in facets and STATE in facets
        assert "Part of the set" not in facets  # all training


class TestOrder:
    def ids(self, groups):
        return [[e.id for e in g.entries] for g in groups]

    def test_by_objects_unknown_last(self):
        entries = [entry("a", 3), entry("b", 9), entry("c")]
        counts = {"a": 3, "b": 9}
        assert self.ids(arrange(entries, "", "Most objects", counts)) == [
            ["b", "a", "c"]
        ]
        assert self.ids(arrange(entries, "", "Fewest objects", counts)) == [
            ["a", "b", "c"]
        ]

    def test_by_date_open_ones_last(self):
        entries = [
            entry("open"),
            entry("old", 1, annotation_updated_at=None),
            entry("new", 1),
        ]
        entries[1].row.annotation_updated_at = "2026-01-01T00:00:00"
        assert self.ids(arrange(entries, "", "Newest first", {})) == [
            ["new", "old", "open"]
        ]
        assert self.ids(arrange(entries, "", "Oldest first", {})) == [
            ["old", "new", "open"]
        ]

    def test_groups_in_the_order_of_their_numbers(self):
        entries = [
            entry(d, well_metadata={"Dose": d} if d else {})
            for d in ("10 nM", "5 nM", "", "0.5 nM")
        ]
        groups = arrange(entries, WELL + "Dose", "Well, name", {})
        assert [g.name for g in groups] == ["0.5 nM", "5 nM", "10 nM", "no Dose"]

    def test_tally_in_words(self):
        entries = [entry("a", 3), entry("b", 9), entry("c")]
        assert tally(entries, {"a": 3, "b": 9}) == (
            "3 images, 2 outlined, 12 objects, 6 per image"
        )
        assert tally(entries[:2], {"a": 1}) == "2 images, 1 object in 1 of them"

    def test_conditions_everybody_outlined(self):
        people = [session(1, "maria"), session(2, "tom")]
        entries = [
            entry(f"{i}", 1, who, people, well_metadata={"Drug": drug})
            for i, (who, drug) in enumerate(((1, "A"), (1, "B"), (2, "A")))
        ]
        shared, every = shared_conditions(entries, WELL + "Drug")
        assert shared == {"A"} and every == {"A", "B"}


class TestStandOut:
    def test_within_its_own_group(self):
        entries, counts = [], {}
        for drug, usual in (("DMSO", 40), ("Taxol", 8)):
            for i in range(8):
                name = f"{drug}{i}"
                counts[name] = usual + i % 3
                entries.append(entry(name, counts[name], well_metadata={"Drug": drug}))
        counts["DMSO0"] = 8  # usual for Taxol, not for DMSO
        assert stand_out(entries, WELL + "Drug", counts) == {
            "DMSO0": "Others here about 41"
        }

    def test_a_run_and_explore_name_the_same_images(self):
        numbers = [100, 101, 99, 100, 102, 98, 160, 40]
        entries = [entry(str(i), n) for i, n in enumerate(numbers)]
        counts = dict(enumerate(numbers))
        found = stand_out(entries, "", {str(i): n for i, n in counts.items()})
        assert found == {"6": "Others about 100", "7": "Others about 100"}
        assert far_more([e.row for e in entries], "") == ["6"]

    def test_a_small_group_is_compared_with_all(self):
        drugs = {str(i): "DMSO" for i in range(6)} | {"6": "Taxol"}
        entries = [
            entry(name, 20 + 70 * (drug == "Taxol"), well_metadata={"Drug": drug})
            for name, drug in drugs.items()
        ]
        counts = {e.id: e.row.n_objects for e in entries}
        assert stand_out(entries, WELL + "Drug", counts) == {"6": "Others about 20"}

    def test_few_images_say_nothing(self):
        counts = {"a": 1, "b": 50, "c": 50, "d": 50}
        assert stand_out([entry(k, v) for k, v in counts.items()], "", counts) == {}


class TestCache:
    def test_outlines_sit_on_the_objects(self):
        mask = np.zeros((1000, 800), np.uint16)
        mask[100:300, 200:400] = 7
        mask[600:900, 500:700] = 9
        thumb = make_thumb(mask.astype(np.uint16), mask)
        assert thumb.shape == (1000, 800) and max(thumb.pixels.shape) == 384
        assert thumb.n_objects == 2
        first = thumb.points[thumb.starts[0] : thumb.starts[1]]
        assert first.min(axis=0).tolist() == [200.5, 100.5]
        assert first.max(axis=0).tolist() == [399.5, 299.5]

    def test_a_narrow_16_bit_range_is_not_black(self):
        pixels = np.random.default_rng(1).integers(500, 560, (64, 64), np.uint16)
        shown = picture(pixels, 384)
        assert shown.min() == 0 and shown.max() == 255

    def test_an_even_image_is_grey(self):
        assert (picture(np.full((64, 64), 700, np.uint16), 384) == 127).all()

    def test_stacks_and_huge_label_values(self):
        mask = np.zeros((3, 20, 20), np.uint32)
        mask[0, 2:6, 2:6], mask[2, 10:15, 10:15] = 4_000_000_000, 5
        thumb = make_thumb(np.ones((3, 20, 20), np.float32), mask)
        assert thumb.n_objects == 2 and len(thumb.starts) == 3

    def test_a_corrected_mask_gets_a_new_thumbnail(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        first, other = ts.rows
        load_thumb(ts, first)
        kept = thumb_path(ts, other)
        load_thumb(ts, other)
        old = thumb_path(ts, first)
        assert old.exists() and kept.exists()
        first.mask_digest = "0" * 64
        load_thumb(ts, first)
        drop_outdated(ts, ts.rows)
        assert not old.exists() and kept.exists()
        assert thumb_path(ts, first).exists()

    def test_a_broken_cache_file_is_made_again(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        path = thumb_path(ts, ts.rows[0])
        path.parent.mkdir(parents=True)
        path.write_bytes(b"half a file")
        assert load_thumb(ts, ts.rows[0]).n_objects == 1

    def test_a_colleagues_mask_comes_from_omero_and_the_folder_stays(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(reopen_elsewhere(ts, source, omero, tmp_path, "jonas"))
        (found,) = entries_of(read(ts))
        assert load_thumb(ts, found.row).n_objects == 1
        assert not mask_path(ts.bundle_dir, found.id).exists()
        assert not input_path(ts.bundle_dir, found.id).exists()

    def test_a_stale_mask_in_the_folder_is_not_shown(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        row = entries_of(read(ts))[0].row
        tifffile.imwrite(
            mask_path(ts.bundle_dir, row.annotation_id), np.zeros((16, 16))
        )
        assert load_thumb(ts, row).n_objects == 1  # the one on OMERO

    @pytest.fixture
    def shared(self, tmp_path):
        """The set as a colleague's computer opens it, and the fake server."""
        config, source, omero = omero_set(tmp_path, n_images=2)
        mine = create_set(config, source, omero, tmp_path / "maria")
        annotate(mine)
        return reopen_elsewhere(mine, source, omero, tmp_path, "tom"), source, omero

    def test_a_colleagues_outlines_come_from_omero_and_leave_no_copy(self, shared):
        ts, _, omero = shared
        before = dict(omero.calls)
        found = load_objects(ts, ts.rows[0])
        assert found.table[0, 0] == 16 * 16
        assert not mask_path(ts.bundle_dir, ts.rows[0].annotation_id).exists()
        assert omero.calls == before  # nothing uploaded, written, claimed or deleted

    def test_a_mask_larger_than_its_image_is_not_read(self, shared):
        ts, _, _ = shared
        path = mask_path(ts.bundle_dir, ts.rows[0].annotation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, np.zeros((4100, 4100), np.uint8), compression="zlib")
        with pytest.raises(IntegrityError):
            load_objects(ts, ts.rows[0])

    def test_read_once_then_from_the_cache(self, shared, monkeypatch):
        ts, source, _ = shared
        first = load_objects(ts, ts.rows[0])
        reads = len(source.reads)
        monkeypatch.setattr(ts.omero_writes, "download_label", None)
        again = load_objects(ts, ts.rows[0])
        assert len(source.reads) == reads
        np.testing.assert_array_equal(again.table, first.table)
        assert again.pixel_size == 0.325 and again.shape == (16, 16)

    def test_changed_outlines_are_measured_again_and_the_old_ones_dropped(self, shared):
        ts, _, _ = shared
        row = ts.rows[0]
        load_objects(ts, row)
        old = objects_path(ts, row)
        row.mask_digest = "another"
        assert objects_path(ts, row) != old
        drop_outdated(ts, ts.rows)
        assert not old.exists()

    def test_a_damaged_cache_file_is_made_again(self, shared):
        ts, _, _ = shared
        first = load_objects(ts, ts.rows[0])
        path = objects_path(ts, ts.rows[0])
        path.write_bytes(b"half a file")
        again = load_objects(ts, ts.rows[0])
        np.testing.assert_array_equal(again.table, first.table)
        assert len(load_cuts(ts, ts.rows[0])) == 1

    def test_an_outdated_local_mask_is_not_measured(self, shared):
        ts, _, _ = shared
        path = mask_path(ts.bundle_dir, ts.rows[0].annotation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        tifffile.imwrite(path, np.zeros((16, 16), np.uint16))
        assert len(load_objects(ts, ts.rows[0]).table) == 1

    def test_the_local_image_is_used_when_it_is_the_annotated_one(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path)
        annotate(ts)
        assert input_path(ts.bundle_dir, ts.rows[0].annotation_id).exists()
        reads = len(source.reads)
        load_objects(ts, ts.rows[0])
        assert len(source.reads) == reads

    @pytest.mark.parametrize(
        "x, y, expected", [(0.5, 0.5, 0.5), (0.5, 0.9, None), (None, None, None)]
    )
    def test_pixel_size(self, shared, x, y, expected, monkeypatch):
        ts, source, _ = shared
        monkeypatch.setattr(source, "pixel_size", (None, y, x))
        assert load_objects(ts, ts.rows[0]).pixel_size == expected

    def test_pixel_size_of_ome_zarr_also_when_the_store_is_out_of_reach(self, tmp_path):
        zarr = pytest.importorskip("zarr")
        from ome_zarr.writer import write_image

        store = tmp_path / "a.zarr"
        write_image(
            np.ones((16, 16), np.uint16),
            zarr.open_group(str(store), mode="w"),
            axes=[{"name": n, "type": "space", "unit": "nanometer"} for n in "yx"],
            scale_factors=(),
            coordinate_transformations=[[{"type": "scale", "scale": [325, 325]}]],
        )
        config = AnnotationConfig(
            name="z", source="zarr", storage="local", zarr={"uris": [store.as_posix()]}
        )
        config.training.train_n, config.training.validate_n = 1, 0
        home = tmp_path / "home"
        ts = TrainingSet.create(config, None, home=home)
        annotate(ts)
        assert load_objects(ts, ts.rows[0]).pixel_size == 0.325
        shutil.rmtree(store)
        shutil.rmtree(objects_path(ts, ts.rows[0]).parent)
        away = TrainingSet.open(ts.bundle_dir, home=home)
        assert load_objects(away, away.rows[0]).pixel_size == pytest.approx(0.325)

    def test_missing_outlines_are_named(self, shared):
        ts, _, omero = shared
        omero.labels.clear()
        with pytest.raises(NotMeasurable, match="neither"):
            load_objects(ts, ts.rows[0])

    def test_cut_outs_survive_the_cache(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path)
        labels = np.zeros((SIDE, SIDE), np.uint16)
        labels[20:60, 20:60], labels[90:150, 90:150] = 1, 2
        labels[5:7, 5:7] = 2  # two contours
        _, cuts = explore_cache.measure_objects(labels, labels)
        explore_cache._make_objects(ts, ts.rows[0], labels, labels)
        back = load_cuts(ts, ts.rows[0])
        assert [len(c.contours) for c in back] == [1, 2]
        for a, b in zip(cuts, back, strict=True):
            np.testing.assert_array_equal(a.pixels, b.pixels)
            for p, q in zip(a.contours, b.contours, strict=True):
                np.testing.assert_array_equal(p, q)

    def test_an_image_without_objects_survives_the_cache(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=1)
        ts = create_set(config, source, omero, tmp_path)
        empty = np.zeros((9, 9), np.uint16)
        explore_cache._make_objects(ts, ts.rows[0], empty, empty)
        assert load_cuts(ts, ts.rows[0]) == []
        assert len(load_objects(ts, ts.rows[0]).table) == 0

    def test_one_download_serves_images_objects_and_counts(self, shared, monkeypatch):
        ts, source, _ = shared
        load_thumb(ts, ts.rows[0])
        reads = len(source.reads)
        monkeypatch.setattr(ts.omero_writes, "download_label", None)
        assert len(load_objects(ts, ts.rows[0]).table) == 1
        assert count_objects(ts, ts.rows[:1]) == []
        assert ts.rows[0].n_objects == 1
        assert len(source.reads) == reads


class TestCounts:
    """An ordinary OMERO table has no object counts, so a colleague's are unknown."""

    @pytest.fixture
    def shared(self, tmp_path):
        """Maria's set of 5 images, 4 outlined, as Ben's computer opens it."""
        ts, source, omero = cell_set(tmp_path, n_images=5, annotated=4)
        return reopen_elsewhere(ts, source, omero, tmp_path, "ben"), source, omero

    def test_a_colleagues_objects_are_counted(self, shared):
        ts, _, omero = shared
        rows = ts.units()
        assert [r.n_objects for r in rows] == [None] * 5
        before = dict(omero.calls)
        while count_objects(ts, rows):
            pass
        counts = {r.image_id: r.n_objects for r in rows if r.processed}
        assert counts == {i: 10 if i == 2 else 9 for i in counts} and len(counts) == 4
        assert [r.n_objects for r in rows if not r.processed] == [None]
        assert {k: n for k, n in omero.calls.items() if k != "read"} == {
            k: n for k, n in before.items() if k != "read"
        }
        assert not mask_path(ts.bundle_dir, rows[0].annotation_id).exists()

    def test_in_short_jobs_and_only_once(self, shared, monkeypatch):
        ts, _, omero = shared
        rows, jobs = ts.units(), 1
        left = count_objects(ts, rows, 1e-9)  # one image at least
        while left:
            before = len(left)
            left, jobs = count_objects(ts, left, 1e-9), jobs + 1
            assert len(left) == before - 1
        assert jobs == 4
        monkeypatch.setattr(omero, "download_label", None)
        again = ts.units()
        assert count_objects(ts, again, 0) == []
        assert [r.n_objects for r in again] == [r.n_objects for r in rows]

    def test_a_corrected_mask_is_counted_again(self, shared):
        ts, _, _ = shared
        row = next(r for r in ts.units() if r.processed)
        count_objects(ts, [row])
        row.n_objects, row.mask_digest = None, "another"
        assert count_objects(ts, [row], 0) == [row]

    def test_missing_outlines_stay_uncounted_and_do_not_stop_the_rest(self, shared):
        ts, _, omero = shared
        rows = [r for r in ts.units() if r.processed]
        del omero.labels[rows[0].label_id]
        left = rows
        while left:
            left = count_objects(ts, left)
        assert [r.n_objects is None for r in rows] == [True, False, False, False]


class TestReader:
    def reader(self, monkeypatch, work):
        """A reader whose jobs the test runs by hand; ``work(kind, row)`` reads."""
        jobs = []
        for kind in explore_reader._READ:
            monkeypatch.setitem(
                explore_reader._READ, kind, lambda ts, row, kind=kind: work(kind, row)
            )
        reader = Reader(SimpleNamespace(is_local=True), lambda *job: jobs.append(job))

        def run():
            fn, done, _ = jobs.pop(0)
            done(fn())

        return reader, jobs, run

    def rows(self, names):
        return [Row(image_name=n, annotation_id=n) for n in names]

    def test_what_was_scrolled_past_is_never_read(self, monkeypatch):
        read = []

        def work(_, row):
            read.append(row.annotation_id)
            time.sleep(explore_cache.SLICE_SECONDS)
            return make_thumb(np.ones((4, 4)), None)

        reader, jobs, run = self.reader(monkeypatch, work)
        reader.want_thumbs(self.rows("abcdef"))
        run()
        reader.want_thumbs(self.rows("xy"))
        while jobs:
            run()
        assert read == ["a", "x", "y"]

    def test_what_is_on_screen_comes_before_measuring(self, monkeypatch):
        read = []

        def work(kind, row):
            read.append((kind, row.annotation_id))
            time.sleep(explore_cache.SLICE_SECONDS)
            return make_thumb(np.ones((4, 4)), None)

        reader, jobs, run = self.reader(monkeypatch, work)
        reader.measure(self.rows("abc"))
        run()
        reader.want_cuts(self.rows("a"))
        reader.want_thumbs(self.rows("x"))
        reader.want_sharp(self.rows("s")[0])
        while jobs:
            run()
        assert read == [
            ("objects", "a"), ("sharp", "s"), ("thumb", "x"), ("cuts", "a"),
            ("objects", "b"), ("objects", "c"),
        ]  # fmt: skip

    def test_one_job_waits_at_most(self, monkeypatch):
        reader, jobs, _ = self.reader(monkeypatch, lambda *_: None)
        for start in range(50):
            reader.want_thumbs(self.rows([f"{start}-{i}" for i in range(20)]))
        assert len(jobs) == 1

    def test_memory_is_bounded(self, monkeypatch):
        thumb = make_thumb(np.ones((4, 4)), None)
        reader, jobs, run = self.reader(monkeypatch, lambda *_: thumb)
        reader.want_thumbs(self.rows([str(i) for i in range(explore_reader.KEEP + 50)]))
        while jobs:
            run()
        assert len(reader._thumbs) == explore_reader.KEEP

    def test_after_closing_nothing_is_read(self, monkeypatch):
        reader, jobs, _ = self.reader(monkeypatch, lambda *_: pytest.fail("read"))
        reader.want_thumbs(self.rows("abc"))
        reader.close()
        fn, done, _ = jobs.pop()
        done(fn())
        reader.want_thumbs(self.rows("abc"))
        assert not jobs


class TestLayout:
    GROUPS = tuple(
        Group(name, tuple(entry(f"{name}{i}") for i in range(n)))
        for name, n in (("a", 5), ("b", 1), ("c", 7))
    )

    def test_every_image_is_found_where_it_is_drawn(self):
        layout = Layout(self.GROUPS, 700, 190)
        assert layout.columns == 3 and layout.count == 13
        assert not layout.rect(4).intersects(layout.rect(5))
        assert list(layout.visible(0, layout.height)) == list(range(13))

    def test_only_rows_on_screen_are_visible(self):
        layout = Layout(self.GROUPS, 700, 190)
        assert list(layout.visible(0, 100)) == [0, 1, 2]

    def test_up_and_down_keep_the_column_across_groups(self):
        layout = Layout(self.GROUPS, 700, 190)
        assert [layout.step(1, n) for n in (1, 2, 3)] == [4, 5, 6]
        assert layout.step(6, -1) == 5 and layout.step(5, -1) == 3
        assert layout.step(12, 1) == 12 and layout.step(2, -1) == 2


class TestSkyline:
    def test_a_click_finds_the_bar(self, qtbot):
        skyline = Skyline()
        qtbot.addWidget(skyline)
        skyline.resize(600, 80)
        skyline.show_groups(TestLayout.GROUPS, {}, {}, {"a1", "c6"})
        slot, index = skyline._slot(), 0
        for number, group in enumerate(TestLayout.GROUPS):
            for _ in group.entries:
                x = skyline._x(index, number, slot) + slot[0] / 2
                assert skyline.index_at(x) == index
                index += 1
        assert skyline.index_at(10_000) == 12
        picked = []
        skyline.picked.connect(picked.append)
        for x in (0, 60, 10_000):  # hidden ones give the nearest that is shown
            skyline._pick(x)
        assert picked == ["a1", "a1", "c6"]

    def test_one_crowded_image_does_not_flatten_the_rest(self, qtbot):
        skyline = Skyline()
        qtbot.addWidget(skyline)
        counts = {str(i): 20 for i in range(30)} | {"x": 5000}
        skyline.show_groups((), counts, {}, set())
        assert skyline.top == 60

    @pytest.mark.parametrize("many", [1, 300])
    def test_images_without_outlines_are_hollow(self, qtbot, qapp, many):
        """An empty bar, not a low one: that would be an image with few objects."""
        theme.apply(qapp, "light")
        skyline = Skyline()
        qtbot.addWidget(skyline)
        skyline.resize(600, 80)
        rows = [entry(str(i), 1 if i == 0 else None) for i in range(1 + many)]
        group = Group("", tuple(rows))
        skyline.show_groups([group], {"0": 1}, {}, {e.id for e in rows})
        picture = skyline.grab().toImage()
        shown = {
            y: picture.pixelColor(int(skyline._slot()[0] * 1.5), y).name()
            for y in range(20, 70)
        }
        muted = [y for y, color in shown.items() if color == theme.LIGHT.muted]
        assert len(muted) == 2 and muted[1] - muted[0] == 9
        assert shown[muted[0] + 4] != theme.LIGHT.muted
        assert picture.pixelColor(0, muted[0] + 4).name() == theme.LIGHT.object


class TestImages:
    @pytest.fixture
    def shared(self, tmp_path):
        """12 images: 5 mine, 4 of a colleague, 1 left out by me, 2 open."""
        config, source, omero = omero_set(tmp_path, n_images=12)
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts, limit=5)
        annotate(reopen_elsewhere(ts, source, omero, tmp_path, "jonas"), limit=4)
        ts.refresh()
        session_ = ts.start_session(batch_size=1)
        session_.exclude(session_.next_batch(), [session_._set.rows[9].annotation_id])
        session_.finish()
        return ts, omero

    def test_it_shows_everything_and_changes_nothing(
        self, qtbot, window, tmp_path, shared
    ):
        ts, omero = shared
        ts.refresh(sessions=True)  # the folder has what colleagues did
        before = everything_on(omero, tmp_path)
        rows = [r.model_copy() for r in ts.rows]
        page = explore(qtbot, window, ts)
        assert page.summary.text().startswith("12 images, 9 outlined, 9 objects")
        assert {e.person for e in page.entries} == {"tester", "jonas", ""}
        for key in (Qt.Key.Key_Right, Qt.Key.Key_Space, Qt.Key.Key_Right):
            qtbot.keyClick(page.image_wall, key)
        qtbot.waitUntil(lambda: bool(page._sharp), timeout=5000)
        page.refresh()
        qtbot.waitUntil(lambda: not page.reader.pending, timeout=5000)
        window.go_home()
        window.io.run(lambda: None, lambda _: None, print).result(5)  # reading is over
        after = everything_on(omero, tmp_path)
        files = before[-1].keys() | after[-1].keys()
        assert [f for f in files if before[-1].get(f) != after[-1].get(f)] == []
        assert after == before
        assert [r.annotation_id for r in ts.rows] == [r.annotation_id for r in rows]

    def test_filtering_by_person(self, qtbot, window, shared):
        page = explore(qtbot, window, shared[0])
        page._fill_filter(PERSON)
        actions = {
            a.text().split("\t")[0]: a for a in page.filters[PERSON].menu().actions()
        }
        assert actions["jonas"].text() == "jonas\t4"
        actions["jonas"].trigger()
        assert [e.person for e in page.image_wall.entries] == ["jonas"] * 4
        assert page.summary.text() == "Showing 4 of 12 images"
        assert "jonas" in page.filters[PERSON].text()
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Escape)
        assert len(page.image_wall.entries) == 12 and page.everything.isHidden()

    def test_enter_checks_the_selection(self, qtbot, window, shared, opened):
        page = explore(qtbot, window, shared[0])
        page._choose(STATE, DONE, True)
        page.image_wall.go(0)
        shift = Qt.KeyboardModifier.ShiftModifier
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Right, shift)
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Right, shift)
        assert page.check.text() == "Check 3 images"
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Return)
        ids = [e.id for e in page.image_wall.entries[:3]]
        (call,) = opened
        assert (call["review"], call["ids"], call["at"]) == (True, ids, None)

    def test_a_set_opened_to_look_at_is_repaired_only_to_check_it(
        self, qtbot, window, tmp_path, shared, monkeypatch
    ):
        """Checking opens the set again for work, and leaving goes back to looking."""
        ts, omero = shared
        calls = self.open_from(monkeypatch, ts, omero)
        annotated = self.annotate_page(monkeypatch)
        window.home, window.conn = tmp_path / "someone", omero.conn()
        before = everything_on(omero, tmp_path)
        window.explore_set(ts.table_id)
        qtbot.waitUntil(lambda: hasattr(window.page, "image_wall"), timeout=5000)
        qtbot.waitUntil(lambda: bool(window.page.entries), timeout=5000)
        page = window.page
        qtbot.waitUntil(lambda: not page.reader.pending, timeout=5000)
        assert everything_on(omero, tmp_path) == before
        page._choose(STATE, DONE, True)
        page.image_wall.go(3)
        chosen = page.image_wall.current_key
        page.check.click()
        qtbot.waitUntil(lambda: bool(annotated), timeout=5000)
        ((opened_for, given),) = annotated
        assert not opened_for.read_only
        back = given.pop("back")
        assert given == {"review": True, "ids": [chosen], "at": None}
        back()
        qtbot.waitUntil(lambda: hasattr(window.page, "image_wall"), timeout=5000)
        qtbot.waitUntil(lambda: bool(window.page.entries), timeout=5000)
        assert calls == [
            (ts.table_id, True), (ts.table_id, False), (ts.table_id, True),
        ]  # fmt: skip
        assert window.page.image_wall.current_key == chosen
        assert window.page.summary.text() == "Showing 9 of 12 images"

    def open_from(self, monkeypatch, ts, omero):
        """Let the window open sets from the fake server; returns what it opens."""
        calls, real = [], TrainingSet.open

        def fake_open(ref, conn, **kwargs):
            calls.append((ref, kwargs["read_only"]))
            extra = {"image_source": ts.image_source, "omero_writes": omero}
            return real(ref, conn, **{**kwargs, **extra})

        monkeypatch.setattr(TrainingSet, "open", staticmethod(fake_open))
        monkeypatch.setattr(
            "omero_annotate_ai.app.account.enter_group_of", lambda conn, ref: None
        )
        return calls

    def annotate_page(self, monkeypatch):
        """In place of the annotate screen: what it was opened with."""
        annotated = []

        class AnnotatePage(QWidget):
            def __init__(self, window, ts, **given):
                super().__init__()
                annotated.append((ts, given))

        module = SimpleNamespace(AnnotatePage=AnnotatePage)
        name = "omero_annotate_ai.app.annotate_page"
        monkeypatch.setitem(sys.modules, name, module)
        return annotated

    @pytest.mark.parametrize("source", ["omero", "zarr"])
    def test_another_login_leaves_the_page_if_it_reads_from_omero(
        self, qtbot, window, tmp_path, source
    ):
        """Also a set kept on this computer: its images came by the old connection."""
        config, images, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, images, omero, tmp_path / "home")
        ts._config.zarr.uris = ["https://example.org/a.zarr"]
        ts._config.source = source
        page = explore(qtbot, window, ts)
        window.set_connection(None, "")
        assert (window.page is page) == (source == "zarr")

    def test_who_may_only_look_cannot_check(
        self, qtbot, window, tmp_path, shared, monkeypatch, opened
    ):
        ts, omero = shared
        omero.owner, omero.writers = "maria", ()
        looking = reopen(ts, ts.image_source, omero, user="ben", home=tmp_path / "ben")
        page = explore(qtbot, window, looking)
        assert not page.check.isEnabled()
        assert "does not let you change it" in page.check.toolTip()
        qtbot.keyClick(page.image_wall, KEY.Key_Return)
        assert opened == []

    def test_the_sets_page_leads_here(self, qtbot, window, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        window.go_home()
        sets = window.page.list
        qtbot.waitUntil(lambda: sets.count() == 1, timeout=5000)
        sets.itemWidget(sets.item(0)).explore.click()
        qtbot.waitUntil(lambda: hasattr(window.page, "image_wall"), timeout=5000)
        assert window.page.ts.read_only and window.page.ts.name == ts.name

    def test_enter_in_the_search_box_does_not_open_an_image(
        self, qtbot, window, shared, opened
    ):
        page = explore(qtbot, window, shared[0])
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Slash)
        qtbot.keyClicks(page.search, "img1")
        assert {e.row.image_name for e in page.image_wall.entries} == {
            "img1",
            "img10",
            "img11",
            "img12",
        }
        qtbot.keyClick(page.search, Qt.Key.Key_Return)
        assert opened == []

    def test_open_images_are_outlined_and_left_out_ones_not_opened(
        self, qtbot, window, shared, opened
    ):
        page = explore(qtbot, window, shared[0])
        page._choose(STATE, OPEN, True)
        page.image_wall.select(set(page.image_wall.keys))
        assert page.check.text() == "Outline 2 images"
        page.check.click()
        assert opened[0]["review"] is False and len(opened[0]["ids"]) == 2
        page._choose(STATE, OPEN, False)
        page._choose(STATE, OUT, True)
        assert len(page.image_wall.entries) == 1 and not page.check.isEnabled()

    def test_with_the_mouse(self, qtbot, window, shared):
        page = explore(qtbot, window, shared[0])
        page._set_group("")
        wall, left = page.image_wall, LEFT

        def at(index):
            return centre(wall, index)

        qtbot.mouseClick(wall.viewport(), left, pos=at(1))
        assert wall.current == 1 and page.check.text() == "Check this image"
        control = CONTROL
        qtbot.mouseClick(wall.viewport(), left, control, at(3))
        assert wall.selected == {wall.entries[1].id, wall.entries[3].id}
        qtbot.mouseClick(wall.viewport(), left, control, at(1))
        assert wall.selected == {wall.entries[3].id}
        bar = page.skyline._x(7, 0, page.skyline._slot()) + 2
        qtbot.mouseClick(page.skyline, left, pos=QPoint(int(bar), 30))
        assert wall.current == 7
        qtbot.mouseDClick(wall.viewport(), left, pos=at(2))
        assert page.previewing

    def test_zooming_keeps_what_is_under_the_pointer(self, qtbot, window, shared):
        page = explore(qtbot, window, shared[0])
        page.toggle_preview()
        qtbot.waitUntil(lambda: bool(page._sharp), timeout=5000)
        preview = page.preview
        point = preview.target().center() + QPointF(60, -40)

        def share():
            box = preview.target()
            return (point - box.topLeft()) / box.width()

        before = share()
        preview.zoom(2.0, point)
        assert (share() - before).manhattanLength() < 1e-6
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Right)  # the next one starts whole
        assert preview._zoom == 1.0

    def test_space_shows_it_larger_and_arrows_go_on(self, qtbot, window, shared):
        page = explore(qtbot, window, shared[0])
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Space)
        assert page.previewing
        assert "1 of 12" in page.details.text()
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Right)
        assert "2 of 12" in page.details.text()
        qtbot.keyClick(page.image_wall, Qt.Key.Key_Escape)
        assert not page.previewing and page.image_wall.current == 1

    def test_names_are_shown_as_typed(self, qtbot, window, tmp_path):
        """Names come from people: no markup from them in the preview."""
        config, source, omero = omero_set(tmp_path, n_images=1)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        ts.rows[0].image_name = "<img src=x>"
        page = explore(qtbot, window, ts)
        page.toggle_preview()
        assert "<img" not in page.details.text()

    def test_a_colleagues_objects_are_counted_from_the_outlines(
        self, qtbot, window, tmp_path
    ):
        """Also of images that are not on screen."""
        ts, source, omero = cell_set(tmp_path, n_images=40)
        ben = reopen_elsewhere(ts, source, omero, tmp_path, "ben")
        assert {r.n_objects for r in ben.rows} == {None}
        window.resize(900, 500)
        page = explore(qtbot, window, ben)
        qtbot.waitUntil(
            lambda: "40 images, 361 objects, 9 per" in page.summary.text(), timeout=9000
        )
        assert len(page.image_wall.on_screen()) < 20
        assert page.skyline._counts[page.entries[-1].id] >= 9

    def test_the_most_objects_first_once_all_are_counted(self, qtbot, window, tmp_path):
        ts, source, omero = cell_set(tmp_path)
        page = explore(
            qtbot, window, reopen_elsewhere(ts, source, omero, tmp_path, "ben")
        )
        page._set_order("Most objects")
        page._show_counts()
        assert page.image_wall.entries[0].row.image_id == 2

    def test_one_unreadable_image_does_not_stop_the_rest(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        config, source, omero = omero_set(tmp_path, n_images=4)
        ts = create_set(config, source, omero, tmp_path / "home")
        read = source.read_plane

        def broken(image, **where):
            if image.image_id == 2:
                raise OSError("gone")
            return read(image, **where)

        monkeypatch.setattr(source, "read_plane", broken)
        page = explore(qtbot, window, ts)
        shown = [page.reader.get(e.id) is not None for e in page.entries]
        assert shown.count(True) == 3
        assert "some of the images" in window.message.text.text()

    def test_a_lost_connection_is_said_once_and_reading_stops(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        config, source, omero = omero_set(tmp_path, n_images=4)
        ts = create_set(config, source, omero, tmp_path / "home")
        page = explore(qtbot, window, ts)
        shutil.rmtree(ts.bundle_dir / ".scratch")

        def lost():
            raise ConnectionFailed("The connection to OMERO was lost")

        monkeypatch.setattr(ts, "ensure_connected", lost)
        page.reader._checked = 0.0
        page.reader.forget([e.id for e in page.entries])
        page._images_scrolled()
        qtbot.waitUntil(lambda: "was lost" in window.message.text.text(), timeout=5000)
        assert not page.reader._busy

    def test_opening_an_image_waits_for_one_thumbnail_only(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        config, source, omero = omero_set(tmp_path, n_images=40)
        ts = create_set(config, source, omero, tmp_path / "home")
        gate, started, read = threading.Event(), threading.Event(), []
        load = explore_reader._READ["thumb"]

        def slow(ts_, row):
            started.set()
            gate.wait(5)
            time.sleep(explore_cache.SLICE_SECONDS)
            read.append(row.annotation_id)
            return load(ts_, row)

        monkeypatch.setitem(explore_reader._READ, "thumb", slow)
        window.explore(ts)
        qtbot.waitUntil(started.is_set, timeout=5000)
        before = []
        window.io.run(lambda: before.append(len(read)), print, print)
        gate.set()
        qtbot.waitUntil(lambda: bool(before), timeout=5000)
        assert before == [1]

    def test_an_answer_after_leaving_is_ignored(self, qtbot, window, shared):
        window.explore(shared[0])
        window.go_home()  # before the set was read
        qtbot.wait(100)
        assert window.message.text.text() == ""


class TestObjects:
    def test_every_object_is_there_and_the_speck_comes_first(
        self, qtbot, window, tmp_path
    ):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        wall = page.object_wall
        assert len(wall.keys) == 6 * 9 + 1
        first = wall.keys[0]
        assert page.population.column("area")[first] == 4
        assert wall.caption(first) == "4 pixels"
        assert page.summary.text() == "55 objects in 6 images"

    def test_whole_objects_come_first_and_the_others_on_request(
        self, qtbot, window, tmp_path
    ):
        """What the edge cuts off is smaller than it was."""
        page = objects_shown(qtbot, window, cell_set(tmp_path, cut=True)[0])
        assert page.kind_button.text().startswith("Whole objects")
        assert page.summary.text() == (
            "55 objects in 6 images, 1 cut off by the edge left out"
        )
        assert page.everything.isHidden()  # nothing was chosen that could be undone
        page._set_kind("all")
        assert page.summary.text() == "56 objects in 6 images"
        page._set_kind("cut")
        assert page.summary.text() == "Showing 1 of 56 objects"
        page.everything.click()
        assert len(page.object_wall.keys) == 56

    def test_the_groups_are_no_result(self, qtbot, window, tmp_path):
        """The heading says what to look at, in the plate's own word, and what may be
        compared stands below it."""
        ts, _, _ = cell_set(tmp_path)
        for i, row in enumerate(ts.rows):
            row.well_metadata = {"Drug": "AB"[i % 2]}
        ts.write_table(ts.rows)
        page = objects_shown(qtbot, window, ts)
        panel = page.panel
        assert panel.compared.text() == "A first look at area, by Drug"
        assert panel.alike.isVisible()
        assert "compare images, not objects" in panel.alike.text()
        assert page.filters["Condition"].text().startswith("Drug")
        page._set_group("")
        assert panel.compared.isHidden() and panel.alike.isHidden()

    def test_left_out_and_open_images_are_not_read(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        ts, _, _ = cell_set(tmp_path, annotated=4)
        ts.rows[0].mark_excluded(1)
        ts.write_table(ts.rows)
        asked, read = [], explore_reader._READ["objects"]

        def load(ts_, row):
            asked.append(row.annotation_id)
            return read(ts_, row)

        monkeypatch.setitem(explore_reader._READ, "objects", load)
        page = objects_shown(qtbot, window, ts)
        assert page.population.images == 3
        assert sorted(asked) == sorted(r.annotation_id for r in ts.rows[1:4])

    def test_an_object_opens_its_image_centred_on_it(
        self, qtbot, window, tmp_path, opened
    ):
        ts = cell_set(tmp_path)[0]
        page = objects_shown(qtbot, window, ts)
        wall = page.object_wall
        assert not page.check.isEnabled()
        qtbot.mouseClick(wall.viewport(), LEFT, pos=centre(wall, 0))
        assert opened == [] and page.check.text() == "Check this image"
        assert "4 pixels" in page.about.text() and "img2" in page.origin.text()
        assert "Others about" in page.origin.text()
        qtbot.keyClick(wall, KEY.Key_Return)
        (call,) = opened
        speck = next(r.annotation_id for r in ts.rows if r.image_id == 2)
        assert call["ids"] == [speck] and call["review"]
        assert call["at"] == {speck: (53.5, 53.5)}

    def test_several_put_aside_are_checked_together(
        self, qtbot, window, tmp_path, opened
    ):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        wall = page.object_wall
        page._set_order("image")
        qtbot.mouseClick(wall.viewport(), LEFT, CONTROL, centre(wall, 1))
        qtbot.mouseClick(wall.viewport(), LEFT, CONTROL, centre(wall, 12))
        assert opened == [] and len(wall.selected) == 2
        assert page.check.text() == "Check 2 images"
        page.check.click()
        assert len(opened[0]["ids"]) == len(opened[0]["at"]) == 2

    def test_all_at_one_scale_and_oversized_ones_say_so(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        wall, people = page.object_wall, page.population
        wide = people.column("cut_w")[wall.order]
        scales = np.array(wall._widths) / wide
        np.testing.assert_allclose(scales, scales[0], rtol=0.05)
        assert wall._reduced.min() == 1
        for _ in range(8):
            qtbot.keyClick(wall, KEY.Key_Plus)
        assert wall._reduced.min() < 1
        assert max(wall._widths) <= wall.LARGEST

    def test_with_the_keyboard(self, qtbot, window, tmp_path, opened):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        wall = page.object_wall
        qtbot.keyClick(wall, KEY.Key_Right)  # nothing was current: the first one
        assert wall.current == 0
        qtbot.keyClick(wall, KEY.Key_Right)
        assert wall.current == 1
        assert "roundness" in page.about.text()
        qtbot.keyClick(wall, KEY.Key_Down)
        assert wall.rect(wall.current).top() > wall.rect(1).top()
        qtbot.keyClick(wall, KEY.Key_End)
        assert wall.current == len(wall.keys) - 1
        assert wall.verticalScrollBar().value() > 0
        qtbot.keyClick(wall, KEY.Key_Space, CONTROL)
        assert wall.selected == {wall.keys[-1]}
        qtbot.keyClick(wall, KEY.Key_Return)
        assert len(opened) == 1

    def test_larger_the_object_is_in_the_middle(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        qtbot.keyClick(page.object_wall, KEY.Key_Home)
        qtbot.keyClick(page.object_wall, KEY.Key_Space)
        qtbot.waitUntil(lambda: bool(page._sharp), timeout=5000)
        preview = page.preview
        mark = preview._mark(preview.target()).center()
        away = mark - QPointF(preview.rect().center())
        assert away.manhattanLength() < 3
        assert preview._zoom > 1
        assert "Object on" in page.details.text()
        assert "1 of 55" in page.details.text()
        qtbot.keyClick(page.object_wall, KEY.Key_Right)
        assert "2 of 55" in page.details.text()

    def test_cut_outs_out_of_view_make_room(self, qtbot, window, tmp_path, monkeypatch):
        monkeypatch.setattr(explore_objects, "CUTS_BYTES", 1)
        page = objects_shown(qtbot, window, cell_set(tmp_path, n_images=12)[0])
        wall = page.object_wall
        page._set_order("image")
        for _ in range(4):
            wall.resize_items(1)
        wall.forget_cuts(list(wall.cuts))
        assert not wall.cuts
        bar = wall.verticalScrollBar()
        for part in (0, 0.5, 1):
            bar.setValue(int(part * bar.maximum()))
            cuts_there(qtbot, page)
        ids = [e.id for e in page.population.entries]
        assert ids[11] in wall.cuts and ids[0] not in wall.cuts

    def test_a_damaged_cut_out_does_not_stop_the_others(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        ts, _, _ = cell_set(tmp_path)
        damaged, asked = ts.rows[0].annotation_id, []

        def load(ts_, row):
            asked.append(row.annotation_id)
            if row.annotation_id == damaged:
                raise ValueError("damaged")
            return load_cuts(ts_, row)

        monkeypatch.setitem(explore_reader._READ, "cuts", load)
        page = objects_shown(qtbot, window, ts)
        qtbot.waitUntil(lambda: len(page.object_wall.cuts) == 6, timeout=5000)
        assert sum(not cuts for cuts in page.object_wall.cuts.values()) == 1
        qtbot.wait(100)
        assert asked.count(damaged) == 1  # not again with every repaint

    def test_images_measured_since_the_last_look_are_added_together(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        """Every time the tables of all images are joined: slow in a large set."""
        monkeypatch.setattr("omero_annotate_ai.app.explore_page.REDRAW_SECONDS", 60.0)
        added = []
        real = Population.add

        def add(self, parts):
            parts = list(parts)
            added.append(len(parts))
            real(self, parts)

        monkeypatch.setattr(Population, "add", add)
        ts, _, _ = cell_set(tmp_path)
        page = objects_shown(qtbot, window, ts)
        # The first is shown at once, the others when all are there.
        assert [n for n in added if n] == [1, 5]
        assert page.population.images == 6


class TestMeasures:
    def test_a_range_narrows_wall_and_charts(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        histograms = page.panel.histograms
        plot = histograms["area"]._plot()
        y, middle = int(plot.center().y()), int(plot.center().x())
        qtbot.mousePress(histograms["area"], LEFT, pos=QPoint(int(plot.left()) + 1, y))
        qtbot.mouseMove(histograms["area"], QPoint(middle, y))
        qtbot.mouseRelease(histograms["area"], LEFT, pos=QPoint(middle, y))
        assert len(page.object_wall.keys) == 1  # only the speck is that small
        assert page.summary.text() == "Showing 1 of 55 objects"
        assert histograms["roundness"].chosen.sum() == 1
        assert histograms["roundness"].counts.sum() == 55
        assert page.check.text() == "Check this image"
        qtbot.keyClick(page.object_wall, KEY.Key_Escape)
        assert len(page.object_wall.keys) == 55

    def test_a_range_with_the_keyboard(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        histogram = page.panel.histograms["area"]
        histogram.setFocus()
        qtbot.keyClick(histogram, KEY.Key_Right)
        assert len(page.object_wall.keys) == 54  # the lowest bin held the speck
        qtbot.keyClick(histogram, KEY.Key_Delete)
        assert len(page.object_wall.keys) == 55

    def test_order_follows_the_measure_in_use(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        page._set_order("high")
        assert page.sort_button.text().startswith("Area, high to low")
        areas = page.population.values("area")[page.object_wall.order]
        assert (np.diff(areas) <= 0).all()
        page.panel.histograms["roundness"].setFocus()
        roundness = page.population.values("roundness")[page.object_wall.order]
        assert (np.diff(roundness) <= 0).all()
        assert page.sort_button.text().startswith("Roundness")

    def test_only_one_person(self, qtbot, window, tmp_path):
        """A row of the chart is a choice in the page's filter."""
        ts, _, _ = cell_set(tmp_path, annotated=3)
        annotate_rest(ts)
        ts._config.sessions[0].user = "maria"
        ts._config.sessions[1].user = "tom"
        page = objects_shown(qtbot, window, ts)
        chart = page.panel.chart
        assert [g.name for g in chart.groups] == ["maria", "tom"]
        qtbot.mouseClick(chart, LEFT, pos=QPoint(40, chart.row + 5))
        people = page.population
        assert {people.entry(i).person for i in page.object_wall.keys} == {"tom"}
        assert [g.name for g in chart.groups] == ["maria", "tom"]  # still compared
        assert page.filters[PERSON].text().startswith("tom")
        page.show_view(objects=False)
        assert {e.person for e in page.image_wall.entries} == {"tom"}

    def test_people_compared_on_the_conditions_they_share(
        self, qtbot, window, tmp_path
    ):
        ts, _, _ = cell_set(tmp_path, annotated=3)
        annotate_rest(ts)
        ts._config.sessions[0].user = "maria"
        ts._config.sessions[1].user = "tom"
        for row, drug in zip(ts.rows, "AABACC", strict=True):
            row.well_metadata = {"Drug": drug}
        ts.write_table(ts.rows)
        page = objects_shown(qtbot, window, ts)
        page._set_group(PERSON)
        only = page.panel.only_shared
        assert only.text() == "Show only the condition all of them outlined"
        only.click()
        people = page.population
        drugs = {people.entry(i).value(WELL + "Drug") for i in page.object_wall.keys}
        assert drugs == {"A"} and only.isHidden()

    def test_people_who_share_no_condition_are_warned_about(
        self, qtbot, window, tmp_path
    ):
        ts, _, _ = cell_set(tmp_path, annotated=3)
        annotate_rest(ts)
        ts._config.sessions[0].user = "maria"
        ts._config.sessions[1].user = "tom"
        for row, drug in zip(ts.rows, "AAABBB", strict=True):
            row.well_metadata = {"Drug": drug}
        ts.write_table(ts.rows)
        page = objects_shown(qtbot, window, ts)
        said = page.panel.fairness
        assert said.text().startswith("Nobody outlined images in both A and B.")
        page._set_group(PERSON)
        assert said.text().startswith("maria and tom outlined no condition in common.")
        assert page.panel.only_shared.isHidden()


class TestTwoViews:
    """One filter and one selection, whichever view is shown."""

    @pytest.fixture
    def screen(self, tmp_path):
        """6 images of cells: A outlined by maria, B by tom."""
        ts, _, _ = cell_set(tmp_path, annotated=3)
        annotate_rest(ts)
        ts._config.sessions[0].user = "maria"
        ts._config.sessions[1].user = "tom"
        for row, drug in zip(ts.rows, "AAABBB", strict=True):
            row.well_metadata = {"Drug": drug}
        ts.write_table(ts.rows)
        return ts

    def test_a_filter_stays_when_switching(self, qtbot, window, screen):
        page = explore(qtbot, window, screen)
        page._choose(WELL + "Drug", "B", True)
        qtbot.keyClick(page.image_wall, KEY.Key_2)
        assert page.object_wall.hasFocus() and page.image_wall.isHidden()
        qtbot.waitUntil(lambda: not page.to_measure, timeout=9000)
        shown = {of_image(page, i) for i in page.object_wall.keys}
        assert shown == {r.image_id for r in screen.rows[3:]}
        assert page.filters["Condition"].text().startswith("B")
        page._choose(PERSON, "maria", True)
        assert page.object_wall.keys == []
        qtbot.keyClick(page.object_wall, KEY.Key_Escape)
        qtbot.keyClick(page.object_wall, KEY.Key_1)
        assert len(page.image_wall.keys) == 6

    def test_the_selection_goes_along(self, qtbot, window, screen):
        page = objects_shown(qtbot, window, screen)
        page.show_view(objects=False)
        wall = page.image_wall
        wall.go(0)
        wall.go(1, extend=True)
        ids = set(wall.selected)
        page.show_view(objects=True)
        chosen = page.object_wall.selected
        assert {page.population.entry(i).id for i in chosen} == ids
        assert len(chosen) == sum(page.counts[i] for i in ids)
        assert page.check.text() == "Check 2 images"
        one = next(iter(chosen))
        page.object_wall.select({one})
        page.show_view(objects=False)
        assert wall.selected == {page.population.entry(one).id}

    def test_images_selected_before_their_objects_are_measured(
        self, qtbot, window, screen
    ):
        page = explore(qtbot, window, screen)
        page.image_wall.select(set(page.image_wall.keys[:2]))
        page.show_view(objects=True)
        assert not page.object_wall.selected
        qtbot.waitUntil(lambda: not page.to_measure, timeout=9000)
        ids = {page.population.entry(i).id for i in page.object_wall.selected}
        assert ids == page.image_wall.selected

    def test_from_brushed_objects_to_their_images(self, qtbot, window, screen, opened):
        page = objects_shown(qtbot, window, screen)
        assert page.their_images.isHidden()
        page._brushed("area", (1.0, 20.0))
        page.their_images.click()
        assert [e.row.image_id for e in page.image_wall.entries] == [2]
        assert page.of_objects.text() == "With chosen objects: 1"
        page.check.click()
        assert list(opened[0]["at"].values()) == [(53.5, 53.5)]
        page.of_objects.click()  # the other images too
        assert len(page.image_wall.keys) == 6 and page.of_objects.isHidden()
        page.show_view(objects=True)
        assert len(page.object_wall.keys) == 1  # the range is still there

    def test_images_that_stand_out_narrow_the_objects(self, qtbot, window, tmp_path):
        ts, _, _ = cell_set(tmp_path)
        page = explore(qtbot, window, ts)
        odd = page.entries[0]
        for e in page.entries:
            e.row.n_objects = 9
        odd.row.n_objects = 90
        page.show_chosen()
        assert page.odd.text() == "1 image stands out"
        page.odd.click()
        page.show_view(objects=True)
        qtbot.waitUntil(lambda: not page.to_measure, timeout=9000)
        assert odd.row.n_objects in (9, 10)  # what was measured counts

    def test_switching_does_not_measure_twice(self, qtbot, window, screen, monkeypatch):
        page = objects_shown(qtbot, window, screen)
        monkeypatch.setitem(
            explore_reader._READ, "objects", lambda *_: pytest.fail("again")
        )
        page.show_view(objects=False)
        page.show_view(objects=True)
        page.refresh()
        qtbot.wait(100)
        qtbot.waitUntil(lambda: not page.reader.pending, timeout=5000)
        assert len(page.object_wall.keys) == 55

    def test_a_refresh_keeps_what_is_chosen(self, qtbot, window, screen):
        page = objects_shown(qtbot, window, screen)
        wall = page.object_wall
        wall.go(5)
        wall.toggle(7)

        def places():
            return {
                (page.population.entry(i).id, int(page.population.position[i]))
                for i in (*wall.selected, wall.current_key)
            }

        before, facts = places(), page.facts
        page.refresh()
        qtbot.waitUntil(lambda: page.facts is not facts, timeout=5000)
        assert places() == before


class TestReading:
    def test_outlines_of_colleagues_and_nothing_written(self, qtbot, window, tmp_path):
        ts, source, omero = cell_set(tmp_path)
        mine = reopen_elsewhere(ts, source, omero, tmp_path, "ben")
        before = everything_on(omero, tmp_path)
        page = objects_shown(qtbot, window, mine)
        assert len(page.population) == 55
        assert not mask_path(mine.bundle_dir, mine.rows[0].annotation_id).exists()
        after = everything_on(omero, tmp_path)
        table = mine.bundle_dir / "tracking_table.csv"
        assert before[-1].pop(table) and after[-1].pop(table)  # refresh writes it
        assert after == before

    def test_what_a_colleague_saved_meanwhile_is_included(
        self, qtbot, window, tmp_path
    ):
        ts, source, omero = cell_set(tmp_path, annotated=2)
        mine = reopen_elsewhere(ts, source, omero, tmp_path, "ben")
        annotate_rest(ts)
        page = objects_shown(qtbot, window, mine)
        assert page.population.images == 6

    def test_an_image_that_cannot_be_read_is_told(self, qtbot, window, tmp_path):
        ts, _, omero = cell_set(tmp_path)
        mask_path(ts.bundle_dir, ts.rows[0].annotation_id).unlink()
        del omero.labels[ts.rows[0].label_id]
        page = objects_shown(qtbot, window, ts)
        assert page.population.images == 5
        text = window.message.text.text()
        assert text.startswith("1 image could not be measured and is not among")
        assert ts.rows[0].image_name in window.message.details

    def test_a_lost_connection_stops_and_can_go_on(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        ts, _, _ = cell_set(tmp_path)

        def lost():
            raise ConnectionFailed("The connection to OMERO was lost.")

        monkeypatch.setattr(ts, "ensure_connected", lost)
        window.explore(ts)
        page = window.page
        page.show_view(objects=True)
        qtbot.waitUntil(lambda: page.retry.isVisible(), timeout=5000)
        assert "lost" in window.message.text.text()
        monkeypatch.undo()
        page.retry.click()
        page._stopped(ConnectionFailed("lost"))  # a read from before the click
        qtbot.waitUntil(lambda: len(page.population) == 55, timeout=20000)
        assert not page.retry.isVisible()

    def test_a_closed_page_leaves_the_worker_free(self, qtbot, window, tmp_path):
        ts, _, _ = cell_set(tmp_path)
        window.explore(ts)
        page = window.page
        page.show_view(objects=True)
        window.go_home()
        done = []
        window.run_io(lambda: 1, done.append, "test")
        qtbot.waitUntil(lambda: done == [1], timeout=5000)
        assert len(page.population) == 0

    def test_coming_back_continues_where_one_was(
        self, qtbot, window, tmp_path, opened, monkeypatch
    ):
        ts, _, _ = cell_set(tmp_path)
        page = objects_shown(qtbot, window, ts)
        page._set_order("low")
        page._choose(STATE, DONE, True)
        wall = page.object_wall
        wall.go(len(wall.keys) - 1)
        number, height = wall.current_key, wall.verticalScrollBar().value()
        place = (page.population.entry(number).id, page.population.position[number])
        qtbot.keyClick(wall, KEY.Key_Return)
        window.show_page(Page())  # the annotate screen
        opened[0]["back"]()
        page = window.page
        qtbot.waitUntil(
            lambda: page.facts is not None and not page.to_measure, timeout=9000
        )
        assert page.view.objects and page.view.object_order == "low"
        people, current = page.population, page.object_wall.current_key
        assert (people.entry(current).id, people.position[current]) == place
        assert abs(page.object_wall.verticalScrollBar().value() - height) <= 1 < height
        assert page.view.filter.chosen[STATE] == {DONE}

    def test_a_set_without_outlines(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path, annotated=0)[0])
        assert page.object_wall.empty_text == "No outlines saved in this set yet."
        assert page.object_wall.keys == []


class TestLook:
    @pytest.mark.parametrize("name", ["dark", "light"])
    def test_every_part_paints(self, qtbot, qapp, window, tmp_path, name):
        theme.apply(qapp, name)
        page = objects_shown(qtbot, window, cell_set(tmp_path)[0])
        page.theme_changed()
        page._brushed("solidity", (0.5, 0.99))
        page.panel.chart.setFocus()
        assert not page.grab().isNull()

    def test_a_long_image_name_does_not_widen_the_window(self, qtbot, window, tmp_path):
        page = objects_shown(qtbot, window, cell_set(tmp_path, n_images=2)[0])
        for e in page.entries:
            e.row.image_name = "plate_7_" * 40
            e.row.well_metadata = {"Compound": "a long name of a compound " * 3}
        page.object_wall.go(0)
        for objects in (True, False):
            page.show_view(objects=objects)
            qtbot.wait(50)
            assert window.width() == 1240 and page.minimumSizeHint().width() <= 1240

    @pytest.mark.parametrize(("width", "height", "size"), SIZES)
    def test_every_button_can_be_reached(
        self, qtbot, window, tmp_path, width, height, size
    ):
        """On a small window and with large letters, with every filter there is."""
        ts, _, _ = cell_set(tmp_path, n_images=6, annotated=2)
        annotate_rest(ts, limit=3)
        ts._config.name = "Organoids of patient 12, brightfield, second batch"
        ts._config.sessions[0].user, ts._config.sessions[1].user = "maria", "tom"
        for row, drug in zip(ts.rows, "ABCABC", strict=True):
            row.well_metadata = {"Compound": f"{drug} 10 µM", "Time": f"{drug} hours"}
        ts.write_table(ts.rows)
        with letters(size):
            window.resize(width, height)
            page = objects_shown(qtbot, window, ts)
            page.window_.say("One image could not be measured.", "details")
            for objects in (True, False):
                page.show_view(objects=objects)
                page._choose(PERSON, "maria", True)
                page.toggle_preview()
                qtbot.wait(50)
                assert cut_off(window) == []
                assert (window.width(), window.height()) == (width, height)
                page.toggle_preview()

    def test_ticks_are_round_and_few(self):
        ticks = explore_objects._ticks
        assert ticks(np.array([5.0, 7000.0]), True) == [10, 100, 1000]
        assert ticks(np.array([-0.4, 63.0]), False) == [0, 20, 40, 60]
        assert 2 <= len(ticks(np.array([0.91, 0.99]), False)) <= 5
        assert 2 <= len(ticks(np.array([400.0, 900.0]), True)) <= 5

    def test_no_model_library(self):
        code = (
            "import sys, omero_annotate_ai.app.explore_page\n"
            "heavy = {'torch', 'micro_sam', 'cellpose', 'stardist', 'tensorflow'}\n"
            "print(sorted(heavy & set(sys.modules)))\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"
