"""Measuring the objects of a set, and the population made of them."""

import numpy as np
import pytest

from omero_annotate_ai.app import population as pop
from omero_annotate_ai.app.explore_data import PERSON, WELL, entry_of
from omero_annotate_ai.app.population import (
    COLUMNS,
    NotMeasurable,
    Population,
    UnitObjects,
    measure_objects,
)
from omero_annotate_ai.core.annotation_config import SessionRecord
from omero_annotate_ai.rows import Row

pytestmark = pytest.mark.unit

SIDE = 200


def disk(y: float, x: float, radius: float) -> np.ndarray:
    yy, xx = np.mgrid[:SIDE, :SIDE]
    return np.hypot(yy - y, xx - x) < radius


def picture(labels: np.ndarray) -> np.ndarray:
    """Bright objects on a dark, slightly noisy background."""
    noise = np.random.default_rng(0).integers(0, 10, labels.shape)
    return (100 + 400 * (labels > 0) + noise).astype(np.uint16)


def measured(labels: np.ndarray, image: np.ndarray | None = None) -> dict:
    """The one object's measurements by name."""
    table, _ = measure_objects(labels, picture(labels) if image is None else image)
    assert len(table) == 1
    return dict(zip(COLUMNS, table[0].tolist(), strict=True))


def image(i: int, sessions=(), **fields):
    fields = {"image_id": i, "processed": True, "session": 1, **fields}
    row = Row(image_name=f"img{i}", annotation_id=f"a{i}", **fields)
    return entry_of(row, sessions, claim_hours=1)


def objects(size=None, shape=(SIDE, SIDE), **columns) -> UnitObjects:
    """A unit whose objects have these columns, and unremarkable values elsewhere."""
    n = len(next(iter(columns.values())))
    usual = {
        "area": 1000, "roundness": 0.9, "solidity": 0.97, "brightness": 500,
        "contrast": 40, "pieces": 1, "cut_h": 50, "cut_w": 50, "y": 100, "x": 100,
    }  # fmt: skip
    table = np.array(
        [np.broadcast_to(columns.get(c, usual.get(c, 0)), n) for c in COLUMNS],
        np.float32,
    ).T
    return UnitObjects(table, size, shape)


class TestMeasuring:
    def test_a_disk(self):
        mask = disk(100, 90, 20).astype(np.uint16)
        m = measured(mask)
        assert m["area"] == mask.sum()
        assert m["roundness"] > 0.95 and m["solidity"] > 0.95
        assert (m["y"], m["x"]) == pytest.approx((100, 90))
        assert m["pieces"] == 1 and m["edge"] == 0
        assert m["brightness"] == pytest.approx(504.5, abs=1)

    def test_two_cells_in_one_outline_have_a_dent(self):
        pair = (disk(100, 80, 20) | disk(100, 117, 20)).astype(np.uint16)
        m = measured(pair)
        assert m["solidity"] < 0.93
        assert m["roundness"] < 0.8

    def test_a_loose_piece_is_counted(self):
        mask = disk(100, 90, 20).astype(np.uint16)
        mask[60:62, 60:62] = 1
        assert measured(mask)["pieces"] == 2

    def test_a_hole_is_not_a_piece(self):
        mask = (disk(100, 90, 20) & ~disk(100, 90, 5)).astype(np.uint16)
        assert measured(mask)["pieces"] == 1

    def test_contrast_is_about_zero_where_nothing_is(self):
        cell, nothing = disk(60, 60, 20), disk(140, 140, 20)
        labels = np.where(cell, 1, np.where(nothing, 2, 0)).astype(np.uint16)
        table, _ = measure_objects(labels, picture(np.where(cell, 1, 0)))
        on_cell, on_nothing = table[:, COLUMNS.index("contrast")]
        assert on_cell > 80
        assert abs(on_nothing) < 2

    def test_contrast_leaves_out_the_neighbour(self):
        # A touching neighbour is not background: only true background is compared.
        labels = np.zeros((SIDE, SIDE), np.uint16)
        labels[80:120, 60:100], labels[80:120, 100:140] = 1, 2
        table, _ = measure_objects(labels, picture(labels))
        assert (table[:, COLUMNS.index("contrast")] > 80).all()

    def test_touching_the_image_edge(self):
        assert measured(disk(100, 5, 20).astype(np.uint16))["edge"] == 1

    def test_one_pixel(self):
        mask = np.zeros((SIDE, SIDE), np.uint16)
        mask[50, 60] = 7
        m = measured(mask)
        assert m["area"] == 1 and m["solidity"] == 1
        assert 0 < m["roundness"] <= 1

    def test_no_objects(self):
        table, cuts = measure_objects(np.zeros((9, 9), np.uint16), np.ones((9, 9)))
        assert table.shape == (0, len(COLUMNS)) and cuts == []

    def test_labels_far_above_16_bit_without_background(self):
        labels = np.full((20, 20), 3_000_000_000, np.uint32)
        labels[:, 10:] = 3_000_000_005
        table, _ = measure_objects(labels, np.ones((20, 20)))
        assert table[:, 0].tolist() == [200, 200]

    def test_sizes_that_do_not_match_and_volumes_are_refused(self):
        with pytest.raises(NotMeasurable, match="same size"):
            measure_objects(np.zeros((9, 9), np.uint16), np.zeros((9, 8)))
        with pytest.raises(NotMeasurable, match="volume"):
            measure_objects(np.zeros((2, 9, 9), np.uint16), np.zeros((2, 9, 9)))

    def test_a_large_cut_out_is_reduced_but_keeps_its_outline(self):
        labels = disk(100, 100, 80).astype(np.uint16)
        table, (cut,) = measure_objects(labels, picture(labels))
        assert max(cut.pixels.shape) == pop.CUT_MAX
        assert table[0, COLUMNS.index("cut_w")] > pop.CUT_MAX
        (outline,) = cut.contours
        assert np.ptp(outline[:, 0]) == pytest.approx(158, abs=2)  # image pixels


class TestPopulation:
    def test_micrometres_only_when_every_pixel_size_is_known(self):
        people = Population([image(1), image(2)])
        people.add([(0, objects(0.5, area=[400]))])
        assert people.unit_of("area") == "\u00b5m\u00b2"
        assert people.values("area").tolist() == [100]
        people.add([(1, objects(None, area=[400]))])
        assert people.unit_of("area") == "pixels"
        assert people.values("area").tolist() == [400, 400]

    def test_an_image_without_objects_does_not_decide_the_unit(self):
        people = Population([image(1), image(2)])
        people.add([(0, objects(0.5, area=[400])), (1, objects(None, area=[]))])
        assert people.in_micrometres and len(people) == 1 and people.images == 2

    def test_no_object_falls_outside_the_histogram(self):
        people = Population([image(1)])
        rng = np.random.default_rng(1)
        people.add([(0, objects(0.3, area=rng.lognormal(5, 2, 500)))])
        for measure in pop.MEASURES:
            values = people.values(measure.key)
            assert np.histogram(values, people.edges(measure.key))[0].sum() == 500

    def test_a_selection(self):
        people = Population([image(1)])
        people.add(
            [(0, objects(area=[10, 100, 1000], edge=[0, 1, 0], pieces=[1, 1, 2]))]
        )
        assert people.within({"area": (50, 2000)}).tolist() == [False, True, True]
        assert people.within({}, "whole").tolist() == [True, False, True]
        assert people.within({}, "cut").tolist() == [False, True, False]
        assert people.within({"area": (50, 2000)}, "pieces").tolist() == [
            False, False, True,
        ]  # fmt: skip

    def test_groups_by_person_and_by_condition(self):
        sessions = [
            SessionRecord(id=1, started="2026-01-01T00:00:00", user="maria"),
            SessionRecord(id=2, started="2026-01-01T00:00:00", tool="Cellpose 4.0"),
        ]
        people = Population(
            [
                image(1, sessions, session=1, well_metadata={"Drug": "A"}),
                image(2, sessions, session=2, well_metadata={"Drug": "B"}),
                image(3, sessions, session=9, well_metadata={"Drug": "A"}),
            ]
        )
        people.add([(i, objects(area=[10, 20])) for i in range(3)])
        everything = np.ones(len(people), bool)
        by_person = people.groups(PERSON, everything)
        assert [g.name for g in by_person] == ["Cellpose 4.0", "maria", "unknown"]
        drugs = {
            g.name: (int(g.members.sum()), g.images)
            for g in people.groups(WELL + "Drug", everything)
        }
        assert drugs == {"A": (4, 2), "B": (2, 1)}
        only_b = people.of([False, True, False])
        assert [g.name for g in people.groups(WELL + "Drug", only_b)] == ["B"]

    def test_where_an_object_is(self):
        people = Population([image(1)])
        people.add(
            [(0, objects(area=[1, 1], y=[10, 100], x=[190, 50], cut_x=[165, 25]))]
        )
        assert people.centre(0) == (10, 190)
        assert people.box(1) == (0, 25, 50, 50)

    def test_an_object_is_found_again_in_another_population(self):
        people = Population([image(1), image(2), image(3)])
        people.add(
            [(2, objects(area=[1, 2])), (0, objects(area=[3])), (1, objects(area=[]))]
        )
        places = [("a3", 1), ("a1", 0), ("a1", 1), ("a2", 0), ("gone", 0)]
        assert people.numbers(places) == [1, 2, None, None, None]

    @pytest.mark.parametrize(
        "key, value, expected",
        [
            ("area", 1234.4, "1,234 pixels"),
            ("area", 6, "6 pixels"),
            ("contrast", -0.02, "0 %"),
            ("roundness", 0.876, "0.88"),
            ("contrast", float("nan"), "not measured"),
        ],
    )
    def test_numbers_in_words(self, key, value, expected):
        assert Population().text(key, value) == expected


class TestWords:
    def test_every_measure_has_its_unit_or_a_few_words_beside_it(self):
        """ "Solidity" alone says nothing to who never met it."""
        for measure in pop.MEASURES:
            assert measure.brief or Population().unit_of(measure.key)


class TestUnlikeTheOthers:
    def usual(self, n=40, **changes):
        """``n`` ordinary objects; ``changes`` maps a measure to {object: value}."""
        rng = np.random.default_rng(2)
        columns = {
            "area": rng.normal(1000, 60, n),
            "roundness": rng.normal(0.9, 0.02, n),
            "solidity": rng.normal(0.96, 0.008, n),
            "contrast": rng.normal(40, 4, n),
            "pieces": np.ones(n),
            "edge": np.zeros(n),
        }
        for key, values in changes.items():
            for i, value in values.items():
                columns[key][i] = value
        return objects(**columns)

    def test_planted_mistakes_come_first_with_their_reason(self):
        people = Population([image(1)])
        people.add(
            [
                (
                    0,
                    self.usual(
                        area={3: 6}, solidity={7: 0.8}, contrast={9: 0}, pieces={11: 2}
                    ),
                )
            ]
        )
        unlike = people.unlike("")
        score, reason, usual = unlike.score, unlike.reason, unlike.usual
        order = np.argsort(-score)
        assert order[0] == 11 and np.isinf(score[11])
        assert set(order[1:4].tolist()) == {3, 7, 9}
        assert [reason[i] for i in (3, 7, 9)] == ["area", "solidity", "contrast"]
        assert usual[3] == pytest.approx(1000, rel=0.05)
        assert score[order[4]] < 5

    def test_compared_within_its_condition(self):
        # Cells of drug B are four times as large: usual there, unlike in A.
        people = Population(
            [image(i, well_metadata={"Drug": d}) for i, d in ((1, "A"), (2, "B"))]
        )
        large = self.usual()
        large.table[:, 0] *= 4
        people.add([(0, self.usual(area={5: 4000})), (1, large)])
        unlike = people.unlike(WELL + "Drug")
        score = unlike.score
        assert unlike.in_group.all()
        assert np.argmax(score) == 5
        assert score[40:].max() < 5 < score[5]

    def test_an_object_cut_off_by_the_edge_is_not_called_small(self):
        people = Population([image(1)])
        people.add([(0, self.usual(area={5: 100}, edge={5: 1}))])
        unlike = people.unlike("")
        score, reason = unlike.score, unlike.reason
        assert not unlike.in_group.any()  # compared with the whole set
        assert score[5] < 5 and reason[5] != "roundness"

    def test_objects_that_are_all_alike(self):
        people = Population([image(1)])
        people.add([(0, objects(area=np.full(30, 500)))])
        assert people.unlike("").score.max() == 0

    def test_nothing_measured_yet(self):
        unlike = Population([image(1)]).unlike("")
        assert len(unlike.score) == len(unlike.reason) == len(unlike.usual) == 0
