"""The images of a set to be: the draw, what is said about it, and the plate map."""

import pytest

pytest.importorskip("qtpy")

from omero_annotate_ai.app.pick import (  # noqa: E402
    Pick,
    PickView,
    Tally,
    one_of_each,
    per_condition,
    pick_images,
    remarks,
)
from omero_annotate_ai.errors import SelectionError  # noqa: E402
from omero_annotate_ai.planning import (  # noqa: E402
    ImageInfo,
    SplitPlan,
    SplitSpec,
    plan_split,
    rng_for,
)

pytestmark = pytest.mark.napari

DRUGS = ("DMSO", "Drug A", "Drug B", "Drug C")


def plate(n_wells=96, fields=4, plate_id="7") -> list[ImageInfo]:
    return [
        ImageInfo(
            f"omero:image:{plate_id}{w * fields + f:04}",
            plate_id,
            f"{'ABCDEFGH'[w // 12]}{w % 12 + 1}",
            {"Drug": DRUGS[w % 4]},
        )
        for w in range(n_wells)
        for f in range(fields)
    ]


def fixed(images, categories) -> Pick:
    """A pick made by hand: a category per image, None for not picked."""
    assignment = {i.uri: c for i, c in zip(images, categories, strict=True) if c}
    return Pick(0, SplitPlan(assignment, len(images), "images", 1, {}), 0)


class TestPickImages:
    SPEC = SplitSpec(stratify_by=("Drug",), train_n=20, validate_n=5, test_n=5)

    @pytest.mark.parametrize("seed", range(10))
    def test_no_well_is_both_learned_from_and_tested(self, seed):
        images = plate()
        pick = pick_images(images, self.SPEC, seed * 1000)
        assert pick.shared == 0
        wells = {i.uri: i.well for i in images}
        learned = {wells[u] for u, c in pick.plan.assignment.items() if c == "training"}
        tested = {wells[u] for u, c in pick.plan.assignment.items() if c != "training"}
        assert len(pick.plan.assignment) == 30 and not learned & tested

    def test_the_seed_gives_the_same_images_in_the_core(self):
        images = plate()
        pick = pick_images(images, self.SPEC, 5)
        again = plan_split(images, self.SPEC, rng_for(pick.seed, "split"))
        assert again.assignment == pick.plan.assignment

    def test_too_few_wells_keeps_the_best_draw_and_counts(self):
        # Two drugs have one well, which is learned from and tested on.
        images = plate(n_wells=6)
        spec = SplitSpec(stratify_by=("Drug",), train_n=9, validate_n=3, test_n=3)
        draws = [pick_images(images, spec, seed, draws=1).shared for seed in range(40)]
        assert pick_images(images, spec, 0).shared == min(draws) > 0
        assert max(draws) > min(draws)

    def test_a_large_seed_is_the_seed_of_the_set(self):
        images = plate()
        pick = pick_images(images, self.SPEC, 3_000_000_000, draws=1)
        assert pick.seed == 3_000_000_000
        again = plan_split(images, self.SPEC, rng_for(3_000_000_000, "split"))
        assert again.assignment == pick.plan.assignment

    def test_equal_well_names_on_two_plates_are_two_wells(self):
        images = [*plate(1, 1, "7"), *plate(1, 1, "8")]
        assert pick_images(images, SplitSpec(train_n=1, test_n=1), 0).shared == 0

    def test_too_many_images_asked(self):
        with pytest.raises(SelectionError):
            pick_images(plate(1, 1), SplitSpec(train_n=5), 0)

    def test_a_look_at_every_condition_first(self):
        images = plate(n_wells=8, fields=2)
        pick = pick_images(images, SplitSpec(stratify_by=("Drug",), train_n=8), 0)
        order = [i.well_metadata["Drug"] for i in one_of_each(images, pick, ["Drug"])]
        assert len(order) == 8
        assert set(order[:4]) == set(order[4:]) == set(DRUGS)


class TestWords:
    def test_every_condition_is_counted_also_when_left_out(self):
        images = plate(n_wells=4, fields=2)
        # DMSO: learned from and tested on; Drug A: learned from only; others: nothing
        pick = fixed(images, ["training", "test", "training", None, *[None] * 4])
        found = per_condition(images, pick, ["Drug"])
        assert list(found) == list(DRUGS)
        assert found["DMSO"] == Tally(1, 1) and found["Drug B"] == Tally(0, 0)
        assert remarks(images, pick, found) == [
            "Too few images to learn from Drug B and Drug C.",
            "Too few images to test on Drug A, Drug B and Drug C.",
            "No well is used both to learn from and to test.",
        ]

    def test_a_shared_well_is_admitted(self):
        images = plate(n_wells=1, fields=3)
        pick = pick_images(images, SplitSpec(train_n=1, validate_n=1, test_n=1), 0)
        (said,) = remarks(images, pick, {})
        assert said.startswith("2 of the 2 test images come from a well")
        assert "Fewer images" not in said  # there is one well: that changes nothing

    def test_a_single_test_image(self):
        images = plate(n_wells=1, fields=3)
        pick = pick_images(images, SplitSpec(train_n=1, test_n=1), 0)
        (said,) = remarks(images, pick, {})
        assert said.startswith("The test image comes from a well")

    def test_missing_values_and_many_conditions(self):
        images = [ImageInfo(f"omero:image:{i}", "7", f"A{i + 1}") for i in range(5)]
        pick = fixed(images, ["training", *[None] * 4])
        assert list(per_condition(images, pick, ["Drug"])) == ["no Drug"]
        assert per_condition(images, pick, ["well"]) == {}
        assert per_condition(images, pick, []) == {}


class TestPickView:
    def show(self, qtbot, images, keys=("Drug",)) -> PickView:
        view = PickView()
        qtbot.addWidget(view)
        view.resize(440, view.height())
        pick = pick_images(images, SplitSpec(train_n=6, test_n=3), 0)
        view.show_pick(images, pick, keys, per_condition(images, pick, keys))
        view.grab()  # paints without a problem
        return view

    @pytest.mark.parametrize("n_plates", [1, 2, 5, 20])
    def test_the_wells_of_every_plate_fit(self, qtbot, n_plates):
        images = [i for p in range(n_plates) for i in plate(plate_id=str(p + 1))]
        view = self.show(qtbot, images)
        dots = view.dots()
        assert len(dots) == 96 * n_plates
        spots = {(round(d.center.x(), 2), round(d.center.y(), 2)) for d in dots}
        assert len(spots) == len(dots)
        for dot in dots:
            assert dot.center.x() - dot.radius >= 0
            assert dot.center.x() + dot.radius <= PickView.MAP_WIDTH
            assert dot.center.y() + dot.radius <= view.height() - view.legend

    def test_a_well_says_what_it_is_used_for(self, qtbot):
        view = self.show(qtbot, plate(n_wells=4, fields=3))
        words = [dot.words for dot in view.dots()]
        assert words[0].startswith("A1, DMSO: ")
        assert sum(dot.tally.learn for dot in view.dots()) == 6
        assert "Drug A: " in view.accessibleName()
