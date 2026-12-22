"""Pure planning of splits, units and extensions (planning.py)."""

import random

import pytest

from omero_annotate_ai.errors import SelectionError
from omero_annotate_ai.planning import (
    CoverageSpec,
    ImageIdentity,
    ImageInfo,
    SplitSpec,
    plan_extension,
    plan_split,
    plan_usable_split,
    rng_for,
    select_indices,
    units_for_image,
)
from omero_annotate_ai.sources.base import ImageMeta

URIS = [f"omero:image:{i}" for i in range(1, 9)]
IMAGES = [ImageInfo(uri=uri) for uri in URIS]
META = ImageMeta(
    "omero:image:1",
    "img",
    size_t=5,
    size_c=1,
    size_z=4,
    size_y=100,
    size_x=120,
    dtype="uint16",
)
IDENTITY = ImageIdentity("omero:image:1", "img", image_id=1)


def _plate_images(conditions: dict[str, int]) -> list[ImageInfo]:
    """Two fields per well; ``conditions`` maps cell line -> number of wells."""
    images = []
    for line, n_wells in conditions.items():
        for w in range(n_wells):
            for field in range(2):
                images.append(
                    ImageInfo(
                        uri=f"omero:image:{line}{w}{field}",
                        plate="1",
                        well=f"{line}{w}",
                        well_metadata={"cell_line": line},
                    )
                )
    return images


@pytest.mark.unit
class TestRngFor:
    def test_same_purpose_same_stream(self):
        assert rng_for(1, "split").random() == rng_for(1, "split").random()

    def test_purposes_and_parts_differ(self):
        draws = {
            rng_for(1, "split").random(),
            rng_for(1, "planes").random(),
            rng_for(1, "planes", "omero:image:2").random(),
            rng_for(2, "split").random(),
        }
        assert len(draws) == 4


@pytest.mark.unit
class TestPlanSplit:
    def test_counts_golden(self):
        plan = plan_split(
            IMAGES, SplitSpec(train_n=3, validate_n=2, test_n=1), rng_for(42, "split")
        )
        assert dict(plan.assignment) == {
            "omero:image:1": "training",
            "omero:image:6": "training",
            "omero:image:2": "training",
            "omero:image:3": "validation",
            "omero:image:8": "validation",
            "omero:image:4": "test",
        }
        assert plan.n_units == 8 and plan.unit_name == "images"

    def test_fractions_golden(self):
        spec = SplitSpec(segment_all=True, validation_fraction=0.25, test_fraction=0.25)
        plan = plan_split(IMAGES, spec, rng_for(42, "split"))
        categories = list(plan.assignment.values())
        assert categories == ["training"] * 4 + ["validation"] * 2 + ["test"] * 2
        assert set(plan.assignment) == set(URIS)

    def test_same_seed_same_plan(self):
        spec = SplitSpec(train_n=2, validate_n=2)
        assert plan_split(IMAGES, spec, rng_for(3, "split")) == plan_split(
            IMAGES, spec, rng_for(3, "split")
        )

    def test_too_many_requested(self):
        with pytest.raises(SelectionError, match="Not enough images"):
            plan_split(IMAGES, SplitSpec(train_n=9), random.Random(0))

    def test_selection_error_is_a_value_error(self):
        with pytest.raises(ValueError):
            plan_split(IMAGES, SplitSpec(train_n=9), random.Random(0))

    def test_well_unit_keeps_fields_together(self):
        images = _plate_images({"A": 3})
        plan = plan_split(
            images,
            SplitSpec(split_unit="well", train_n=2, validate_n=1),
            random.Random(0),
        )
        assert plan.unit_name == "wells" and plan.n_units == 3
        by_well: dict[str, set[str]] = {}
        for image in images:
            by_well.setdefault(image.well or "", set()).add(plan.assignment[image.uri])
        assert all(len(categories) == 1 for categories in by_well.values())

    def test_well_unit_needs_wells(self):
        with pytest.raises(SelectionError, match="split_unit='well'"):
            plan_split(
                IMAGES, SplitSpec(split_unit="well", train_n=1), random.Random(0)
            )

    def test_unknown_stratify_key(self):
        images = _plate_images({"A": 2})
        with pytest.raises(SelectionError, match="treatment"):
            plan_split(
                images,
                SplitSpec(stratify_by=("treatment",), train_n=1),
                random.Random(0),
            )

    def test_stratified_shortfall_is_reported(self):
        images = _plate_images({"A": 3, "B": 1})
        spec = SplitSpec(
            split_unit="well", stratify_by=("cell_line",), train_n=2, validate_n=2
        )
        plan = plan_split(images, spec, random.Random(0))
        message = plan.shortfall_message()
        assert message is not None and "cell_line=B" in message
        assert plan.n_strata == 2

    def test_no_shortfall_message_without_stratify(self):
        plan = plan_split(IMAGES, SplitSpec(train_n=1), random.Random(0))
        assert plan.shortfall_message() is None


def _wells(n_wells: int, fields: int, conditions: int = 1) -> list[ImageInfo]:
    """``fields`` images in each of ``n_wells`` wells, the conditions in turn."""
    return [
        ImageInfo(
            f"omero:image:{w * fields + f + 1}",
            "1",
            f"A{w + 1}",
            {"drug": "abcdef"[w % conditions]},
        )
        for w in range(n_wells)
        for f in range(fields)
    ]


def _sides(images, pairs) -> dict[str, set[str]]:
    """Per well: whether its images are learned from, held out, or both."""
    well_of = {image.uri: image.well for image in images}
    sides: dict[str, set[str]] = {}
    for uri, category in pairs:
        side = "learn" if category == "training" else "hold out"
        sides.setdefault(well_of[uri], set()).add(side)
    return sides


@pytest.mark.unit
class TestWellsApart:
    """Images of one well look alike: with ``split_unit='image'`` a well is not used
    both to learn from and to validate or test, as far as there are enough wells."""

    @pytest.mark.parametrize(
        ("wells", "fields", "conditions", "counts"),
        [
            (12, 9, 3, (20, 5, 5)),
            (24, 9, 3, (20, 5, 5)),
            (12, 9, 1, (20, 5, 5)),
            (4, 9, 1, (27, 1, 1)),  # three wells to learn from are needed in full
            (4, 9, 1, (2, 13, 14)),
        ],
    )
    def test_no_well_is_on_both_sides(self, wells, fields, conditions, counts):
        images = _wells(wells, fields, conditions)
        spec = SplitSpec("image", ("drug",), False, *counts)
        for seed in range(20):
            plan = plan_split(images, spec, rng_for(seed, "split"))
            sides = _sides(images, plan.assignment.items())
            assert all(len(side) == 1 for side in sides.values()), seed
            dealt = list(plan.assignment.values())
            categories = ("training", "validation", "test")
            assert tuple(dealt.count(c) for c in categories) == counts
            assert not plan.shortfalls

    def test_fractions_of_all_images_too(self):
        images = _wells(8, 4, 2)
        spec = SplitSpec(
            stratify_by=("drug",),
            segment_all=True,
            validation_fraction=0.125,
            test_fraction=0.125,
        )
        plan = plan_split(images, spec, rng_for(1, "split"))
        assert len(plan.assignment) == 32
        sides = _sides(images, plan.assignment.items())
        assert all(len(side) == 1 for side in sides.values())

    def test_the_held_out_images_come_from_more_than_one_well(self):
        images = _wells(12, 9)
        plan = plan_split(
            images, SplitSpec(train_n=20, validate_n=5, test_n=5), rng_for(0, "split")
        )
        sides = list(_sides(images, plan.assignment.items()).values())
        assert sides.count({"hold out"}) > 2

    def test_a_seed_that_kept_them_apart_gives_what_it_gave(self):
        """Recorded with version 0.6.1."""
        spec = SplitSpec(stratify_by=("drug",), train_n=3, validate_n=1, test_n=1)
        plan = plan_split(_wells(8, 2, 2), spec, rng_for(0, "split"))
        assert dict(plan.assignment) == {
            "omero:image:13": "training",
            "omero:image:16": "training",
            "omero:image:14": "training",
            "omero:image:4": "validation",
            "omero:image:1": "test",
        }

    def test_every_condition_in_every_split_goes_first(self):
        """One well per condition: it is learned from and tested on."""
        images = _wells(3, 4, 3)
        spec = SplitSpec(stratify_by=("drug",), train_n=6, validate_n=3, test_n=3)
        plan = plan_split(images, spec, rng_for(0, "split"))
        assert not plan.shortfalls
        assert set(plan.assignment) == {image.uri for image in images}

    def test_too_few_wells_share_as_few_images_as_possible(self):
        """10 to learn from and 6 held out in 4 wells of 4: 2 cannot be kept apart."""
        images = _wells(4, 4)
        spec = SplitSpec(train_n=10, validate_n=3, test_n=3)
        for seed in range(20):
            plan = plan_split(images, spec, rng_for(seed, "split"))
            sides = _sides(images, plan.assignment.items())
            well_of = {image.uri: image.well for image in images}
            shared = [
                uri
                for uri, category in plan.assignment.items()
                if category != "training" and "learn" in sides[well_of[uri]]
            ]
            assert len(shared) <= 2, seed

    def test_an_extension_respects_the_wells_in_the_set(self):
        images = _wells(6, 6)
        existing = [(image, "training") for image in images[:2]]  # A1
        existing += [(image, "test") for image in images[6:8]]  # A2
        spec = SplitSpec(train_n=12, validate_n=3, test_n=5)
        for seed in range(20):
            plan = plan_extension(
                existing, spec, lambda: images, rng_for(seed, "extend", 4)
            )
            assert {c: len(uris) for c, uris in plan.picks.items()} == {
                "training": 10,
                "validation": 3,
                "test": 3,
            }
            pairs = [(image.uri, category) for image, category in existing]
            pairs += [(uri, c) for c, uris in plan.picks.items() for uri in uris]
            sides = _sides(images, pairs)
            assert all(len(side) == 1 for side in sides.values()), seed


@pytest.mark.unit
class TestPlanUsableSplit:
    def test_only_chosen_images_are_looked_at_and_replaced(self):
        spec = SplitSpec(train_n=3, validate_n=1)
        asked: list[list[str]] = []

        def unusable(uris):
            asked.append(list(uris))
            return [uri for uri in uris if uri in URIS[:3]]

        plan = plan_usable_split(IMAGES, spec, 42, unusable)
        assert len(plan.assignment) == 4 and not {*plan.assignment} & {*URIS[:3]}
        assert asked[0] == list(
            plan_split(IMAGES, spec, rng_for(42, "split")).assignment
        )
        assert asked[-1] == list(plan.assignment)

    def test_none_left_is_an_error(self):
        with pytest.raises(SelectionError, match="No usable images"):
            plan_usable_split(IMAGES, SplitSpec(segment_all=True), 1, lambda uris: uris)


@pytest.mark.unit
class TestSelectIndices:
    def test_modes(self):
        rng = random.Random(0)
        assert select_indices(4, "all", [0], None, rng) == [0, 1, 2, 3]
        assert select_indices(4, "specific", [1, 3, 9], None, rng) == [1, 3]
        drawn = select_indices(10, "random", [0, 0, 0], None, rng)
        assert len(drawn) == 3 and len(set(drawn)) == 3

    def test_random_never_more_than_available(self):
        assert len(select_indices(2, "random", [], 5, random.Random(0))) == 2


@pytest.mark.unit
class TestUnitsForImage:
    def test_random_planes_golden(self):
        coverage = CoverageSpec(
            channel=0,
            timepoint_mode="random",
            n_timepoints=2,
            z_slice_mode="random",
            n_slices=2,
        )
        units = units_for_image(META, IDENTITY, coverage, "training", seed=7)
        assert [(u.timepoint, u.z_slice) for u in units] == [
            (0, 3),
            (0, 2),
            (4, 3),
            (4, 2),
        ]
        assert [u.annotation_id for u in units] == [
            "4ba674d4_0_3",
            "4ba674d4_0_2",
            "4ba674d4_4_3",
            "4ba674d4_4_2",
        ]

    def test_volume_spans_selected_slices(self):
        coverage = CoverageSpec(channel=1, z_slice_mode="all", three_d=True)
        (unit,) = units_for_image(META, IDENTITY, coverage, "validation", seed=0)
        assert (unit.z_start, unit.z_end, unit.z_length) == (0, 3, 4)
        assert unit.is_volumetric and unit.annotation_id.endswith("_0_3d")
        assert (unit.channel, unit.category, unit.identity.image_id) == (
            1,
            "validation",
            1,
        )

    def test_patches_get_their_own_ids(self):
        def two_patches(shape, rng):
            return [(0, 0), (60, 50)], (50, 60)

        coverage = CoverageSpec(channel=0, patches=two_patches)
        units = units_for_image(META, IDENTITY, coverage, "training", seed=0)
        assert [u.patch for u in units] == [(0, 0, 60, 50), (60, 50, 60, 50)]
        assert [u.annotation_id[-2:] for u in units] == ["_0", "_1"]

    def test_identity_is_copied_to_every_unit(self):
        identity = ImageIdentity(
            "omero:image:1",
            "img",
            image_id=1,
            well="B2",
            field="0",
            well_metadata={"k": "v"},
        )
        (unit,) = units_for_image(
            META, identity, CoverageSpec(channel=0), "test", seed=0
        )
        assert (
            unit.identity.well,
            unit.identity.field,
            dict(unit.identity.well_metadata),
        ) == (
            "B2",
            "0",
            {"k": "v"},
        )


@pytest.mark.unit
class TestPlanExtension:
    @staticmethod
    def _spec(**counts):
        return SplitSpec(**counts)

    @staticmethod
    def _existing(pairs):
        return [(ImageInfo(uri=uri), category) for uri, category in pairs]

    def test_golden(self):
        plan = plan_extension(
            self._existing([("omero:image:1", "training")]),
            self._spec(train_n=3, validate_n=1),
            lambda: IMAGES,
            rng_for(7, "extend", 1),
        )
        assert dict(plan.picks) == {
            "training": ("omero:image:5", "omero:image:6"),
            "validation": ("omero:image:8",),
        }
        assert not plan.shortfalls

    def test_nothing_missing_does_not_list_images(self):
        def no_listing():
            raise AssertionError("images listed although nothing is missing")

        plan = plan_extension(
            self._existing([("omero:image:1", "training")]),
            self._spec(train_n=1),
            no_listing,
            random.Random(0),
        )
        assert not plan.picks

    def test_shortfall_when_images_run_out(self):
        plan = plan_extension(
            [], self._spec(train_n=5), lambda: IMAGES[:2], random.Random(0)
        )
        assert plan.shortfalls == {"training": (2, 5)}

    def test_never_reuses_images_in_the_set(self):
        existing = self._existing([(uri, "training") for uri in URIS[:6]])
        plan = plan_extension(
            existing, self._spec(train_n=6, test_n=2), lambda: IMAGES, random.Random(0)
        )
        assert set(plan.picks["test"]) == set(URIS[6:])


@pytest.mark.unit
class TestPlanExtensionByWell:
    """With ``split_unit='well'`` counts are wells, and wells are added whole."""

    @staticmethod
    def _well_of(images):
        return {image.uri: image.well for image in images}

    def test_new_wells_are_added_whole_and_keep_one_split(self):
        images = _plate_images({"A": 6})  # wells A0..A5, two fields each
        existing = [(i, "training") for i in images[:4]]  # A0, A1
        spec = SplitSpec(split_unit="well", train_n=3, validate_n=1, test_n=1)

        plan = plan_extension(existing, spec, lambda: images, random.Random(0))

        well_of = self._well_of(images)
        splits: dict[str, set[str]] = {}
        for uri, category in existing:
            splits.setdefault(uri.well, set()).add(category)
        for category, uris in plan.picks.items():
            for uri in uris:
                splits.setdefault(well_of[uri], set()).add(category)
        assert all(len(categories) == 1 for categories in splits.values())
        new_wells = {well_of[u] for uris in plan.picks.values() for u in uris}
        assert len(new_wells) == 3  # 1 training + 1 validation + 1 test well
        added = [u for uris in plan.picks.values() for u in uris]
        assert len(added) == 6  # both fields of every new well
        assert not plan.shortfalls

    def test_counts_are_wells_not_images(self):
        images = _plate_images({"A": 3})
        existing = [(i, "training") for i in images[:4]]  # 2 wells, 4 images
        spec = SplitSpec(split_unit="well", train_n=2)

        plan = plan_extension(existing, spec, lambda: images, random.Random(0))

        assert not plan.picks  # 2 training wells already

    def test_wells_already_in_the_set_are_never_moved(self):
        """Asking for test wells when every free well is used is a shortfall, not
        a well taken from training."""
        images = _plate_images({"A": 2})
        existing = [(i, "training") for i in images]
        spec = SplitSpec(split_unit="well", train_n=2, test_n=1)

        plan = plan_extension(existing, spec, lambda: images, random.Random(0))

        assert not plan.picks.get("test")
        assert plan.shortfalls == {"test": (0, 1)}
        assert any("wells" in warning for warning in plan.warnings())

    def test_stratified_extension_fills_conditions_missing_a_split(self):
        images = _plate_images({"A": 3, "B": 3})
        # A already has a test well, B has none: the new test well goes to B.
        existing = [(i, "training") for i in images if i.well in ("A0", "B0")] + [
            (i, "test") for i in images if i.well == "A1"
        ]
        spec = SplitSpec(
            split_unit="well",
            stratify_by=("cell_line",),
            train_n=2,
            test_n=2,
        )

        for seed in range(5):
            plan = plan_extension(existing, spec, lambda: images, random.Random(seed))
            test_wells = {self._well_of(images)[u] for u in plan.picks["test"]}
            assert len(test_wells) == 1
            assert next(iter(test_wells)).startswith("B")
            assert not plan.strata_missing

    def test_conditions_that_cannot_get_a_split_are_reported(self):
        images = _plate_images({"A": 1, "B": 2})
        existing = [(i, "training") for i in images if i.well in ("A0", "B0")]
        spec = SplitSpec(
            split_unit="well", stratify_by=("cell_line",), train_n=2, test_n=1
        )

        plan = plan_extension(existing, spec, lambda: images, random.Random(0))

        assert plan.strata_missing == {"cell_line=A": ("test",)}
