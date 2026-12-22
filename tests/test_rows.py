"""Rows and their one table codec (omero_annotate_ai.rows)."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from omero_annotate_ai.core.annotation_config import SessionRecord
from omero_annotate_ai.errors import UnsupportedTableError
from omero_annotate_ai.planning import ImageIdentity, Unit
from omero_annotate_ai.rows import (
    COLUMNS,
    OMERO_ID_UNSET,
    Row,
    Since,
    apart,
    by_condition,
    by_person,
    keep_local_values,
    last_visit,
    natural,
    new_table_frame,
    progress_summary,
    rows_from_frame,
    rows_to_frame,
    since,
    split_report,
    split_summary,
    unit_noun,
)


def _zarr_row(**fields):
    return Row(
        image_uri="https://h/p.zarr/B/2/0",
        image_name="p_B2_0",
        annotation_id="abc_0_0",
        level=1,
        well="B2",
        field="0",
        well_metadata={"compound": "DMSO"},
        **fields,
    )


@pytest.mark.unit
class TestRow:
    def test_uri_is_derived_from_omero_id(self):
        assert Row(image_id=7, image_name="a", annotation_id="x").image_uri == (
            "omero:image:7"
        )

    def test_zarr_row_has_no_omero_id(self):
        assert _zarr_row().image_id is None

    def test_unit_round_trip(self):
        unit = Unit(
            annotation_id="u1",
            identity=ImageIdentity(
                image_uri="omero:image:3", image_name="i", image_id=3
            ),
            category="test",
            timepoint=1,
            z_start=2,
            z_end=4,
            z_length=3,
            channel=1,
            is_volumetric=True,
            patch=(5, 6, 32, 16),
        )
        row = Row.from_unit(unit)
        assert (row.is_patch, row.patch_width, row.z_slice) == (True, 32, 2)
        assert row.unit() == unit

    def test_mark_processed_keeps_first_time(self):
        row = Row(image_id=1, image_name="a", annotation_id="x")
        row.mark_processed()
        first = row.annotation_created_at
        row.mark_processed()
        assert row.processed and row.annotation_created_at == first
        assert datetime.fromisoformat(first).tzinfo is not None


@pytest.mark.unit
class TestCodec:
    def test_round_trip_keeps_identity_state_and_category(self):
        row = _zarr_row(
            category="test",
            processed=True,
            session=2,
            mask_digest="d",
            input_iscc="ISCC:EEA4XSZUGQ2MXS6B",
            mask_iscc="ISCC:EEA6IF2FC2OREY73",
        )
        row.label_id, row.roi_id = 11, 12
        frame = rows_to_frame([row])
        assert frame.loc[0, "image_id"] == OMERO_ID_UNSET
        assert frame.loc[0, "well_metadata"] == '{"compound": "DMSO"}'
        (again,) = rows_from_frame(frame)
        assert again == row

    def test_row_round_trips_segmented_with_through_the_dataframe(self):
        row = _zarr_row(
            processed=True, segmented_with="stardist:2D_versatile_fluo pmin=1"
        )
        frame = rows_to_frame([row])
        assert frame.loc[0, "segmented_with"] == "stardist:2D_versatile_fluo pmin=1"
        (again,) = rows_from_frame(frame)
        assert again.segmented_with == "stardist:2D_versatile_fluo pmin=1"
        (plain,) = rows_from_frame(rows_to_frame([_zarr_row()]))
        assert plain.segmented_with is None

    def test_old_table_keeps_the_local_segmented_with(self):
        # A table without the column returns rows without it; the local CSV has it.
        local = _zarr_row(mask_digest="d", segmented_with="stardist:x")
        theirs = _zarr_row(mask_digest="d")
        keep_local_values(theirs, local)
        assert theirs.segmented_with == "stardist:x"
        other_mask = _zarr_row(mask_digest="e")
        keep_local_values(other_mask, local)
        assert other_mask.segmented_with is None

    def test_unset_ids_are_zero_on_the_table_and_none_back(self):
        frame = rows_to_frame([Row(image_id=5, image_name="a", annotation_id="x")])
        assert (frame.loc[0, "label_id"], frame.loc[0, "roi_id"]) == (0, 0)
        (again,) = rows_from_frame(frame)
        assert (again.label_id, again.roi_id) == (None, None)

    def test_error_column_only_in_the_local_csv(self, tmp_path):
        row = Row(image_id=5, image_name="a", annotation_id="x", error="boom")
        assert "error" not in rows_to_frame([row]).columns
        path = tmp_path / "t.csv"
        rows_to_frame([row], local=True).to_csv(path, index=False)
        (again,) = rows_from_frame(pd.read_csv(path, keep_default_na=False))
        assert again.error == "boom"
        assert (again.well, again.field, again.well_metadata) == ("", "", {})

    def test_tables_without_annotation_id_are_refused(self):
        frame = pd.DataFrame([{"image_id": 101, "image_name": "img"}])
        with pytest.raises(ValueError, match="0.5.0"):
            rows_from_frame(frame)


@pytest.mark.unit
class TestNamesFromTheTable:
    """Everybody in an OMERO group can write the table; ids become file names."""

    @pytest.mark.parametrize(
        "name", ["../../x", "/tmp/x", "C:\\x", "a/b", "a\\b", "..", "", "a.b", "a\n"]
    )
    def test_an_id_that_leads_out_of_the_folder_is_refused(self, name):
        frame = rows_to_frame([_zarr_row()])
        frame["annotation_id"] = name
        with pytest.raises(UnsupportedTableError, match="not opened"):
            rows_from_frame(frame)

    def test_an_infinite_number_is_none(self):
        frame = rows_to_frame([_zarr_row()]).astype(
            {"label_id": float, "patch_x": float}
        )
        frame["label_id"] = frame["patch_x"] = float("inf")
        [row] = rows_from_frame(frame)
        assert row.label_id is None and row.patch_x == 0


class TestReports:
    def _rows(self):
        return [
            Row(image_id=1, image_name="a", annotation_id="1a", category="training"),
            Row(image_id=1, image_name="a", annotation_id="1b", category="test"),
            Row(
                image_id=2,
                image_name="b",
                annotation_id="2a",
                category="validation",
                processed=True,
            ),
        ]

    def test_progress(self):
        assert progress_summary(self._rows())["completed_units"] == 1

    def test_excluded_units_count_as_done(self):
        rows = self._rows()
        rows[0].label_id = 7
        rows[0].claimed_by = "1@me/host"
        rows[0].mark_excluded(session=3)

        summary = progress_summary(rows)

        assert (summary["completed_units"], summary["excluded_units"]) == (2, 1)
        assert summary["pending_units"] == 1
        (again,) = rows_from_frame(rows_to_frame(rows[:1]))
        assert again.excluded and again.annotation_type == "excluded"
        assert (again.label_id, again.session, again.claimed_by) == (None, 3, "")
        assert not rows[2].excluded  # annotated, not excluded

    def test_split_report_lists_images_in_several_splits(self):
        report = split_report(self._rows(), "image")
        assert report["images"]["spanning_splits"] == ["omero:image:1"]
        assert "1 of 2 images" in split_summary(report)


@pytest.mark.unit
class TestProjectionAndObjectCount:
    def test_round_trip(self):
        row = _zarr_row(projection="focus", n_objects=7)
        (again,) = rows_from_frame(rows_to_frame([row]))
        assert (again.projection, again.n_objects) == ("focus", 7)
        (plain,) = rows_from_frame(rows_to_frame([_zarr_row()]))
        assert (plain.projection, plain.n_objects) == ("", None)

    def test_a_table_without_the_new_columns_still_works(self):
        frame = rows_to_frame([_zarr_row(processed=True)]).drop(
            columns=["projection", "n_objects"]
        )
        (row,) = rows_from_frame(frame)
        assert (row.projection, row.n_objects, row.processed) == ("", None, True)

    def test_unit_of_a_projection_has_no_z_slice(self):
        row = _zarr_row(projection="max", z_start=0, z_end=4, z_length=5)
        assert row.unit().z_slice == -1
        assert row.unit().projection == "max"
        assert Row.from_unit(row.unit()).projection == "max"


NOW = datetime.now(UTC)


def _ago(hours: float) -> str:
    return (NOW - timedelta(hours=hours)).isoformat()


def _session(number: int, user: str = "anna", hours: float = 1, **fields):
    started = (NOW - timedelta(hours=hours)).astimezone()
    return SessionRecord(id=number, user=user, started=started, **fields)


def _unit(number: int, session: int = -1, compound: str = "DMSO", **fields) -> Row:
    done = session > 0
    fields.setdefault("n_objects", 5 if done else None)
    return Row(
        image_id=number,
        image_name=f"img{number}",
        annotation_id=f"{number}_0_0",
        well="B2",
        well_metadata={"compound": compound},
        processed=done,
        session=session,
        annotation_updated_at=_ago(1) if done else None,
        **fields,
    )


@pytest.mark.unit
class TestUnitNoun:
    def test_an_image_annotated_once_is_an_image(self):
        assert unit_noun([_unit(1), _unit(2)]) == "image"
        assert unit_noun([]) == "image"

    def test_several_timepoints_or_patches_are_parts(self):
        second = _unit(1).model_copy(update={"annotation_id": "1_1_0", "timepoint": 1})
        assert unit_noun([_unit(1), second, _unit(2)]) == "part"


@pytest.mark.unit
class TestByCondition:
    def test_images_and_objects_per_value(self):
        rows = [_unit(1, 1), _unit(2), _unit(3, 1, "drug", n_objects=7)]
        dmso, drug = by_condition(rows, "compound")
        assert (dmso.name, dmso.images, dmso.done, dmso.objects) == ("DMSO", 2, 1, 5)
        assert (drug.name, drug.images, drug.done, drug.objects) == ("drug", 1, 1, 7)

    def test_objects_are_unknown_for_a_table_without_the_column(self):
        frame = rows_to_frame([_unit(1, 1), _unit(2)]).drop(columns=["n_objects"])
        (tally,) = by_condition(rows_from_frame(frame), "compound")
        assert (tally.done, tally.objects) == (1, None)

    def test_excluded_images_are_done_without_objects(self):
        rows = [_unit(1, 1), _unit(2)]
        rows[1].mark_excluded(session=1)
        (tally,) = by_condition(rows, "compound")
        assert (tally.done, tally.objects) == (2, 5)

    def test_a_set_without_wells_is_one_line(self):
        rows = [Row(image_id=i, image_name="a", annotation_id=str(i)) for i in (1, 2)]
        (tally,) = by_condition(rows, "")
        assert (tally.name, tally.images) == ("All images", 2)

    def test_sorted_as_people_count(self):
        doses = ["10 µM", "2 µM", "0.5 µM", "DMSO"]
        rows = [_unit(i, compound=dose) for i, dose in enumerate(doses)]
        assert [t.name for t in by_condition(rows, "compound")] == [
            "0.5 µM",
            "2 µM",
            "10 µM",
            "DMSO",
        ]

    def test_a_missing_value_is_named(self):
        assert by_condition([_unit(1, compound="")], "compound")[0].name == (
            "no compound"
        )
        assert by_condition([_unit(1)], "well")[0].name == "B2"


@pytest.mark.unit
class TestByPerson:
    def test_images_and_objects_per_person_most_first(self):
        sessions = [_session(1, "anna"), _session(2, "ben")]
        rows = [_unit(1, 2), _unit(2, 2), _unit(3, 1), _unit(4)]
        ben, anna = by_person(rows, sessions, 6)
        assert (ben.name, ben.done, ben.objects) == ("ben", 2, 10)
        assert (anna.name, anna.done, anna.objects) == ("anna", 1, 5)
        assert abs(ben.last_active - (NOW - timedelta(hours=1))).total_seconds() < 60

    def test_an_expired_claim_is_not_now(self):
        rows = [
            _unit(1, claimed_by="3@ben@lab.org/ab12", claimed_at=_ago(1)),
            _unit(2, claimed_by="3@ben@lab.org/ab12", claimed_at=_ago(7)),
        ]
        (ben,) = by_person(rows, [], 6)
        assert (ben.name, ben.done, ben.now, ben.stale) == ("ben@lab.org", 0, 1, 1)
        assert ben.now_until == NOW + timedelta(hours=5)

    def test_masks_of_a_program_are_not_somebodys_work(self):
        sessions = [_session(1, "anna"), _session(2, "anna", tool="Cellpose 4.2")]
        names = [p.name for p in by_person([_unit(1, 2), _unit(2, 1)], sessions, 6)]
        assert names == ["anna", "Cellpose 4.2"]

    def test_a_session_nobody_recorded(self):
        (person,) = by_person([_unit(1, 9)], [], 6)
        assert (person.name, person.done) == ("unknown", 1)


@pytest.mark.unit
class TestApart:
    sessions = (_session(1, "anna"), _session(2, "ben"))

    def test_two_conditions_by_two_people(self):
        rows = [_unit(i, 1) for i in range(3)]
        rows += [_unit(i, 2, "drug") for i in range(3, 6)]
        assert apart(rows, self.sessions, "compound") == [("DMSO", "drug")]

    def test_one_common_person_is_enough(self):
        rows = [_unit(i, 1) for i in range(3)]
        rows += [_unit(i, 2, "drug") for i in range(3, 6)] + [_unit(7, 1, "drug")]
        assert apart(rows, self.sessions, "compound") == []

    def test_too_few_images_say_nothing(self):
        rows = [_unit(i, 1) for i in range(3)] + [_unit(4, 2, "drug")]
        assert apart(rows, self.sessions, "compound") == []

    def test_two_people_without_a_condition_in_common(self):
        rows = [_unit(i, 1) for i in range(3)]
        rows += [_unit(i, 2, "drug") for i in range(3, 6)]
        both = {"key": "compound", "people": True}
        assert apart(rows, self.sessions, **both) == [("anna", "ben")]
        assert apart([*rows, _unit(7, 1, "drug")], self.sessions, **both) == []

    def test_names_in_the_order_of_their_numbers(self):
        assert sorted(["B10", "10 nM", "B2", "0.5 nM"], key=natural) == [
            "0.5 nM", "10 nM", "B2", "B10",
        ]  # fmt: skip


@pytest.mark.unit
class TestSince:
    def test_what_others_did_after_my_last_session(self):
        sessions = [
            _session(1, "anna", 30, ended=datetime.now() - timedelta(hours=29)),
            _session(2, "ben", 2, note="Skipped the blurry ones"),
            _session(3, "ben", 1, kind="review"),
            _session(4, "chris", 40),
        ]
        rows = [_unit(1, 2), _unit(2, 2), _unit(3, 3), _unit(4, 1), _unit(5, 4)]
        rows[4].annotation_updated_at = _ago(40)
        moment = last_visit(sessions, "anna")
        assert since(rows, sessions, "anna", moment) == [
            Since("ben", 2, 1, "Skipped the blurry ones")
        ]

    def test_never_here(self):
        assert last_visit([_session(1, "ben")], "anna") is None

    def test_old_table_keeps_the_local_count_of_the_same_mask(self):
        local = _zarr_row(mask_digest="d", n_objects=7)
        theirs = _zarr_row(mask_digest="d")
        keep_local_values(theirs, local)
        assert theirs.n_objects == 7
        for other in (
            _zarr_row(mask_digest="e"),
            _zarr_row(mask_digest="d", n_objects=3),
        ):
            before = other.n_objects
            keep_local_values(other, local)
            assert other.n_objects == before

    def test_a_chosen_focus_slice_is_kept_until_the_table_has_one(self):
        local = _zarr_row(projection="focus", z_slice=3)
        pending = _zarr_row(projection="focus", z_slice=-1)
        keep_local_values(pending, local)
        assert pending.z_slice == 3 and pending.unit().z_slice == 3
        theirs = _zarr_row(projection="focus", z_slice=2)
        keep_local_values(theirs, local)
        assert theirs.z_slice == 2

    def test_only_projected_sets_get_columns_older_versions_do_not_know(self):
        """0.6 cannot save to a table with a column it does not know, and refuses
        projected sets, so only those may have one."""
        plain = new_table_frame([_zarr_row(n_objects=2)])
        assert not {"projection", "n_objects"} & set(plain.columns)
        assert "mask_digest" in plain.columns
        projected = new_table_frame([_zarr_row(projection="max")])
        assert list(projected.columns) == list(COLUMNS)
