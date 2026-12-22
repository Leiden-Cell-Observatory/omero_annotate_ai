"""TrainingSet: create, open, extend, sessions and notes, external tools (fakes only)."""

import dataclasses
import errno
import gc
import json

import numpy as np
import pandas as pd
import pytest
import tifffile
from bioimage_annotation_schema import datamodel as bas

from omero_annotate_ai.bundle import Accepted, input_path, mask_path, write_mask
from omero_annotate_ai.core.annotation_config import AnnotationConfig
from omero_annotate_ai.errors import (
    ConfigError,
    NoWriteAccess,
    SelectionError,
    SetInUse,
    UnsupportedTableError,
    WrongServer,
)
from omero_annotate_ai.trainingset import TrainingSet, summarize
from tests.fakes import (
    FakeImageSource,
    annotate,
    another_program,
    create_set,
    omero_set,
    reopen,
)

pytestmark = pytest.mark.unit


def new(tmp_path, n_images=3, **kwargs):
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    return create_set(config, source, omero, tmp_path / "home", **kwargs), source, omero


class TestCreate:
    def test_a_planned_set_is_nowhere_until_it_is_tracked(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        ts = TrainingSet.plan(
            config,
            omero.conn(),
            home=tmp_path / "home",
            image_source=source,
            omero_writes=omero,
            images=[source.get_image(i) for i in source.arrays],
        )
        assert len(ts.rows) == 3 and ts.table_id is None
        assert omero.tables == {} and not (tmp_path / "home").exists()
        ts.start_tracking()
        assert len(omero.tables[ts.table_id]) == 3
        assert (ts.bundle_dir / "tracking_table.csv").exists()

    def test_records_the_omero_server(self, tmp_path):
        ts, _, _ = new(tmp_path)
        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        assert saved.omero_server is not None
        assert saved.omero_server.host == "fake.omero:4064"

    def test_omero_server_is_not_taken_from_an_earlier_set(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        config.omero_server = bas.OmeroServer(host="old.example.org:4064")
        ts = create_set(config, source, omero, tmp_path / "home")
        assert ts._config.omero_server.host == "fake.omero:4064"

    def test_web_url_of_the_template_is_kept(self, tmp_path):
        # The connection gives host and database; the webclient address only the
        # template can give.
        config, source, omero = omero_set(tmp_path)
        config.omero_server = bas.OmeroServer(
            host="fake.omero", web_url="https://fake.omero/webclient/"
        )
        ts = create_set(config, source, omero, tmp_path / "home")
        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        assert saved.omero_server.host == "fake.omero:4064"
        assert saved.omero_server.web_url == "https://fake.omero/webclient/"

    def test_web_url_of_another_server_is_dropped(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        config.omero_server = bas.OmeroServer(
            host="old.example.org:4064", web_url="https://old.example.org/webclient/"
        )
        ts = create_set(config, source, omero, tmp_path / "home")
        assert ts._config.omero_server.web_url is None

    def test_omero_set_gets_table_folder_and_published_config(self, tmp_path):
        ts, _, omero = new(tmp_path)

        assert ts.table_id in omero.tables
        assert ts.bundle_dir == (
            tmp_path / "home" / "fake.omero-4064" / f"{ts.table_id}_fake_set"
        )
        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        assert saved.identity.table_id == ts.table_id
        assert saved.split.seed is not None
        assert omero.configs == [ts.table_id]
        assert len(pd.read_csv(ts.bundle_dir / "tracking_table.csv")) == 3

    def test_the_callers_config_is_not_changed(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "home")
        assert config.identity.table_id is None
        changed = ts.config
        changed.name = "other"
        assert ts.name == "fake_set"

    def test_a_config_of_an_existing_set_is_refused(self, tmp_path):
        ts, source, omero = new(tmp_path)
        with pytest.raises(ConfigError, match="open"):
            create_set(ts.config, source, omero, tmp_path / "home")

    def test_local_set_keeps_everything_in_its_folder(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")

        assert ts.table_id is None and omero.tables == {}
        assert ts.bundle_dir.parent == tmp_path / "home" / "local"
        assert annotate(ts) == 2
        again = TrainingSet.open(ts.bundle_dir, image_source=source)
        assert all(r.processed for r in again.rows)


class TestOpen:
    def test_fills_in_a_missing_omero_server(self, tmp_path):
        ts, source, omero = new(tmp_path)
        ts._config.omero_server = None  # a set made before the server was recorded
        ts.save_config()

        reopen(ts, source, omero)
        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        assert saved.omero_server is not None
        assert saved.omero_server.host == "fake.omero:4064"

    def test_by_table_id_uses_the_local_copy(self, tmp_path):
        ts, source, omero = new(tmp_path)
        again = reopen(ts, source, omero)
        assert again.bundle_dir == ts.bundle_dir
        assert [r.annotation_id for r in again.rows] == [
            r.annotation_id for r in ts.rows
        ]

    def test_by_table_id_without_a_local_copy_uses_the_omero_config(self, tmp_path):
        ts, source, omero = new(tmp_path)
        elsewhere = TrainingSet.open(
            ts.table_id,
            omero.conn(),
            home=tmp_path / "other_home",
            image_source=source,
            omero_writes=omero,
        )
        assert elsewhere.name == ts.name
        assert elsewhere.bundle_dir.is_relative_to(tmp_path / "other_home")

    def test_local_set_opens_from_its_folder_without_a_connection(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)

        offline = TrainingSet.open(ts.bundle_dir)  # no conn, no image source

        assert all(r.processed for r in offline.rows)
        offline.set_session_note(offline.config.sessions[-1].id, "checked offline")
        with pytest.raises(ValueError, match="OMERO connection is required"):
            offline.prepare_item(offline.rows[0])

    def test_a_session_left_open_becomes_interrupted(self, tmp_path):
        ts, source, omero = new(tmp_path)
        session = ts.start_session()
        batch = session.next_batch()
        path = batch.mask_dir / "seg_00000.tif"
        tifffile.imwrite(path, np.ones(batch.items[0].pixels.shape, np.uint16))
        session.commit(batch, {batch.items[0].annotation_id: path})
        session.exclude(batch, [batch.items[1].annotation_id])  # not "annotated"
        # the kernel dies here: finish() is never called

        again = reopen(ts, source, omero)

        record = again.config.sessions[-1]
        assert (record.status, record.n_annotated) == ("interrupted", 1)

    def test_embeddings_a_crash_left_are_removed_and_masks_are_not(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=2)
        ts = create_set(config, source, omero, tmp_path / "home")
        session = ts.start_session(batch_size=1)
        batch = session.next_batch()
        embeddings = [session.scratch / "a.zarr", batch.embedding_dir]
        for folder in embeddings:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "0").write_bytes(b"features")
        mask = batch.mask_dir / "seg_00000.tif"
        mask.write_bytes(b"outlines")

        reopen(ts, source, omero)

        assert not any(folder.exists() for folder in embeddings)
        assert not embeddings[0].parent.exists() and mask.exists()


class TestOpenOnTheRightServer:
    """An image or table ID means something else on another OMERO server."""

    @staticmethod
    def server(omero, host, uuid=None):
        conn = omero.conn()
        conn.host = host
        conn.getConfigService.return_value.getDatabaseUuid.return_value = uuid
        return conn

    def made_on(self, conn, tmp_path, storage="omero"):
        config, source, omero = omero_set(tmp_path)
        config.storage = storage
        ts = TrainingSet.create(
            config,
            conn(omero),
            home=tmp_path / "home",
            image_source=source,
            omero_writes=omero,
            images=[source.get_image(i) for i in sorted(source.arrays)],
        )

        def open_on(conn, ref=ts.bundle_dir, images=source):
            return TrainingSet.open(
                ref,
                conn,
                home=tmp_path / "home",
                image_source=images,
                omero_writes=omero,
            )

        return ts, omero, open_on

    @pytest.mark.parametrize("storage", ["omero", "local"])
    @pytest.mark.parametrize("uuids", [("uuid-a", "uuid-b"), (None, None)])
    def test_another_server_is_refused_and_the_right_one_named(
        self, tmp_path, storage, uuids
    ):
        ts, omero, open_on = self.made_on(
            lambda omero: self.server(omero, "a.org", uuids[0]), tmp_path, storage
        )
        with pytest.raises(WrongServer, match="belongs to .* a.org:4064") as error:
            open_on(self.server(omero, "b.org", uuids[1]))
        assert error.value.host == "a.org:4064"
        assert open_on(self.server(omero, "a.org", uuids[0])).name == ts.name

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_one_server_under_two_names_is_the_same(self, tmp_path, storage):
        ts, omero, open_on = self.made_on(
            lambda omero: self.server(omero, "localhost", "uuid-a"), tmp_path, storage
        )
        again = open_on(self.server(omero, "127.0.0.1", "uuid-a"))
        assert again.bundle_dir == ts.bundle_dir

    @pytest.mark.parametrize("name", ["somebody's set", None])
    def test_a_folder_of_the_server_that_was_at_this_address_is_no_copy(
        self, tmp_path, name
    ):
        """A test server made anew counts its tables from 1 again."""
        ts, omero, open_on = self.made_on(
            lambda omero: self.server(omero, "localhost", "uuid-old"), tmp_path
        )
        theirs = ts.config
        theirs.name = name or ts.name
        theirs.omero_server.database_uuid = "uuid-new"
        omero.config_text[ts.table_id] = theirs.to_yaml()
        opened = open_on(self.server(omero, "localhost", "uuid-new"), ts.table_id)
        assert opened.name == theirs.name
        assert opened.bundle_dir != ts.bundle_dir
        again = open_on(self.server(omero, "localhost", "uuid-new"), ts.table_id)
        assert again.bundle_dir == opened.bundle_dir

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_without_a_recorded_server_the_images_decide(self, tmp_path, storage):
        ts, omero, open_on = self.made_on(
            lambda omero: self.server(omero, "a.org"), tmp_path, storage
        )
        ts._config.omero_server = None
        ts.save_config()

        class OtherImages(FakeImageSource):
            def metadata(self, image):
                return dataclasses.replace(super().metadata(image), name="other")

        table = omero.tables.get(ts.table_id)
        if table is not None:
            omero.tables[ts.table_id] = table.assign(image_name="other")
        there = self.server(omero, "b.org")
        with pytest.raises(WrongServer, match="Log in to the server it was made on"):
            open_on(there, images=OtherImages(open_on.__defaults__[1].arrays))
        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        assert saved.omero_server is None  # and the wrong one is not recorded

        if table is not None:
            omero.tables[ts.table_id] = table
        assert open_on(there).config.omero_server.host == "b.org:4064"


def timelapse_set(tmp_path, n_images=2, n_t=4, patches=True):
    """A set over ``n_images`` 16x16 time-lapse images, annotated at t=0 (in patches)."""
    config, _, omero = omero_set(tmp_path, n_images=n_images)
    source = FakeImageSource(
        {
            i: np.full((n_t, 1, 1, 16, 16), i, dtype=np.uint16)
            for i in range(1, n_images + 1)
        }
    )
    if patches:
        config.sampling.patches = bas.Patches(
            width=8, height=8, per_image=1, random=True
        )
    config.training.train_n = n_images - 1
    config.training.test_n = 1
    return create_set(config, source, omero, tmp_path / "home"), source, omero


class TestAddUnits:
    def test_adds_whole_planes_of_images_in_the_set_to_the_same_table(self, tmp_path):
        ts, source, omero = timelapse_set(tmp_path)
        annotate(ts)
        before = {r.annotation_id: r.model_dump() for r in ts.rows}
        table_before = omero.tables[ts.table_id].copy()
        test_image = next(r for r in ts.rows if r.category == "test")

        added = ts.add_units(
            [test_image.image_id],
            timepoints=[2],
            whole_plane=True,
            reason="too few objects at t=0",
        )

        assert added == 1
        new = [r for r in ts.rows if r.annotation_id not in before]
        assert len(new) == 1
        row = new[0]
        assert (row.image_uri, row.timepoint, row.category) == (
            test_image.image_uri,
            2,
            "test",
        )
        assert (row.is_patch, row.processed) == (False, False)
        # the rows that were there are unchanged, locally and on OMERO
        assert {
            r.annotation_id: r.model_dump()
            for r in ts.rows
            if r.annotation_id in before
        } == before
        table = omero.tables[ts.table_id]
        assert table.iloc[: len(table_before)].equals(table_before)
        assert len(omero.tables[ts.table_id]) == len(table_before) + 1

    def test_added_unit_is_annotated_as_a_whole_plane_and_survives_reopen(
        self, tmp_path
    ):
        ts, source, omero = timelapse_set(tmp_path)
        annotate(ts)
        image_id = ts.rows[0].image_id
        ts.add_units([image_id], timepoints=[3], whole_plane=True, reason="more")

        assert annotate(ts) == 1
        again = reopen(ts, source, omero)
        row = next(r for r in again.rows if r.timepoint == 3)
        assert row.processed
        assert ("plane", image_id, 3, 0, 0, None) in source.reads
        assert all(r.processed for r in again.rows)

    def test_with_the_patches_of_the_set(self, tmp_path):
        ts, _, _ = timelapse_set(tmp_path)
        image_id = ts.rows[0].image_id
        assert ts.add_units([image_id], timepoints=[1, 2], reason="more") == 2
        new = [r for r in ts.rows if r.timepoint in (1, 2)]
        assert all(r.is_patch and r.patch_width == 8 for r in new)

    def test_units_already_in_the_set_are_not_added_twice(self, tmp_path):
        ts, _, _ = timelapse_set(tmp_path, patches=False)
        image_id = ts.rows[0].image_id
        assert ts.add_units([image_id], timepoints=[0, 1], reason="more") == 1
        assert ts.add_units([image_id], timepoints=[0, 1], reason="more") == 0

    def test_addition_is_recorded_in_the_config(self, tmp_path):
        ts, _, omero = timelapse_set(tmp_path)
        image_id = ts.rows[0].image_id
        ts.add_units(
            [image_id], timepoints=[2], whole_plane=True, reason="too few objects"
        )

        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        (record,) = saved.extensions["omero_annotate_ai"]["added_units"]
        assert record["reason"] == "too few objects"
        assert record["images"] == [f"omero:image:{image_id}"]
        assert record["timepoints"] == [2]
        assert record["region"] == "whole plane"
        assert record["n_units"] == 1
        assert "too few objects" in omero.config_text[ts.table_id]
        # what the set samples by default is not rewritten
        assert saved.sampling.patches.width == 8

    def test_set_with_patches_and_added_whole_planes_is_exported(self, tmp_path):
        from bioimage_annotation_schema import read_records, read_set

        ts, _, _ = timelapse_set(tmp_path)
        annotate(ts)
        ts.add_units(
            [ts.rows[0].image_id], timepoints=[2], whole_plane=True, reason="more"
        )
        annotate(ts)
        ts.describe(license="CC0-1.0")
        ts.write_ro_crate()

        described = read_set(ts.shared_dir())
        assert described.extensions["omero_annotate_ai"]["added_units"][0][
            "reason"
        ] == ("more")
        records = read_records(ts.shared_dir())
        added = [r for r in records if r.timepoint == 2]
        assert len(added) == 1 and added[0].patch_width is None
        assert all(r.patch_width == 8 for r in records if r.timepoint == 0)

    def test_added_units_keep_the_well_of_their_image(self, tmp_path):
        # A set opened again has no well lookup of its own: the well, field and
        # well metadata come from the rows the image already has.
        ts, source, omero = timelapse_set(tmp_path)
        table = omero.tables[ts.table_id]
        table["well"] = [f"B{i + 2}" for i in range(len(table))]
        table["field"] = [str(i) for i in range(len(table))]
        table["well_metadata"] = [
            json.dumps({"treatment": f"drug {i}"}) for i in range(len(table))
        ]
        again = reopen(ts, source, omero)
        old = {r.image_uri: r for r in again.rows}
        assert all(r.well and r.well_metadata for r in old.values())

        again.add_units([r.image_id for r in again.rows], timepoints=[2], reason="more")

        new = [r for r in again.rows if r.timepoint == 2]
        assert len(new) == len(old)
        for row in new:
            first = old[row.image_uri]
            assert (row.well, row.field, row.well_metadata) == (
                first.well,
                first.field,
                first.well_metadata,
            )

    def test_image_outside_the_set_is_refused(self, tmp_path):
        ts, _, _ = timelapse_set(tmp_path)
        with pytest.raises(ConfigError, match="not in the set"):
            ts.add_units([99], timepoints=[1], reason="more")
        assert all(r.timepoint == 0 for r in ts.rows)

    def test_timepoint_the_image_lacks_is_refused(self, tmp_path):
        ts, _, _ = timelapse_set(tmp_path)
        with pytest.raises(SelectionError, match="timepoint"):
            ts.add_units([ts.rows[0].image_id], timepoints=[7], reason="more")
        assert all(r.timepoint == 0 for r in ts.rows)

    def test_reason_is_required(self, tmp_path):
        ts, _, _ = timelapse_set(tmp_path)
        with pytest.raises(ValueError, match="reason"):
            ts.add_units([ts.rows[0].image_id], timepoints=[1], reason=" ")


class TestExtendAndNotes:
    def test_extend_adds_images_to_the_same_table(self, tmp_path):
        config, source, omero = omero_set(tmp_path, n_images=4)
        config.training.train_n = 2
        ts = create_set(config, source, omero, tmp_path / "home")
        table_id = ts.table_id
        uris = [f"omero:image:{i}" for i in (1, 2, 3, 4)]
        ts.get_image_uris = lambda: uris
        ts.get_images_by_ids = lambda wanted: [
            source.get_image(int(str(u).rsplit(":", 1)[-1])) for u in wanted
        ]

        assert ts.extend(train_n=3) == 1
        assert ts.table_id == table_id
        assert len(omero.tables[table_id]) == 3

    def test_counts_cannot_be_lowered(self, tmp_path):
        ts, _, _ = new(tmp_path)
        with pytest.raises(ConfigError, match="raised"):
            ts.extend(train_n=1)

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_sessions_are_numbered_from_one(self, tmp_path, storage):
        config, source, omero = omero_set(tmp_path, n_images=2)
        config.storage = storage
        ts = create_set(config, source, omero, tmp_path / "home")
        session = ts.start_session()
        batch = session.next_batch()
        path = batch.mask_dir / "seg_00000.tif"
        tifffile.imwrite(path, np.ones(batch.items[0].pixels.shape, np.uint16))
        session.commit(batch, {batch.items[0].annotation_id: path})
        session.finish()
        annotate(ts)

        assert [s.id for s in ts.config.sessions] == [1, 2]
        assert {r.session for r in ts.rows} == {1, 2}

    def test_session_note_is_kept_locally_and_on_omero(self, tmp_path):
        ts, _, omero = new(tmp_path)
        annotate(ts, note="nuclei only")
        session_id = ts.config.sessions[-1].id
        ts.set_session_note(session_id, "nuclei only, small objects skipped")

        assert "small objects skipped" in omero.config_text[ts.table_id]
        record = summarize(ts.bundle_dir).sessions[-1]
        assert record.note == "nuclei only, small objects skipped"
        assert record.user == "tester"

    def test_describe_changes_the_description_locally_and_on_omero(self, tmp_path):
        from bioimage_annotation_schema import datamodel as bas

        ts, _, omero = new(tmp_path)
        ts.describe(
            version="1",
            keywords=["nuclei"],
            study=bas.Study(title="T", description="D", funding_statement="None."),
        )

        assert ts.config.version == "1"
        assert "funding_statement: None." in omero.config_text[ts.table_id]
        saved = AnnotationConfig.from_yaml(ts.bundle_dir / "config.yaml")
        assert saved.keywords == ["nuclei"]

    def test_describe_refuses_planning_fields(self, tmp_path):
        ts, _, _ = new(tmp_path)
        with pytest.raises(ValueError, match="sampling"):
            ts.describe(sampling={"label_channel": 1})
        with pytest.raises(ValueError):
            ts.describe(license="MIT")


class TestExternalTool:
    def test_units_stay_pending_until_their_masks_are_collected(self, tmp_path):
        ts, _, omero = new(tmp_path, n_images=2)
        assert ts.prepare_external() == 2
        assert not any(r.processed for r in ts.rows)
        assert len(list((ts.bundle_dir / "annotation_input").glob("*.tif"))) == 2

        first = ts.rows[0].annotation_id
        draft = ts.bundle_dir / "external_output" / f"{first}_mask.tif"
        tifffile.imwrite(draft, np.ones((16, 16), np.uint16))
        assert ts.collect_masks() == 1

        assert [r.processed for r in ts.rows] == [True, False]
        # Collected masks move to annotation_output/, which holds accepted masks only.
        assert not draft.exists()
        assert (ts.bundle_dir / "annotation_output" / f"{first}_mask.tif").exists()
        assert omero.uploads_per_tag()

    def _collect_one(self, ts, **kwargs):
        ts.prepare_external()
        first = ts.rows[0].annotation_id
        draft = ts.bundle_dir / "external_output" / f"{first}_mask.tif"
        tifffile.imwrite(draft, np.ones((16, 16), np.uint16))
        assert ts.collect_masks(**kwargs) == 1
        return ts.config.sessions[-1]

    def test_session_records_the_tool_and_model_given(self, tmp_path):
        ts, _, _ = new(tmp_path, n_images=2)
        record = self._collect_one(ts, tool="Cellpose 4.0", model="cpsam")
        assert (record.tool, record.model) == ("Cellpose 4.0", "cpsam")

    def test_session_without_a_tool_is_external_not_micro_sam(self, tmp_path):
        ts, _, _ = new(tmp_path, n_images=2)
        assert ts.config.ai_model.pretrained_from  # the micro-SAM default is set
        record = self._collect_one(ts)
        assert record.tool == "external tool"
        assert record.model is None


class TestSummaryAndFacade:
    def test_summary_counts_per_split(self, tmp_path):
        ts, _, _ = new(tmp_path)
        annotate(ts, limit=2)
        assert summarize(ts.bundle_dir).progress["training"] == (2, 3)

    def test_summary_counts_excluded_units_as_done(self, tmp_path):
        ts, _, _ = new(tmp_path)
        session = ts.start_session(batch_size=1)
        batch = session.next_batch()
        session.exclude(batch, [batch.items[0].annotation_id])
        session.finish()

        summary = summarize(ts.bundle_dir)

        assert summary.progress["training"] == (1, 3)
        assert summary.excluded == {"training": 1, "validation": 0, "test": 0}
        assert summary.sessions[-1].n_annotated == 0

    def test_create_pipeline_is_deprecated(self, tmp_path):
        from omero_annotate_ai.core.annotation_pipeline import create_pipeline

        config, _, omero = omero_set(tmp_path)
        with pytest.deprecated_call():
            create_pipeline(config, omero.conn())

    def test_pipeline_runs_the_workflow_on_its_set(self, tmp_path):
        from omero_annotate_ai.annotators import ScriptedAnnotator
        from omero_annotate_ai.core.annotation_pipeline import AnnotationPipeline
        from tests.fakes import image_mask

        config, source, omero = omero_set(tmp_path, n_images=2)
        pipeline = AnnotationPipeline(
            config, omero.conn(), annotator=ScriptedAnnotator(image_mask)
        )
        pipeline._training_set = create_set(config, source, omero, tmp_path / "home")
        table_id, done = pipeline.run_full_micro_sam_workflow()
        assert table_id == pipeline.training_set.table_id
        assert done.sessions[-1].n_annotated == 2


@pytest.mark.unit
def test_run_passes_the_annotators_segmented_with_to_commit(tmp_path):
    from omero_annotate_ai.annotators import ScriptedAnnotator
    from tests.fakes import image_mask

    class Proposing(ScriptedAnnotator):
        """Like micro-SAM with the Segment with model dock: the first image got a proposal."""

        def annotate(self, batch):
            self.segmented_with = {batch.items[0].annotation_id: "stardist:x pmin=1"}
            return super().annotate(batch)

    ts, _, _ = new(tmp_path, n_images=2)
    ts.annotate(Proposing(image_mask))

    values = sorted(r.segmented_with or "" for r in ts.rows)
    assert values == ["", "stardist:x pmin=1"]


@pytest.mark.unit
class TestLogFile:
    """annotation.log in the set's folder: what happened in each session, with times."""

    def test_a_session_is_written_to_the_sets_log(self, tmp_path):
        ts, _, _ = new(tmp_path, n_images=2)
        annotate(ts)

        log = (ts.bundle_dir / "annotation.log").read_text()
        assert "SessionStarted" in log and "UnitCommitted" in log
        assert "SessionFinished" in log
        first = log.splitlines()[0]
        assert first[:4].isdigit() and first[10] == " "  # 2026-12-03 13:36:19 ...

    def test_later_sessions_are_added(self, tmp_path):
        ts, _, _ = new(tmp_path, n_images=2)
        annotate(ts, limit=1)
        annotate(ts)

        log = (ts.bundle_dir / "annotation.log").read_text()
        assert log.count("SessionStarted") == 2

    def test_nothing_is_logged_to_the_file_outside_a_session(self, tmp_path):
        import logging

        ts, _, _ = new(tmp_path, n_images=1)
        package = logging.getLogger("omero_annotate_ai")
        handlers, level = list(package.handlers), package.level
        annotate(ts)
        logging.getLogger("omero_annotate_ai.trainingset").warning("after the session")

        assert "after the session" not in (ts.bundle_dir / "annotation.log").read_text()
        assert (package.handlers, package.level) == (handlers, level)

    def test_events_are_logged_also_when_a_widget_takes_them(self, tmp_path):
        seen = []
        ts, _, _ = new(tmp_path, n_images=1, events=seen)
        annotate(ts)

        assert seen  # the widget still gets them
        assert "SessionStarted" in (ts.bundle_dir / "annotation.log").read_text()


def mixed_set(tmp_path, channels=(2, 1, 2, 2)):
    """Images 1..n with the given channel counts; the set shows channel 1 as context."""
    config, source, omero = omero_set(tmp_path, n_images=len(channels))
    source.arrays = {
        i: np.full((1, c, 1, 16, 16), i, dtype=np.uint16)
        for i, c in enumerate(channels, start=1)
    }
    config.display.context_channels = [1]
    # With this seed the first split picks an image lacking a channel in every test.
    config.split.seed = 3
    return config, source, omero


def planned_uris(ts):
    return {row.image_uri for row in ts.rows}


class TestChannelCounts:
    def test_images_lacking_a_channel_are_left_out_and_replaced(self, tmp_path):
        config, source, omero = mixed_set(tmp_path)
        config.training.train_n = 3

        with pytest.warns(UserWarning, match=r"omero:image:2 \(1\)"):
            ts = create_set(config, source, omero, tmp_path / "home")

        assert planned_uris(ts) == {"omero:image:1", "omero:image:3", "omero:image:4"}

    def test_too_few_images_left_says_why(self, tmp_path):
        config, source, omero = mixed_set(tmp_path)

        with pytest.raises(SelectionError, match=r"Not enough images.*Left out 1"):
            create_set(config, source, omero, tmp_path / "home")

    def test_no_usable_images_is_an_error(self, tmp_path):
        config, source, omero = mixed_set(tmp_path, channels=(1, 1))

        with pytest.raises(SelectionError, match="No usable images"):
            create_set(config, source, omero, tmp_path / "home")

    def test_training_channels_count(self, tmp_path):
        config, source, omero = mixed_set(tmp_path, channels=(3, 2, 3))
        config.display.context_channels = []
        config.sampling.input_channels = [0, 2]
        config.training.train_n = 2

        with pytest.warns(UserWarning, match="fewer than 3 channels"):
            ts = create_set(config, source, omero, tmp_path / "home")

        assert planned_uris(ts) == {"omero:image:1", "omero:image:3"}

    def test_extend_skips_images_lacking_a_channel(self, tmp_path):
        config, source, omero = mixed_set(tmp_path, channels=(2, 1, 1, 2))
        config.training.train_n = 1
        ts = create_set(
            config, source, omero, tmp_path / "home", images=[source.get_image(1)]
        )
        ts.get_image_uris = lambda: [f"omero:image:{i}" for i in (1, 2, 3, 4)]
        ts.get_images_by_ids = lambda wanted: [
            source.get_image(int(str(u).rsplit(":", 1)[-1])) for u in wanted
        ]

        assert ts.extend(train_n=2) == 1
        assert planned_uris(ts) == {"omero:image:1", "omero:image:4"}

    def test_a_set_without_any_unit_is_an_error(self, tmp_path):
        """Images of one timepoint, asked for timepoint 9: nothing would be left."""
        config, source, omero = mixed_set(tmp_path, channels=(2, 2))
        config.sampling.timepoints.values = [9]
        with pytest.raises(SelectionError, match="No usable images.*timepoint"):
            create_set(config, source, omero, tmp_path / "home")
        assert not omero.tables

    def test_images_without_the_timepoint_are_left_out_and_replaced(self, tmp_path):
        config, source, omero = mixed_set(tmp_path, channels=(2, 2, 2, 2))
        for i in (2, 4):
            source.arrays[i] = np.repeat(source.arrays[i], 5, axis=0)
        config.sampling.timepoints.values = [4]
        config.training.train_n = 1
        config.training.test_n = 1
        config.split.seed = 0
        with pytest.warns(UserWarning, match=r"Left out \d image.*\(1 timepoint"):
            ts = create_set(config, source, omero, tmp_path / "home")
        assert planned_uris(ts) == {"omero:image:2", "omero:image:4"}
        assert {row.timepoint for row in ts.rows} == {4}

    def test_an_older_set_shows_the_image_without_its_missing_context(self, tmp_path):
        config, source, omero = mixed_set(tmp_path, channels=(2,))
        ts = create_set(config, source, omero, tmp_path / "home")
        source.arrays[1] = source.arrays[1][:, :1]  # as if planned without the check

        item = ts.prepare_item(ts.rows[0])

        assert item.context == {}

    def test_a_missing_annotated_channel_is_a_clear_error(self, tmp_path):
        config, source, omero = mixed_set(tmp_path, channels=(2,))
        config.display.context_channels = []
        config.sampling.label_channel = 1
        ts = create_set(config, source, omero, tmp_path / "home")
        source.arrays[1] = source.arrays[1][:, :1]

        with pytest.raises(SelectionError, match="has 1 channel"):
            ts.prepare_item(ts.rows[0])


def projected_set(tmp_path, projection="max", storage="omero", context=False):
    """Two 2-channel images with 3 z-slices; channel 0 is 1, 5, 3 per slice, channel 1
    is 2, 9, 4 (the context channel when ``context``)."""
    config, _, omero = omero_set(tmp_path, n_images=2)
    stack = np.zeros((1, 2, 3, 16, 16), np.uint16)
    for z, (a, b) in enumerate(((1, 2), (5, 9), (3, 4))):
        stack[0, 0, z], stack[0, 1, z] = a, b
    source = FakeImageSource({1: stack.copy(), 2: stack.copy()})
    config.projection = projection
    config.storage = storage
    if context:
        config.display.context_channels = [1]
    return create_set(config, source, omero, tmp_path / "home"), source, omero


class TestProjection:
    def test_projected_set_has_one_unit_per_timepoint_and_reads_all_slices(
        self, tmp_path
    ):
        for projection, value in (("max", 5), ("min", 1)):
            ts, source, _ = projected_set(tmp_path / projection, projection)
            assert len(ts.rows) == 2
            row = ts.rows[0]
            assert (row.z_slice, row.z_start, row.z_end) == (-1, 0, 2)
            assert (row.is_volumetric, row.projection) == (False, projection)
            assert row.annotation_id.endswith(f"_0_{projection}")
            item = ts.prepare_item(row)
            assert item.pixels.shape == (16, 16)
            assert (item.pixels == value).all()

    def test_training_export_uses_the_projection(self, tmp_path):
        from omero_annotate_ai.sources import read_unit

        ts, source, _ = projected_set(tmp_path, "focus")
        row = ts.rows[0]
        item = ts.prepare_item(row)
        assert np.array_equal(read_unit(source, row, 0), item.pixels)

    def test_context_channels_use_a_maximum_projection(self, tmp_path):
        ts, _, _ = projected_set(tmp_path, "min", context=True)
        item = ts.prepare_item(ts.rows[0])
        assert (item.pixels == 1).all()
        (context,) = item.context.values()
        assert (context == 9).all()

    def test_roi_of_a_projection_has_no_z(self, tmp_path):
        ts, _, omero = projected_set(tmp_path, "max")
        assert ts.upload_fields(ts.rows[0])["z"] is None

    def test_annotating_a_projected_set_uploads_and_counts(self, tmp_path):
        ts, _, omero = projected_set(tmp_path, "max")
        assert annotate(ts) == 2
        assert all(r.processed and r.n_objects == 1 for r in ts.rows)
        assert len(omero.labels) == 2


class TestReadOnly:
    """A colleague in a read-only or read-annotate group: look, write nothing."""

    def opened_by_ben(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        omero.writers = ()
        ts = create_set(config, source, omero, tmp_path / "a")
        return ts, reopen(ts, source, omero, user="ben", home=tmp_path / "b"), omero

    def test_opens_without_writing_anything(self, tmp_path):
        ts, ben, omero = self.opened_by_ben(tmp_path)
        assert ben.read_only and not ts.read_only
        assert [r.annotation_id for r in ben.rows] == [r.annotation_id for r in ts.rows]
        assert not (tmp_path / "b").exists()
        assert omero.calls.get("cells", 0) == 0

    def test_a_session_is_refused_in_one_sentence(self, tmp_path):
        _, ben, omero = self.opened_by_ben(tmp_path)
        published = len(omero.configs)
        with pytest.raises(NoWriteAccess, match="can look at fake_set, but not"):
            ben.start_session()
        assert len(omero.configs) == published

    def test_refresh_shows_what_the_owner_did(self, tmp_path):
        ts, ben, _ = self.opened_by_ben(tmp_path)
        annotate(ts)
        ben.refresh(sessions=True)
        assert all(r.processed for r in ben.rows)
        assert [s.user for s in ben.config.sessions] == ["tester"]
        assert not (tmp_path / "b").exists()

    def test_an_export_that_was_asked_for_is_written(self, tmp_path):
        ts, ben, omero = self.opened_by_ben(tmp_path)
        ts.describe(license="CC-BY-4.0")
        annotate(ts)
        ben.refresh(sessions=True)
        ben._merge_remote_config()
        before = omero.tables[ts.table_id].to_csv()
        path = ben.write_ro_crate()
        assert path.is_relative_to(tmp_path / "b") and path.exists()
        assert omero.tables[ts.table_id].to_csv() == before


class TestProjectionIsFixed:
    """A set's projection is chosen when it is created; its rows and config agree."""

    def _edit(self, ts, projection):
        config = ts.config
        config.projection = projection
        path = ts.bundle_dir / "config.yaml"
        path.write_text(config.to_yaml(), encoding="utf-8")

    @pytest.mark.parametrize("storage", ["omero", "local"])
    @pytest.mark.parametrize(("made", "edited"), [(None, "max"), ("max", None)])
    def test_a_changed_projection_is_refused_on_open(
        self, tmp_path, storage, made, edited
    ):
        ts, source, omero = projected_set(tmp_path, made, storage)
        self._edit(ts, edited)
        with pytest.raises(ConfigError, match="fixed when a set is created"):
            TrainingSet.open(
                ts.bundle_dir,
                None if storage == "local" else omero.conn(),
                image_source=source,
                omero_writes=omero,
            )

    @pytest.mark.parametrize("add", ["extend", "add_units"])
    def test_nothing_projected_is_added_to_a_table_that_cannot_say_so(
        self, tmp_path, add
    ):
        ts, _, omero = projected_set(tmp_path, "max")
        table = omero.tables[ts.table_id].drop(columns=["projection", "n_objects"])
        omero.tables[ts.table_id] = table
        with pytest.raises(ConfigError, match="fixed when a set is created"):
            if add == "extend":
                ts.extend(train_n=3)
            else:
                ts.add_units([1], timepoints=[0], reason="more")
        assert len(ts.rows) == len(omero.tables[ts.table_id]) == 2
        assert ts.config.training.train_n == 2

    def test_a_set_without_projection_writes_no_projection_key(self, tmp_path):
        """Versions before projections refuse a config with an unknown key."""
        ts, _, _ = new(tmp_path)
        assert "projection" not in (ts.bundle_dir / "config.yaml").read_text()


def focus_set(tmp_path, storage="omero"):
    """One image with 3 z-slices: channel 0 (annotated) is sharp in slice 1, channel 1
    (the model's input) in slice 2. Each plane has its own values."""
    config, _, omero = omero_set(tmp_path, n_images=1)
    stripes = np.indices((16, 16)).sum(0) % 2
    stack = np.zeros((1, 2, 3, 16, 16), np.uint16)
    for channel, sharp in ((0, 1), (1, 2)):
        for z in range(3):
            contrast = 100 if z == sharp else 1
            stack[0, channel, z] = 1000 * channel + 10 * z + contrast * stripes
    source = FakeImageSource({1: stack})
    config.projection = "focus"
    config.storage = storage
    config.sampling.input_channels = [1]
    return create_set(config, source, omero, tmp_path / "home"), source, omero


class TestFocus:
    """The sharpest slice is chosen once per unit, on the channel drawn on."""

    def test_every_channel_shows_the_slice_chosen_on_the_annotated_channel(
        self, tmp_path
    ):
        from omero_annotate_ai.sources import read_unit

        ts, source, _ = focus_set(tmp_path)
        stack = source.arrays[1]
        assert ts.rows[0].z_slice == -1  # not chosen before the image is read
        item = ts.prepare_item(ts.rows[0])

        assert np.array_equal(item.pixels, stack[0, 0, 1])
        assert ts.rows[0].z_slice == item.unit.z_slice == 1
        saved = ts.bundle_dir / "model_input" / f"{item.annotation_id}.tif"
        assert np.array_equal(tifffile.imread(saved), stack[0, 1, 1])
        assert np.array_equal(read_unit(source, ts.rows[0], 1), stack[0, 1, 1])

    def test_the_table_and_the_roi_say_which_slice(self, tmp_path):
        ts, source, omero = focus_set(tmp_path)
        annotate(ts)
        assert ts.upload_fields(ts.rows[0])["z"] == 1
        table = omero.tables[ts.table_id]
        assert list(table["z_slice"]) == [1]
        assert (table["z_start"][0], table["z_end"][0]) == (0, 2)
        assert table["projection"][0] == "focus"

    def test_a_recorded_slice_is_never_chosen_again(self, tmp_path):
        """The plane a mask was drawn on stays, also when the rule would differ now."""
        from omero_annotate_ai.sources import read_unit

        ts, source, _ = focus_set(tmp_path)
        ts.rows[0].z_slice = 0
        assert np.array_equal(
            ts.prepare_item(ts.rows[0]).pixels, source.arrays[1][0, 0, 0]
        )
        assert np.array_equal(
            read_unit(source, ts.rows[0], 0), source.arrays[1][0, 0, 0]
        )

    def test_masks_of_an_external_tool_record_the_slice(self, tmp_path):
        ts, source, omero = focus_set(tmp_path)
        ts.prepare_external()
        again = reopen(ts, source, omero)  # its table row has no slice yet
        assert again.rows[0].z_slice == 1
        name = again.rows[0].annotation_id
        images = again.bundle_dir / "annotation_input" / f"{name}.tif"
        assert np.array_equal(tifffile.imread(images), source.arrays[1][0, 0, 1])
        tifffile.imwrite(
            again.bundle_dir / "external_output" / f"{name}_mask.tif",
            np.ones((16, 16), np.uint16),
        )
        assert again.collect_masks(tool="Cellpose 4") == 1
        assert list(omero.tables[ts.table_id]["z_slice"]) == [1]


class TestInUse:
    """One program at a time changes a set's folder."""

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_while_another_program_works_on_it(self, tmp_path, storage):
        config, source, omero = omero_set(tmp_path)
        config.storage = storage
        ts = create_set(config, source, omero, tmp_path / "home")
        before = ts.start_session()
        before.finish()

        def open_it():
            if storage == "omero":
                return reopen(ts, source, omero)
            return TrainingSet.open(ts.bundle_dir, home=ts.home)

        with another_program(ts.bundle_dir):
            seen = open_it()
            assert seen.read_only and "another window or program" in seen.in_use
            with pytest.raises(NoWriteAccess, match="another window or program"):
                seen.start_session()
            with pytest.raises(SetInUse):  # opened before
                ts.start_session()
        assert not open_it().read_only

    def test_a_set_nobody_works_on_keeps_nobody_out(self, tmp_path):
        ts, _, _ = new(tmp_path)
        ts.start_session().finish()
        with another_program(ts.bundle_dir):
            pass
        session = ts.start_session()
        with pytest.raises(AssertionError), another_program(ts.bundle_dir):
            pass
        del session  # nobody has it any more, e.g. a notebook cell that failed
        gc.collect()
        with another_program(ts.bundle_dir):
            pass

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_what_another_program_left_in_a_crash_is_saved_first(
        self, tmp_path, storage
    ):
        """Two windows on one set. A correction is in place in the folder, not in the
        table, when the second one crashes; the first one goes on and corrects too."""
        config, source, omero = omero_set(tmp_path, n_images=1)
        config.storage = storage
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        unit = ts.rows[0].annotation_id
        about = Accepted(1, ts.rows[0].mask_digest)
        write_mask(
            mask_path(ts.bundle_dir, unit), np.full((16, 16), 7, np.uint32), about
        )
        with another_program(ts.bundle_dir):
            pass
        session = ts.start_session(review=True)
        (item,) = session.next_batch().items
        assert (item.initial_mask == 7).all()
        session.finish()
        assert [e.action for e in ts.history.of(unit)] == ["drawn", "changed"]

    def test_a_local_set_changed_since_is_read_again(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        other = TrainingSet.open(ts.bundle_dir, home=ts.home)
        annotate(ts)
        assert not any(r.processed for r in other.rows)
        other.describe(version="2")
        assert all(r.processed for r in other.rows)
        assert other.start_session().next_batch() is None
        assert [s.id for s in other.config.sessions] == [1, 2]


class TestOpenedToLook:
    @pytest.mark.parametrize("storage", ["omero", "local"])
    @pytest.mark.parametrize("why", [errno.ENOSPC, errno.EACCES])
    def test_when_nothing_can_be_written(self, tmp_path, monkeypatch, storage, why):
        def fsync(_):
            raise OSError(why, "no")

        config, source, omero = omero_set(tmp_path)
        config.storage = storage
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)

        def open_it():
            if storage == "omero":
                return reopen(ts, source, omero)
            return TrainingSet.open(ts.bundle_dir, home=ts.home)

        with monkeypatch.context() as patch:
            patch.setattr("os.fsync", fsync)
            seen = open_it()
        assert seen.read_only and "Nothing can be written" in seen.in_use
        assert all(r.processed for r in seen.rows)
        with another_program(ts.bundle_dir):  # nor is the folder kept from others
            pass
        assert not open_it().read_only

    def test_repairs_and_writes_nothing(self, tmp_path):
        ts, source, omero = new(tmp_path)
        session = ts.start_session()
        session.next_batch()  # claims, then dies here
        table = omero.tables[ts.table_id].to_csv()
        config = omero.config_text[ts.table_id]
        files = {p: p.read_bytes() for p in ts.bundle_dir.rglob("*") if p.is_file()}

        seen = reopen(ts, source, omero, read_only=True)

        assert seen.read_only and seen.may_write
        assert [r.claimed_by for r in seen.rows] == [r.claimed_by for r in ts.rows]
        assert seen.config.sessions[-1].status == "open"
        for change in (
            seen.start_session,
            seen.prepare_external,
            seen.publish_config,
            seen.save_local_table,
            lambda: seen.describe(version="2"),
            lambda: seen.write_table(seen.rows),
            lambda: seen.update_cells([seen.rows[0].annotation_id], dict),
        ):
            with pytest.raises(NoWriteAccess, match="only to look at"):
                change()
        seen.refresh(sessions=True)
        assert omero.tables[ts.table_id].to_csv() == table
        assert omero.config_text[ts.table_id] == config
        after = {p: p.read_bytes() for p in ts.bundle_dir.rglob("*") if p.is_file()}
        assert after == files

    def test_a_local_set_keeps_its_open_session(self, tmp_path):
        config, source, omero = omero_set(tmp_path)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path)
        ts.start_session().next_batch()
        seen = TrainingSet.open(ts.bundle_dir, read_only=True, image_source=source)
        assert seen.config.sessions[-1].status == "open"
        assert len(seen.rows) == len(ts.rows)
        TrainingSet.open(ts.bundle_dir, image_source=source)
        again = TrainingSet.open(ts.bundle_dir, read_only=True, image_source=source)
        assert again.config.sessions[-1].status == "interrupted"

    def test_what_only_this_computer_knows_is_shown(self, tmp_path):
        """Object counts and failed uploads are in the folder, not in the table."""
        ts, source, omero = new(tmp_path)
        omero.fail["label"] = 2
        annotate(ts)
        seen = reopen(ts, source, omero, read_only=True)
        saved = [r for r in seen.rows if r.processed]
        assert [r.n_objects for r in saved] == [1] * len(saved)
        (failed,) = [r for r in seen.rows if not r.processed]
        assert "simulated label failure" in failed.error


class TestSharedByAGroup:
    """What a colleague can write to OMERO must not reach files on this computer."""

    def test_an_id_that_is_a_path_writes_nothing(self, tmp_path):
        ts, source, omero = new(tmp_path)
        planted = tmp_path / "planted"
        frame = omero.tables[ts.table_id]
        frame.loc[0, "annotation_id"] = str(planted)
        tag = f"omero-annotate-ai:{ts.table_id}:{planted}"
        image = int(frame.loc[0, "image_id"])
        omero.upload_label(None, image, np.ones((16, 16), np.uint16), tag=tag)

        with pytest.raises(UnsupportedTableError, match="not opened"):
            reopen(ts, source, omero, home=tmp_path / "other")

        assert not list(tmp_path.glob("planted*"))

    def test_a_config_that_names_a_folder_here_is_refused(self, tmp_path):
        ts, source, omero = new(tmp_path)
        config = ts.config.model_copy(deep=True)
        config.storage, config.identity.local_uuid = "local", "mine"
        omero.config_text[ts.table_id] = config.to_yaml()
        with pytest.raises(ConfigError, match="belongs to another set"):
            reopen(ts, source, omero, home=tmp_path / "other")

    def test_a_mask_larger_than_its_image_is_not_read(self, tmp_path, monkeypatch):
        ts, source, omero = new(tmp_path)
        annotate(ts)
        asked = []
        monkeypatch.setattr(
            omero, "download_label", lambda conn, label, most: asked.append(most())
        )
        row = ts.rows[0]
        mask_path(ts.bundle_dir, row.annotation_id).unlink()
        ts.saved_mask(row)
        input_path(ts.bundle_dir, row.annotation_id).unlink()
        ts.saved_mask(row)
        assert asked == [16 * 16, 16 * 16]
