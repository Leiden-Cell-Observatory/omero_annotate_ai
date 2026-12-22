"""Functional (acceptance) tests: the real annotation workflow against the Docker OMERO.

Everything runs through the public API — ``create_pipeline`` and its workflows,
``collect_annotations_from_disk``, ``prepare_training_data_from_table``,
``train``, ``delete_training_set``, the workflow widget and
a YAML file loaded with ``load_config_from_yaml`` — on the seeded test
server (tests/omero_seed.py). Only the interactive step is replaced: the pipeline gets
a :class:`~omero_annotate_ai.annotators.ScriptedAnnotator` instead of micro-SAM in
napari. It writes masks the way micro-SAM does (``seg_{i:05}.tif`` in the output
folder, honouring ``skip_segmented``) and can "close napari" early. Failures are
injected through the pipeline's ``omero_writes`` object.

The masks encode which image they were drawn on: seeded image ``k`` has every plane's
minimum at ``1000 * k + ...``, so its mask label is ``k + 1``. A label file or ROI on
the wrong image is therefore detectable after upload.

Behaviour that is known to be wrong today is marked ``xfail(strict=True)`` with the
PR that fixes it, so the suite turns red the moment such a test starts passing.

Run: ``pixi run -e dev pytest tests/test_functional_workflow.py -m docker``
(add ``-m "docker and slow"`` for the micro-SAM training run).
"""

from __future__ import annotations

import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import tifffile
from bioimage_annotation_schema import datamodel as bas

from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.core.annotation_pipeline import OmeroWrites

pytestmark = [pytest.mark.docker, pytest.mark.integration]


# ---------------------------------------------------------------------------
# Scripted annotator (replaces napari + micro-SAM)
# ---------------------------------------------------------------------------


def mask_value_for(image: np.ndarray) -> int:
    """Label for a seeded image: its index + 1 (plane minimum is 1000 * index + ...)."""
    return int(np.asarray(image).min()) // 1000 + 1


def mask_for(image: np.ndarray, value: int | None = None) -> np.ndarray:
    """One rectangular object in the middle of the image (every z for volumes)."""
    image = np.asarray(image)
    value = mask_value_for(image) if value is None else value
    mask = np.zeros(image.shape, dtype=np.uint16)
    h, w = image.shape[-2:]
    mask[..., h // 4 : 3 * h // 4, w // 4 : 3 * w // 4] = value
    return mask


class Annotators:
    """Hands out scripted annotators; :func:`run_microsam` uses the latest one."""

    def __init__(self) -> None:
        self.current = ScriptedAnnotator(mask_for)

    def __call__(
        self, limit: int | None = None, value: int | None = None
    ) -> ScriptedAnnotator:
        """A fresh annotator; ``limit`` closes "napari" early, ``value`` fixes the label."""

        def mask_fn(image: np.ndarray) -> np.ndarray:
            return mask_for(image, value)

        self.current = ScriptedAnnotator(mask_fn, limit=limit)
        return self.current


@pytest.fixture
def annotator() -> Annotators:
    return Annotators()


class SpyWrites(OmeroWrites):
    """Records the table each table write goes to."""

    def __init__(self) -> None:
        self.table_ids: list[int] = []

    def write_rows(self, conn, table_id, rows):
        self.table_ids.append(table_id)
        return super().write_rows(conn, table_id, rows)


class FlakyWrites(OmeroWrites):
    """Fails the n-th label upload and/or every table write."""

    def __init__(self, fail_upload: int | None = None, fail_table: bool = False):
        self.fail_upload = fail_upload
        self.fail_table = fail_table
        self.uploads = 0

    def upload_label(self, conn, image_id, label_img, **fields):
        self.uploads += 1
        if self.uploads == self.fail_upload:
            raise ConnectionError("simulated upload failure")
        return super().upload_label(conn, image_id, label_img, **fields)

    def write_rows(self, conn, table_id, rows):
        if self.fail_table:
            raise ConnectionError("simulated table update failure")
        return super().write_rows(conn, table_id, rows)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def make_config(
    seed,
    name: str,
    *,
    container="dataset",
    train_n=2,
    validate_n=1,
    test_n=1,
    batch_size=0,
    **sampling,
):
    from omero_annotate_ai.core.annotation_config import create_default_config

    config = create_default_config()
    config.name = f"{seed.tag}_{name}"
    config.omero.container_type = container
    config.omero.container_id = (
        seed.dataset_id if container == "dataset" else seed.plate_id
    )
    config.training.train_n = train_n
    config.training.validate_n = validate_n
    config.training.test_n = test_n
    config.workflow.batch_size = batch_size
    for key, value in sampling.items():  # fields of the schema's Sampling
        setattr(config.sampling, key, value)
    return config


def make_pipeline(
    config,
    conn,
    annotators: Annotators,
    writes: OmeroWrites | None = None,
    events: list | None = None,
):
    from omero_annotate_ai.core.annotation_pipeline import AnnotationPipeline

    return AnnotationPipeline(
        config,
        conn,
        annotator=annotators.current,
        omero_writes=writes,
        events=None if events is None else events.append,
    )


def run_microsam(
    config,
    conn,
    annotators: Annotators,
    writes: OmeroWrites | None = None,
    events: list | None = None,
):
    pipeline = make_pipeline(config, conn, annotators, writes, events)
    table_id, config = pipeline.run_full_micro_sam_workflow()
    return pipeline, table_id, config


def resume_config(config, table_id: int, **training):
    """The same set again, opened by its table ID (rows come from the table)."""
    resumed = config.model_copy(deep=True)
    resumed.identity.table_id = table_id
    for key, value in training.items():
        setattr(resumed.training, key, value)
    return resumed


def table_rows(conn, table_id: int):
    from omero_annotate_ai.omero.omero_functions import read_tracking_table

    return read_tracking_table(conn, table_id)


def tagged_rois(conn, table_id: int, image_ids) -> dict[str, list[int]]:
    """annotation_id -> ROI IDs whose description carries this table's tag."""
    from omero_annotate_ai.omero.tracking_table import tag_prefix

    prefix = tag_prefix(table_id)
    found: dict[str, list[int]] = {}
    service = conn.getRoiService()
    for image_id in {int(i) for i in image_ids}:
        for roi in service.findByImage(image_id, None, conn.SERVICE_OPTS).rois:
            desc = roi.getDescription().getValue() if roi.getDescription() else ""
            if desc.startswith(prefix):
                annotation_id = desc[len(prefix) :].split(" ")[0].split("|")[0].strip()
                found.setdefault(annotation_id, []).append(roi.getId().getValue())
    return found


def download_label(conn, label_id: int) -> np.ndarray:
    import ezomero

    with tempfile.TemporaryDirectory() as tmp:
        return tifffile.imread(ezomero.get_file_annotation(conn, int(label_id), tmp))


def seed_index(seed, image_id: int) -> int:
    return seed.image_ids.index(int(image_id))


def config_annotations(conn, table_id: int):
    from omero_annotate_ai.omero.omero_functions import _table_config_annotations

    return _table_config_annotations(conn, table_id)


def assert_labels_on_right_images(conn, seed, rows):
    """Every processed row's label file and ROI belong to that row's image."""
    for _, row in rows.iterrows():
        assert bool(row["processed"]), row["annotation_id"]
        image_id = int(row["image_id"])
        label = download_label(conn, row["label_id"])
        values = set(np.unique(label)) - {0}
        assert values == {seed_index(seed, image_id) + 1}, (
            f"{row['annotation_id']}: label values {values} on image index "
            f"{seed_index(seed, image_id)}"
        )
        roi = conn.getObject("Roi", int(row["roi_id"]))
        assert roi is not None and roi.getImage().getId() == image_id


# ---------------------------------------------------------------------------
# 1. A new training set
# ---------------------------------------------------------------------------


class TestNewTrainingSet:
    def test_single_batch_dataset_2d(self, omero_conn, omero_seed, annotator, tmp_path):
        config = make_config(omero_seed, "new2d")
        pipeline, table_id, config = run_microsam(config, omero_conn, annotator)

        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 4
        assert sorted(rows["category"]) == [
            "test",
            "training",
            "training",
            "validation",
        ]
        assert_labels_on_right_images(omero_conn, omero_seed, rows)

        # Uploads are tagged with the table, exactly one ROI per annotation.
        rois = tagged_rois(omero_conn, table_id, rows["image_id"])
        assert {k: len(v) for k, v in rois.items()} == {
            a: 1 for a in rows["annotation_id"]
        }
        # Exactly one config on OMERO for the set.
        assert len(config_annotations(omero_conn, table_id)) == 1
        # The config says which server the images are on, with its database UUID.
        server = pipeline.config.omero_server
        assert server is not None and len(server.database_uuid or "") == 36
        # Label files are lossless: the local mask and the upload are identical.
        image = pipeline.image_source.get_image(
            f"omero:image:{int(rows['image_id'][0])}"
        )
        plane = pipeline.image_source.read_plane(image, t=0, c=0, z=0)
        np.testing.assert_array_equal(
            download_label(omero_conn, rows["label_id"][0]), mask_for(plane)
        )

    def test_new_set_is_found_without_its_container(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        from omero_annotate_ai.omero.tracking_table import find_tables

        config = make_config(omero_seed, "found", train_n=1, validate_n=0, test_n=0)
        _, table_id, _ = run_microsam(config, omero_conn, annotator)
        found = {
            table: (name, created) for table, name, created in find_tables(omero_conn)
        }
        assert table_id in found
        assert found[table_id][1][:4].isdigit()

    def test_table_id_stable_across_batches(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        spy = SpyWrites()
        config = make_config(omero_seed, "batches", batch_size=2)
        _, table_id, config = run_microsam(config, omero_conn, annotator, spy)

        assert spy.table_ids == [table_id, table_id]
        assert omero_conn.getObject("FileAnnotation", table_id) is not None
        rows = table_rows(omero_conn, table_id)
        assert rows["processed"].all() and len(rows) == 4
        assert len(config_annotations(omero_conn, table_id)) == 1

    def test_multi_batch_masks_on_right_images(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        config = make_config(omero_seed, "batchmasks", batch_size=2)
        _, table_id, _ = run_microsam(config, omero_conn, annotator)
        assert_labels_on_right_images(
            omero_conn, omero_seed, table_rows(omero_conn, table_id)
        )


# ---------------------------------------------------------------------------
# 2. Plate, patches, 3D
# ---------------------------------------------------------------------------


class TestSources:
    def test_plate_well_metadata_from_mihcsme(self, omero_conn, omero_seed):
        """The widget's well filter reads MIHCSME conditions in one query."""
        from omero.gateway import MapAnnotationWrapper

        from omero_annotate_ai.omero.omero_utils import (
            MIHCSME_WELL_NS,
            plate_well_metadata,
        )

        if omero_seed.plate_id is None:
            pytest.skip("Plate could not be imported on this server")
        plate = omero_conn.getObject("Plate", omero_seed.plate_id)
        wells = {w.getId(): w for w in plate.listChildren()}
        annotations = []
        for i, well in enumerate(wells.values()):
            ann = MapAnnotationWrapper(omero_conn)
            ann.setNs(MIHCSME_WELL_NS)
            ann.setValue([["CellLine", "HeLa" if i % 2 else "U2OS"]])
            ann.save()
            well.linkAnnotation(ann)
            annotations.append(ann.getId())
        try:
            found, mihcsme = plate_well_metadata(
                omero_conn, "plate", [omero_seed.plate_id]
            )
        finally:
            omero_conn.deleteObjects("Annotation", annotations, wait=True)

        assert set(found) == set(wells)
        assert {kv["CellLine"] for kv in found.values()} == {"HeLa", "U2OS"}
        assert mihcsme == {"CellLine"}

    def test_plate(self, omero_conn, omero_seed, annotator, tmp_path):
        if omero_seed.plate_id is None:
            pytest.skip("Plate could not be imported on this server")
        annotator(value=7)  # fake plate pixels carry no image index
        config = make_config(
            omero_seed,
            "plate",
            container="plate",
            train_n=2,
            validate_n=1,
            test_n=0,
        )
        _, table_id, _ = run_microsam(config, omero_conn, annotator)

        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 3 and rows["processed"].all()
        assert set(rows["image_id"].astype(int)) <= set(omero_seed.plate_image_ids)
        for _, row in rows.iterrows():
            roi = omero_conn.getObject("Roi", int(row["roi_id"]))
            assert roi.getImage().getId() == int(row["image_id"])
            assert set(np.unique(download_label(omero_conn, row["label_id"]))) == {0, 7}

    def test_patches(self, omero_conn, omero_seed, annotator, tmp_path):
        config = make_config(
            omero_seed,
            "patches",
            train_n=2,
            validate_n=1,
            test_n=0,
            patches=bas.Patches(width=32, height=32, per_image=2, random=False),
        )
        scripted = annotator()
        _, table_id, _ = run_microsam(config, omero_conn, annotator)

        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 6 and rows["is_patch"].all()
        assert all(shape == (32, 32) for shape in scripted.calls[0].shapes)
        assert_labels_on_right_images(omero_conn, omero_seed, rows)

    def test_volumetric(self, omero_conn, omero_seed, annotator, tmp_path):
        config = make_config(
            omero_seed,
            "vol3d",
            train_n=1,
            validate_n=1,
            test_n=0,
            volumetric=True,
            z_slices=bas.PlaneSelection(mode="all"),
        )
        scripted = annotator()
        _, table_id, _ = run_microsam(config, omero_conn, annotator)

        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 2 and rows["is_volumetric"].all()
        assert all(len(shape) == 3 for shape in scripted.calls[0].shapes)
        assert_labels_on_right_images(omero_conn, omero_seed, rows)
        assert download_label(omero_conn, rows["label_id"][0]).ndim == 3

    def test_projection(self, omero_conn, omero_seed, annotator, tmp_path):
        """A projected set: one plane per stack, ROIs on every slice, export alike."""
        from omero_annotate_ai.processing.training_functions import (
            prepare_training_data_from_table,
        )
        from tests.omero_seed import synthetic_plane

        config = make_config(omero_seed, "proj", train_n=2, validate_n=1, test_n=0)
        config.projection = "max"
        scripted = annotator()
        _, table_id, _ = run_microsam(config, omero_conn, annotator)

        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 3
        assert (rows["projection"] == "max").all() and (rows["z_slice"] == -1).all()
        assert (rows["n_objects"] == 1).all()
        assert all(len(shape) == 2 for shape in scripted.calls[0].shapes)
        assert_labels_on_right_images(omero_conn, omero_seed, rows)
        service = omero_conn.getRoiService()
        for _, row in rows.iterrows():
            rois = service.findByImage(int(row["image_id"]), None).rois
            (roi,) = [r for r in rois if r.getId().getValue() == int(row["roi_id"])]
            assert all(shape.getTheZ() is None for shape in roi.copyShapes())

        result = prepare_training_data_from_table(
            omero_conn, table_id, tmp_path / "train", label_channel=0
        )
        exported = sorted(Path(result["train_input"]).glob("*.tif"))
        assert len(exported) == 2
        for path in exported:
            image = tifffile.imread(path)
            index = int(image.min()) // 1000
            assert np.array_equal(image, synthetic_plane(2, 0, 0, index))  # max = top z

    def test_focus_slice_is_recorded(self, omero_conn, omero_seed, tmp_path):
        """The slice focus chose is in the table and on the ROI, and an export from
        the table alone gives that plane."""
        from omero_annotate_ai.processing.training_functions import (
            prepare_training_data_from_table,
        )
        from omero_annotate_ai.trainingset import TrainingSet

        rng = np.random.default_rng(0)
        planes = [np.full((64, 80), 100 + z, np.uint16) for z in range(4)]
        planes[2] = rng.integers(0, 1000, (64, 80)).astype(np.uint16)  # the sharp one
        image = omero_conn.createImageFromNumpySeq(
            iter(planes), f"{omero_seed.tag}_focus", sizeZ=4
        )
        try:
            config = make_config(omero_seed, "focus", train_n=1, validate_n=0, test_n=0)
            config.projection = "focus"
            ts = TrainingSet.create(
                config,
                omero_conn,
                images=[omero_conn.getObject("Image", image.getId())],
            )
            assert ts.annotate(ScriptedAnnotator(lambda p: np.uint16(p > 500))) == 1

            (row,) = table_rows(omero_conn, ts.table_id).to_dict("records")
            assert (row["z_slice"], row["z_start"], row["z_end"]) == (2, 0, 3)
            (roi,) = omero_conn.getRoiService().findByImage(image.getId(), None).rois
            assert {s.getTheZ().getValue() for s in roi.copyShapes()} == {2}
            result = prepare_training_data_from_table(
                omero_conn, ts.table_id, tmp_path / "train", label_channel=0
            )
            (exported,) = Path(result["train_input"]).glob("*.tif")
            assert np.array_equal(tifffile.imread(exported), planes[2])
        finally:
            omero_conn.deleteObjects("Image", [image.getId()], wait=True)


# ---------------------------------------------------------------------------
# 3-4. Resume
# ---------------------------------------------------------------------------


class TestResume:
    def _early_close_then_resume(self, conn, seed, annotator, tmp_path, name):
        annotator(limit=1)  # user closes napari after one image
        config = make_config(seed, name)
        _, table_id, config = run_microsam(config, conn, annotator)
        first = table_rows(conn, table_id)
        done_first = first[first["processed"]]

        annotator()
        _, table_id2, _ = run_microsam(resume_config(config, table_id), conn, annotator)
        return table_id, table_id2, done_first, table_rows(conn, table_id)

    def test_resume_after_early_close_completes(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        table_id, table_id2, done_first, rows = self._early_close_then_resume(
            omero_conn, omero_seed, annotator, tmp_path, "early"
        )

        assert len(done_first) == 1
        assert table_id2 == table_id
        assert len(rows) == 4 and rows["processed"].all()
        # The row done in session 1 is untouched.
        before = done_first.iloc[0]
        after = rows[rows["annotation_id"] == before["annotation_id"]].iloc[0]
        assert (after["roi_id"], after["label_id"]) == (
            before["roi_id"],
            before["label_id"],
        )
        # No duplicate uploads.
        rois = tagged_rois(omero_conn, table_id, rows["image_id"])
        assert all(len(v) == 1 for v in rois.values()) and len(rois) == 4

    def test_resume_after_early_close_masks_on_right_images(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        _, _, _, rows = self._early_close_then_resume(
            omero_conn, omero_seed, annotator, tmp_path, "earlymasks"
        )
        assert_labels_on_right_images(omero_conn, omero_seed, rows)

    def test_resume_with_raised_counts_extends_same_table(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        config = make_config(omero_seed, "extend", train_n=2, validate_n=1, test_n=0)
        _, table_id, config = run_microsam(config, omero_conn, annotator)
        assert len(table_rows(omero_conn, table_id)) == 3

        _, table_id2, _ = run_microsam(
            resume_config(config, table_id, train_n=3), omero_conn, annotator
        )

        rows = table_rows(omero_conn, table_id)
        assert table_id2 == table_id
        assert len(rows) == 4 and rows["processed"].all()
        assert sorted(rows["category"]) == [
            "training",
            "training",
            "training",
            "validation",
        ]
        assert len(set(rows["image_id"])) == 4
        assert len(config_annotations(omero_conn, table_id)) == 1


# ---------------------------------------------------------------------------
# 5. Crashes
# ---------------------------------------------------------------------------


class TestCrashes:
    def test_failed_upload_leaves_row_unprocessed(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        config = make_config(omero_seed, "uploadfail")
        events: list = []
        pipeline, table_id, _ = run_microsam(
            config, omero_conn, annotator, FlakyWrites(fail_upload=2), events
        )

        rows = table_rows(omero_conn, table_id)
        broken = rows[rows["roi_id"].isna() | (rows["roi_id"] <= 0)]
        assert len(broken) == 1
        assert not broken["processed"].any()
        local = pd.read_csv(pipeline.bundle_dir / "tracking_table.csv")
        failed = local[local["annotation_id"] == broken.iloc[0]["annotation_id"]]
        assert "simulated upload failure" in failed.iloc[0]["error"]
        assert [type(e).__name__ for e in events].count("UploadFailed") == 1

    def test_failed_table_update_stops_run_and_uploads_stay_traceable(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        from omero_annotate_ai.errors import TableWriteError
        from omero_annotate_ai.omero.omero_functions import delete_training_set

        config = make_config(omero_seed, "tablefail")
        pipeline = make_pipeline(
            config, omero_conn, annotator, FlakyWrites(fail_table=True)
        )
        with pytest.raises(TableWriteError) as raised:
            pipeline.run_full_micro_sam_workflow()
        assert isinstance(raised.value.__cause__, ConnectionError)

        table_id = pipeline.table_id
        rows = table_rows(omero_conn, table_id)
        assert not rows["processed"].any()  # the update never reached the table
        rois = tagged_rois(omero_conn, table_id, omero_seed.image_ids)
        assert len(rois) == 4  # ...but the uploads carry the table's tag
        report = delete_training_set(omero_conn, table_id, dry_run=True)
        assert sorted(report["rois"]) == sorted(r for v in rois.values() for r in v)

    def test_resume_after_failed_table_update_has_no_duplicates(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        from omero_annotate_ai.errors import TableWriteError

        config = make_config(omero_seed, "tablefailresume")
        pipeline = make_pipeline(
            config, omero_conn, annotator, FlakyWrites(fail_table=True)
        )
        with pytest.raises(TableWriteError):
            pipeline.run_full_micro_sam_workflow()
        table_id = pipeline.table_id

        run_microsam(resume_config(config, table_id), omero_conn, annotator)
        rows = table_rows(omero_conn, table_id)
        rois = tagged_rois(omero_conn, table_id, rows["image_id"])
        assert rows["processed"].all()
        assert all(len(v) == 1 for v in rois.values())

    def test_resume_adopts_uploads_the_local_copy_lost(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        """Table update failed and the local CSV is gone: the tags find the uploads."""
        from omero_annotate_ai.errors import TableWriteError

        config = make_config(omero_seed, "orphans")
        pipeline = make_pipeline(
            config, omero_conn, annotator, FlakyWrites(fail_table=True)
        )
        with pytest.raises(TableWriteError):
            pipeline.run_full_micro_sam_workflow()
        table_id = pipeline.table_id
        (pipeline.bundle_dir / "tracking_table.csv").unlink()
        shutil.rmtree(pipeline.bundle_dir / "annotation_output")
        before = tagged_rois(omero_conn, table_id, omero_seed.image_ids)

        events: list = []
        annotator(limit=0)  # nothing left to annotate by hand
        run_microsam(
            resume_config(config, table_id), omero_conn, annotator, events=events
        )

        rows = table_rows(omero_conn, table_id)
        assert rows["processed"].all()
        assert tagged_rois(omero_conn, table_id, rows["image_id"]) == before
        adopted = [e for e in events if type(e).__name__ == "ReconcileAction"]
        assert {e.action for e in adopted} == {"adopted"} and len(adopted) == 4
        # The label files say in which session they were accepted.
        assert set(rows["session"]) == {pipeline.config.sessions[0].id}
        assert_labels_on_right_images(omero_conn, omero_seed, rows)

    def test_edited_local_mask_is_reported_not_uploaded(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        config = make_config(omero_seed, "divergent")
        pipeline, table_id, config = run_microsam(config, omero_conn, annotator)
        rows = table_rows(omero_conn, table_id)
        edited = rows.iloc[0]["annotation_id"]
        mask = pipeline.bundle_dir / "annotation_output" / f"{edited}_mask.tif"
        tifffile.imwrite(mask, tifffile.imread(mask) * 0 + 7)

        events: list = []
        run_microsam(
            resume_config(config, table_id), omero_conn, annotator, events=events
        )

        divergent = [
            e
            for e in events
            if type(e).__name__ == "ReconcileAction" and e.action == "divergent"
        ]
        assert [e.annotation_id for e in divergent] == [edited]
        after = table_rows(omero_conn, table_id)
        assert (
            after.set_index("annotation_id").loc[edited, "label_id"]
            == (rows.set_index("annotation_id").loc[edited, "label_id"])
        )


# ---------------------------------------------------------------------------
# 6-7. Training data and training
# ---------------------------------------------------------------------------


@pytest.fixture
def finished_set(omero_conn, omero_seed, annotator, tmp_path):
    """A completed 2/1/1 training set and its config."""
    config = make_config(omero_seed, "export")
    _, table_id, config = run_microsam(config, omero_conn, annotator)
    return table_id, config


class TestTrainingData:
    def _export(self, conn, table_id, config, out):
        from omero_annotate_ai.processing.training_functions import (
            prepare_training_data_from_table,
        )

        return prepare_training_data_from_table(
            conn,
            table_id,
            out,
            normalization=config.normalization,
            label_channel=0,
            training_channels=[0],
        )

    def test_training_data_widget_exports_the_set(
        self, omero_conn, omero_seed, finished_set, tmp_path
    ):
        from omero_annotate_ai.widgets.training_data_widget import (
            create_training_data_widget,
        )

        table_id, config = finished_set
        widget = create_training_data_widget(omero_conn, home=tmp_path / "home")
        widget.container_type.value = "dataset"
        widget.container.value = omero_seed.dataset_id
        assert table_id in [value for _, value in widget.sets.options]
        widget.sets.value = table_id
        assert "annotated" in widget.summary.value
        assert widget.get_selected_table_id() == table_id
        assert widget.label_channel.value == config.label_channel()

        widget.output_dir.value = str(tmp_path / "out")
        widget.export_button.click()
        assert "Exported to" in widget.status.value, widget.status.value
        assert widget.result is not None
        assert widget.result["stats"]["n_training_images"] > 0
        assert (tmp_path / "out" / "normalization.json").exists()

    def test_layout_dtype_pairing_and_normalisation(
        self, omero_conn, finished_set, tmp_path
    ):
        table_id, config = finished_set
        result = self._export(omero_conn, table_id, config, tmp_path / "train")

        train_inputs = sorted(Path(result["train_input"]).glob("*.tif"))
        val_inputs = sorted(Path(result["val_input"]).glob("*.tif"))
        assert len(train_inputs) == 2 and len(val_inputs) == 1
        for image_path in train_inputs + val_inputs:
            image = tifffile.imread(image_path)
            assert image.dtype == np.uint16  # native bit depth
            label_dir = Path(str(image_path.parent).replace("_input", "_label"))
            label = tifffile.imread(label_dir / image_path.name)
            assert set(np.unique(label)) - {0} == {mask_value_for(image)}
        assert (tmp_path / "train" / "normalization.json").exists()

    def test_test_split_is_exported(self, omero_conn, finished_set, tmp_path):
        table_id, config = finished_set
        result = self._export(omero_conn, table_id, config, tmp_path / "train")
        assert "test_input" in result
        assert len(list(Path(result["test_input"]).glob("*.tif"))) == 1

    def test_a_model_is_described_attached_and_found_out_of_date(
        self, omero_conn, finished_set, tmp_path
    ):
        """The record of a model names the set's images by the digests in its table."""
        from omero_annotate_ai import TrainingSet, export_training_set
        from omero_annotate_ai.omero import model_files
        from omero_annotate_ai.processing.model_record import describe_model, outdated
        from omero_annotate_ai.processing.scoring import Score

        table_id, config = finished_set
        export = tmp_path / "train"
        export_training_set(table_id, export, omero_conn)
        model = tmp_path / "model"
        model.write_bytes(b"weights")
        result = {
            "trainer": "cellpose",
            "package_version": "4.2.1.1",
            "model_path": str(model),
            "params": {"epochs": 1},
            "extras": {},
            "environment": {},
        }
        rows = table_rows(omero_conn, table_id)
        test_id = rows.loc[rows["category"] == "test", "annotation_id"].iloc[0]
        info = describe_model(
            "organoids", config, export, result, {test_id: Score(1, 1, 0)}
        )
        assert info.trained_on == 2
        model_files.attach(omero_conn, table_id, model, info)

        ts = TrainingSet.open(table_id, omero_conn, home=tmp_path / "other_computer")
        (listed,) = model_files.list_models(omero_conn, table_id)
        model_files.fetch(omero_conn, table_id, listed, ts.bundle_dir / "models")
        assert outdated(listed, ts.units()) == ""
        corrected = ScriptedAnnotator(mask_for, review_fn=lambda image, mask: mask * 2)
        assert ts.review(corrected, ids=[test_id]) == 1
        assert "score is out of date" in outdated(listed, ts.units())

    def _train_kwargs(self):
        # Two iterations keep a real training run short enough for CPU.
        return dict(
            model_name="functional_test",
            model_type="vit_b_lm",
            epochs=1,
            n_iterations=2,
            batch_size=1,
            patch_shape=(64, 64),
            n_objects_per_batch=1,
        )

    @pytest.mark.slow
    def test_training_loaders_feed_microsam_ready_batches(
        self, omero_conn, finished_set, tmp_path, monkeypatch
    ):
        """The real train() up to micro-SAM's train_sam, which is replaced by a check.

        Covers export -> normalization.json -> raw transform -> torch_em loaders: the
        batches micro-SAM would train on must be in [0, 255] and carry labels.
        """
        pytest.importorskip("micro_sam")
        import micro_sam.v1.training as sam_training

        from omero_annotate_ai import load_training_data, train

        table_id, config = finished_set
        result = self._export(omero_conn, table_id, config, tmp_path / "train")
        assert (
            load_training_data(result["base_dir"]).normalization["applied_at_export"]
            is False
        )

        seen = {}

        def check_train_sam(train_loader, val_loader, **kwargs):
            for name, loader in (("train", train_loader), ("val", val_loader)):
                x, y = next(iter(loader))
                seen[name] = (float(x.min()), float(x.max()), int(y.max()))
            raise RuntimeError("stop after checking the loaders")

        monkeypatch.setattr(sam_training, "train_sam", check_train_sam)
        with pytest.raises(RuntimeError, match="stop after checking"):
            train(
                result["base_dir"],
                "microsam",
                tmp_path / "model",
                **self._train_kwargs(),
            )

        for name in ("train", "val"):
            low, high, label_max = seen[name]
            assert low >= 0.0 and high <= 255.0 and high > 1.0, (name, low, high)
            assert label_max > 0, name

    @pytest.mark.slow
    def test_microsam_training_runs(self, omero_conn, finished_set, tmp_path):
        cache = Path(
            os.environ.get("MICROSAM_CACHEDIR", Path.home() / ".cache" / "micro_sam")
        )
        if not (cache / "models" / "vit_b_lm").exists():
            pytest.skip(
                "micro-SAM vit_b_lm weights not cached (training would download them)"
            )
        from omero_annotate_ai import train

        table_id, config = finished_set
        result = self._export(omero_conn, table_id, config, tmp_path / "train")
        outcome = train(
            result["base_dir"], "microsam", tmp_path / "model", **self._train_kwargs()
        )
        assert outcome.model_path.exists()


class TestBioImageArchiveExport:
    def test_finished_set_becomes_a_complete_bundle(
        self, omero_conn, omero_seed, finished_set, tmp_path
    ):
        pytest.importorskip("bia_mifa_models")
        from omero_annotate_ai.processing.bia_data import prepare_bia_data_from_table
        from omero_annotate_ai.schema_export import save_bia_package
        from tests.fakes import make_mifa_ready

        table_id, config = finished_set
        staging, bundle = tmp_path / "staging", tmp_path / "bundle"
        stats = prepare_bia_data_from_table(omero_conn, table_id, staging)
        rows = table_rows(omero_conn, table_id)
        assert stats["n_images"] == stats["n_masks"] == len(rows) == 4

        result = save_bia_package(
            make_mifa_ready(config.model_copy(deep=True)),
            stats["rows"],
            staging,
            bundle,
            accession="S-BIADTEST",
        )
        assert result["missing"] == 0
        assert result["n_annotations"] == 4
        for name in ("study", "annotations", "version"):
            assert result["metadata"][name].exists()
        listed = pd.read_csv(result["file_list_annotations"], sep="\t")
        for _, entry in listed.iterrows():
            mask = tifffile.imread(bundle / entry["Files"])
            image = tifffile.imread(bundle / entry["source_image"])
            assert image.dtype == np.uint16  # native bit depth, no rescaling
            assert mask.shape == image.shape
            row = rows.set_index("annotation_id").loc[Path(entry["Files"]).stem[:-5]]
            np.testing.assert_array_equal(
                mask, download_label(omero_conn, row["label_id"])
            )


# ---------------------------------------------------------------------------
# 8. Cellpose, read-only, OME-Zarr
# ---------------------------------------------------------------------------


class TestOtherPaths:
    def test_cellpose_prepare_then_collect(self, omero_conn, omero_seed, tmp_path):
        from omero_annotate_ai.trainingset import TrainingSet

        config = make_config(omero_seed, "cellpose", train_n=2, validate_n=1, test_n=0)
        config.ai_model.framework = "cellpose"
        ts = TrainingSet.create(config, omero_conn, home=tmp_path)
        assert ts.prepare_external() == 3

        # The user segments the exported images with Cellpose: masks from the images.
        inputs = sorted((ts.bundle_dir / "annotation_input").glob("*.tif"))
        assert len(inputs) == 3
        for path in inputs[:2]:
            tifffile.imwrite(
                ts.bundle_dir / "external_output" / f"{path.stem}_mask.tif",
                mask_for(tifffile.imread(path)),
            )
        assert ts.collect_masks() == 2
        assert ts.collect_masks() == 0  # collecting again uploads nothing twice

        # The last mask arrives later; a reopened set collects only that one.
        tifffile.imwrite(
            ts.bundle_dir / "external_output" / f"{inputs[2].stem}_mask.tif",
            mask_for(tifffile.imread(inputs[2])),
        )
        reopened = TrainingSet.open(ts.table_id, omero_conn, home=tmp_path)
        assert reopened.collect_masks() == 1
        rows = table_rows(omero_conn, ts.table_id)
        assert len(rows) == 3
        assert_labels_on_right_images(omero_conn, omero_seed, rows)

    def test_read_only_writes_nothing_to_omero(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        before = {
            i: len(omero_conn.getRoiService().findByImage(i, None).rois)
            for i in omero_seed.image_ids
        }
        config = make_config(omero_seed, "readonly", test_n=0)
        config.storage = "local"
        pipeline, table_id, config = run_microsam(config, omero_conn, annotator)

        assert table_id == -1
        bundle = pipeline.bundle_dir
        assert bundle.parent.name == "local"
        masks = sorted((bundle / "annotation_output").glob("*_mask.tif"))
        inputs = sorted((bundle / "annotation_input").glob("*.tif"))
        assert len(masks) == 3 and len(inputs) == 3
        for mask_path in masks:
            image = tifffile.imread(
                bundle / "annotation_input" / mask_path.name.replace("_mask", "")
            )
            assert set(np.unique(tifffile.imread(mask_path))) - {0} == {
                mask_value_for(image)
            }
        after = {
            i: len(omero_conn.getRoiService().findByImage(i, None).rois)
            for i in omero_seed.image_ids
        }
        assert after == before


class TestZarr:
    """OME-Zarr route (no OMERO needed): read-only, masks and inputs written locally."""

    def test_zarr_microsam_end_to_end(self, ngff_stores, annotator, tmp_path):
        from omero_annotate_ai.core.annotation_config import AnnotationConfig
        from omero_annotate_ai.core.annotation_pipeline import create_pipeline

        # Built through the model so the zarr validator applies (zarr is read-only).
        config = AnnotationConfig(
            name="zarr_functional",
            source="zarr",
            storage="local",
            zarr={"uris": [ngff_stores["img04"], ngff_stores["img05"]]},
        )
        config.training.train_n, config.training.validate_n, config.training.test_n = (
            1,
            1,
            0,
        )
        scripted = annotator(value=3)
        pipeline = create_pipeline(config, annotator=scripted, home=tmp_path)
        table_id, config = pipeline.run_full_micro_sam_workflow()

        assert table_id == -1
        assert all(a.processed for a in pipeline.training_set.units())
        assert len(scripted.calls) == 1 and scripted.calls[0].n_images == 2
        bundle = pipeline.bundle_dir
        assert bundle.parent == tmp_path / "local"
        masks = sorted((bundle / "annotation_output").glob("*_mask.tif"))
        assert len(masks) == 2
        assert (bundle / "tracking_table.csv").exists()
        assert (bundle / "config.yaml").exists()
        assert not (bundle / ".scratch").exists() or not any(
            (bundle / ".scratch").iterdir()
        )


# ---------------------------------------------------------------------------
# 9. Share: a copy that says how the images were chosen, and nothing private
# ---------------------------------------------------------------------------


class TestShare:
    def test_copy_made_on_another_computer(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        from omero_annotate_ai.candidates import check_folder
        from omero_annotate_ai.trainingset import TrainingSet

        config = make_config(omero_seed, "share", train_n=2, validate_n=1, test_n=0)
        config.license = "CC0-1.0"
        _, table_id, _ = run_microsam(config, omero_conn, annotator)
        ts = TrainingSet.open(table_id, omero_conn, home=tmp_path / "elsewhere")
        candidates = ts.candidates()
        assert {c.image_uri for c in candidates} == {
            f"omero:image:{i}" for i in omero_seed.image_ids
        }
        assert all(c.image_name for c in candidates)
        assert ts.check_choice().same

        folder = ts.write_ro_crate().parent
        assert check_folder(folder).same
        texts = [
            p.read_text(encoding="utf-8")
            for p in folder.rglob("*")
            if p.suffix in (".csv", ".yaml", ".json")
        ]
        user = omero_conn.getUser().getName()
        assert "annotator 1" in "".join(texts)
        assert not any(f"user: {user}" in t or str(tmp_path) in t for t in texts)


# ---------------------------------------------------------------------------
# 10. Delete
# ---------------------------------------------------------------------------


class TestDelete:
    def test_dry_run_then_delete_leaves_nothing(
        self, omero_conn, omero_seed, annotator, tmp_path
    ):
        from omero_annotate_ai.omero.omero_functions import delete_training_set

        config = make_config(omero_seed, "delete", train_n=1, validate_n=1, test_n=0)
        _, table_id, _ = run_microsam(config, omero_conn, annotator)
        rows = table_rows(omero_conn, table_id)
        roi_ids = [int(i) for i in rows["roi_id"]]
        label_ids = [int(i) for i in rows["label_id"]]
        config_ids = [a["id"] for a in config_annotations(omero_conn, table_id)]
        assert len(config_ids) == 1

        report = delete_training_set(omero_conn, table_id)  # dry run by default
        assert report["deleted"] is False
        assert sorted(report["rois"]) == sorted(roi_ids)
        assert sorted(report["labels"]) == sorted(label_ids)
        # with the list of images the set was chosen from
        assert len(report["configs"]) == 2 and config_ids[0] in report["configs"]
        assert omero_conn.getObject("FileAnnotation", table_id) is not None

        report = delete_training_set(omero_conn, table_id, dry_run=False)
        assert report["deleted"] is True
        assert omero_conn.getObject("FileAnnotation", table_id) is None
        assert all(omero_conn.getObject("Roi", i) is None for i in roi_ids)
        assert all(
            omero_conn.getObject("FileAnnotation", i) is None
            for i in label_ids + report["configs"]
        )
        assert tagged_rois(omero_conn, table_id, rows["image_id"]) == {}


# ---------------------------------------------------------------------------
# Two computers annotating one set (claims)
# ---------------------------------------------------------------------------


@pytest.fixture
def on(monkeypatch):
    """``on("a")`` makes the following calls run on computer ``a`` (its host ID)."""
    from omero_annotate_ai import claims

    host = ["a"]
    monkeypatch.setattr(claims, "host_id", lambda: host[0])
    return lambda name: host.__setitem__(0, name)


def scripted_masks(batch) -> dict[str, Path]:
    """Masks for every unit of a batch, written like micro-SAM writes them."""
    batch.mask_dir.mkdir(parents=True, exist_ok=True)
    result = {}
    for position, item in enumerate(batch.items):
        path = batch.mask_dir / f"seg_{position:05}.tif"
        tifffile.imwrite(path, mask_for(item.pixels))
        result[item.annotation_id] = path
    return result


def age_claims(conn, table_id: int, hours: float) -> None:
    """Make every claim in the table ``hours`` old (a computer that went quiet)."""
    from datetime import UTC, datetime, timedelta

    from omero_annotate_ai.omero.tracking_table import update_cells

    stamp = (datetime.now(UTC) - timedelta(hours=hours)).isoformat()
    keys = list(table_rows(conn, table_id)["annotation_id"])
    update_cells(
        conn,
        table_id,
        keys,
        lambda row: {"claimed_at": stamp} if row["claimed_by"] else None,
    )


def open_set(conn, table_id: int, home: Path, events: list | None = None):
    from omero_annotate_ai.trainingset import TrainingSet

    return TrainingSet.open(
        table_id, conn, home=home, events=None if events is None else events.append
    )


class TestTwoComputers:
    def _create_and_open(self, conn, seed, on, tmp_path, name, **kwargs):
        from omero_annotate_ai.trainingset import TrainingSet

        on("a")
        a = TrainingSet.create(
            make_config(seed, name, **kwargs), conn, home=tmp_path / "a"
        )
        on("b")
        return a, open_set(conn, a.table_id, tmp_path / "b")

    def test_interleaved_sessions_share_the_units(
        self, omero_conn, omero_seed, on, tmp_path
    ):
        a, b = self._create_and_open(omero_conn, omero_seed, on, tmp_path, "two")
        on("a")
        session_a = a.start_session(batch_size=2)
        batch_a = session_a.next_batch()
        on("b")
        session_b = b.start_session(batch_size=4)
        batch_b = session_b.next_batch()

        ids_a = {i.annotation_id for i in batch_a.items}
        ids_b = {i.annotation_id for i in batch_b.items}
        assert len(ids_a) == len(ids_b) == 2 and not ids_a & ids_b

        session_b.commit(batch_b, scripted_masks(batch_b))
        session_b.finish("from b")
        on("a")
        session_a.commit(batch_a, scripted_masks(batch_a))
        session_a.finish("from a")

        rows = table_rows(omero_conn, a.table_id)
        assert len(rows) == 4 and rows["processed"].all()
        assert (rows["claimed_by"] == "").all()
        assert_labels_on_right_images(omero_conn, omero_seed, rows)
        rois = tagged_rois(omero_conn, a.table_id, rows["image_id"])
        assert len(rois) == 4 and all(len(v) == 1 for v in rois.values())
        elsewhere = open_set(omero_conn, a.table_id, tmp_path / "c")
        assert {s.note for s in elsewhere.config.sessions} == {"from a", "from b"}

    def test_expired_claim_is_taken_over_and_late_commit_conflicts(
        self, omero_conn, omero_seed, on, tmp_path
    ):
        a, b = self._create_and_open(
            omero_conn, omero_seed, on, tmp_path, "expire", validate_n=0, test_n=0
        )
        on("a")
        session_a = a.start_session(batch_size=1)
        batch_a = session_a.next_batch()
        unit = batch_a.items[0].annotation_id
        age_claims(omero_conn, a.table_id, hours=7)  # a went quiet

        on("b")
        session_b = b.start_session(batch_size=2)
        batch_b = session_b.next_batch()
        assert unit in {i.annotation_id for i in batch_b.items}
        session_b.commit(batch_b, scripted_masks(batch_b))

        on("a")
        report = session_a.commit(batch_a, scripted_masks(batch_a))

        assert report.conflicts == (unit,) and not report.committed
        rows = table_rows(omero_conn, a.table_id)
        rois = tagged_rois(omero_conn, a.table_id, rows["image_id"])
        assert all(len(v) == 1 for v in rois.values())
        assert any((a.bundle_dir / "annotation_output" / "conflicts").iterdir())

    def test_crash_leaves_a_claim_that_expires(
        self, omero_conn, omero_seed, on, tmp_path
    ):
        from omero_annotate_ai.events import ClaimsHeld, ClaimsReleased

        a, _ = self._create_and_open(
            omero_conn, omero_seed, on, tmp_path, "crash", validate_n=0, test_n=0
        )
        on("a")
        a.start_session(batch_size=1).next_batch()  # then the kernel dies

        on("b")
        events: list = []
        b = open_set(omero_conn, a.table_id, tmp_path / "b", events)
        assert any(isinstance(e, ClaimsHeld) and e.units == 1 for e in events)
        assert len(b.start_session().next_batch().items) == 1  # only the free one

        on("a")  # the crashed computer releases its leftovers when it opens the set
        events = []
        a2 = open_set(omero_conn, a.table_id, tmp_path / "a", events)
        assert any(isinstance(e, ClaimsReleased) and e.units == 1 for e in events)
        a2.start_session().next_batch()  # claims it again, then dies again

        age_claims(omero_conn, a.table_id, hours=7)
        on("b")
        again = open_set(omero_conn, a.table_id, tmp_path / "b")
        assert len(again.start_session().next_batch().items) == 2  # expired: free

    def test_own_leftover_claims_never_block(
        self, omero_conn, omero_seed, on, tmp_path
    ):
        a, _ = self._create_and_open(
            omero_conn, omero_seed, on, tmp_path, "own", validate_n=0, test_n=0
        )
        on("a")
        a.start_session().next_batch()  # then an exception: never finished

        session = a.start_session()  # the same object, a new session
        batch = session.next_batch()
        assert len(batch.items) == 2
        session.commit(batch, scripted_masks(batch))
        session.finish()

        rows = table_rows(omero_conn, a.table_id)
        assert rows["processed"].all() and (rows["claimed_by"] == "").all()


# ---------------------------------------------------------------------------
# Reviewing annotated units
# ---------------------------------------------------------------------------


def corrected(pixels: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """A reviewer's correction: the object loses its first row."""
    out = np.array(mask, copy=True)
    rows = np.nonzero(out.any(axis=-1))[0]
    out[..., rows[0], :] = 0
    return out


class DyingRetire(OmeroWrites):
    """The process dies when a review takes an old upload away (then works again)."""

    def __init__(self) -> None:
        self.dead = False

    def retire_label(self, conn, table_id, label_id):
        if not self.dead:
            self.dead = True
            raise KeyboardInterrupt("killed before the old upload was taken away")
        super().retire_label(conn, table_id, label_id)


def assert_kept_with_the_table(conn, ts, unit: str, old) -> None:
    """The replaced label file hangs on the set's table, and its ROI is gone."""
    tag = ts.upload_tag(unit)
    label = int(old["label_id"])
    assert ts.omero_writes.retired_labels(conn, ts.table_id, tag) == [label]
    assert download_label(conn, label) is not None
    assert conn.getObject("Roi", int(old["roi_id"])) is None


def assert_one_upload_matching_the_local_mask(conn, ts, row) -> None:
    """The unit has one tagged label file and ROI, and the label is the local mask."""
    from omero_annotate_ai.bundle import mask_path
    from omero_annotate_ai.omero.omero_functions import find_tagged

    labels, rois = find_tagged(
        conn, int(row["image_id"]), ts.upload_tag(row["annotation_id"])
    )
    assert labels == [row["label_id"]] and rois == [row["roi_id"]]
    local = tifffile.imread(mask_path(ts.bundle_dir, row["annotation_id"]))
    assert np.array_equal(download_label(conn, row["label_id"]), local)


class TestReview:
    def _annotated(self, conn, seed, tmp_path, name, writes=None):
        from omero_annotate_ai.trainingset import TrainingSet

        ts = TrainingSet.create(
            make_config(seed, name, validate_n=0, test_n=0),
            conn,
            home=tmp_path,
            omero_writes=writes,
        )
        ts.annotate(ScriptedAnnotator(mask_for))
        return ts

    def test_review_replaces_changed_masks_only(self, omero_conn, omero_seed, tmp_path):
        ts = self._annotated(omero_conn, omero_seed, tmp_path, "review")
        before = table_rows(omero_conn, ts.table_id).set_index("annotation_id")

        assert ts.review(ScriptedAnnotator(mask_for)) == 0  # looked, changed nothing
        assert (
            table_rows(omero_conn, ts.table_id)
            .set_index("annotation_id")["label_id"]
            .equals(before["label_id"])
        )
        assert ts.review(ScriptedAnnotator(mask_for, review_fn=corrected)) == 2

        rows = table_rows(omero_conn, ts.table_id)
        for _, row in rows.iterrows():
            old = before.loc[row["annotation_id"]]
            assert row["label_id"] > old["label_id"] and row["roi_id"] != old["roi_id"]
            assert_kept_with_the_table(omero_conn, ts, row["annotation_id"], old)
            assert row["mask_digest"] != old["mask_digest"]
            assert_one_upload_matching_the_local_mask(omero_conn, ts, row)
        assert [s.kind for s in ts.config.sessions] == ["annotate", "review", "review"]

    def test_crash_before_the_old_upload_is_taken_away_keeps_the_newer(
        self, omero_conn, omero_seed, tmp_path
    ):
        from omero_annotate_ai.trainingset import TrainingSet

        ts = self._annotated(
            omero_conn, omero_seed, tmp_path, "reviewcrash", DyingRetire()
        )
        old = table_rows(omero_conn, ts.table_id).set_index("annotation_id")
        with pytest.raises(KeyboardInterrupt):
            ts.review(ScriptedAnnotator(mask_for, review_fn=corrected))

        TrainingSet.open(ts.table_id, omero_conn, home=tmp_path)

        rows = table_rows(omero_conn, ts.table_id)
        replaced = [
            row
            for _, row in rows.iterrows()
            if row["label_id"] != old.loc[row["annotation_id"], "label_id"]
        ]
        assert len(replaced) == 1  # the unit the crash interrupted, finished on open
        unit = replaced[0]["annotation_id"]
        assert_kept_with_the_table(omero_conn, ts, unit, old.loc[unit])
        for _, row in rows.iterrows():
            assert_one_upload_matching_the_local_mask(omero_conn, ts, row)


class TestHistory:
    @pytest.fixture
    def ben(self, docker_omero_server):
        from tests.conftest import _connect

        conn = _connect(docker_omero_server)
        assert conn is not None
        yield conn
        conn.close()

    def test_two_computers_write_one_history_at_once(
        self, omero_conn, ben, omero_seed, on, tmp_path
    ):
        """Both correct and check at the same time; nothing is lost or doubled, a third
        computer has every earlier outline, and deleting the set deletes it all."""
        from omero_annotate_ai.omero import history_table
        from omero_annotate_ai.omero.omero_functions import delete_training_set
        from omero_annotate_ai.trainingset import TrainingSet

        config = make_config(omero_seed, "history", train_n=4, validate_n=0, test_n=0)
        a = TrainingSet.create(config, omero_conn, home=tmp_path / "a")
        a.annotate(ScriptedAnnotator(mask_for))
        b = open_set(ben, a.table_id, tmp_path / "b")
        units = [r.annotation_id for r in a.rows]

        def work(ts, ids):
            ts.review(ScriptedAnnotator(mask_for, review_fn=corrected), ids=ids[:1])
            ts.review(ScriptedAnnotator(mask_for), ids=ids[1:])

        with ThreadPoolExecutor() as pool:
            for job in [
                pool.submit(work, a, units[:2]),
                pool.submit(work, b, units[2:]),
            ]:
                job.result()

        on("c")
        c = open_set(omero_conn, a.table_id, tmp_path / "c")
        actions = [[e.action for e in c.history.of(unit)] for unit in units]
        assert actions == [["drawn", "changed"], ["drawn", "checked"]] * 2
        rows = history_table.read_events(omero_conn, a.table_id)
        assert len(rows) == len(c.history.events) == 8
        first = c.history.of(units[2])[0].mask
        assert first != c.rows[2].mask_digest
        c.restore(units[2], first)
        assert c.rows[2].mask_digest == first

        kept = [x.id.val for x in history_table.attached(omero_conn, a.table_id)]
        assert len(kept) == 4  # the events, and three replaced label files
        report = delete_training_set(omero_conn, a.table_id, dry_run=False)
        assert sorted(report["history"]) == sorted(kept)
        assert not any(omero_conn.getObject("FileAnnotation", i) for i in kept)


# ---------------------------------------------------------------------------
# 10. Front ends: the Jupyter widget and a YAML file
# ---------------------------------------------------------------------------


class TestFrontEndRoutes:
    """The two ways users start a set: filling in the widget, or loading a YAML."""

    @staticmethod
    def _widget(conn, seed, home):
        from omero_annotate_ai.widgets.workflow_widget import create_workflow_widget

        widget = create_workflow_widget(connection=conn, home=home)
        widget.container_type.value = "dataset"
        widget.picker.pick(seed.dataset_id)
        return widget

    def test_widget_create_annotate_note_reopen_extend(
        self, omero_conn, omero_seed, tmp_path
    ):
        home = tmp_path / "home"
        widget = self._widget(omero_conn, omero_seed, home)
        widget.name.value = f"{omero_seed.tag}_widget"
        widget.channel.value = 1
        widget.timepoints.mode.value = "random"
        widget.timepoints.n_random.value = 1
        widget.z_slices.listed.value = "1"
        for category, n in (("training", 2), ("validation", 1), ("test", 0)):
            widget.counts[category].value = n
        widget.seed.value = "42"
        widget.storage.value = "omero"
        widget.batch_size.value = 2
        widget.go.click()

        assert "✅" in widget.status.value, widget.status.value
        ts = widget.training_set()
        table_id = ts.table_id
        sampling = ts.config.sampling
        assert (
            ts.config.label_channel(),
            sampling.timepoints.mode,
            sampling.timepoints.n,
        ) == (
            1,
            "random",
            1,
        )
        assert ts.bundle_dir.parent.parent == home

        assert widget.annotate(ScriptedAnnotator(mask_for), note="session 1") == 3
        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 3 and (rows["z_slice"] == 1).all()
        assert_labels_on_right_images(omero_conn, omero_seed, rows)
        assert len(config_annotations(omero_conn, table_id)) == 1
        assert widget.note.value == "session 1"

        widget.note.value = "checked"
        widget.save_note.click()  # replaces the note, locally and on OMERO

        reopened = self._widget(omero_conn, omero_seed, home)
        reopened.mode.value = "open"
        assert table_id in [value for _, value in reopened.sets.options]
        reopened.sets.value = table_id
        assert "2 / 2 annotated" in reopened.summary.value
        assert "checked" in reopened.summary.value
        assert "session 1" not in reopened.summary.value

        # A fresh widget edits an earlier session's note via the session picker.
        session = reopened.note_session.value
        assert session is not None and reopened.note.value == "checked"
        reopened.note.value = "checked again"
        reopened.save_note.click()
        assert "checked again" in reopened.summary.value
        remote = OmeroWrites().read_config(omero_conn, table_id)
        assert remote is not None
        assert [r.note for r in remote.sessions if r.id == session] == ["checked again"]

        reopened.add["training"].value = 1
        reopened.go.click()
        assert "1 units to annotate" in reopened.status.value, reopened.status.value
        assert reopened.training_set().table_id == table_id
        assert reopened.annotate(ScriptedAnnotator(mask_for)) == 1
        rows = table_rows(omero_conn, table_id)
        assert len(rows) == 4 and rows["processed"].all()
        assert len(tagged_rois(omero_conn, table_id, rows["image_id"])) == 4

    def test_yaml_create_annotate_reopen(self, omero_conn, omero_seed, tmp_path):
        """As in docs/configuration.md and notebooks/marimo/annotate-from-yaml.py."""
        from omero_annotate_ai import TrainingSet, load_config_from_yaml
        from omero_annotate_ai.core.annotation_pipeline import OmeroWrites

        home = tmp_path / "home"
        path = tmp_path / "set.yaml"
        path.write_text(
            f"name: {omero_seed.tag}_yaml\n"
            "omero:\n"
            "  container_type: dataset\n"
            f"  container_id: {omero_seed.dataset_id}\n"
            "sampling:\n"
            "  label_channel: 0\n"
            "  patches: {width: 16, height: 16, per_image: 2}\n"
            "split:\n"
            "  seed: 7\n"
            "training:\n"
            "  train_n: 2\n"
            "  validate_n: 1\n"
            "  test_n: 0\n"
            "ai_model:\n"
            "  pretrained_from: vit_b_lm\n"
            "workflow:\n"
            "  batch_size: 4\n"
            "storage: omero\n"
        )
        text = path.read_text()

        ts = TrainingSet.create(load_config_from_yaml(str(path)), omero_conn, home=home)
        assert ts.annotate(ScriptedAnnotator(mask_for), note="from yaml") == 6
        assert path.read_text() == text  # the user's file is not changed
        rows = table_rows(omero_conn, ts.table_id)
        assert len(rows) == 6 and rows["is_patch"].all()
        assert_labels_on_right_images(omero_conn, omero_seed, rows)

        # The config on OMERO round-trips: same definition, now with the set's identity.
        remote = OmeroWrites().read_config(omero_conn, ts.table_id)
        local = ts.config
        assert remote.identity.table_id == ts.table_id
        for part in ("omero", "sampling", "split", "training", "ai_model"):
            assert getattr(remote, part) == getattr(local, part), part
        assert [s.note for s in remote.sessions] == ["from yaml"]

        # Reopen by table ID, and like the notebook does from the set's folder.
        by_id = TrainingSet.open(ts.table_id, omero_conn, home=home)
        folder_config = load_config_from_yaml(str(ts.bundle_dir / "config.yaml"))
        by_folder = TrainingSet.open(ts.bundle_dir, omero_conn, home=home)
        assert folder_config.identity.table_id == ts.table_id
        for opened in (by_id, by_folder):
            assert opened.table_id == ts.table_id
            assert all(unit.processed for unit in opened.units())


def drop_network(conn) -> None:
    """Close the Ice connection under the session, as a network outage does."""
    conn.c.getRouter(conn.c.ic).ice_getConnection().close(True)


def end_session(params, session_key: str) -> None:
    """End a session on the server, as its idle timeout does."""
    from omero.gateway import BlitzGateway

    other = BlitzGateway(host=params["host"], port=params["port"], secure=True)
    assert other.connect(sUuid=session_key)
    other.close(hard=True)


class TestCheckedServer:
    """The app's check of the server, against OMERO's own self-signed certificate."""

    def test_remembered_then_refused_when_it_changes(
        self, docker_omero_server, monkeypatch
    ):
        from omero_annotate_ai.omero import certificates
        from omero_annotate_ai.omero.simple_connection import (
            SimpleOMEROConnection,
            ensure_connected,
        )

        p = docker_omero_server
        host, port = p["host"], p["port"]
        monkeypatch.setattr(certificates, "_required", True)

        def connect():
            return SimpleOMEROConnection().connect(
                host, p["user"], p["password"], port=port, verbose=False
            )

        conn = connect()
        assert conn.getUser().getName() == p["user"]
        assert "nobody can check" in certificates.note(host, port)
        drop_network(conn)
        ensure_connected(conn)
        assert conn.getUser().getName() == p["user"]
        conn.close()

        address = certificates.address_of(host, port)
        certificates.trust(certificates.CertificateChanged(address, "ab" * 32))
        with pytest.raises(certificates.CertificateChanged):
            connect()


class TestReconnect:
    """A dropped connection is restored (pins omero-py's BlitzGateway internals)."""

    @pytest.fixture
    def conn(self, docker_omero_server):
        from omero_annotate_ai.omero.simple_connection import SimpleOMEROConnection

        p = docker_omero_server
        conn = SimpleOMEROConnection().connect(
            p["host"], p["user"], p["password"], port=p["port"], verbose=False
        )
        yield conn
        conn.close()

    def test_a_session_survives_a_network_drop(self, conn, omero_seed, tmp_path):
        from omero_annotate_ai.trainingset import TrainingSet

        ts = TrainingSet.create(
            make_config(omero_seed, "reconnect"), conn, home=tmp_path
        )
        key = conn.getSession().getUuid().val
        session = ts.start_session()
        batch = session.next_batch()
        drop_network(conn)
        assert not conn.keepAlive()

        session.commit(batch, scripted_masks(batch))
        session.finish("after a drop")

        assert conn.getSession().getUuid().val == key  # the same session, rejoined
        rows = table_rows(conn, ts.table_id)
        assert rows["processed"].all() and (rows["label_id"] > 0).all()

    @pytest.mark.parametrize("joined", [False, True])
    def test_a_session_survives_a_long_network_outage(
        self, conn, docker_omero_server, joined
    ):
        import socket

        from omero_annotate_ai.errors import ConnectionFailed
        from omero_annotate_ai.omero.simple_connection import (
            SimpleOMEROConnection,
            ensure_connected,
        )

        host, port = docker_omero_server["host"], docker_omero_server["port"]
        key = conn.getSession().getUuid().val
        used = conn
        if joined:  # as a saved login does
            used = SimpleOMEROConnection().join_session(host, key, port)
        drop_network(used)
        with socket.create_server(("127.0.0.1", 0)) as silent:
            used.host = "127.0.0.1"
            for wrong in (1, 1, silent.getsockname()[1]):  # refused, no answer
                used.port = wrong
                with pytest.raises(ConnectionFailed):
                    ensure_connected(used)
        used.host, used.port = host, port

        ensure_connected(used)

        assert used.getSession().getUuid().val == key
        if joined:
            used.close()

    def test_an_ended_session_logs_in_again_from_memory(
        self, conn, docker_omero_server
    ):
        from omero_annotate_ai.omero.simple_connection import ensure_connected

        key = conn.getSession().getUuid().val
        end_session(docker_omero_server, key)

        ensure_connected(conn)

        assert conn.getSession().getUuid().val != key
        assert conn.getObject("Experimenter", conn.getUserId()) is not None

    def test_a_session_key_login_cannot_outlive_its_session(
        self, conn, docker_omero_server
    ):
        from omero_annotate_ai.errors import ConnectionFailed
        from omero_annotate_ai.omero.simple_connection import (
            SimpleOMEROConnection,
            ensure_connected,
        )

        p = docker_omero_server
        keyed = SimpleOMEROConnection().join_session(
            p["host"], conn.getSession().getUuid().val, port=p["port"]
        )
        assert keyed.getObject("Experimenter", keyed.getUserId()) is not None
        end_session(p, conn.getSession().getUuid().val)

        with pytest.raises(ConnectionFailed, match="connect again"):
            ensure_connected(keyed)

    def test_closing_a_joined_session_leaves_it_running(
        self, conn, docker_omero_server
    ):
        from omero_annotate_ai.omero.simple_connection import SimpleOMEROConnection

        p = docker_omero_server
        joined = SimpleOMEROConnection().join_session(
            p["host"], conn.getSession().getUuid().val, port=p["port"]
        )
        joined.close()

        assert conn.keepAlive()  # the session it came from still works

    def test_a_new_session_keeps_the_group(self, conn, docker_omero_server):
        import uuid

        from omero.model import ExperimenterGroupI, PermissionsI
        from omero.rtypes import rbool, rstring

        from omero_annotate_ai.omero.simple_connection import ensure_connected

        group = ExperimenterGroupI()
        group.name = rstring(f"oai-reconnect-{uuid.uuid4().hex[:8]}")
        group.ldap = rbool(False)
        group.details.permissions = PermissionsI("rw----")
        other = conn.getAdminService().createGroup(group)
        assert conn.setGroupForSession(other)  # root may enter any group
        ensure_connected(conn)  # records the group the session works in
        end_session(docker_omero_server, conn.getSession().getUuid().val)

        ensure_connected(conn)

        assert conn.getEventContext().groupId == other
