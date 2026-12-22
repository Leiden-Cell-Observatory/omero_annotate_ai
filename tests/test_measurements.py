"""Labels and measurements: the folder, its label images and its tables."""

import numpy as np
import pandas as pd
import pytest
import tifffile
from bioimage_annotation_schema import datamodel as bas

from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.errors import IntegrityError
from omero_annotate_ai.processing.measurements import saving
from omero_annotate_ai.trainingset import TrainingSet
from tests.fakes import FakeImage, FakeImageSource, create_set, omero_set

pytestmark = pytest.mark.unit


class Source(FakeImageSource):
    """Images with a name, channels (``{image: names}``) and a plate, as on OMERO."""

    def __init__(self, arrays, channels, names=None):
        super().__init__(arrays)
        self.of_image, self.names = channels, names or {}

    def get_image(self, image_id):
        found = super().get_image(image_id)
        image = FakeImage(found.image_id, self.names.get(found.image_id, found.name))
        image.getPlate = lambda: type("P", (), {"getName": lambda _: "Plate 1"})()
        return image

    def channel_names(self, image):
        return list(self.of_image[image.image_id])


def two_objects(pixels):
    """9 and 16 pixels, with labels that are not consecutive."""
    mask = np.zeros(np.asarray(pixels).shape, np.uint16)
    mask[1:4, 1:4] = 9
    mask[8:12, 8:12] = 4000
    return mask


def annotate(ts, limit=None, mask=two_objects):
    return ts.annotate(ScriptedAnnotator(mask, limit=limit))


def make(
    tmp_path, n=3, channels=("GFP",), names=None, wells=None, stack=None, change=None
):
    """``n`` images of 16x16 pixels; channel c of image i holds 10*i + c."""
    config, _, omero = omero_set(tmp_path, n_images=n)
    if change:
        change(config)
    values = np.arange(len(channels), dtype=np.uint16)[None, :, None, None, None]
    whole = np.ones((1, 1, 1, 16, 16), np.uint16)
    arrays = {i: whole * (10 * i + values) for i in range(1, n + 1)}
    if stack is not None:
        arrays[1] = stack
    source = Source(arrays, dict.fromkeys(arrays, channels), names)
    ts = create_set(config, source, omero, tmp_path / "home")
    for row in ts.rows:
        if wells:
            row.well, row.field, row.well_metadata = wells[row.image_id]
    if wells:
        ts.write_table(ts.rows)
    return ts, source, omero


def save(ts, tmp_path):
    """The two tables."""
    out = tmp_path / "out"
    list(saving(ts, out))
    return tuple(
        pd.read_csv(out / f"{name}.csv", keep_default_na=False)
        for name in ("objects", "images")
    )


class TestTables:
    def test_a_row_per_object_and_per_image(self, tmp_path):
        wells = {
            1: ("B10", "0", {"drug": "DMSO"}),
            2: ("B2", "1", {"drug": "x", "Well": "mine"}),
        }
        ts, source, _ = make(tmp_path, n=2, channels=("DAPI", "GFP"), wells=wells)
        source.arrays[2][0, 1, 0, 8:12, 8:10] = 41  # half of the second object
        annotate(ts)
        objects, images = save(ts, tmp_path)
        first = {
            "image": "img2",
            "image_id": 2,
            "plate": "Plate 1",
            "well": "B2",
            "field": 2,
            "Well_2": "mine",  # the well's own key
            "drug": "x",
            "label_image": "Plate-1_B2_2.tif",
            "checked_by_person": "yes",
        }
        assert objects.iloc[1].to_dict() == {
            **first,
            "label": 2,
            "area_px": 16,
            "area_um2": pytest.approx(16 * 0.325**2),
            "centroid_y": 9.5,
            "centroid_x": 9.5,
            "mean_intensity_DAPI": 20,
            "mean_intensity_GFP": 31,
        }
        assert images.iloc[0].to_dict() == {
            **first,
            "objects": 2,
            "mean_area_px": 12.5,
            "mean_area_um2": pytest.approx(12.5 * 0.325**2),
        }
        assert list(images["well"]) == ["B2", "B10"]
        labels = tifffile.imread(tmp_path / "out/labels/Plate-1_B2_2.tif")
        assert labels.dtype == np.uint16
        assert (labels[8:12, 8:12] == 2).all() and labels.sum() == 9 + 32

    def test_an_image_without_objects_counts_as_zero(self, tmp_path):
        ts, source, _ = make(tmp_path, n=2)
        source.pixel_size = (None, None, None)
        annotate(ts, mask=lambda p: two_objects(p) * (np.asarray(p).max() == 10))
        objects, images = save(ts, tmp_path)
        assert list(images["objects"]) == [2, 0]
        assert list(images["mean_area_px"]) == ["12.5", ""]
        assert list(objects["image"]) == ["img1", "img1"]
        assert set(objects["area_um2"]) == {""}  # not known

    def test_no_objects_at_all(self, tmp_path):
        ts, _, _ = make(tmp_path, n=1)
        annotate(ts, mask=lambda p: two_objects(p) * 0)
        objects, images = save(ts, tmp_path)
        assert len(objects) == 0 and "mean_intensity_GFP" in objects
        assert list(images["objects"]) == [0]

    def test_more_than_65535_objects(self, tmp_path):
        stack = np.ones((1, 1, 1, 256, 257), np.uint16)
        ts, _, _ = make(tmp_path, n=1, stack=stack)
        annotate(
            ts, mask=lambda p: np.arange(1, p.size + 1, dtype="u4").reshape(p.shape)
        )
        objects, _ = save(ts, tmp_path)
        labels = tifffile.imread(tmp_path / "out/labels/img1.tif")
        assert labels.max() == len(objects) == 256 * 257

    def test_images_of_the_same_name_do_not_overwrite_each_other(self, tmp_path):
        ts, _, _ = make(tmp_path, n=2, names={1: "a/b.tif", 2: "A/B.tif"})
        annotate(ts)
        _, images = save(ts, tmp_path)
        assert set(images["label_image"]) == {"A-B.tif", "a-b_2.tif"}

    def test_excluded_and_open_images_are_left_out(self, tmp_path):
        ts, _, _ = make(tmp_path)
        session = ts.start_session(batch_size=1)
        batch = session.next_batch()
        session.exclude(batch, batch.items[0].annotation_id)
        session.finish()
        annotate(ts, limit=1)
        _, images = save(ts, tmp_path)
        (saved,) = [r for r in ts.rows if r.processed and not r.excluded]
        assert list(images["image"]) == [saved.image_name]

    def test_timepoints_slices_and_parts_are_kept_apart(self, tmp_path):
        def change(config):
            config.sampling.timepoints.mode = "all"
            config.sampling.z_slices.mode = "all"
            config.sampling.patches = bas.Patches(
                width=8, height=8, per_image=1, random=False
            )

        stack = np.ones((2, 1, 2, 16, 16), np.uint16)
        stack[1] = 7
        ts, _, _ = make(tmp_path, n=1, stack=stack, change=change)
        annotate(ts, mask=lambda p: np.ones(p.shape, np.uint16))
        objects, _ = save(ts, tmp_path)
        assert sorted(objects["label_image"]) == [
            f"img1_t{t}_s{s}_x0_y0.tif" for t in (1, 2) for s in (1, 2)
        ]
        of_time = objects.groupby("timepoint")["mean_intensity_GFP"].mean()
        assert of_time.to_dict() == {1: 1, 2: 7}


class TestPixels:
    @pytest.mark.parametrize(
        ("projection", "values"), [(None, (100, 200)), ("min", (100, 201))]
    )
    def test_a_column_holds_the_channel_it_is_named_after(
        self, tmp_path, projection, values
    ):
        """Also where the channels have another order. In a projected set the drawn
        channel is projected as it was seen, the others by their maximum."""

        def change(config):
            config.projection = projection

        ts, source, _ = make(tmp_path, n=2, channels=("DAPI", "GFP"), change=change)
        source.of_image[2] = ("GFP", "DAPI")
        for i, order in ((1, (100, 200)), (2, (200, 100))):
            source.arrays[i] = np.ones((1, 2, 2, 16, 16), np.uint16)
            for c, value in enumerate(order):
                source.arrays[i][0, c] = np.array([value, value + 1])[:, None, None]
        for row in ts.rows:
            row.z_start, row.z_end = (0, 1) if projection else (-1, -1)
        annotate(ts)
        objects, _ = save(ts, tmp_path)
        assert set(objects["mean_intensity_DAPI"]) == {values[0]}
        assert set(objects["mean_intensity_GFP"]) == {values[1]}

    def test_the_labelled_channel_has_another_name_in_one_image(self, tmp_path):
        def change(config):
            config.projection = "min"

        ts, source, _ = make(tmp_path, n=2, channels=("BF",), change=change)
        source.of_image[2] = ("Brightfield",)
        for i in (1, 2):
            source.arrays[i] = np.ones((1, 1, 2, 16, 16), np.uint16)
            source.arrays[i][0, 0, 1] = 9
        for row in ts.rows:
            row.z_start, row.z_end = 0, 1
        annotate(ts)
        objects, _ = save(ts, tmp_path)
        assert set(objects["mean_intensity_BF"]) == {"", "1"}
        assert set(objects["mean_intensity_Brightfield"]) == {"", "1"}

    def test_volumes_are_refused(self, tmp_path):
        ts, _, _ = make(tmp_path, n=1)
        annotate(ts)
        ts.rows[0].is_volumetric = True
        with pytest.raises(ValueError, match="only flat images"):
            next(saving(ts, tmp_path / "out"))

    def test_a_changed_image_stops_it_and_leaves_no_tables(self, tmp_path):
        ts, source, _ = make(tmp_path, n=1)
        annotate(ts)
        save(ts, tmp_path)
        source.arrays[1] += 1
        with pytest.raises(IntegrityError, match="when they were labelled"):
            list(saving(ts, tmp_path / "out"))
        assert not list((tmp_path / "out").glob("*.csv"))

    def test_the_labels_of_a_colleague_are_fetched_and_counted(self, tmp_path):
        ts, source, omero = make(tmp_path, n=2)
        annotate(ts, limit=1)
        colleague = TrainingSet.open(
            ts.table_id,
            omero.conn(),
            home=tmp_path / "other",
            image_source=source,
            omero_writes=omero,
        )
        annotate(colleague)
        _, images = save(ts, tmp_path)
        assert list(images["objects"]) == [2, 2]
        assert list(images["checked_by_person"]) == ["yes", "yes"]
        assert [r.n_objects for r in ts.units()] == [2, 2]


class TestReadme:
    def test_who_made_the_labels_and_what_a_person_checked(self, tmp_path):
        ts, _, _ = make(tmp_path)
        annotate(ts, limit=1)
        ts.prepare_external()
        by_model = [r.annotation_id for r in ts.rows if not r.processed]
        for key in by_model:
            tifffile.imwrite(
                ts.bundle_dir / "external_output" / f"{key}_mask.tif",
                two_objects(np.zeros((16, 16))),
            )
        ts.collect_masks(tool="Cellpose 4.2.1.1", model="organoids")
        ts.history.check(by_model[:1])
        _, images = save(ts, tmp_path)
        assert sorted(images["checked_by_person"]) == ["no", "yes", "yes"]
        text = (tmp_path / "out/README.txt").read_text(encoding="utf-8")
        assert text.splitlines()[:3] == [
            '6 objects in 3 images of the set "fake_set".',
            "A person drew, corrected or accepted the labels of 2 images.",
            "Cellpose 4.2.1.1 (model organoids) made the labels of 2 images.",
        ]
        assert "tester" not in text
