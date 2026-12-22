"""Save for CellProfiler: the folder, its images, label images and load_data.csv."""

import imageio.v3 as iio
import numpy as np
import pandas as pd
import pytest
import tifffile
from bioimage_annotation_schema import datamodel as bas

from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.errors import IntegrityError
from omero_annotate_ai.processing.cellprofiler import (
    _tile,
    save_for_cellprofiler,
    saving,
)
from omero_annotate_ai.trainingset import TrainingSet
from tests.fakes import FakeImage, FakeImageSource, create_set, omero_set

pytestmark = pytest.mark.unit


class _Image(FakeImage):
    """A FakeImage that also names its channels and plate, as OMERO's does."""

    def __init__(self, image_id, name, channels, plate):
        super().__init__(image_id, name)
        self._channels, self._plate = channels, plate

    def getChannelLabels(self):
        return self._channels

    def getPlate(self):
        class _Plate:
            getName = staticmethod(lambda: self._plate)

        return _Plate() if self._plate else None


class Source(FakeImageSource):
    def __init__(self, arrays, channels, names=None, plate="Plate 1"):
        super().__init__(arrays)
        self.channels, self.names, self.plate = channels, names or {}, plate

    def get_image(self, image_id):
        found = super().get_image(image_id)
        name = self.names.get(found.image_id, found.name)
        return _Image(found.image_id, name, self.channels, self.plate)

    def channel_names(self, image):  # of each image itself, as OMERO's source does
        return list(image.getChannelLabels())


def two_objects(pixels):
    """Two objects with labels that are not consecutive."""
    mask = np.zeros(np.asarray(pixels).shape, np.uint16)
    mask[1:4, 1:4] = 9
    mask[8:12, 8:12] = 4000
    return mask


def annotate(ts, limit=None, mask=two_objects):
    return ts.annotate(ScriptedAnnotator(mask, limit=limit))


def make(tmp_path, n_images=3, channels=("GFP",), names=None, wells=None, **config_set):
    """A set over ``n_images`` 16x16 images; channel c of image i holds 10*i + c."""
    config, _, omero = omero_set(tmp_path, n_images=n_images)
    for key, value in config_set.items():
        setattr(config, key, value)
    arrays = {}
    for i in range(1, n_images + 1):
        stack = np.zeros((1, len(channels), 1, 16, 16), np.uint16)
        for c in range(len(channels)):
            stack[0, c] = 10 * i + c
        arrays[i] = stack
    source = Source(arrays, list(channels), names)
    ts = create_set(config, source, omero, tmp_path / "home")
    for row in ts.rows:
        if wells:
            row.well, row.well_metadata = wells[row.image_id]
    if wells:
        ts.write_table(ts.rows)
    return ts, source, omero


def read(csv_path):
    return pd.read_csv(csv_path, dtype=str, keep_default_na=False)


class TestFolder:
    def test_one_row_and_files_per_annotated_image(self, tmp_path):
        wells = {
            1: ("B2", {"drug": "DMSO"}),
            2: ("B3", {"drug": "x", "dose (uM)": "5"}),
        }
        ts, _, _ = make(tmp_path, n_images=2, wells=wells)
        annotate(ts)
        csv_path = save_for_cellprofiler(ts, tmp_path / "out")

        assert csv_path == (tmp_path / "out" / "load_data.csv").resolve()
        table = read(csv_path)
        assert list(table.columns) == [
            "Image_FileName_GFP",
            "Image_PathName_GFP",
            "Image_ObjectsFileName_Objects",
            "Image_ObjectsPathName_Objects",
            "Metadata_Image",
            "Metadata_Plate",
            "Metadata_Well",
            "Metadata_Checked",
            "Metadata_dose_uM",
            "Metadata_drug",
        ]
        first = table.iloc[0]
        ids = {r.image_id: r.annotation_id for r in ts.rows}
        assert first["Image_FileName_GFP"] == f"{ids[1]}_GFP.tif"
        assert first["Image_PathName_GFP"] == str((tmp_path / "out").resolve())
        assert first["Metadata_Image"] == "img1"
        assert first["Metadata_Plate"] == "Plate 1"
        assert list(table["Metadata_Well"]) == ["B2", "B3"]
        assert list(table["Metadata_drug"]) == ["DMSO", "x"]
        assert list(table["Metadata_dose_uM"]) == ["", "5"]
        image = tifffile.imread(tmp_path / "out" / first["Image_FileName_GFP"])
        assert image.dtype == np.uint16
        assert (image == 10).all()

    def test_label_values_are_consecutive_uint16(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=1)
        annotate(ts)
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        labels = tifffile.imread(
            tmp_path / "out" / table["Image_ObjectsFileName_Objects"][0]
        )
        assert labels.dtype == np.uint16
        assert sorted(np.unique(labels)) == [0, 1, 2]
        assert (labels[1:4, 1:4] == 1).all()

    def test_more_than_65535_objects_is_an_error(self, tmp_path):
        config, _, omero = omero_set(tmp_path, n_images=1)
        source = Source({1: np.ones((1, 1, 1, 256, 257), np.uint16)}, ["GFP"])
        ts = create_set(config, source, omero, tmp_path / "home")

        def too_many(pixels):
            return np.arange(1, pixels.size + 1, dtype=np.uint32).reshape(pixels.shape)

        annotate(ts, mask=too_many)
        with pytest.raises(ValueError, match="65,535"):
            save_for_cellprofiler(ts, tmp_path / "out")

    def test_same_image_name_in_two_wells_overwrites_nothing(self, tmp_path):
        wells = {1: ("B2", {}), 2: ("C3", {})}
        ts, _, _ = make(
            tmp_path, n_images=2, names={1: "site_1", 2: "site_1"}, wells=wells
        )
        annotate(ts)
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        assert list(table["Metadata_Image"]) == ["site_1", "site_1"]
        assert table["Image_FileName_GFP"].nunique() == 2
        values = [
            tifffile.imread(tmp_path / "out" / name)[0, 0]
            for name in table["Image_FileName_GFP"]
        ]
        assert values == [10, 20]
        assert len(list((tmp_path / "out").glob("*.tif"))) == 4

    def test_names_keep_letters_digits_and_underscores(self, tmp_path):
        ts, _, _ = make(
            tmp_path,
            n_images=1,
            channels=("BF (10x)", "488", "gfp", "GFP", "objects"),
            classes=[bas.AnnotationClass(name="tumour organoid")],
        )
        annotate(ts)
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        names = [c[15:] for c in table.columns if c.startswith("Image_FileName_")]
        assert names == ["BF_10x", "ch488", "gfp", "GFP_2", "objects_2"]
        assert "Image_ObjectsFileName_tumour_organoid" in table.columns
        assert "Image_ObjectsPathName_tumour_organoid" in table.columns
        # no file overwrites another, also where file names ignore case
        files = [p.name.lower() for p in (tmp_path / "out").glob("*.tif")]
        assert len(files) == len(set(files)) == 6

    def test_excluded_and_open_images_are_left_out(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=3)
        session = ts.start_session(batch_size=1)
        batch = session.next_batch()
        session.exclude(batch, batch.items[0].annotation_id)
        session.finish()
        annotate(ts, limit=1)
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        excluded = batch.items[0].annotation_id
        (saved,) = [r for r in ts.rows if r.processed and not r.excluded]
        assert list(table["Metadata_Image"]) == [saved.image_name]
        assert not list((tmp_path / "out").glob(f"{excluded}_*"))

    def test_nothing_outlined_is_an_error(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=1)
        with pytest.raises(ValueError, match="No outlined images"):
            save_for_cellprofiler(ts, tmp_path / "out")

    def test_a_rerun_gives_the_same_result(self, tmp_path):
        ts, _, _ = make(tmp_path)
        annotate(ts)
        out = tmp_path / "out"

        def snapshot():
            return {p.name: p.read_bytes() for p in out.iterdir()}

        save_for_cellprofiler(ts, out)
        first = snapshot()
        save_for_cellprofiler(ts, out)
        assert snapshot() == first

    def test_progress_counts_the_images(self, tmp_path):
        ts, _, _ = make(tmp_path)
        annotate(ts)
        seen = []
        save_for_cellprofiler(
            ts, tmp_path / "out", progress=lambda *step: seen.append(step)
        )
        assert seen == [(1, 3), (2, 3), (3, 3)]

    def test_a_microgram_does_not_become_a_gram(self, tmp_path):
        """Both characters for micro: the sign and the Greek letter."""
        wells = {
            1: (
                "B2",
                {
                    "Dose [\N{MICRO SIGN}M]": "5",
                    "Fc [\N{GREEK SMALL LETTER MU}g/ml]": "2",
                },
            )
        }
        ts, _, _ = make(tmp_path, n_images=1, wells=wells)
        annotate(ts)
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        assert list(table.columns)[-2:] == ["Metadata_Dose_uM", "Metadata_Fc_ug_ml"]


class TestPlaces:
    """Rows of one image say which timepoint, slice or part they are."""

    def save(self, tmp_path, stack, change, wells=None):
        config, _, omero = omero_set(tmp_path, n_images=1)
        change(config)
        source = Source({1: stack}, ["GFP"])
        ts = create_set(config, source, omero, tmp_path / "home")
        for row in ts.rows:
            row.well_metadata = wells or {}
        annotate(ts, mask=lambda pixels: np.ones(pixels.shape, np.uint16))
        return read(save_for_cellprofiler(ts, tmp_path / "out"))

    def test_timepoints(self, tmp_path):
        def change(config):
            config.sampling.timepoints.mode = "all"

        stack = np.zeros((3, 1, 1, 16, 16), np.uint16)
        stack[:, 0, 0] += np.arange(1, 4, dtype=np.uint16)[:, None, None]
        table = self.save(tmp_path, stack, change, wells={"Timepoint": "24 h"})
        pixels = {
            t: int(tifffile.imread(tmp_path / "out" / name).max())
            for t, name in zip(
                table["Metadata_Timepoint"], table["Image_FileName_GFP"], strict=True
            )
        }
        assert pixels == {"0": 1, "1": 2, "2": 3}
        assert set(table["Metadata_Timepoint_2"]) == {"24 h"}  # the well's own key
        assert "Metadata_ZSlice" not in table and "Metadata_PatchX" not in table

    def test_slices(self, tmp_path):
        def change(config):
            config.sampling.z_slices.mode = "all"

        table = self.save(tmp_path, np.ones((1, 1, 2, 16, 16), np.uint16), change)
        assert list(table["Metadata_ZSlice"]) == ["0", "1"]

    def test_parts(self, tmp_path):
        def change(config):
            config.sampling.patches = bas.Patches(
                width=8, height=8, per_image=2, random=False
            )

        table = self.save(tmp_path, np.ones((1, 1, 1, 16, 16), np.uint16), change)
        places = set(
            zip(table["Metadata_PatchX"], table["Metadata_PatchY"], strict=True)
        )
        assert len(places) == 2 and ("0", "0") in places


class TestChannelOrder:
    def save(self, tmp_path, names, projection=None):
        """Images whose channels are called ``names[image_id]``; DAPI holds 100, GFP
        200, and in a stack the second slice one more."""
        value = {"DAPI": 100, "GFP": 200}
        arrays = {}
        for i, channels in names.items():
            stack = np.zeros((1, len(channels), 2, 16, 16), np.uint16)
            for c, name in enumerate(channels):
                stack[0, c, 0] = value.get(name, 50)
                stack[0, c, 1] = value.get(name, 50) + 1
            arrays[i] = stack

        class Named(Source):
            def get_image(self, image_id):
                image = super().get_image(image_id)
                image._channels = names[image.image_id]
                return image

        config, _, omero = omero_set(tmp_path, n_images=len(names))
        config.projection = projection
        ts = create_set(config, Named(arrays, []), omero, tmp_path / "home")
        annotate(ts)
        return read(save_for_cellprofiler(ts, tmp_path / "out"))

    @pytest.mark.parametrize(
        ("projection", "values"), [(None, (100, 200)), ("min", (100, 201))]
    )
    def test_a_file_named_after_a_channel_holds_that_channel(
        self, tmp_path, projection, values
    ):
        """In every image, projected in the same way."""
        names = {1: ["DAPI", "GFP"], 2: ["GFP", "DAPI"]}
        table = self.save(tmp_path, names, projection)
        for column, value in zip(("DAPI", "GFP"), values, strict=True):
            for name in table[f"Image_FileName_{column}"]:
                assert (tifffile.imread(tmp_path / "out" / name) == value).all()
        methods = (tmp_path / "out" / "methods.txt").read_text()
        assert "drawn on DAPI in 1 image and on GFP in 1 image" in methods

    def test_other_names_are_not_guessed(self, tmp_path):
        names = {1: ["DAPI", "GFP"], 2: ["DAPI", "GFP"], 3: ["Hoechst", "GFP"]}
        with pytest.raises(ValueError, match="img3 .*Hoechst, GFP.* img1 .*DAPI, GFP"):
            self.save(tmp_path, names)
        assert not (tmp_path / "out" / "load_data.csv").exists()

    def test_equal_names_in_one_image_stay_in_their_order(self, tmp_path):
        table = self.save(tmp_path, {1: ["GFP", "GFP"], 2: ["GFP", "GFP"]})
        assert "Image_FileName_GFP_2" in table
        names = {1: ["GFP", "GFP", "DAPI"], 2: ["DAPI", "GFP", "GFP"]}
        with pytest.raises(ValueError, match="img2"):
            self.save(tmp_path / "other", names)


class TestOutlineSheets:
    @pytest.mark.parametrize("dtype", [np.float32, np.uint16, bool])
    def test_an_image_is_bright_enough_to_judge_whatever_its_values(self, dtype):
        """Floats between 0 and 0.2 were nearly black."""
        noise = np.random.default_rng(0).random((64, 64)) * 0.2
        pixels = {
            np.float32: noise.astype(np.float32),
            np.uint16: (noise * 1000).astype(np.uint16),
            bool: noise > 0.1,
        }[dtype]
        tile = np.asarray(_tile(pixels, np.zeros((64, 64), np.uint16), ""))
        assert tile.max() > 240 and tile[:320].min() < 15

    def test_an_image_without_contrast_or_with_missing_values(self):
        labels = np.zeros((8, 8), np.uint16)
        assert np.asarray(_tile(np.full((8, 8), 7, np.uint16), labels, "")).max() == 0
        pixels = np.linspace(0, 1, 64, dtype=np.float32).reshape(8, 8)
        pixels[0, 0] = np.nan
        assert np.asarray(_tile(pixels, labels, "")).max() > 240

    def test_every_image_is_on_a_page_with_its_outlines_in_pink(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=31)
        annotate(ts)
        save_for_cellprofiler(ts, tmp_path / "out")
        pages = sorted((tmp_path / "out").glob("outlines_*.png"))
        assert [p.name for p in pages] == ["outlines_01.png", "outlines_02.png"]
        first, second = (iio.imread(p) for p in pages)
        assert first.shape[1] > second.shape[1]  # 30 tiles, then 1
        assert (second == (245, 107, 181)).all(axis=-1).any()

    def test_pages_of_an_earlier_save_do_not_stay(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=1)
        annotate(ts)
        (tmp_path / "out").mkdir()
        (tmp_path / "out" / "outlines_07.png").write_bytes(b"old")
        save_for_cellprofiler(ts, tmp_path / "out")
        assert [p.name for p in (tmp_path / "out").glob("*.png")] == ["outlines_01.png"]


class TestMethods:
    def test_says_who_or_what_made_the_outlines(self, tmp_path):
        ts, _, _ = TestChecked()._model_set(tmp_path)
        save_for_cellprofiler(ts, tmp_path / "out")
        text = (tmp_path / "out" / "methods.txt").read_text(encoding="utf-8")
        assert text.splitlines()[:3] == [
            '6 objects were outlined in 3 images of the set "fake_set".',
            "A person drew, corrected or accepted the outlines of 1 image.",
            "Cellpose 4.2.1.1 (model organoids) made the outlines of 2 images, of "
            "which a person checked 0.",
        ]
        assert "tester" not in text

    def test_says_what_is_not_included(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=3)
        session = ts.start_session(batch_size=1)
        batch = session.next_batch()
        session.exclude(batch, batch.items[0].annotation_id)
        session.finish()
        annotate(ts, limit=1)
        save_for_cellprofiler(ts, tmp_path / "out")
        text = (tmp_path / "out" / "methods.txt").read_text(encoding="utf-8")
        assert "Images left out on purpose: 1." in text
        assert "Images not outlined, so not included: 1." in text


class TestPixels:
    def test_a_projected_set_saves_projected_channels(self, tmp_path):
        config, _, omero = omero_set(tmp_path, n_images=1)
        stack = np.zeros((1, 2, 3, 16, 16), np.uint16)
        for z, (a, b) in enumerate(((1, 2), (5, 9), (3, 4))):
            stack[0, 0, z], stack[0, 1, z] = a, b
        config.projection = "min"
        config.display.context_channels = [1]
        source = Source({1: stack}, ["BF", "GFP"])
        ts = create_set(config, source, omero, tmp_path / "home")
        annotate(ts)
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))

        def value(channel):
            return tifffile.imread(
                tmp_path / "out" / table[f"Image_FileName_{channel}"][0]
            )

        assert (value("BF") == 1).all()  # as drawn on
        assert (value("GFP") == 9).all()  # fluorescence on top is the brightest

    def test_a_changed_image_stops_the_save(self, tmp_path):
        ts, source, _ = make(tmp_path, n_images=1)
        annotate(ts)
        source.arrays[1] += 1
        with pytest.raises(IntegrityError, match="no longer match"):
            save_for_cellprofiler(ts, tmp_path / "out")
        assert not (tmp_path / "out" / "load_data.csv").exists()

    def test_a_colleagues_mask_is_fetched_from_omero(self, tmp_path):
        ts, source, omero = make(tmp_path, n_images=2)
        annotate(ts, limit=1)
        colleague = TrainingSet.open(
            ts.table_id,
            omero.conn(),
            home=tmp_path / "other",
            image_source=source,
            omero_writes=omero,
        )
        annotate(colleague)
        theirs = colleague.rows[1].annotation_id
        assert not (ts.bundle_dir / "annotation_output" / f"{theirs}_mask.tif").exists()

        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        assert sorted(table["Metadata_Image"]) == ["img1", "img2"]
        assert list(table["Metadata_Checked"]) == ["yes", "yes"]
        labels = tifffile.imread(tmp_path / "out" / f"{theirs}_objects.tif")
        assert sorted(np.unique(labels)) == [0, 1, 2]


class TestChecked:
    def _model_set(self, tmp_path, n_images=3):
        """Image 1 outlined by hand, the rest by a model."""
        ts, source, omero = make(tmp_path, n_images=n_images)
        annotate(ts, limit=1)
        ts.prepare_external()
        for row in ts.rows:
            if not row.processed:
                tifffile.imwrite(
                    ts.bundle_dir / "external_output" / f"{row.annotation_id}_mask.tif",
                    two_objects(np.zeros((16, 16))),
                )
        ts.collect_masks(tool="Cellpose 4.2.1.1", model="organoids")
        return ts, source, omero

    def checked(self, ts, tmp_path):
        """Metadata_Checked in the order of ``ts.rows`` (the first one by hand)."""
        table = read(save_for_cellprofiler(ts, tmp_path / "out"))
        by_file = dict(
            zip(table["Image_FileName_GFP"], table["Metadata_Checked"], strict=True)
        )
        return [by_file[f"{r.annotation_id}_GFP.tif"] for r in ts.rows]

    def test_model_outlines_nobody_saw_are_not_checked(self, tmp_path):
        ts, _, _ = self._model_set(tmp_path)
        assert self.checked(ts, tmp_path) == ["yes", "no", "no"]

    def test_a_model_outline_somebody_looked_at_is_checked(self, tmp_path):
        ts, _, _ = self._model_set(tmp_path)
        ts.save_checked([ts.rows[1].annotation_id])
        assert self.checked(ts, tmp_path) == ["yes", "yes", "no"]

    def test_a_corrected_model_outline_is_checked(self, tmp_path):
        ts, _, _ = self._model_set(tmp_path)

        def one_object(pixels, saved):
            return saved // 4000  # drops the small object

        ts.review(
            ScriptedAnnotator(two_objects, review_fn=one_object),
            ids=[ts.rows[2].annotation_id],
        )
        assert self.checked(ts, tmp_path) == ["yes", "no", "yes"]

    def test_hand_outlines_copied_into_an_all_images_set_are_checked(self, tmp_path):
        ts, _, _ = make(tmp_path, n_images=1)
        ts.describe(extensions={"omero_annotate_ai": {"outlined_in": 5}})
        ts.prepare_external()
        name = f"{ts.rows[0].annotation_id}_mask.tif"
        tifffile.imwrite(
            ts.bundle_dir / "external_output" / name, two_objects(np.zeros((16, 16)))
        )
        ts.collect_masks()  # as a run on all images copies hand outlines
        assert self.checked(ts, tmp_path) == ["yes"]

    def test_saving_can_be_stopped_after_any_image(self, tmp_path):
        ts, _, _ = self._model_set(tmp_path)
        steps = saving(ts, tmp_path / "out")
        assert next(steps) == (1, 3)
        steps.close()
        assert not list((tmp_path / "out").glob("*.csv"))
