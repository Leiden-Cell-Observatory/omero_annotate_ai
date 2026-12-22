"""Tests for the ImageSource seam (omero_annotate_ai.sources)."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from omero_annotate_ai.sources import (
    ImageMeta,
    ImageSource,
    OmeroImageSource,
    clamp_region,
)
from omero_annotate_ai.sources.uri import (
    annotation_id,
    normalize_zarr_uri,
    omero_uri,
    parse_omero_uri,
    uri_key,
)


def make_omero_image(planes, image_id=7, name="img.tif", pixels_type="uint16"):
    """Mock ImageWrapper backed by a (t, c, z, y, x) array."""
    size_t, size_c, size_z, size_y, size_x = planes.shape
    image = Mock()
    image.getId.return_value = image_id
    image.getName.return_value = name
    image.getSizeT.return_value = size_t
    image.getSizeC.return_value = size_c
    image.getSizeZ.return_value = size_z
    image.getSizeY.return_value = size_y
    image.getSizeX.return_value = size_x
    image.getPixelsType.return_value = pixels_type
    pixels = Mock()
    pixels.getPlane.side_effect = lambda z, c, t: planes[t, c, z]
    pixels.getTile.side_effect = lambda z, c, t, tile: planes[
        t, c, z, tile[1] : tile[1] + tile[3], tile[0] : tile[0] + tile[2]
    ]
    image.getPrimaryPixels.return_value = pixels
    return image


@pytest.mark.unit
class TestClampRegion:
    def test_region_inside_image_is_unchanged(self):
        assert clamp_region((2, 3, 4, 5), size_y=20, size_x=20) == (2, 3, 4, 5)

    def test_region_past_the_edge_is_clipped(self):
        assert clamp_region((8, 6, 10, 10), size_y=10, size_x=12) == (8, 6, 4, 4)

    def test_region_starting_outside_image_raises(self):
        with pytest.raises(ValueError, match="outside"):
            clamp_region((12, 0, 4, 4), size_y=10, size_x=12)


@pytest.mark.unit
class TestOmeroImageSource:
    def setup_method(self):
        rng = np.random.default_rng(0)
        self.planes = rng.integers(0, 4000, size=(2, 3, 4, 10, 12), dtype=np.uint16)
        self.image = make_omero_image(self.planes)
        self.conn = Mock()
        self.conn.getObject.return_value = self.image
        self.source = OmeroImageSource(self.conn)

    def test_satisfies_protocol(self):
        assert isinstance(self.source, ImageSource)

    def test_get_image_accepts_omero_uri(self):
        assert self.source.get_image("omero:image:7") is self.image
        self.conn.getObject.assert_called_once_with("Image", 7)

    def test_get_image_rejects_non_omero_uri(self):
        with pytest.raises(LookupError, match="not an OMERO image"):
            self.source.get_image("https://h/p.zarr/B/2/0")

    def test_get_image_looks_up_by_id(self):
        assert self.source.get_image(7) is self.image
        self.conn.getObject.assert_called_once_with("Image", 7)

    def test_get_image_missing_raises_lookup_error(self):
        self.conn.getObject.return_value = None
        with pytest.raises(LookupError, match="42"):
            self.source.get_image(42)

    def test_get_image_without_connection_raises(self):
        with pytest.raises(ValueError, match="connection"):
            OmeroImageSource(None).get_image(7)

    def test_metadata(self):
        assert self.source.metadata(self.image) == ImageMeta(
            image_uri="omero:image:7",
            name="img.tif",
            size_t=2,
            size_c=3,
            size_z=4,
            size_y=10,
            size_x=12,
            dtype="uint16",
        )

    @pytest.mark.parametrize(
        "omero_type, numpy_name",
        [
            ("uint8", "uint8"),
            ("uint16", "uint16"),
            ("float", "float32"),
            ("double", "float64"),
        ],
    )
    def test_metadata_dtype_is_a_numpy_name(self, omero_type, numpy_name):
        image = make_omero_image(self.planes, pixels_type=omero_type)
        assert self.source.metadata(image).dtype == numpy_name

    @pytest.mark.parametrize(
        ("unit", "size"), [("NANOMETER", 0.65), ("MICROMETER", 650), ("PIXEL", None)]
    )
    def test_pixel_size_in_micrometres(self, unit, size):
        omero_model = pytest.importorskip("omero.model")
        from omero.model.enums import UnitsLength

        stored = omero_model.LengthI(650, getattr(UnitsLength, unit))
        self.image.getPixelSizeX = lambda units: omero_model.LengthI(
            stored, getattr(UnitsLength, units)
        )
        self.image.getPixelSizeZ = lambda units: None
        found = self.source.metadata(self.image).pixel_size
        assert (found[0], found[2]) == (None, size)

    def test_read_plane_full(self):
        plane = self.source.read_plane(self.image, t=1, c=2, z=3)
        np.testing.assert_array_equal(plane, self.planes[1, 2, 3])

    def test_read_plane_region_uses_get_tile(self):
        plane = self.source.read_plane(self.image, t=0, c=1, z=2, region=(2, 3, 4, 5))
        np.testing.assert_array_equal(plane, self.planes[0, 1, 2, 3:8, 2:6])
        self.image.getPrimaryPixels().getTile.assert_called_once_with(
            2, 1, 0, (2, 3, 4, 5)
        )

    def test_read_plane_region_past_edge_is_clipped(self):
        plane = self.source.read_plane(self.image, t=0, c=0, z=0, region=(8, 6, 10, 10))
        assert plane.shape == (4, 4)
        np.testing.assert_array_equal(plane, self.planes[0, 0, 0, 6:10, 8:12])

    def test_read_volume_is_z_y_x_inclusive(self):
        vol = self.source.read_volume(self.image, t=1, c=0, z_start=1, z_end=3)
        assert vol.shape == (3, 10, 12)
        np.testing.assert_array_equal(vol, self.planes[1, 0, 1:4])

    def test_read_volume_region(self):
        vol = self.source.read_volume(
            self.image, t=0, c=0, z_start=0, z_end=1, region=(0, 0, 5, 6)
        )
        assert vol.shape == (2, 6, 5)

    def test_float_pixels_keep_dtype(self):
        planes = np.full((1, 1, 1, 4, 4), 0.5, dtype=np.float32)
        image = make_omero_image(planes, pixels_type="float")
        plane = self.source.read_plane(image, t=0, c=0, z=0)
        assert plane.dtype == np.float32

    def test_read_error_propagates(self):
        self.image.getPrimaryPixels().getPlane.side_effect = RuntimeError("ice down")
        with pytest.raises(RuntimeError, match="ice down"):
            self.source.read_plane(self.image, t=0, c=0, z=0)


@pytest.mark.unit
class TestReadUnit:
    """read_unit: the pixels a tracking-table row refers to, from any ImageSource."""

    # (t, c, z, y, x), non-square, each voxel encoding its own coordinates.
    VOLUME = np.fromfunction(
        lambda t, c, z, y, x: x + 10 * y + 100 * z + 1000 * c, (1, 2, 3, 5, 7)
    ).astype(np.uint16)

    def _read(self, channel=0, **fields):
        from omero_annotate_ai.rows import Row
        from omero_annotate_ai.sources import read_unit
        from tests.fakes import FakeImageSource

        source = FakeImageSource({1: self.VOLUME})
        row = Row(image_id=1, image_name="a", annotation_id="u", **fields)
        return read_unit(source, row, channel), source.reads

    def test_plane_in_the_requested_channel_native_dtype(self):
        pixels, reads = self._read(channel=1, z_slice=2)
        np.testing.assert_array_equal(pixels, self.VOLUME[0, 1, 2])
        assert pixels.dtype == np.uint16
        assert reads == [("plane", 1, 0, 1, 2, None)]

    def test_unset_timepoint_and_z_read_the_first_plane(self):
        pixels, _ = self._read(timepoint=-1, z_slice=-1)
        np.testing.assert_array_equal(pixels, self.VOLUME[0, 0, 0])

    def test_patch_is_height_by_width_at_its_origin(self):
        pixels, _ = self._read(
            is_patch=True, patch_x=2, patch_y=1, patch_width=3, patch_height=2
        )
        np.testing.assert_array_equal(pixels, self.VOLUME[0, 0, 0, 1:3, 2:5])

    def test_volume_reads_its_z_range(self):
        pixels, reads = self._read(is_volumetric=True, z_start=1, z_end=2)
        np.testing.assert_array_equal(pixels, self.VOLUME[0, 0, 1:3])
        assert reads[0][:5] == ("volume", 1, 0, 0, (1, 2))

    def test_volume_patch_reads_its_region_in_every_plane(self):
        pixels, _ = self._read(
            is_volumetric=True,
            z_start=0,
            z_end=2,
            is_patch=True,
            patch_x=2,
            patch_y=1,
            patch_width=3,
            patch_height=2,
        )
        np.testing.assert_array_equal(pixels, self.VOLUME[0, 0, :, 1:3, 2:5])

    def test_volume_without_a_range_is_a_one_plane_stack(self):
        pixels, _ = self._read(is_volumetric=True, z_slice=1)
        np.testing.assert_array_equal(pixels, self.VOLUME[0, 0, 1:2])


class TestUri:
    def test_omero_round_trip(self):
        assert omero_uri(42) == "omero:image:42"
        assert parse_omero_uri("omero:image:42") == 42

    @pytest.mark.parametrize("value", ["https://x/y.zarr", "omero:image:abc", 42, None])
    def test_parse_non_omero_returns_none(self, value):
        assert parse_omero_uri(value) is None

    def test_normalize_http_drops_query_and_trailing_slash(self):
        assert (
            normalize_zarr_uri("https://h/p.zarr/B/2/0/?anonymous=true")
            == "https://h/p.zarr/B/2/0"
        )

    def test_normalize_local_path_is_absolute(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        assert normalize_zarr_uri("img.zarr/") == (tmp_path / "img.zarr").as_posix()

    def test_normalize_windows_path_uses_forward_slashes(self, monkeypatch):
        import ntpath
        import types

        from omero_annotate_ai.sources import uri as uri_module

        monkeypatch.setattr(
            uri_module, "os", types.SimpleNamespace(path=ntpath, sep="\\")
        )
        assert normalize_zarr_uri("C:\\data\\p.zarr\\B\\2\\") == "C:/data/p.zarr/B/2"

    def test_uri_key_is_stable_sha1_prefix(self):
        assert uri_key("omero:image:1") == "4ba674d4"
        assert uri_key("omero:image:2") != uri_key("omero:image:1")

    def test_annotation_id_forms(self):
        key = uri_key("omero:image:1")
        assert annotation_id("omero:image:1", 0, 3) == f"{key}_0_3"
        assert annotation_id("omero:image:1", 0, 3, patch=2) == f"{key}_0_3_2"
        assert annotation_id("omero:image:1", 1, 0, volumetric=True) == f"{key}_1_3d"
        assert (
            annotation_id("omero:image:1", 1, 0, volumetric=True, patch=0)
            == f"{key}_1_3d_0"
        )


@pytest.mark.unit
class TestZarrImageSource:
    @pytest.fixture(autouse=True)
    def _stores(self, ngff_stores):
        from omero_annotate_ai.sources.zarr import ZarrImageSource

        self.s = ngff_stores
        self.source = ZarrImageSource()
        self.Source = ZarrImageSource

    def test_satisfies_protocol(self):
        assert isinstance(self.source, ImageSource)

    def test_metadata_cyx_fills_missing_axes_with_one(self):
        meta = self.source.metadata(self.source.get_image(self.s["img04"]))
        assert meta == ImageMeta(
            image_uri=self.s["img04"],
            name="img04.zarr",
            size_t=1,
            size_c=2,
            size_z=1,
            size_y=64,
            size_x=80,
            dtype="uint16",
        )

    def test_metadata_tczyx_v05(self):
        meta = self.source.metadata(self.source.get_image(self.s["img05"]))
        assert (meta.size_t, meta.size_c, meta.size_z, meta.size_y, meta.size_x) == (
            2,
            2,
            3,
            32,
            40,
        )

    def test_pixel_size_and_channels_as_the_store_says(self, tmp_path):
        import zarr
        from ome_zarr.format import FormatV04
        from ome_zarr.writer import write_image

        group = zarr.open_group(str(tmp_path / "a.zarr"), mode="w", zarr_format=2)
        write_image(
            np.zeros((2, 3, 64, 64), np.uint16),
            group,
            fmt=FormatV04(),
            scale_factors=(2,),
            axes=[
                {"name": "c", "type": "channel"},
                {"name": "z", "type": "space"},  # no unit: unknown, not 1 um
                {"name": "y", "type": "space", "unit": "nanometer"},
                {"name": "x", "type": "space", "unit": "micrometer"},
            ],
            coordinate_transformations=[
                [{"type": "scale", "scale": [1, 2, 325 * f, 0.325 * f]}] for f in (1, 2)
            ],
            metadata={"omero": {"channels": [{"label": "DAPI"}, {"label": "GFP"}]}},
        )
        for level, size in ((0, 0.325), (1, 0.65)):
            source = self.Source(level=level)
            image = source.get_image(str(tmp_path / "a.zarr"))
            assert source.metadata(image).pixel_size == (None, size, size)

    def test_read_plane_cyx(self):
        image = self.source.get_image(self.s["img04"])
        np.testing.assert_array_equal(
            self.source.read_plane(image, t=0, c=1, z=0), self.s["arr04"][1]
        )

    def test_read_plane_region_and_clip(self):
        image = self.source.get_image(self.s["img04"])
        np.testing.assert_array_equal(
            self.source.read_plane(image, t=0, c=0, z=0, region=(10, 5, 8, 4)),
            self.s["arr04"][0, 5:9, 10:18],
        )
        assert self.source.read_plane(
            image, t=0, c=0, z=0, region=(70, 60, 20, 20)
        ).shape == (4, 10)

    def test_read_plane_tczyx(self):
        image = self.source.get_image(self.s["img05"])
        np.testing.assert_array_equal(
            self.source.read_plane(image, t=1, c=1, z=2), self.s["arr05"][1, 1, 2]
        )

    def test_read_volume_tczyx(self):
        image = self.source.get_image(self.s["img05"])
        vol = self.source.read_volume(image, t=1, c=0, z_start=0, z_end=2)
        np.testing.assert_array_equal(vol, self.s["arr05"][1, 0, 0:3])

    def test_read_volume_without_z_axis(self):
        image = self.source.get_image(self.s["img04"])
        assert self.source.read_volume(image, t=0, c=0, z_start=0, z_end=0).shape == (
            1,
            64,
            80,
        )

    def test_level_one(self):
        meta = self.Source(level=1).metadata(
            self.Source(level=1).get_image(self.s["img04"])
        )
        assert (meta.size_y, meta.size_x) == (32, 40)

    def test_level_too_high(self):
        with pytest.raises(ValueError, match="2 levels"):
            self.Source(level=5).get_image(self.s["img04"])

    def test_channel_out_of_range(self):
        image = self.source.get_image(self.s["img04"])
        with pytest.raises(IndexError, match="c=5"):
            self.source.read_plane(image, t=0, c=5, z=0)

    def test_missing_store(self, tmp_path):
        with pytest.raises(LookupError):
            self.source.get_image(str(tmp_path / "nope.zarr"))

    def test_plate_is_not_an_image(self):
        with pytest.raises(LookupError, match="not an image"):
            self.source.get_image(self.s["plate"])

    def test_handles_are_cached(self):
        assert self.source.get_image(self.s["img04"]) is self.source.get_image(
            self.s["img04"] + "/"
        )


S_BIAD855 = (
    "https://livingobjects.ebi.ac.uk/bioimaging-integrator-data/S-BIAD855/"
    "781ac3d7-673f-47be-a4d2-3fdf3f477047/781ac3d7-673f-47be-a4d2-3fdf3f477047.zarr"
)


@pytest.mark.slow
class TestZarrRemote:
    def test_discover_and_read_patch(self, tmp_path):
        pytest.importorskip("ome_zarr")
        requests = pytest.importorskip("requests")
        try:
            requests.head(S_BIAD855 + "/.zattrs", timeout=10).raise_for_status()
        except Exception as exc:
            pytest.skip(f"S-BIAD855 not reachable: {exc}")
        from omero_annotate_ai.core.annotation_config import ZarrConfig
        from omero_annotate_ai.sources.zarr import ZarrImageSource
        from omero_annotate_ai.sources.zarr_discovery import discover_zarr_images

        (ref,) = discover_zarr_images(ZarrConfig(uris=[S_BIAD855], wells=["B2"]))
        assert (ref.plate, ref.well, ref.field) == ("20585", "B2", "0")
        source = ZarrImageSource(level=1)
        image = source.get_image(ref.uri)
        patch = source.read_plane(image, t=0, c=2, z=0, region=(0, 0, 64, 64))
        assert patch.shape == (64, 64) and patch.dtype == np.uint16

    def test_idr_example_plans_a_local_set(self, tmp_path):
        """The IDR tutorial's MitoCheck plate: discovery, random frames, a local set."""
        pytest.importorskip("ome_zarr")
        requests = pytest.importorskip("requests")
        from omero_annotate_ai import TrainingSet, load_config_from_yaml

        root = Path(__file__).resolve().parents[1]
        config = load_config_from_yaml(
            str(root / "notebooks/marimo/configs/idr0013-mitocheck-zarr.yaml")
        )
        try:
            requests.head(
                config.zarr.uris[0] + "/.zattrs", timeout=10
            ).raise_for_status()
        except Exception as exc:
            pytest.skip(f"IDR OME-Zarr not reachable: {exc}")

        ts = TrainingSet.create(config, home=tmp_path)
        units = ts.units()
        assert [u.category for u in units].count("training") == 2
        assert [u.category for u in units].count("validation") == 1
        assert {u.well for u in units} <= {"A1", "B2", "C3", "D4"}
        assert all(0 <= u.timepoint < 93 for u in units)  # one random frame each


@pytest.mark.unit
class TestProject:
    def test_focus_picks_the_sharp_slice(self):
        from omero_annotate_ai.sources import project

        sharp = np.indices((32, 32)).sum(0) % 2 * 1000
        volume = np.stack(
            [np.full((32, 32), 500), sharp, np.full((32, 32), 500)]
        ).astype(np.uint16)
        assert np.array_equal(project(volume, "focus"), volume[1])

    def test_max_and_min_keep_the_data_type(self):
        from omero_annotate_ai.sources import project

        volume = np.stack([np.full((4, 4), v, np.uint16) for v in (1, 5, 3)])
        assert project(volume, "max").dtype == np.uint16
        assert (project(volume, "max") == 5).all()
        assert (project(volume, "min") == 1).all()

    def test_unknown_projection_is_refused(self):
        from omero_annotate_ai.sources import project

        with pytest.raises(ValueError, match="mean"):
            project(np.zeros((2, 4, 4)), "mean")
