"""The sample image of the New set dialog (no OpenGL needed)."""

from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qtpy")

from omero_annotate_ai.app import sample  # noqa: E402
from omero_annotate_ai.app.sample import SampleView  # noqa: E402
from tests.fakes import FakeImageSource  # noqa: E402

pytestmark = pytest.mark.napari


def at_once(fn, done, failed):
    """The IO worker, without a thread."""
    try:
        value = fn()
    except Exception as exc:  # noqa: BLE001 - as the worker does
        failed(exc)
    else:
        done(value)


@pytest.fixture
def view(qtbot):
    widget = SampleView(at_once)
    qtbot.addWidget(widget)
    return widget


class TestPixels:
    def test_large_stacks_show_their_middle(self):
        meta = SimpleNamespace(size_z=20, size_y=4000, size_x=5000, dtype="uint16")
        x, y, width, height = sample.read_region(meta)
        assert width * height * 20 * 2 <= sample.MAX_READ_BYTES
        assert abs((x + width / 2) - 2500) <= 1 and abs((y + height / 2) - 2000) <= 1
        meta = SimpleNamespace(size_z=1, size_y=2048, size_x=2048, dtype="uint16")
        assert sample.read_region(meta) is None

    def test_16_bit_images_with_a_narrow_range_are_not_black(self):
        plane = np.linspace(300, 420, 10_000).reshape(100, 100).astype(np.uint16)
        grey = sample.for_screen(plane)
        assert grey.min() == 0 and grey.max() == 255 and 100 < grey.mean() < 155

    def test_an_even_image_is_grey_and_says_nothing_about_the_background(self):
        even = np.full((3, 8, 8), 7, np.uint8)
        assert (sample.for_screen(even[0]) == 127).all()
        assert not sample.prepare(even).bright_background

    def test_a_bright_background_is_noticed(self):
        nuclei = np.full((1, 60, 60), 100, np.uint16)
        nuclei[0, 20:40, 20:40] = 4000
        assert not sample.prepare(nuclei).bright_background
        assert sample.prepare(5000 - nuclei).bright_background

    def test_projections_are_compared_where_there_is_detail(self):
        volume = np.zeros((2, 90, 120), np.uint16)
        volume[0, 60:80, 80:110] = np.indices((20, 30)).sum(0) % 2 * 900
        x, y, width, height = sample.prepare(volume).detail
        assert (width, height) == (40, 30)
        assert x <= 80 and x + width >= 110 and y <= 60 and y + height >= 80

    def test_a_very_small_image_has_a_detail_too(self):
        x, y, width, height = sample.prepare(np.zeros((2, 1, 2), np.uint8)).detail
        assert (x, y) == (0, 0) and width >= 1 and height == 1

    def test_channels_on_top_are_added_in_their_colour(self):
        base, top = np.zeros((2, 2), np.uint8), np.full((2, 2), 200, np.uint8)
        r, g, b = sample.blend(base, [(top, "green")])[0, 0]
        assert g == 200 and r < 30 and b < 50


class TestSampleView:
    def test_an_image_without_the_channel_says_so(self, view):
        view.set_channels(3, [])
        view.open(
            FakeImageSource({1: np.ones((1, 2, 1, 8, 8), np.uint8)}), 1, "Well B2"
        )
        assert view.caption.text() == "Well B2 has no channel 4."
        assert view.picture.image is None

    def test_a_failed_read_leaves_no_image(self, view):
        view.open(FakeImageSource({}), 1, "Well B2")
        assert "could not be read" in view.caption.text()

    def test_the_caption_ends_without_reading(self, view):
        pixels = np.random.default_rng(0).integers(0, 99, (1, 1, 3, 8, 8), np.uint8)
        view.set_projection("focus")
        view.open(FakeImageSource({1: pixels}), 1, "Well B2")
        assert "reading" not in view.caption.text()
        assert "of 3" in view.caption.text()
