"""The parts in which micro-SAM reads an image (``app/tiles.py``)."""

import numpy as np
import pytest

from omero_annotate_ai.app.tiles import nearest, tile_at, tile_for_box, tiles

pytestmark = pytest.mark.unit


class TestTiles:
    @pytest.mark.parametrize("shape", [(90, 90), (768, 768), (300, 768)])
    def test_a_small_image_is_one_tile(self, shape):
        (tile,) = tiles(shape)
        assert np.zeros(shape)[tile.crop].shape == np.zeros(shape)[tile.core].shape
        assert np.zeros(shape)[tile.core].shape == shape

    @pytest.mark.parametrize("shape", [(769, 100), (1200, 1200), (1024, 2000)])
    def test_the_cores_cover_every_pixel_once(self, shape):
        seen = np.zeros(shape, int)
        for number, tile in enumerate(tiles(shape)):
            assert tile.number == number
            seen[tile.core] += 1
            assert seen[tile.crop].size >= seen[tile.core].size
        assert (seen == 1).all()

    @pytest.mark.parametrize("shape", [(769, 100), (1200, 1200), (1100, 2000)])
    def test_as_micro_sam_cuts_an_image(self, shape):
        """Its own tiling is from bioimage-cpp (nifty): the same blocks."""
        blocking = pytest.importorskip("bioimage_cpp").utils.Blocking(
            [0, 0], list(shape), [512, 512]
        )
        assert blocking.number_of_blocks == len(tiles(shape))
        for tile in tiles(shape):
            block = blocking.get_block_with_halo(tile.number, [128, 128])
            for box, ours in (
                (block.inner_block, tile.core),
                (block.outer_block, tile.crop),
            ):
                theirs = zip(box.begin, box.end, strict=True)
                assert tuple(slice(*pair) for pair in theirs) == ours

    def test_a_point_belongs_to_the_core_that_holds_it(self):
        shape = (1200, 1200)
        for y, x in ((0, 0), (511, 511.9), (512, 512), (1199, 600)):
            tile = tile_at(shape, y, x)
            rows, columns = tile.core
            assert rows.start <= y < rows.stop and columns.start <= x < columns.stop
        assert tile_at(shape, -5, 5000) == tile_at(shape, 0, 1199)

    def test_a_box_goes_to_the_tile_that_shows_most_of_it(self):
        shape = (1200, 1200)
        assert tile_for_box(shape, (480, 480, 540, 540)) == tile_at(shape, 510, 510)
        wide = tile_for_box(shape, (100, 300, 200, 760))  # its middle is in tile 1
        assert wide.number == 1 or wide.crop[1].stop >= 760
        assert tile_for_box(shape, (0, 0, 1200, 1200)).number == 4

    def test_the_middle_of_the_view_comes_first(self):
        shape = (2048, 2048)  # 4 x 4
        assert len(nearest(shape)) == 16
        view = (1000, 1000, 1600, 2048)
        order = [t.number for t in nearest(shape, view)]
        seen = [t.number for t in nearest(shape, view, only=True)]
        assert order[0] == tile_at(shape, 1300, 1524).number
        assert order[: len(seen)] == seen
        assert sorted(seen) == [5, 6, 7, 9, 10, 11, 13, 14, 15]
