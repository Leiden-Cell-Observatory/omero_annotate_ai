"""The parts in which micro-SAM reads an image. No Qt, no model.

micro-SAM sees everything at one small size, so a large image is read in tiles, as its
own tools do it: a core of 512 pixels, and 128 more on every side so that an object on
the edge of the core is seen whole. An image of at most 768 pixels is one tile.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache

CORE = 512
HALO = 128

Box = tuple[slice, slice]
Shape = tuple[int, int]


@dataclass(frozen=True, slots=True)
class Tile:
    """``core``: the pixels it answers for; ``crop``: the pixels micro-SAM reads."""

    number: int
    core: Box
    crop: Box


@lru_cache(maxsize=16)
def tiles(shape: Shape) -> tuple[Tile, ...]:
    """The tiles of an image, row by row."""
    if max(shape) <= CORE + 2 * HALO:
        whole = slice(0, shape[0]), slice(0, shape[1])
        return (Tile(0, whole, whole),)
    rows, columns = (_along(side) for side in shape)
    return tuple(
        Tile(number, (y[0], x[0]), (y[1], x[1]))
        for number, (y, x) in enumerate((y, x) for y in rows for x in columns)
    )


def _along(side: int) -> list[Box]:
    """Core and crop of each tile along one side of the image."""
    return [
        (
            slice(start, min(start + CORE, side)),
            slice(max(start - HALO, 0), min(start + CORE + HALO, side)),
        )
        for start in range(0, side, CORE)
    ]


def tile_at(shape: Shape, y: float, x: float) -> Tile:
    """The tile whose core holds a position (the nearest one from outside)."""
    y, x = int(y), int(x)  # a mouse is somewhere on a pixel
    return min(tiles(shape), key=lambda tile: _away(tile.core, y, x))


def tile_for_box(shape: Shape, box: Sequence[float]) -> Tile:
    """The tile for a box ``(y0, x0, y1, x1)``: by its middle if the crop holds all of
    the box, else the one that holds most of it."""
    y0, x0, y1, x1 = box
    middle = tile_at(shape, (y0 + y1) / 2, (x0 + x1) / 2)

    def held(tile: Tile) -> float:
        rows, columns = tile.crop
        height = min(y1, rows.stop) - max(y0, rows.start)
        width = min(x1, columns.stop) - max(x0, columns.start)
        return max(height, 0) * max(width, 0)

    return max((middle, *tiles(shape)), key=held)


def nearest(
    shape: Shape, view: Sequence[float] | None = None, *, only: bool = False
) -> list[Tile]:
    """The tiles in the order in which they are worth reading: those in ``view``
    ``(y0, x0, y1, x1)`` (None: all) from its middle outwards, then the others."""
    y0, x0, y1, x1 = view or (0, 0, *shape)
    middle = (y0 + y1) / 2, (x0 + x1) / 2

    def seen(tile: Tile) -> bool:
        rows, columns = tile.core
        down = rows.start < y1 and rows.stop > y0
        return down and columns.start < x1 and columns.stop > x0

    found = sorted(tiles(shape), key=lambda t: (not seen(t), _away(t.core, *middle)))
    return [tile for tile in found if seen(tile)] if only else found


def _away(box: Box, y: float, x: float) -> tuple[float, float]:
    """How far a position is from ``box`` (0 inside), then from its middle."""
    rows, columns = box
    outside = max(rows.start - y, y - (rows.stop - 1), 0) + max(
        columns.start - x, x - (columns.stop - 1), 0
    )
    middle = abs((rows.start + rows.stop) / 2 - y) + abs(
        (columns.start + columns.stop) / 2 - x
    )
    return outside, middle
