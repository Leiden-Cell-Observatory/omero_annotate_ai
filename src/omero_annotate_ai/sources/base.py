"""Backend-neutral interface for reading images.

The annotation pipeline reads pixels and image sizes only through an ``ImageSource``.
An image is identified by an opaque *handle* that the source hands out from
``get_image`` - an OMERO ``ImageWrapper`` for :class:`OmeroImageSource` - so callers
never depend on what a handle is.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from ..rows import Row

# (x, y, width, height) in pixels, as OMERO's getTile takes it.
Region = tuple[int, int, int, int]

PixelSize = tuple[float | None, float | None, float | None]
"""Size of a pixel along (z, y, x) in micrometres; None where the image does not say."""

UNKNOWN_SIZE: PixelSize = (None, None, None)

PROJECTIONS = ("max", "min", "focus")
"""How a z-stack can be projected to one plane (``AnnotationConfig.projection``)."""


@dataclass(frozen=True)
class ImageMeta:
    """Name and 5D size of one image."""

    image_uri: str  # omero:image:<id> or the OME-Zarr image URL
    name: str
    size_t: int
    size_c: int
    size_z: int
    size_y: int
    size_x: int
    dtype: str  # numpy dtype name, e.g. "uint16" or "float32"
    pixel_size: PixelSize = UNKNOWN_SIZE


def clamp_region(region: Region, size_y: int, size_x: int) -> Region:
    """Clip ``region`` to the image, as numpy slicing would.

    Raises:
        ValueError: If the region starts outside the image.
    """
    x, y, width, height = region
    if not (0 <= x < size_x and 0 <= y < size_y):
        raise ValueError(
            f"Region {region} starts outside the image ({size_x}x{size_y})"
        )
    return x, y, min(width, size_x - x), min(height, size_y - y)


@runtime_checkable
class ImageSource(Protocol):
    """Where the pipeline gets images from."""

    def get_image(self, image_id: Any, /) -> Any:
        """Return the handle for ``image_id``; raise ``LookupError`` if it does not exist."""
        ...

    def metadata(self, image: Any) -> ImageMeta:
        """Return the name and sizes of ``image``."""
        ...

    def channel_names(self, image: Any) -> list[str]:
        """Return the names of the channels, or nothing when the image has none."""
        ...

    def read_plane(
        self, image: Any, *, t: int, c: int, z: int, region: Region | None = None
    ) -> np.ndarray:
        """Return one plane as ``(y, x)``, cropped to ``region`` when given."""
        ...

    def read_volume(
        self,
        image: Any,
        *,
        t: int,
        c: int,
        z_start: int,
        z_end: int,
        region: Region | None = None,
    ) -> np.ndarray:
        """Return planes ``z_start..z_end`` (inclusive) as ``(z, y, x)``."""
        ...


def sharpest(volume: np.ndarray) -> int:
    """The sharpest slice of a ``(z, y, x)`` stack: the one whose Laplacian varies
    most (a common focus measure for brightfield stacks)."""
    import cv2

    return int(
        np.argmax(
            [
                float(cv2.Laplacian(plane.astype(np.float64), cv2.CV_64F).var())
                for plane in volume
            ]
        )
    )


def project(volume: np.ndarray, how: str) -> np.ndarray:
    """A ``(z, y, x)`` stack projected to one ``(y, x)`` plane, in the same data type.

    ``max`` and ``min`` per pixel; ``focus`` is the :func:`sharpest` slice.

    Raises:
        ValueError: ``how`` is not one of :data:`PROJECTIONS`.
    """
    if how == "max":
        return volume.max(axis=0)
    if how == "min":
        return volume.min(axis=0)
    if how == "focus":
        return volume[sharpest(volume)]
    raise ValueError(f"Unknown projection {how!r}; use one of {', '.join(PROJECTIONS)}")


def _region(row: Row) -> Region | None:
    if row.is_patch and row.patch_width > 0 and row.patch_height > 0:
        return (row.patch_x, row.patch_y, row.patch_width, row.patch_height)
    return None


def focus_slice(source: ImageSource, row: Row) -> int:
    """The slice a ``focus`` row shows, in every channel: the recorded one, else the
    sharpest of its slices (within its patch) in the channel it is annotated on."""
    if row.z_slice >= 0:
        return row.z_slice
    volume = source.read_volume(
        source.get_image(row.image_uri),
        t=max(row.timepoint, 0),
        c=max(row.channel, 0),
        z_start=row.z_start,
        z_end=row.z_end,
        region=_region(row),
    )
    return row.z_start + sharpest(volume)


def most_pixels(source: ImageSource, row: Row) -> int:
    """How many pixels a mask of the row's unit can have, from its image."""
    image = source.metadata(source.get_image(row.image_uri))
    plane = image.size_y * image.size_x
    if (region := _region(row)) is not None:
        plane = min(plane, region[2] * region[3])
    return plane * (image.size_z if row.is_volumetric else 1)


def read_unit(source: ImageSource, row: Row, channel: int) -> np.ndarray:
    """The pixels of one tracking-table row in ``channel``, at native bit depth.

    Returns its plane or patch as ``(y, x)`` (a projected row's stack projected), or
    its volume as ``(z, y, x)``.
    """
    image = source.get_image(row.image_uri)
    t, z, region = max(row.timepoint, 0), max(row.z_slice, 0), _region(row)
    if row.projection == "focus":
        z = focus_slice(source, row)
    elif row.projection:
        volume = source.read_volume(
            image, t=t, c=channel, z_start=row.z_start, z_end=row.z_end, region=region
        )
        return project(volume, row.projection)
    if row.is_volumetric:
        valid = 0 <= row.z_start <= row.z_end
        z_start, z_end = (row.z_start, row.z_end) if valid else (z, z)
        return source.read_volume(
            image, t=t, c=channel, z_start=z_start, z_end=z_end, region=region
        )
    return source.read_plane(image, t=t, c=channel, z=z, region=region)
