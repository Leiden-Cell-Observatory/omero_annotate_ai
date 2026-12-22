"""ImageSource backed by an OMERO BlitzGateway connection."""

from __future__ import annotations

from typing import Any

import numpy as np

from .base import ImageMeta, Region, clamp_region
from .uri import omero_uri, parse_omero_uri

# OMERO pixel type names that differ from numpy's (omero.gateway.OMERO_NUMPY_TYPES).
_OMERO_TO_NUMPY_DTYPE = {"float": "float32", "double": "float64", "bit": "bool"}


def _micrometres(get_size: Any) -> float | None:
    """A pixel size in micrometres. OMERO stores a value and its unit; one that is no
    length (``PIXEL``, ``REFERENCEFRAME``) or not positive says nothing."""
    try:
        length = get_size(units="MICROMETER")
        return length.getValue() if length and length.getValue() > 0 else None
    except Exception:  # noqa: BLE001 - omero-py raises a bare Exception for those units
        return None


class OmeroImageSource:
    """Read images from OMERO. Handles are BlitzGateway ``ImageWrapper`` objects."""

    def __init__(self, conn: Any):
        self.conn = conn

    def get_image(self, image: Any) -> Any:
        """Look up an image by OMERO id or ``omero:image:<id>`` URI."""
        if self.conn is None:
            raise ValueError("OMERO connection is required to read images")
        image_id = image if isinstance(image, int) else parse_omero_uri(image)
        if image_id is None:
            raise LookupError(f"{image!r} is not an OMERO image")
        found = self.conn.getObject("Image", image_id)
        if found is None:
            raise LookupError(f"OMERO image {image_id} not found or not accessible")
        return found

    def metadata(self, image: Any) -> ImageMeta:
        return ImageMeta(
            image_uri=omero_uri(image.getId()),
            name=image.getName(),
            size_t=image.getSizeT(),
            size_c=image.getSizeC(),
            size_z=image.getSizeZ(),
            size_y=image.getSizeY(),
            size_x=image.getSizeX(),
            dtype=_OMERO_TO_NUMPY_DTYPE.get(
                image.getPixelsType(), str(image.getPixelsType())
            ),
            pixel_size=(
                _micrometres(image.getPixelSizeZ),
                _micrometres(image.getPixelSizeY),
                _micrometres(image.getPixelSizeX),
            ),
        )

    def channel_names(self, image: Any) -> list[str]:
        return [str(label) for label in image.getChannelLabels()]

    def read_plane(
        self, image: Any, *, t: int, c: int, z: int, region: Region | None = None
    ) -> np.ndarray:
        pixels = image.getPrimaryPixels()
        if region is None:
            return np.asarray(pixels.getPlane(z, c, t))
        tile = clamp_region(region, image.getSizeY(), image.getSizeX())
        return np.asarray(pixels.getTile(z, c, t, tile))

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
        return np.stack(
            [
                self.read_plane(image, t=t, c=c, z=z, region=region)
                for z in range(z_start, z_end + 1)
            ]
        )
