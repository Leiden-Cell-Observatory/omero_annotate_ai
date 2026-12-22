"""Image sources: where the annotation pipeline reads pixels from."""

from .base import (
    PROJECTIONS,
    UNKNOWN_SIZE,
    ImageMeta,
    ImageSource,
    PixelSize,
    Region,
    clamp_region,
    focus_slice,
    most_pixels,
    project,
    read_unit,
)
from .omero import OmeroImageSource
from .zarr import ZarrImage, ZarrImageSource


def make_image_source(config, conn=None) -> ImageSource:
    """The ImageSource a config asks for: OME-Zarr for ``source: zarr``, else OMERO."""
    if getattr(config, "source", "omero") == "zarr":
        return ZarrImageSource(level=config.zarr.level)
    return OmeroImageSource(conn)


__all__ = [
    "PROJECTIONS",
    "UNKNOWN_SIZE",
    "ImageMeta",
    "ImageSource",
    "OmeroImageSource",
    "PixelSize",
    "Region",
    "ZarrImage",
    "ZarrImageSource",
    "clamp_region",
    "focus_slice",
    "make_image_source",
    "most_pixels",
    "project",
    "read_unit",
]
