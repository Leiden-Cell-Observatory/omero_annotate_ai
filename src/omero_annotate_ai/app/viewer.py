# pyright: reportAttributeAccessIssue=false, reportUnknownMemberType=false
"""An image and its labels in napari, as layers with fixed names.

The layers stay when another image is shown, so what the user set in napari (opacity,
brush size, contour, which channels are visible) stays too. Everything a tool or a model
does to the labels goes through the Labels layer, whose own undo takes it back.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from napari.layers import Image, Labels, Points, Shapes
from qtpy.QtCore import QTimer
from skimage.measure import label as connected
from skimage.measure import regionprops

from ..bundle import input_path, mask_path, pixel_digest, read_tiff
from ..rows import Row
from ..sources import read_unit

IMAGE, LABELS = "Image", "Labels"
POINTS, BOX = "Points", "Box"
"""What micro-SAM was shown of the object that is selected."""
FOUND = ("cyan", "yellow", "magenta", "orange", "lime", "red", "white")
"""The outlines of the models that are compared."""


def found_colour(place: int) -> str:
    """The colour of a model wherever it is listed: by its place in the list."""
    return FOUND[place % len(FOUND)]


SPECK = 0.1
"""A separate piece of a label smaller than this share of its largest piece is a slip of
the brush, not another object."""


class Viewer:
    """The part of a napari viewer the app works with."""

    def __init__(self, viewer: Any) -> None:
        self.napari = viewer
        self.labels: Labels | None = None
        """The labels of the image shown."""
        self._removing = False
        viewer.layers.events.removed.connect(self._put_back)

    def show(
        self,
        pixels: np.ndarray,
        labels: np.ndarray | None,
        *,
        channel: tuple[str, str] = (IMAGE, "gray"),
        context: Mapping[str, np.ndarray] | None = None,
        colormaps: Mapping[str, str] | None = None,
        others: Mapping[str, tuple[np.ndarray, str]] | None = None,
        editable: bool = False,
    ) -> None:
        """Show an image with its labels (None: without), in place of the one before.

        ``channel``: its name and colormap. ``context``: other channels of the image, by
        name, hidden until the user shows them. ``others``: more labels, each in one
        colour.
        """
        wanted = {channel[0]: pixels, **(context or {})}
        extra = others or {}
        mine = (LABELS,) if editable or labels is not None else ()
        self.show_prompt()
        self.clear_found()
        for layer in list(self.napari.layers):
            ours = layer.metadata.get("omero_annotate")
            if ours and layer.name not in (*wanted, *extra, *mine, POINTS, BOX):
                self._remove(layer)
        for name, plane in reversed(wanted.items()):  # the labelled channel on top
            colormap = channel[1] if name == channel[0] else (colormaps or {}).get(name)
            self._show_channel(name, plane, colormap, shown=name == channel[0])
        for name, (mask, colour) in extra.items():
            self._show_labels(name, np.array(mask, np.uint32), colour).editable = False
        self.labels = None
        if mine:
            data = np.zeros(pixels.shape[:2], np.uint32) if labels is None else labels
            self.labels = self._show_labels(LABELS, np.array(data, np.uint32))
            self.labels.editable = editable
            self.napari.layers.selection.active = self.labels
        self.napari.reset_view()

    def show_labels(self, labels: np.ndarray) -> None:
        """Other labels, only to look at, on the image that is shown."""
        self.labels = self._show_labels(LABELS, np.array(labels, np.uint32))
        self.labels.editable = False
        self.napari.layers.selection.active = self.labels

    def clear(self) -> None:
        """No image."""
        for layer in list(self.napari.layers):
            if layer.metadata.get("omero_annotate"):
                self._remove(layer)
        self.labels = None

    # --- what is shown on top, for a while --------------------------------------------

    def show_prompt(
        self,
        points: Sequence[tuple[float, float, bool]] = (),
        box: Sequence[float] | None = None,
        around: Sequence[Sequence[float]] = (),
        line: Sequence[Sequence[float]] = (),
    ) -> None:
        """What micro-SAM was given: the points (green: belongs to the object, red: does
        not), and the box, or what was drawn ``around`` the object; ``line``: one that
        is being drawn across it."""
        rectangle = [] if box is None or len(around) else [np.reshape(box, (2, 2))]
        layer = self._ours(POINTS)
        if layer is not None or points:
            places = np.array([p[:2] for p in points], float).reshape(-1, 2)
            if layer is None:
                layer = self._add_on_top(
                    Points(places, name=POINTS, size=1, canvas_size_limits=(10, 10))
                )
            layer.data = places
            layer.face_color = ["lime" if p[2] else "red" for p in points] or "lime"
            layer.selected_data = set()
        layer = self._ours(BOX)
        if layer is not None or rectangle or len(around) or len(line):
            if layer is None:
                layer = self._add_on_top(Shapes(ndim=2, name=BOX))
            layer.data = []
            look = {
                "edge_color": "lime",
                "face_color": "transparent",
                "edge_width": max(1, self.napari.dims.range[-1].stop / 400),
            }
            if rectangle:
                layer.add_rectangles(rectangle, **look)
            if len(around) > 2:
                layer.add_polygons([np.array(around, float)], **look)
            if len(line) > 1:
                layer.add_paths([np.array(line, float)], **look)

    def show_found(self, name: str, labels: np.ndarray, colour: str) -> None:
        """The outlines a model found, on top of the labels."""
        self._drop(name)
        layer = Labels(labels, name=name, colormap={None: colour, 0: "transparent"})
        layer.contour, layer.opacity, layer.editable = 2, 1, False
        layer.metadata["found"] = colour
        self._add_on_top(layer)

    def only_found(self, name: str) -> None:
        """Hide what the other models found."""
        for layer in self.napari.layers:
            if layer.metadata.get("found"):
                layer.visible = layer.name == name

    def clear_found(self) -> None:
        for layer in [x for x in self.napari.layers if x.metadata.get("found")]:
            self._remove(layer)

    def _drop(self, name: str) -> None:
        layer = self._ours(name)
        if layer is not None:
            self._remove(layer)

    def _add_on_top(self, layer: Any) -> Any:
        """The labels stay the layer the tools work on."""
        layer.metadata["omero_annotate"] = True
        self.napari.layers.append(layer)
        if self.labels in self.napari.layers:
            self.napari.layers.selection.active = self.labels
        return layer

    def _remove(self, layer: Any) -> None:
        self._removing = True
        try:
            self.napari.layers.remove(layer)
        finally:
            self._removing = False

    def _put_back(self, event: Any) -> None:
        """The layers of the image stay when the user throws one away: labels drawn in a
        layer that is not on screen would be saved all the same."""
        layer, index = event.value, event.index
        if self._removing or not layer.metadata.get("omero_annotate"):
            return
        if layer.name in (POINTS, BOX) or layer.metadata.get("found"):
            return

        def put_back() -> None:
            if layer not in self.napari.layers and self._ours(layer.name) is None:
                self.napari.layers.insert(index, layer)

        QTimer.singleShot(0, put_back)

    def _ours(self, name: str) -> Any:
        found = (x for x in self.napari.layers if x.name == name)
        return next((x for x in found if x.metadata.get("omero_annotate")), None)

    def _show_channel(
        self, name: str, plane: np.ndarray, colormap: str | None, *, shown: bool
    ) -> None:
        layer = self._ours(name)
        if layer is None:
            layer = Image(
                plane,
                name=name,
                colormap=colormap or "gray",
                blending="additive",
                visible=shown,
                metadata={"omero_annotate": True},
            )
            below = [
                i for i, x in enumerate(self.napari.layers) if isinstance(x, Labels)
            ]
            self.napari.layers.insert(
                min(below, default=len(self.napari.layers)), layer
            )
        else:
            layer.data = plane
            if layer.contrast_limits != layer.metadata["contrast"]:
                return  # the user has set it: that stays, as opacity and colour do
        low, high = np.percentile(plane[::4, ::4], (0.1, 99.9))
        layer.reset_contrast_limits_range()
        layer.contrast_limits = float(low), float(max(high, low + 1))
        layer.metadata["contrast"] = layer.contrast_limits

    def _show_labels(self, name: str, data: np.ndarray, colour: str = "") -> Labels:
        layer = self._ours(name)
        if layer is None:
            more: dict[str, Any] = (
                {"colormap": {None: colour, 0: "transparent"}} if colour else {}
            )
            layer = Labels(data, name=name, metadata={"omero_annotate": True}, **more)
            self.napari.layers.append(layer)
        else:
            layer.data = data
            layer._reset_history()  # noqa: SLF001 - undo must not reach the image before
            layer._overlays["polygon"].points = []  # noqa: SLF001
        layer.selected_label = 1
        layer.metadata["used"] = int(data.max(initial=0))
        return layer

    def view(self) -> tuple[float, float, float, float]:
        """The part of the image on screen, as ``(y0, x0, y1, x1)``."""
        if self.labels is None:
            return 0, 0, 1, 1
        (y0, x0), (y1, x1) = self.labels.corner_pixels
        return float(y0), float(x0), float(y1), float(x1)


# --- Labels -------------------------------------------------------------------------------


def _next_number(layer: Labels) -> int:
    """A number no label had since the image was opened: what is remembered of a label
    that was undone must not go to another one."""
    present = int(np.asarray(layer.data).max())
    return max(present, layer.metadata.get("used", 0)) + 1


def add_object(
    layer: Labels, mask: np.ndarray, at: tuple[int, int] | None = None
) -> int:
    """Add what a model outlined as a new label, where there is none yet; its number, or
    0 when there is nothing. One piece, as a model also leaves specks: the one at pixel
    ``at``, else the largest."""
    labels = np.asarray(layer.data)
    pieces = np.asarray(connected(mask.astype(bool) & (labels == 0), connectivity=1))
    chosen = int(pieces[at]) if at else _largest(pieces)
    if not chosen:
        return 0
    piece = pieces == chosen
    number = _next_number(layer)
    layer.data_setitem(np.nonzero(piece), number)
    layer.selected_label = layer.metadata["used"] = number
    return number


def change_object(
    layer: Labels,
    number: int,
    mask: np.ndarray,
    inside: Sequence[tuple[int, int]],
    seen: tuple[slice, slice],
) -> None:
    """Replace label ``number`` by a better outline, in one step for undo: the piece
    that covers most of the label, and those at the pixels ``inside``. Other labels stay
    as they are, and so does what lies outside ``seen``, the part the model looked at.
    """
    labels = np.asarray(layer.data)
    own = labels == number
    unseen = own.copy()
    unseen[seen] = False
    free = own | (labels == 0)
    pieces = np.asarray(connected((mask.astype(bool) & free) | unseen, connectivity=1))
    chosen = {int(pieces[at]) for at in inside} | {_largest(pieces[own])}
    chosen |= set(np.unique(pieces[unseen]).tolist())
    piece = np.isin(pieces, list(chosen - {0}))
    if piece.any():
        index = np.nonzero(own | piece)
        layer.data_setitem(
            index, np.where(piece[index], number, 0).astype(labels.dtype)
        )


def _largest(pieces: np.ndarray) -> int:
    """The number of the largest piece; 0 for none."""
    sizes = np.bincount(pieces.ravel(), minlength=1)
    sizes[0] = 0
    return int(sizes.argmax())


def add_found(layer: Labels, found: np.ndarray) -> list[int]:
    """Add the objects a model found where there are no labels yet: one that lies for
    more than half on a label is left out. The new numbers."""
    labels = np.asarray(layer.data)
    _, numbered = np.unique(found, return_inverse=True)
    numbered = numbered.reshape(found.shape)
    if found.min() > 0:  # no background at all
        numbered += 1
    free = np.where(labels == 0, numbered, 0)
    size = np.bincount(numbered.ravel())
    left = np.bincount(free.ravel(), minlength=size.size)
    keep = np.flatnonzero((left > 0) & (left >= 0.5 * size))
    keep = keep[keep > 0]
    new = np.zeros(size.size, np.uint32)
    start = _next_number(layer)
    new[keep] = np.arange(start, start + keep.size)
    index = np.nonzero(new[free])
    if keep.size:
        layer.data_setitem(index, new[free[index]])
        layer.metadata["used"] = start + keep.size - 1
    return new[keep].tolist()


def finish_polygon(layer: Labels) -> None:
    """Paint the polygon that is being drawn, if there is one."""
    polygon = layer._overlays["polygon"]  # noqa: SLF001
    polygon.points = polygon.points[:-1]  # the last one is where the mouse is
    polygon.add_polygon_to_labels(layer)


def new_label(layer: Labels) -> None:
    """What is drawn next is another object."""
    layer.selected_label = _next_number(layer)


def remove_label(layer: Labels, number: int) -> None:
    layer.data_setitem(np.nonzero(np.asarray(layer.data) == number), 0)


def separate(labels: np.ndarray) -> tuple[np.ndarray, int]:
    """Two objects drawn with the same number are two objects: each separate piece gets
    its own. The labels, and how many numbers were added."""
    pieces = regionprops(connected(labels, connectivity=2))
    largest: dict[int, float] = {}
    for piece in pieces:
        number = int(labels[tuple(piece.coords[0])])
        largest[number] = max(largest.get(number, 0), piece.area)
    result, added, kept = labels.copy(), 0, set[int]()
    for piece in sorted(pieces, key=lambda p: -p.area):
        number = int(labels[tuple(piece.coords[0])])
        if number in kept and piece.area >= SPECK * largest[number]:
            added += 1
            result[tuple(piece.coords.T)] = int(labels.max()) + added
        kept.add(number)
    return result, added


def count(labels: np.ndarray) -> int:
    """How many objects there are."""
    return int(np.count_nonzero(np.unique(labels)))


# --- Reading an image to look at (on the IO worker) ---------------------------------------


def read_pixels(ts: Any, row: Row) -> np.ndarray:
    """The channel that is labelled: the folder's copy if it is the labelled one, else
    from where the images are. One only planned for OMERO has no folder."""
    if ts.is_local or ts.table_id is not None:
        path = input_path(ts.bundle_dir, row.annotation_id)
        if path.exists():
            pixels = read_tiff(path, lambda: path.stat().st_size)  # saved uncompressed
            if row.input_digest is None or pixel_digest(pixels) == row.input_digest:
                return pixels
    ts.ensure_connected()
    return read_unit(ts.image_source, row, ts.config.label_channel())


def read_labels(ts: Any, row: Row) -> np.ndarray | None:
    """The saved labels: the folder's copy if it is the one in the table, else the file
    on OMERO. None without labels, or when they are in neither place.

    Unlike ``TrainingSet.saved_mask`` a download is not kept in the set's folder:
    looking at everybody's labels must not leave copies there that a later repair
    reports as different once a colleague corrects them.
    """
    if not row.processed or row.excluded:
        return None
    path = mask_path(ts.bundle_dir, row.annotation_id)
    if path.exists():
        mask = read_tiff(path, lambda: ts.most_pixels(row))
        if ts.is_local or row.label_id is None or pixel_digest(mask) == row.mask_digest:
            return mask
    if not ts.is_local and row.label_id is not None:
        ts.ensure_connected()
        return ts.download_mask(row, row.label_id)
    return None
