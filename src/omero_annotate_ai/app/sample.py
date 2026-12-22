# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""A sample image in the *New set* dialog: what is drawn on, with the other channels
on top, projected the way the set will be.

A stack is read one slice per job, so the IO worker stays free for other calls and a
choice the user changed halfway costs one slice at most. The middle slice is shown as
soon as it is there. The projections come from ``sources.base.project``, as in the set.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np
from qtpy.QtCore import QRectF, Signal
from qtpy.QtGui import QColor, QImage, QPainter
from qtpy.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from ..sources.base import PROJECTIONS, ImageMeta, ImageSource, Region, project
from . import theme
from .contrast import contrast_limits
from .labels import wrapped

Run = Callable[
    [Callable[[], Any], Callable[[Any], None], Callable[[BaseException], None]], None
]
"""Run a function on the IO worker, then one of the callbacks on the main thread."""

MAX_READ_BYTES = 48 * 2**20
"""Most a channel's stack may take to read; larger ones show the middle of the image."""
_MIN_SIDE = 512
_SHOWN_SIDE = 1200  # pixels; the dialog never shows more
# The background of a transmitted-light image is about as bright as the objects, that of
# a fluorescence image is near the darkest pixel.
_BRIGHT_BACKGROUND = 0.4
_COLORS = {
    "green": (0.1, 1.0, 0.2),
    "blue": (0.25, 0.45, 1.0),
    "yellow": (1.0, 0.9, 0.1),
    "cyan": (0.1, 0.9, 1.0),
}
ON_TOP_COLORMAPS = tuple(_COLORS)
"""Colours for channels shown on top. No magenta or red: the outlines are pink."""


@dataclass
class Stack:
    """One channel of the sample, ready to show: 8-bit planes per projection (one
    plane under ``""`` for an image without a stack)."""

    planes: dict[str, np.ndarray]
    sharpest: int = 0
    bright_background: bool = False
    detail: tuple[int, int, int, int] = (0, 0, 0, 0)
    """``(x, y, width, height)`` in the planes with the most to see, to compare the
    projections by."""


@dataclass
class _Reading:
    channel: int
    slices: list[int]  # still to read
    volume: np.ndarray | None = None
    read: int = 0


@dataclass
class _Image:
    source: ImageSource
    image_id: int
    label: str
    handle: Any = None
    meta: ImageMeta | None = None
    stacks: dict[int, Stack] = field(default_factory=dict[int, Stack])
    first: tuple[int, np.ndarray] | None = None
    """Channel and pixels of the first slice read, shown until the rest is in."""


def read_region(meta: ImageMeta) -> Region | None:
    """The part of the image to read: all of it, or its middle when the stack is
    larger than :data:`MAX_READ_BYTES`."""
    per_pixel = max(meta.size_z, 1) * np.dtype(meta.dtype).itemsize
    side = max(int((MAX_READ_BYTES / per_pixel) ** 0.5), _MIN_SIDE)
    if meta.size_x * meta.size_y <= side * side:
        return None
    width, height = min(side, meta.size_x), min(side, meta.size_y)
    return (meta.size_x - width) // 2, (meta.size_y - height) // 2, width, height


def for_screen(plane: np.ndarray) -> np.ndarray:
    """``plane`` as 8-bit grey values, at most as large as the dialog can show."""
    pixels = plane.astype(np.float32)
    scale = _SHOWN_SIDE / max(pixels.shape)
    if scale < 1:
        height, width = (max(1, round(n * scale)) for n in pixels.shape)
        pixels = cv2.resize(pixels, (width, height), interpolation=cv2.INTER_AREA)
    low, high = contrast_limits(pixels)
    grey = (pixels - low) / (high - low)
    return (np.clip(grey, 0, 1) * 255).astype(np.uint8)


def prepare(volume: np.ndarray) -> Stack:
    """The planes to show for a ``(z, y, x)`` stack, one per projection."""
    middle = for_screen(volume[len(volume) // 2])
    even = middle.min() == middle.max()  # shown as a mid grey, whatever it is
    bright = not even and float(np.median(middle)) / 255 > _BRIGHT_BACKGROUND
    if len(volume) == 1:
        return Stack({"": middle}, 0, bright, busiest_part(middle))
    planes: dict[str, np.ndarray] = {}
    sharpest = 0
    for how in PROJECTIONS:
        plane = project(volume, how)
        if how == "focus":
            same = (i for i, z in enumerate(volume) if np.array_equal(z, plane))
            sharpest = next(same, 0)
        planes[how] = for_screen(plane)
    return Stack(planes, sharpest, bright, busiest_part(planes["focus"]))


def busiest_part(plane: np.ndarray) -> tuple[int, int, int, int]:
    """The 4:3 part, a third of the image high, with the most fine detail."""
    height = max(1, min(plane.shape[0], plane.shape[1] * 3 // 4) // 3)
    width = max(1, height * 4 // 3)
    edges = np.abs(cv2.Laplacian(plane, cv2.CV_32F))
    summed = cv2.integral(edges)
    parts = (
        summed[height:, width:]
        - summed[:-height, width:]
        - summed[height:, :-width]
        + summed[:-height, :-width]
    )
    y, x = np.unravel_index(int(np.argmax(parts)), parts.shape)
    return int(x), int(y), width, height


def blend(base: np.ndarray, on_top: Sequence[tuple[np.ndarray, str]]) -> np.ndarray:
    """An RGB image: ``base`` in grey, the other planes added in their colours."""
    if not on_top:
        return np.repeat(base[..., None], 3, axis=2)
    rgb = np.repeat(base[..., None], 3, axis=2).astype(np.float32)
    for plane, colormap in on_top:
        rgb += plane[..., None] * np.array(_COLORS[colormap], dtype=np.float32)
    return np.clip(rgb, 0, 255).astype(np.uint8)


def to_qimage(rgb: np.ndarray) -> QImage:
    rgb = np.ascontiguousarray(rgb)
    height, width, _ = rgb.shape
    image = QImage(rgb.data, width, height, 3 * width, QImage.Format.Format_RGB888)
    return image.copy()  # own its pixels: the array goes away


class _Picture(QWidget):
    """The image, as large as fits, on the dark image area."""

    def __init__(self) -> None:
        super().__init__()
        self.image: QImage | None = None
        self.setMinimumSize(320, 220)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def paintEvent(self, _event: Any) -> None:  # noqa: N802 - Qt's name
        with QPainter(self) as painter:
            painter.fillRect(self.rect(), QColor(theme.STAGE))
            if self.image is None:
                return
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            scale = min(
                self.width() / self.image.width(), self.height() / self.image.height()
            )
            width, height = self.image.width() * scale, self.image.height() * scale
            painter.drawImage(
                QRectF(
                    (self.width() - width) / 2,
                    (self.height() - height) / 2,
                    width,
                    height,
                ),
                self.image,
            )


class SampleView(QWidget):
    """The sample image and one line about it.

    ``ready(channel)`` is emitted when a channel is read and projected.
    """

    ready = Signal(int)

    def __init__(self, run: Run) -> None:
        super().__init__()
        self._run = run
        self._image: _Image | None = None
        self._reading: _Reading | None = None
        self._busy = False  # a job for ``_image`` is on the IO worker
        self._channel = 0
        self._on_top: list[tuple[int, str]] = []
        self._projection = ""
        self.picture = _Picture()
        self.caption = wrapped(role="muted")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(self.picture, 1)
        self._below = QHBoxLayout()
        self._below.addWidget(self.caption, 1)
        layout.addLayout(self._below)

    def add_beside_caption(self, widget: QWidget) -> None:
        self._below.addWidget(widget)

    # --- what to show ---------------------------------------------------------------

    def clear(self, text: str = "") -> None:
        """Show no image; whatever is still being read is dropped."""
        self._image, self._reading, self._busy = None, None, False
        self.picture.image = None
        self.picture.update()
        self.caption.setText(text)

    def open(self, source: ImageSource, image_id: int, label: str) -> None:
        """Read and show another image, called ``label`` (or by its name)."""
        self.clear()
        self._image = _Image(source, image_id, label)
        self._continue()

    def set_channels(self, channel: int, on_top: Sequence[tuple[int, str]]) -> None:
        """Draw on ``channel``, with the ``(channel, colour)`` pairs on top."""
        self._channel, self._on_top = channel, list(on_top)
        self._continue()

    def set_projection(self, how: str) -> None:
        self._projection = how
        self._draw()

    def stack(self, channel: int) -> Stack | None:
        """What was read of a channel, None as long as it is not complete."""
        return None if self._image is None else self._image.stacks.get(channel)

    # --- reading --------------------------------------------------------------------

    def _continue(self) -> None:
        """Read the next slice that is needed, or show the result."""
        self._draw()
        image = self._image
        if image is None or self._busy:
            return
        wanted = [self._channel, *(c for c, _ in self._on_top)]
        if image.meta is not None:
            wanted = [c for c in wanted if c < image.meta.size_c]
        missing = [c for c in wanted if c not in image.stacks]
        if not missing:
            return
        if self._reading is None or self._reading.channel != missing[0]:
            self._reading = _Reading(missing[0], [])
        reading = self._reading
        self._busy = True

        def failed(_: BaseException) -> None:
            if image is self._image:  # said by the dialog's message line
                self.clear("The sample image could not be read.")

        def done(_: Any) -> None:
            if image is self._image:
                self._busy = False
                if reading.channel in image.stacks:
                    self._reading = None
                    self.ready.emit(reading.channel)
                self._continue()

        self._run(lambda: _read_step(image, reading), done, failed)

    # --- drawing --------------------------------------------------------------------

    def _draw(self) -> None:
        image = self._image
        if image is None:
            return
        stack = image.stacks.get(self._channel)
        plane = None
        if stack is not None:
            plane = stack.planes.get("", stack.planes.get(self._projection))
        elif image.first is not None and image.first[0] == self._channel:
            plane = image.first[1]
        if plane is not None:
            on_top = [
                (stacks.planes.get("", stacks.planes.get("max")), colour)
                for c, colour in self._on_top
                if (stacks := image.stacks.get(c)) is not None
            ]
            rgb = blend(plane, [(p, colour) for p, colour in on_top if p is not None])
            self.picture.image = to_qimage(rgb)
            self.picture.update()
        self.caption.setText(self._words(image, stack))

    def _words(self, image: _Image, stack: Stack | None) -> str:
        if image.meta is None:
            return "Reading the sample image"
        name = image.label or image.meta.name
        if self._channel >= image.meta.size_c:
            return f"{name} has no channel {self._channel + 1}."
        parts = [name]
        size_z = image.meta.size_z
        if stack is not None and size_z > 1 and self._projection == "focus":
            parts.append(f"slice {stack.sharpest + 1} of {size_z}")
        if read_region(image.meta) is not None:
            parts.append("middle of the image")
        if self._reading is not None:
            done, left = self._reading.read, len(self._reading.slices)
            if done + left > 1:
                parts.append(f"reading slice {done + 1} of {done + left}")
        return ", ".join(parts)


def _read_step(image: _Image, reading: _Reading) -> None:
    """On the IO worker: read one slice; with the last one, make the projections."""
    if image.meta is None:
        image.handle = image.source.get_image(image.image_id)
        image.meta = image.source.metadata(image.handle)
    meta = image.meta
    if reading.channel >= meta.size_c:
        return
    if reading.volume is None:
        z = meta.size_z // 2
        reading.slices = [z, *(i for i in range(meta.size_z) if i != z)]
    z = reading.slices[0]
    plane = image.source.read_plane(
        image.handle, t=0, c=reading.channel, z=z, region=read_region(meta)
    )
    if reading.volume is None:
        reading.volume = np.empty((meta.size_z, *plane.shape), plane.dtype)
        image.first = reading.channel, for_screen(plane)
    reading.volume[z] = plane
    reading.slices = reading.slices[1:]
    reading.read += 1
    if not reading.slices:
        image.stacks[reading.channel] = prepare(reading.volume)
        reading.volume = None
