# pyright: reportAttributeAccessIssue=false, reportIncompatibleMethodOverride=false
# pyright: reportGeneralTypeIssues=false
"""The image on screen with its objects: napari's canvas without napari around it.

napari draws the image and the channels on top of it (contrast, colormaps, images of
any size). The objects are drawn by :class:`_ObjectsVisual`, one shader over the label
image: outlines have the same width on screen at every zoom, selecting an object or
moving the outline under the mouse uploads nothing, and a change to the labels uploads
only the pixels that changed. The mouse and two keys that are held (space to pan, H to
hide the objects) are handled here; napari's own bindings never see an event.

Positions: napari puts the centre of the first pixel at (0, 0). The signals give whole
pixels, so ``int(y), int(x)`` indexes the image.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal

import cv2
import numpy as np
from napari._vispy import VispyCanvas, create_vispy_layer
from napari._vispy.utils.gl import get_max_texture_sizes
from napari._vispy.utils.qt_font import QtFontManager
from napari.components import ViewerModel
from napari.utils.key_bindings import KeymapHandler
from qtpy.QtCore import QEvent, QObject, QPointF, Qt, Signal
from qtpy.QtGui import QColor, QGuiApplication, QOffscreenSurface, QOpenGLContext
from qtpy.QtWidgets import QVBoxLayout, QWidget
from vispy.gloo import Texture2D
from vispy.scene.visuals import create_visual_node
from vispy.visuals import Visual

from . import theme
from .objects import holes_in

Tool = Literal["click", "brush", "erase"]
Box = tuple[slice, slice]

CLICK_DISTANCE = 4
"""A press that moves less than this many screen pixels is a click, not a box."""
ZOOM_STEP = 1.2  # per notch of the wheel
MAX_ZOOM = 64.0  # screen pixels per image pixel
_IMAGE = "(image drawn on)"  # a layer name that no channel has
_STRIP = 1 << 18  # labels are compared this many pixels at a time, to stay in the cache

_VERTEX = """
attribute vec2 a_position;
varying vec2 v_pos;
void main() {
    v_pos = a_position + 0.5;
    gl_Position = $transform(vec4(a_position, 0.0, 1.0));
}
"""

# Lengths are in image pixels; `px` is the size of one screen pixel in them.
_FRAGMENT = """
uniform sampler2D u_labels;    // object ids, 0 is background
uniform vec2 u_shape;          // width, height of the image
uniform vec2 u_texels;         // width, height of u_labels (smaller for huge images)
uniform sampler2D u_waiting;   // suggested objects, as u_labels
uniform float u_selected;
uniform float u_under;         // the object under the mouse
uniform vec3 u_color;
uniform sampler2D u_mask;      // the outline that a click would keep, in u_mask_box
uniform vec4 u_mask_box;       // x, y, width, height; width 0: none
uniform sampler2D u_arc;       // length along that outline by angle, for its dashes
uniform vec4 u_band;           // x0, y0, x1, y1 of the box being dragged
uniform vec3 u_ring;           // x, y, radius of the brush; radius 0: none
uniform float u_ratio;         // device pixels per screen pixel
varying vec2 v_pos;

float label_at(sampler2D l, vec2 p) {
    if (p.x < 0.0 || p.y < 0.0 || p.x >= u_shape.x || p.y >= u_shape.y) return 0.0;
    vec2 texel = floor(p * u_texels / u_shape) + 0.5;
    return floor(texture2D(l, texel / u_texels).r * 65535.0 + 0.5);
}

float mask_at(vec2 p) {
    vec2 q = (p - u_mask_box.xy) / u_mask_box.zw;
    if (q.x < 0.0 || q.y < 0.0 || q.x >= 1.0 || q.y >= 1.0) return 0.0;
    return step(0.5, texture2D(u_mask, q).r);
}

vec4 over(vec4 below, vec3 color, float alpha) {
    float a = alpha + below.a * (1.0 - alpha);
    if (a <= 0.0) return vec4(0.0);
    return vec4((color * alpha + below.rgb * below.a * (1.0 - alpha)) / a, a);
}

// Whether another label (or the end of the outline) lies `r` away in some direction.
bool label_ends(sampler2D l, float id, float r) {
    float s = 0.7071 * r;
    return label_at(l, v_pos + vec2(r, 0.0)) != id || label_at(l, v_pos - vec2(r, 0.0)) != id
        || label_at(l, v_pos + vec2(0.0, r)) != id || label_at(l, v_pos - vec2(0.0, r)) != id
        || label_at(l, v_pos + vec2(s, s)) != id || label_at(l, v_pos - vec2(s, s)) != id
        || label_at(l, v_pos + vec2(s, -s)) != id || label_at(l, v_pos - vec2(s, -s)) != id;
}

bool mask_ends(float r) {
    float s = 0.7071 * r;
    return min(min(min(mask_at(v_pos + vec2(r, 0.0)), mask_at(v_pos - vec2(r, 0.0))),
                   min(mask_at(v_pos + vec2(0.0, r)), mask_at(v_pos - vec2(0.0, r)))),
               min(min(mask_at(v_pos + vec2(s, s)), mask_at(v_pos - vec2(s, s))),
                   min(mask_at(v_pos + vec2(s, -s)), mask_at(v_pos - vec2(s, -s))))) < 0.5;
}

// Opacity of an outline this wide, along the inside: half at its inner edge.
float label_edge(sampler2D l, float id, float width, float px) {
    if (!label_ends(l, id, (width + 0.3) * px)) return 0.0;
    return label_ends(l, id, (width - 0.3) * px) ? 1.0 : 0.5;
}

float mask_edge(float width, float px) {
    if (!mask_ends((width + 0.3) * px)) return 0.0;
    return mask_ends((width - 0.3) * px) ? 1.0 : 0.5;
}

void main() {
    float px = abs(dFdx(v_pos.x)) * u_ratio;
    vec4 color = vec4(0.0);
    vec3 white = vec3(1.0), dark = vec3(0.04, 0.06, 0.1);

    float id = label_at(u_labels, v_pos);
    if (id > 0.0) {
        color = over(color, u_color, id == u_under ? 0.3 : 0.2);
        if (id == u_selected) {  // white with a dark rim: brightfield is bright
            color = over(color, dark, 0.6 * label_edge(u_labels, id, 4.0, px));
            color = over(color, white, label_edge(u_labels, id, 3.0, px));
        } else {
            color = over(color, u_color, label_edge(u_labels, id, 2.0, px));
        }
    }
    float waiting = label_at(u_waiting, v_pos);
    if (waiting > 0.0) {  // dashes along the screen: one size, whatever the outline
        vec2 cell = floor(gl_FragCoord.xy / (5.0 * u_ratio));
        float dash = mod(cell.x + cell.y, 2.0);
        float edge = label_edge(u_waiting, waiting, 1.5, px);
        color = over(color, mix(dark, white, dash), edge);
    }
    if (u_mask_box.z > 0.0 && mask_at(v_pos) > 0.5) {
        vec2 from_middle = v_pos - u_mask_box.xy - 0.5 * u_mask_box.zw;
        float turn = atan(from_middle.y, from_middle.x) / 6.2831853 + 0.5;
        float along = texture2D(u_arc, vec2(turn, 0.5)).r / px;
        float dash = step(fract(along / 10.0), 0.62);
        color = over(color, white, 0.10);
        color = over(color, mix(dark, white, dash), mask_edge(2.0, px));
    }
    if (u_band.z > u_band.x || u_band.w > u_band.y) {
        vec2 inside = min(v_pos - u_band.xy, u_band.zw - v_pos) / px;
        float depth = min(inside.x, inside.y);
        if (depth >= 0.0) color = over(color, white, depth < 1.5 ? 1.0 : 0.06);
    }
    if (u_ring.z > 0.0) {
        float off = (length(v_pos - u_ring.xy) - u_ring.z) / px;
        color = over(color, dark, 0.6 * clamp(2.2 - abs(off), 0.0, 1.0));
        color = over(color, white, clamp(1.25 - abs(off), 0.0, 1.0));
    }
    if (color.a <= 0.0) discard;
    gl_FragColor = color;
}
"""


class _ObjectsVisual(Visual):
    """Everything drawn over the image. ``set`` changes uniforms and textures."""

    def __init__(self) -> None:
        super().__init__(_VERTEX, _FRAGMENT)
        self.set_gl_state("translucent", depth_test=False, cull_face=False)
        self._draw_mode = "triangle_strip"
        self.unfreeze()
        self._values: dict[str, Any] = {}
        self.freeze()
        color = QColor(theme.DARK.object)
        self.set(
            labels=_texture((1, 1), "r16"),
            waiting=_texture((1, 1), "r16"),
            mask=_texture((1, 1), "r8"),
            arc=_texture((1, _ARC_BINS), "r32f", "linear"),
            color=(color.redF(), color.greenF(), color.blueF()),
            selected=0.0,
            under=0.0,
            mask_box=(0.0, 0.0, 0.0, 0.0),
            band=(0.0, 0.0, 0.0, 0.0),
            ring=(0.0, 0.0, 0.0),
            ratio=1.0,
        )
        self.set_shape((1, 1), 1)

    def set_shape(self, shape: tuple[int, int], step: int) -> None:
        """Make room for an image; ``step`` thins out one too large for a texture."""
        height, width = shape
        texels = (math.ceil(height / step), math.ceil(width / step))
        # The brush and the dragged box are drawn past the edges of the image too.
        margin = max(shape)
        left, top, right, bottom = -margin, -margin, width + margin, height + margin
        corners = [(left, top), (right, top), (left, bottom), (right, bottom)]
        self.shared_program["a_position"] = np.array(corners, np.float32)
        for name in ("u_labels", "u_waiting"):
            self.shared_program[name].resize((*texels, 1))
        self.shared_program["u_shape"] = (width, height)
        self.shared_program["u_texels"] = (texels[1], texels[0])

    def set(self, **values: Any) -> None:
        """Change uniforms; draws again only when one is different."""
        changed = {k: v for k, v in values.items() if self._values.get(k) != v}
        for name, value in changed.items():
            self.shared_program[f"u_{name}"] = value
        self._values.update(changed)
        if changed:
            self.update()

    def set_pixels(
        self, name: str, data: np.ndarray, offset: tuple[int, int] | None = None
    ) -> None:
        """Upload ``data`` into a texture, all of it or the part at ``offset``."""
        texture = self.shared_program[f"u_{name}"]
        if offset is None and texture.shape[:2] != data.shape:
            texture.resize((*data.shape, 1))
        # vispy uploads at the next draw: hand over a copy that no stroke can change.
        texture.set_data(data, offset=offset, copy=True)
        self.update()

    def _prepare_transforms(self, view: Any) -> None:
        view.view_program.vert["transform"] = view.get_transform()

    def _compute_bounds(self, axis: int, view: Any) -> None:
        return None


_ARC_BINS = 256
_ObjectsNode: Any = create_visual_node(_ObjectsVisual)


def _texture(shape: tuple[int, int], kind: str, interpolation: str = "nearest") -> Any:
    return Texture2D(
        shape=(*shape, 1),
        internalformat=kind,
        format="red",
        interpolation=interpolation,
    )


@dataclass(slots=True)
class _Stroke:
    """A brush or erase stroke while the button is down."""

    value: int  # what the pixels become; 0 erases
    only: int  # the one object an eraser changes; 0: any
    painted: np.ndarray  # bool, the size of the image
    at: tuple[float, float]
    top: int
    left: int
    bottom: int
    right: int

    @property
    def box(self) -> Box:
        return slice(self.top, self.bottom), slice(self.left, self.right)


class Canvas(QWidget):
    """One image with its objects. ``close()`` it when its page closes."""

    hovered = Signal(float, float)
    """y, x of the pixel under the mouse, for tool ``click`` only."""
    clicked = Signal(float, float, bool)
    """y, x, and whether Alt was held."""
    discarded = Signal(float, float)
    """y, x of a right click, with any tool."""
    boxed = Signal(float, float, float, float)
    """y0, x0, y1, x1: first and last pixel of a dragged box."""
    stroked = Signal(object, object)
    """Labels before (the array given to ``show_labels``) and after a stroke."""
    left = Signal()
    """The mouse left the image: an outline still being computed is not wanted."""
    view_changed = Signal()
    """What is drawn over the canvas must follow: the camera moved, or H was pressed or
    released (see :attr:`bare`)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._viewer = ViewerModel()
        self._viewer.canvas.background_color_override = theme.STAGE
        self._viewer.layers.events.inserted.connect(self._add_visual)
        self._keys = KeymapHandler()  # without keymaps: napari's shortcuts stay off
        self._canvas = VispyCanvas(
            viewer=self._viewer,
            key_map_handler=self._keys,
            font_manager=QtFontManager(),
            font_family=self.font().family(),
            parent=self,
            size=self._viewer.canvas.size,
        )
        self._native: QWidget = self._canvas.native
        self._native.setMouseTracking(True)
        self._native.installEventFilter(self)
        self._native.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setFocusProxy(self._native)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._native)
        self._objects = _ObjectsNode(parent=self._canvas.view.scene)
        self._objects.order = 1000  # over every image layer

        self._tool: Tool = "click"
        self._object_id = 0
        self._new_id = 1
        self._brush_size = 20
        self._pixels: Any = None
        self._labels = np.zeros((1, 1), np.uint32)
        self._shown = np.zeros((1, 1), np.uint16)  # what the texture holds
        self._waiting = np.zeros((1, 1), np.uint16)
        self._step = 1
        self._stroke: _Stroke | None = None
        self._press: tuple[QPointF, bool] | None = None  # position, Alt
        self._pan_from: QPointF | None = None
        self._button = Qt.MouseButton.NoButton  # the one that pans, clicks or paints
        self._space = False
        self._mouse: QPointF | None = None  # None: not over the canvas
        self._over_image: tuple[int, int] | None = None
        self._whole = True  # keep the whole image in view until the user zooms
        self._closed = False
        self._update_pointer()

    # --- what is shown ----------------------------------------------------------

    def show_image(
        self,
        pixels: np.ndarray,
        context: Mapping[str, np.ndarray],
        colormaps: Mapping[str, str],
    ) -> None:
        """Show an image ``(y, x)`` with channels on top. A new image starts without
        objects and as a whole; the same ``pixels`` array again only changes the
        channels (to switch one off, leave it out of ``context``)."""
        if self._closed:
            return
        layers = self._viewer.layers
        for layer in [*layers]:
            if layer.name != _IMAGE and layer.name not in context:
                layers.remove(layer)
        if pixels is not self._pixels:
            self._show_layer(_IMAGE, pixels, "gray", "opaque")
        for name, data in context.items():
            self._show_layer(name, data, colormaps.get(name, "green"), "additive")
        if pixels is self._pixels:
            return
        self._pixels = pixels
        self._stroke = self._press = self._over_image = None
        shape = (pixels.shape[0], pixels.shape[1])
        self._step = math.ceil(max(shape) / get_max_texture_sizes()[0])
        self._objects.set_shape(shape, self._step)
        self._objects.set(band=(0.0, 0.0, 0.0, 0.0), selected=0.0, under=0.0)
        self._labels = np.zeros(shape, np.uint32)
        self._shown = np.zeros(shape, np.uint16)
        self._waiting = np.zeros(shape, np.uint16)
        whole = slice(0, shape[0]), slice(0, shape[1])
        self._upload(whole)
        self._upload(whole, "waiting", self._waiting)
        self.show_outline(None)
        self.fit()

    def show_labels(
        self, labels: np.ndarray, selected: int = 0, new_id: int = 1
    ) -> None:
        """Show the objects, ``selected`` in white; what the brush paints next to them
        becomes object ``new_id``. Only changed pixels are uploaded, so call it after
        every change."""
        if self._closed:
            return
        self._check_shape(labels)
        self._labels = labels
        changed = _update(self._shown, labels)
        if changed is not None:
            self._upload(changed)
        if self._stroke is not None:  # a change that arrived while drawing
            if self._stroke.value == self._new_id:  # which may have taken that ID
                self._stroke.value = new_id
            self._draw_stroke(self._stroke.box)
        self._new_id = new_id
        self._objects.set(selected=float(_compact_id(selected)))
        self._update_under()

    def show_waiting(self, labels: np.ndarray) -> None:
        """Show suggested objects, as thin dashed outlines (0: none)."""
        if self._closed:
            return
        self._check_shape(labels)
        changed = _update(self._waiting, labels)
        if changed is not None:
            self._upload(changed, "waiting", self._waiting)

    def show_outline(self, mask: np.ndarray | None) -> None:
        """Show what a click would keep, as a dashed white outline."""
        if self._closed:
            return
        if mask is not None:
            self._check_shape(mask)
            if mask.dtype not in (np.bool_, np.uint8):
                mask = mask != 0
            mask = np.ascontiguousarray(mask).view(np.uint8)
            x, y, width, height = cv2.boundingRect(mask)
            if width and height:
                part = mask[y : y + height, x : x + width]
                self._objects.set_pixels("mask", (part != 0) * np.uint8(255))
                self._objects.set_pixels("arc", _length_by_angle(part))
                self._objects.set(mask_box=(x, y, width, height))
                return
        self._objects.set(mask_box=(0.0, 0.0, 0.0, 0.0))

    def set_tool(self, tool: Tool, object_id: int = 0) -> None:
        """Switch to ``tool``. The brush paints object ``object_id`` (0: a new one);
        the eraser changes only that object (0: whatever is under it)."""
        self._end_stroke()
        self._tool, self._object_id = tool, object_id
        self._press = None
        self._objects.set(band=(0.0, 0.0, 0.0, 0.0))
        if tool != "click":
            self.show_outline(None)
        self._update_under()
        self._update_pointer()

    def set_brush_size(self, pixels: int) -> None:
        """Diameter of the brush and the eraser, in image pixels."""
        self._brush_size = max(1, pixels)
        self._update_pointer()

    def fit(self) -> None:
        """Show the whole image, and keep it whole when the window changes size."""
        self._whole = True
        if self._pixels is None:
            return
        height, width = self._pixels.shape[:2]
        zoom = min(self._native.width() / width, self._native.height() / height)
        self._look_at((height - 1) / 2, (width - 1) / 2, zoom * 0.96)

    def center_on(self, y: float, x: float, size: float) -> None:
        """Bring a place of about ``size`` pixels into the middle, large enough to
        judge its edge. Never zooms out."""
        if self._pixels is None:
            return
        self._whole = False
        view = min(self._native.width(), self._native.height())
        zoom = min(view / max(4 * size, 1), MAX_ZOOM)
        self._look_at(y, x, max(zoom, self._viewer.scene.camera.zoom))

    def to_widget(self, y: float, x: float) -> QPointF:
        """Where a position in the image is on this widget."""
        camera = self._viewer.scene.camera
        cy, cx = camera.center[-2:]
        return QPointF(
            (x - cx) * camera.zoom + self._native.width() / 2,
            (y - cy) * camera.zoom + self._native.height() / 2,
        )

    @property
    def view(self) -> tuple[float, float, float, float]:
        """The part of the image that is on screen: ``y0, x0, y1, x1``."""
        size = QPointF(self._native.width(), self._native.height())
        return *self._position(QPointF(0, 0)), *self._position(size)

    @property
    def bare(self) -> bool:
        """Whether H is held: only the image is shown."""
        return not self._objects.visible

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        self._release()
        super().closeEvent(event)

    def _release(self) -> None:
        """Let go of the OpenGL canvas, its textures and napari's model."""
        if self._closed:
            return
        self._closed = True
        self._native.removeEventFilter(self)
        self._stroke = self._press = self._pixels = None
        self._labels = np.zeros((1, 1), np.uint32)
        self._shown = self._waiting = np.zeros((1, 1), np.uint16)
        self._objects.parent = None
        self._viewer.layers.clear()
        self._canvas._scene_canvas.close()  # noqa: SLF001 - napari only deletes the widget
        self._canvas.delete()

    # --- mouse and keys ---------------------------------------------------------

    def eventFilter(self, watched: QObject | None, event: QEvent | None) -> bool:  # noqa: N802
        """Handles the mouse, space and H; everything else goes to the page."""
        if watched is not self._native or event is None:
            return False
        kind, e = event.type(), event
        types = QEvent.Type
        if kind in (types.MouseButtonPress, types.MouseButtonDblClick):
            self._on_press(e.position(), e.button(), e.buttons(), e.modifiers())
        elif kind == types.MouseMove:
            self._on_move(e.position())
        elif kind == types.MouseButtonRelease:
            self._on_release(e.position(), e.button())
        elif kind == types.Wheel:
            self._zoom_at(e.position(), ZOOM_STEP ** (e.angleDelta().y() / 120))
        elif kind in (types.KeyPress, types.KeyRelease):
            if e.key() not in (Qt.Key.Key_Space, Qt.Key.Key_H):
                e.ignore()  # goes on to the page
                return True
            if e.isAutoRepeat():
                pass
            elif e.key() == Qt.Key.Key_Space:
                self._hold_space(kind == types.KeyPress)
            else:  # the bare image for as long as H is held, to check the edges
                self._show_bare(kind == types.KeyPress)
        else:
            # Another screen may have other pixels.
            self._objects.set(ratio=self._native.devicePixelRatioF())
            if kind == types.Resize:
                if self._whole:
                    self.fit()
                self.view_changed.emit()
            elif kind == types.Enter:
                # So that the space bar pans instead of pressing the last button.
                self._native.setFocus(Qt.FocusReason.MouseFocusReason)
            elif kind == types.Leave:
                self._mouse = None
                self._track_mouse()
            elif kind == types.FocusOut:
                self._hold_space(False)
                self._show_bare(False)
            return False
        event.accept()
        return True

    def _on_press(self, pos: QPointF, button: Any, held: Any, modifiers: Any) -> None:
        self._mouse = pos
        if held & self._button and button != self._button:
            return  # pressing the wheel during a stroke does not end or move it
        self._button = button
        self._end_stroke()  # of a button that was let go outside the window
        self._pan_from = self._press = None
        if button == Qt.MouseButton.MiddleButton or (
            button == Qt.MouseButton.LeftButton and self._space
        ):
            self._pan_from = pos
            self._update_pointer()
        elif button == Qt.MouseButton.LeftButton and self._pixels is not None:
            if self._tool == "click":
                alt = bool(modifiers & Qt.KeyboardModifier.AltModifier)
                self._press = (pos, alt)
            else:
                self._start_stroke(self._position(pos))
        elif button == Qt.MouseButton.RightButton:
            pixel = self._pixel(pos)
            if pixel is not None:
                self.discarded.emit(float(pixel[0]), float(pixel[1]))

    def _on_move(self, pos: QPointF) -> None:
        self._mouse = pos
        if self._pan_from is not None:
            moved, self._pan_from = pos - self._pan_from, pos
            y, x = self._viewer.scene.camera.center[-2:]
            zoom = self._viewer.scene.camera.zoom
            self._look_at(y - moved.y() / zoom, x - moved.x() / zoom, zoom)
        elif self._stroke is not None:
            self._extend_stroke(self._position(pos))
        elif self._press is not None:
            band = self._band(pos)
            if band is not None:
                y0, x0, y1, x1 = band
                self.show_outline(None)
                self._objects.set(band=(x0, y0, x1 + 1, y1 + 1))
            return
        self._track_mouse()

    def _on_release(self, pos: QPointF, button: Any) -> None:
        if button != self._button:
            return
        self._button = Qt.MouseButton.NoButton
        if self._pan_from is not None:
            self._pan_from = None
            self._update_pointer()
        elif self._stroke is not None:
            self._extend_stroke(self._position(pos))
            self._end_stroke()
        elif self._press is not None:
            band = self._band(pos)
            (start, alt), self._press = self._press, None
            self._objects.set(band=(0.0, 0.0, 0.0, 0.0))
            pixel = self._pixel(start)
            if band is not None:
                self.boxed.emit(*map(float, band))
            elif pixel is not None:
                self.clicked.emit(float(pixel[0]), float(pixel[1]), alt)

    def _band(self, pos: QPointF) -> tuple[int, int, int, int] | None:
        """The box dragged so far inside the image; None while it is still a click."""
        assert self._press is not None
        start, alt = self._press
        moved = pos - start
        if alt or math.hypot(moved.x(), moved.y()) < CLICK_DISTANCE:
            return None
        (y0, x0), (y1, x1) = self._position(start), self._position(pos)
        height, width = self._labels.shape
        ys = sorted(min(max(round(y), 0), height - 1) for y in (y0, y1))
        xs = sorted(min(max(round(x), 0), width - 1) for x in (x0, x1))
        return ys[0], xs[0], ys[1], xs[1]

    def _show_bare(self, bare: bool) -> None:
        if bare != self.bare:
            self._objects.visible = not bare
            self.view_changed.emit()

    def _hold_space(self, held: bool) -> None:
        self._space = held
        self._update_pointer()

    def _track_mouse(self) -> None:
        """Follow the mouse: the brush, the object under it, and ``hovered``."""
        self._update_pointer()
        pixel = None if self._mouse is None else self._pixel(self._mouse)
        if pixel == self._over_image:
            return
        self._over_image = pixel
        self._update_under()
        if self._tool != "click" or self._pan_from is not None:
            return
        if pixel is None:
            self.show_outline(None)
            self.left.emit()
        else:
            self.hovered.emit(float(pixel[0]), float(pixel[1]))

    def _update_under(self) -> None:
        under = 0
        if self._tool == "click" and self._over_image is not None:
            under = int(self._labels[self._over_image])
        self._objects.set(under=float(_compact_id(under)))

    def _update_pointer(self) -> None:
        """The mouse cursor, or the outline of the brush where it would paint."""
        ring = (0.0, 0.0, 0.0)
        if self._pan_from is not None:
            shape = Qt.CursorShape.ClosedHandCursor
        elif self._space:
            shape = Qt.CursorShape.OpenHandCursor
        elif self._tool == "click":
            shape = Qt.CursorShape.CrossCursor
        else:
            shape = Qt.CursorShape.CrossCursor
            radius = self._brush_size / 2
            if radius * self._viewer.scene.camera.zoom >= 4:  # else too small to see
                shape = Qt.CursorShape.BlankCursor
                if self._mouse is not None:
                    y, x = self._position(self._mouse)
                    ring = (x + 0.5, y + 0.5, radius)
        self._objects.set(ring=ring)
        if self._native.cursor().shape() != shape:
            self._native.setCursor(shape)

    # --- camera -----------------------------------------------------------------

    def _position(self, pos: QPointF) -> tuple[float, float]:
        """y, x in the image of a point of the widget; whole numbers are the
        centres of pixels."""
        camera = self._viewer.scene.camera
        y, x = camera.center[-2:]
        return (
            y + (pos.y() - self._native.height() / 2) / camera.zoom,
            x + (pos.x() - self._native.width() / 2) / camera.zoom,
        )

    def _pixel(self, pos: QPointF) -> tuple[int, int] | None:
        """The pixel under a point of the widget; None outside the image."""
        if self._pixels is None:
            return None
        y, x = (math.floor(v + 0.5) for v in self._position(pos))
        height, width = self._labels.shape
        return (y, x) if 0 <= y < height and 0 <= x < width else None

    def _look_at(self, y: float, x: float, zoom: float) -> None:
        """Move the camera; the middle of the view stays on the image."""
        height, width = self._labels.shape
        camera = self._viewer.scene.camera
        camera.zoom = zoom
        camera.center = (0.0, min(max(y, 0.0), height), min(max(x, 0.0), width))
        self.view_changed.emit()

    def _zoom_at(self, pos: QPointF, factor: float) -> None:
        """Zoom with the pixel under the mouse staying where it is."""
        if self._pixels is None:
            return
        self._whole = False
        height, width = self._labels.shape
        fits = min(self._native.width() / width, self._native.height() / height)
        old = self._viewer.scene.camera.zoom
        zoom = min(max(old * factor, fits / 2), max(MAX_ZOOM, fits))
        y, x = self._position(pos)
        dy = (pos.y() - self._native.height() / 2) / zoom
        dx = (pos.x() - self._native.width() / 2) / zoom
        self._look_at(y - dy, x - dx, zoom)
        self._mouse = pos
        self._track_mouse()

    # --- brush ------------------------------------------------------------------

    def _start_stroke(self, at: tuple[float, float]) -> None:
        value = only = 0
        if self._tool == "brush":
            value = self._object_id or self._new_id
        else:
            only = self._object_id
        shape = self._labels.shape
        self._stroke = _Stroke(
            value, only, np.zeros(shape, bool), at, shape[0], shape[1], 0, 0
        )
        self._extend_stroke(at)

    def _extend_stroke(self, to: tuple[float, float]) -> None:
        stroke = self._stroke
        assert stroke is not None
        box, inside = _line(stroke.at, to, self._brush_size / 2, self._labels.shape)
        stroke.at = to
        if inside.size == 0:
            return
        stroke.painted[box] |= inside & self._may_change(stroke, box)
        rows, columns = box
        stroke.top = min(stroke.top, rows.start)
        stroke.left = min(stroke.left, columns.start)
        stroke.bottom = max(stroke.bottom, rows.stop)
        stroke.right = max(stroke.right, columns.stop)
        self._draw_stroke(box)

    def _may_change(self, stroke: _Stroke, box: Box) -> np.ndarray:
        """What a stroke changes here: never another object."""
        labels = self._labels[box]
        if stroke.value:
            return labels == 0
        return labels == stroke.only if stroke.only else labels != 0

    def _draw_stroke(self, box: Box) -> None:
        stroke = self._stroke
        assert stroke is not None
        if box[0].start < box[0].stop:
            self._shown[box][stroke.painted[box]] = _compact_id(stroke.value)
            self._upload(box)

    def _end_stroke(self) -> None:
        stroke, self._stroke = self._stroke, None
        if stroke is None or not stroke.painted[stroke.box].any():
            return
        before, box = self._labels, stroke.box
        after = before.copy()
        # Checked again: the labels may have changed while the button was down.
        after[box][stroke.painted[box] & self._may_change(stroke, box)] = stroke.value
        if stroke.value:
            filled = _fill_loop(before, after, stroke.value)
            if filled is not None:
                inside = after[filled] == stroke.value
                self._shown[filled][inside] = _compact_id(stroke.value)
                self._upload(filled)
        self._labels = after
        self.stroked.emit(before, after)

    # --- helpers ----------------------------------------------------------------

    def _check_shape(self, array: np.ndarray) -> None:
        if array.shape != self._labels.shape:
            raise ValueError(
                f"Labels of shape {array.shape} for an image of {self._labels.shape}"
            )

    def _upload(
        self, box: Box, name: str = "labels", array: np.ndarray | None = None
    ) -> None:
        """Send the changed part of the labels to the graphics card."""
        array = self._shown if array is None else array
        n = self._step
        top, left = box[0].start // n, box[1].start // n
        part = array[top * n : box[0].stop : n, left * n : box[1].stop : n]
        self._objects.set_pixels(name, part, (top, left))

    def _add_visual(self, event: Any) -> None:
        layer = event.value
        font = self._canvas.font_info()
        self._canvas.add_layer_visual_mapping(
            layer, create_vispy_layer(layer, font_info=font)
        )

    def _show_layer(
        self, name: str, pixels: np.ndarray, colormap: str, blending: str
    ) -> None:
        limits = contrast_limits(pixels)
        if name in self._viewer.layers:
            layer = self._viewer.layers[name]
            layer.data = pixels
            layer.contrast_limits = limits
            layer.colormap = colormap
        else:
            self._viewer.add_image(
                pixels,
                name=name,
                colormap=colormap,
                blending=blending,
                contrast_limits=limits,
            )


def missing_opengl() -> str:
    """Why images cannot be drawn on this screen, in words for the user; empty when they
    can. Ask before a page with a canvas opens: napari fails in the middle of it."""
    if QGuiApplication.platformName() == "offscreen":  # tests: nothing is drawn
        return ""
    surface = QOffscreenSurface()
    surface.create()
    context = QOpenGLContext()
    try:
        if (
            context.create()
            and context.makeCurrent(surface)
            and context.format().version() >= (2, 1)
        ):
            return ""
    finally:
        context.doneCurrent()
    return (
        "Images cannot be drawn on this screen: that needs OpenGL 2.1. Install the driver "
        "of the graphics card. Over a remote desktop it may be missing; then work at the "
        "computer itself."
    )


def contrast_limits(pixels: np.ndarray) -> tuple[float, float]:
    """1st and 99.8th percentile, from about a million pixels of a large image."""
    step = max(1, round(math.sqrt(pixels.size / 1e6)))
    sample = pixels[::step, ::step].astype(float)  # 1-bit images have no percentiles
    low, high = np.nanpercentile(sample, (1, 99.8))
    return float(low), float(max(high, low + 1e-6 + abs(low) * 1e-6))


def _compact_id(object_id: int) -> int:
    """An object ID in 16 bits, as in the texture; 0 stays background."""
    return object_id if object_id <= 0xFFFF else (object_id & 0xFFFF) or 1


def _update(shown: np.ndarray, labels: np.ndarray) -> Box | None:
    """Bring ``shown`` up to date with ``labels``; returns the box that changed."""
    top = left = bottom = right = -1
    rows = max(1, _STRIP // labels.shape[1])
    for start in range(0, labels.shape[0], rows):
        strip = labels[start : start + rows]
        new, old = strip.astype(np.uint16), shown[start : start + rows]
        if strip.max() > 0xFFFF:
            new[(new == 0) & (strip != 0)] = 1
        different = new != old
        if not different.any():
            continue
        x, y, width, height = cv2.boundingRect(different.view(np.uint8))
        old[:] = new
        top = start + y if top < 0 else top
        left = x if left < 0 else min(left, x)
        bottom, right = start + y + height, max(right, x + width)
    return None if top < 0 else (slice(top, bottom), slice(left, right))


def _line(
    start: tuple[float, float],
    stop: tuple[float, float],
    radius: float,
    shape: tuple[int, ...],
) -> tuple[Box, np.ndarray]:
    """The pixels whose centre lies within ``radius`` of a line, and their box."""
    radius = max(radius, 0.71)  # the smallest brush still hits the pixel it is on
    (y0, x0), (y1, x1) = start, stop
    rows = slice(
        max(math.ceil(min(y0, y1) - radius), 0),
        min(math.floor(max(y0, y1) + radius) + 1, shape[0]),
    )
    columns = slice(
        max(math.ceil(min(x0, x1) - radius), 0),
        min(math.floor(max(x0, x1) + radius) + 1, shape[1]),
    )
    if rows.start >= rows.stop or columns.start >= columns.stop:
        return (slice(0, 0), slice(0, 0)), np.zeros((0, 0), bool)
    y = np.arange(rows.start, rows.stop, dtype=np.float32)[:, None] - y0
    x = np.arange(columns.start, columns.stop, dtype=np.float32)[None, :] - x0
    dy, dx = y1 - y0, x1 - x0
    length = dy * dy + dx * dx
    along = np.clip((y * dy + x * dx) / length, 0, 1) if length else np.float32(0)
    inside = (y - along * dy) ** 2 + (x - along * dx) ** 2 <= radius * radius
    return (rows, columns), inside


def _fill_loop(before: np.ndarray, after: np.ndarray, value: int) -> Box | None:
    """Fill what a stroke closed off: drawing around an object is enough. Holes the
    object had stay open, and other objects inside the loop are left alone. Returns
    the box of the object if something was filled."""
    painted = (after == value).view(np.uint8)
    x, y, width, height = cv2.boundingRect(painted)
    box = slice(y, y + height), slice(x, x + width)
    holes = holes_in(painted[box])
    if not holes.any():
        return None
    holes &= ~holes_in((before[box] == value).view(np.uint8))
    after[box][holes & (after[box] == 0)] = value
    return box


def _length_by_angle(mask: np.ndarray) -> np.ndarray:
    """Length of the outline of ``mask`` from the left, by the angle seen from the
    middle: with it the shader draws dashes of equal length."""
    outlines, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    points = np.concatenate(outlines)[:, 0, :] + 0.5
    x, y = points[:, 0] - mask.shape[1] / 2, points[:, 1] - mask.shape[0] / 2
    turn = np.arctan2(y, x) / (2 * math.pi) + 0.5
    counts = np.bincount(
        (turn * _ARC_BINS).astype(int) % _ARC_BINS, minlength=_ARC_BINS
    )
    return np.cumsum(counts).astype(np.float32)[None, :]
