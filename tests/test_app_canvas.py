"""The app's canvas: the image and its objects, the mouse, the brush (needs OpenGL)."""

import gc
import weakref

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from qtpy.QtCore import QEvent, QPointF, Qt  # noqa: E402
from qtpy.QtGui import QFocusEvent, QKeyEvent, QMouseEvent, QWheelEvent  # noqa: E402
from qtpy.QtWidgets import QApplication, QVBoxLayout, QWidget  # noqa: E402

from omero_annotate_ai.app.opengl import missing_opengl  # noqa: E402

# As in the app: ask before the canvas is imported, which needs the QApplication.
APP = QApplication.instance() or QApplication([])
PROBLEM = missing_opengl()

from omero_annotate_ai.app import canvas as canvas_module  # noqa: E402
from omero_annotate_ai.app.canvas import Canvas  # noqa: E402

pytestmark = [pytest.mark.napari, pytest.mark.canvas]

LEFT = Qt.MouseButton.LeftButton
MIDDLE = Qt.MouseButton.MiddleButton
NONE = Qt.MouseButton.NoButton
ALT = Qt.KeyboardModifier.AltModifier
TYPES = QEvent.Type


@pytest.fixture
def canvas(qtbot):
    widget = Canvas()
    widget.resize(600, 400)
    qtbot.addWidget(widget)
    widget.show()
    qtbot.waitExposed(widget)
    yield widget
    widget.close()


def test_this_screen_can_draw_images():
    assert PROBLEM == ""


def image(shape=(200, 300)) -> np.ndarray:
    return np.random.default_rng(0).integers(1000, 1100, shape, np.uint16)


def pixels(canvas: Canvas) -> np.ndarray:
    """What is on screen, as (y, x, rgb), in the points the mouse counts in: a sharp
    display (``QT_SCALE_FACTOR=2``) has several dots for each."""
    picture = canvas.grab().toImage()
    picture = picture.convertToFormat(picture.Format.Format_RGB888)
    data = picture.constBits().asarray(picture.sizeInBytes())
    rows = np.frombuffer(data, np.uint8).reshape(picture.height(), -1)
    shape = (picture.height(), picture.width(), 3)
    dots = round(canvas.devicePixelRatioF())
    return rows[:, : 3 * picture.width()].reshape(shape)[::dots, ::dots].astype(int)


def is_pink(shot: np.ndarray) -> np.ndarray:
    """Object colour, as opposed to the grey image and the dark blue around it."""
    red, green = shot[..., 0], shot[..., 1]
    return red - green > 15


def widget_position(canvas: Canvas, y: float, x: float) -> QPointF:
    """Where the centre of an image pixel is on screen."""
    camera = canvas._viewer.scene.camera
    return QPointF(
        (x - camera.center[2]) * camera.zoom + canvas.width() / 2,
        (y - camera.center[1]) * camera.zoom + canvas.height() / 2,
    )


class Mouse:
    """Sends what a mouse sends, at exact positions."""

    def __init__(self, canvas: Canvas) -> None:
        self.canvas = canvas
        self.held = NONE

    def _send(self, kind, pos, button, held, modifiers) -> None:
        event = QMouseEvent(kind, pos, pos, button, held, modifiers)
        QApplication.sendEvent(self.canvas.focusProxy(), event)

    def press(self, pos, button=LEFT, modifiers=Qt.KeyboardModifier.NoModifier):
        self.held |= button
        self._send(TYPES.MouseButtonPress, pos, button, self.held, modifiers)

    def move(self, pos, modifiers=Qt.KeyboardModifier.NoModifier):
        self._send(TYPES.MouseMove, pos, NONE, self.held, modifiers)

    def release(self, pos, modifiers=Qt.KeyboardModifier.NoModifier, button=None):
        button = button or self.held
        self.held &= ~button
        self._send(TYPES.MouseButtonRelease, pos, button, self.held, modifiers)

    def click(self, pos, modifiers=Qt.KeyboardModifier.NoModifier):
        self.press(pos, modifiers=modifiers)
        self.release(pos, modifiers)

    def drag(self, *path, button=LEFT):
        self.press(path[0], button)
        for pos in path[1:]:
            self.move(pos)
        self.release(path[-1])

    def wheel(self, pos, notches):
        native = self.canvas.focusProxy()
        delta = QPointF(0, 120 * notches).toPoint()
        event = QWheelEvent(
            pos,
            pos,
            QPointF().toPoint(),
            delta,
            NONE,
            Qt.KeyboardModifier.NoModifier,
            Qt.ScrollPhase.NoScrollPhase,
            False,
        )
        QApplication.sendEvent(native, event)


@pytest.fixture
def mouse(canvas):
    return Mouse(canvas)


def key(canvas: Canvas, kind, code, text="") -> None:
    event = QKeyEvent(kind, code, Qt.KeyboardModifier.NoModifier, text)
    QApplication.sendEvent(canvas.focusProxy(), event)


def record(signal) -> list[tuple]:
    calls: list[tuple] = []
    signal.connect(lambda *args: calls.append(args))
    return calls


class TestImage:
    def test_narrow_16_bit_image_is_not_black(self, canvas):
        canvas.show_image(image(), {}, {})
        middle = pixels(canvas)[100:300, 200:400]
        assert 60 < middle.mean() < 190

    def test_flat_image_and_missing_values_are_shown(self, canvas):
        canvas.show_image(np.full((50, 50), 7, np.uint8), {}, {})
        data = image((50, 50)).astype(np.float32)
        data[0] = np.nan
        canvas.show_image(data, {}, {})
        assert pixels(canvas)[150:250, 250:350].mean() > 60

    def test_a_1_bit_image_is_shown(self, canvas):
        mask = np.zeros((200, 300), bool)
        mask[:, 150:] = True
        canvas.show_image(mask, {}, {})
        shot = pixels(canvas)
        assert shot[200, 200].max() < 60 and shot[200, 400].min() > 200

    def test_new_image_of_another_shape_removes_labels_and_outline(self, canvas):
        canvas.show_image(image(), {}, {})
        labels = np.ones((200, 300), np.uint32)
        canvas.show_labels(labels, selected=1)
        canvas.show_outline(labels > 0)
        assert is_pink(pixels(canvas)).sum() > 10_000
        canvas.show_image(image((150, 100)), {}, {})
        shot = pixels(canvas)
        assert not is_pink(shot).any()
        flat = image((150, 100)) * 0 + 1000
        canvas.show_image(flat, {}, {})
        assert pixels(canvas).max() < 140  # mid grey, and no white outline either
        canvas.show_labels(np.ones((150, 100), np.uint32))
        assert is_pink(pixels(canvas)).any()

    def test_one_viewer_model_and_no_napari_viewer(self, canvas):
        import napari

        for shape in ((50, 60), (60, 50)):
            canvas.show_image(image(shape), {}, {})
        assert napari.current_viewer() is None
        assert len(canvas._viewer.layers) == 1

    def test_centres_on_a_place_and_tells_where_it_is(self, canvas):
        canvas.show_image(image(), {}, {})
        moved = []
        canvas.view_changed.connect(lambda: moved.append(1))
        canvas.center_on(60, 200, 10)
        spot = canvas.to_widget(60, 200)
        assert spot == widget_position(canvas, 60, 200) and moved
        assert (spot.x(), spot.y()) == (canvas.width() / 2, canvas.height() / 2)
        zoom = canvas._viewer.scene.camera.zoom
        canvas.center_on(60, 100, 100)  # a large object: does not zoom out
        assert canvas._viewer.scene.camera.zoom == zoom

    def test_switching_a_channel_keeps_objects_and_view(self, canvas, mouse):
        data = image()
        channel = np.zeros_like(data)
        channel[:, 150:] = 500
        canvas.show_image(data, {"DAPI": channel}, {"DAPI": "blue"})
        canvas.show_labels(np.pad(np.ones((50, 50), np.uint32), ((0, 150), (0, 250))))
        mouse.wheel(QPointF(200, 100), 1)
        zoom = canvas._viewer.scene.camera.zoom
        blue = pixels(canvas)[300, 500]
        assert blue[2] > blue[0] + 50
        canvas.show_image(data, {}, {"DAPI": "blue"})
        grey = pixels(canvas)
        assert abs(grey[300, 500, 2] - grey[300, 500, 0]) < 10
        assert is_pink(grey).any()
        assert canvas._viewer.scene.camera.zoom == zoom

    def test_image_stays_whole_when_the_window_changes_until_zoomed(
        self, canvas, mouse
    ):
        canvas.show_image(image(), {}, {})
        before = canvas._viewer.scene.camera.zoom
        canvas.resize(300, 200)
        QApplication.processEvents()
        assert canvas._viewer.scene.camera.zoom == pytest.approx(before / 2)
        mouse.wheel(QPointF(10, 10), 2)
        zoomed = canvas._viewer.scene.camera.zoom
        canvas.resize(600, 400)
        QApplication.processEvents()
        assert canvas._viewer.scene.camera.zoom == zoomed


class TestObjects:
    def test_objects_are_pink_and_the_selected_one_white(self, canvas):
        canvas.show_image(np.full((200, 300), 5, np.uint8), {}, {})
        labels = np.zeros((200, 300), np.uint32)
        labels[50:100, 50:100], labels[50:100, 150:200] = 1, 2
        canvas.show_labels(labels, selected=2)
        shot = pixels(canvas)
        rim = widget_position(canvas, 75, 49.8).toPoint()
        assert is_pink(shot[rim.y(), rim.x() : rim.x() + 3]).any()
        rim = widget_position(canvas, 75, 149.8).toPoint()
        assert shot[rim.y(), rim.x() : rim.x() + 3].min(axis=1).max() > 230
        canvas.show_labels(labels, selected=1)
        shot = pixels(canvas)
        assert shot[rim.y(), rim.x() : rim.x() + 3].min(axis=1).max() < 200

    def test_only_the_changed_pixels_are_uploaded(self, canvas, monkeypatch):
        canvas.show_image(image(), {}, {})
        labels = np.zeros((200, 300), np.uint32)
        canvas.show_labels(labels)
        boxes = []
        upload = canvas._upload
        monkeypatch.setattr(
            canvas, "_upload", lambda box: (boxes.append(box), upload(box))
        )
        labels[20:30, 40:60] = 3  # the same array changed in place, as Objects does
        canvas.show_labels(labels)
        canvas.show_labels(labels, selected=3)
        assert boxes == [(slice(20, 30), slice(40, 60))]
        assert is_pink(pixels(canvas)).any()

    def test_object_ids_over_16_bits_are_shown(self, canvas):
        canvas.show_image(image(), {}, {})
        labels = np.zeros((200, 300), np.uint32)
        labels[50:150, 50:100], labels[50:150, 200:250] = 65536, 65537
        canvas.show_labels(labels, selected=65536)
        pink = is_pink(pixels(canvas))
        assert pink[200, widget_position(canvas, 100, 75).toPoint().x()]
        assert pink[200, widget_position(canvas, 100, 225).toPoint().x()]

    def test_outline_is_drawn_around_the_mask(self, canvas):
        canvas.show_image(np.full((200, 300), 5, np.uint8), {}, {})
        mask = np.zeros((200, 300), np.uint8)
        mask[60:120, 100:180] = 1
        canvas.show_outline(mask)
        bright = np.argwhere(pixels(canvas).min(axis=2) > 200)
        first = widget_position(canvas, 59.5, 99.5)
        last = widget_position(canvas, 119.5, 179.5)
        assert np.abs(bright.min(axis=0) - (first.y(), first.x())).max() <= 2
        assert np.abs(bright.max(axis=0) - (last.y(), last.x())).max() <= 2
        canvas.show_outline(None)
        assert not (pixels(canvas).min(axis=2) > 200).any()

    def test_labels_of_another_shape_are_refused(self, canvas):
        canvas.show_image(image(), {}, {})
        with pytest.raises(ValueError, match="shape"):
            canvas.show_labels(np.zeros((300, 200), np.uint32))
        with pytest.raises(ValueError, match="shape"):
            canvas.show_outline(np.zeros((300, 200), bool))

    def test_image_larger_than_a_texture_keeps_its_outlines_in_place(
        self, canvas, monkeypatch
    ):
        monkeypatch.setattr(canvas_module, "get_max_texture_sizes", lambda: (128, 128))
        canvas.show_image(image((300, 400)), {}, {})
        labels = np.zeros((300, 400), np.uint32)
        canvas.show_labels(labels)
        labels[150:210, 200:280] = 1
        canvas.show_labels(labels)
        pink = np.argwhere(is_pink(pixels(canvas)))
        first = widget_position(canvas, 149.5, 199.5)
        last = widget_position(canvas, 209.5, 279.5)
        assert np.abs(pink.min(axis=0) - (first.y(), first.x())).max() <= 6
        assert np.abs(pink.max(axis=0) - (last.y(), last.x())).max() <= 6


class TestClicking:
    def test_click_gives_the_pixel_seen_on_screen_after_zooming(self, canvas, mouse):
        data = np.zeros((200, 300), np.uint8)
        data[40, 260] = 255
        canvas.show_image(data, {}, {})
        canvas._viewer.layers[0].contrast_limits = (0, 255)
        mouse.wheel(widget_position(canvas, 40, 262), 14)
        # Found on screen, not computed: the test does not trust the canvas' own maths.
        seen = np.argwhere(pixels(canvas).min(axis=2) > 200)
        assert len(seen) > 100
        clicks = record(canvas.clicked)
        for y, x in (seen.min(axis=0), seen.max(axis=0), seen.mean(axis=0)):
            mouse.click(QPointF(float(x) + 0.5, float(y) + 0.5))
        assert clicks == [(40.0, 260.0, False)] * 3

    @pytest.mark.parametrize(
        ("value", "least", "most"), [(700, 100, 155), (0, 100, 155), (65535, 250, 255)]
    )
    def test_an_image_of_one_value_is_not_black(self, canvas, value, least, most):
        canvas.show_image(np.full((200, 300), value, np.uint16), {}, {})
        middle = pixels(canvas)[canvas.height() // 2, canvas.width() // 2]
        assert least <= middle.min() and middle.max() <= most

    def test_zoom_keeps_the_pixel_under_the_mouse(self, canvas, mouse):
        canvas.show_image(image(), {}, {})
        spot = QPointF(420, 130)
        before = canvas._pixel(spot)
        for notches in (3, 5, -2):
            mouse.wheel(spot, notches)
            assert canvas._pixel(spot) == before

    def test_small_drag_is_a_click_and_a_larger_one_a_box(self, canvas, mouse):
        canvas.show_image(image(), {}, {})
        clicks, boxes = record(canvas.clicked), record(canvas.boxed)
        start = widget_position(canvas, 50, 60)
        mouse.drag(start, start + QPointF(2, 2))
        assert clicks == [(50.0, 60.0, False)] and not boxes
        mouse.drag(start, start + QPointF(20, 9), widget_position(canvas, 90, 20))
        assert len(clicks) == 1
        assert boxes == [(50.0, 20.0, 90.0, 60.0)]

    def test_box_is_shown_while_dragging_and_ends_at_the_image(self, canvas, mouse):
        canvas.show_image(np.full((200, 300), 5, np.uint8), {}, {})
        boxes = record(canvas.boxed)
        mouse.press(widget_position(canvas, 100, 200))
        mouse.move(QPointF(599, 399))
        assert (pixels(canvas).min(axis=2) > 200).any()
        mouse.release(QPointF(599, 399))
        assert not (pixels(canvas).min(axis=2) > 200).any()
        assert boxes == [(100.0, 200.0, 199.0, 299.0)]

    def test_alt_is_passed_on(self, canvas, mouse):
        canvas.show_image(image(), {}, {})
        clicks = record(canvas.clicked)
        mouse.click(widget_position(canvas, 10, 10), modifiers=ALT)
        assert clicks == [(10.0, 10.0, True)]

    def test_hover_is_told_once_per_pixel_and_when_the_mouse_leaves(
        self, canvas, mouse
    ):
        canvas.show_image(image(), {}, {})
        hovers, left = record(canvas.hovered), record(canvas.left)
        spot = widget_position(canvas, 70, 80)
        mouse.move(spot)
        mouse.move(spot + QPointF(0.3, 0.3))
        assert hovers == [(70.0, 80.0)]
        mouse.move(QPointF(1, 1))  # beside the image
        assert len(left) == 1
        canvas.set_tool("brush")
        mouse.move(spot)
        assert len(hovers) == 1

    def test_clicks_beside_the_image_or_without_one_do_nothing(self, canvas, mouse):
        clicks = record(canvas.clicked)
        mouse.click(QPointF(300, 200))
        canvas.show_image(image(), {}, {})
        mouse.click(QPointF(1, 1))
        assert not clicks


class TestBrush:
    def setup_canvas(self, canvas) -> np.ndarray:
        canvas.show_image(image(), {}, {})
        labels = np.zeros((200, 300), np.uint32)
        labels[80:120, 60:100], labels[80:120, 140:180] = 1, 2
        canvas.show_labels(labels, selected=1, new_id=3)
        return labels

    def test_stroke_extends_its_object_and_leaves_others_alone(self, canvas, mouse):
        labels = self.setup_canvas(canvas)
        original = labels.copy()
        strokes = record(canvas.stroked)
        canvas.set_tool("brush", 1)
        canvas.set_brush_size(10)
        mouse.drag(widget_position(canvas, 100, 80), widget_position(canvas, 100, 200))
        ((before, after),) = strokes
        assert np.array_equal(before, original)
        assert np.array_equal(labels, original)  # the caller's array is not touched
        assert np.array_equal(after == 2, original == 2)
        assert (after[100, 80:140] == 1).all() and (after[100, 180:201] == 1).all()
        changed = np.argwhere(before != after)
        assert (changed.min(axis=0) == (95, 100)).all()
        assert (changed.max(axis=0) == (105, 205)).all()

    def test_brush_without_an_object_paints_a_new_one(self, canvas, mouse):
        self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        canvas.set_tool("brush")
        mouse.click(widget_position(canvas, 30, 30))
        after = strokes[0][1]
        assert after[30, 30] == 3
        canvas.show_labels(after, new_id=4)
        mouse.click(widget_position(canvas, 30, 90))
        assert strokes[1][1][30, 90] == 4

    def test_smallest_brush_paints_the_pixel_it_is_on(self, canvas, mouse):
        self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        canvas.set_tool("brush")
        canvas.set_brush_size(1)
        mouse.click(widget_position(canvas, 30.4, 50.4))
        assert strokes[0][1][30, 50] == 3
        assert (strokes[0][1] == 3).sum() <= 3

    def test_eraser_erases_one_object_or_all(self, canvas, mouse):
        labels = self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        path = widget_position(canvas, 100, 70), widget_position(canvas, 100, 170)
        canvas.set_tool("erase", 1)
        mouse.drag(*path)
        after = strokes[0][1]
        assert after[100, 80] == 0
        assert np.array_equal(after == 2, labels == 2)
        canvas.show_labels(labels)
        canvas.set_tool("erase")
        mouse.drag(*path)
        after = strokes[1][1]
        assert after[100, 80] == 0 and after[100, 160] == 0

    def test_stroke_that_changes_nothing_is_not_told(self, canvas, mouse):
        self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        canvas.set_tool("erase")
        mouse.click(widget_position(canvas, 10, 10))
        canvas.set_tool("brush", 1)
        canvas.set_brush_size(4)
        mouse.click(widget_position(canvas, 100, 80))  # inside its own object
        mouse.click(QPointF(2, 200))  # beside the image
        assert not strokes

    def test_stroke_is_visible_while_drawing(self, canvas, mouse):
        canvas.show_image(image(), {}, {})
        canvas.set_tool("brush")
        mouse.press(widget_position(canvas, 50, 50))
        mouse.move(widget_position(canvas, 50, 150))
        assert is_pink(pixels(canvas)).sum() > 1000

    def test_objects_that_arrive_during_a_stroke_are_kept(self, canvas, mouse):
        labels = self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        canvas.set_tool("brush", 1)
        mouse.press(widget_position(canvas, 100, 80))
        mouse.move(widget_position(canvas, 100, 130))
        labels[90:110, 105:115] = 7  # a proposal that just finished
        canvas.show_labels(labels)
        mouse.release(widget_position(canvas, 100, 130))
        after = strokes[0][1]
        assert (after[90:110, 105:115] == 7).all()
        assert (after[100, 120:130] == 1).all()

    def test_a_new_object_stays_one_of_its_own(self, canvas, mouse):
        """An object that arrives while it is painted took the ID it was to get."""
        labels = self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        canvas.set_tool("brush")
        mouse.press(widget_position(canvas, 30, 30))
        labels[180:190, 280:290] = 3
        canvas.show_labels(labels, new_id=4)
        mouse.release(widget_position(canvas, 30, 30))
        after = strokes[0][1]
        assert after[30, 30] == 4 and after[185, 285] == 3

    def test_another_tool_ends_the_stroke(self, canvas, mouse):
        self.setup_canvas(canvas)
        strokes = record(canvas.stroked)
        canvas.set_tool("brush")
        mouse.press(widget_position(canvas, 30, 30))
        canvas.set_tool("click")
        assert len(strokes) == 1


class TestTwoButtons:
    """The button that was pressed first is the one that counts."""

    @pytest.fixture
    def at(self, canvas):
        canvas.show_image(image(), {}, {})
        canvas.set_tool("brush")
        canvas.set_brush_size(5)
        return lambda x: widget_position(canvas, 100, x)

    def test_a_stroke_is_kept_when_the_wheel_is_pressed_too(self, canvas, mouse, at):
        strokes = record(canvas.stroked)
        center = canvas._viewer.scene.camera.center
        mouse.press(at(50))
        mouse.press(at(60), MIDDLE)
        mouse.move(at(80))
        mouse.release(at(80), button=LEFT)
        mouse.release(at(80), button=MIDDLE)
        mouse.move(at(200))  # nothing is held: this paints nothing
        assert len(strokes) == 1 and canvas._stroke is None
        assert not strokes[0][1][100, 90:].any()
        assert canvas._viewer.scene.camera.center == center

    def test_moving_the_image_paints_nothing(self, canvas, mouse, at):
        strokes = record(canvas.stroked)
        mouse.press(at(50), MIDDLE)
        mouse.press(at(50), LEFT)
        mouse.release(at(50), button=MIDDLE)
        mouse.move(at(90))
        mouse.release(at(90), button=LEFT)
        assert strokes == []

    def test_a_release_that_never_came_does_not_block_the_mouse(
        self, canvas, mouse, at
    ):
        """It can go to another window."""
        strokes = record(canvas.stroked)
        mouse.press(at(50), MIDDLE)
        mouse.held = NONE
        mouse.drag(at(50), at(60))
        assert len(strokes) == 1


class TestLoop:
    """Drawing around an object with the brush fills it."""

    def draw(self, canvas, mouse, labels, *path, object_id=0, size=6):
        canvas.show_image(image(), {}, {})
        canvas.show_labels(labels, new_id=int(labels.max()) + 1)
        canvas.set_tool("brush", object_id)
        canvas.set_brush_size(size)
        strokes = record(canvas.stroked)
        mouse.drag(*(widget_position(canvas, y, x) for y, x in path))
        return strokes[0][1]

    SQUARE = ((40, 40), (40, 120), (120, 120), (120, 40), (42, 40))

    def test_closed_loop_is_filled_on_screen_too(self, canvas, mouse):
        after = self.draw(canvas, mouse, np.zeros((200, 300), np.uint32), *self.SQUARE)
        assert (after[40:121, 40:121] == 1).all()
        middle = widget_position(canvas, 80, 80).toPoint()
        assert is_pink(pixels(canvas))[middle.y(), middle.x()]

    def test_open_loop_is_not_filled(self, canvas, mouse):
        path = self.SQUARE[:-1]
        after = self.draw(canvas, mouse, np.zeros((200, 300), np.uint32), *path)
        assert after[80, 80] == 0

    def test_other_objects_inside_the_loop_stay(self, canvas, mouse):
        labels = np.zeros((200, 300), np.uint32)
        labels[70:90, 70:90] = 5
        after = self.draw(canvas, mouse, labels, *self.SQUARE)
        assert np.array_equal(after == 5, labels == 5)
        assert after[60, 60] == 6

    def test_a_hole_the_object_had_stays_and_a_new_one_is_filled(self, canvas, mouse):
        labels = np.zeros((200, 300), np.uint32)
        labels[40:120, 40:120] = 1
        labels[60:80, 60:80] = 0  # a lumen somebody erased
        path = (50, 118), (50, 160), (110, 160), (110, 118)
        after = self.draw(canvas, mouse, labels, *path, object_id=1)
        assert (after[60:80, 60:80] == 0).all()
        assert after[80, 140] == 1


class TestSpace:
    def test_space_pans_without_changing_the_tool(self, canvas, mouse):
        canvas.show_image(image(), {}, {})
        strokes = record(canvas.stroked)
        canvas.set_tool("brush")
        mouse.wheel(QPointF(300, 200), 6)
        start, stop = QPointF(303, 203), QPointF(253, 223)
        held = canvas._pixel(start)
        key(canvas, TYPES.KeyPress, Qt.Key.Key_Space, " ")
        mouse.drag(start, QPointF(280, 210), stop)
        key(canvas, TYPES.KeyRelease, Qt.Key.Key_Space, " ")
        assert canvas._pixel(stop) == held
        assert not strokes
        mouse.click(stop)
        assert len(strokes) == 1

    def test_middle_button_pans(self, canvas, mouse):
        canvas.show_image(image(), {}, {})
        clicks = record(canvas.clicked)
        held = canvas._pixel(QPointF(300, 200))
        mouse.drag(QPointF(300, 200), QPointF(260, 210), button=MIDDLE)
        assert canvas._pixel(QPointF(260, 210)) == held
        assert not clicks

    def test_other_keys_reach_the_page(self, qtbot):
        class Page(QWidget):
            def __init__(self):
                super().__init__()
                self.keys = []
                self.canvas = Canvas()
                QVBoxLayout(self).addWidget(self.canvas)

            def keyPressEvent(self, event):  # noqa: N802
                self.keys.append(event.key())

        page = Page()
        qtbot.addWidget(page)
        page.show()
        qtbot.waitExposed(page)
        key(page.canvas, TYPES.KeyPress, Qt.Key.Key_N, "n")
        key(page.canvas, TYPES.KeyPress, Qt.Key.Key_Space, " ")
        assert page.keys == [Qt.Key.Key_N]
        page.canvas.close()


class TestHiding:
    def test_objects_are_hidden_while_h_is_held(self, canvas):
        canvas.show_image(image(), {}, {})
        canvas.show_labels(np.ones((200, 300), np.uint32))
        key(canvas, TYPES.KeyPress, Qt.Key.Key_H, "h")
        assert not is_pink(pixels(canvas)).any()
        key(canvas, TYPES.KeyRelease, Qt.Key.Key_H, "h")
        assert is_pink(pixels(canvas)).any()

    def test_objects_come_back_when_the_window_loses_the_keyboard(self, canvas):
        canvas.show_image(image(), {}, {})
        canvas.show_labels(np.ones((200, 300), np.uint32))
        key(canvas, TYPES.KeyPress, Qt.Key.Key_H, "h")
        event = QFocusEvent(TYPES.FocusOut)
        QApplication.sendEvent(canvas.focusProxy(), event)
        assert is_pink(pixels(canvas)).any()


class TestClosing:
    def test_closing_lets_go_of_the_canvas_and_the_image(self, qtbot):
        """As the window does it: the page closes its canvas and is deleted later."""
        page = QWidget()
        canvas = Canvas(page)
        page.show()
        qtbot.waitExposed(page)
        data = image()
        canvas.show_image(data, {"DAPI": data.copy()}, {})
        canvas.show_labels(np.ones(data.shape, np.uint32))
        pixels(canvas)
        kept = [
            weakref.ref(thing)
            for thing in (
                data,
                canvas._viewer,
                canvas._canvas,
                canvas._canvas._scene_canvas,
                canvas._objects,
                canvas._viewer.layers[0],
            )
        ]
        canvas.close()
        canvas.close()  # twice does no harm
        page.deleteLater()
        del data, canvas, page
        QApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        QApplication.processEvents()
        gc.collect()
        assert [type(ref()).__name__ for ref in kept if ref() is not None] == []

    def test_late_calls_after_closing_are_ignored(self, canvas):
        canvas.show_image(image(), {}, {})
        canvas.close()
        canvas.show_outline(np.ones((200, 300), bool))
        canvas.show_labels(np.ones((200, 300), np.uint32))
        canvas.set_tool("brush")
        canvas.show_image(image(), {}, {})
