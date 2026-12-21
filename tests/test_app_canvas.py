"""The app's canvas: napari's vispy canvas without a napari window."""

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

pytestmark = [pytest.mark.napari, pytest.mark.canvas]


class TestNapariCanvasInPlainWidget:
    def test_canvas_renders_image_and_paint_without_a_viewer(self, qtbot):
        import napari
        from napari.components import ViewerModel
        from napari.qt import QtViewer
        from qtpy.QtWidgets import QVBoxLayout, QWidget

        widget = QWidget()
        qtbot.addWidget(widget)
        model = ViewerModel()
        canvas = QtViewer(model)
        QVBoxLayout(widget).addWidget(canvas)
        image = np.zeros((128, 128), np.uint16)
        image[32:96, 32:96] = 1000
        model.add_image(image)
        labels = model.add_labels(np.zeros(image.shape, np.uint32))
        labels.paint((64, 64), 1)
        widget.resize(400, 400)
        widget.show()
        qtbot.waitExposed(widget)
        shot = canvas.screenshot(flash=False)
        assert shot[..., :3].mean() > 5
        assert (labels.data > 0).any()
        assert napari.current_viewer() is None
        canvas.close()
