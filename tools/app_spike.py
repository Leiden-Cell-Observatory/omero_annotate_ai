"""Task 1 spike: napari's canvas in a plain Qt widget, and micro-SAM through Appose.

Run under xvfb:  QT_QPA_PLATFORM=xcb xvfb-run -a python tools/app_spike.py [--out DIR] [--no-sam]
Deleted in Task 6 of the app plan.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from pathlib import Path

import numpy as np

WORKER_LOAD = """
from micro_sam.v2.util import get_sam2_model, get_sam2_image_predictor
predictor = get_sam2_image_predictor(get_sam2_model(model_type=model_type))
task.export(predictor=predictor)
task.outputs["device"] = str(predictor.device)
"""

WORKER_EMBED = """
from micro_sam.v2.util import precompute_image_embeddings, resolve_default_tiling
pixels = image.ndarray().copy()
tile_shape, halo = resolve_default_tiling(pixels.shape, None, None)
embeddings = precompute_image_embeddings(
    predictor, pixels, ndim=2, tile_shape=tile_shape, halo=halo, verbose=False
)
task.export(embeddings=embeddings, tiled=tile_shape is not None)
task.outputs["tiled"] = tile_shape is not None
"""

WORKER_CLICK = """
import numpy as np
from micro_sam.v2.util import set_precomputed
from micro_sam.v2.prompt_based_segmentation import (
    promptable_segmentation_2d, tiled_promptable_segmentation_2d,
)
points, labels = np.array([[y, x]], dtype=float), np.array([1])
if tiled:
    mask = tiled_promptable_segmentation_2d(predictor, embeddings, points=points, labels=labels)
else:
    set_precomputed(predictor, embeddings)
    mask = promptable_segmentation_2d(predictor, points=points, labels=labels)
out.ndarray()[:] = np.asarray(mask).squeeze() > 0
"""


def canvas(out: Path) -> None:
    import napari
    from napari.components import ViewerModel
    from napari.qt import QtViewer
    from qtpy.QtWidgets import QApplication, QPushButton, QVBoxLayout, QWidget
    from skimage import data

    app = QApplication.instance() or QApplication(sys.argv)
    widget = QWidget()
    layout = QVBoxLayout(widget)
    model = ViewerModel()
    qt_viewer = QtViewer(model)
    layout.addWidget(QPushButton("A plain button"))
    layout.addWidget(qt_viewer)
    image = data.human_mitosis()
    model.add_image(image, name="image")
    labels = model.add_labels(np.zeros(image.shape, np.uint32), name="objects")
    labels.paint((200, 200), 1)
    labels.paint((300, 300), 2)
    widget.resize(800, 700)
    widget.show()
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    out.mkdir(parents=True, exist_ok=True)
    widget.grab().save(str(out / "spike_grab.png"))
    shot = qt_viewer.screenshot(flash=False)
    import imageio.v3 as iio

    iio.imwrite(out / "spike_canvas.png", shot)
    print("current_viewer:", napari.current_viewer())
    print("canvas screenshot mean:", float(shot[..., :3].mean()), shot.shape)
    print("painted pixels:", int((labels.data > 0).sum()))
    qt_viewer.close()
    widget.close()


def sam(model_type: str) -> None:
    import appose
    from skimage import data

    pixels = data.human_mitosis()
    start = time.perf_counter()
    service = appose.custom().base(sys.prefix).build().python()
    service.env(MPLBACKEND="Agg")
    try:
        task = service.task(WORKER_LOAD, {"model_type": model_type}).wait_for()
        if task.error:
            raise RuntimeError(task.error)
        load = time.perf_counter() - start
        print(f"load: {load:.1f}s on {task.outputs['device']}")
        with (
            appose.NDArray("uint16", list(pixels.shape)) as image,
            appose.NDArray("uint8", list(pixels.shape)) as out,
        ):
            image.ndarray()[:] = pixels
            start = time.perf_counter()
            task = service.task(WORKER_EMBED, {"image": image}).wait_for()
            if task.error:
                raise RuntimeError(task.error)
            print(
                f"embedding: {time.perf_counter() - start:.1f}s, tiled {task.outputs['tiled']}"
            )
            times = []
            for i in range(20):
                y, x = 100 + i * 15, 120 + i * 10
                start = time.perf_counter()
                task = service.task(
                    WORKER_CLICK, {"y": y, "x": x, "out": out}
                ).wait_for()
                if task.error:
                    raise RuntimeError(task.error)
                times.append(time.perf_counter() - start)
            print(
                f"clicks: median {statistics.median(times) * 1000:.0f} ms, "
                f"max {max(times) * 1000:.0f} ms, last mask {int(out.ndarray().sum())} px"
            )
    finally:
        service.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("spike"))
    parser.add_argument("--no-sam", action="store_true")
    parser.add_argument("--model", default="hvit_t_cells")
    args = parser.parse_args()
    canvas(args.out)
    if not args.no_sam:
        sam(args.model)
