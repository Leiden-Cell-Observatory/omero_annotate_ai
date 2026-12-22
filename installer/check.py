"""Try what is installed once, on a made-up image: the app's window and every model.

    <install folder>/app/bin/python check.py [--window] [--models microsam,cellpose4]

Without options it tries everything. One line of JSON per part: ``ok``, and for a model
the device it ran on, the seconds one image took and how many of the made-up objects it
labelled; ``problem`` when it does not work. The exit code is 1 when something does not.
Runs in the app's environment and calls the models as the app does.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

SIZE = 256
MINUTES = 60  # for one model, with downloading its weights
CENTRES = [(y, x) for y in (45, 128, 211) for x in (45, 128, 211)]
RADIUS = 20


def made_up_image() -> tuple[np.ndarray, np.ndarray]:
    """Nine bright discs on a noisy background, and their labels."""
    y, x = np.mgrid[:SIZE, :SIZE]
    image = np.random.default_rng(0).normal(300, 30, (SIZE, SIZE))
    labels = np.zeros((SIZE, SIZE), np.uint32)
    for number, (cy, cx) in enumerate(CENTRES, 1):
        distance = np.hypot(y - cy, x - cx)
        image += 2500 / (1 + np.exp((distance - RADIUS) / 1.5))
        labels[distance <= RADIUS] = number
    return image.clip(0).astype(np.uint16), labels


def overlap(a: np.ndarray, b: np.ndarray) -> float:
    """Intersection over union of two masks."""
    either = int(np.count_nonzero(a | b))
    return int(np.count_nonzero(a & b)) / either if either else 0.0


def try_model(workers: Any, model: str) -> dict[str, Any]:
    image, labels = made_up_image()
    found: list[bool] = []
    seconds = 0.0
    if model == "microsam":
        from omero_annotate_ai.app.models import Prompt

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
            workers.embed("warm-up", image, Path(folder) / "warm-up.zarr")
            started = time.perf_counter()
            workers.embed("test", image[::-1].copy(), Path(folder) / "test.zarr")
            for number, (y, x) in enumerate(CENTRES, 1):
                mask = workers.outline(
                    "test", Prompt(points=((SIZE - 1 - y, x, True),))
                )
                found.append(overlap(mask, labels[::-1] == number) >= 0.5)
            seconds = time.perf_counter() - started
        workers.propose(model, image, {})  # gets the weights for whole images too
    else:
        for _ in range(2):  # the first time includes loading the model
            started = time.perf_counter()
            result = workers.propose(model, image, {})
            seconds = time.perf_counter() - started
        for number, (y, x) in enumerate(CENTRES, 1):
            at = result[y, x]
            found.append(bool(at) and overlap(result == at, labels == number) >= 0.5)
    outcome: dict[str, Any] = {
        "ok": sum(found) > len(found) / 2,
        "device": workers.device(model),
        "seconds": round(seconds, 2),
        "found": sum(found),
        "of": len(found),
    }
    if not outcome["ok"]:
        outcome["problem"] = (
            f"it labelled {sum(found)} of {len(found)} clear objects in a test image."
        )
    return outcome


def try_window() -> dict[str, Any]:
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QApplication

    from omero_annotate_ai.app.opengl import missing_opengl

    app = QApplication([])
    problem = missing_opengl()  # before anything of napari is imported, as in the app
    import napari
    from napari.components import ViewerModel

    from omero_annotate_ai.app.panel import Panel, dock

    if app.platformName() == "offscreen":  # no screen, so no OpenGL to try either
        panel = Panel(ViewerModel())
        panel.go_to("images")
        panel.shut_down()
        return {"ok": True, "image": None}
    if problem:
        return {"ok": False, "problem": problem, "image": False}
    viewer = napari.Viewer(show=False)
    panel = Panel(viewer)
    dock(panel, viewer)
    window = viewer.window._qt_window
    window.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
    window.resize(1400, 900)  # on a small screen the image would get no room
    window.show()
    panel.go_to("images")
    labels = np.zeros((100, 100), np.uint32)
    labels[20:80, 20:80] = 1
    panel.viewer.show(np.full((100, 100), 1000, np.uint16), labels)
    for _ in range(20):
        app.processEvents()
        time.sleep(0.02)
    picture = viewer.screenshot(canvas_only=True, flash=False)
    middle = picture[picture.shape[0] // 2, picture.shape[1] // 2, :3].astype(int)
    viewer.close()
    if np.ptp(middle) > 15:  # the colour of a label on a grey image
        return {"ok": True, "image": True}
    problem = "The window opens, but labels are not drawn on the image."
    return {"ok": False, "problem": problem, "image": False}


def report(what: str, outcome: dict[str, Any]) -> bool:
    print(json.dumps({"what": what, **outcome}, ensure_ascii=False), flush=True)
    return bool(outcome["ok"])


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    from omero_annotate_ai.app import envs

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--window", action="store_true", help="only the window")
    parser.add_argument("--models", help="only these models")
    args = parser.parse_args()
    everything = not args.window and args.models is None
    models = args.models.split(",") if args.models else []
    if everything:
        models = list(envs.installed())
    works = True
    if args.window or everything:
        if sys.platform == "linux" and not (
            os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")
        ):
            os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        # An empty home: the check neither reads nor changes the user's own.
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as home:
            os.environ["OMERO_ANNOTATE_AI_HOME"] = home
            works = report("window", try_window())
    if models:
        from omero_annotate_ai.app.models import ModelError, ModelWorkers

        workers = ModelWorkers()

        def give_up(model: str) -> None:
            problem = f"it did not answer in {MINUTES} minutes."
            report(model, {"ok": False, "problem": problem})
            workers.close()
            os._exit(1)

        try:
            for model in models:
                limit = threading.Timer(MINUTES * 60, give_up, [model])
                limit.daemon = True
                limit.start()
                try:
                    outcome = try_model(workers, model)
                except ModelError as error:
                    print(error.details, file=sys.stderr)
                    outcome = {"ok": False, "problem": str(error)}
                limit.cancel()
                works = report(model, outcome) and works
        finally:
            workers.close()
    return 0 if works else 1


if __name__ == "__main__":
    sys.exit(main())
