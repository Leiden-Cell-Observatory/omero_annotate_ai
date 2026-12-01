# ruff: noqa: T201 - a command-line check: it reports by printing
"""Check the napari dock with real micro-SAM and real models, before a merge.

CI runs the dock tests with micro-SAM faked; this script runs the real thing on a
machine with a GPU (or a patient CPU), headless:

    QT_QPA_PLATFORM=offscreen SEGMENTER_ENVS=<napari-multi-segmenter>/envs \\
        pixi run -e dev python scripts/check_dock_gpu.py <set folder> [--model stardist]

<set folder> is a training set with at least two annotated units. It is copied to a
temporary folder first; the set itself is not changed. The script opens the copy in
the dock in review mode and checks that

- micro-SAM's dock gets the spare height of the right column,
- a model run started on the first unit and left behind (Accept at once) is not
  recorded,
- on the last unit, a run of ``--model`` lands in ``auto_segmentation`` and, once
  committed and accepted, is recorded in the unit's ``segmented_with``,
- the other units keep what they had,
- no model worker is left running after the viewer closes.

Exit status 0 when all checks pass. Needs napari-multi-segmenter with the model
environments installed (``SEGMENTER_ENVS``).
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import psutil


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("set_folder", type=Path)
    parser.add_argument(
        "--model", default="stardist", help="model run on the last unit"
    )
    parser.add_argument(
        "--late-model", default="cellpose4", help="model left behind on the first unit"
    )
    args = parser.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # os._exit() below skips flushing

    import napari
    from qtpy.QtWidgets import QApplication

    from omero_annotate_ai.napari_plugin._widget import OMEROAnnotateDock

    home = Path(tempfile.mkdtemp(prefix="check_dock_"))
    copy = home / "local" / args.set_folder.name
    shutil.copytree(args.set_folder, copy)
    table = copy / "tracking_table.csv"
    before = {
        r["annotation_id"]: r["segmented_with"] for r in csv.DictReader(table.open())
    }
    failures: list[str] = []

    def check(ok: bool, what: str) -> None:
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            failures.append(what)

    def pump(seconds: float) -> None:
        end = time.time() + seconds
        while time.time() < end:
            QApplication.processEvents()
            time.sleep(0.02)

    def wait(condition, seconds: float, what: str) -> None:
        end = time.time() + seconds
        while time.time() < end:
            QApplication.processEvents()
            if condition():
                return
            time.sleep(0.05)
        print(f"FAIL  timed out waiting for {what}; dock says {dock.status.text()!r}")
        os._exit(1)

    viewer = napari.Viewer(show=True)
    viewer.window._qt_window.resize(1600, 1000)
    dock = OMEROAnnotateDock(viewer, home=home)
    omero_dock = viewer.window.add_dock_widget(
        dock, name="omero-annotate-ai", area="right"
    )
    wait(lambda: dock.open_button.isEnabled(), 120, "the set list")
    dock.review.setChecked(True)
    dock.open_button.click()
    wait(lambda: dock._pages.currentIndex() == 1, 600, "the annotate page")

    first = last = None
    while True:
        wait(lambda: dock._ready or dock._pages.currentIndex() == 0, 900, "an image")
        if dock._pages.currentIndex() == 0:
            break
        found = re.search(r"Image (\d+)/(\d+)", dock.current_label.text())
        index, total = (int(found[1]), int(found[2])) if found else (1, 1)
        tracker = dock._controller.tracker
        segmenter = tracker.widget if tracker is not None else None
        if segmenter is None:
            print(
                "FAIL  no Segment with model dock: is napari-multi-segmenter installed?"
            )
            os._exit(1)
        if index == 1:
            pump(1)
            micro = viewer.window._dock_widgets["micro-SAM"]
            check(
                micro.height() > omero_dock.height(),
                f"micro-SAM gets the spare height ({micro.height()} px vs "
                f"{omero_dock.height()} px for the OMERO dock)",
            )
        unit = dock._batch.items[dock._cursor].annotation_id if dock._batch else None
        if index == total:
            last = unit
            # the run left behind must end first: the dock allows one run at a time
            wait(lambda s=segmenter: s.button.enabled, 900, "the late run")
            late_status = segmenter.status.value
            check(
                "discarded" in late_status,
                f"the run left behind is discarded ({late_status!r})",
            )
            segmenter.model.value = args.model
            segmenter._clicked()
            wait(lambda s=segmenter: s.button.enabled, 900, args.model)
            labels = viewer.layers["auto_segmentation"].data
            objects = len(np.unique(labels)) - 1
            check(objects > 0, f"{args.model} proposed {objects} objects on {unit}")
            committed = viewer.layers["committed_objects"]
            committed.data = labels.astype(committed.data.dtype)
        elif first is None:
            first = unit
            segmenter.model.value = args.late_model
            segmenter._clicked()  # left behind: Accept before it returns
        dock.accept_button.click()
        wait(lambda: not dock._ready, 120, "Accept")
        if index == total:
            break

    if segmenter is not None:  # let a late run return, so it can be (not) recorded
        wait(lambda: segmenter.button.enabled, 900, "the late run")
    dock.finish_button.click()
    wait(lambda: dock._pages.currentIndex() == 0, 120, "Finish")
    viewer.close()
    pump(2)

    after = {
        r["annotation_id"]: r["segmented_with"] for r in csv.DictReader(table.open())
    }
    check(
        last is not None and after[last].startswith(f"{args.model}:"),
        f"{last} records {after.get(last)!r}",
    )
    for unit, value in before.items():
        if unit != last:
            check(after[unit] == value, f"{unit} keeps {value or 'nothing'!r}")
    from napari_multi_segmenter.models import ENVS

    envs = str(ENVS.resolve())
    workers = [  # the model environments' Python processes (Appose workers)
        p
        for p in psutil.Process().children(recursive=True)
        if p.is_running() and envs in " ".join(p.cmdline())
    ]
    names = [" ".join(p.cmdline())[:120] for p in workers]
    check(not workers, f"no model workers left ({len(workers)} running: {names})")

    shutil.rmtree(home, ignore_errors=True)
    print("all checks passed" if not failures else f"{len(failures)} check(s) failed")
    sys.stdout.flush()
    os._exit(1 if failures else 0)  # skip Qt's teardown: it can crash headless


if __name__ == "__main__":
    sys.exit(main())
