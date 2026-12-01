"""The optional "Segment with model" dock next to micro-SAM (napari-multi-segmenter).

When ``napari_multi_segmenter`` is installed, the annotation viewer gets its
"Segment with model" dock: Cellpose or StarDist proposes objects in micro-SAM's
``auto_segmentation`` layer, the user commits and corrects them. A
:class:`PresegmentTracker` remembers per image which model and parameters made the
last proposal, so the saved mask can record it (``Row.segmented_with``).

Nothing else in the package imports ``napari_multi_segmenter``.
"""

from __future__ import annotations

import importlib
import importlib.util
import logging
from collections.abc import Callable
from typing import Any

logger = logging.getLogger(__name__)

DOCK_NAME = "Segment with model"
DOCK_AREA = "left"  # below the layer list: micro-SAM uses the right side
IMAGE_LAYER = "image"
PROPOSAL_LAYER = "auto_segmentation"


def available() -> bool:
    """Whether napari-multi-segmenter is installed (without importing it)."""
    return importlib.util.find_spec("napari_multi_segmenter") is not None


class PresegmentTracker:
    """Docks the "Segment with model" widget and maps its proposals to annotation IDs."""

    def __init__(self) -> None:
        self.widget: Any = None
        self._viewer: Any = None
        self._dock: Any = None
        self._image_layer: Any = None
        self._annotation_id_of: Callable[[int], str | None] = lambda _source: None
        self._values: dict[str, str] = {}

    def attach(
        self, viewer: Any, annotation_id_of: Callable[[int], str | None]
    ) -> None:
        """Dock the widget in ``viewer`` on its ``image`` layer.

        ``annotation_id_of(source)`` maps the ``id()`` of the image data a run started
        on to the annotation ID of that image (``None``: not one of ours).

        A missing, old or broken napari-multi-segmenter is logged and leaves the
        viewer without the dock: annotation goes on without it.
        """
        self._viewer = viewer
        self._annotation_id_of = annotation_id_of
        self._values = {}
        try:
            segmenter = importlib.import_module("napari_multi_segmenter")
            self.widget = segmenter.PresegmentWidget(viewer)
            self.widget.on_proposal(self._record)
            self._dock = viewer.window.add_dock_widget(
                self.widget, name=DOCK_NAME, area=DOCK_AREA
            )
        except Exception:  # noqa: BLE001 - an optional extra must not stop annotation
            logger.warning(
                "Segment with model dock not available (napari-multi-segmenter missing, "
                "outdated or broken); annotating without it",
                exc_info=True,
            )
            self.detach()
            return
        if IMAGE_LAYER in viewer.layers:
            self._image_layer = viewer.layers[IMAGE_LAYER]
            self.widget.image.value = self._image_layer
            self._image_layer.events.data.connect(self._clear_proposal)

    def _record(self, proposal: Any) -> None:
        annotation_id = self._annotation_id_of(proposal.source)
        if annotation_id is None:
            return
        segmenter = importlib.import_module("napari_multi_segmenter")
        self._values[annotation_id] = segmenter.describe(
            proposal.model, proposal.params
        )

    def _clear_proposal(self, _event: object = None) -> None:
        """A new image: the previous image's proposal must not be committed to it."""
        try:
            layer = self._viewer.layers[PROPOSAL_LAYER]
        except (KeyError, AttributeError):
            return
        if layer.data.any():
            layer.data[:] = 0
            layer.refresh()

    def segmented_with(self, annotation_id: str) -> str | None:
        return self._values.get(annotation_id)

    def collected(self) -> dict[str, str]:
        return dict(self._values)

    def detach(self) -> None:
        """Remove the dock; safe to call twice or without :meth:`attach`."""
        if self._image_layer is not None:
            try:
                self._image_layer.events.data.disconnect(self._clear_proposal)
            except Exception:  # noqa: BLE001 - the layer may be gone already
                logger.debug(
                    "Segment with model: image layer already gone", exc_info=True
                )
            self._image_layer = None
        if self.widget is not None:
            try:  # the model workers hold GPU memory: stop them with the dock
                self.widget.shutdown()
            except Exception:  # noqa: BLE001 - never block the end of a session
                logger.warning(
                    "Segment with model: could not stop the model workers",
                    exc_info=True,
                )
            self.widget = None
        if self._dock is not None and self._viewer is not None:
            try:
                self._viewer.window.remove_dock_widget(self._dock)
            except Exception:  # noqa: BLE001 - the viewer may be closing
                logger.debug("Segment with model: dock already gone", exc_info=True)
        self._dock = None
