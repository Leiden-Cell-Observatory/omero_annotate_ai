# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# (conda's PyQt5 ships no type stubs, so Qt classes are unknown to pyright.)
"""Drives micro-SAM's 2D annotator inside the user's own napari viewer.

micro-SAM's ``batch_annotator`` does not fit a plugin: it computes embeddings
on the GUI thread, adds another dock per call and closes the viewer after the last
image. This controller reuses the same building blocks once per session and
switches images itself, the way ``batch_annotator`` does internally.

It depends on micro-SAM internals (``AnnotatorState``, ``Annotator(ndim=, reset_state=)``,
``Annotator._update_image``, the layer names ``image`` and ``committed_objects``).
``tests/test_napari_plugin.py::TestMicroSamContract`` pins them, so a micro-SAM
release that changes them fails loudly there instead of in a user's session.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np

from ._workers import Embedding

if TYPE_CHECKING:
    import napari

    from ..presegment import PresegmentTracker

IMAGE_LAYER = "image"
MASK_LAYER = "committed_objects"
CONTEXT_SUFFIX = " (context)"
"""Context channel layers are named after the channel plus this."""
SUPPORTED_MICRO_SAM = (2, 0)
"""The micro-SAM minor version whose internals this controller drives."""


def give_spare_height(viewer: napari.Viewer, dock: Any) -> None:
    """Give ``dock`` the spare height of its column.

    napari adds stretch to every side dock, so docks in one column share its height
    evenly: the short OMERO dock showed an empty area and micro-SAM's dock below it
    had to scroll. The other docks keep their minimum height. Runs on the next turn
    of the event loop: right after docking, Qt has not placed the new dock yet.
    """
    from qtpy.QtCore import QTimer

    QTimer.singleShot(0, lambda: _resize_column(viewer, dock))


def _resize_column(viewer: napari.Viewer, dock: Any) -> None:
    from qtpy.QtCore import Qt
    from qtpy.QtWidgets import QDockWidget

    try:
        window = viewer.window._qt_window
        area = window.dockWidgetArea(dock)
    except (AttributeError, RuntimeError):  # the viewer or dock closed meanwhile
        return
    column = [
        other
        for other in window.findChildren(QDockWidget)
        if other.isVisible()
        and not other.isFloating()
        and window.dockWidgetArea(other) == area
    ]
    if dock not in column:
        return
    for other in column:
        # Qt keeps a dock's minimum height at the tallest content it ever had (the
        # OMERO dock's start page); recompute it from what the dock shows now.
        other.setMinimumHeight(0)
        if other.layout() is not None:
            other.layout().activate()
    sizes = [window.height() if other is dock else 1 for other in column]
    window.resizeDocks(column, sizes, Qt.Orientation.Vertical)


class LayerConflict(RuntimeError):
    """The viewer already holds a layer with a name micro-SAM needs."""


class MicroSamController:
    """Shows one image at a time in micro-SAM's annotator and reads back the mask."""

    def __init__(
        self,
        viewer: napari.Viewer,
        tracker: PresegmentTracker | None = None,
        annotation_id_of: Callable[[int], str | None] | None = None,
    ) -> None:
        """``tracker`` docks the Segment with model widget next to micro-SAM on the first
        image; ``annotation_id_of`` maps the ``id()`` of shown pixels to their unit."""
        self._viewer = viewer
        self.tracker = tracker
        self._annotation_id_of = annotation_id_of or (lambda _source: None)
        self._annotator: Any = None
        self._dock: Any = None
        self._created: list[Any] = []  # layers this controller or micro-SAM added
        self._held: list[Any] = []  # layers hidden while the next image loads
        self._opacity: float | None = None  # the image layer's opacity before a hold
        self._decoder: tuple[str, Any] | None = None  # (model, its decoder), reused

    def check_layers(self) -> None:
        """Raise :class:`LayerConflict` if the viewer holds layers micro-SAM needs.

        Called before a session claims anything; layers of an earlier session of
        this controller are not a conflict (teardown removes them).
        """
        own = {id(layer) for layer in self._created}
        for name in (IMAGE_LAYER, MASK_LAYER):
            if name in self._viewer.layers and id(self._viewer.layers[name]) not in own:
                raise LayerConflict(
                    f"Rename or remove the layers '{IMAGE_LAYER}' and '{MASK_LAYER}' "
                    "first: micro-SAM uses these names."
                )

    def hold(self, pixels: np.ndarray | None) -> None:
        """While the next embedding computes: show ``pixels`` (if known) dimmed, hide
        micro-SAM's layers (the previous image's objects and prompts) and disable its
        dock, so nothing is drawn against an embedding of another image. A no-op
        before the first image, or if the user removed the image layer.
        """
        if self._annotator is None or IMAGE_LAYER not in self._viewer.layers:
            return
        image: Any = self._viewer.layers[IMAGE_LAYER]  # napari.layers.Image
        if pixels is not None:
            image.data = pixels
            image.reset_contrast_limits()
        if self._opacity is None:
            self._opacity = float(image.opacity)
            image.opacity = 0.4 * self._opacity
        self._held += [x for x in self._created if x is not image and x.visible]
        for layer in self._held:
            layer.visible = False
        self._dock.setEnabled(False)

    def _release_hold(self) -> None:
        if self._opacity is not None and IMAGE_LAYER in self._viewer.layers:
            self._viewer.layers[IMAGE_LAYER].opacity = self._opacity
        self._opacity = None
        for layer in self._held:
            if layer in self._viewer.layers:
                layer.visible = True
        self._held = []
        self._dock.setEnabled(True)

    def show(
        self,
        pixels: np.ndarray,
        embedding: Embedding,
        model_type: str,
        mask: np.ndarray | None = None,
        context: Mapping[str, np.ndarray] | None = None,
        colormaps: Mapping[str, str] | None = None,
        colormap: str = "gray",
    ) -> None:
        """Display ``pixels`` using a precomputed embedding.

        The committed objects start empty, or from ``mask`` (a saved mask to review).
        ``context`` (channel name -> pixels) is shown as extra layers in ``colormaps``
        next to the image; without it (an image saved in an earlier batch) they hide.
        ``colormap`` colours the annotated channel.
        """
        from micro_sam.sam_annotator._state import AnnotatorState
        from micro_sam.sam_annotator.annotator import Annotator

        state = AnnotatorState()
        if self._annotator is None:
            check_micro_sam_version()
            self.check_layers()
            self._created = [self._viewer.add_image(pixels, name=IMAGE_LAYER)]
        else:
            image: Any = self._viewer.layers[IMAGE_LAYER]  # napari.layers.Image
            image.data = pixels
            image.reset_contrast_limits()

        # The embedding is on disk already, so this only loads it (and the automatic
        # segmentation state of this image). As micro-SAM's batch annotator does: a
        # SAM2 model's decoder is loaded with the first image and then reused.
        decoder = embedding.decoder
        if decoder is None and self._decoder is not None:
            decoder = self._decoder[1] if self._decoder[0] == model_type else None
        state.image_shape = pixels.shape[:2]
        state.initialize_predictor(
            pixels,
            model_type=model_type,
            ndim=2,
            save_path=str(embedding.path),
            predictor=embedding.predictor,
            decoder=decoder,
            prefer_decoder=decoder is None,
            use_cli=True,
        )
        self._decoder = (model_type, state.decoder)
        state.image_scale = tuple(self._viewer.layers[IMAGE_LAYER].scale)

        if self._annotator is None:
            existing = {id(layer) for layer in self._viewer.layers}
            self._annotator = Annotator(self._viewer, ndim=2, reset_state=False)
            # micro-SAM's layers (prompts, current object, committed objects...).
            self._created += [x for x in self._viewer.layers if id(x) not in existing]
            self._dock = self._viewer.window.add_dock_widget(
                self._annotator, name="micro-SAM", area="right"
            )
            give_spare_height(self._viewer, self._dock)
            if self.tracker is not None:
                self.tracker.attach(self._viewer, self._annotation_id_of)
        self._annotator._update_image(segmentation_result=mask)
        image_layer: Any = self._viewer.layers[IMAGE_LAYER]
        image_layer.colormap = colormap
        self._show_context(context, colormaps or {})
        self._release_hold()

    def _show_context(
        self, context: Mapping[str, np.ndarray] | None, colormaps: Mapping[str, str]
    ) -> None:
        """Context layers sit right above the image, blended in, below micro-SAM's
        label layers, so the segmentation stays visible on top."""
        for name, colormap in colormaps.items():
            layer_name = name + CONTEXT_SUFFIX
            data = None if context is None else context.get(name)
            if layer_name in self._viewer.layers:
                layer: Any = self._viewer.layers[layer_name]
                layer.visible = data is not None
                if data is not None:
                    layer.data = data
                    layer.reset_contrast_limits()
            elif data is not None:
                layer = self._viewer.add_image(
                    data, name=layer_name, colormap=colormap, blending="additive"
                )
                self._created.append(layer)
                above_image = self._viewer.layers.index(IMAGE_LAYER) + 1
                self._viewer.layers.move(self._viewer.layers.index(layer), above_image)

    def current_mask(self) -> np.ndarray:
        """The objects the user has committed for the current image."""
        return np.asarray(self._viewer.layers[MASK_LAYER].data).copy()

    def teardown(self) -> None:
        """Remove micro-SAM's dock and the layers this controller and micro-SAM added.

        The masks are saved by then. Layers the user added (also mid-session) stay. A
        next session in the same viewer starts clean.
        """
        if self.tracker is not None:
            self.tracker.detach()
        if self._dock is not None:
            self._viewer.window.remove_dock_widget(self._dock)
        for layer in self._created:
            if layer in self._viewer.layers:
                self._viewer.layers.remove(layer)
        self._annotator = self._dock = None
        self._created, self._held, self._opacity = [], [], None
        self._decoder = None


def check_micro_sam_version() -> None:
    """Refuse a micro-SAM release whose internals the controller was not built for."""
    import micro_sam

    version = str(getattr(micro_sam, "__version__", "0.0"))
    major_minor = tuple(int(p) for p in version.split(".")[:2] if p.isdigit())
    if major_minor != SUPPORTED_MICRO_SAM:
        wanted = ".".join(map(str, SUPPORTED_MICRO_SAM))
        raise RuntimeError(
            f"The napari plugin needs micro-SAM {wanted}.x (found {version}); install "
            f'it with pip install "omero-annotate-ai[napari]" or "micro-sam=={wanted}.*".'
        )
