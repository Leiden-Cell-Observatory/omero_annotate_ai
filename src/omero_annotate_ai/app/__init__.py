"""OMERO Annotate: a desktop app to outline objects, train a model and run it.

Start it with ``omero-annotate`` (or ``python -m omero_annotate_ai.app``). The app
process never imports PyTorch or a segmentation library: models run in their own
processes (see :mod:`omero_annotate_ai.app.models`).
"""
