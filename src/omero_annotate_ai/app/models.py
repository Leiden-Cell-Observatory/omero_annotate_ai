"""Model processes: micro-SAM for clicks, boxes and whole images, Cellpose and StarDist
for whole images.

Each model family runs in its own process and Python environment (see
:mod:`omero_annotate_ai.app.envs`) through Appose: they cannot share one environment,
the app stays small, and a model that crashes or runs out of memory does not take
the window with it. Pixels and masks travel through shared memory.

Call :class:`ModelWorkers` from one thread (the app's compute worker): every method
blocks until the model answers. Only :meth:`ModelWorkers.close` may come from another
thread; it ends a running call.

The proposal scripts, parameters and ``describe`` follow napari-multi-segmenter
(https://github.com/Leiden-Cell-Observatory/napari-multi-segmenter),
Copyright (c) 2026, Maarten Paul, BSD 3-Clause License: redistributions must retain
this copyright notice, the list of conditions and the disclaimer of that licence.
"""

from __future__ import annotations

import logging
import os
import sys
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from skimage.draw import polygon

from ..errors import OmeroAnnotateAIError
from ..processing.model_record import file_sha256
from . import envs, tiles

logger = logging.getLogger(__name__)

KEEP_TILES = 32
"""Tiles the micro-SAM process keeps in memory, about 16 MB each (the rest stay on disk,
from where one is back in a tenth of a second)."""

KEEP_BYTES = 2**30
"""Pixels the app keeps of images prepared for clicking, to prepare them again after a
restart: the ones used last, at least one."""

DEAF_SECONDS = 30
"""A model process that has not begun with a call by then is replaced."""

DEFAULT_SAM = "hvit_t_cells"
SAM_EM = ("hvit_s_em_mito", "hvit_s_em_nuclei")
"""micro-SAM's models for electron microscopy: mitochondria and nuclei."""

# Per model: parameter -> list of choices, (default, min, max), or "file" / "folder"
# for a path. 0 = the model's own default for diameter, prob_thresh, nms_thresh,
# foreground_threshold and min_size. micro-SAM's `method` is how it finds all objects:
# "sparse" from the model's flow, "apg" by asking itself about every candidate (slower),
# "dense" for objects that fill the image (not for the EM models).
# `own_model` is a model trained by the user; when set it replaces the pretrained one.
PARAMS: dict[str, dict[str, Any]] = {
    "cellpose4": {
        "variant": ["cpsam_v2", "cpsam"],
        "own_model": "file",
        "diameter": (0.0, 0.0, 500.0),
        "flow_threshold": (0.4, 0.0, 3.0),
        "cellprob_threshold": (0.0, -6.0, 6.0),
    },
    "cellpose3": {
        "variant": ["cyto3", "nuclei"],
        "own_model": "file",
        "diameter": (0.0, 0.0, 500.0),
        "flow_threshold": (0.4, 0.0, 3.0),
        "cellprob_threshold": (0.0, -6.0, 6.0),
    },
    "stardist": {
        "variant": ["2D_versatile_fluo", "2D_paper_dsb2018"],
        "own_model": "folder",
        "prob_thresh": (0.0, 0.0, 1.0),
        "nms_thresh": (0.0, 0.0, 1.0),
        "pmin": (1.0, 0.0, 100.0),
        "pmax": (99.8, 0.0, 100.0),
    },
    "microsam": {
        "variant": [
            DEFAULT_SAM,
            "hvit_s_cells",
            "hvit_b_cells",
            "hvit_l_cells",
            *SAM_EM,
        ],
        "own_model": "file",
        "method": ["sparse", "apg", "dense"],
        "foreground_threshold": (0.0, 0.0, 1.0),
        "min_size": (0.0, 0.0, 100000.0),
    },
}


NO_DENSE = "The method for tightly packed objects is not there for this model."

IDENTITY = ("version", "weights", "device", "dtype")


def defaults(model: str) -> dict[str, Any]:
    """The default value of each parameter of a proposal model."""
    return {k: "" if isinstance(v, str) else v[0] for k, v in PARAMS[model].items()}


def describe(model: str, params: Mapping[str, Any]) -> str:
    """``"<model>:<what> key=value ..."``, as ``Row.segmented_with`` stores it.

    ``<what>`` is the own model's file name, else the variant; the other parameters
    follow in the order of ``PARAMS[model]``, then what :meth:`ModelWorkers.made_with`
    knows of the model.
    """
    own = str(params.get("own_model") or "")
    what = Path(own).name if own else str(params.get("variant") or "pretrained")
    rest = [
        f"{key}={params[key]:g}"
        if isinstance(params[key], float)
        else f"{key}={params[key]}"
        for key in (*PARAMS.get(model, ()), *IDENTITY)
        if key not in ("variant", "own_model") and key in params
    ]
    return " ".join([f"{model}:{what}", *rest])


# --- worker scripts -----------------------------------------------------------
# Run inside the model's process. `task.export` keeps functions and models there
# between calls; inputs arrive as variables; NDArrays live in shared memory.
# `device` is where the model runs: "cuda" (NVIDIA, and AMD through ROCm), "mps"
# (Apple) or "cpu". Loading gets `gpu`, False where a GPU gave wrong results when the
# model was installed. Cellpose's `gpu=True` takes any of the three, best first.

# From macOS 26 on, PyTorch (2.8 to 2.14) on the GPU gives wrong numbers, without an error,
# for linear layers with a bias of some sizes: Cellpose 4 finds nothing and micro-SAM
# outlines something else. In two steps the numbers are right. Its attention routine
# failed to compile there in 16 bits, which micro-SAM uses; written out it works. 3D
# convolution fails to compile too; on one plane a 2D one does the same. Measured
# on GitHub's Macs: the same outlines as on the processor. macOS 15 needs neither.
TORCH = """
import math, platform
import torch
if torch.backends.mps.is_available() and int(platform.mac_ver()[0].split(".")[0]) > 15:
    functional = torch.nn.functional
    whole_linear = functional.linear
    whole_attention = functional.scaled_dot_product_attention
    def linear(x, weight, bias=None):
        y = whole_linear(x, weight)
        return y if bias is None else y + bias
    def attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **more):
        if attn_mask is not None or dropout_p or is_causal or more:
            return whole_attention(
                q, k, v, attn_mask, dropout_p, is_causal, scale=scale, **more
            )
        scale = scale or 1 / math.sqrt(q.shape[-1])
        return ((q * scale) @ k.transpose(-2, -1)).softmax(-1) @ v
    whole_conv3d = functional.conv3d
    def conv3d(x, weight, bias=None, stride=1, padding=0, dilation=1, groups=1):
        deep = weight.shape[2]  # micro-SAM uses it on one plane: only the middle counts
        steps = stride, padding, dilation
        if x.shape[-3] != 1 or x.ndim != 5 or not all(isinstance(s, tuple) for s in steps) \
                or deep % 2 == 0 or stride[0] != 1 or padding[0] != dilation[0] * (deep // 2):
            return whole_conv3d(x, weight, bias, stride, padding, dilation, groups)
        y = functional.conv2d(
            x[:, :, 0], weight[:, :, deep // 2], bias, *(s[1:] for s in steps), groups
        )
        return y[:, :, None]
    functional.conv3d = conv3d
    functional.linear = linear
    functional.scaled_dot_product_attention = attention
"""

MICROSAM_LOAD = (
    TORCH
    + """
import os
import shutil
from collections import OrderedDict
import numpy as np
from micro_sam.util import get_device
from micro_sam.v2.util import (
    get_sam2_model, get_sam2_image_predictor, precompute_image_embeddings,
    set_precomputed,
)
from micro_sam.v2.automatic_segmentation import automatic_instance_segmentation
from micro_sam.v2.instance_segmentation import (
    find_decoder_checkpoint, get_decoder, get_instance_segmentation_generator,
)
from micro_sam.v2.prompt_based_segmentation import promptable_segmentation_2d

device = str(get_device()) if gpu else "cpu"
loaded = OrderedDict()  # model -> [predictor, what finds all objects]
embeddings = OrderedDict()  # key of a tile -> (model type, predictor, embedding)

def load(model):  # its name, or the file of a model somebody trained
    if model in loaded:
        loaded.move_to_end(model)
        return loaded[model]
    own = model if os.path.isfile(model) else None
    if own:  # it may come from anybody, and micro-SAM would run code in it: refuse that
        for path in (own, find_decoder_checkpoint(own)):  # it reads that file too
            if path:
                torch.load(path, map_location="cpu", weights_only=True)
    sam = get_sam2_model(
        **({"checkpoint_path": own} if own else {"model_type": model}), device=device
    )
    loaded[model] = [get_sam2_image_predictor(sam), None]
    while len(loaded) > 2:
        old, _ = loaded.popitem(last=False)
        for key in [k for k, kept in embeddings.items() if kept[0] == old]:
            del embeddings[key]
    return loaded[model]

def predictor_for(model):
    return load(model)[0]

def find_all(model, pixels, method, foreground_threshold, min_size):
    entry = load(model)
    sam = entry[0].model
    if entry[1] is None:
        decoder = get_decoder(
            sam.model_type, checkpoint=model if os.path.isfile(model) else None,
            device=device, encoder=sam.image_encoder,
        )
        entry[1] = decoder, {}
    decoder, generators = entry[1]
    kind = "apg" if method == "apg" else "ais"  # micro-SAM's names
    if kind not in generators:
        generators[kind] = get_instance_segmentation_generator(
            model=sam, decoder=decoder, is_tiled=False, segmentation_mode=kind,
            device=device,
        )
    chosen = {"mode": method} if kind == "ais" else {}
    if foreground_threshold:  # 0: the model's own
        chosen["foreground_threshold"] = foreground_threshold
    if min_size:
        chosen["min_size"] = int(min_size)
    return automatic_instance_segmentation(
        entry[0], generators[kind], pixels, ndim=2, verbose=False, device=device,
        **chosen,
    )

def embed(key, pixels, path, model_type, keep):
    if key in embeddings:
        if embeddings[key][0] == model_type:
            embeddings.move_to_end(key)
            return
        del embeddings[key]
    predictor = predictor_for(model_type)
    def compute():
        return precompute_image_embeddings(
            predictor, pixels, save_path=path, ndim=2,
            tile_shape=None, halo=None, verbose=False,
        )
    try:
        result = compute()
    except Exception:  # half written, when the process was ended during it
        if not os.path.exists(path):
            raise
        shutil.rmtree(path)
        result = compute()
    embeddings[key] = (model_type, predictor, result)
    while len(embeddings) > keep:
        embeddings.popitem(last=False)

def outline(key, points, labels, box, around, out):
    if key not in embeddings:
        raise KeyError(f"No embedding for {key}")
    embeddings.move_to_end(key)
    _, predictor, result = embeddings[key]
    kwargs = {}
    if len(points):
        kwargs["points"] = np.asarray(points, dtype=float).reshape(-1, 2)
        kwargs["labels"] = np.asarray(labels, dtype=int)
    if box is not None:
        kwargs["boxes"] = np.asarray([box], dtype=float)
    if around is not None:  # what was drawn around the object, filled
        kwargs["masks"] = [around > 0]
    set_precomputed(predictor, result)
    mask = promptable_segmentation_2d(predictor, **kwargs)
    out[:] = 0 if mask is None else (np.asarray(mask).squeeze() > 0)

task.export(embed=embed, outline=outline, find_all=find_all)
task.outputs["device"] = device
"""
)

MICROSAM_EMBED = """
embed(key, image.ndarray().copy(), path, model_type, keep)
"""

MICROSAM_OUTLINE = """
outline(
    key, points, labels, box, None if around is None else around.ndarray(),
    out.ndarray(),
)
"""

LOAD = {
    "cellpose4": TORCH
    + """
import time
from cellpose import core, models
device = core.assign_device(gpu=gpu)[0]
cache = {}
def seconds(dtype):
    x, w = torch.ones(512, 1024, dtype=dtype), torch.ones(1024, 1024, dtype=dtype)
    times = []
    for _ in range(4):
        started = time.perf_counter()
        torch.nn.functional.linear(x, w)
        times.append(time.perf_counter() - started)
    return min(times)
# 16 bits, Cellpose's default, gives the same outlines. It is up to 5 times faster on
# processors made for it and 10 to 20 times slower on all others.
half = device.type != "mps" and (
    device.type != "cpu" or seconds(torch.bfloat16) < seconds(torch.float32)
)
def get(variant, own_model):
    key = own_model or variant
    if key not in cache:
        cache[key] = models.CellposeModel(
            gpu=gpu, pretrained_model=key, use_bfloat16=half
        )
    return cache[key]
task.export(get=get)
task.outputs["device"] = str(device)
""",
    "cellpose3": TORCH
    + """
from cellpose import core, models
device = core.assign_device(gpu=gpu)[0]
cache = {}
def get(variant, own_model):
    key = own_model or variant
    if key not in cache:
        chosen = {"pretrained_model": own_model} if own_model else {"model_type": variant}
        cache[key] = models.CellposeModel(gpu=gpu, **chosen)
    return cache[key]
task.export(get=get)
task.outputs["device"] = str(device)
""",
    "stardist": """
import os
import tensorflow as tf
from csbdeep.utils import normalize
from stardist.models import StarDist2D
if not gpu:
    tf.config.set_visible_devices([], "GPU")
cache = {}
def get(variant, own_model):
    key = own_model or variant
    if key not in cache:
        if own_model:  # the folder that holds config.json and the weights
            name, basedir = os.path.basename(own_model), os.path.dirname(own_model)
            cache[key] = StarDist2D(None, name=name, basedir=basedir)
        else:
            cache[key] = StarDist2D.from_pretrained(variant)
    return cache[key]
task.export(get=get, normalize=normalize)
task.outputs["device"] = "cuda" if tf.config.get_visible_devices("GPU") else "cpu"
""",
}

RUN = {
    "microsam": """
masks = find_all(
    own_model or variant, image.ndarray().copy(), method, foreground_threshold, min_size
)
labels.ndarray()[:] = masks
task.outputs["n"] = int(masks.max())
""",
    "cellpose4": """
masks = get(variant, own_model).eval(
    image.ndarray(), diameter=diameter or None,
    flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
)[0]
labels.ndarray()[:] = masks
task.outputs["n"] = int(masks.max())
""",
    "cellpose3": """
masks = get(variant, own_model).eval(
    image.ndarray(), channels=[0, 0], diameter=diameter or None,
    flow_threshold=flow_threshold, cellprob_threshold=cellprob_threshold,
)[0]
labels.ndarray()[:] = masks
task.outputs["n"] = int(masks.max())
""",
    "stardist": """
masks, _ = get(variant, own_model).predict_instances(
    normalize(image.ndarray(), pmin, pmax),
    prob_thresh=prob_thresh or None, nms_thresh=nms_thresh or None,
)
labels.ndarray()[:] = masks
task.outputs["n"] = int(masks.max())
""",
}


# What a loaded model is: its package's version, its weights file and its number type.
IDENTIFY = {
    "microsam": """
import torch
from importlib.metadata import version
from micro_sam.v2.util import _get_registry_checkpoint, autocast_dtype
task.outputs["version"] = version("micro_sam")
task.outputs["weights"] = own_model or str(_get_registry_checkpoint(variant))
task.outputs["dtype"] = str(autocast_dtype(device) or torch.float32)
""",
    "cellpose4": """
from importlib.metadata import version
model = get(variant, own_model)
task.outputs["version"] = version("cellpose")
task.outputs["weights"] = str(model.pretrained_model)
task.outputs["dtype"] = str(model.net.dtype)
""",
    "cellpose3": """
from importlib.metadata import version
task.outputs["version"] = version("cellpose")
task.outputs["weights"] = str(get(variant, own_model).pretrained_model)
task.outputs["dtype"] = "float32"  # the only one it has
""",
    "stardist": """
from importlib.metadata import version
model = get(variant, own_model)
files = [*model.logdir.glob("*.h5"), *model.logdir.glob("*.hdf5")]
task.outputs["version"] = version("stardist")
# The file StarDist itself takes: the newest one, of the best epoch if there is one.
task.outputs["weights"] = str(
    max(files, key=lambda f: ("best" in f.name, f.stat().st_mtime))
)
task.outputs["dtype"] = str(model.keras_model.compute_dtype)
""",
}


@dataclass(frozen=True, slots=True)
class Scripts:
    """The worker scripts of one model family: ``load`` once, then the calls.

    ``imports`` are the modules that need NumPy, itself included. They are loaded before
    the process listens for calls: on Windows importing NumPy while it does waits forever
    (numpy issue 24290).
    """

    load: str
    calls: Mapping[str, str]
    imports: str = "numpy"


SCRIPTS: dict[str, Scripts] = {
    "microsam": Scripts(
        MICROSAM_LOAD,
        {
            "embed": MICROSAM_EMBED,
            "outline": MICROSAM_OUTLINE,
            "run": RUN["microsam"],
        },
        "numpy, micro_sam.v2.util, micro_sam.v2.automatic_segmentation, "
        "micro_sam.v2.prompt_based_segmentation",
    ),
    **{
        model: Scripts(LOAD[model], {"run": RUN[model]}, f"numpy, {package}.models")
        for model, package in {
            "cellpose4": "cellpose",
            "cellpose3": "cellpose",
            "stardist": "stardist",
        }.items()
    },
}


# --- the app side ---------------------------------------------------------------


class ModelError(OmeroAnnotateAIError):
    """A model could not answer. The message is for the user; ``details`` holds the
    worker's error for the log (*Copy details*)."""

    def __init__(self, message: str, details: str = "") -> None:
        super().__init__(message)
        self.details = details


@dataclass(frozen=True, slots=True)
class Prompt:
    """What the user pointed at: points ``(y, x, belongs to the object)`` and/or a
    box ``(y0, x0, y1, x1)``, in image pixels. ``around``: the corners ``(y, x)`` of
    what was drawn around the object, in its ``box``."""

    points: tuple[tuple[float, float, bool], ...] = ()
    box: tuple[float, float, float, float] | None = None
    around: tuple[tuple[float, float], ...] = ()

    @classmethod
    def drawn_around(cls, corners: Sequence[Sequence[float]]) -> Prompt:
        """An outline drawn roughly around an object."""
        ys, xs = zip(*corners, strict=True)
        return cls(
            box=(min(ys), min(xs), max(ys), max(xs)),
            around=tuple((float(y), float(x)) for y, x in corners),
        )

    def tile(self, shape: tiles.Shape) -> tiles.Tile:
        """The part of the image that answers this: where the box or first point is."""
        if self.box is not None:
            return tiles.tile_for_box(shape, self.box)
        return tiles.tile_at(shape, *self.points[0][:2])


def _tile_path(folder: Path, tile: int) -> str:
    """Where what micro-SAM read of a tile is saved. Its process knows the tile by this
    too: another training set can have the same image, with another channel or part."""
    return str(folder / f"{tile}.zarr")


_SHARED_DTYPES = {"int8", "uint8", "int16", "uint16", "int32", "uint32", "float32"}


def worker_env(model: str) -> dict[str, str | None]:
    """Environment changes for a model process: no library folders of the app's
    environment (a worker would load the app's libraries instead of its own), no
    plotting backend it does not have, its weights where the installer put them, and
    TensorFlow not taking all memory of a GPU it shares with the other models.

    A Cellpose model file may come from anybody in the OMERO group, and a pickle can run
    code: PyTorch is told to read weights only, whatever its version or the user's
    environment says (Cellpose 4.2 leaves it to that default when it looks up which
    network a file holds).

    A model that computes wrongly on this computer's GPU does not see it, so that a
    training stays away from it too.
    """
    changes: dict[str, str | None] = {
        "MPLBACKEND": "Agg",
        "TF_FORCE_GPU_ALLOW_GROWTH": "true",
        **envs.weights(model),
    }
    if envs.processor_only(model):
        changes["CUDA_VISIBLE_DEVICES"] = "-1"
    if model.startswith("cellpose"):
        changes["TORCH_FORCE_WEIGHTS_ONLY_LOAD"] = "1"
        changes["TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"] = None
    paths = os.environ.get("LD_LIBRARY_PATH")
    if paths is not None:
        host = os.path.realpath(sys.prefix)
        keep = [
            p
            for p in paths.split(os.pathsep)
            if p and os.path.commonpath([host, os.path.realpath(p)]) != host
        ]
        changes["LD_LIBRARY_PATH"] = os.pathsep.join(keep) or None
    return changes


def _last_line(error: str) -> str:
    lines = [line.strip() for line in error.strip().splitlines() if line.strip()]
    return lines[-1] if lines else "unknown error"


class _WorkerError(Exception):
    """A call did not succeed; its text is for the log."""


class _Crashed(_WorkerError):
    """The process ended during the call."""


class _Lost(_WorkerError):
    """The process was gone before it got the call, so the call may be repeated."""


class _Failed(_WorkerError):
    """The call raised an error, in the worker or on the way to it."""


class _Service:
    """One running model process."""

    def __init__(self, model: str, prefix: Path, scripts: Scripts) -> None:
        import appose

        self.model = model
        self.scripts = scripts
        bins = [str(prefix / "bin"), str(prefix / "Scripts"), str(prefix)]
        env = appose.custom().bin_paths(*bins).base(str(prefix)).build()
        service = env.python().init(f"import {scripts.imports}")
        self.service = service.env(**worker_env(model)).start()
        self.loaded = False
        self.device = ""
        self.identities: dict[tuple[str, str], dict[str, str]] = {}

    def run(self, script: str, inputs: Mapping[str, Any]) -> dict[str, Any]:
        from appose.service import TaskStatus

        task = self.service.task(script, dict(inputs))
        try:
            task.start()
        except OSError as error:  # a broken pipe
            raise _Lost(repr(error)) from error
        except Exception as error:  # e.g. an input that cannot be sent
            raise _Failed(repr(error)) from error
        # Not task.wait_for(): it waits forever when the process died just before the
        # call, as Appose only fails the calls it knew of at that moment.
        asked, gone = time.monotonic(), False
        with task.cv:
            while not task.status.is_finished():
                if gone:
                    raise _Lost("The process had ended before it got the call")
                gone = not self.alive()
                # Without memory for a thread Appose's process stops listening, for
                # ever, and does not end. (The first call waits for the libraries.)
                deaf = self.loaded and task.status == TaskStatus.QUEUED
                if deaf and time.monotonic() - asked > DEAF_SECONDS:
                    raise _Lost("The process did not begin with the call")
                task.cv.wait(0.5)
        if task.status == TaskStatus.COMPLETE:
            return dict(task.outputs)
        kind = _Crashed if task.status == TaskStatus.CRASHED else _Failed
        raise kind(task.error or f"The call ended as {task.status.value}")

    def alive(self) -> bool:
        return self.service.is_alive()

    def close(self) -> None:
        try:
            if self.service.is_alive():
                self.service.close()
                self.service.kill()
        except Exception:  # noqa: BLE001 - closing a dead process
            logger.debug("Closing the %s process", self.model, exc_info=True)


class ModelWorkers:
    """The model processes of one app window, each started on first use.

    A process that dies during a call (crash, out of memory) is started again by the
    next call, one that died in between by the call that finds it gone; micro-SAM then
    loads what it had read from the set's folder.

    micro-SAM reads an image in :mod:`~omero_annotate_ai.app.tiles`, one per call.
    """

    def __init__(
        self,
        prefix: Callable[[str], Path | None] = envs.prefix,
        scripts: Mapping[str, Scripts] | None = None,
    ) -> None:
        self._prefix = prefix
        self._scripts = dict(SCRIPTS if scripts is None else scripts)
        self._services: dict[str, _Service] = {}
        self._lock = threading.Lock()  # over _services and _closed
        self._closed = False
        self.starting = ""
        """The model that is being started right now, which can take a while."""
        # key -> (pixels, path, model_type): what micro-SAM embedded, to redo it
        # after a restart (it then loads from `path`).
        self._embedded: OrderedDict[str, tuple[np.ndarray, Path, str]] = OrderedDict()

    def available(self, model: str) -> bool:
        return model in self._scripts and self._prefix(model) is not None

    def device(self, model: str) -> str:
        """Where a model that has started runs: ``cuda...`` (NVIDIA or AMD), ``mps``
        (Apple) or ``cpu``; empty when it has not started."""
        service = self._services.get(model)
        return service.device if service is not None else ""

    def made_with(self, model: str, params: Mapping[str, Any]) -> str:
        """:func:`describe`, and exactly which model it was: ``version`` of its package,
        ``weights`` (the first 8 digits of the file's SHA-256), ``device`` and ``dtype``.

        For after the model outlined something; micro-SAM's model is the ``variant``.
        What cannot be found out is left out: the outlines are there."""
        service = self._services.get(model)
        if service is None or not service.loaded:
            return describe(model, params)
        chosen = str(params.get("variant") or ""), str(params.get("own_model") or "")
        if chosen not in service.identities:
            known = {"device": service.device.partition(":")[0]}
            try:
                inputs = dict(zip(("variant", "own_model"), chosen, strict=True))
                told = service.run(
                    IDENTIFY[model], {**inputs, "device": service.device}
                )
                known = {
                    "version": str(told["version"]),
                    "weights": file_sha256(Path(told["weights"]))[:8],
                    **known,
                    "dtype": str(told["dtype"]).removeprefix("torch."),
                }
            except (_WorkerError, KeyError, OSError):
                logger.warning("Could not tell which %s this is", model, exc_info=True)
            service.identities[chosen] = known
        return describe(model, {**params, **service.identities[chosen]})

    # --- micro-SAM ----------------------------------------------------------------

    def embed(
        self,
        key: str,
        pixels: np.ndarray,
        path: Path,
        model: str = DEFAULT_SAM,
        tile: int = 0,
    ) -> None:
        """Have micro-SAM read one tile of 2D image ``key`` for clicks: compute its
        embedding, or load it from the folder ``path``. ``model`` is a name of micro-SAM's
        or the file of an own model. A key stands for one image; its
        folder is another one in another session, and that of an ended one is gone."""
        if pixels.ndim != 2:
            raise ModelError(f"micro-SAM needs one plane here, not {pixels.ndim}D data")
        if key not in self._embedded or self._embedded[key][1:] != (path, model):
            self._embedded[key] = (np.array(pixels), path, model)
        self._embedded.move_to_end(key)
        while (
            len(self._embedded) > 1
            and sum(kept.nbytes for kept, _, _ in self._embedded.values()) > KEEP_BYTES
        ):
            self._embedded.popitem(last=False)
        self._embed(key, tile)

    def _embed(self, key: str, tile: int) -> None:
        import appose

        pixels, path, model_type = self._embedded[key]
        path.mkdir(parents=True, exist_ok=True)
        saved = _tile_path(path, tile)
        crop = _shareable(pixels[tiles.tiles(pixels.shape)[tile].crop])
        with appose.NDArray(crop.dtype.name, list(crop.shape)) as image:
            image.ndarray()[:] = crop
            self._call(
                "microsam",
                "embed",
                {
                    "key": saved,
                    "image": image,
                    "path": saved,
                    "model_type": model_type,
                    "keep": KEEP_TILES,
                },
                doing="prepare this image",
            )

    def outline(self, key: str, prompt: Prompt) -> np.ndarray:
        """The outline micro-SAM draws for ``prompt`` on an embedded image, as a
        boolean ``(y, x)`` mask. A tile that is not read yet is read first."""
        import appose

        if key not in self._embedded:
            raise ModelError(
                "This image is not prepared for clicking yet. Wait for it, or "
                "open the image again."
            )
        self._embedded.move_to_end(key)
        pixels, path, _ = self._embedded[key]
        shape = pixels.shape
        tile = prompt.tile(shape)
        rows, columns = tile.crop
        box = None
        if prompt.box is not None:
            y0, x0, y1, x1 = prompt.box
            box = [
                max(y0, rows.start) - rows.start,
                max(x0, columns.start) - columns.start,
                min(y1, rows.stop) - rows.start,
                min(x1, columns.stop) - columns.start,
            ]
        points = [
            (y - rows.start, x - columns.start, int(inside))
            for y, x, inside in prompt.points
            if rows.start <= y < rows.stop and columns.start <= x < columns.stop
        ]
        size = [rows.stop - rows.start, columns.stop - columns.start]
        with ExitStack() as stack:
            out = stack.enter_context(appose.NDArray("uint8", size))
            around = None
            if prompt.around:
                around = stack.enter_context(appose.NDArray("uint8", size))
                ys, xs = np.array(prompt.around).T
                filled = polygon(ys - rows.start, xs - columns.start, size)
                around.ndarray()[:] = 0
                around.ndarray()[filled] = 1
            inputs = {
                "key": _tile_path(path, tile.number),
                "points": [[y, x] for y, x, _ in points],
                "labels": [inside for _, _, inside in points],
                "box": box,
                "around": around,
                "out": out,
            }
            try:
                self._call("microsam", "outline", inputs, doing="outline")
            except ModelError as error:
                if "No embedding for" not in error.details:
                    raise
                self._embed(key, tile.number)  # new, evicted or lost: maybe on disk
                self._call("microsam", "outline", inputs, doing="outline")
            mask = np.zeros(shape, bool)
            mask[tile.crop] = out.ndarray()
            return mask

    # --- proposals ----------------------------------------------------------------

    def propose(
        self, model: str, pixels: np.ndarray, params: Mapping[str, Any]
    ) -> np.ndarray:
        """Let a model label all objects in a 2D image; uint32 labels."""
        import appose

        if pixels.ndim != 2:
            raise ModelError(f"{envs.NAMES.get(model, model)} needs one plane here")
        values = {**defaults(model), **params} if model in PARAMS else dict(params)
        own = str(values.get("own_model") or "")
        if values.get("method") == "dense" and str(values["variant"]) in SAM_EM:
            raise ModelError(NO_DENSE)
        if own and not Path(own).exists():  # Cellpose would use its own model instead
            raise ModelError(
                f"The model {Path(own).name} is no longer on this computer. Choose "
                "it again.",
                own,
            )
        with (
            appose.NDArray("float32", list(pixels.shape)) as image,
            appose.NDArray("uint32", list(pixels.shape)) as labels,
        ):
            image.ndarray()[:] = pixels
            self._call(
                model,
                "run",
                {"image": image, "labels": labels, **values},
                doing="find objects",
            )
            return labels.ndarray().copy()

    # --- processes ----------------------------------------------------------------

    def close(self) -> None:
        """Stop every model process, for good: no call starts one again."""
        self._closed = True
        self.release()

    def release(self) -> None:
        """End the model processes, for their memory; the next call starts one again."""
        with self._lock:
            services = list(self._services.values())
            self._services.clear()
        for service in services:
            service.close()

    def stop(self, model: str) -> None:
        """End the process of ``model``, also in the middle of a call, which then fails;
        the next call starts it again."""
        with self._lock:
            service = self._services.pop(model, None)
        if service is not None:
            service.close()

    def _service(self, model: str) -> _Service:
        name = envs.NAMES.get(model, model)
        service = self._services.get(model)
        if service is not None and not service.alive():
            self.stop(model)
            service = None
        if service is not None and service.loaded:
            return service
        self.starting = model
        try:
            return self._start(model, name, service)
        finally:
            self.starting = ""

    def _start(self, model: str, name: str, service: _Service | None) -> _Service:
        if service is None:
            prefix = self._prefix(model)
            if prefix is None or model not in self._scripts:
                raise ModelError(
                    f"{name} is not installed on this computer. Add it under "
                    "Models on the start page."
                )
            with self._lock:  # or close() could miss a process being started
                if self._closed:
                    raise ModelError(f"{name} was closed with the window.")
                try:
                    service = _Service(model, prefix, self._scripts[model])
                except Exception as error:  # noqa: BLE001 - shown to the user, logged
                    raise ModelError(
                        f"{name} could not be started. Add it again under Models.",
                        repr(error),
                    ) from error
                self._services[model] = service
        try:
            outputs = service.run(
                service.scripts.load, {"gpu": not envs.processor_only(model)}
            )
        except _WorkerError as error:
            self.stop(model)
            if isinstance(error, _Crashed | _Lost):  # Appose's text is then "<none>"
                why = "it stopped, perhaps because the computer ran out of memory."
            else:
                why = _last_line(str(error))
            raise ModelError(
                f"{name} could not be loaded: {why}",
                str(error),
            ) from None
        service.device = str(outputs.get("device", ""))
        service.loaded = True
        return service

    def _call(
        self,
        model: str,
        call: str,
        inputs: Mapping[str, Any],
        *,
        doing: str,
    ) -> dict[str, Any]:
        name = envs.NAMES.get(model, model)
        service = self._service(model)
        try:
            try:
                return service.run(service.scripts.calls[call], inputs)
            except _Lost:
                logger.info("The %s process was gone; starting it again", model)
                self.stop(model)
                service = self._service(model)
                return service.run(service.scripts.calls[call], inputs)
        except (_Crashed, _Lost) as error:
            self.stop(model)
            raise ModelError(
                f"{name} stopped while trying to {doing}, perhaps because the "
                "computer ran out of memory. Your labels are kept; try again to "
                "start it again.",
                str(error),
            ) from None
        except _Failed as error:
            if not service.alive():
                self.stop(model)
            raise ModelError(
                f"{name} could not {doing}: {_last_line(str(error))}", str(error)
            ) from None


def _shareable(pixels: np.ndarray) -> np.ndarray:
    """``pixels`` in a type shared memory can carry (others become float32)."""
    if pixels.dtype.name in _SHARED_DTYPES:
        return pixels
    return pixels.astype(np.float32)
