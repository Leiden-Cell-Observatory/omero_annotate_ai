# ruff: noqa
"""micro-SAM on a Mac's GPU: which way of computing attention works and is right."""

import math
import platform
import time

import numpy as np
import torch
import torch.nn.functional as F
from micro_sam.v2.prompt_based_segmentation import promptable_segmentation_2d
from micro_sam.v2.util import (
    autocast_dtype,
    get_sam2_image_predictor,
    get_sam2_model,
    precompute_image_embeddings,
    set_precomputed,
)

print(
    "system", platform.platform(), torch.__version__, "autocast", autocast_dtype("mps")
)
yy, xx = np.mgrid[:512, :512]
image = np.random.default_rng(0).normal(300, 30, (512, 512))
centres = [(y, x) for y in (80, 250, 420) for x in (80, 250, 420)]
for cy, cx in centres:
    image += 2000 / (1 + np.exp((np.hypot(yy - cy, xx - cx) - 35) / 2))
image = image.astype(np.float32)
linear, attention = F.linear, F.scaled_dot_product_attention


def two_steps(x, weight, bias=None):
    y = linear(x, weight)
    return y if bias is None else y + bias


def plain(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, **_):
    assert attn_mask is None and not dropout_p and not is_causal
    scale = scale or 1 / math.sqrt(q.shape[-1])
    return ((q * scale) @ k.transpose(-2, -1)).softmax(-1) @ v


def math_backend(*args, **kwargs):
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
        return attention(*args, **kwargs)


def run(device):
    p = get_sam2_image_predictor(
        get_sam2_model(model_type="hvit_t_cells", device=device)
    )
    times = []
    for _ in range(3):
        t = time.time()
        e = precompute_image_embeddings(
            p, image, ndim=2, tile_shape=None, halo=None, verbose=False
        )
        times.append(time.time() - t)
    set_precomputed(p, e)
    masks, clicks = [], []
    for c in centres:
        t = time.time()
        m = promptable_segmentation_2d(
            p, points=np.array([c], float), labels=np.array([1])
        )
        clicks.append(time.time() - t)
        masks.append(np.asarray(m).squeeze() > 0)
    return masks, times[-1], float(np.median(clicks))


def iou(a, b):
    return [
        round(float((x & y).sum() / max((x | y).sum(), 1)), 3) for x, y in zip(a, b)
    ]


truth, t, c = run("cpu")
discs = [np.hypot(yy - y, xx - x) <= 35 for y, x in centres]
print(
    f"way cpu: embed {t:.2f} s, click {c:.3f} s, IoU with the discs {min(iou(truth, discs))}",
    flush=True,
)
for name, lin, att in [
    ("mps as it is", linear, attention),
    ("mps linear in two steps", two_steps, attention),
    ("mps two steps, math backend", two_steps, math_backend),
    ("mps two steps, plain attention", two_steps, plain),
    ("mps plain attention only", linear, plain),
]:
    F.linear, F.scaled_dot_product_attention = lin, att
    try:
        masks, t, c = run("mps")
        print(
            f"way {name}: embed {t:.2f} s, click {c:.3f} s, IoU with the processor's {iou(truth, masks)}",
            flush=True,
        )
    except Exception as error:
        print(f"way {name}: failed {error!r}"[:220], flush=True)
