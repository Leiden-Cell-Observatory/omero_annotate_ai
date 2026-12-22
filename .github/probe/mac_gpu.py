# ruff: noqa
"""Where does Cellpose 4 go wrong on a Mac's GPU? Compares it with the processor."""

import gc
import platform
import sys
import time

import numpy as np
import torch
from cellpose import models

SIZE, CENTRES = 256, [(y, x) for y in (45, 128, 211) for x in (45, 128, 211)]
yy, xx = np.mgrid[:SIZE, :SIZE]
image = np.random.default_rng(0).normal(300, 30, (SIZE, SIZE))
for cy, cx in CENTRES:
    image += 2500 / (1 + np.exp((np.hypot(yy - cy, xx - cx) - 20) / 1.5))
image = image.astype(np.float32)
low, high = np.percentile(image, (1, 99))
tile = torch.tensor((image - low) / (high - low), dtype=torch.float32)[
    None, None
].repeat(1, 3, 1, 1)
print(
    platform.mac_ver()[0], torch.__version__, "mps", torch.backends.mps.is_available()
)
if torch.backends.mps.is_available():
    print("limit GB", torch.mps.recommended_max_memory() / 1e9, flush=True)


def run(device, bf16, hooks=False, math=False, autocast_off=False):
    model = models.CellposeModel(
        device=torch.device(device), pretrained_model="cpsam_v2", use_bfloat16=bf16
    )
    net, seen, handles = model.net.eval(), [], []

    def note(name):
        def hook(module, inputs, output):
            out = output[0] if isinstance(output, (tuple, list)) else output
            if torch.is_tensor(out) and out.is_floating_point():
                seen.append((name, out.detach().float().cpu().flatten()[::97].numpy()))

        return hook

    if hooks:
        for name, module in net.named_modules():
            handles.append(module.register_forward_hook(note(name)))
    x = tile.to(device).to(net.dtype if hasattr(net, "dtype") else torch.float32)
    started = time.time()
    with torch.no_grad():
        if math:
            with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
                y = net(x)[0]
        else:
            y = net(x)[0]
    y = y.float().cpu().numpy()
    seconds = time.time() - started
    for handle in handles:
        handle.remove()
    del model, net
    gc.collect()
    if device == "mps":
        torch.mps.empty_cache()
    return y, seen, seconds


truth, layers, seconds = run("cpu", False, hooks=True)
print(
    f"cpu f32: {seconds:.1f} s, cellprob>0 in {(truth[0, 2] > 0).mean():.3f}",
    flush=True,
)
y, _, seconds = run("cpu", False)
print(f"cpu f32 again: {seconds:.1f} s", flush=True)
y, _, seconds = run("cpu", True)
r = np.corrcoef(truth.ravel(), y.ravel())[0, 1]
print(f"cpu bf16: {seconds:.1f} s, r={r:.4f}", flush=True)
if not torch.backends.mps.is_available():
    sys.exit(0)
for label, options in {
    "mps f32": {"bf16": False, "hooks": True},
    "mps f32 math attention": {"bf16": False, "math": True},
    "mps bf16": {"bf16": True},
}.items():
    try:
        y, seen, seconds = run("mps", **options)
    except Exception as error:  # noqa: BLE001
        print(label, "FAILED", repr(error)[:500], flush=True)
        continue
    r = np.corrcoef(truth.ravel(), np.nan_to_num(y).ravel())[0, 1]
    print(
        f"{label}: {seconds:.1f} s, r={r:.4f}, nan={np.isnan(y).mean():.3f}, "
        f"cellprob>0 in {(y[0, 2] > 0).mean():.3f}",
        flush=True,
    )
    wrong = 0
    for (name, a), (_, b) in zip(layers, seen):
        error = (
            np.abs(a - b).mean() / (np.abs(a).mean() + 1e-9)
            if a.shape == b.shape
            else 9
        )
        if not error < 0.05:
            print(f"   {name or 'whole'}: off by {error:.3f}")
            wrong += 1
            if wrong == 8:
                break
sys.exit(0)
