# ruff: noqa
"""Cellpose 4: which way of writing a linear layer is right on a Mac's GPU, and which
number type is fastest on which processor?"""

import platform
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from cellpose import models

yy, xx = np.mgrid[:256, :256]
image = np.random.default_rng(0).normal(300, 30, (256, 256))
for cy in (45, 128, 211):
    for cx in (45, 128, 211):
        image += 2500 / (1 + np.exp((np.hypot(yy - cy, xx - cx) - 20) / 1.5))
low, high = np.percentile(image, (1, 99))
tile = torch.tensor((image - low) / (high - low), dtype=torch.float32)
tile = tile[None, None].repeat(1, 3, 1, 1)


def net_on(device, bf16):
    return models.CellposeModel(
        device=torch.device(device), pretrained_model="cpsam_v2", use_bfloat16=bf16
    ).net.eval()


def off(a, b):
    a, b = a.detach().float().cpu(), b.detach().float().cpu()
    return f"{float((a - b).abs().mean() / a.abs().mean()):.5f}"


torch.set_grad_enabled(False)
print(
    "system",
    platform.platform(),
    torch.__version__,
    torch.backends.cpu.get_cpu_capability(),
)
for bf16 in (False, True):
    net = net_on("cpu", bf16)
    x = tile.to(torch.bfloat16 if bf16 else torch.float32)
    net(x)
    started = time.time()
    y = net(x)[0].float()
    print(f"cpu {'bf16' if bf16 else 'f32'}: {time.time() - started:.1f} s", flush=True)
    if not bf16:
        truth, cpu = y, net
if not torch.backends.mps.is_available():
    sys.exit(0)

gpu = net_on("mps", False)
print(
    "weights that differ on the GPU:",
    [
        n
        for (n, a), b in zip(cpu.named_parameters(), gpu.parameters())
        if not torch.equal(a.detach(), b.detach().cpu())
    ][:5],
    flush=True,
)

taken = {}
layer = cpu.encoder.blocks[0].attn.qkv
layer.register_forward_hook(lambda m, i, o: taken.update(x=i[0].clone(), y=o.clone()))
cpu(tile)
x, y, w, b = taken["x"], taken["y"], layer.weight, layer.bias
X, W, B = x.contiguous().to("mps"), w.contiguous().to("mps"), b.to("mps")
print(
    "layer",
    tuple(x.shape),
    "->",
    tuple(y.shape),
    "weight",
    tuple(w.shape),
    "contiguous",
    x.is_contiguous(),
    w.is_contiguous(),
    "max",
    float(x.abs().max()),
)
flat, n = X.reshape(-1, X.shape[-1]), y.shape
ways = {
    "linear": lambda: F.linear(X, W, B),
    "the net's own weights": lambda: gpu.encoder.blocks[0].attn.qkv(X),
    "without bias": lambda: F.linear(X, W) + B,
    "2-D": lambda: F.linear(flat, W, B).reshape(n),
    "3-D": lambda: F.linear(flat[None], W, B).reshape(n),
    "matmul": lambda: (flat @ W.T + B).reshape(n),
    "matmul, copied transpose": lambda: (flat @ W.T.contiguous() + B).reshape(n),
    "addmm": lambda: torch.addmm(B, flat, W.T.contiguous()).reshape(n),
    "transposed": lambda: ((W @ flat.T.contiguous()).T + B).reshape(n),
    "rows of 128": lambda: torch.cat(
        [F.linear(p, W, B) for p in flat.split(128)]
    ).reshape(n),
    "outputs of 1024": lambda: (
        torch.cat([F.linear(flat, p) for p in W.split(1024)], -1).add(B).reshape(n)
    ),
    "outputs of 256": lambda: (
        torch.cat([F.linear(flat, p) for p in W.split(256)], -1).add(B).reshape(n)
    ),
    "einsum": lambda: (torch.einsum("nd,od->no", flat, W) + B).reshape(n),
    "conv1d": lambda: F.conv1d(flat.T[None], W[..., None], B)[0].T.reshape(n),
    "random numbers": None,
}
for name, way in ways.items():
    try:
        if way is None:
            r, s = torch.randn(1024, 1024), torch.randn(3072, 1024)
            print(
                f"way {name}: off by",
                off(F.linear(r, s), F.linear(r.to("mps"), s.to("mps"))),
            )
        else:
            print(f"way {name}: off by", off(y, way()), flush=True)
    except Exception as error:
        print(f"way {name}: failed {error!r}"[:200])

own = F.linear


def conv(x, weight, bias=None):
    f = x.reshape(-1, x.shape[-1])
    return F.conv1d(f.T[None], weight[..., None], bias)[0].T.reshape(*x.shape[:-1], -1)


def rows(x, weight, bias=None):
    f = x.reshape(-1, x.shape[-1])
    return torch.cat([own(p, weight, bias) for p in f.split(128)]).reshape(
        *x.shape[:-1], -1
    )


for name, way in {"as it is": own, "conv1d": conv, "rows of 128": rows}.items():
    for module in gpu.modules():
        if isinstance(module, torch.nn.Linear):
            module.forward = lambda x, m=module: way(x, m.weight, m.bias)
    gpu(tile.to("mps"))
    started = time.time()
    out = gpu(tile.to("mps"))[0].float().cpu()
    print(
        f"whole net, {name}: {time.time() - started:.1f} s, off by",
        off(truth, out),
        flush=True,
    )
