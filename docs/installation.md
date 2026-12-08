# Installation

OMERO Annotate AI is a Python package. It needs Python 3.11 or newer and works on Linux,
macOS and Windows. micro-SAM and napari are installed alongside it.

!!! tip "Never installed Python software before?"
    Use **pixi**. It creates a self-contained folder with Python and every dependency, and
    does not touch the rest of your system. Install it once by following the
    [pixi instructions](https://pixi.sh/latest/#installation).

!!! note "Development version: install the schema first"
    The development version depends on the
    [Bioimage Annotation Schema](https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema)
    package, which is not on PyPI yet. Until it is, install it first:
    `pip install "git+https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema"`
    (with pixi: `pixi add --pypi "bioimage-annotation-schema @ git+https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema"`).

## Install with pixi (recommended)

Open a terminal and run:

```bash
pixi init my-annotation-project
cd my-annotation-project
pixi add python=3.12 micro_sam jupyterlab
pixi add --pypi "omero-annotate-ai[notebooks]"
```

This creates the folder `my-annotation-project` with everything inside it. To start
Jupyter in that environment:

```bash
pixi run jupyter lab
```

The `notebooks` extra adds the Jupyter widgets and [marimo](https://marimo.io). Start a marimo notebook with `pixi run marimo edit <notebook>.py`.

## Install with conda and pip

If you already use conda (or mamba):

```bash
conda create -n omero-annotate-ai -c conda-forge python=3.12 micro_sam jupyterlab
conda activate omero-annotate-ai
pip install "omero-annotate-ai[notebooks]"
```

The OMERO libraries (`omero-py`, `zeroc-ice`) are pulled in automatically.

## Install with pip only

micro-SAM is also [on PyPI](https://pypi.org/project/micro-sam/); the `microsam` extra installs it
together with napari:

```bash
python -m venv omero-annotate-ai
source omero-annotate-ai/bin/activate      # Windows: omero-annotate-ai\Scripts\activate
pip install "omero-annotate-ai[microsam,notebooks]" jupyterlab
```

With plain pip, `zeroc-ice` (needed by `omero-py`) may have no ready-made build for your
platform; see [Troubleshooting](troubleshooting.md#installation). pixi and conda avoid
this. For a CUDA GPU, install the matching PyTorch build first, following the
[PyTorch instructions](https://pytorch.org/get-started/locally/).

## Check the installation

In a notebook cell or Python prompt:

```python
from importlib.metadata import version

print(version("omero-annotate-ai"))
```

If this prints a version number, you are ready. Continue with
[Try it on public data](tutorials/public-data-idr.md) or the
[micro-SAM tutorial](tutorials/microsam-annotation-pipeline.md).

## Optional extras

| You want to | Install |
|---|---|
| Export annotations to the BioImage Archive | `pip install "git+https://github.com/BioImage-Archive/bia-mifa-models.git@v1.1.5"` |
| Record ISCC content codes (how much an image or mask changed) | `pip install "omero-annotate-ai[provenance]"` (included in the pixi environments) |
| Train micro-SAM models | nothing extra; a CUDA GPU is strongly recommended |
| Train with BiaPy or DL4MicEverywhere | install those tools separately; this package only prepares the data |

## GPU or CPU?

micro-SAM runs on a CPU, but computing the image embeddings that make interactive
segmentation fast takes tens of seconds per image without a GPU. On a CPU, keep the
default `hvit_t_cells` model (the smallest SAM2 model) and use patches (smaller crops) for large images. Training a
model really needs a GPU.

Check whether a GPU is visible:

```python
import torch

print(torch.cuda.is_available())
```

## Working on a remote machine

napari opens a desktop window, so micro-SAM annotation needs a graphical session. On a
remote server or cloud workspace, use its remote desktop (for example VNC or the desktop
tile on SURF Research Cloud), not a plain SSH or JupyterHub tab. Preparing images for
Cellpose and preparing training data work without a display.

## Agent skill

The repository ships a skill for coding agents (Claude Code, Codex, Cursor, ...) in
[`skills/omero-annotate-ai`](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/tree/main/skills/omero-annotate-ai).
It tells the agent how to write configs, create or resume training sets and export them.
Install it with `npx skills add Leiden-Cell-Observatory/omero_annotate_ai`, or copy the
folder into the agent's skills folder (`~/.claude/skills/` for Claude Code).

## For developers

```bash
git clone https://github.com/Leiden-Cell-Observatory/omero_annotate_ai.git
cd omero_annotate_ai
pixi install
pixi run -e dev test-unit          # tests without OMERO and without napari (as CI on all OSes)
pixi run -e dev test-gui           # napari dock tests, headless (CI: Linux only)
pixi run -e docs docs-serve        # this documentation, live at http://localhost:8000
```

Before merging a change to the napari dock, run it once with real micro-SAM and real
models on a GPU machine: `scripts/check_dock_gpu.py <set folder>` (see its docstring;
it needs napari-multi-segmenter and `SEGMENTER_ENVS`). It works on a copy of the set.

`pixi install` picks the CUDA build of PyTorch when it finds an NVIDIA driver for CUDA
12.8 or newer, and the CPU build otherwise. It needs pixi 0.84 or newer
(`pixi self-update`). If you add or remove a GPU later, delete `.pixi/envs` and run
`pixi install` again.

Problems? See [Troubleshooting](troubleshooting.md).
