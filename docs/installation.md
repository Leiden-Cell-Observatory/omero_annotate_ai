# Installation

OMERO Annotate AI is a Python package. It needs Python 3.11 or newer and works on Linux,
macOS and Windows. micro-SAM and napari are installed alongside it.

!!! tip "Never installed Python software before?"
    Use **pixi**. It creates a self-contained folder with Python and every dependency, and
    does not touch the rest of your system. Install it once by following the
    [pixi instructions](https://pixi.sh/latest/#installation).

## Install the desktop app

[*OMERO Annotate*](app.md) is the same package as a program with one window. Its installer needs
no Python and no administrator rights, and puts everything in one folder.

- **Windows 10 or 11:** run `OMERO-Annotate-Setup.exe` from the release.
- **macOS 14 or later (Apple processor) and Linux:** download `install.sh` from the release
  and run `sh install.sh`. It asks which models you want and adds the app to your menu.

With micro-SAM and Cellpose 4 it downloads about 2.5 GB without a graphics card, 5 GB with an
NVIDIA card and 9 GB with an AMD card (7, 12 and 22 GB on the disk). It then
tries each model once on a test image and says how long that took. A model that outlines the
test image wrongly on the graphics card is used on the processor instead, and the installer says
so.

To add a model later, click on your name at the top right of the app and choose *Models on this
computer*. Where a step needs a model that is missing, it also has a button for that, such as
*Add Cellpose 4*.

| Computer | Models | Runs on |
|---|---|---|
| Windows, Linux with an NVIDIA card (GTX 900 or later, driver 525 or later; RTX 50: driver 580) | all four | the card; StarDist only on Linux |
| Linux with an AMD card (RX 6800/6900, RX 7000, RX 9000, some workstation and laptop chips) | all four | the card (ROCm); StarDist on the processor |
| Mac with an Apple processor | all four | the Mac's graphics card; StarDist on the processor |
| Linux on ARM | Cellpose 4 and 3 | an NVIDIA card, else the processor: PyTorch has no AMD build for ARM |
| any other Windows or Linux PC | all four | the processor |

Not possible: Macs with an Intel processor, Windows on ARM, and Linux older than Ubuntu 20.04,
Debian 10 or Red Hat 8.

The folder has to be new or the app's own: uninstalling removes it.

**In a lab.** Nothing is asked when there is no terminal, or on Windows with `/VERYSILENT`:

```bash
sh install.sh --target /shared/omero-annotate --models microsam,cellpose4
sh /shared/omero-annotate/setup/install.sh --target /shared/omero-annotate --shortcut  # per colleague
```

```bat
OMERO-Annotate-Setup.exe /ALLUSERS /VERYSILENT /SUPPRESSMSGBOXES /COMPONENTS="microsam,cellpose4"
```

Run the Windows line as administrator: `/ALLUSERS` installs in *Program Files*. Whoever can
write in the folder of the app can change what the others start. So only an administrator or one
person should be able to write in it, unlike in a new folder such as `D:\OMERO Annotate`, where
usually every user of a Windows computer can.

The exit code is 0 only when every model passed its test. All computers get the same locked
versions; `installed.json` in each environment lists them. `--torch cu126`, `cu130`, `rocm` or
`cpu` (`/TORCH=` on Windows) replaces the automatic choice, for example to install on a computer
without a card for computers that have one. Colleagues who cannot write in the folder use the
models as they are; only whoever installed them can add others.

**For the administrator of OMERO.** omero-py encrypts the connection but does not check whose
server it is. The app does: a certificate signed for the server's name is accepted, any other is
remembered at the first login, and a change is refused until the user accepts it. So use a signed
certificate, or tell your users the SHA-256 of yours when you replace it. The notebooks and the
napari plugin do not check. *Stay logged in* keeps an OMERO session on the computer for a week
without use; *Log out* ends it.

**Uninstall** in the Windows settings, or with `uninstall` in the app's folder
(`uninstall.command` on a Mac). This removes everything except your training sets, which stay in
`omero_annotate_ai` in your home folder.

## Install with pixi (recommended)

Open a terminal and run:

```bash
pixi init my-annotation-project
cd my-annotation-project
pixi add python=3.12 omero-py micro_sam jupyterlab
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
conda create -n omero-annotate-ai -c conda-forge python=3.12 omero-py micro_sam jupyterlab
conda activate omero-annotate-ai
pip install "omero-annotate-ai[notebooks]"
```

`omero-py` comes from conda-forge in both routes, because it needs `zeroc-ice`, which
pip cannot install on current Python versions (no ready-made build on PyPI).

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
| The panel of [the desktop app](app.md) in your own napari (0.10) | `pip install "omero-annotate-ai[app]"`, then *Plugins → OMERO Annotate* |
| Annotate in your own napari window ([napari plugin](napari-plugin.md)) | `pip install "omero-annotate-ai[napari]" "napari[all]"`; with pixi or conda, `micro_sam` from conda-forge already brings napari, so only add `omero-annotate-ai[napari]` |
| Export annotations to the BioImage Archive | `pip install "git+https://github.com/BioImage-Archive/bia-mifa-models.git@v1.1.5"` |
| Record ISCC content codes (how much an image or mask changed) | `pip install "omero-annotate-ai[provenance]"` (included in the pixi environments) |
| Train micro-SAM models | `pip install "omero-annotate-ai[microsam]"`; a CUDA GPU is strongly recommended |
| Train Cellpose models | `pip install "omero-annotate-ai[cellpose]"` |
| Train BiaPy models | `pip install "omero-annotate-ai[biapy]"` |
| Train with DL4MicEverywhere | install it separately; this package only prepares the data |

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
