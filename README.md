# OMERO Annotate.AI

[![PyPI version](https://img.shields.io/pypi/v/omero-annotate-ai)](https://pypi.org/project/omero-annotate-ai/)
[![install with bioconda](https://img.shields.io/badge/install%20with-bioconda-brightgreen.svg?style=flat)](http://bioconda.github.io/recipes/omero-annotate-ai/README.html)
[![Python versions](https://img.shields.io/pypi/pyversions/omero-annotate-ai)](https://pypi.org/project/omero-annotate-ai/)
[![CI/CD](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/actions/workflows/ci.yml/badge.svg)](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/actions)
[![Documentation](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/actions/workflows/docs.yml/badge.svg)](https://leiden-cell-observatory.github.io/omero_annotate_ai/)
[![Pixi Badge](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/prefix-dev/pixi/main/assets/badge/v0.json)](https://pixi.sh)
[![License](https://img.shields.io/github/license/Leiden-Cell-Observatory/omero_annotate_ai)](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25051719.svg)](https://doi.org/10.5281/zenodo.25051719)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/logo-dark.svg">
  <img src="docs/images/logo.svg" alt="OMERO Annotate.AI logo" width="120" align="right">
</picture>

**Reproducible AI-assisted annotation of OMERO data, from image selection to training-ready datasets.**

Pick images from an OMERO project, dataset, plate or screen. Annotate them in napari with
[micro-SAM](https://github.com/computational-cell-analytics/micro-sam) or prepare them for
[Cellpose](https://www.cellpose.org). The masks, ROIs and a tracking table go back to OMERO.
Every run is described by one YAML file, so you can resume it, repeat it or share it.
<br clear="right">

![The desktop app: an image in napari with some nuclei labelled, and the panel with the five steps](docs/images/app_label.webp)
<sub>The desktop app, step 2 of 5, with a made-up image.</sub>

## Desktop app

*OMERO Annotate* is napari with a panel of five steps, for people who do not write Python: choose
images on OMERO, label objects (alone or with colleagues), train Cellpose on the labels, run the
model on the whole dataset or plate, and save measurements of every object or a copy to share.
Training needs an NVIDIA graphics card, or hours; the rest works without.

- **Windows:** `OMERO-Annotate-Setup.exe` from the [releases](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/releases).
- **macOS (Apple processor) and Linux:** `install.sh` from the same page, then `sh install.sh`.
- **In a napari you already use (0.10):** `pip install "omero-annotate-ai[app]"`, then
  *Plugins → OMERO Annotate*. It is the same panel.

[The five steps, with pictures](https://leiden-cell-observatory.github.io/omero_annotate_ai/app/) ·
[Which computers and graphics cards](https://leiden-cell-observatory.github.io/omero_annotate_ai/installation/#install-the-desktop-app)

## Installation of the Python package

Python 3.11 or newer, on Linux, macOS or Windows. What you install depends on where you
want to annotate; both can live in one environment.

**For the Jupyter and marimo notebooks** (widgets, `ts.annotate()`):

```bash
# Recommended: pixi
pixi init myproject && cd myproject
pixi add python=3.12 omero-py micro_sam jupyterlab
pixi add --pypi "omero-annotate-ai[notebooks]"

# Or: conda + pip
conda install -c conda-forge omero-py micro_sam jupyterlab
pip install "omero-annotate-ai[notebooks]"

# Or: pip only (micro-SAM and napari from PyPI)
pip install "omero-annotate-ai[microsam,notebooks]" jupyterlab

# Training extras: omero-annotate-ai[cellpose] and omero-annotate-ai[biapy]
```

**For the napari plugin** add the `napari` extra. It installs the micro-SAM version the
plugin is built for (2.0.x); napari itself needs a Qt backend, which `napari[all]` brings:

```bash
# pixi or conda: micro_sam from conda-forge brings napari and Qt
pixi add micro_sam
pixi add --pypi "omero-annotate-ai[napari]"

# pip only
pip install "omero-annotate-ai[napari]" "napari[all]"
```

See the [installation guide](https://leiden-cell-observatory.github.io/omero_annotate_ai/installation/) for details and troubleshooting.

## How it works

```mermaid
flowchart LR
    A[OMERO<br/>project · dataset · plate · screen] --> B[Select images<br/>train / val / test split]
    B --> C[Annotate in napari<br/>micro-SAM or Cellpose]
    C --> D[Back to OMERO<br/>masks · ROIs · tracking table]
    D --> E[Training data and training<br/>micro-SAM · Cellpose · BiaPy · DL4MicEverywhere]
    D --> F[BioImage Archive<br/>MIFA export]
```

- **Jupyter widgets** to connect to OMERO and create a training set or open one to continue, no code needed: find data by group, owner, name or ID; pick the channels to train on and show in napari; filter plate wells on their (MIHCSME) metadata; stay logged in with a saved token instead of typing your password each time.
- **Resumable and crash-safe:** each mask is saved locally, uploaded with a tag and then recorded in the tracking table, so an interrupted run continues where it stopped without duplicate uploads; pixel digests flag files that changed afterwards.
- **Review and correct** earlier annotations with their saved masks; record a note per session.
- **Flexible sampling:** timepoints, z-slices, 3D volumes, random patches, and filtering plate (or screen) wells on their key-value pairs.
- **Training-ready output and training:** one documented folder layout for micro-SAM, Cellpose, BiaPy and DL4MicEverywhere, with images and labels paired by name, and one `train()` call (or `omero-annotate-ai train`) for micro-SAM, Cellpose and BiaPy.
- **FAIR by default:** the config describes the set with the [Bioimage Annotation Schema](https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema) (study, authors, methods, sampling, split) and exports to RO-Crate, Croissant, a bioimage.io dataset description and the BioImage Archive (MIFA).
- **Local-only storage** (`storage: local`) for data you cannot write to, such as public [IDR](https://idr.openmicroscopy.org) OME-Zarr.

## Jupyter widgets

<table>
  <tr>
    <td width="45%"><img src="docs/images/widget_connect.png" alt="OMERO connection widget"></td>
    <td width="55%"><img src="docs/images/widget_open_set.png" alt="Opening a training set in the workflow widget: progress per split and session notes"></td>
  </tr>
  <tr>
    <td><sub>Connect to any OMERO server.</sub></td>
    <td><sub>Pick a container, then start a new training set or continue one: progress per split and the notes of earlier sessions.</sub></td>
  </tr>
</table>

## napari plugin (experimental)

Annotate in your own napari window: **Plugins → OMERO Annotate AI → Annotate training
set** (needs the `napari` extra, see [Installation](#installation-of-the-python-package)). A three-step wizard:
log in (or use a saved login), find your data by group, owner, name or ID, then open a
training set or make a new one (channels to train on and to show, planes, counts, well
filters on MIHCSME metadata) and annotate it. Each accepted image is saved straight
away, and annotated images can be reviewed starting from their saved masks. See the
[napari plugin guide](https://leiden-cell-observatory.github.io/omero_annotate_ai/napari-plugin/).

## Quick start

**With widgets** (in Jupyter):

```python
from omero_annotate_ai import create_omero_connection_widget, create_workflow_widget

conn_widget = create_omero_connection_widget()
conn_widget.display()
conn = conn_widget.get_connection()

workflow_widget = create_workflow_widget(connection=conn)
workflow_widget.display()  # New training set, or Open one to continue

ts = workflow_widget.training_set()
workflow_widget.annotate(note="nuclei only, small debris skipped")
```

**From a YAML config** (scripts, batch runs, or repeating a run):

```python
from omero_annotate_ai import TrainingSet, load_config

config = load_config("annotation_config.yaml")
ts = TrainingSet.create(config, conn)
ts.annotate()
```

**Continue later** (after closing napari, or a crash): open the set by its table ID and
annotate what is left; anything a crash left half-done is repaired first.

```python
ts = TrainingSet.open(12345, conn)
ts.extend(train_n=10)  # optional: add images to the same table
ts.annotate(note="second round")
```

Each training set keeps its files in one folder: images, masks, `config.yaml` (with the
sessions and their notes) and a local copy of the tracking table. By default that is
`~/omero_annotate_ai/<server>/<table id>_<name>/`; set `OMERO_ANNOTATE_AI_HOME` (or pass
`home=` to `TrainingSet.create` / `open`) to keep the sets elsewhere.
`ts.review()` reopens annotated images with their masks to correct them.
Open the same set on another computer to carry on there; two people can even annotate
it at the same time, because each session claims the images it shows (your own claims,
e.g. after a dropped connection, never block you).

The [configuration guide](https://leiden-cell-observatory.github.io/omero_annotate_ai/configuration/) lists every option.

## Example notebooks

| | Jupyter | marimo |
|---|---|---|
| Annotate with micro-SAM or Cellpose | [widget workflow](notebooks/jupyter/annotation/omero-annotate-ai-annotation-widget.ipynb) | [annotation](notebooks/marimo/omero-annotate-ai-annotation.py) |
| Run from YAML (OMERO or OME-Zarr) | [from YAML](notebooks/jupyter/annotation/annotate-from-yaml.ipynb) | [from YAML](notebooks/marimo/annotate-from-yaml.py) |
| Train micro-SAM | | [micro-SAM](notebooks/marimo/omero-training-microsam.py) |
| Export and train (micro-SAM, Cellpose, BiaPy); export for DL4MicEverywhere | [export](notebooks/jupyter/training/omero-training-export.ipynb) | |
| Export to the BioImage Archive | [BIA export](notebooks/jupyter/export_annotations/omero-table-to-bioimage-archive.ipynb) | |
| Try it on public data | [IDR OME-Zarr demo](notebooks/jupyter/annotation/idr-zarr-demo.ipynb) | [IDR OME-Zarr demo](notebooks/marimo/idr-zarr-demo.py) |

## Agent skill

[`skills/omero-annotate-ai`](skills/omero-annotate-ai/SKILL.md) is a skill for coding
agents (Claude Code, Codex, Cursor, ...) that helps them set up, run and debug
omero-annotate-ai for you. Install it with `npx skills add Leiden-Cell-Observatory/omero_annotate_ai`,
or copy the folder into your agent's skills folder (`~/.claude/skills/` for Claude Code).

## Documentation

Full documentation: **https://leiden-cell-observatory.github.io/omero_annotate_ai/**
([micro-SAM tutorial](https://leiden-cell-observatory.github.io/omero_annotate_ai/tutorials/microsam-annotation-pipeline/),
[API reference](https://leiden-cell-observatory.github.io/omero_annotate_ai/api/)).

## Contributing

```bash
git clone https://github.com/Leiden-Cell-Observatory/omero_annotate_ai.git
cd omero_annotate_ai
pixi install                         # default env: everything to run the notebooks (CUDA PyTorch if an NVIDIA GPU is found)
pixi run -e dev install-hooks        # once per clone: ruff hook + nbstripout hook and git filter
pixi run -e dev test-unit            # tests without OMERO and without napari (as CI on all OSes)
pixi run -e dev test-gui             # napari dock tests, headless (CI: Linux only)
```

Issues and pull requests are welcome; see [`CONTRIBUTING.md`](CONTRIBUTING.md).

## Contact and acknowledgements

**Maarten Paul**, m.w.paul@lacdr.leidenuniv.nl

Developed at the [Leiden Cell Observatory](https://github.com/Leiden-Cell-Observatory).
Part of the work has been enabled by the [NL-BioImaging](https://github.com/NL-BioImaging)
infrastructure sponsored by NWO National Roadmap for Large-Scale Research Infrastructure
(NWO 184.036.012; https://doi.org/10.61686/WEVNV54215).

## Cite

Each release is archived on Zenodo. Cite the version you used; version 0.6.1 is
[10.5281/zenodo.25200062](https://doi.org/10.5281/zenodo.25200062).
[10.5281/zenodo.25051719](https://doi.org/10.5281/zenodo.25051719) stands for all versions and
resolves to the latest. See also [`CITATION.cff`](CITATION.cff).

## License

GNU General Public License v2.0 or later (GPL-2.0-or-later); see [LICENSE](LICENSE).
The package builds on [omero-py](https://github.com/ome/omero-py) (GPL-2.0-or-later) and
[ezomero](https://github.com/TheJacksonLaboratory/ezomero) (GPL-2.0), so it uses a compatible
license. Releases up to and including 0.4.x were published under Apache-2.0.
