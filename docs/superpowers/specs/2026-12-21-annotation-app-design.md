# Annotation app: design

Status: draft for approval. Lives on `feat/annotation-app` only; `docs/superpowers/` is
removed before the branch is merged into `main`.

## Why

Biologists should be able to outline objects with AI without Python. The notebooks need
Python. The napari plugin works, but napari's, micro-SAM's and our own widgets stacked in one
window do not make a nice workflow. The app is one window that installs like any other program.

## The job

Organoids or spheroids, imaged in brightfield and fluorescence, sometimes as z-stacks, often as
a screen. Until now every spheroid was outlined with micro-SAM and the masks went into a
CellProfiler pipeline. That worked, and was far too much work. So:

1. **Outline a sample**, spread over the conditions.
2. **Train** a model on it.
3. **Run** it on all images.
4. **Check** the result, correct what is wrong, and train again if needed.
5. **Save for CellProfiler.**

## Goals

1. Install without Python, conda, a terminal or administrator rights.
2. Outlining is fast: hover shows the outline, click keeps it; Cellpose or StarDist can go first.
3. Training is one button, on this computer if it has a suitable GPU, otherwise on another
   computer with the same app and no files to copy.
4. The model runs on the whole screen unattended; checking an image costs seconds.
5. Several people can work on one set and check each other's outlines.
6. It looks as good as the group's OMERO Uploader, dark by default.

Measure of success: total hands-on time for one real screen, against outlining all of it by hand.

## Not in version 1

- Training during annotation, StarDist or micro-SAM training in the app, sending jobs to a
  cluster. Cellpose 4 is the one model the app trains.
- A type per organoid. The set can name classes, but neither the core nor the Bioimage
  Annotation Schema can store a class per object. Needs a schema change first.
- 3D objects, OME-Zarr sources, drawing together in one image, inviting people without an
  OMERO account, measurements, replacing the napari plugin.

**Failure even if it works:** the user sees a napari menu, layer list or dock; has to know what
an embedding is; loses an outline; or waits without being told what for.

## Approaches

| | Trade-off |
|---|---|
| **A. Qt window with only napari's canvas (chosen)** | Brush, contrast and zoom exist; 3D stays possible. The canvas class is not a stable napari API, so napari is pinned to a minor version. |
| B. Qt window with our own canvas | Smallest install, full control; every drawing tool to write. |
| C. Local web app | Could be shared by link; drawing tools and style to write in JavaScript, and a server to run. |

If Task 1 of the plan shows that the canvas does not work outside napari's window, stop and
discuss B.

## How it is put together

```
app window (Qt + napari canvas)          one Python environment, no PyTorch
   |-- TrainingSet / AnnotationSession   existing core, on one IO thread
   |-- model workers (Appose)            one process and environment per model family
          microsam | cellpose4 | cellpose3 | stardist
```

- The core stays the only place that knows about sets, claims, uploads and repair. The app
  never writes to OMERO by itself.
- Models run in their own processes: they cannot share an environment, the app stays small, and
  a crashing model does not take the window with it. micro-SAM is called through its functions
  for prompts, not through its napari annotator.
- The objects of the image on screen are held by a small class without Qt, with one undo history
  for clicks, proposals, brush strokes and deletions.
- Running a model on a set uses what the core has: `prepare_external()`, then `collect_masks()`,
  then a review session for checking.
- The app asks the core for 3 images at a time. The core's default is every open image, which
  would leave colleagues nothing to do.
- An image that used Cellpose or StarDist stores model and settings in `segmented_with`.
- `napari_plugin/_wizard.py` and `_workers.py` hold Qt widgets and threads that do not need a
  napari window. The app imports them; no second copy.

### Projections (new in the core)

A set can project the z-stack to one plane: `max`, `min` or `focus` (the sharpest slice, by the
variance of its Laplacian). It applies to the channel drawn on and to the training channels, so
that a model later gets the same kind of image. Fluorescence shown on top is always a maximum
projection. Chosen in the new-set dialog with a sample image next to it, stored in the config and
in every row. For brightfield the dialog starts on `focus`.

## Screens

### Sets (start)

The sets on this computer and on OMERO, last used first, each with its progress in words
("14 of 60 images"). Clicking one goes to its next open image. *New set* opens a dialog. The
server and user are at the top right.

### New set (one dialog)

1. Which images: container browser with search.
2. How many to outline by hand (default 20 for training, 5 for validation, 5 for test), and for
   plates which condition to spread them over.
3. Channel to draw on, channels to show on top, projection, with a sample image.
4. Name. *More options* holds the rest, including an optional text on what counts as an object.

The dialog says "20 to learn from, 10 to test the model"; seeds and patches are under *More options*.

### Annotate

Clickable mockup: `docs/superpowers/design/annotate-screen.html`. The image fills the window. A
thin bar on top (set, count, Channels, Overview), the tools in one floating bar, the well and its
condition at the bottom left with Previous, Skip and Accept on the right.

| Tool | Key | What it does |
|---|---|---|
| Click | `S` | Hover shows the outline micro-SAM would draw; click keeps it. Alt-click on a kept object cuts that part out. Dragging draws a box. Clicking a kept object selects it: Edit, Delete. |
| Brush | `B` | Extends the selected object, or paints a new one. `[` `]` change the size. |
| Erase | `E` | Erases under the brush. |
| Cellpose / StarDist | `C` | Runs the chosen model and adds its objects where there are none. One undo removes them. Can run on every new image. |

`Ctrl+Z` / `Ctrl+Shift+Z`, `Delete`, `N` accept, `Shift+N` skip, `P` previous, hold `Space` to
pan, hold `H` to hide the outlines, wheel to zoom. *Leave out* (never show this image again) is in the menu next to Skip. An
image without objects asks once before it is saved as empty.

If micro-SAM needs more than 150 ms per outline on this computer, the outline appears on click
instead of on hover, and a second click keeps it.

### Overview

Images and objects per condition and per person, *Check outlines of others*, and the next step:
*Train a model*, *Run on all images* or *Save for CellProfiler*.

"Enough" has no fixed number and the app does not pretend there is one. It shows objects per
condition, and after training how well the model does on the test images. Training on half of the
images as well (*Would more images help?*, off by default, doubles the time) shows whether more
outlines are likely to help.

### Train a model

Fine-tunes Cellpose 4 on the outlined images. Shows time spent and allows cancelling.

- **This computer has an NVIDIA GPU:** *Train*.
- **It has not:** the page says to open the same set in OMERO Annotate on a computer that has,
  and press *Train* there. The outlines are already on OMERO. The model is attached to the set on
  OMERO, and every computer that opens the set can use it.

The result is told in objects: "On 5 test images: 83 of 91 organoids found, 6 found that are not
there." An object counts as found when it overlaps the outline by at least half (IoU 0.5).

### Run on all images

Makes a second set, "<name>, all images", so that model output never ends up in the training
data. Outlines drawn by hand are copied into it. The model runs over the rest and can go on
overnight; stopping and starting again continues where it was. Then *Check*: the images come back
one by one with their outlines, and Accept goes to the next. Checking is optional, and images
nobody checked are marked as such in the CSV.

### Save for CellProfiler

A folder with, per image, each channel as the app read it (projected if the set is), the outlines
as a 16-bit label image, and one CSV for CellProfiler's LoadData with well, condition, and whether a
person checked the image as metadata.

## Look and words

- Schibsted Grotesk (OFL, bundled), 14 px. Weight for hierarchy, no large titles on the annotate
  screen.
- Dark by default, light as a choice that is remembered. The image area is dark in both.

| | background | panel | line | ink | muted | hover | object | claimed | button | button text |
|---|---|---|---|---|---|---|---|---|---|---|
| dark | `#0b0f1a` | `#151b2c` | `#29324a` | `#e8ecf4` | `#98a3ba` | `#232c45` | `#f56bb5` | `#8a4270` | `#e8ecf4` | `#0b1230` |
| light | `#e9edf4` | `#fbfcfd` | `#d3dae7` | `#111a33` | `#56627a` | `#dfe5f1` | `#f56bb5` | `#e6a3cb` | `#001158` | `#ffffff` |

- Pink is only for objects and progress. One filled button per screen. No shadows, no gradients.
- Labels name the thing: *Cellpose*, *Brush*, *Accept*. No "smart", "magic" or "AI-powered", no
  slogans, no exclamation marks, no congratulations, no emoji.
- An error says what happened and what to do, in one or two sentences. The Python error goes to
  the log (*Copy details*).
- Everything works from the keyboard, with visible focus.

## Installing

As the NKI Foci Analyzer does it: a small Windows setup (Inno Setup, per user) with the app and
`uv`. It asks which models to install, then downloads Python and the packages into one folder;
removing that folder removes the app. macOS and Linux: `sh install.sh`. PyTorch with CUDA when
there is an NVIDIA card, else the CPU build.

## Assumptions

1. Colleagues who annotate have an OMERO account and install the app.
2. Stacks are on OMERO unprojected. If people upload projections, that part is simply not used.
3. The app lives in this repository as `omero_annotate_ai.app`.
4. SAM2 models (`hvit_*`) only. Whether `hvit_t_cells` outlines brightfield organoids well is
   checked in Task 1.
5. Cellpose 4 is good enough on brightfield organoids after fine-tuning. Checked with real images
   before the training pages are built (plan, Task 11).
6. PR #114 (trainers) is merged into this branch; it is not on `main` yet.
7. Working name *OMERO Annotate*.
