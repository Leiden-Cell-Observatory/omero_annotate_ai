# Architecture

How the package is put together, for contributors. It describes the code as it is now; each module
says the rest in its docstring.

```mermaid
flowchart TB
  subgraph W["The app is one window: napari"]
    direction LR
    N["<b>napari, unchanged</b><br/>image, label tools, layer list,<br/>contrast, undo, shortcuts"]
    P["<b>Panel with the 5 steps</b><br/>one step open at a time,<br/>one main button per step"]
    P -- "shows image and labels" --> N
    N -- "labels you drew" --> P
  end
  P -- "open, save" --> C["<b>omero_annotate_ai</b><br/>training set, sessions, saving<br/>(the same code as the napari plugin<br/>and the notebooks)"]
  P -- "click, find objects, run" --> A["<b>Appose</b><br/>one process per model"]
  P -- "train" --> J["<b>A process of its own</b><br/>in the environment of Cellpose 4"]
  C <--> O[("<b>OMERO</b><br/>images, labels,<br/>table, models")]
  C <--> D[("<b>Folder on this computer</b><br/>copy of the labels, models")]
  A --> S["micro-SAM"]
  A --> CP["Cellpose"]
  A --> SD["StarDist"]
```

## The package

| Part | What it does |
|---|---|
| `core/annotation_config.py` | What a training set is, as pydantic models and YAML (config version 4) |
| `trainingset.py` | `TrainingSet`: create, open, annotate, review, extend, describe. `OmeroWrites` holds every OMERO call it makes, so tests can replace them |
| `rows.py`, `bundle.py` | One row per image or patch, for the CSV and the OMERO table; the set's folder: atomic writes, pixel digests, the lock |
| `planning.py`, `candidates.py` | Which images go where, always from `split.seed`; the list they were chosen from |
| `session.py`, `claims.py`, `history.py` | Hands out images and saves them; reserves them on OMERO; who drew, changed or checked what, with the replaced labels |
| `reconcile.py` | Compares table, folder and OMERO when a set is opened, and repairs |
| `annotators.py`, `presegment.py` | How `ts.annotate()` gets its masks: micro-SAM's annotator, or a function; the optional dock beside it that proposes objects |
| `sources/`, `omero/` | Pixels from OMERO or OME-Zarr; the table, uploads, logins, certificates, model files |
| `processing/` | Export and training data, `train()`, measurements of objects, scores, the record kept with a model |
| `sharing.py`, `schema_export.py`, `provenance.py` | Copies for others without login names, in open formats; ISCC codes |
| `forms.py`, `widgets/`, `napari_plugin/` | The *New training set* form without its looks; its Jupyter and napari front-ends |
| `events.py`, `errors.py`, `words.py` | What a run reports; exceptions; numbers in sentences |

Rules the core keeps:

- A mask is in the folder, with who accepted it, before it goes to OMERO. Uploads carry a tag, so a
  crash at any point can be repaired without a second copy.
- Who saves first wins. Other masks go to `annotation_output/conflicts/`; replaced ones to `history/`.
- One program at a time writes in a set's folder; others get the set `read_only`.
- Removed config keys raise `RemovedConfigKey`. Nothing in the core prints.

## The app

| To change (in `app/`) | Open |
|---|---|
| The panel, its workers, opening a set, closing | `panel.py`; `step.py` for what it asks of a step |
| A step | `step_images.py`, `step_label.py`, `step_train.py`, `step_run.py`, `step_export.py` |
| The form of a new training set; the list of sets | `new_set.py`; `sets.py` |
| Image and labels as napari layers | `viewer.py` |
| Which image is next, saving, trying again | `loop.py` |
| micro-SAM's clicks and boxes; the model that labels whole images; comparing models | `asking.py`, `tiles.py`; `model_choice.py`; `compare.py` |
| Processes and environments of the models; installing them | `models.py`, `envs.py`; `models_dialog.py` |
| What a training or a run does, without Qt; the models of a set | `training.py`, `run_model.py`; `trained.py` |
| When it does it | `jobs.py` (the training process); `background.py`, `run_job.py` |
| The two exports | `save_results.py`, `publish.py` |
| Login, account, messages, small widgets | `login.py`, `account.py`, `messages.py`, `parts.py`, `labels.py`, `image_list.py`, `curve.py` |
| Colours, icons, the style sheet | `look.py`: one colour per step, in napari's theme. Check both themes |

- The app never imports PyTorch. A model that crashes does not take the window with it.
- The app is napari with `Panel` docked (`__main__.py`). `InNapari` is the same panel for napari's
  Plugins menu (`napari_plugin/napari.yaml`); it must not use napari's private parts of the viewer.
- OMERO and the folder are used on the IO worker, models on the compute worker
  (`napari_plugin/_workers.py`), one thread each.
- Everything that changes labels goes through napari's Labels layer, so its undo takes it back.
- *Run on all images* writes into a second set, one per model (`outlined_in` in the config's
  extension), so what a model made never becomes training data.

The installer (`installer/`, `install.sh`) is not part of the package: it makes one locked
environment for the app and one per model, and tries each.
