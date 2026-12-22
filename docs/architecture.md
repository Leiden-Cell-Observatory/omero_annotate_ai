# Architecture

How the package is put together, for contributors. It describes the code as it is now.

```mermaid
flowchart LR
    W[widgets / notebooks / napari] --> P[trainingset]
    F[core.annotation_pipeline<br/>deprecated facade] --> P
    C[core.annotation_config] --> P
    P --> RW[rows]
    P --> PL[planning]
    P --> SE[session]
    P --> R[reconcile]
    P --> PR[processing]
    PR --> T[trainers]
    SE --> CL[claims]
    SE --> A[annotators]
    SE --> B[bundle]
    R --> SE
    P --> S[sources]
    SE --> O[omero]
    P --> E[events]
    A --> N[(micro-SAM / napari)]
    S --> OM[(OMERO / OME-Zarr)]
    O --> OM
```

| Part | Responsibility |
|---|---|
| `core/annotation_config.py` | A training set's definition (pydantic, config version 4) and its YAML form: schema sections (the Bioimage Annotation Schema's models: description, `sampling`, `split`) and tool sections (what to run and where), plus `identity` (table ID or local ID) and `sessions` (with notes). Rows are not part of it. Removed keys raise `RemovedConfigKey`. |
| `trainingset.py` | `TrainingSet`: create (select images, plan units, create the table) or open (by table ID or folder, repair), annotate, review, extend, notes, `describe` (description fields after creation), external tools (`prepare_external`, `collect_masks` from `external_output/`). Lists images and loads pixels. Refuses rows whose projection is not the config's. `OmeroWrites` holds every OMERO call it makes (replaceable in tests). Read-only `list_training_sets` / `summarize`. A set opened to look at (`open(read_only=True)`), or whose table or images this OMERO user may not change (`access`, `may_write`), is `read_only`: it opens without repair or claims, and whatever would write raises `NoWriteAccess`. |
| `rows.py` | `Row`, one per annotation unit (with its projection, the slice `focus` chose and, once saved, its object count `n_objects`), and the one codec between rows and a table (`tracking_table.csv` and the OMERO table). `new_table_frame()` decides the columns of a new OMERO table: only projected sets, which 0.6 refuses to open, get columns 0.6 does not know (it could not save to them); other sets keep their object counts in the CSV, and `keep_local_values()` carries them over when rows are read from OMERO. Also what the overview shows: progress per condition and per person. |
| `core/annotation_pipeline.py` | Deprecated `create_pipeline` facade over `TrainingSet`, for older notebooks and scripts. |
| `session.py` | One annotation session, step by step: `next_batch()`, `commit()`, `release()`, `finish()`. Owns the write order of a unit: mask into the bundle, local accept (CSV), upload label then ROI (each ID saved straight away, tagged), table update per commit (only the rows it saved). A review session hands out annotated units with their saved mask and replaces changed ones: new upload first, then the old one deleted. `exclude()` marks units done without mask or uploads (`annotation_type: excluded`): never handed out, reviewed or exported again; a commit in the same session turns one back into an annotation. `save()` is `commit()` or `revise()` that can be called again after any failure, also with a newer mask, without leaving a second copy on OMERO (unless deleting the old one fails: reported, not tried again); `keep()` files a mask that cannot be sent, for the repair on open. |
| `claims.py` | Several computers on one OMERO set: a session claims a batch's units in the table (`claimed_by`, `claimed_at`) before showing them, releases them on commit or hand-back. Claims of the same owner (user and computer) never block; others expire after `workflow.claim_hours`. `free()` clears expired claims and the user's own on any computer, never a live one of somebody else. Claims write only the claim cells, and only if they are unchanged since read; `commit()` re-reads each row before uploading and adopts uploads already carrying the unit's tag, so a unit saved elsewhere is never uploaded twice. Failed and conflicting units are unclaimed at once; `collect_masks()` claims like a session. The config on OMERO is merged on publish: other computers' sessions, notes set here, and the larger image counts; the newest config file wins, and a session number taken by another computer at the same moment is renumbered. |
| `reconcile.py` | On resume, compares the OMERO table, the local CSV and the mask files per unit (`decide`) and repairs: adopts tagged uploads, uploads what is missing, finishes an interrupted review (keeps the newer tagged upload that holds the local mask), deletes an upload whose mask was replaced here before it was complete, reports pixel mismatches, leaves excluded units excluded. Idempotent. |
| `events.py` | What a run reports (`UnitCommitted`, `UploadFailed`, `ReconcileAction`, `Progress`, ...) to an `EventSink`; default: logging. Front-ends pass their own. |
| `planning.py` | Pure planning: which images go to which split (`plan_split`), the units of one image (`units_for_image`), and which images to add to a set (`plan_extension`). Every random choice comes from `split.seed` via `rng_for`, so a plan can be reproduced. |
| `annotators.py` | The `Annotator` protocol and its two implementations: `MicroSamAnnotator` (napari, interactive; a review passes the saved masks as micro-SAM's `initial_segmentations`) and `ScriptedAnnotator` (draws masks with a function; for scripts and tests). |
| `sources/` | Reading pixels and image sizes from OMERO or OME-Zarr behind one `ImageSource` protocol; `project()` turns a z-stack into one plane (`max`, `min`, `focus`). A `focus` unit's slice is chosen once, on the annotated channel, and recorded in its row (`TrainingSet.choose_slice`); `read_unit()` rebuilds from a row alone the plane that was annotated. |
| `omero/` | OMERO access: the tracking table (updated in place, so its ID identifies the training set), uploads of ROIs and labels, connections (`ConnectionFailed`), and `delete_training_set` (by table ID and tag, dry run first, refuses other users' objects). `model_files.py` keeps trained models with their set, each followed by its record: attached to the set on OMERO, or in the set's `models/` folder. |
| `processing/` | Training data export (`export_training_set`: OMERO set via `prepare_training_data_from_table`, local set via `reorganize_local_data_for_training`, by each row's category), normalisation for micro-SAM/BiaPy; `cellprofiler.py` writes a set as a folder for CellProfiler (channel images, 16-bit label images, `load_data.csv` for LoadData). `processing/trainers.py` reads an export folder into a `TrainingData` (`load_training_data`, the [documented format](training-data-format.md)) and `train()` runs a trainer (micro-SAM, Cellpose, BiaPy) on it; `cli.py` is `omero-annotate-ai train`. `processing/scoring.py` counts the objects a model found against the ones a person outlined; `processing/model_record.py` (`ModelInfo`, `describe_model`) is what travels with a model: every image it learned from with its digests, settings, seed, package versions and scores. |
| `forms.py` | The *New training set* form as plain data (`NewSetForm.to_config()`) and the logic behind its pickers (search, channel rows, well filters), shared by the Jupyter widgets and the napari dock so both behave the same. |
| `widgets/` | ipywidgets front-ends: OMERO connection (history of servers and usernames, never passwords), a container picker (group, owner, search, go to ID, several containers), the workflow widget (New / Open training set, channels and well filters, annotate or review, progress from events, session notes) and table selection for exports. |
| `bundle.py` | Where a training set's files live: one folder per set under the home folder (`$OMERO_ANNOTATE_AI_HOME`, else `~/omero_annotate_ai`), atomic writes, a fresh scratch folder per batch, `annotation_output/` for accepted masks only, masks matched to units by exact file name, and pixel digests. |
| `provenance.py` | Optional ISCC Image-Codes (`provenance` extra, `iscc-lib`) of each unit's image and mask, stored next to the pixel digests; repair and export messages use them to say whether a changed file is a near-duplicate or different content. `code_method()` states how codes are made, for the export's `content_codes`. Without the extra nothing is computed. |
| `schema_export.py`, `processing/bia_data.py` | A set as Bioimage Annotation Schema documents (`annotation-set.yaml`, `annotation-records.csv`); the RO-Crate, Croissant and bioimage.io descriptions (`TrainingSet.write_ro_crate()`, `write_croissant()`, `write_bioimageio_dataset()`, on request) and the MIFA / BioImage Archive bundle (`save_bia_package`) come from the schema library. `bia_data` downloads OMERO units for the bundle. |
| `app/` | The desktop app *OMERO Annotate* (Qt window around napari's canvas, no napari viewer), on top of the same `TrainingSet` / `AnnotationSession` core. `window.py` is the one window (pages, message line, the IO and compute workers), `sets_page.py` the start page, `overview.py` one set per condition and per person, `explore_page.py` the *Explore* page: the images of a set (`explore_images.py`) and all its objects (`explore_objects.py`), two walls (`explore_wall.py`) under one filter and one selection. What it shows is worked out without Qt in `explore_data.py` (states, filters, order, images that stand out) and `population.py` (measures of every object); `explore_cache.py` reads images and outlines, also those of colleagues, into `.scratch/explore/` of the bundle and counts objects that the table does not tell (`count_objects`), and `explore_reader.py` does so in short jobs on the IO worker. `login.py` is the login, `account.py` the account menu (saved logins, OMERO group), `theme.py` the look. `new_set.py` is the *New set* dialog (fills a `NewSetForm`), `sample.py` its sample image, read one slice per job on the IO worker, `pick.py` the images the set will hold (drawn with the seed that goes into the config, so what is shown is what is made) and their plate map. `loop.py` goes through the images of one session: writes accepted outlines to disk first, uploads them in the background and again after a failure, and keeps at most three open images from colleagues. `canvas.py` is the image area: napari draws the image and its channels, one shader of our own the objects, and it turns the mouse into clicks, boxes and brush strokes. `objects.py` holds the objects of the image on screen with one undo history (no Qt); `envs.py` finds one Python environment per model family; `models.py` runs micro-SAM (clicks, embeddings) and Cellpose / StarDist (proposals) in their own processes through Appose, so the app never imports PyTorch and a crashing model does not take the window with it. `jobs.py` runs a training as one process in the model's environment, with its output in the set's `training.log`; cancelling also ends the processes it started. `models_dialog.py` (*Models*) shows and changes which are installed, by running the installer. |
| `installer/`, `install.sh` | Not part of the package. `install.py` (standard library only) picks the PyTorch build for the computer, lets uv make one locked environment for the app and one per model (`pyproject.toml`, `uv.lock`), tries each with `check.py`, and records versions and outcome in the environment's `installed.json`. `install.sh` (macOS, Linux) and `OMEROAnnotate.iss` (Windows) bring uv and Python and call it. |
| `errors.py` | The package's exceptions; all derive from `OmeroAnnotateAIError`. |

**Rules of thumb**

- `planning.py`, `annotators.py`, `bundle.py`, `errors.py`, `events.py`, `session.py`,
  `reconcile.py` and `claims.py` are type-checked strictly (pyright); nothing in the core prints. The
  workflow widget only holds form state: it builds a request that `open_or_create`
  turns into a `TrainingSet`, and shows progress from the events.
- A protocol needs two real implementations before it is introduced.
- Tests: unit tests mirror the modules (`tests/test_planning.py`, `tests/test_rows.py`,
  `tests/test_trainingset.py`, `tests/test_session.py`, `tests/test_reconcile.py`, ...) and use the in-memory OMERO in
  `tests/fakes.py`, which can fail or "crash" any call; `tests/test_functional_workflow.py`
  runs the whole workflow against a Docker OMERO and is the acceptance suite.
