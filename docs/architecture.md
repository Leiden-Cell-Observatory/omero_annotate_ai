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
    SE --> H[history]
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
| `trainingset.py` | `TrainingSet`: create (select images, plan units, create the table) or open (by table ID or folder, repair), annotate, review, extend, notes, `describe` (description fields after creation), external tools (`prepare_external`, `collect_masks` from `external_output/`). Lists images and loads pixels. Refuses rows whose projection is not the config's, and a set of another OMERO server (`WrongServer`; `on_server()` compares the database UUIDs, as one server can have several names). `OmeroWrites` holds every OMERO call it makes (replaceable in tests). Read-only `list_training_sets` / `summarize`. A set opened to look at (`open(read_only=True)`), or whose table or images this OMERO user may not change (`access`, `may_write`), is `read_only`: it opens without repair or claims, and whatever would write raises `NoWriteAccess`. |
| `rows.py` | `Row`, one per annotation unit (with its projection, the slice `focus` chose and, once saved, its object count `n_objects`), and the one codec between rows and a table (`tracking_table.csv` and the OMERO table). `new_table_frame()` decides the columns of a new OMERO table: only projected sets, which 0.6 refuses to open, get columns 0.6 does not know (it could not save to them); other sets keep their object counts in the CSV, and `keep_local_values()` carries them over when rows are read from OMERO. Also what the overview shows: progress per condition and per person. |
| `core/annotation_pipeline.py` | Deprecated `create_pipeline` facade over `TrainingSet`, for older notebooks and scripts. |
| `session.py` | One annotation session, step by step: `next_batch()`, `commit()`, `release()`, `finish()`. Owns the write order of a unit: mask into the bundle, local accept (CSV), upload label then ROI (each ID saved straight away, tagged), table update per commit (only the rows it saved). A review session hands out annotated units with their saved mask and replaces changed ones: new upload first, then the old label file is moved to the set's table and the old ROI deleted. `exclude()` marks units done without mask or uploads (`annotation_type: excluded`): never handed out, reviewed or exported again; a commit in the same session turns one back into an annotation. `save()` is `commit()` or `revise()` that can be called again after any failure, also with a newer mask, without leaving a second copy on OMERO (when taking the old one away fails, that is reported, noted in the row's `error`, and tried again at the next correction or open); `keep()` files a mask that cannot be sent, for the repair before the next session, and what still waits after that is moved to `unsaved/` before its image is handed out again. The rows are read again right before the table write (`flush()`), so a unit somebody else saved during the upload stays theirs; `hold()` claims a saved unit again when the annotator goes back to it. A session holds the lock of the set's folder until `finish()`. |
| `history.py` | Who drew, changed, checked, excluded or put back each unit's outlines, when and with what (`TrainingSet.history`): one `Event` per line in the set's `history.csv`, only ever added to, and the replaced masks in `history/`. `note()` writes down rows whose state has no event yet: a session calls it after the table write, opening a set for all rows, so work a crash or version 0.6 left out is added later (the models from the file of the outlines, here or on OMERO) and noting twice adds nothing. "Checked" is an event here too: it counts while the mask is still the one looked at. `of()` and `in_words()` read a unit's history, `mask()` finds earlier outlines (anybody in the group can write the table, so what is no sound event is left out and no more is read than a set can fill), `TrainingSet.restore()` makes them current again; `unsaved()` lists the outlines on this computer the unit never got. On OMERO (`omero/history_table.py`) the events are in a table of their own that hangs on the set's table; each computer appends, and what could not be sent goes along later. The replaced label files hang there too, so nobody sees them at the images. |
| `claims.py` | Several computers on one OMERO set: a session claims a batch's units in the table (`claimed_by`, `claimed_at`) before showing them, releases them on commit or hand-back. Claims of the same owner (user and computer) never block; others expire after `workflow.claim_hours`. `free()` clears expired claims and the user's own on any computer, never a live one of somebody else. Claims write only the claim cells, only if they are unchanged since read, and read them back a moment later: of two computers that claim at once, one has the unit and the other gets the next; `commit()` re-reads each row before uploading and adopts uploads already carrying the unit's tag, so a unit saved elsewhere is never uploaded twice. Failed and conflicting units are unclaimed at once; `collect_masks()` claims like a session. The config on OMERO is merged on publish: other computers' sessions, notes set here, and the larger image counts; the newest config file wins, and a session number taken at the same moment is renumbered (`begin_session()` looks again after as long as publishing took). |
| `reconcile.py` | First saves the outlines accepted here that the set does not have, for local sets too, as the work of who accepted them: if the unit still has the outlines they replace, else they are kept in `conflicts/` and reported. Outlines whose accept is in the history were saved once and are left alone, whatever the unit has now. Then compares the OMERO table, the local CSV and the mask files per unit (`decide`) and repairs: adopts tagged uploads, uploads what is missing, finishes an interrupted review (keeps the newer tagged upload that holds the local mask), deletes an upload whose mask was replaced here before it was complete, takes replaced uploads off the image that a session could not, puts damaged masks aside, reports pixel mismatches, leaves excluded units excluded. The changed rows are read again before they are written, so what somebody saved meanwhile stays theirs. Idempotent. |
| `events.py` | What a run reports (`UnitCommitted`, `UploadFailed`, `ReconcileAction`, `Progress`, ...) to an `EventSink`; default: logging. Front-ends pass their own. |
| `planning.py` | Pure planning: which images go to which split (`plan_split`), the units of one image (`units_for_image`), and which images to add to a set (`plan_extension`). Splits of images keep each well on one side (learned from, or validated and tested on) where there are enough wells, and `plan_usable_split` plans again without images the set cannot use. Every random choice comes from `split.seed` via `rng_for`, so a plan can be reproduced by the same `PLANNER`: raise that number when a seed can choose other images than before. |
| `candidates.py` | The images a set was chosen from, one line each with its well, conditions and why it was left out (`candidates.csv`, also on OMERO), and `check_choice()`, which makes the choice again from that file. `TrainingSet` writes it at create and extend, with version, commit and planner in the config's own extension (`created_with`, `choices`). |
| `sharing.py` | What a set says to people outside the lab, for every export: annotators by number or by the name they chose, no login names, local paths or claims, notes only on request; and under which condition the model that outlined it does worse. `write_shared_files()` (`copying()` image by image) makes the folder the descriptions are written into, next to the set's own (`TrainingSet.shared_dir()`). |
| `annotators.py` | The `Annotator` protocol and its two implementations: `MicroSamAnnotator` (napari, interactive; a review passes the saved masks as micro-SAM's `initial_segmentations`) and `ScriptedAnnotator` (draws masks with a function; for scripts and tests). |
| `sources/` | Reading pixels and image sizes from OMERO or OME-Zarr behind one `ImageSource` protocol, with pixel size (µm) and channel names as stored; `project()` turns a z-stack into one plane (`max`, `min`, `focus`). A `focus` unit's slice is chosen once, on the annotated channel, and recorded in its row (`TrainingSet.choose_slice`); `read_unit()` rebuilds from a row alone the plane that was annotated. |
| `omero/` | OMERO access: the tracking table (updated in place, so its ID identifies the training set), uploads of ROIs and labels, connections (`ConnectionFailed`; `SessionEnded` when only a new login helps, not waiting), `certificates.py` (the app only: is this the server it was last time, asked on the connection before a password goes over it), and `delete_training_set` (by table ID and tag, dry run first, refuses other users' objects). `model_files.py` keeps trained models with their set, each followed by its record: attached to the set on OMERO, or in the set's `models/` folder. |
| `processing/` | Training data export (`export_training_set`: OMERO set via `prepare_training_data_from_table`, local set via `reorganize_local_data_for_training`, by each row's category), normalisation for micro-SAM/BiaPy; `cellprofiler.py` writes a set as a folder for CellProfiler (channel images, matched between images by channel name, 16-bit label images, `load_data.csv` for LoadData). `processing/trainers.py` reads an export folder into a `TrainingData` (`load_training_data`, the [documented format](training-data-format.md)) and `train()` runs a trainer (micro-SAM, Cellpose, BiaPy) on it; `cli.py` is `omero-annotate-ai train`. `processing/scoring.py` counts the objects a model found against the ones a person outlined; `processing/model_record.py` (`ModelInfo`, `describe_model`) is what travels with a model: every image it learned from with its digests, settings, seed, package versions, scores and how they were counted (`scoring.RULE`). The outlines it found on the test images are kept next to it (`<model>.found.zip`), so the score can be counted again. |
| `forms.py` | The *New training set* form as plain data (`NewSetForm.to_config()`) and the logic behind its pickers (search, channel rows, well filters), shared by the Jupyter widgets and the napari dock so both behave the same. |
| `napari_plugin/` | The napari dock (experimental): the same workflow in the user's own viewer, driving micro-SAM's `Annotator2d` and its private API, hence the pin and the contract test. |
| `widgets/` | ipywidgets front-ends: OMERO connection (history of servers and usernames, never passwords), a container picker (group, owner, search, go to ID, several containers), the workflow widget (New / Open training set, channels and well filters, annotate or review, progress from events, session notes) and table selection for exports. |
| `bundle.py` | Where a training set's files live: one folder per set under the home folder (`$OMERO_ANNOTATE_AI_HOME`, else `~/omero_annotate_ai`), atomic writes, a fresh scratch folder per batch, `annotation_output/` for accepted masks only, masks matched to units by exact file name, pixel digests, and `write_tiff()`, which every TIFF for people goes through (pixel size as resolution). An accepted mask says in its file what accepting it meant (`Accepted`: session, time, models, digest of the outlines it replaces), so a crash before the upload loses nothing; the uploaded label file says it too, for a crash before the table row. `take_folder()` is the lock on a set's folder, from the operating system: held during repair and by sessions, taken again freely within one program; a second program gets the set `read_only` (`TrainingSet.in_use`), as does everybody when nothing can be written there. When another program had the folder since, or a session could not save everything, `TrainingSet.take()` repairs first. A mask from OMERO is read with `read_tiff`, which first compares its announced size with the image. |
| `provenance.py` | Optional ISCC Image-Codes (`provenance` extra, `iscc-lib`) of each unit's image and mask, stored next to the pixel digests; repair and export messages use them to say whether a changed file is a near-duplicate or different content. `code_method()` states how codes are made, for the export's `content_codes`. Without the extra nothing is computed. |
| `schema_export.py`, `processing/bia_data.py` | A set as Bioimage Annotation Schema documents (`annotation-set.yaml`, `annotation-records.csv`); the RO-Crate, Croissant and bioimage.io descriptions (`TrainingSet.write_ro_crate()`, `write_croissant()`, `write_bioimageio_dataset()`, on request, in the shared folder; the crate also lists the trained models) and the MIFA / BioImage Archive bundle (`save_bia_package`) come from the schema library. `bia_data` downloads OMERO units for the bundle. |
| `app/` | The desktop app *OMERO Annotate*, on top of the same `TrainingSet` / `AnnotationSession` core: see [The app](#the-app). |
| `installer/`, `install.sh` | Not part of the package. `install.py` (standard library only) picks the PyTorch build for the computer, lets uv make one locked environment for the app and one per model (`pyproject.toml`, `uv.lock`), tries each with `check.py`, and records versions and outcome in the environment's `installed.json`. `install.sh` (macOS, Linux) and `OMEROAnnotate.iss` (Windows) bring uv and Python and call it. |
| `errors.py`, `words.py` | The package's exceptions, all from `OmeroAnnotateAIError`; numbers with their noun in sentences ("1 image", "3 images"). |

## The app

A Qt window around napari's canvas, without the napari viewer. Modules marked \* are free of Qt.

| To change | Open (in `app/`) |
|---|---|
| The window, its message line and workers; what it asks of a page | `window.py`, `page.py` |
| The look; widgets that several pages use | `theme.py`; `parts.py`, `labels.py` (names somebody typed), `flow.py` (rows that wrap) |
| The start page, login, account menu | `sets_page.py`, `login.py`, `account.py` |
| *New set*: the dialog, its sample image, which images it picks | `new_set.py`, `sample.py`, `pick.py` |
| The overview of a set, per condition and per person | `overview.py` |
| Annotating: accept, skip, leave | `annotate_page.py`; `annotate_view.py` for its parts and the table of keys |
| What the mouse, tools and models do to an image | `outlining.py`; `objects.py`\* for the objects and undo (a model's objects are looked up on a worker, `Proposal`); `canvas.py` for drawing them, `contrast.py`\* for how bright |
| Which image comes next, saving, uploading, going on after an outage or a new login | `loop.py` |
| Panels of the annotate screen | `model_choice.py` (the proposing model), `rule.py` (what counts as an object), `history_panel.py`, `places.py` (places to look at again) |
| Suggested objects; outlines that contradict each other | `similar.py`\*; `second_look.py`\* |
| How models run: processes, their scripts, environments | `models.py`\*, `envs.py`\*; `asking.py` for micro-SAM's order of work, `tiles.py`\* for large images |
| Which models are installed | `models_dialog.py`, which runs the installer |
| *Explore*: the page and its two walls | `explore_page.py`, `explore_images.py`, `explore_objects.py`, `explore_wall.py` (what the walls share) |
| *Explore*: filters, unusual images; measures of objects; reading | `explore_data.py`\*; `population.py`\*; `explore_cache.py`\*, `explore_reader.py` |
| *Train a model*: the page, its steps, the process, the mistakes shown | `train_page.py`, `training.py`\*, `jobs.py`, `mistakes.py` |
| *Run on all images*: the page; what a run does; when each step happens; checking many at once | `run_page.py`; `run_model.py`\*; `run_job.py`; `glance.py` |
| Work that goes on while other pages are shown | `background.py`; its users are `run_job.py`, `save_cellprofiler.py`, `publish.py` |
| *For publication*, *Save for CellProfiler* | `publish.py`, `save_cellprofiler.py` |

What holds everywhere in it:

- The app never imports PyTorch. Each model family runs in its own process and environment
  (Appose), so a crashing model does not take the window with it; it is started again.
- Calls to OMERO and to the set's folder run on the IO worker, model calls on the compute
  worker (`napari_plugin/_workers.py`). An answer for a page that is gone is dropped there, and
  an exception nobody caught becomes a message.
- An accepted outline is on this computer before it is uploaded; a failed upload is tried again.
- *Run on all images* writes into a second set, one per model (`outlined_in` and `run` in the
  config's extension), with separate sessions for the hand outlines and for the tool.
- Closing waits at most 15 s for a write to OMERO; the next open repairs the rest.

## Rules of thumb

- The modules in pyright's `strict` list (`pyproject.toml`) are type-checked strictly; nothing
  in the core prints. The workflow widget only holds form state: it builds a request that
  `open_or_create` turns into a `TrainingSet`, and shows progress from the events.
- A protocol needs two real implementations before it is introduced.
- Unit tests mirror the modules (table in `AGENTS.md`) and use the in-memory OMERO in
  `tests/fakes.py`, which can fail or "crash" any call; `tests/test_functional_workflow.py`
  runs the whole workflow against a Docker OMERO and is the acceptance suite.
