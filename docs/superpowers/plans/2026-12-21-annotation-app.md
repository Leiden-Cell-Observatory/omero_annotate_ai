# Annotation App Implementation Plan

> **For agentic workers:** work task by task, in order, test first. If the superpowers skills are
> available use superpowers:executing-plans; the plan does not depend on them. Tick the boxes and
> commit them with the task.

**Goal:** a desktop app in which a biologist outlines a sample of images, trains Cellpose on it,
runs it on a whole screen, checks the result and saves it for CellProfiler.

**Architecture:** a Qt window around napari's canvas, on top of the existing `TrainingSet` /
`AnnotationSession` core. Models run in their own processes and environments through Appose.

**Tech stack:** Python 3.11+, qtpy with PyQt6, napari 0.10, Appose 0.12, micro-SAM 2.0,
Cellpose 4 and 3, StarDist, uv, Inno Setup.

**Spec:** `docs/superpowers/specs/2026-12-21-annotation-app-design.md`.
**Mockup:** `docs/superpowers/design/annotate-screen.html`. Read both first, and `AGENTS.md`.

## Working on this in Claude cloud

- Branch `feat/annotation-app`. Start a session on it and say: *"Do the next unticked task in
  docs/superpowers/plans/2026-12-21-annotation-app.md, then stop and report."* One task per session.
- Commit and push to this branch after every task. CI only runs on pull requests, so the first
  session opens a **draft** PR to `main`; nobody merges it without the user.
- `docs/superpowers/` is gitignored; add new files there with `git add -f`.
- Setup script for the environment (claude.ai/code, environment settings):

  ```bash
  apt-get update && apt-get install -y xvfb libgl1-mesa-dri libglx-mesa0 libegl1 libxkbcommon-x11-0 \
    libxcb-cursor0 libxcb-icccm4 libxcb-keysyms1 libxcb-shape0 libxcb-xinerama0
  curl -fsSL https://github.com/prefix-dev/pixi/releases/download/v0.84.2/pixi-x86_64-unknown-linux-musl.tar.gz \
    | tar xz -C /usr/local/bin
  ```

  In the session: `pixi install -e dev --locked` (several GB; not in the setup script, which should
  stay under about 5 minutes).
- Network: *Limited* with package managers, plus the domains of the model weights:
  `owncloud.gwdg.de`, `hypha.aicell.io`, `dl.fbaipublicfiles.com`, `huggingface.co`, `*.hf.co`.
- About 4 CPUs, 16 GB memory and 30 GB disk, **no GPU**. Run one real model at a time. Docker works:
  `pixi run start-omero`, and `pixi run stop-omero` when done.
- Steps marked **[user]** need the user's computer, a GPU or judgement. Leave them unticked, list
  them in the report, and go on, unless the step says stop.

## Global Constraints

- App code in `src/omero_annotate_ai/app/`, tests in `tests/test_app_*.py`, one per module. Add both
  to the tables in `AGENTS.md` and `docs/architecture.md`.
- `napari>=0.10,<0.11`, `appose>=0.12,<0.13`, `micro-sam>=2.0,<2.1`, `cellpose==4.2.1.1`,
  `cellpose==3.1.1.3`, `stardist==0.9.2`.
- The app process never imports torch, micro_sam, cellpose, stardist or tensorflow.
- Every `TrainingSet`, `AnnotationSession` and OMERO call runs on the one IO `Worker`
  (`napari_plugin/_workers.py`); every model call on the one compute `Worker`.
- No napari `Viewer`, window, menu, layer list or dock.
- Colours, keys and label texts exactly as in the spec. No "smart", "magic", "AI-powered",
  exclamation marks, congratulations or emoji in the interface.
- Passwords are never written to disk or log.
- Lean: reuse `forms.py`, `_wizard.py`, `_workers.py`; no abstraction without two real users.
- After every task: `pixi run -e dev lint`, `typecheck`, `test-unit`, `test-gui`. After a dependency
  change: `pixi install`, and commit `pixi.lock`.
- For every task that changes a screen: a screenshot, dark and light, 1240 x 800, looked at and
  compared with the mockup before committing (`tools/app_screenshots.py`, Task 5).

## Review Focus

1. A model process dies or runs out of memory: the outlines on screen stay, the message says what
   to do, and the next click starts it again (Task 4).
2. The connection drops at Accept: the mask is on disk, the user is told, and opening the set again
   uploads it once (Task 7).
3. Images over 2048 px or 16-bit with a narrow range: outlines land in the right place, the image is
   not black (Tasks 4 and 6).
4. The mouse moves faster than micro-SAM answers: only the newest position is asked for, and an
   outline for an earlier image never appears on the next one (Task 8).
5. Two images with the same name in different wells: no file overwrites another in the CellProfiler
   folder (Task 14).

---

# Part 1: outline images

### Task 1: Does it work? (go or no-go)

**Files:** create `tools/app_spike.py` (deleted in Task 6); modify `pyproject.toml`, `tests/conftest.py`,
`.github/workflows/ci.yml`.

**Produces:** pytest marker `canvas` (needs OpenGL) and `pixi run -e dev test-canvas` =
`QT_QPA_PLATFORM=xcb xvfb-run -a pytest tests/ -v -m canvas`; CI runs it on Linux. `test-unit` and
`test-gui` leave `canvas` out.

- [x] In `tools/app_spike.py`: a plain `QWidget` with a button and `napari.qt.QtViewer(ViewerModel())`,
  an image layer and a labels layer. Under xvfb, paint in the labels layer, save `widget.grab()` and
  `QtViewer.screenshot()`. Expected: image and paint visible, `napari.current_viewer()` is `None`.
- [x] In the same file: an Appose worker on the dev environment's own Python
  (`appose.custom().base(sys.prefix).build().python()`) loads `hvit_t_cells`, computes an embedding of
  `skimage.data.human_mitosis()` and answers one click. Print times for load, embedding, and the median
  of 20 clicks.
- [x] Write the times and the screenshots' verdict under *Results* below. **If the canvas does not
  render or cannot live in a plain widget: stop, report, do not continue.**
- [ ] **[user]** Try `hvit_t_cells` on 5 real brightfield organoid images in the notebook or plugin. Are
  the outlines usable after one or two clicks?
- [ ] Commit; open the draft PR.

**Results:** (2026-12-21, cloud container: 4 CPUs, no GPU, Mesa llvmpipe under xvfb)

- **Canvas: go.** `QtViewer(ViewerModel())` lives in a plain `QWidget` next to a `QPushButton`;
  image and painted labels are visible in both `widget.grab()` and `QtViewer.screenshot()`
  (mean grey 11 on a mostly dark nuclei image), and `napari.current_viewer()` is `None`.
  Kept as `tests/test_app_canvas.py` (`canvas` marker, `pixi run -e dev test-canvas`, in CI on Linux).
- **micro-SAM through Appose (CPU):** `hvit_t_cells`, worker on the dev environment's Python.
  Load 93 s the first time (includes the weights download), embedding of
  `human_mitosis()` (512 x 512) 1.7 s, **median of 20 clicks 60 ms, max 74 ms**, measured from
  the app process (task round trip, mask back through shared memory). Below the 150 ms hover
  threshold already on CPU. micro-SAM 2.0's API: `v2.util.get_sam2_model` +
  `get_sam2_image_predictor`, `v2.util.precompute_image_embeddings` (with
  `resolve_default_tiling`), `v2.util.set_precomputed` + `v2.prompt_based_segmentation
  .promptable_segmentation_2d`, or `tiled_promptable_segmentation_2d` for tiled embeddings.

### Task 2: Projections and object counts in the core

**Files:** modify `core/annotation_config.py`, `planning.py`, `rows.py`, `sources/base.py`,
`trainingset.py`, `session.py`, `schema_export.py`, `omero/omero_functions.py` (ROI without z),
`docs/configuration.md`, `docs/architecture.md`; tests in the files `AGENTS.md` names.

**Produces:**
- `AnnotationConfig.projection: Literal["max", "min", "focus"] | None = None`; refused together with
  `sampling.volumetric`.
- `sources.base.project(volume: np.ndarray, how: str) -> np.ndarray`, `(z, y, x)` to `(y, x)`, same dtype.
  `focus` returns the slice with the highest variance of its Laplacian (`cv2.Laplacian(..., cv2.CV_64F)`).
- `Row.projection: str = ""` and `Row.n_objects: int | None = None` (distinct non-zero labels, set in
  `commit_unit` and `review_unit`). Tables without these columns still open and are written without them,
  as `segmented_with` does it.
- One unit per timepoint for a projected set: `z_slice = -1`, `z_start = 0`, `z_end = size_z - 1`,
  `is_volumetric = False`.

- [x] Failing tests:

  ```python
  def test_focus_picks_the_sharp_slice():
      sharp = np.indices((32, 32)).sum(0) % 2 * 1000
      volume = np.stack([np.full((32, 32), 500), sharp, np.full((32, 32), 500)]).astype(
          np.uint16
      )
      assert np.array_equal(project(volume, "focus"), volume[1])


  def test_projected_set_has_one_unit_per_timepoint_and_reads_all_slices():
      ...
      # FakeImageSource with z=3, values 1, 5, 3: item.pixels is all 5 for "max", all 1 for "min"


  def test_training_export_uses_the_projection(): ...  # read_unit gives the same pixels as prepare_item
  def test_context_channels_use_a_maximum_projection(): ...  # also in a "focus" set
  def test_roi_of_a_projection_has_no_z(): ...  # theZ unset, so it shows on every slice
  def test_a_table_without_the_new_columns_still_works(): ...
  def test_n_objects_follows_a_review(): ...  # 3 objects, one deleted in review: 2
  def test_projection_is_in_the_exported_document(): ...  # extensions["omero_annotate_ai"]["projection"]
  ```
- [x] Run them (fail), implement, run them and the whole suite, also `pixi run -e dev test-omero` (pass).
- [x] Commit.

### Task 3: The objects of one image

**Files:** create `app/__init__.py`, `app/objects.py`; test `tests/test_app_objects.py`. No Qt.

**Produces:**

```python
class Objects:
    def __init__(self, shape: tuple[int, int], labels: np.ndarray | None = None) -> None: ...
    labels: np.ndarray                 # uint32, read-only view; 0 is background
    count: int
    can_undo: bool
    can_redo: bool
    def at(self, y: int, x: int) -> int                           # 0 outside the image or on background
    def add(self, mask: np.ndarray) -> int                        # never overwrites; 0 if nothing is left
    def cut(self, object_id: int, mask: np.ndarray) -> None
    def remove(self, object_id: int) -> None
    def add_proposal(self, labels: np.ndarray, min_free: float = 0.5) -> int   # number added
    def record_stroke(self, before: np.ndarray, after: np.ndarray) -> None
    def undo(self) -> None
    def redo(self) -> None
```

Each change stores the changed pixel indices with their old and new values, not whole images.
`add_proposal` skips an object when less than `min_free` of it is on background, else adds its free part.

- [x] Tests: `add` keeps existing objects and returns a new ID; a proposal of 3 objects over 1 existing
  adds 2 and one `undo` removes both; `cut` splitting an object keeps one ID; undo and redo over 200
  random mixed operations return exactly the earlier arrays; a new change clears redo; `at(-1, 5) == 0`.
- [x] Implement, pass, commit.

### Task 4: Model processes

**Files:** create `app/envs.py`, `app/models.py`; tests `tests/test_app_envs.py`, `tests/test_app_models.py`.

**Produces:**

```python
# envs.py
MODELS = ("microsam", "cellpose4", "cellpose3", "stardist")
def root() -> Path                        # $OMERO_ANNOTATE_ENVS, else <app folder>/envs
def prefix(model: str) -> Path | None     # its environment; for a model importable here: sys.prefix
def installed() -> tuple[str, ...]

# models.py
class ModelError(OmeroAnnotateAIError): ...      # message for the user; .details is the worker's error
@dataclass(frozen=True, slots=True)
class Prompt:
    points: tuple[tuple[float, float, bool], ...] = ()        # y, x, belongs to the object
    box: tuple[float, float, float, float] | None = None      # y0, x0, y1, x1
class ModelWorkers:
    def embed(self, key: str, pixels: np.ndarray, path: Path, model: str = "hvit_t_cells") -> None
    def outline(self, key: str, prompt: Prompt) -> np.ndarray         # bool (y, x)
    def propose(self, model: str, pixels: np.ndarray, params: Mapping[str, Any]) -> np.ndarray  # uint32
    def close(self) -> None
```

Start from `napari_multi_segmenter/models.py` and `provenance.py`
(<https://github.com/Leiden-Cell-Observatory/napari-multi-segmenter>, BSD-3: keep the notice): `PARAMS`,
`LOAD`, `RUN`, `worker_env()`, `describe()`. Leave out the `cpdino` variants and `stitch_threshold`.
For micro-SAM, in the worker: `v2.util.get_sam2_model(model_type=...)`, `get_sam2_image_predictor`,
`precompute_image_embeddings(predictor, image, save_path=..., ndim=2, verbose=False)`, `set_precomputed`,
`v2.prompt_based_segmentation.promptable_segmentation_2d`. Points are `(y, x)`; boxes are
`(y0, x0, y1, x1)`; micro-SAM swaps them itself. For large images it tiles by default
(`needs_default_tiling`); then use `tiled_promptable_segmentation_2d`. Keep the last 4 embeddings in memory.

- [x] Tests with a stand-in worker script (numpy only, same Appose calls): labels come back unchanged;
  an error in the worker becomes `ModelError` with a readable message; after killing the process the next
  call works; `outline` for a key that was never embedded raises `ModelError`.
- [x] Tests with the real micro-SAM, opt-in with `OAI_REAL_MICRO_SAM=1`: a click on a synthetic disc gives
  IoU > 0.8, also at 3000 x 3000 px with the disc in the lower right corner.
- [x] Implement, pass, commit.
- [ ] **[user]** GPU: median time of `outline` below 150 ms? Note it here.
  CPU (cloud container, 4 cores): the real-micro-SAM tests pass (IoU > 0.8 on a narrow-range
  16-bit disc, also in the corner of a 3000 x 3000 image, tiled). Embedding the 3000 x 3000
  image takes about 70 s on that CPU; a 512 x 512 one 1.7 s, a click 60 ms.

### Task 5: Look, window and sets page

**Files:** create `app/theme.py`, `app/window.py`, `app/sets_page.py`, `app/login.py`, `app/__main__.py`,
`app/assets/` (Schibsted Grotesk and `OFL.txt` from Google Fonts), `tools/app_screenshots.py`; modify
`pyproject.toml` (extra `app = ["napari[pyqt6]>=0.10,<0.11", "qtpy>=2.4", "appose>=0.12,<0.13"]`, gui-script
`omero-annotate = "omero_annotate_ai.app.__main__:main"`, package data); tests `tests/test_app_window.py`.

**Produces:**
- `theme.DARK`, `theme.LIGHT` (names and values from the spec's table), `theme.apply(app, name)`; the choice
  is kept in `QSettings`, default dark.
- `MainWindow(home: Path | None = None)` with `io: Worker`, `compute: Worker`, `conn`, `models: ModelWorkers`,
  `show_page(page: QWidget)`, `say(text: str, details: str = "")` (one message line at the bottom, *Copy
  details* when there are any).
- `SetsPage` with signals `open_set(object)` (table ID or folder) and `new_set()`; fills from
  `training_set_choices` and `summarize`, local sets first, without waiting for OMERO.
- `LoginDialog`: saved logins (`omero/tokens.py`), server, user, password, *Stay logged in*, through
  `SimpleOMEROConnection`. A set in a folder opens without login.
- `tools/app_screenshots.py [--out DIR]`: every page in both themes with made-up data.

- [x] Tests: sets are listed with "2 of 3 images"; a wrong password gives one sentence and keeps the user
  name; the password is in no file under the home folder; the theme survives a restart; a failing OMERO
  listing still shows local sets; importing `omero_annotate_ai.app.window` loads neither `torch` nor
  `micro_sam` (run in a subprocess).
- [x] Implement, pass, look at the screenshots, commit.

### Task 6: Canvas

**Files:** create `app/canvas.py`; delete `tools/app_spike.py`; test `tests/test_app_canvas.py`
(`canvas` marker where OpenGL is needed).

**Produces:**

```python
class Canvas(QWidget):
    hovered = Signal(float, float)                    # y, x in image pixels, tool "click" only
    clicked = Signal(float, float, bool)              # y, x, Alt held
    boxed = Signal(float, float, float, float)        # y0, x0, y1, x1
    stroked = Signal(object, object)                  # labels before and after a brush or erase stroke
    def show_image(self, pixels, context: Mapping[str, np.ndarray], colormaps: Mapping[str, str]) -> None
    def show_labels(self, labels: np.ndarray, selected: int = 0) -> None
    def show_outline(self, mask: np.ndarray | None) -> None
    def set_tool(self, tool: Literal["click", "brush", "erase"], object_id: int = 0) -> None
    def set_brush_size(self, pixels: int) -> None
```

One `ViewerModel` for the canvas's lifetime; layers get new data, they are not made again. Contrast starts
at the 1st and 99.8th percentile. Objects are pink contours with a light fill, the selected one white.

- [ ] Tests: a click at a known widget position gives the right image position after zooming; dragging less
  than 4 screen pixels is a click; a stroke gives before and after and leaves other objects alone; a 16-bit
  image with values 1000 to 1100 is not black (mean of the screenshot); a new image of another shape removes
  labels and outline; `Space` pans without changing the tool.
- [ ] Implement, pass, commit.

### Task 7: Going through the images

**Files:** create `app/loop.py`; test `tests/test_app_loop.py` (with `tests/fakes.py`).

**Produces:**

```python
@dataclass(frozen=True, slots=True)
class Shown:
    annotation_id: str; name: str; well: str; condition: str
    pixels: np.ndarray; context: Mapping[str, np.ndarray]; labels: np.ndarray | None; embedding: Path

class AnnotateLoop(QObject):
    shown = Signal(object)                # Shown
    waiting = Signal(str)                 # why nothing can be done right now
    problem = Signal(str, str)            # sentence, details
    finished = Signal()                   # no open image left
    def __init__(self, ts: TrainingSet, io: Worker, *, batch_size: int = 3, review: bool = False,
                 ids: Sequence[str] | None = None) -> None: ...
    def start(self) -> None
    def next_up(self) -> Shown | None     # to compute its embedding ahead
    def accept(self, labels: np.ndarray, segmented_with: str | None = None) -> None
    def skip(self) -> None
    def exclude(self) -> None
    def previous(self) -> None
    def close(self, note: str | None = None, interrupted: bool = False) -> None
```

The behaviour is that of `OMEROAnnotateDock` in `napari_plugin/_widget.py` (`_accept` to `_finish`): same calls
to `next_batch`, `commit(publish_config=False)`, `saved_unit`, `revise`, `exclude`, `release`, `finish`. Never
pass `batch_size=0`: that claims every open image. Keep a copy of labels, not the array on screen.

- [ ] Tests: accept saves and shows the next; 3 of 10 images are claimed, not 10; `previous` shows a saved
  image with its outlines, and accepting it unchanged uploads nothing; skipped images are open again after
  `close`; closing the window releases the claims; an upload that fails (`FakeOmero.fail`) keeps the mask,
  reports a problem, and `reopen` uploads it exactly once; two loops on one `FakeOmero` never show the same image.
- [ ] Implement, pass, commit.

### Task 8: Annotate screen

**Files:** create `app/annotate_page.py`; test `tests/test_app_annotate.py`.

**Produces:** `AnnotatePage(window: MainWindow, ts: TrainingSet, *, review: bool = False, ids=None)`, following
the mockup, keys as in the spec. `Latest(worker)`: `ask(fn, done)` runs one call at a time and keeps only the
newest waiting one; `drop()` forgets waiting and running ones.

Hover asks `outline` at most once per 40 ms of rest; above a median of 150 ms over the last 10 calls the page
switches to outline-on-click and says so once. Embeddings go to `<set folder>/.scratch/`, the next image's
is computed while the current one is worked on. While an embedding is computed the brush works, and the message
line says "Preparing this image for clicking". The proposal's model, parameters and *Run on every new image*
sit in a small menu on the Cellpose/StarDist button and are remembered per set.

- [ ] Tests with a fake `ModelWorkers`: hover then click keeps exactly the hovered outline; Alt-click cuts;
  `C` adds and one `Ctrl+Z` removes; a slow outline asked for on image 1 never shows on image 2; 50 hover
  events during one slow call give 2 calls; Accept on an image without objects asks once; `segmented_with` is
  saved only for images that used a proposal; without any model installed the brush still works and the page
  says how to add a model.
- [ ] Implement, pass, compare the screenshots with the mockup, commit.
- [ ] **[user]** Outline 20 real images here and in Piximi; note both times and what annoyed you. **Part 2
  waits for this.**

### Task 9: New set

**Files:** create `app/new_set.py`; modify `forms.py` (`NewSetForm.projection`, `NewSetForm.stratify_by`,
`NewSetForm.criteria`); tests `tests/test_app_new_set.py`, `tests/test_forms.py`.

**Consumes:** `ContainerBrowser`, `ChannelTable`, `PlanesPicker`, `WellFilterBox` from `napari_plugin/_wizard.py`.
**Produces:** `NewSetDialog(window)` with signal `created(object)` (the `TrainingSet`). Defaults 20 / 5 / 5; with
fewer images than that, two thirds, one sixth, one sixth, at least one each. `batch_size` in the config is 3.

- [ ] Tests: a dataset of 12 images starts at 8 / 2 / 2; a plate offers its well keys to spread over and the
  config has `split.stratify_by`; an image with one z-slice hides the projection; a brightfield stack starts on
  `focus`, and changing it redraws the sample image; an invalid field is named and nothing is made; the
  criteria text ends up in `methodology.criteria`.
- [ ] Implement, pass, screenshots, commit.

### Task 10: Overview

**Files:** create `app/overview.py`; modify `rows.py`; tests `tests/test_app_overview.py`, `tests/test_rows.py`.

**Produces:** in `rows.py`: `@dataclass Tally(name: str, images: int, done: int, objects: int | None)`,
`by_condition(rows, key: str) -> list[Tally]`,
`by_person(rows, sessions: Sequence[SessionRecord], claim_hours: float) -> list[Person]` with
`Person(name: str, done: int, now: int)` (`now`: live claims). *Check outlines of others* starts a review with
the IDs whose session belongs to someone else. *Review everything* for one's own.

- [ ] Tests: objects are `None` for a table without `n_objects`; an expired claim is not `now`; a set without
  wells shows one line; the review of others leaves out my own images and excluded ones.
- [ ] Implement, pass, screenshots, commit.

---

# Part 2: train, run, save

### Task 11: Merge the trainers and score a model

**Files:** merge `origin/feat/trainer-protocol` (PR #114); create `processing/scoring.py`; test
`tests/test_scoring.py`.

**Produces:** `match_objects(truth: np.ndarray, found: np.ndarray, iou: float = 0.5) -> Score` with
`Score(truth: int, matched: int, extra: int)` and `+`. Pairs one to one
(`scipy.optimize.linear_sum_assignment`).

- [ ] Merge, run the whole suite, commit the merge. Resolve conflicts in favour of the behaviour on `main`.
- [ ] Tests: identical masks; one truth split in two counts one matched and one extra; empty truth and empty
  found give zeros; an object at exactly IoU 0.5 counts. Implement, pass, commit.
- [ ] **[user]** On a GPU, with a real organoid set of about 20 images: export, `omero-annotate-ai train ...
  --trainer cellpose`, and score the test images. Note time, memory, the size of the model file and the score.
  **If Cellpose does not find the organoids: stop and discuss before Task 12.**

### Task 12: Train

**Files:** create `app/train_page.py`, `app/jobs.py`, `omero/model_files.py`; tests `tests/test_app_train.py`,
`tests/test_model_files.py`.

**Produces:**
- `model_files.attach(conn, table_id: int, path: Path, info: ModelInfo) -> int`,
  `model_files.list_models(conn, table_id) -> list[ModelInfo]`,
  `model_files.fetch(conn, table_id, info, folder: Path) -> Path`. File annotation, tagged like the set's other
  uploads, linked where the set's table is linked; `delete_training_set` removes it too.
  `ModelInfo(name, file_id: int | None, created, trained_on: int, score: dict[str, int], score_half: dict[str, int] | None, digest)`.
  A local set keeps its models in `<set folder>/models/`.
- `jobs.Job(QObject)`: runs a command in a model's environment as a `QProcess`; signals `line(str)`,
  `done()`, `failed(str, str)`; `cancel()`. Output goes to `<set folder>/training.log`.
- `TrainPage(window, ts)`: `export_training_set` to `<home>/training/<set>/`, then `omero-annotate-ai train`
  in the `cellpose4` environment, then scores on the test images, then attaches the model. With *Would more
  images help?* on, it first trains on half of the training images (drawn per condition with the set's seed)
  and shows both scores: "With half of the images: 70 of 91 found."
- `envs.has_nvidia() -> bool` (`nvidia-smi` answers).

- [ ] Tests with a stand-in trainer command: the page refuses with fewer than 5 training images or none for
  validation, and says what is missing; without a GPU it gives the instructions for the other computer and
  still offers *Train here anyway, slowly*; cancel stops the process and attaches nothing; the sentence is
  exactly "On 5 test images: 83 of 91 objects found, 6 found that are not there."; another computer opening
  the set lists the model and gets the same digest; closing the window during training asks first.
- [ ] Implement, pass, also against the Docker OMERO (attach, list, fetch, delete), screenshots, commit.

### Task 13: Run on all images

**Files:** create `app/run_page.py`, `app/run_model.py`; tests `tests/test_app_run.py`.

**Produces:** `all_images_config(ts: TrainingSet) -> AnnotationConfig` (same container, channels, projection and
well filters; `segment_all`, `train_fraction=1.0`, others 0; no patches; name "<name>, all images";
`extensions["omero_annotate_ai"]["outlined_in"]` = the first set's table ID).
`run(target: TrainingSet, source: TrainingSet, model: ModelInfo, workers: ModelWorkers, *, progress, cancel) -> int`:
`prepare_external()`, copies the source's hand-drawn masks (same `image_uri` and timepoint) and writes the
model's for the rest as `external_output/{annotation_id}_mask.tif`. A mask file that is already there is not made
again. `collect_masks()` runs once at the end or on cancel, not in between: every call is a session in the
records. Hand-drawn and model masks go in two folders and two sessions, the second with
`tool="Cellpose 4.2.1.1", model=<name>`.

- [ ] Tests: 3 of 10 images outlined by hand give 3 copied and 7 from the model; a cancel after 4 and a second
  run make no image twice; a source set of patches is not copied, all images come from the model; an image that
  fails is reported and the rest goes on; *Check* opens a review of the images from the model; after checking 2
  of 7, 5 are "not checked" (their row's session is still the model's, or they were accepted unchanged: record
  those in `extensions["omero_annotate_ai"]["checked"]`); the computer is kept awake while it runs and not after.
- [ ] Two computers checking different images at the same time: the published `checked` list has both.
- [ ] Implement, pass, screenshots, commit.

### Task 14: Save for CellProfiler

**Files:** create `processing/cellprofiler.py`; button in `app/overview.py`; docs page
`docs/tutorials/cellprofiler.md`; test `tests/test_cellprofiler.py`.

**Produces:** `save_for_cellprofiler(ts: TrainingSet, folder: Path, *, progress=None) -> Path` (the CSV). Per
annotated image `<annotation_id>_<channel name>.tif` for every channel, and `<annotation_id>_objects.tif`
(uint16, labels made consecutive; more than 65,535 objects is an error). `load_data.csv` has
`Image_FileName_<channel>`, `Image_PathName_<channel>`, `Image_ObjectsFileName_Organoids`,
`Image_ObjectsPathName_Organoids`, `Metadata_Image`, `Metadata_Plate`, `Metadata_Well`, `Metadata_Checked`
and one `Metadata_<key>` per well key. Paths are absolute. The object name comes from the set's first class,
else `Objects`. Names keep only letters, digits and `_`.

- [ ] Tests: same image name in two wells gives two rows and no overwritten file; channel "BF (10x)" becomes
  `BF_10x`; excluded images are left out; a projected set saves projected channels; a mask drawn by a
  colleague is fetched from OMERO; label values are 1..n.
- [ ] Implement, pass, commit.
- [ ] **[user]** Load the CSV in CellProfiler with LoadData and MeasureObjectIntensity.

---

# Part 3: install

### Task 15: Installer

**Files:** create `installer/install.py`, `installer/pyproject.toml` with `uv.lock`, `installer/OMEROAnnotate.iss`,
`installer/build-windows.ps1`, `installer/check.py`, `install.sh`, `.github/workflows/installer.yml`; add
*Models* to the app's menu; test `tests/test_installer.py`.

Take the structure from <https://github.com/BioImaging-NKI/Foci-analyzer> (`installer/`, GPL-3.0-or-later; this
package is GPL-2.0-or-later, so write our own files instead of copying). `installer/pyproject.toml` depends on
`omero-annotate-ai[app]` and overrides `zeroc-ice` with the wheels Glencoe Software publishes on GitHub for
Python 3.12 (Linux x86_64, Windows, macOS universal2): PyPI has none for Ice 3.6.

**Produces:** `install.py --target DIR --models microsam,cellpose4,stardist --torch auto|cpu|cuda`; one uv
environment per model in `DIR/envs/<model>`, each with `appose>=0.12,<0.13`; `cellpose4` also has
`omero-annotate-ai[cellpose]` for training. Running it again adds models and keeps the rest. Default choice:
micro-SAM and Cellpose 4.

- [ ] Tests: the commands per platform and choice (uv replaced by a recorder); a failed download leaves no
  environment that `envs.installed()` reports; paths with spaces and non-ASCII letters.
- [ ] `check.py` starts every installed model on a made-up image and the window once.
- [ ] Workflow, on request and for tags `app-v*`: build and install silently on Windows, macOS and Linux, run
  `check.py`, uninstall, and check that the folder is gone.
- [ ] Commit.
- [ ] **[user]** Install on a Windows computer without Python, as a normal user.

### Task 16: Finish

- [ ] `docs/app.md` (one page, with screenshots), README section, `docs/architecture.md`, release notes,
  `skills/omero-annotate-ai/`.
- [ ] One test through the whole job against the Docker OMERO with fake models: new set, outline, train, run,
  check, save.
- [ ] **[user]** One biologist does the whole job on their own screen while the user watches and says nothing.
- [ ] Remove `docs/superpowers/` from the branch before merging.
