# AGENTS.md

Instructions for coding agents (and humans) working on this repository. Tool-neutral:
Claude Code reads it through `CLAUDE.md`, other agents read it directly.

- **Changing the package:** read [`docs/architecture.md`](docs/architecture.md) first; it
  describes the code as it is and must stay accurate (one page).
- **Using the package** (helping someone annotate, write a config, export): use the skill in
  [`skills/omero-annotate-ai`](skills/omero-annotate-ai/SKILL.md), not this file.

## Environment

pixi manages everything; tasks live in `pyproject.toml` under `[tool.pixi.tasks]`.

```bash
pixi run -e dev pytest tests/ -v                # all tests
pixi run -e dev pytest tests/test_config.py -v  # one file
pixi run -e dev test-unit                       # no OMERO, Docker or napari
pixi run -e dev lint                            # ruff check + format check
pixi run -e dev typecheck                       # pyright (strict on core modules)
pixi run -e dev install-hooks                   # once per clone: pre-commit + nbstripout
```

- After any dependency change run `pixi install` and commit `pixi.lock` with it; CI fails on a
  stale lock. The desktop app's installer has its own: `uv lock --project installer`, also after
  changing the package's dependencies or version.
- `-m docker` tests start the test OMERO (`tests/docker-compose.yml`) and remove it at the end.
  If you start it yourself with `pixi run start-omero`, finish with `pixi run stop-omero`.
- The real micro-SAM tests, two in `tests/test_napari_plugin.py` and two in
  `tests/test_app_models.py` (~3 GB, SAM on CPU), are opt-in with `OAI_REAL_MICRO_SAM=1`. Run
  them only when touching the napari controller, the workers of `app/models.py` or the
  micro-SAM pin. Other agents may be running tests on the same machine: keep memory in mind.

## Rules

- **Lean:** no duplicate, dead or speculative code; an abstraction needs two real users.
- **Checks:** ruff and pyright must pass; CI runs them plus the Docker OMERO suite on every PR.
- **Docs in the same PR:** user-visible changes update `README.md`, `docs/` and, when usage
  changes, `skills/omero-annotate-ai/`. Docs are built with Zensical (`zensical.toml`).
- **No plans in the repo:** plans, specs and design notes stay local, never committed.
- **Old formats are not supported:** removed config keys raise `RemovedConfigKey` naming the
  replacement; do not add back-compat shims.
- Stage explicit paths when committing (no `git commit -a`): notebooks may be open and run in
  the checkout.

## Tests

Tests follow the source layout. Add tests to the file that matches the module; do not create
a new file per feature.

| Source | Test file |
|---|---|
| `core/annotation_config.py` | `test_config.py`, `test_training_config_validation.py` |
| `trainingset.py` | `test_trainingset.py`, `test_well_filtering.py` |
| `planning.py` | `test_planning.py`, `test_split_unit.py` |
| `candidates.py` / `sharing.py` | `test_candidates.py` / `test_sharing.py` |
| `session.py` / `claims.py` | `test_session.py` / `test_claims.py` |
| `history.py` / `omero/history_table.py` | `test_history.py` / `test_functional_workflow.py` |
| `reconcile.py` | `test_reconcile.py` (uses `tests/fakes.py`) |
| `rows.py` / `bundle.py` | `test_rows.py` / `test_bundle.py` |
| `annotators.py` / `presegment.py` | `test_annotators.py` / `test_presegment*.py` |
| `sources/` | `test_image_sources.py` |
| `provenance.py` / `schema_export.py` | `test_provenance.py` / `test_schema_export.py` |
| `omero/` | `test_omero_functions.py`, `test_simple_connection.py`, `test_certificates.py` |
| `processing/` | `test_training_functions.py`, `test_training_layout.py`, `test_normalization.py` |
| `processing/measurements.py` | `test_measurements.py` |
| `processing/scoring.py` / `processing/model_record.py` | `test_scoring.py` / `test_model_record.py` |
| `omero/model_files.py` | `test_model_files.py` |
| `words.py` | `test_words.py` |
| `forms.py` / `widgets/` | `test_forms.py` / `test_widgets.py` |
| `napari_plugin/` | `test_napari_plugin.py` |
| `app/panel.py`, `step.py`, `step_images.py`, `sets.py`, `step_export.py`, `viewer.py`, `image_list.py`, `login.py`, `messages.py` | `test_app_panel.py` |
| `app/step_label.py`, `compare.py` | `test_app_label.py` |
| `app/training.py`, `step_train.py`, `trained.py`, `curve.py` | `test_app_train.py` |
| `app/run_model.py`, `run_job.py`, `step_run.py`, `background.py`, `save_results.py` | `test_app_run.py` |
| `app/look.py`, `parts.py` | `test_app_look.py` |
| `app/<module>.py` | `test_app_<module>.py` |
| the real mouse on napari's canvas (needs OpenGL: `pixi run -e dev test-canvas`) | `test_app_canvas.py` |
| `installer/`, `install.sh` | `test_installer.py` (uv replaced by a recorder; `installer.yml` installs for real, on request) |
| what was accepted, whatever crashes when (random, on the fakes) | `test_accepted_work.py` |
| whole workflow on Docker OMERO | `test_functional_workflow.py` |
| whole job in the app, by two people, on Docker OMERO | `test_app_whole_job.py` (its people and plate: `tests/app_lab.py`) |

Group tests in classes (`class TestFeatureName`, `def test_specific_behavior`) and mark them:
`unit`, `integration`, `omero`, `docker`, `napari`, `slow` (see `[tool.pytest.ini_options]`).

## Notebooks

- `notebooks/marimo/` (preferred for new notebooks) and `notebooks/jupyter/`.
  `notebooks/marimo/omero-annotate-ai-annotation.py` is the reference pattern:
  `SimpleOMEROConnection`, config via `create_default_config()` + field assignment,
  `TrainingSet.create(...)` / `TrainingSet.open(...)`, then `ts.annotate(...)`;
  `mo.ui.run_button` + `mo.stop()` for actions.
- Committed notebooks have no outputs (nbstripout hook; CI checks). Run personal copies in
  `notebooks/local/` (gitignored). A notebook run in place can show `M` in `git status` with an
  empty `git diff`; do not stage it.
- marimo: edit only cell bodies, never redeclare a variable across cells, imports in the first
  cell (`import marimo as mo`), then run `marimo check --fix`.
- IDR: `ws://idr.openmicroscopy.org/omero-ws`, user/password `public`, `secure=True`,
  `storage: local`. Prefer the OME-Zarr route (`source: zarr`) for IDR and BioImage Archive data.

## napari plugin

`src/omero_annotate_ai/napari_plugin/` drives micro-SAM's `Annotator2d` in the user's viewer
and uses micro-SAM private API, so micro-SAM is pinned to a minor version and guarded by a
contract test in `test_napari_plugin.py`. Widget tests skip on macOS CI. For UI changes, check
offscreen screenshots of the dock at dock width (`QT_QPA_PLATFORM=offscreen`, `widget.grab()`),
not only tests.
