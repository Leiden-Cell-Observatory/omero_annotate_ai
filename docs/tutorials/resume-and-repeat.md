# Resume or repeat a run

Every run is described by its YAML configuration. That file is how you continue an
interrupted run, repeat a run on new data, or let a colleague reproduce your annotation
set.

## Resume an interrupted run

A training set tracked in OMERO is identified by its tracking table's ID, which never
changes. To continue it, open it by that ID:

```python
from omero_annotate_ai import TrainingSet

ts = TrainingSet.open(12345, conn)  # the table ID, shown in OMERO.web on the container
ts.annotate(note="second session")
```

The units are read back from the table and only the unfinished ones are opened, with
the same images and patches as before. A local set (`storage: local`) is opened by its
folder: `TrainingSet.open("~/omero_annotate_ai/local/<id>_<name>")`. In the widget,
choose *Open training set* and pick the set.

To only look at a set, open it with `read_only=True`: nothing is repaired, claimed or
written, also when a session on this computer was interrupted. What would change it raises
`NoWriteAccess`; open it again without `read_only` to go on.

On an opened set you can change only what does not alter the existing rows:

- more timepoints of images in the set:
  `ts.add_units([image_id], timepoints=[10], whole_plane=True, reason="...")` appends
  them to the same table, for when a first test shows that a condition has too few
  objects at the timepoints chosen at creation. Each image keeps its split; with
  `whole_plane=True` the new units are whole planes, also in a set of patches. The
  existing rows are not touched, and what was added and why is kept in the config
  under `extensions` (`omero_annotate_ai.added_units`).
- more images: `ts.extend(train_n=10, validate_n=4)` adds images to the same table
  (counts can only be raised). Counts are split units, as at creation: with
  `split.unit: well` new wells are added whole, wells already in the set keep their
  split, and with `stratify_by` a split goes first to the conditions that lack it. A
  request that cannot be met (e.g. a test well when every free well is used) is a
  warning, never a well moved between splits;
- the model and batch size of a session: `ts.annotate(model="vit_l_lm", batch_size=4)`.

### Session notes

Every session is recorded in the set's `config.yaml` (and its copy on OMERO): who
annotated, when, how many units, and a free-text note.

```python
ts.annotate(note="nuclei only; small debris skipped")
ts.set_session_note(2, "image 14 needs another look")  # add or change a note later
print(ts.config.sessions)
```

A session that stopped without finishing (napari closed, kernel died) is marked
`interrupted` the next time the set is opened on the same computer.

### Correct earlier annotations

`ts.review()` (or *Review annotated* in the widget) opens annotated units with their saved
masks so you can correct them; a changed mask replaces the upload on OMERO. Replacing is
crash-safe too: the new label file and ROI are uploaded before the old ones are taken away,
and opening the set finishes a replacement a crash interrupted. The earlier outlines are
[kept with the set](../concepts.md#who-drew-what-and-earlier-outlines). See the
[micro-SAM tutorial](microsam-annotation-pipeline.md#correct-earlier-annotations).

### Several computers, one set

The OMERO tracking table is the source of truth; the local folder is a working copy.
Open the set by its table ID on another computer and carry on: rows come from the
table, and nothing is uploaded twice.

Two people (or two computers) can also annotate the same set **at the same time**.
Before napari shows a batch (also in a review), the session claims its units in the table (columns
`claimed_by`, `claimed_at`), so the other session gets different units. Claims are
released when a unit is saved or handed back, and expire after
`workflow.claim_hours` (default 6) if a computer goes quiet. Claims left by your own
earlier runs on the same computer (a crash, a dropped connection) never block you: a new
session takes those units straight away, and opening the set releases them.

If a claim expired and someone else saved the unit first, your mask is not uploaded
over theirs: it is kept in `annotation_output/conflicts/` and the session reports it.
`ts.history.unsaved(unit_id)` lists such masks and `ts.restore(unit_id, digest)` makes one
the current mask after all.

On one computer, one program at a time works on a set. While a session goes on in the
desktop app, a notebook opens the set to look at only (`ts.in_use` says why), and the other
way round. An open notebook without a session keeps nobody out. Local sets
(`storage: local`) have no claims; this is what protects them.

### What resuming repairs

Each mask is saved in a fixed order: moved into the set's folder, recorded in the local
`tracking_table.csv`, then uploaded (label file, then ROI) with a tag naming the table
and unit, and finally written to the OMERO table. If a run stops halfway - napari
closed, kernel killed, network gone - resuming compares the OMERO table, the local copy
and the mask files for every unit and finishes the job:

- uploads the table never recorded are found by their tag and adopted, never uploaded
  a second time;
- masks accepted here but not saved, corrections too, are uploaded as the work of whoever
  accepted them, unless somebody else changed the unit since: then theirs stays and yours is
  kept (event `kept`);
- a unit whose upload failed is tried again (the error is kept in the local
  `tracking_table.csv`, column `error`).

The local folder can even be lost: the uploads carry their tag, so resuming still
finds them.

### Pixel checks

Every unit records a SHA-256 digest of its pixels: `input_digest` for the image you
annotated and `mask_digest` for your mask. Resuming warns when a local file no longer
matches (for example a mask edited after upload), and
`prepare_training_data_from_table` stops with an `IntegrityError` if a label file on
OMERO changed after it was annotated. Nothing is overwritten silently.

With the `provenance` extra (`pip install "omero-annotate-ai[provenance]"`, included in
the pixi environments) every unit also records an ISCC Image-Code (ISO 24138) of image
and mask: `input_iscc` and `mask_iscc`. The warnings then say how much a file changed,
for example *a near-duplicate: ISCC differs in 3 of 64 bits* for a touched-up mask or
*different content* for a replaced one. Codes ignore contrast and the numbering of
objects. Tables made by 0.5.0 have no ISCC columns; they keep working, and the codes
stay in the local `tracking_table.csv`. The BioImage Archive export lists the digest
and code of every file (`pixel_sha256`, `iscc`), so anyone can check a download.

The codes are made from the plane reduced to 32 x 32 gray pixels (volumes by maximum
projection), stretched between its minimum and maximum (masks: objects 255,
background 0), with `iscc-lib`'s Image-Code. They compare with codes made by this
package, not with ISCC codes other tools compute from the image file, such as the
ISCC-SUM over all pixels that iscc-bio and omero-iscc make. The exported
`annotation-set.yaml` records this in `content_codes.region`. The SHA-256 digests are
of this package's own form (`<dtype>|<shape>|` then the pixels, little-endian), not
the IMAGEWALK bytes of IEP-0018.

If a mask in your folder and its upload on OMERO differ, the unit is marked
`needs review` and left out of new sessions. Decide which one is right:

- delete the local mask (`annotation_output/<unit id>_mask.tif`) to accept the one on
  OMERO, or
- delete the label file on OMERO to keep your local mask,

then resume the set again.

## Repeat a run from a YAML file

To annotate a different dataset with the same settings, or to run without widgets (for
example from a script), start from a YAML file. Take one you saved from the widget, or
generate a commented template:

```python
from omero_annotate_ai.core.annotation_config import get_config_template

print(get_config_template())
```

If you copy a set's `config.yaml`, remove its `identity` and `sessions` sections, change
`name` and the `omero` container, then:

```python
from omero_annotate_ai import TrainingSet, load_config_from_yaml

config = load_config_from_yaml("my_run.yaml")  # the file itself is not changed
ts = TrainingSet.create(config, conn)
ts.annotate()
```

!!! tip "Typos are errors"
    Unknown keys are refused when the file is loaded, and keys from older versions name
    their replacement (for example `workflow.read_only_mode` → `storage: local`), so a
    misspelt setting never goes unnoticed.

Notebook: [annotate from YAML (marimo)](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/blob/main/notebooks/marimo/annotate-from-yaml.py)

## Share or archive a set (RO-Crate)

```python
ts.describe(license="CC-BY-4.0")  # or CC0-1.0; nobody chooses it for you
ts.write_ro_crate()  # writes a copy for others into ts.shared_dir()
```

In the app: **For publication** at the top of a set, then *Save and make the copy*. It is
made while you work on, and *Open folder* shows it.

Annotators are called "annotator 1", "annotator 2" and so on, unless a person chose to be
named with `ts.name_me(...)` or in the app under **For publication**. Login names and paths
on your computer or server never go into the copy, and session notes only after
`ts.share_notes(True)`; what you typed yourself (descriptions, reasons, well conditions)
goes in as you wrote it.

The copy is a folder of its own with the images, the masks, `config.yaml`,
`tracking_table.csv`, `history.csv` (who drew, changed and checked what, under the same
public names; the replaced outlines themselves stay in your own set), `candidates.csv` and
the records of the trained models. The set is also written as two
[Bioimage Annotation Schema](https://github.com/Leiden-Cell-Observatory/bioimage-annotation-schema)
documents, `annotation-set.yaml` (the description, sessions and normalisation) and
`annotation-records.csv` (one record per unit), both checked against the schema. The
crate then describes the folder as an [RO-Crate](https://www.researchobject.org/ro-crate/)
(1.1), the JSON-LD format repositories and workflow tools such as WorkflowHub and Galaxy
read. It lists the config, the tracking table, every annotated image and mask with its
pixel digest (and ISCC code with the `provenance` extra), the source images by URI
(local OME-Zarr stores by name only, never their path), and every session as an action
with who, when and which model, and the trained models with their scores (not their
weights). Zip the folder and it is a self-describing dataset; share this folder, not the
set's own. Images and masks carry their pixel size.

## Check how the images were chosen

```python
print(ts.check_choice().words)  # makes the choice again and compares
```

`candidates.csv` lists every image the set was chosen from, with its well, conditions and,
where it applies, why it was left out. With the seed in `config.yaml` that is enough to make
the choice again, also when images were added to or deleted from the dataset or plate since.
On a copy somebody sent you, without OMERO:

```python
from omero_annotate_ai.candidates import check_folder

print(check_folder("nuclei_shared").words)
```

`config.yaml` says which version made the set (`created_with`: version, commit and
`planner`, the number of the way of choosing).

## Describe a set for ML tools (Croissant, bioimage.io)

```python
ts.write_croissant()  # writes croissant.json into ts.shared_dir()
ts.write_bioimageio_dataset()  # writes rdf.yaml into ts.shared_dir()
```

[Croissant](https://mlcommons.org/croissant/) is the MLCommons dataset format that ML
frameworks and dataset hubs load: `croissant.json` lists the masks and image regions of
the annotated units with their split, classes and sessions. `rdf.yaml` describes the set
as a [bioimage.io](https://bioimage.io) dataset, so a model trained on it can point to it.
Both make the same copy as `ts.write_ro_crate()`, with the schema documents.

They describe a published set, so they need what a reader of the dataset needs:
`license`, `description`, `authors` and `url` (where the set is published) for both, and for
bioimage.io also `keywords` and a paper with a DOI under `study.publications`. When one
is missing they raise `CroissantNotReady` or `BioimageioNotReady` naming it; see
[schema sections](../configuration.md#schema-sections).

## Check progress

```python
from omero_annotate_ai.rows import rows_to_frame
from omero_annotate_ai.trainingset import summarize

print(summarize(ts.table_id, conn).progress)  # per split: (annotated, total), read-only
todo = [row for row in ts.units() if not row.processed]
df = rows_to_frame(ts.units())  # one row per unit, as a pandas table
```
