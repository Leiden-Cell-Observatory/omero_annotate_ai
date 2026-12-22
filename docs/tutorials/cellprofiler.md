# Measure your outlines in CellProfiler

Save a training set as a folder that [CellProfiler](https://cellprofiler.org/) reads with its
**LoadData** module: the images, your outlines as label images, and one CSV that ties them
together.

## Save the folder

In the app, press *Save for CellProfiler* on the page of a set and choose where. It makes a new
folder there, named after the set. Or in Python:

```python
from pathlib import Path

from omero_annotate_ai.processing.cellprofiler import save_for_cellprofiler

# ts is an open TrainingSet, see "Resume or repeat a run"
save_for_cellprofiler(ts, Path("organoids_for_cellprofiler"))
```

Every outlined image is saved; images you left out and images not yet outlined are not, and the
app says how many are missing. A set to train on holds only the images chosen for that: to measure
a whole plate, [run a model on all images](../run-on-all-images.md) first and save that set.
Outlines drawn by a colleague are fetched from OMERO. Saving into the same folder again
replaces the files.

| File | What it is |
|---|---|
| `<annotation_id>_<channel>.tif` | One channel of one image, at its own bit depth |
| `<annotation_id>_objects.tif` | The outlines: 16-bit, 0 is background, objects numbered 1, 2, 3, ... |
| `load_data.csv` | One line per image |
| `outlines_01.png`, ... | 30 images per page with their outlines, in the order of the CSV |
| `methods.txt` | Sentences for your methods section: how many objects and images, who or which model outlined them, what was checked, what was left out, and under which condition the model does worse |

Look through the `outlines` pages before you measure: a missed or wrong outline shows at a
glance. Images nobody checked say so under the picture.

`<annotation_id>` is unique per image, so two images with the same name do not overwrite
each other.

A projected set saves projected images: the channel you drew on as you saw it, the other
fluorescence channels as their brightest (maximum) projection.

### Columns of `load_data.csv`

| Column | Contents |
|---|---|
| `Image_FileName_<channel>`, `Image_PathName_<channel>` | Each channel's file |
| `Image_ObjectsFileName_<objects>`, `Image_ObjectsPathName_<objects>` | The outlines |
| `Metadata_Image`, `Metadata_Plate`, `Metadata_Well` | Where the image comes from |
| `Metadata_Checked` | `yes`: a person drew, corrected or accepted these outlines, also when accepted from the small picture of [*Check at a glance*](../run-on-all-images.md#what-checked-means). `no`: only a model did |
| `Metadata_<key>` | One per key of the wells' key-value annotations, for example the treatment |

`<channel>` is the channel's name in OMERO, with only letters, digits and `_` kept
(`BF (10x)` becomes `BF_10x`). `<objects>` is the set's first class, or `Objects`.

## Load it in CellProfiler

1. Start a new pipeline. Add **LoadData** (under *File Processing*) as the first module.
   The four input modules at the top (Images, Metadata, NamesAndTypes, Groups) stay empty.
2. In LoadData, choose your folder as *Input data file location* and `load_data.csv` as
   *Name of the file*.
3. Keep *Load images based on this data?* on. The channels and the outlines now appear by
   name in the other modules.
4. Add **MeasureObjectIntensity**: pick the channels as images and the outlines as objects.
   Add **MeasureObjectSizeShape** for area and shape.
5. Add **ExportToSpreadsheet**. The `Metadata_` columns are in its per-image table.

The paths in the CSV are absolute. If you move the folder, save it again.

## Things to know

- LoadData reads flat images, so a set that outlines z-stacks (not projected) cannot be
  saved.
- CellProfiler gives each pixel value in `_objects.tif` one object, and takes the lowest
  value as background. An image with no background pixel at all would lose one object.
