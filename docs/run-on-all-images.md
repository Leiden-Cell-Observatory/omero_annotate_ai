# Run a model on all images in the app

*Run on all images* on the page of a set lets a trained model outline every image of the set's
dataset or plate, also the ones nobody outlined by hand. You need a model that was trained on
the set.

The outlines go into a second set, named "*your set*, all images", so they never end up in the
training data. Images a person outlined are copied as they are. Another model gets another set:
a difference between two conditions is then never a difference between two models.

## Before the run

From the result of a training, the model you were looking at is chosen; from the set, the newest
one that can be used. The list shows how many objects of the test images each model found. The page
repeats what training did to the model: for a broken model, or one that does worse than before
training, it offers another training first.

The app first tries the model on three images and shows them with their outlines. Look at them:
if they are wrong, more outlines and [a new training](training-in-the-app.md) help more than a run.

| Column | What it counts |
|---|---|
| Images | All images of this condition |
| By the model | Images the model will outline |
| Copied from people | Images already outlined by hand |
| Model learned from | Images the model was trained on. It does better on these than on new ones |
| Model tested on | Images its score comes from. With "none", nobody knows how well it does here |

The time is measured on the three images. Saving on OMERO comes on top, so the time left during
the run is the better number. The model runs with the settings it was tested with; the page says
so when its record does not have them.

## During the run

You can open other sets and pages; a line at the bottom shows how far the run is. If the model is
slow, the run waits while you are outlining. *Stop*, or closing the app, keeps what is done. The
next start offers to go on, and no image is outlined twice. An image the model fails on is listed
and stays open; after three failures in a row the run stops.

## After the run: what to look at first

- **No objects found.** An empty well, an image out of focus, or a model that failed.
- **Far more objects than others with the same condition.** More than the images of
  that condition usually differ, by the rule *Explore* also uses for images that stand out. Often dirt or
  background taken for objects.
- **A condition where the model did worst on the test images.** Shown only when chance hardly
  explains the gap. Fewer or more objects there may be the model, not your treatment. The numbers
  stand above the table with the counts for as long as outlines of that condition are not checked
  ([how it is decided](training-in-the-app.md#reading-the-result)).
- **Drawn at random, to judge the whole run by.** Doubtful images say nothing about the others,
  so 20 images are drawn at random, when the model outlined 40 or more. Once all 20 are checked:

> Of 20 images drawn at random, a person corrected 2. Of every 100 images the model outlined,
> between 2 and 31 are likely to need correcting (95% confidence).

*Check at a glance* shows eight images at a time. Mark the ones that need correcting (click or
++enter++), see one larger with ++space++, and save the others as checked (++ctrl+enter++). *Back*
returns to the sheet before. The marks stay on this computer until those images are corrected or
accepted there at full size: the page says how many there are, and *Correct* opens them. Until then
they count as not checked in the app on this computer and in *Save for CellProfiler*, also when you
saved them as checked before. *One by one* opens each image at full size instead.

## What "checked" means

An image is checked when a person drew its outlines, corrected them, or accepted them. Who did
so and when is in the set's [history](concepts.md#who-drew-what-and-earlier-outlines).
**Accepting from the small picture counts as well**, and is not recorded differently: use
++space++ or *One by one* when small mistakes matter for what you measure.

The list of sets, the overview and this page show how many images nobody has checked. *Save for
CellProfiler* writes it as `Metadata_Checked` in `load_data.csv`: `yes` for checked images, `no`
where only the model outlined them. All outlined images are saved, so filter on this column if you
want to measure checked images only. See [Measure in CellProfiler](tutorials/cellprofiler.md).
