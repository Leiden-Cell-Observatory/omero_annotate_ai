# Train a model in the app

*Train* on the page of a set teaches Cellpose 4 your outlines and tells you how well it does.

**What it needs.** At least 5 outlined images to learn from and 1 to steer. Outline test images
too, 3 or more: the model never learns from them, so they show how it does on new images. It does
not learn from the images to steer either; Cellpose only writes down how it does on them. The page
says before and after how many images do what. Sets with 3D outlines or more than one training
channel cannot be trained on in the app; use [the command line](training-data-format.md) for those.

**Where it runs.** On an NVIDIA graphics card. Without one, or with a card that gave wrong results
when the models were installed, *Train here anyway, slowly* uses the processor. A Mac's own
graphics chip is not used for training. If Cellpose 4 is not installed, the page offers to add it.

**While it trains.** The time left shows after the first minutes. *Stop* asks first: a training
that is stopped keeps no model.

## On another computer

If that computer has the app, open the set there and press *Train*: outlines and model are on
OMERO. For a Linux computer or a cluster, *Make a training folder* writes the images, a script and
its code to a folder. The page lists the commands to copy the folder, train, and copy the result
back. On a cluster where Slurm hands out the computers, the script is also a job:

```bash
bash train.sh install   # once per computer: PyTorch, Cellpose and the model to start from
bash train.sh           # train on this computer
sbatch train.sh         # or as a job
```

`install` needs Python 3.11 or newer and the internet. Many clusters want a partition or an
account: add `#SBATCH --partition=...` at the top of the script. *Take the model back* checks that
the model arrived complete, tests it on your computer and keeps it with the set.

## Reading the result

> On 5 test images: 83 of 91 objects found; 6 drawn, but not there.

An object is found when the outline of the model overlaps yours by at least half (intersection
over union). The same images are also given, with the same settings, to the model as it was
before training. *Would more images help?* trains a second model on half of the images, with as
many steps: if the full one does clearly better, more outlines will probably help again.

A model can do worse under one condition than under the others. If it misses more objects in
treated wells, its counts there come out too low, and that can look like an effect of the
treatment. The page names that condition with the numbers, says whether counts come out too low or
too high when the test images show it, and offers more images of that condition to outline. The
same sentence stands above the table of [a run on all images](run-on-all-images.md), in the message
of *Save for CellProfiler* and in its `methods.txt`, until a person has checked those outlines. A
copy of that set for others (RO-Crate, Croissant, BioImage Archive) always says it, under `notes`.

A condition is named only when chance hardly explains the difference, corrected for the number of
comparisons, and when it stays without any single one of its test images. That takes at least 2
test images of the condition, and usually more. No warning does not mean that there is no
difference.

The page only says that one score is better than another when chance hardly explains the
difference (Fisher's exact test, p < 0.05). The range of objects to expect to be missed is a 95%
interval. Both treat objects as independent; objects of one image resemble each other, so the real
uncertainty is larger, most of all with few test images.

Below the score are the test images with the most mistakes: missed objects are filled, and
outlines where no person drew an object are dashed. Click one to open the image there. You may
find that the model is right and the outline is not.

A model that finds nothing, not even in images it learned from, is called broken. Train again,
on another computer if possible. A model that finds none of the objects cannot be run from this
page, nor can one that does worse than before training.

## Where the model is

In `models` in the folder of the set and, for a set on OMERO, attached to its table, so everybody
who opens the set can use it. The file next to it with the same name and `.json` records which
images it learned from, their digests, all settings and versions, and the scores.
