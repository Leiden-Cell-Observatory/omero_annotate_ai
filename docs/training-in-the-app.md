# Train a model in the app

*Train* on the page of a set teaches Cellpose 4 your outlines and tells you how well it does.

**What it needs.** At least 5 outlined images to learn from and 1 to check itself with. Outline
test images too, 3 or more: the model never learns from them, so they show how it does on new
images. Sets with 3D outlines or more than one training channel cannot be trained on in the app;
use [the command line](training-data-format.md) for those.

**Where it runs.** On an NVIDIA graphics card. Without one, or with a card that gave wrong results
when the models were installed, *Train here anyway, slowly* uses the processor. A Mac's own
graphics chip is not used for training.

## On another computer

If that computer has the app, open the set there and press *Train*: outlines and model are on
OMERO. For a Linux computer or a cluster, *Make a training folder* writes the images, a script and
its code to a folder. The page lists the commands to copy the folder, train, and copy the result
back. The script is also a Slurm job:

```bash
bash train.sh install   # once per computer: PyTorch, Cellpose and the model to start from
bash train.sh           # train on this computer
sbatch train.sh         # or as a job
```

`install` needs Python 3.11 or newer and the internet. Many clusters want a partition or an
account: add `#SBATCH --partition=...` at the top of the script. *Take the model back* checks that
the model arrived complete, tests it on your computer and keeps it with the set.

## Reading the result

> On 5 test images: 83 of 91 objects found, 6 found that are not there.

An object is found when the outline of the model overlaps yours by at least half (intersection
over union). The same images are also given, with the same settings, to the model as it was
before training. *Would more images help?* trains a second model on half of the images, with as
many steps: if the full one does clearly better, more outlines will probably help again.

The page only says that one score is better than another when chance hardly explains the
difference (Fisher's exact test, p < 0.05). The range of objects to expect to be missed is a 95%
interval. Both treat objects as independent; objects of one image resemble each other, so the real
uncertainty is larger, most of all with few test images.

Below the score are the test images with the most mistakes: missed objects are filled, and
outlines where no person drew an object are dashed. Click one to open the image there. You may
find that the model is right and the outline is not.

A model that finds nothing, not even in images it learned from, is called broken. Train again,
on another computer if possible.

## Where the model is

In `models` in the folder of the set and, for a set on OMERO, attached to its table, so everybody
who opens the set can use it. The file next to it with the same name and `.json` records which
images it learned from, their digests, all settings and versions, and the scores.
