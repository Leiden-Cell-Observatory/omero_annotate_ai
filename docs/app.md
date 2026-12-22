# The desktop app

*OMERO Annotate* is this package as a program with one window: outline objects in images from
OMERO, train a model on your outlines, run it on the whole plate, and take the result to
CellProfiler. No Python needed. [Install it](installation.md#install-the-desktop-app) and start
*OMERO Annotate* from the menu of your computer.

![Five nuclei outlined with a click each, and twelve more suggested](images/app_outline.webp)
<small>Five nuclei clicked, twelve others suggested (dashed). Micro-SAM on a computer without a
graphics card. Image: `cells3d` from scikit-image, Allen Institute for Cell Science.</small>

## 1. Log in and make a set

The start page lists your sets, on OMERO and on this computer. *New set* asks which dataset or
plate, how many images to outline by hand, and what you draw on.

![New set](images/app_new_set.webp)

- **The images are picked at random and spread over your conditions**, such as the treatment on
  the plate map. The dots show which wells. No well is used both to learn from and to test.
- **Some images are set aside.** The model never learns from them, so they show how it does on
  images it has not seen.
- **A stack becomes one image to draw on.** Click the version in which you see your objects best.
- **What counts as an object** (under *More options*): write the rule down once, for everybody who
  outlines in this set. It is shown again while outlining (++w++).

## 2. Outline

Point at an object, see its outline, click to keep it. After three objects, others like them are
suggested with dashes: ++f++ keeps them all, a right click removes one. ++n++ accepts the image and
shows the next.

| Key | |
|---|---|
| ++b++, ++e++ | Brush and erase, to correct an outline |
| drag, ++alt++ + click | Outline what is in the box; cut a part out of an object |
| ++c++ | Let Cellpose or StarDist find objects; the arrow next to it changes the model |
| ++l++ | Go to a place where your outlines contradict each other, such as a forgotten object |
| ++shift+n++ | Skip; the menu next to it leaves an image out for good, or shows earlier outlines |
| ++question++ | All keys |

Every accepted image is saved on this computer first and then on OMERO. If the connection is lost
you can go on: the app keeps trying, and says how many images are not on OMERO yet. If your login
has ended it asks you to log in again, and then uploads them.

What you accepted is not lost, also when the app or the computer stops: it is uploaded, as your
work, when the set is opened again on this computer. If a colleague changed the image in the
meantime theirs stays, the app tells you, and yours is under *Who drew this, and earlier
outlines*. Not safe are outlines you did not accept yet, and outlines not uploaded yet when the
disk fails or the folder of the set is deleted.

## 3. With several people

![Overview of a set: progress by compound and by person](images/app_overview.webp)

Everybody in a read-write group of OMERO can outline in the same set at the same time; nobody gets
an image that somebody else has open. The overview shows how far each condition is, who did what,
and the notes people left. It warns when different people outlined different conditions, because a
difference between those can then be a difference between people. Your name at the top right
switches the account or the OMERO group.

*Check outlines of others* goes through a colleague's images. Nothing is overwritten: the set
[remembers](concepts.md#who-drew-what-and-earlier-outlines) who drew, changed and checked every
image, and earlier outlines can be brought back.

## 4. Look at everything: Explore

![Explore: all objects of a set with their measurements](images/app_explore.webp)

All images of a set on one wall, or all its objects, by condition, person or date. Drag over a
histogram to see only those objects: the smallest, or those with dents. *Images stand out* finds
images with far fewer or more objects than others of the same condition. Choose some and press
++enter++ to check them.

The measurements are a first look, to find mistakes. Measure in CellProfiler for your results.

## 5. Train, and see how good it is

![Result of a training](images/app_train.webp)

*Train a model* teaches Cellpose 4 your outlines, on an NVIDIA card in this computer, on another
computer or on a cluster. The page then says how many objects of the test images it found, compared
with the model before training, and where it went wrong.
[How to read the result](training-in-the-app.md).

## 6. Run on all images, and check

![After a run: what to look at first](images/app_run.webp)

*Run on all images* outlines the rest of the dataset or plate into a second set, and says which
images to look at first. [What "checked" means](run-on-all-images.md).

## 7. Take it with you

- **Save for CellProfiler** writes images, outlines and a table that CellProfiler reads, and a text
  for your methods section. [Measure in CellProfiler](tutorials/cellprofiler.md).
- **For publication** asks for title, authors and licence, and makes a copy for others in the open
  formats RO-Crate, Croissant and bioimage.io. It has no login names or paths of your computer, and
  names people only if they chose so.
- **In Python:** a set made in the app is the same as one made in a notebook.
  `TrainingSet.open(table_id, conn)` opens it.

## What the app does not do

- Outline in 3D, or follow objects over time. Use [the notebooks](notebooks.md) for volumes.
- Train on more than one channel; see [Train a model in the app](training-in-the-app.md).
- Send images anywhere but to your OMERO. The models run on your computer.
