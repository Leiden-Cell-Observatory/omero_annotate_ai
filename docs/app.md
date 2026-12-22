# The desktop app

*OMERO Annotate* is [napari](https://napari.org) with one panel at the right. In five steps you
label objects in images from OMERO, train a model on your labels, and let it label all images of
the dataset or plate. [Install it](installation.md#install-the-desktop-app) and start
*OMERO Annotate* from the menu of your computer. You do not need Python.

```mermaid
flowchart LR
  I["<b>1 Images</b><br/>Choose a dataset or plate,<br/>which channel, how many images"]
  L["<b>2 Label</b><br/>Label the objects:<br/>click, box or draw,<br/>or let a model do it and correct it"]
  T["<b>3 Train</b><br/>The model learns from<br/>your labels"]
  R["<b>4 Run on all images</b><br/>The model labels<br/>the whole dataset or plate"]
  E["<b>5 Export</b><br/>Measurements, or a copy<br/>to share"]
  I -- "about 18 images" --> L
  L -- "images with labels" --> T
  T -- "model + score on<br/>your test images" --> R
  R -- "labels of<br/>all images" --> E
  T -. "label more images,<br/>with this model" .-> L
  R -. "wrong labels:<br/>correct them" .-> L
```

Click a step to open it. Each step has its own colour: the heading of the open step, the box that
says what to do there, and the button that usually comes next. A tick on a heading means that step
is done. **?** at the top opens this page at the step you are in. The image is always in napari
itself, so contrast, zoom and the layer list work as you know them.

Do you already work in napari? The same panel is in its menu, *Plugins → OMERO Annotate*, after
`pip install "omero-annotate-ai[app]"` in the environment of your napari (0.10). It adds its own
layers and leaves yours alone; hide it from napari's *Window* menu. It uses the models that are
installed in that environment (micro-SAM, Cellpose, StarDist), or those of an installed app when
`OMERO_ANNOTATE_ENVS` names its `envs` folder.

The pictures on this page show made-up images.

## 1 Images

![Step 1: a new training set from a plate](images/app_images.webp)

*Log in to OMERO*, then open a training set from the list or press *New training set*. A
**training set** is a small selection of your images, with the labels you make in them.

1. Pick a dataset or plate. *Owner* starts at *Me*: change it to see the data of colleagues.
2. Choose the *Channel to label*. For a z-stack, also choose how it becomes one flat image.
3. Choose how many images to label. The app suggests 18 and needs at least 7. Step 3 can add
   more later.
4. Press *Make training set*.

The images are picked at random. For a plate there are some of each condition, such as the
drug, if OMERO has these with the wells. About one in six is set apart to test the model: it is
not trained with those, so they show how it does on images it has not seen.

*More options* has what most labs can leave as it is:

| Option | What it does |
|---|---|
| *To train with*, *To check training*, *To test with* | Divide the images yourself |
| *Label parts of large images* | Label one or more squares of each image, at random places, instead of the whole image. In steps 2 and 3 each part counts as an image; step 4 runs on whole images |
| *Other channels to look at* | Which channels you can switch on in napari while labelling. The model is not trained with them |
| *Blind* | Step 2 calls the images *Image 1*, *Image 2* and so on, in random order, without their condition, well or name. Steps 3 to 5 show these. It is recorded with the training set |

## 2 Label

![Step 2: some nuclei have a label](images/app_label.webp)

A **label** is the area of one object, as in a label image in Fiji: every object has its own
number, shown as a colour. Label every object in the image, because the model learns that whatever
has no label is background.

```mermaid
flowchart TB
  A["Click an image in the list<br/>(or Save and next)"] --> B["Image and labels<br/>open in napari"]
  B --> C{"How do you<br/>label?"}
  C -- "Click, Box,<br/>Lasso or Line" --> S["micro-SAM labels<br/>that object"]
  C -- "Draw" --> N["brush, polygon and eraser<br/>of napari"]
  C -- "Label all objects" --> F["A model adds labels<br/>where there are none"]
  S --> L["Labels layer<br/>(Ctrl+Z undoes any of these)"]
  N --> L
  F --> L
  L -- "more to do" --> C
  L -- "<b>Save and next</b>" --> D["1. written to this computer<br/>2. sent to OMERO in the background"]
  D --> A
```

| To | Do this |
|---|---|
| Label an object | *Click*, then click on the object; or *Box*, then draw a box around it |
| Label an object that touches others | *Lasso*, then draw closely around it: micro-SAM follows its edge. Drawn loosely, a box works better |
| Label a long or thin object | *Line*, then draw a line along it |
| Add what is missing | ++shift++ and click on it (with *Line*: draw over it). A green point shows it |
| Take away what is too much | ++ctrl++ and click on it. A red point shows it |
| Remove a label | Click on it, then ++delete++ |
| Draw or correct by hand | *Draw*: the brush, the eraser, or the polygon (double-click to finish it) at the top left. Press ++m++ before the next object |
| Let a model label the whole image | Choose it in the list, press *Label all objects*, then correct what is wrong |
| Find out which model is best | *Compare models*, see below |
| Change the settings of a model | ⚙, see below |
| Undo | ++ctrl+z++ |
| See only the edges of the labels | *contour* at the top left: 1 or more |
| See another channel | Click the eye of its layer |
| Save, and open the next image | *Save and next*, or ++enter++ |
| Leave an image for later | *Skip* |
| Leave out an image that is out of focus | *Exclude* |

Click an image in the list to open it, also to correct labels that were saved before. A click on
a heading sorts the list. When you leave an image with labels that are not saved, the app asks
whether to save them.

The box under the heading names the keys that help with the tool you chose.

**⚙** shows the settings of the model in the list. For micro-SAM these are:

| Setting | What it does |
|---|---|
| *For one object* | Which micro-SAM answers *Click*, *Box*, *Lasso* and *Line*. For light microscopy four sizes: larger ones are slower and often more exact. Two for electron microscopy (mitochondria, nuclei), and four for everyday pictures, to try when nothing else fits |
| *Version* | The same choice for *Label all objects*: light microscopy or electron microscopy |
| *Method* | *Standard*; *Thorough*, which asks about every object, slower and often better where objects touch; *Tightly packed objects*, for tissue. The last one is not there for the electron microscopy models |
| *Object threshold*, *Smallest object* | 0 leaves it to the model. Raise the first when background gets labels; raise the second to drop specks |

**Compare models** runs every model you tick on the image that is open: Cellpose, StarDist,
micro-SAM, and the models you trained in step 3. Each result is a layer of its own, with edges in
the colour of the dot beside the model. The table counts the objects of each model and, if you
labelled some objects yourself, how many of those it found. *Use these labels* puts the result in your labels and chooses that model
for the next images. Until then nothing changes.

![Several models on one image](images/app_compare.webp)

If *Add micro-SAM* is shown, the model is not on this computer yet. The button opens a window where
you can add it.

## 3 Train

![Step 3: a test image with what the model found and missed](images/app_train.webp)

1. Choose the *Model*: Cellpose 4, Cellpose 3 or micro-SAM. *Start from* is the version that is
   trained further; it can also be a model you trained before.
2. Look at the list: it says which images the model learns from, which ones check it during the
   training, and which ones test it afterwards. Click on one to see its labels. If there are too
   few, a button opens the ones that are missing. Label at least 3 test images, or the test says
   little.
3. Press *Train*. *Rounds* is how often the model goes over your images; the number that is there
   is a good start.

While it trains you see how far it is, how long it still takes, and a curve of how wrong the model
is. Both lines should go down. When the line of the images that check it goes up again, more
rounds do not help.

![Step 3 while a model is trained](images/app_training.webp)

Training needs an NVIDIA graphics card, or it takes hours. Without one, only the parts of
micro-SAM that need little memory are trained. You can also open the training set in
the app on another computer that has one, and train there. Stay in this step while it trains:
going to another step stops the training, after a question.

**Reading the result.** The model is tried on your test images. An object counts as found when the
label of the model and yours overlap by at least half (intersection over union). Click a test
image to see it: green is found, red is missed, yellow is extra, where you have no label.
Sometimes the model is right and a label was forgotten.

- *Training helped* or *made no clear difference* compares with the model it started from.
- *Expect it to miss 8 to 19 of every 100 objects* is a range, because a few images cannot say it
  exactly. With more test images it gets narrower.
- **Read it when a condition is named.** The model does worse there. If it misses more objects in
  treated wells, their counts come out too low, and that looks like an effect of the treatment. When
  no condition is named, there can still be a difference that the test images do not show.

Not good enough? *Label more images with this model* opens images of the training set that have no labels yet,
those of the weakest condition first; when all are labelled, it adds 6 images of the same dataset
or plate. The model you just trained is then chosen in step 2, so you only correct what it gets
wrong. *Train another model* trains again, with more images or another model. The table keeps all
of them next to each other, tested on the same images. Click on one to see its result.

## 4 Run on all images

![Step 4: an image that the model labelled](images/app_run.webp)

All images of the dataset or plate are in the list, and the first is shown. ✓ is an image that a
person labelled.

**Try the model first.** Choose an image without ✓ and press *Try on this image*: you see what the
model finds there. Nothing is saved. Do this for a few images of each condition. With more than one
trained model, choose one above the list; the newest is chosen to begin with.

*Run on all images* then labels every image. The images you labelled yourself keep your labels.
Each image is shown when it is done; click on another one to look at that, and tick *Show each
image when it is done* to follow the run again. You can work in other steps meanwhile. *Stop*
keeps what is done. Every model has its own results: choose another model to see those.

Then look through the list. Click on the heading *Labels* to sort: images with no labels, or far
more than others, are the first to check. *Correct this image* opens one in step 2.

**Correct as the last thing you do.** The model does not learn from what you correct here, and a
newer model starts again with all images. If many images are wrong, label more images in the
training set and train again instead.

## 5 Export

![Step 5: labels and measurements saved](images/app_export.webp){ width="340" }

The table shows how many objects each condition has. Two buttons make a folder:

- **Save labels and measurements** is for your analysis. It saves all images with labels:

    | File | What is in it |
    |---|---|
    | `labels/` | A label image per image, for Fiji, napari or CellProfiler |
    | `objects.csv` | A row per object: its image, well and condition, area, mean intensity in every channel, position |
    | `images.csv` | A row per image: the number of objects, also when there are none, and their mean area |
    | `README.txt` | What each column is, and who or which model made the labels |

    In both tables `checked_by_person` is `yes` where a person made or checked the labels. No
    background is subtracted from the intensities. Of a projected z-stack, the channel you labelled
    is measured as you saw it, the other channels in their maximum projection.
- **Make a copy to share** asks for a title, authors and a licence, and makes a folder for an archive
  such as Zenodo or the BioImage Archive. It has the images you labelled in the training set, not
  the other images the model labelled. People are in it as a number, unless they enter their name.

## Working with several people

Everybody in a *read-write* group of OMERO can label in the same training set at the same time.
Nobody gets an image that a colleague has open. In other groups you can at most look at the labels of
colleagues. To change group or user, click your user name at the top of the panel; the menu
says what each group allows.

If two people do change the same image, the labels saved first stay, and the other ones are kept in
a file on the computer of who made them. The app says so. Labels that were replaced are
[kept as well](concepts.md#who-drew-what-and-earlier-outlines).

## When something fails

**The connection.** Go on labelling. *Save and next* writes to your computer first, and the app
keeps trying to send the labels to OMERO. The line below the list says how many images are not on
OMERO yet. If your login has ended, the app asks you to log in again.

**The app or the computer.** Start the app and open the training set again, on the same computer:
what you saved and was not on OMERO yet is sent now. Only labels you had not saved
are lost. A run on all images can go on where it was: press *Continue*. A training starts again
from the beginning.

**A message you do not understand.** *Copy details* copies what the person who looks after the app
needs to know. See also [Troubleshooting](troubleshooting.md).

## Where the files are

| Where | What |
|---|---|
| OMERO, on each image | The labels, as a file and as ROIs you can see in OMERO.web |
| OMERO, on the dataset or plate | The table of the training set, with the trained models |
| `omero_annotate_ai` in your home folder | A folder per training set with a copy of its images, labels and models |
| `exports` in that folder | Copies to share |

A set made in the app is the same as one made in a notebook:
`TrainingSet.open(table_id, conn)` opens it in Python. [Local folders](concepts.md#local-folders)
lists every file, and how to choose another folder.

## What the app does not do

- Label in 3D or follow objects over time. For volumes use [the notebooks](notebooks.md).
- Sort objects into classes, as micro-SAM's object classifier does. Every label is one object.
- Train on more than one channel. Use [the command line](training-data-format.md).
- Send images anywhere but to your own OMERO. The models run on your computer.
