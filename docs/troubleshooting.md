# Troubleshooting

## Installation

**`pip install micro-sam` fails.**
The PyPI package needs Python 3.11 or newer; check with `python --version`. If it still
fails, install micro-SAM from conda-forge instead (`pixi add micro_sam` or
`conda install -c conda-forge micro_sam`), then `pip install omero-annotate-ai`.

**`zeroc-ice` fails to build with pip.**
Use pixi or conda, which provide ready-made builds. With plain pip, install a wheel for
your platform from Glencoe Software first:
[Linux](https://github.com/glencoesoftware/zeroc-ice-py-linux-x86_64/releases) ·
[Windows](https://github.com/glencoesoftware/zeroc-ice-py-win-x86_64/releases) ·
[macOS](https://github.com/glencoesoftware/zeroc-ice-py-macos-universal2/releases).

**The desktop app says "Images cannot be drawn on this screen".**
It needs OpenGL 2.1. On Windows the app brings its own when the graphics driver has none, so
this is mostly seen on Linux over a remote desktop: install Mesa (`libgl1`, `libegl1`), or work
at the computer itself.

**The widgets do not appear in Jupyter.**
Use JupyterLab 4 or Notebook 7 with `ipywidgets` 8 installed in the same environment
(`pixi add ipywidgets`). Restart the kernel after installing. The Jupyter widgets do not
work in marimo; use the marimo notebooks there.

## Connecting

**The connection widget says it cannot connect.**
Check the server address in OMERO.insight or with your OMERO admin. Websocket addresses
(`ws://…/omero-ws` or `wss://…`) work through most firewalls; the classic port 4064 is
often blocked outside the institute network.

**The app says "nobody can check who this server is".**
The server shows a certificate that no authority signed (OMERO makes its own by default), or
none. The app remembers the certificate at your first login and sends nothing when another one
shows up later, so only that first login has to be on a network you trust. An administrator can
make the line go away with a signed certificate.

**The app says the server "does not show the certificate it had before".**
Nothing was sent. Ask the administrator whether the certificate was replaced, and compare the
SHA-256 in the message (`openssl x509 -noout -fingerprint -sha256` on the server). Then click
*Accept the new certificate* and log in.

**My password is not remembered.**
By design: omero-annotate-ai never stores passwords. Tick *Stay logged in on this
computer* when you log in: a token is saved instead, and next time you pick the server
(marked *saved login*) and click *Connect* without a password. Within one run a dropped connection is restored
without asking again. You can also log in with a *session key* (e.g. from OMERO.web).

**My saved login stopped working.**
A token ends after 7 days without use, or when the server ends it (an administrator,
or a server restart on some setups). Log in with your password once more (with *Stay
logged in*) to save a new one. *Forget*, and *Log out* in the desktop app, remove a token and end it on the server.

**"The connection to OMERO was lost and its session has ended".**
The connection dropped and could not be restored: usually a session-key login whose
session expired (servers end idle sessions after some minutes). Connect again; work
saved so far is kept, and an interrupted session is picked up when you open the set.

## Annotating

**No napari window opens, or the kernel crashes when it should.**
napari needs a graphical desktop. On a remote machine, run Jupyter from inside a remote
desktop session (VNC or similar), not via SSH or JupyterHub only.

**The notebook cell keeps running.**
It waits until you close the last napari window of the batch. That is normal.

**The app says "A model is still working on this image".**
Wait for it, or press *Save and next* again to save the labels that are there. A model that stopped
is started again when it is needed.

**The app says "There are labels in the layer ... too".**
Only the layer *Labels* is saved. You drew in a layer you added yourself: draw the object again in
*Labels*, and delete the other layer.

**The app has no button to label more images, or to train.**
A training set has the images that were chosen when it was made. When all are labelled, or there are
fewer than training needs, make a new training set with more images, or add some in Python with
`ts.extend(train_n=10)`.

**micro-SAM is very slow.**
Each image needs an embedding before you can click. Without a graphics card this takes tens of
seconds per image. Use `hvit_t_cells` (the default), switch on patches, and keep batches
small.

**"micro-SAM's notebook annotator needs a SAM2 model".**
With micro-SAM 2 the notebooks (`ts.annotate()`) run SAM2 models only (`hvit_*`, e.g.
`hvit_t_cells`). Set `ai_model.pretrained_from` to one of those, or annotate in the
napari plugin, which also runs SAM1 models such as `vit_b_lm`.

**An upload failed.**
The run carries on with the next unit; the failed one stays unannotated and its error is
in the `error` column of the set's `tracking_table.csv`. Resume the set to try again.

**Resuming says a unit "needs review".**
Sessions skip it, because it has outlines already: of somebody else who works on this computer
and whose upload failed, or uploaded from another computer a moment before yours. Open the set
again when OMERO can be reached; that uploads the first, and takes over the second and keeps
yours in `annotation_output/conflicts/`.

**"This set is open in another window or program".**
The app, a notebook or napari has a session in the same folder. Finish it there (in a notebook
`session.finish()`, or restart the kernel) and open the set again.

**"Nothing can be written into the folder".**
The set opens to look at only. Free some space, or get the right to change the folder (set
`OMERO_ANNOTATE_AI_HOME` to use another one), and open the set again.

**"N units are being annotated elsewhere (skipped)".**
Another computer claimed those units for its current session. They come back when that
session saves or releases them, or after `workflow.claim_hours` (default 6) if it went
quiet. Claims left by your own earlier runs on this computer never block you.

**A mask ended up in `annotation_output/conflicts/`.**
Someone else saved that unit first, so yours was not uploaded. To use yours after all, in Python:
`ts.restore(unit_id, digest)` with a digest from `ts.history.unsaved(unit_id)`. A file that ends
in `.damaged` could not be read, for example after a power cut.

**"Not enough images" when starting.**
`train_n + validate_n + test_n` is larger than the number of images in the container
(after well filtering). Lower the counts or use `segment_all: true`.

## Config files

**A set is "not opened: its table names an image ...".**
An `annotation_id` in the set's OMERO table is not one omero-annotate-ai makes and could be a
path to other files on your computer. Everybody in a read-write group can change the table: ask
the owner of the set what happened.

**Loading my YAML fails with "unknown key" or `RemovedConfigKey`.**
Unknown keys are refused, so a typo never goes unnoticed; check the name against the
[configuration reference](configuration.md). A key from an earlier
version (e.g. `spatial_coverage`, `annotation_methodology`, `training.seed`) is refused
with an error that names its replacement.

**Does running a training set change my YAML file?**
No. A loaded YAML is a template; the set keeps its own `config.yaml` (with sessions and
progress) in its folder under `~/omero_annotate_ai/`.

## Still stuck?

Open an [issue on GitHub](https://github.com/Leiden-Cell-Observatory/omero_annotate_ai/issues)
with the error message, your config (without passwords) and the package version:

```python
from importlib.metadata import version

print(version("omero-annotate-ai"))
```
