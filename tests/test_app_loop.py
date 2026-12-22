"""Going through the images (AnnotateLoop) on the fakes: no accepted outline is lost.

The user is played by :class:`User`: it draws outlines that say which image they
belong to and how often it accepted, so every test can check them against the image.
"""

import contextlib
import errno
import threading
import time

import numpy as np
import pytest
import tifffile

pytest.importorskip("qtpy")

from omero_annotate_ai import claims, trainingset  # noqa: E402
from omero_annotate_ai.app import loop as loop_module  # noqa: E402
from omero_annotate_ai.app.loop import AnnotateLoop  # noqa: E402
from omero_annotate_ai.bundle import (  # noqa: E402
    Accepted,
    mask_path,
    pixel_digest,
    write_mask,
)
from omero_annotate_ai.errors import ConnectionFailed, SessionEnded  # noqa: E402
from omero_annotate_ai.napari_plugin._workers import Worker  # noqa: E402
from tests.fakes import (  # noqa: E402
    Crash,
    FakeOmero,
    annotate,
    create_set,
    image_mask,
    omero_set,
    reopen,
)

pytestmark = pytest.mark.napari

REMOTE = (
    "read_table",
    "write_rows",
    "read_rows",
    "update_cells",
    "read_config",
    "replace_config",
    "upload_label",
    "upload_roi",
    "find_tagged",
    "download_label",
    "delete_objects",
)


class Net(FakeOmero):
    """OMERO behind a network: it can be off, slow, held up, or fail at random -
    before a call reaches the server, or after it (the answer is lost)."""

    online = True
    rng = None  # numpy Generator: calls fail with `chance`
    chance = 0.0
    gate = None  # an Event uploads wait for
    deletes_failed = 0

    def through(self, name, call):
        if not self.online:
            self.deletes_failed += name == "delete_objects"
            raise ConnectionError("network is down")
        if self.gate is not None and name == "upload_label":
            assert self.gate.wait(10)
        # A failed delete leaves a copy the core only reports: not random here.
        flaky = self.rng is not None and name != "delete_objects"
        if flaky and self.rng.random() < self.chance:
            raise ConnectionError(f"lost before {name}")
        value = call()
        if flaky:
            time.sleep(self.rng.random() / 500)
            if self.rng.random() < self.chance:
                raise ConnectionError(f"lost after {name}")
        return value

    def saved(self, ts, annotation_id):
        """The label image the table names for a unit; None if it has none."""
        table = self.tables[ts.table_id].set_index("annotation_id")
        upload = self.labels.get(int(table.loc[annotation_id, "label_id"]))
        return None if upload is None else upload.pixels


def _wire(name):
    real = getattr(FakeOmero, name)

    def call(self, *args, **kwargs):
        return self.through(name, lambda: real(self, *args, **kwargs))

    setattr(Net, name, call)


for _name in REMOTE:
    _wire(_name)


class User:
    """Someone at the screen: sees what the loop shows and draws on it."""

    def __init__(self, qtbot, ts, io, **kwargs):
        self.qtbot, self.ts = qtbot, ts
        self.loop = AnnotateLoop(ts, io, **kwargs)
        self.now = None  # the Shown on screen; None while waiting
        self.seen, self.waits, self.problems, self.counts = [], [], [], []
        self.finished = 0
        self.accepted = {}  # annotation_id: every mask accepted, in order
        self.serial = 0
        self.loop.shown.connect(self._shown)
        self.loop.waiting.connect(self._waiting)
        self.loop.problem.connect(lambda text, _: self.problems.append(text))
        self.loop.unsaved.connect(self.counts.append)
        self.loop.finished.connect(self._finished)

    def _shown(self, shown):
        self.now = shown
        self.seen.append(shown.annotation_id)

    def _waiting(self, text):
        self.now = None
        self.waits.append(text)

    def _finished(self):
        self.now = None
        self.finished += 1

    def start(self):
        self.loop.start()
        self.wait_for_image()
        return self

    def wait_for_image(self):
        self.qtbot.waitUntil(lambda: self.now is not None, timeout=10000)
        return self.now

    def wait_until(self, condition):
        self.qtbot.waitUntil(condition, timeout=10000)

    def wait_saved(self):
        self.wait_until(lambda: self.loop.n_unsaved == 0 and not self.loop._busy)

    def image_number(self):
        return int(self.now.pixels.max())

    def draw(self):
        """Outlines nobody drew before, holding the number of the image on screen."""
        self.serial += 1
        labels = np.zeros(self.now.pixels.shape, np.uint32)
        labels[2:9, 2:9] = self.image_number()
        labels[10:14, 10:14] = 1000 + self.serial
        return labels

    def accept(self, labels=None, **kwargs):
        """Accept (new) outlines on the image on screen; returns its ID and them."""
        shown = self.now
        labels = self.draw() if labels is None else labels
        self.accepted.setdefault(shown.annotation_id, []).append(labels.copy())
        self.loop.accept(labels, **kwargs)
        return shown.annotation_id, self.accepted[shown.annotation_id][-1]

    def go_through(self):
        """Accept every image left."""
        while not self.finished:
            self.wait_until(lambda: self.now is not None or self.finished)
            if self.now is not None:
                self.accept()


@pytest.fixture
def net(monkeypatch):
    """A :class:`Net`; reconnecting fails while it is off, and retries are quick."""
    omero = Net()

    def ensure(conn):
        if not omero.online:
            raise ConnectionFailed("The connection to OMERO was lost.")

    monkeypatch.setattr(trainingset, "ensure_connected", ensure)
    monkeypatch.setattr(loop_module, "RETRY_SECONDS", (0.02,))
    return omero


@pytest.fixture
def io():
    worker = Worker("test-io")
    yield worker
    worker.shutdown()


def make_set(tmp_path, net, n_images=5, storage="omero"):
    config, source, _ = omero_set(tmp_path, n_images=n_images)
    config.storage = storage
    return create_set(config, source, net, tmp_path / "home"), source


@pytest.fixture
def user(qtbot, tmp_path, net, io):
    """A user in front of the first of five images."""
    ts, _ = make_set(tmp_path, net)
    user = User(qtbot, ts, io).start()
    yield user
    if net.gate is not None:
        net.gate.set()
    user.loop.close()


def drain(qtbot, io):
    """Until everything queued on the IO worker has run and was delivered."""
    done = []
    io.run(lambda: None, done.append, done.append)
    qtbot.waitUntil(lambda: bool(done), timeout=20000)


def claimed(net, ts):
    table = net.tables[ts.table_id]
    return set(table.loc[table["claimed_by"] != "", "annotation_id"])


def colleague_saves(net, ts, annotation_id, value=77):
    """Another computer saves a unit, whatever its claim says."""
    table = net.tables[ts.table_id]
    row = next(r for r in ts.rows if r.annotation_id == annotation_id)
    pixels = np.full((16, 16), value, np.uint32)
    label = FakeOmero.upload_label(
        net, None, row.image_id, pixels, tag=ts.upload_tag(annotation_id)
    )
    at = table.index[table["annotation_id"] == annotation_id][0]
    cells = {
        "processed": True,
        "label_id": label,
        "session": 99,
        "mask_digest": pixel_digest(pixels),
        "annotation_type": "segmentation_mask",
        "claimed_by": "",
        "claimed_at": "",
    }
    for name, cell in cells.items():
        table.at[at, name] = cell
    return pixels


def files_of(ts, annotation_id):
    """Every mask of a unit in the set's folder."""
    folder = ts.bundle_dir / "annotation_output"
    return [tifffile.imread(p) for p in folder.rglob(f"{annotation_id}[_@]*.tif")]


def holds(files, labels):
    return any(np.array_equal(f, labels) for f in files)


class TestGoingThrough:
    def test_accept_saves_and_shows_the_next(self, user, net):
        ts, first = user.ts, user.now
        assert first.pixels.shape == (16, 16) and first.labels is None
        assert first.name == f"img{user.image_number()}"

        unit, labels = user.accept()

        assert user.wait_for_image().annotation_id != unit
        user.wait_saved()
        assert np.array_equal(net.saved(ts, unit), labels)
        assert np.array_equal(tifffile.imread(mask_path(ts.bundle_dir, unit)), labels)

    def test_only_batch_size_images_are_claimed(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net, n_images=10)
        user = User(qtbot, ts, io).start()
        user.wait_until(lambda: len(claimed(net, ts)) == 3)
        for _ in range(4):
            user.wait_for_image()
            user.accept()
            user.wait_saved()
            qtbot.wait(20)
            assert len(claimed(net, ts)) == 3
        user.loop.close()

    @pytest.mark.parametrize("batch_size", [0, 1])
    def test_never_claims_every_image(self, qtbot, tmp_path, net, io, batch_size):
        ts, _ = make_set(tmp_path, net)
        user = User(qtbot, ts, io, batch_size=batch_size).start()
        qtbot.wait(50)
        assert len(claimed(net, ts)) == 1
        user.loop.close()

    def test_all_images_once_then_finished(self, user, net):
        user.go_through()
        assert sorted(user.seen) == sorted(r.annotation_id for r in user.ts.rows)
        assert user.finished == 1 and user.loop.n_unsaved == 0
        for unit, (labels,) in user.accepted.items():
            assert np.array_equal(net.saved(user.ts, unit), labels)
        assert set(net.uploads_per_tag().values()) == {(1, 1)}

    def test_next_up_is_the_image_shown_next(self, user):
        user.wait_until(lambda: user.loop.next_up() is not None)
        ahead = user.loop.next_up()
        assert ahead.annotation_id != user.now.annotation_id
        user.accept()
        assert user.now.annotation_id == ahead.annotation_id
        assert user.now.embedding == ahead.embedding
        assert user.now.pixels is ahead.pixels

    def test_prepared_tells_when_there_is_a_next_image(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net)
        user = User(qtbot, ts, io)
        ready = []
        user.loop.prepared.connect(lambda: ready.append(user.loop.next_up()))
        user.start()
        user.wait_until(lambda: len(ready) == 2)
        assert None not in ready
        user.loop.close()

    def test_well_and_condition_are_told(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net)
        for row in ts.rows:
            row.well, row.well_metadata = "B2", {"Drug": "DMSO", "Dose": "0"}
        user = User(qtbot, ts, io).start()
        assert (user.now.well, user.now.condition) == ("B2", "DMSO, 0")
        user.loop.close()

    def test_a_3d_set_is_refused_before_anything_is_claimed(
        self, qtbot, tmp_path, net, io, monkeypatch
    ):
        ts, _ = make_set(tmp_path, net)
        ts._config.sampling.volumetric = True
        user = User(qtbot, ts, io)
        user.loop.start()
        qtbot.wait(20)
        assert "3D" in user.problems[0] and not claimed(net, ts)
        user.loop.close()

    def test_local_set(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net, storage="local")
        user = User(qtbot, ts, io).start()
        user.go_through()
        user.loop.close()
        drain(qtbot, io)
        assert all(r.processed for r in ts.rows)
        for unit, (labels,) in user.accepted.items():
            assert np.array_equal(
                tifffile.imread(mask_path(ts.bundle_dir, unit)), labels
            )

    def test_an_empty_image_is_saved_as_empty(self, user, net):
        unit, _ = user.accept(np.zeros((16, 16), np.uint32))
        user.wait_saved()
        assert not net.saved(user.ts, unit).any()

    def test_the_model_that_proposed_is_recorded(self, user):
        unit, _ = user.accept(segmented_with="cellpose cyto3")
        user.wait_saved()
        row = next(r for r in user.ts.rows if r.annotation_id == unit)
        assert row.segmented_with == "cellpose cyto3"


class TestGoingBack:
    def test_previous_shows_the_saved_outlines_and_unchanged_uploads_nothing(
        self, user, net
    ):
        unit, labels = user.accept()
        user.wait_saved()
        uploads = net.calls["label"]

        user.loop.previous()
        assert user.now.annotation_id == unit
        assert np.array_equal(user.now.labels, labels)
        user.loop.accept(user.now.labels)
        user.wait_saved()

        assert user.now.annotation_id != unit
        assert net.calls["label"] == uploads

    def test_a_correction_replaces_the_upload(self, user, net):
        user.accept()
        user.loop.previous()
        unit, corrected = user.accept()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), corrected)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}

    def test_images_dropped_from_memory_are_read_from_the_folder(
        self, user, monkeypatch
    ):
        monkeypatch.setattr(loop_module, "KEEP_BYTES", 0)
        first, labels = user.accept()
        user.wait_for_image()
        user.accept()
        user.wait_saved()
        user.wait_for_image()
        user.loop.previous()
        user.wait_for_image()
        user.loop.previous()
        user.wait_for_image()
        assert user.now.annotation_id == first
        assert np.array_equal(user.now.labels, labels)
        assert user.image_number() == labels.max(initial=0, where=labels < 1000)

    def test_what_micro_sam_read_does_not_pile_up(self, qtbot, io, user, monkeypatch):
        """14 MB on disk per image: gigabytes in a day, with memory for all of them."""
        monkeypatch.setattr(loop_module, "KEEP_READ", 1)
        scratch = user.loop._embeddings.parent
        crashed = scratch / "s99-revise" / "x.zarr"
        crashed.mkdir(parents=True)
        for _ in range(3):
            user.now.embedding.mkdir()
            user.accept()
            user.wait_for_image()
        user.wait_saved()
        drain(qtbot, io)
        assert len(list(scratch.glob("s*-revise/*.zarr"))) == 2  # and `crashed`
        user.loop.close()
        AnnotateLoop(user.ts, io).start()
        drain(qtbot, io)
        assert not crashed.exists()

    def test_an_edit_of_the_shown_array_changes_nothing_saved(self, user, net):
        """The screen keeps drawing in its own array: the loop has copies."""
        mine = user.draw()
        unit, labels = user.accept(mine)
        mine[:] = 0
        user.loop.previous()
        user.now.labels[:] = 5
        user.loop.skip()
        user.loop.previous()
        assert np.array_equal(user.now.labels, labels)
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), labels)

    def test_what_was_drawn_but_not_accepted_comes_back(self, user, net):
        user.accept()
        here, drawn = user.wait_for_image().annotation_id, user.draw()
        user.loop.previous(drawn)
        user.loop.skip()  # forward again; the accepted image stays as it is
        assert user.now.annotation_id == here
        assert np.array_equal(user.now.labels, drawn)
        assert user.loop.n_unsaved <= 1  # a draft is not saved

    def test_going_back_keeps_the_image_from_colleagues_again(self, user, net):
        unit, _ = user.accept()
        user.wait_saved()
        assert unit not in claimed(net, user.ts)
        user.loop.previous()
        user.wait_until(lambda: unit in claimed(net, user.ts))
        assert user.problems == []

    def test_going_back_tells_when_a_colleague_changes_it(self, user, net):
        unit, _ = user.accept()
        user.wait_saved()
        table = net.tables[user.ts.table_id]
        at = table.index[table["annotation_id"] == unit][0]
        table.loc[at, ["claimed_by", "claimed_at"]] = ["9@ben/other", claims.now()]
        user.loop.previous()
        user.wait_until(lambda: bool(user.problems))
        assert "Somebody else is changing the outlines" in user.problems[0]

    def test_previous_on_the_first_image_stays(self, user):
        shown = user.now
        user.loop.previous()
        assert user.now is shown

    def test_after_the_last_image_too(self, user, net):
        user.go_through()
        user.loop.previous()
        unit, corrected = user.accept()
        user.wait_until(lambda: user.finished == 2)
        assert np.array_equal(net.saved(user.ts, unit), corrected)


class TestSkipAndExclude:
    def test_skipped_images_are_open_again_after_close(
        self, qtbot, tmp_path, net, io, user
    ):
        skipped = []
        while not user.finished:
            user.wait_until(lambda: user.now is not None or user.finished)
            if user.now is not None:
                skipped.append(user.now.annotation_id)
                user.loop.skip()
        assert len(skipped) == 5
        user.loop.close()
        drain(qtbot, io)
        assert not claimed(net, user.ts)
        assert not any(r.processed for r in user.ts.rows)
        again = User(qtbot, user.ts, io).start()
        assert again.now.annotation_id in skipped
        again.loop.close()

    def test_skipping_does_not_hoard_images(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net, n_images=10)
        user = User(qtbot, ts, io).start()
        for _ in range(6):
            user.wait_for_image()
            user.loop.skip()
        user.wait_for_image()
        user.wait_until(lambda: len(claimed(net, ts)) == 3 + loop_module.KEEP_SKIPPED)
        user.loop.close()

    def test_previous_goes_back_to_a_skipped_image(self, user, net):
        skipped, drawn = user.now.annotation_id, user.draw()
        user.loop.skip(drawn)
        user.wait_for_image()
        user.loop.previous()
        assert user.now.annotation_id == skipped
        assert np.array_equal(user.now.labels, drawn)
        unit, labels = user.accept()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), labels)

    def test_excluded_is_done_without_outlines(self, user, net):
        unit = user.now.annotation_id
        user.loop.exclude()
        user.wait_until(lambda: user.now and user.now.annotation_id != unit)
        user.wait_until(
            lambda: next(r for r in user.ts.rows if r.annotation_id == unit).excluded
        )
        assert not net.labels

    def test_accept_after_leaving_out_saves_it(self, user, net):
        user.loop.exclude()
        user.wait_for_image()
        user.loop.previous()
        unit, labels = user.accept()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), labels)

    def test_an_accepted_image_cannot_be_left_out(self, user, net):
        unit, labels = user.accept()
        user.loop.previous()
        user.loop.exclude()
        assert "cannot be left out" in user.problems[-1]
        assert user.now.annotation_id == unit
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), labels)

    def test_leaving_out_is_tried_again_when_the_table_fails(self, user, net):
        net.fail = {"table": net.calls.get("table", 0) + 1}
        unit = user.now.annotation_id
        user.loop.exclude()
        table = net.tables[user.ts.table_id]
        user.wait_until(
            lambda: (
                table.set_index("annotation_id").loc[unit, "annotation_type"]
                == "excluded"
            )
        )
        assert "left out yet" in user.problems[0]
        user.wait_until(lambda: "saved now" in user.problems[-1])


class TestOrderOfKeys:
    """Whatever is pressed while the IO worker is busy."""

    def test_the_next_image_does_not_wait_for_the_upload(self, user, net):
        user.wait_until(lambda: user.loop.next_up() is not None)
        user.wait_until(lambda: not user.loop._busy)
        net.gate = threading.Event()
        first, _ = user.accept()
        assert user.now.annotation_id != first  # at once, the upload is held up
        second, _ = user.accept()
        assert user.now.annotation_id not in (first, second)
        assert user.loop.n_unsaved == 2 and not net.labels
        net.gate.set()
        user.wait_saved()
        assert len(net.labels) == 2

    def test_double_accept_saves_one_image(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net, n_images=5)
        user = User(qtbot, ts, io, batch_size=1).start()
        labels = user.draw()
        unit = user.now.annotation_id
        user.loop.accept(labels)
        assert user.now is None  # the next one is still loading
        user.loop.accept(labels)
        user.loop.accept(labels)
        user.wait_for_image()
        user.wait_saved()
        done = [r.annotation_id for r in ts.rows if r.processed]
        assert done == [unit]
        assert np.array_equal(net.saved(ts, unit), labels)
        user.loop.close()

    def test_nothing_but_previous_works_while_the_next_image_loads(
        self, qtbot, tmp_path, net, io
    ):
        ts, _ = make_set(tmp_path, net)
        user = User(qtbot, ts, io, batch_size=1).start()
        unit, labels = user.accept()
        user.loop.exclude()
        user.loop.skip()
        assert user.now is None
        user.loop.previous()
        assert user.now.annotation_id == unit
        user.wait_until(lambda: user.loop.next_up() is not None)
        assert user.now.annotation_id == unit  # it does not take over the screen
        assert np.array_equal(user.now.labels, labels)
        user.loop.skip()
        assert user.now.annotation_id != unit
        user.loop.close()

    def test_corrections_during_the_first_upload(self, user, net):
        """Accept, back, correct, Accept, twice, while the first upload is held up."""
        net.gate = threading.Event()
        user.accept()
        for _ in range(2):
            user.wait_for_image()
            user.loop.previous()
            unit, last = user.accept()
        assert user.loop.n_unsaved == 1
        net.gate.set()
        user.wait_saved()
        assert len(user.accepted[unit]) == 3
        assert np.array_equal(net.saved(user.ts, unit), last)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}
        assert len(files_of(user.ts, unit)) == 1  # no leftovers in the folder

    def test_skip_during_an_upload_keeps_it(self, user, net):
        net.gate = threading.Event()
        unit, labels = user.accept()
        user.loop.previous()
        user.loop.skip()
        user.loop.skip()
        net.gate.set()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), labels)

    def test_outlines_of_another_size_are_refused(self, user, net):
        shown = user.now
        user.loop.accept(np.ones((8, 8), np.uint32))
        assert user.now is shown and "do not fit" in user.problems[-1]
        assert user.loop.n_unsaved == 0

    def test_a_full_disk_keeps_the_image_on_screen(self, user, net, monkeypatch):
        shown = user.now

        def full(*_):
            raise OSError("No space left on device")

        with monkeypatch.context() as m:
            m.setattr(loop_module, "write_mask", full)
            user.loop.accept(user.draw())
        assert user.now is shown and "disk" in user.problems[-1]
        unit, labels = user.accept()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), labels)


class TestFailures:
    @pytest.mark.parametrize(
        "call", ["label", "label_after", "roi", "roi_after", "table", "cells"]
    )
    def test_a_failed_save_is_told_and_done_again_once(self, user, net, call):
        user.wait_until(lambda: user.loop.next_up() is not None)
        user.wait_until(lambda: not user.loop._busy)
        # "cells" also counts the claims: the next one releases or takes one.
        net.fail = {call: net.calls.get(call, 0) + 1}
        unit, labels = user.accept()
        user.go_through()
        assert user.problems, "nothing was told"
        assert np.array_equal(net.saved(user.ts, unit), labels)
        assert set(net.uploads_per_tag().values()) == {(1, 1)}
        assert "saved now" in user.problems[-1] or "again" in user.problems[-1]
        assert not claimed(net, user.ts)

    @pytest.mark.parametrize("call", ["label", "label_after", "roi", "roi_after"])
    def test_a_newer_accept_after_a_failed_upload(self, user, net, call, monkeypatch):
        """The upload failed halfway; the user corrected the image before it was
        tried again: OMERO gets the correction, and no trace of the first."""
        monkeypatch.setattr(loop_module, "RETRY_SECONDS", (60.0,))
        net.fail = {call: net.calls.get(call, 0) + 1}
        user.accept()
        user.wait_until(lambda: bool(user.problems))
        user.loop.previous()
        unit, last = user.accept()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), last)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}

    @pytest.mark.parametrize("call", ["label", "label_after", "roi", "roi_after"])
    def test_a_failed_correction_is_done_again(self, user, net, call):
        user.accept()
        user.wait_saved()
        net.fail = {call: net.calls.get(call, 0) + 1}
        user.loop.previous()
        unit, corrected = user.accept()
        user.wait_until(lambda: bool(user.problems))
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), corrected)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}
        assert len(files_of(user.ts, unit)) == 1

    def test_a_correction_after_the_table_write_failed(self, user, net, monkeypatch):
        """The table still says the image is open: that is not a colleague's change."""
        monkeypatch.setattr(loop_module, "RETRY_SECONDS", (60.0,))
        net.fail = {"table": net.calls.get("table", 0) + 1}
        user.accept()
        user.wait_until(lambda: bool(user.problems))
        assert "table" in user.problems[0]
        user.loop.previous()
        unit, last = user.accept()
        user.wait_saved()
        assert np.array_equal(net.saved(user.ts, unit), last)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}

    def test_connection_lost_at_accept_then_reopened(
        self, qtbot, tmp_path, net, io, user
    ):
        """Nothing gets through any more: the outlines are on this computer, the user
        is told, and opening the set again uploads them exactly once."""
        ts = user.ts
        user.wait_until(lambda: user.loop.next_up() is not None)
        net.online = False
        accepted = [user.accept(segmented_with="stardist")]
        accepted.append(user.accept())
        for unit, labels in accepted:  # on disk before anything was tried
            assert np.array_equal(
                tifffile.imread(mask_path(ts.bundle_dir, unit)), labels
            )
        user.wait_until(
            lambda: any("safe on this computer" in p for p in user.problems)
        )
        user.loop.close()
        drain(qtbot, io)
        assert "2 images" in " ".join(user.problems)
        assert not net.labels

        net.online = True
        again = reopen(ts, ts.image_source, net)

        assert set(net.uploads_per_tag().values()) == {(1, 1)}
        for unit, labels in accepted:
            assert np.array_equal(net.saved(ts, unit), labels)
        rows = {r.annotation_id: r for r in again.rows}
        assert rows[accepted[0][0]].segmented_with == "stardist"
        assert rows[accepted[0][0]].session == 1  # so it is known who drew it
        assert not claimed(net, ts)
        reopen(ts, ts.image_source, net)
        assert len(net.labels) == 2

    def test_connection_lost_for_a_while(self, user, net):
        user.wait_until(lambda: user.loop.next_up() is not None)
        net.online = False
        user.accept()
        user.accept()
        user.wait_until(lambda: bool(user.problems))
        assert user.loop.n_unsaved == 2
        net.online = True
        user.go_through()
        for unit, (labels,) in user.accepted.items():
            assert np.array_equal(net.saved(user.ts, unit), labels)
        assert user.counts[-1] == 0 and max(user.counts) >= 2

    def test_all_goes_on_at_once_when_omero_answers_again(self, user, net, monkeypatch):
        """However long it was away: a minute of waiting used to be added to that."""
        monkeypatch.setattr(loop_module, "RETRY_SECONDS", (0.05, 60.0))
        user.wait_until(lambda: user.loop.next_up() is not None)
        net.online = False
        while user.now is not None:
            user.accept()
        user.wait_until(lambda: user.loop._failed_loads > 3)
        assert user.loop.saving_fails and user.loop.n_unsaved == len(user.accepted)
        net.online = True
        user.wait_for_image()
        user.wait_saved()
        assert not user.loop.saving_fails

    def test_what_failed_waits_no_longer_than_the_next_success(
        self, user, net, monkeypatch
    ):
        monkeypatch.setattr(loop_module, "RETRY_SECONDS", (60.0,))
        net.fail = {"label": net.calls.get("label", 0) + 1}
        user.accept()
        user.wait_until(lambda: user.loop.saving_fails)
        user.accept()
        user.wait_saved()
        assert len(net.labels) == 2

    @pytest.mark.parametrize("first", [False, True])
    def test_a_login_that_ended_is_said_and_a_new_one_goes_on(
        self, qtbot, tmp_path, net, io, monkeypatch, first
    ):
        """A saved login cannot log in by itself: waiting would not help."""
        monkeypatch.setattr(loop_module, "RETRY_SECONDS", (60.0,))
        new, groups = object(), []

        def ensure(conn):
            if conn is not new:
                raise SessionEnded("its session has ended")

        monkeypatch.setattr(loop_module, "enter_group_of", lambda *a: groups.append(a))
        ts, _ = make_set(tmp_path, net)
        if first:  # it ended before the first image came
            monkeypatch.setattr(trainingset, "ensure_connected", ensure)
            user = User(qtbot, ts, io)
            user.loop.start()
        else:
            user = User(qtbot, ts, io).start()
            user.wait_until(lambda: len(user.loop._images) == 3)
            monkeypatch.setattr(trainingset, "ensure_connected", ensure)
            for _ in range(3):
                user.accept()
        user.wait_until(lambda: user.loop.login_ended)
        if not first:
            assert user.waits[-1] == loop_module.LOGIN_ENDED
            said = [p for p in user.problems if "Log in again" in p]
            assert len(said) == 1 and "safe on this computer" in said[0]
            assert not any("by itself" in p for p in user.problems)
        user.loop.use(new)
        user.wait_for_image()
        user.wait_saved()
        assert ts.conn is new and groups == [(new, ts.table_id)]
        assert not user.loop.login_ended and len(net.labels) == (0 if first else 3)
        user.loop.close()
        drain(qtbot, io)

    def test_a_correction_that_cannot_be_uploaded_is_at_the_next_open(
        self, qtbot, net, io, user
    ):
        unit, first = user.accept()
        user.wait_saved()
        net.online = False
        user.loop.previous()
        _, corrected = user.accept()
        user.loop.close()
        drain(qtbot, io)
        assert "safe on this computer" in " ".join(user.problems)
        assert holds(files_of(user.ts, unit), corrected)
        assert np.array_equal(
            tifffile.imread(mask_path(user.ts.bundle_dir, unit)), first
        )
        net.online = True
        again = reopen(user.ts, user.ts.image_source, net)
        assert np.array_equal(net.saved(again, unit), corrected)
        assert net.uploads_per_tag() == {again.upload_tag(unit): (1, 1)}
        assert [e.action for e in again.history.of(unit)] == ["drawn", "changed"]

    @pytest.mark.parametrize("call", ["label_after", "roi"])
    def test_a_newer_accept_after_half_an_upload_that_cannot_be_sent(
        self, qtbot, net, io, user, call
    ):
        """The first outlines are half on OMERO, the newest only here: opening the
        set again replaces the first by the newest."""
        user.wait_until(lambda: not user.loop._busy)
        net.fail = {call: net.calls.get(call, 0) + 1}
        with pytest.MonkeyPatch.context() as m:
            m.setattr(loop_module, "RETRY_SECONDS", (60.0,))
            user.accept()
            user.wait_until(lambda: bool(user.problems))
            net.online = False
            user.loop.previous()
            unit, last = user.accept()
            user.loop.close()
            drain(qtbot, io)
        assert len(net.labels) == 1  # half of the first attempt
        net.online = True
        reopen(user.ts, user.ts.image_source, net)
        assert np.array_equal(net.saved(user.ts, unit), last)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}
        assert len(files_of(user.ts, unit)) == 1

    @pytest.mark.parametrize("call", [None, "label_after", "roi_after", "table"])
    def test_accepted_after_leaving_out_but_the_connection_is_lost(
        self, qtbot, user, net, io, call
    ):
        """Left out and saved so; then back, outlined, and it cannot be uploaded (or
        only in part): the outlines win when the set is opened again."""
        ts = user.ts
        unit = user.now.annotation_id
        user.loop.exclude()
        user.wait_saved()
        user.wait_until(lambda: user.loop.next_up() and not user.loop._busy)
        user.loop.previous()
        assert user.now.annotation_id == unit
        if call is None:
            net.online = False
        else:
            net.fail = {call: net.calls.get(call, 0) + 1}
        _, labels = user.accept()
        user.wait_until(lambda: bool(user.problems))
        net.online = False
        user.loop.close()
        drain(qtbot, io)
        net.online = True
        again = reopen(ts, ts.image_source, net)
        row = next(r for r in again.rows if r.annotation_id == unit)
        assert row.processed and not row.excluded
        assert np.array_equal(net.saved(again, unit), labels)
        assert net.uploads_per_tag()[ts.upload_tag(unit)] == (1, 1)

    def test_dying_during_an_upload_loses_nothing(self, qtbot, net, io, user):
        """The process is killed: nothing is closed, the set is opened again."""
        user.wait_until(lambda: not user.loop._busy)
        net.crash = {"label_after": net.calls.get("label_after", 0) + 1}
        unit, labels = user.accept()
        user.loop._closed = True  # no close(): it just stops
        drain(qtbot, io)
        reopen(user.ts, user.ts.image_source, net)
        assert np.array_equal(net.saved(user.ts, unit), labels)
        assert net.uploads_per_tag() == {user.ts.upload_tag(unit): (1, 1)}

    def test_a_full_disk_is_not_called_the_connection(
        self, qtbot, net, io, user, monkeypatch
    ):
        user.wait_until(lambda: not user.loop._busy)

        def full(*_args, **_kwargs):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr(user.ts, "prepare_item", full)
        for _ in range(2):  # the next one is here already
            if user.loop._at is not None:
                user.accept()
        user.wait_until(lambda: bool(user.problems))
        assert "could not be loaded" in user.problems[0]
        assert "disk is not full" in user.problems[0]
        assert "OMERO" not in user.problems[0]

    def test_an_image_that_cannot_be_read_does_not_stop_the_others(
        self, qtbot, tmp_path, net, io
    ):
        ts, source = make_set(tmp_path, net, n_images=4)
        lost = source.arrays.pop(1)
        user = User(qtbot, ts, io).start()
        for _ in range(3):
            user.wait_for_image()
            user.accept()
        user.wait_until(lambda: "could not be loaded" in user.waits[-1])
        assert not user.finished  # there is an open image left
        assert "could not be loaded" in user.problems[0]
        source.arrays[1] = lost  # readable again
        user.go_through()
        assert len(user.accepted) == 4
        user.loop.close()

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_a_table_file_that_is_open_elsewhere(
        self, qtbot, tmp_path, net, io, monkeypatch, storage
    ):
        """On Windows a tracking_table.csv open in Excel cannot be replaced."""
        ts, _ = make_set(tmp_path, net, storage=storage)
        user = User(qtbot, ts, io).start()
        user.wait_until(lambda: user.loop.next_up() and not user.loop._busy)
        write, refused = ts.save_local_table, []

        def locked():
            if len(refused) < 3:
                refused.append(1)
                raise PermissionError("tracking_table.csv is in use")
            write()

        monkeypatch.setattr(ts, "save_local_table", locked)
        unit, labels = user.accept()
        user.wait_until(lambda: any("tried again" in p for p in user.problems))
        user.go_through()
        user.loop.close()
        drain(qtbot, io)
        assert len(refused) == 3
        assert np.array_equal(tifffile.imread(mask_path(ts.bundle_dir, unit)), labels)
        assert ts.read_local_table()[unit].processed
        if storage == "omero":
            assert np.array_equal(net.saved(ts, unit), labels)
            assert set(net.uploads_per_tag().values()) == {(1, 1)}

    def test_a_session_that_cannot_start_can_be_started_again(
        self, qtbot, tmp_path, net, io
    ):
        ts, _ = make_set(tmp_path, net)
        net.online = False
        user = User(qtbot, ts, io)
        user.loop.start()
        user.wait_until(lambda: bool(user.problems))
        net.online = True
        user.start()
        user.loop.close()

    def test_outlines_left_by_an_interrupted_run_are_shown(
        self, qtbot, tmp_path, net, io
    ):
        """Opening the set could not save them: they are offered again, not a blank
        image."""
        ts, _ = make_set(tmp_path, net, storage="local")
        left = np.full((16, 16), 9, np.uint32)
        path = mask_path(ts.bundle_dir, ts.rows[0].annotation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_mask(path, left, Accepted(1, made_with="microsam:x"))
        user = User(qtbot, ts, io).start()
        assert np.array_equal(user.now.labels, left)
        assert user.now.made_with == "microsam:x"
        user.loop.close()

    def test_a_crash_before_the_upload_keeps_which_models_took_part(
        self, qtbot, tmp_path, net, io
    ):
        ts, source = make_set(tmp_path, net)
        path = mask_path(ts.bundle_dir, ts.rows[0].annotation_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        write_mask(
            path,
            np.full((16, 16), 9, np.uint32),
            Accepted(1, made_with="microsam:x"),
        )
        row = reopen(ts, source, net).rows[0]
        assert row.processed and row.segmented_with == "microsam:x"


class TestColleagues:
    def test_two_loops_never_show_the_same_image(self, qtbot, tmp_path, net, io):
        ts, source = make_set(tmp_path, net, n_images=9)
        other = reopen(ts, source, net)
        other.home = tmp_path / "other"
        other.conn.getUser.return_value.getName.return_value = "colleague"
        a, b = User(qtbot, ts, io), User(qtbot, other, io)
        a.loop.start(), b.loop.start()
        for turn in range(30):
            person = (a, b)[turn % 2]
            person.wait_until(lambda p=person: p.now is not None or p.finished)
            if person.now is not None:
                person.loop.skip() if turn % 7 == 0 else person.accept()
        assert not set(a.seen) & set(b.seen)
        a.loop.close(), b.loop.close()
        drain(qtbot, io)
        for person in (a, b):
            for unit, (labels,) in person.accepted.items():
                assert np.array_equal(net.saved(ts, unit), labels)

    def test_saved_by_a_colleague_first(self, user, net):
        unit = user.now.annotation_id
        theirs = colleague_saves(net, user.ts, unit)
        _, mine = user.accept()
        user.wait_until(lambda: bool(user.problems))
        assert "another computer first" in user.problems[0]
        assert np.array_equal(net.saved(user.ts, unit), theirs)
        assert holds(files_of(user.ts, unit), mine)
        user.loop.previous()  # it is theirs now: no way back to it
        assert user.now.annotation_id != unit

    def test_a_colleagues_correction_is_not_overwritten(self, user, net):
        unit, _ = user.accept()
        user.wait_saved()
        theirs = colleague_saves(net, user.ts, unit, value=88)
        user.loop.previous()
        user.wait_for_image()
        user.accept()  # the next images are asked for: the rows are read again
        user.wait_until(lambda: bool(user.problems))
        assert np.array_equal(net.saved(user.ts, unit), theirs)
        assert holds(files_of(user.ts, unit), user.accepted[unit][-1])

    def test_saved_by_a_colleague_while_the_upload_failed(self, user, net):
        """The failed image was handed back, a colleague finished it: theirs stays,
        also when handing over is interrupted."""
        user.wait_until(lambda: user.loop.next_up() is not None)
        net.online = False
        unit, mine = user.accept()
        user.wait_until(lambda: bool(user.problems))
        theirs = colleague_saves(net, user.ts, unit)
        # The conflict is found, then giving the claim back fails: tried again.
        net.fail = {"cells": net.calls.get("cells", 0) + 1}
        net.online = True
        user.wait_until(lambda: any("another computer" in p for p in user.problems))
        assert np.array_equal(net.saved(user.ts, unit), theirs)
        assert holds(files_of(user.ts, unit), mine)

    def test_the_set_is_finished_by_a_colleague(self, user, net):
        user.wait_until(lambda: not user.loop._busy)
        theirs = {
            r.annotation_id: colleague_saves(net, user.ts, r.annotation_id)
            for r in list(user.ts.rows)
        }
        user.go_through()
        for unit, pixels in theirs.items():
            assert np.array_equal(net.saved(user.ts, unit), pixels)
        for unit, (mine,) in user.accepted.items():
            assert holds(files_of(user.ts, unit), mine)
        assert user.finished == 1

    def test_left_out_after_a_colleague_saved_it(self, user, net):
        theirs = colleague_saves(net, user.ts, unit := user.now.annotation_id)
        user.loop.exclude()
        user.wait_until(lambda: bool(user.problems))
        assert "done on another computer" in user.problems[0]
        assert np.array_equal(net.saved(user.ts, unit), theirs)


class TestReview:
    @pytest.fixture
    def reviewer(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net)
        annotate(ts)
        user = User(qtbot, ts, io, review=True).start()
        yield user
        user.loop.close()

    def test_images_come_with_their_outlines(self, reviewer, net):
        uploads = dict(net.labels)
        while not reviewer.finished:
            reviewer.wait_until(lambda: reviewer.now is not None or reviewer.finished)
            if reviewer.now is None:
                break
            assert np.array_equal(reviewer.now.labels, image_mask(reviewer.now.pixels))
            reviewer.loop.accept(reviewer.now.labels)
        assert len(reviewer.seen) == 5
        assert net.labels == uploads and not claimed(net, reviewer.ts)

    def test_a_correction_replaces_the_upload(self, reviewer, net):
        unit, labels = reviewer.accept()
        reviewer.wait_saved()
        assert np.array_equal(net.saved(reviewer.ts, unit), labels)
        assert set(net.uploads_per_tag().values()) == {(1, 1)}

    def test_only_the_given_images(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net)
        annotate(ts)
        chosen = [r.annotation_id for r in ts.rows][1:3]
        user = User(qtbot, ts, io, review=True, ids=chosen).start()
        user.go_through()
        assert sorted(user.seen) == sorted(chosen)
        user.loop.close()

    def test_a_correction_made_meanwhile_is_not_overwritten(self, reviewer, net):
        unit = reviewer.now.annotation_id
        theirs = colleague_saves(net, reviewer.ts, unit)
        reviewer.loop.skip()  # reads the table again
        reviewer.wait_until(lambda: not reviewer.loop._busy)
        reviewer.wait_for_image()
        reviewer.loop.previous()
        _, mine = reviewer.accept()
        reviewer.wait_until(lambda: bool(reviewer.problems))
        assert np.array_equal(net.saved(reviewer.ts, unit), theirs)
        assert holds(files_of(reviewer.ts, unit), mine)

    def test_reviewed_images_cannot_be_left_out(self, reviewer):
        reviewer.loop.exclude()
        assert "cannot be left out" in reviewer.problems[0]


class TestClosing:
    def test_closing_releases_the_claims(self, qtbot, net, io, user):
        user.accept()
        user.loop.close("half an hour")
        user.loop.close()  # twice does nothing
        drain(qtbot, io)
        assert not claimed(net, user.ts)
        (session,) = user.ts.config.sessions
        assert (session.status, session.note) == ("finished", "half an hour")
        assert session.n_annotated == 1

    def test_interrupted(self, qtbot, net, io, user):
        user.loop.close(interrupted=True)
        drain(qtbot, io)
        assert user.ts.config.sessions[0].status == "interrupted"
        assert user.ts.config.sessions[0].n_annotated == 0

    def test_close_in_the_middle_of_an_upload(self, qtbot, net, io, user):
        """One upload runs, one image waits, one was corrected since: all are saved."""
        user.wait_until(lambda: user.loop.next_up() is not None)
        net.gate = threading.Event()
        first, _ = user.accept()
        user.loop.previous()
        _, corrected = user.accept()
        second, labels = user.accept()
        user.loop.close()
        shown = len(user.seen)
        net.gate.set()
        drain(qtbot, io)
        assert np.array_equal(net.saved(user.ts, first), corrected)
        assert np.array_equal(net.saved(user.ts, second), labels)
        assert set(net.uploads_per_tag().values()) == {(1, 1)}
        assert not claimed(net, user.ts) and not user.problems
        assert len(user.seen) == shown  # nothing is shown on a closed page

    def test_an_upload_that_fails_while_closing_is_tried_again(
        self, qtbot, net, io, user
    ):
        user.wait_until(lambda: not user.loop._busy)
        net.gate = threading.Event()
        net.fail = {"label": net.calls.get("label", 0) + 1}
        unit, labels = user.accept()
        user.loop.close()
        net.gate.set()
        drain(qtbot, io)
        assert np.array_equal(net.saved(user.ts, unit), labels)

    def test_close_while_starting(self, qtbot, tmp_path, net, io):
        ts, _ = make_set(tmp_path, net)
        user = User(qtbot, ts, io)
        user.loop.start()
        user.loop.close()
        drain(qtbot, io)
        assert not user.seen and not claimed(net, ts)
        assert ts.config.sessions[0].status == "finished"

    def test_claims_that_cannot_be_released_are_told(self, qtbot, net, io, user):
        user.wait_until(lambda: not user.loop._busy)
        net.online = False
        user.loop.close()
        drain(qtbot, io)
        assert "reserved" in user.problems[-1]

    def test_nothing_after_close(self, qtbot, net, io, user):
        labels = user.draw()
        user.loop.close()
        user.loop.accept(labels)
        user.loop.skip()
        user.loop.previous()
        user.loop.exclude()
        drain(qtbot, io)
        assert not net.labels


class TestAnyOrder:
    @pytest.mark.parametrize("seed", range(4))
    @pytest.mark.parametrize("colleagues", [False, True])
    def test_every_accepted_mask_survives(
        self, qtbot, tmp_path, net, io, monkeypatch, seed, colleagues
    ):
        """Hundreds of random actions with random failures: afterwards the newest
        outlines of every image are on OMERO, with that image, exactly once - or, when
        a colleague was first or a correction could not be sent, in a file here."""
        rng = np.random.default_rng(seed)
        monkeypatch.setattr(loop_module, "KEEP_BYTES", 3000)  # a few images
        monkeypatch.setattr(loop_module, "RETRY_SECONDS", (0.005, 0.02))
        ts, source = make_set(tmp_path, net, n_images=25)
        net.rng, net.chance = np.random.default_rng(seed + 100), 0.0
        user = User(qtbot, ts, io).start()
        net.chance = 0.04
        theirs, last = {}, {}

        for _ in range(350):
            if rng.random() < 0.6:  # mostly the user waits for an image
                with contextlib.suppress(qtbot.TimeoutError):
                    qtbot.waitUntil(lambda: user.now is not None, timeout=50)
            action = rng.choice(
                ["accept", "back", "same", "skip", "exclude", "colleague", "net"],
                p=[0.42, 0.33, 0.06, 0.08, 0.02, 0.04, 0.05],
            )
            shown = user.now
            if action == "back":
                user.loop.previous(
                    user.draw() if shown and rng.random() < 0.3 else None
                )
            elif action == "net":
                net.online = False
            elif action == "colleague" and colleagues:
                unit = str(rng.choice([r.annotation_id for r in ts.rows]))

                def take(unit=unit):
                    table = net.tables[ts.table_id].set_index("annotation_id")
                    if unit not in theirs and not table.loc[unit, "processed"]:
                        theirs[unit] = colleague_saves(net, ts, unit, 5000)

                io.run(take, lambda _: None, lambda _: None)
            elif shown is not None:
                if shown.labels is not None and shown.labels.max() > 0:
                    # Outlines on screen are always of the image on screen.
                    number = shown.labels.max(initial=0, where=shown.labels < 1000)
                    assert number == user.image_number()
                if action == "accept":
                    unit, last[unit] = _accepted(user)
                elif action == "same" and shown.labels is not None:
                    unit, last[unit] = _accepted(user, shown.labels)
                elif action == "skip":
                    user.loop.skip()
                elif action == "exclude":
                    user.loop.exclude()
            if rng.random() < 0.6:
                qtbot.wait(int(rng.integers(0, 25)))
            net.online = net.online or rng.random() < 0.2

        offline_at_the_end = seed % 2 == 1
        net.chance, net.online = 0.0, not offline_at_the_end
        user.loop.close(interrupted=True)
        drain(qtbot, io)
        net.online = True
        reopen(ts, source, net)

        assert user.serial > 40, "the user hardly did anything"
        uploads = net.uploads_per_tag()
        numbers = {r.annotation_id: r.image_id for r in ts.rows}
        for unit, labels in last.items():
            on_omero = net.saved(ts, unit)
            assert on_omero is not None, unit
            if unit in theirs:
                assert np.array_equal(on_omero, theirs[unit])
                assert holds(files_of(ts, unit), labels), unit
                continue
            assert holds(user.accepted[unit], on_omero), unit  # of this image only
            assert on_omero[2, 2] == numbers[unit]
            if offline_at_the_end:
                assert np.array_equal(on_omero, labels) or holds(
                    files_of(ts, unit), labels
                ), unit
            else:
                assert np.array_equal(on_omero, labels), unit
                # An old copy whose delete failed is reported by the core, not retried.
                # While such a label file is there, the core cannot tell whose a
                # half-uploaded ROI is and leaves that too.
                labels_there, rois_there = uploads[ts.upload_tag(unit)]
                assert 1 <= labels_there <= 1 + net.deletes_failed, unit
                assert rois_there >= 1, unit
                if labels_there == 1:
                    assert rois_there <= 1 + net.deletes_failed, unit
        table = net.tables[ts.table_id].set_index("annotation_id")
        for unit in set(table.index) - set(last) - set(theirs):
            assert net.saved(ts, unit) is None, unit  # nothing that was not accepted
        assert not claimed(net, ts)


def _accepted(user, labels=None):
    return user.accept(labels)


def test_a_crash_is_not_mistaken_for_an_answer(qtbot, tmp_path, net, io):
    """Even an error no ``except Exception`` sees leaves the loop working."""
    ts, _ = make_set(tmp_path, net, n_images=3)
    user = User(qtbot, ts, io).start()
    user.wait_until(lambda: not user.loop._busy)
    net.crash = {"label": net.calls.get("label", 0) + 1}
    unit, labels = user.accept()
    user.wait_until(lambda: net.calls.get("label", 0) in net.crash.values())
    net.crash = {}
    user.go_through()
    assert issubclass(Crash, BaseException)
    assert np.array_equal(net.saved(ts, unit), labels)
    user.loop.close()
