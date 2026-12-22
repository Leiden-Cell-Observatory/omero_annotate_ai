"""The New set dialog and its sample image (no OpenGL needed)."""

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("qtpy")

from qtpy.compat import isalive  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtGui import QColor  # noqa: E402
from qtpy.QtWidgets import QLabel  # noqa: E402

from omero_annotate_ai.app import new_set, sample  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.new_set import (  # noqa: E402
    Found,
    NewSetDialog,
    Sizes,
    spread_keys,
    starting_projection,
)
from omero_annotate_ai.app.pick import pick_images  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.errors import ConnectionFailed  # noqa: E402
from omero_annotate_ai.forms import NewSetForm  # noqa: E402
from omero_annotate_ai.napari_plugin import _wizard  # noqa: E402
from omero_annotate_ai.planning import ImageInfo, SplitSpec  # noqa: E402
from omero_annotate_ai.sources.base import project  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.fakes import FakeImageSource, FakeOmero  # noqa: E402
from tests.layouts import SIZES, cut_off, letters  # noqa: E402

pytestmark = pytest.mark.napari

DRUGS = ("DMSO", "Drug A", "Drug B")


def stack(size_z=5, size_c=2, size=48, sharp=3):
    """A ``(1, c, z, y, x)`` stack with a bright background, in focus at ``sharp``."""
    rng = np.random.default_rng(0)
    pixels = np.full((1, size_c, size_z, size, size), 1000, np.uint16)
    for z in range(size_z):
        contrast = 600 // (1 + 4 * abs(z - sharp))
        pixels[0, :, z] += rng.integers(0, contrast + 1, (size_c, size, size)).astype(
            np.uint16
        )
    return pixels


class Server:
    """A made-up OMERO: one dataset or plate, its images, and what was created."""

    def __init__(self, monkeypatch, found: Found, pixels: np.ndarray):
        self.found = found
        self.omero = FakeOmero()
        self.conn = self.omero.conn()
        self.source = FakeImageSource({i + 1: pixels for i in range(len(found.images))})
        self.created: list[TrainingSet] = []
        self.error: Exception | None = None
        self.kind = "plate" if found.wells else "dataset"
        monkeypatch.setattr(_wizard, "list_groups", lambda conn: [("lab", 1)])
        monkeypatch.setattr(_wizard, "list_group_members", lambda conn, gid: [])
        monkeypatch.setattr(
            _wizard,
            "list_containers",
            lambda conn, kind, owner=None: [("Organoids", 7), ("Other", 8)],
        )
        self.conn.getEventContext.return_value = SimpleNamespace(groupId=1)
        self.conn.getUserId.return_value = 2
        monkeypatch.setattr(new_set, "read_containers", self.read)
        monkeypatch.setattr(new_set, "OmeroImageSource", lambda conn: self.source)
        monkeypatch.setattr(new_set.TrainingSet, "create", self.create)

    def read(self, conn, kind, ids):
        assert (kind, ids[0]) == (self.kind, 7)
        return self.found

    def create(self, config, conn, *, home):
        if self.error is not None:
            raise self.error
        ts = TrainingSet(
            config.model_copy(deep=True),
            conn,
            home=home,
            image_source=self.source,
            omero_writes=self.omero,
        )
        for image in self.found.images:
            if image.well is not None:
                ts._omero_wells[image.uri] = {
                    "well": image.well,
                    "field": "0",
                    "well_metadata": dict(image.well_metadata),
                }
                ts._omero_plates[image.uri] = int(image.plate)
        ts.get_image_uris = lambda: [i.uri for i in self.found.images]
        ts.rows = ts._plan_rows()
        self.created.append(ts)
        return ts


def dataset(n=12, size_z=5, channels=("Brightfield", "GFP"), **kwargs) -> Found:
    images = [ImageInfo(f"omero:image:{i + 1}") for i in range(n)]
    return Found("Organoids", images, list(channels), size_z=size_z, **kwargs)


def plate(n_wells=12, fields=1, size_z=1) -> Found:
    """Wells A1, A2, ...: three drugs in turn, one cell line, a unique barcode."""
    wells = {
        w: {"Barcode": f"b{w}", "Line": "HeLa", "Treatment": DRUGS[w % 3], "Zone": "x"}
        for w in range(n_wells)
    }
    for w in range(0, n_wells, 2):
        wells[w]["Zone"] = "y"
    images = [
        ImageInfo(f"omero:image:{w * fields + f + 1}", "7", f"A{w + 1}", wells[w])
        for w in range(n_wells)
        for f in range(fields)
    ]
    return Found("Organoids", images, ["Brightfield", "GFP"], size_z, 1, wells)


def mixed(sizes, channels=("Brightfield", "GFP")) -> tuple[Found, dict]:
    """A dataset of images of ``sizes`` (c, z, t), and the arrays behind it."""
    found = dataset(len(sizes), channels=channels)
    found.size_z = max(z for _, z, _ in sizes)
    found.size_t = max(t for _, _, t in sizes)
    found.sizes = {
        image.uri: Sizes(*size) for image, size in zip(found.images, sizes, strict=True)
    }
    arrays = {
        i: np.repeat(stack(size_z=z, size_c=c, sharp=z - 1), t, axis=0)
        for i, (c, z, t) in enumerate(sizes, start=1)
    }
    return found, arrays


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow(home=tmp_path / "home", models=ModelWorkers(prefix=lambda _: None))
    qtbot.addWidget(win)
    yield win
    win.close()


@pytest.fixture
def make(qtbot, window, monkeypatch):
    """``make(found, pixels)``: the dialog on a made-up server, its container picked."""

    def build(found: Found, pixels=None, *, wait=True):
        server = Server(monkeypatch, found, stack() if pixels is None else pixels)
        if isinstance(pixels, dict):
            server.source.arrays = pixels
        window.conn = server.conn
        dialog = NewSetDialog(window)
        qtbot.addWidget(dialog)
        dialog.show()
        dialog.browser.container_type.setCurrentText(server.kind)
        qtbot.waitUntil(lambda: dialog.browser.group.count() == 1, timeout=5000)
        dialog.browser.pick(7)
        if wait:
            qtbot.waitUntil(lambda: dialog.found is not None, timeout=5000)
            # Read by the IO worker, then drawn here: wait for both.
            view = dialog.sample
            qtbot.waitUntil(
                lambda: view.stack(dialog._label) is not None and not view._busy,
                timeout=5000,
            )
        return dialog, server

    return build


def create(qtbot, dialog, server) -> TrainingSet:
    with qtbot.waitSignal(dialog.created, timeout=5000) as made:
        dialog.make.click()
    assert made.args == [server.created[-1]]
    return made.args[0]


def shown(dialog) -> bytes:
    image = dialog.sample.picture.image
    assert image is not None
    return bytes(image.constBits().asarray(image.sizeInBytes()))


class TestCounts:
    def test_a_dataset_of_12_images_starts_at_8_2_2(self, qtbot, make):
        dialog, server = make(dataset(12))
        assert dialog.form().counts == {"training": 8, "validation": 2, "test": 2}
        assert dialog.count.text() == "All 12 images, divided at random."
        assert dialog.sample.caption.text().startswith("img")  # called by its name
        ts = create(qtbot, dialog, server)
        training = ts.config.training
        assert (training.train_n, training.validate_n, training.test_n) == (8, 2, 2)
        assert ts.config.workflow.batch_size == 3
        assert ts.config.omero.container_id == 7

    def test_many_images_start_at_20_5_5(self, make):
        dialog, _ = make(dataset(60))
        assert dialog.form().counts == {"training": 20, "validation": 5, "test": 5}
        assert (dialog.learn.value(), dialog.test.value()) == (20, 10)

    def test_parts_of_images_are_counted(self, make):
        dialog, _ = make(dataset(12))
        dialog.patches.setChecked(True)
        dialog.per_image.setValue(3)
        assert "36 in all" in dialog.count.text()

    def test_a_connection_lost_in_the_dialog_is_restored(
        self, qtbot, make, monkeypatch
    ):
        dialog, server = make(dataset(12))
        kept = []
        monkeypatch.setattr(new_set, "ensure_connected", kept.append)
        dialog.browser.pick(7)  # off
        dialog.browser.pick(7)  # and read once more
        qtbot.waitUntil(lambda: bool(kept), timeout=5000)
        assert kept[0] is server.conn

    def test_no_test_images_is_said(self, make):
        dialog, _ = make(dataset(12))
        dialog.test.setValue(0)
        assert "how good" in dialog.aside.text()

    def test_what_the_images_set_aside_are_for(self, make):
        dialog, _ = make(dataset(40))
        dialog.test.setValue(11)
        assert dialog.aside.text() == (
            "Set aside, and never learned from: 6 to test the model and 5 to steer."
        )

    def test_one_image(self, make):
        dialog, _ = make(dataset(1))
        assert dialog.count.text().startswith("The only image.")

    def test_a_timepoint_no_image_has_makes_no_set(self, qtbot, make):
        dialog, server = make(*mixed([(2, 1, 5)] * 4))
        dialog.timepoints.listed.setText("9")
        said = "None of these images has timepoint 9. The first is 0, the last 4."
        assert dialog.count.text() == said
        dialog.make.click()
        assert dialog.message.text.text() == said
        assert server.created == [] and not dialog._making

    def test_a_timepoint_typed_for_other_images_does_not_count(self, make):
        """The field is hidden for images without timepoints, and then left out."""
        dialog, server = make(*mixed([(2, 1, 5)] * 4))
        dialog.timepoints.listed.setText("3")
        dialog._show_found(dataset(4))
        assert dialog.count.text() == "All 4 images, divided at random."
        assert dialog.form().timepoints.listed == "0"

    def test_images_without_the_timepoint_are_left_out(self, qtbot, make):
        dialog, server = make(*mixed([(2, 1, 1), *[(2, 1, 5)] * 5, (2, 1, 1)]))
        dialog.timepoints.listed.setText("2, 4")
        assert "All 5 images" in dialog.count.text()
        assert "2 images without timepoint 2, 4 are left out." in dialog.count.text()
        assert "2 parts of each, 10 in all" in dialog.count.text()
        shown = dict(dialog.pick.plan.assignment)
        with pytest.warns(UserWarning, match="Left out"):
            ts = create(qtbot, dialog, server)
        assert {r.image_uri: r.category for r in ts.rows} == shown
        assert len(ts.rows) == 10

    def test_images_with_fewer_timepoints_are_counted_as_they_are(self, make):
        dialog, _ = make(*mixed([(2, 1, 1), (2, 1, 5), (2, 1, 5)]))
        dialog.timepoints.mode.setCurrentIndex(1)  # all
        assert "11 parts in all" in dialog.count.text()


class TestSmallWindow:
    @pytest.mark.parametrize(("width", "height", "size"), SIZES)
    def test_every_button_can_be_reached(self, qtbot, make, width, height, size):
        with letters(size):
            dialog, _ = make(plate(size_z=3))
            for more in (False, True):
                if more:
                    dialog.more.click()
                    dialog.patches.setChecked(True)
                    dialog.wells.add.click()
                dialog.resize(width, height - 40)  # below the bar of the screen
                qtbot.wait(100)
                assert (dialog.width(), dialog.height()) == (width, height - 40)
                assert cut_off(dialog) == []

    def test_the_seed_is_explained_where_it_stands(self, make):
        dialog, _ = make(dataset())
        dialog.more.click()
        words = [w.text() for w in dialog.findChildren(QLabel) if w.isVisible()]
        assert "Seed, the number the random pick starts from" in words
        assert "The same number picks the same images again." in words


class TestClosing:
    def test_right_after_opening_the_options(self, qtbot, window, make):
        """The scrolling to them was still to come."""
        make(dataset(3))
        dialog = NewSetDialog(window)
        dialog.more.click()
        dialog.deleteLater()
        with qtbot.capture_exceptions() as errors:
            qtbot.waitUntil(lambda: not isalive(dialog), timeout=5000)
            qtbot.wait(100)
        assert errors == []


class TestWells:
    def test_a_plate_offers_its_well_keys_to_spread_over(self, qtbot, make):
        dialog, server = make(plate())
        assert dialog.spread_row.isVisibleTo(dialog)
        offered = [dialog.spread.itemData(i) for i in range(dialog.spread.count())]
        # not the barcode (names a well) nor the cell line (the same everywhere)
        assert offered == [["Treatment"], ["Zone"], ["well"], []]
        ts = create(qtbot, dialog, server)
        assert ts.config.split.stratify_by == ["Treatment"]
        tested = {
            r.well_metadata["Treatment"] for r in ts.rows if r.category != "training"
        }
        assert tested == set(DRUGS)

    @pytest.mark.parametrize("fields", [1, 4])
    def test_the_set_holds_the_images_that_were_shown(self, qtbot, make, fields):
        dialog, server = make(plate(n_wells=24, fields=fields))
        dialog.learn.setValue(10)
        first = dialog.pick
        dialog.others.click()
        assert dialog.pick.plan.assignment != first.plan.assignment
        shown = dict(dialog.pick.plan.assignment)
        ts = create(qtbot, dialog, server)
        assert {r.image_uri: r.category for r in ts.rows} == shown
        assert ts.config.split.seed == dialog.pick.seed

    def test_a_typed_seed_picks_the_same_images_again(self, make):
        dialog, _ = make(plate(n_wells=24))
        before = dialog.pick
        dialog.others.click()
        dialog.seed.setText(str(before.seed))
        assert dialog.pick == before
        dialog.others.click()  # and is dropped when others are asked for
        assert dialog.seed.text() == ""

    def test_a_large_seed_makes_the_set_that_was_shown(self, qtbot, make):
        dialog, server = make(plate(n_wells=24))
        dialog.learn.setValue(6)
        dialog.test.setValue(6)
        dialog.seed.setText("3000000000")
        shown = dict(dialog.pick.plan.assignment)
        ts = create(qtbot, dialog, server)
        assert ts.config.split.seed == 3_000_000_000
        assert {r.image_uri: r.category for r in ts.rows} == shown

    def test_a_seed_that_is_no_number_is_named(self, make):
        """A superscript 2 is a key on some keyboards, and a digit to Python."""
        dialog, server = make(plate())
        dialog.seed.setText("\N{SUPERSCRIPT TWO}")
        assert dialog.pick is None
        dialog.make.click()
        assert "Seed must be a whole number" in dialog.message.text.text()
        assert server.created == []

    def test_a_filter_that_drops_the_condition_to_spread_over(self, qtbot, make):
        """Only controls are kept, and those have no treatment."""
        found = plate(12)
        for well, values in found.wells.items():
            if well % 3 == 0:
                del values["Treatment"]
                values["Control"] = "yes"
        dialog, server = make(found)
        dialog.wells.add.click()
        condition = dialog.wells._conditions[0]
        with qtbot.captureExceptions() as raised:
            condition.key.setCurrentIndex(condition.key.findData("Control"))
            condition.accepted.item(0).setSelected(True)
        assert raised == []
        said = (
            "None of these wells has a value for Treatment: spread over something else."
        )
        assert dialog.count.text() == said
        dialog.make.click()
        assert dialog.message.text.text() == said and server.created == []
        dialog.spread.setCurrentIndex(dialog.spread.count() - 1)
        assert "All 4 images" in dialog.count.text()

    def test_a_plate_without_conditions_keeps_its_wells_apart(self, make):
        """Spreading over the wells themselves puts every well on both sides."""
        found = plate(n_wells=12, fields=9)
        for values in found.wells.values():
            values.clear()
        dialog, _ = make(found)
        assert dialog.stratify_by() == []
        assert dialog.pick.shared == 0
        assert "No well is used both" in dialog.count.text()

    def test_two_conditions_and_none(self, make):
        dialog, _ = make(plate())
        dialog.spread_too.setCurrentIndex(2)
        assert dialog.form().stratify_by == ["Treatment", "Zone"]
        dialog.spread_too.setCurrentIndex(0)
        dialog.spread.setCurrentIndex(dialog.spread.count() - 1)
        assert dialog.form().to_config().split.stratify_by is None

    def test_wells_without_metadata_are_spread_over_the_wells(self):
        assert spread_keys({1: {}, 2: {}}, set()) == []

    def test_a_dataset_has_no_wells(self, make):
        dialog, _ = make(dataset())
        assert not dialog.spread_row.isVisibleTo(dialog)
        assert dialog.form().stratify_by == []

    def test_a_well_filter_changes_the_images_to_pick_from(self, make):
        dialog, _ = make(plate(n_wells=12))
        dialog.wells.add.click()
        condition = dialog.wells._conditions[0]
        condition.key.setCurrentIndex(condition.key.findData("Treatment"))
        condition.accepted.item(0).setSelected(True)
        assert len(dialog.images()) == 4
        assert dialog.learn.value() + dialog.test.value() == 4
        assert dialog.form().well_filters == {"Treatment": ["DMSO"]}


@pytest.mark.docker
@pytest.mark.omero
class TestOnOmero:
    def test_the_images_shown_are_the_images_of_the_set(
        self, omero_conn, omero_seed, tmp_path
    ):
        """Read from a real plate, the plan in the dialog is the one the core makes."""
        from omero.gateway import MapAnnotationWrapper

        if omero_seed.plate_id is None:
            pytest.skip("The test plate could not be imported")
        plate = omero_conn.getObject("Plate", omero_seed.plate_id)
        made = []
        try:
            for well in plate.listChildren():
                note = MapAnnotationWrapper(omero_conn)
                note.setValue([["Drug", "DMSO" if well.row else "Drug A"]])
                note.save()
                made.append(note.getId())
                well.linkAnnotation(note)
            found = new_set.read_containers(omero_conn, "plate", [plate.getId()])
            assert [i.uri for i in found.images] == [
                f"omero:image:{i}" for i in sorted(omero_seed.plate_image_ids)
            ]
            assert {i.well for i in found.images} == {"A1", "A2", "B1", "B2"}
            assert spread_keys(found.wells, found.mihcsme) == ["Drug"]
            spec = SplitSpec(stratify_by=("Drug",), train_n=1, validate_n=1, test_n=1)
            pick = pick_images(found.images, spec, 1)
            config = NewSetForm(
                container_type="plate",
                container_ids=[plate.getId()],
                counts={"training": 1, "validation": 1, "test": 1},
                stratify_by=["Drug"],
                seed=str(pick.seed),
                storage="local",
            ).to_config()
            ts = TrainingSet.create(config, omero_conn, home=tmp_path)
            assert {r.image_uri: r.category for r in ts.rows} == pick.plan.assignment
        finally:
            omero_conn.deleteObjects("Annotation", made, wait=True)

    def test_the_sizes_of_all_images_are_read(self, omero_conn):
        """One flat image first, then a stack with more channels."""
        import ezomero

        dataset_id = ezomero.post_dataset(omero_conn, "mixed sizes")
        try:
            for name, size_z, size_c in (("flat", 1, 1), ("stack", 4, 2)):
                planes = (np.zeros((8, 8), np.uint8) for _ in range(size_z * size_c))
                omero_conn.createImageFromNumpySeq(
                    planes,
                    name,
                    size_z,
                    size_c,
                    1,
                    dataset=omero_conn.getObject("Dataset", dataset_id),
                )
            found = new_set.read_containers(omero_conn, "dataset", [dataset_id])
            assert (found.size_z, found.size_t, len(found.channels)) == (4, 1, 2)
            assert [found.sizes[i.uri] for i in found.images] == [(1, 1, 1), (2, 4, 1)]
        finally:
            omero_conn.deleteObjects(
                "Dataset", [dataset_id], deleteChildren=True, wait=True
            )


class TestReading:
    """What is read of the containers, from a made-up server."""

    @pytest.fixture
    def read(self, monkeypatch):
        def build(sizes, labels, containers=None):
            conn = Mock()
            conn.getQueryService().projection.return_value = [
                tuple(SimpleNamespace(val=v) for v in (image_id, *size))
                for image_id, size in sizes.items()
            ]
            conn.getObject = lambda kind, image_id: Mock(
                getChannelLabels=lambda: labels[image_id]
            )
            containers = containers or {7: list(sizes)}
            monkeypatch.setattr(
                new_set.ezomero,
                "get_image_ids",
                lambda conn, dataset: containers[dataset],
            )
            monkeypatch.setattr(
                new_set,
                "get_container_info",
                lambda conn, kind, cid: {
                    "container_name": f"set {cid}",
                    "channel_names": labels.get(next(iter(containers[cid]), 0)),
                    "channel_names_vary": False,
                },
            )
            return new_set.read_containers(conn, "dataset", list(containers))

        return build

    def test_a_container_without_images(self, read):
        found = read({}, {}, containers={7: []})
        assert found.images == [] and (found.size_z, found.size_t) == (1, 1)

    def test_a_flat_image_first_does_not_hide_the_stacks(self, read):
        found = read(
            {1: (1, 1, 1), 2: (2, 5, 1), 3: (2, 5, 3)},
            {1: ["BF"], 2: ["BF", "GFP"], 3: ["BF", "GFP"]},
        )
        assert (found.size_z, found.size_t) == (5, 3)
        assert found.channels == ["BF", "GFP"]  # of an image that has them all
        assert found.sizes["omero:image:1"] == Sizes(1, 1, 1)

    def test_other_channel_names_in_another_container_are_noticed(self, read):
        sizes = {1: (2, 1, 1), 2: (2, 1, 1)}
        names = {1: ["DAPI", "GFP"], 2: ["GFP", "DAPI"]}
        assert read(sizes, names, {7: [1], 8: [2]}).channels_vary
        assert not read(sizes, {1: ["a"], 2: ["a"]}, {7: [1], 8: [2]}).channels_vary


class TestProjection:
    def test_stacks_after_a_flat_image_are_projected(self, qtbot, make):
        """Slice 0 of a stack may be out of focus: it is never taken silently."""
        dialog, server = make(*mixed([(2, 1, 1), (2, 5, 1), (2, 5, 1)]))
        assert dialog.projection_box.isVisibleTo(dialog)
        assert "up to 5 slices" in dialog.projection_label.text()
        assert "of 5" in dialog.sample.caption.text()  # a stack is shown first
        ts = create(qtbot, dialog, server)
        assert {row.projection for row in ts.rows} == {"focus"}
        ends = {row.image_id: row.z_end for row in ts.rows}
        assert ends == {1: 0, 2: 4, 3: 4}

    def test_a_flat_sample_among_stacks_is_pictured_too(self, qtbot, make):
        dialog, _ = make(*mixed([(2, 1, 1), (2, 5, 1)]))
        dialog.another.click()
        qtbot.waitUntil(lambda: dialog.sample.stack(0) is not None, timeout=5000)
        assert list(dialog.sample.stack(0).planes) == [""]
        pictures = [
            button.icon().pixmap(new_set.PICTURE).toImage()
            for button in dialog.projection.values()
        ]
        assert pictures[0] == pictures[1] == pictures[2]
        assert pictures[0].pixelColor(66, 50) != QColor(new_set.theme.STAGE)

    def test_an_image_with_one_slice_hides_the_projection(self, qtbot, make):
        dialog, server = make(dataset(size_z=1), stack(size_z=1, sharp=0))
        assert not dialog.projection_box.isVisibleTo(dialog)
        assert dialog.sample.picture.image is not None
        assert create(qtbot, dialog, server).config.projection is None

    def test_a_brightfield_stack_starts_on_focus_and_redraws(self, qtbot, make):
        pixels = stack(sharp=3)
        dialog, server = make(dataset(), pixels)
        assert dialog.projection["focus"].isChecked()
        assert "slice 4 of 5" in dialog.sample.caption.text()
        sharpest = sample.for_screen(project(pixels[0, 0], "focus"))
        assert shown(dialog) == np.repeat(sharpest[..., None], 3, 2).tobytes()
        before = shown(dialog)
        dialog.projection["max"].click()
        assert shown(dialog) != before
        assert "slice" not in dialog.sample.caption.text()
        assert create(qtbot, dialog, server).config.projection == "max"

    def test_the_projection_follows_the_channel_until_chosen(self, qtbot, make):
        dialog, _ = make(dataset())
        dialog.draw_on.setCurrentIndex(1)  # GFP
        assert dialog.projection["max"].isChecked()
        dialog.projection["min"].click()
        dialog.draw_on.setCurrentIndex(0)
        assert dialog.projection["min"].isChecked()

    def test_the_projection_is_chosen_with_the_arrow_keys(self, qtbot, make):
        dialog, _ = make(dataset())
        before = shown(dialog)
        focus = dialog.projection["focus"]
        assert focus.focusPolicy() & Qt.FocusPolicy.TabFocus
        focus.setFocus()
        qtbot.keyClick(focus, Qt.Key.Key_Right)
        assert dialog.form().projection == "max"
        assert shown(dialog) != before

    def test_every_projection_is_pictured_on_its_button(self, make):
        dialog, _ = make(dataset())
        size = new_set.PICTURE
        pictures = {
            how: button.icon().pixmap(size).toImage()
            for how, button in dialog.projection.items()
        }
        assert all(not picture.isNull() for picture in pictures.values())
        assert pictures["focus"] != pictures["max"] != pictures["min"]
        dialog.draw_on.setCurrentIndex(1)  # not read yet: no picture of the other one
        assert dialog.projection["max"].icon().pixmap(size).toImage() != pictures["max"]

    def test_another_image_is_a_picked_one_of_another_condition(self, qtbot, make):
        dialog, server = make(plate(n_wells=24, size_z=5))
        picked = dialog.pick.plan.assignment
        seen = []
        for _ in range(3):
            qtbot.waitUntil(lambda: dialog.sample.stack(0) is not None, timeout=5000)
            seen.append(dialog.sample.caption.text())
            dialog.another.click()
        assert {drug for drug in DRUGS for text in seen if drug in text} == set(DRUGS)
        assert {f"omero:image:{read[1]}" for read in server.source.reads} <= set(picked)

    @pytest.mark.parametrize(
        ("name", "bright", "how"),
        [
            ("Brightfield", None, "focus"),
            ("TL Phase", False, "focus"),
            ("BF", None, "focus"),
            ("GFP", True, "max"),  # its name says it, a full image changes nothing
            ("Channel 0", True, "focus"),
            ("0", False, "max"),
            ("", True, "focus"),
        ],
    )
    def test_starting_projection(self, name, bright, how):
        assert starting_projection(name, bright) == how


class TestChannels:
    def test_a_channel_on_top_is_shown_and_never_trained_on(self, qtbot, make):
        dialog, server = make(dataset(channels=("Brightfield", "GFP")))
        before = shown(dialog)
        box = dialog.on_top_row.itemAt(0).widget()
        assert "GFP" in box.text()
        box.click()
        # Read on the IO worker, drawn here a moment later.
        qtbot.waitUntil(lambda: shown(dialog) != before, timeout=5000)
        assert dialog.sample.stack(1) is not None
        config = create(qtbot, dialog, server).config
        assert config.display.context_channels == [1]
        assert config.training_channels() == [0]

    def test_drawing_on_one_channel_and_learning_from_another(self, make):
        dialog, _ = make(dataset())
        dialog.draw_on.setCurrentIndex(1)
        boxes = [dialog.learn_from_row.itemAt(i).widget() for i in range(2)]
        assert [b.isChecked() for b in boxes] == [False, True]
        boxes[0].click()
        boxes[1].click()
        config = dialog.form().to_config()
        assert config.label_channel() == 1 and config.training_channels() == [0]

    def test_images_without_the_channel_are_left_out_as_shown(self, qtbot, make):
        """Said before the set is made, and the images shown stay the set's."""
        found, arrays = mixed([(1 if i % 4 == 0 else 2, 1, 1) for i in range(24)])
        dialog, server = make(found, arrays)
        dialog.learn.setValue(6)
        dialog.test.setValue(6)
        assert "of 24 images" in dialog.count.text()
        assert "left out" not in dialog.count.text()
        dialog.draw_on.setCurrentIndex(1)
        assert "12 of 18 images" in dialog.count.text()
        assert "6 images without channel GFP are left out." in dialog.count.text()
        shown = dict(dialog.pick.plan.assignment)
        with pytest.warns(UserWarning, match="Left out"):
            ts = create(qtbot, dialog, server)
        assert {r.image_uri: r.category for r in ts.rows} == shown

    def test_a_channel_on_top_counts_and_the_sample_has_it(self, qtbot, make):
        dialog, _ = make(*mixed([(1, 1, 1), (2, 1, 1), (2, 1, 1)]))
        dialog.on_top_row.itemAt(0).widget().click()
        assert "All 2 images" in dialog.count.text()
        assert "1 image without channel GFP is left out." in dialog.count.text()
        qtbot.waitUntil(lambda: dialog.sample.stack(1) is not None, timeout=5000)
        assert "has no channel" not in dialog.sample.caption.text()

    def test_channels_with_other_names_are_told(self, make):
        found = dataset(channels=("DAPI", "GFP"))
        dialog, _ = make(found)
        assert not dialog.channel_note.isVisibleTo(dialog)
        found.channels_vary = True
        dialog._show_found(found)
        assert dialog.channel_note.isVisibleTo(dialog)
        assert "channel 1 of every image" in dialog.channel_note.text()
        dialog.draw_on.setCurrentIndex(1)
        assert "channel 2 of every image" in dialog.channel_note.text()


class TestGroups:
    @pytest.fixture
    def groups(self, monkeypatch, make):
        """The dialog on a server with two groups, working in ``lab`` (1)."""
        dialog, server = make(dataset(4))
        now = SimpleNamespace(groupId=1)
        server.conn.getEventContext.side_effect = lambda: now
        server.conn.setGroupForSession.side_effect = lambda gid: setattr(
            now, "groupId", gid
        )
        dialog.browser.group.addItem("other lab", 5)
        return dialog, server, now

    def other_group(self, qtbot, dialog, now):
        dialog.browser.group.setCurrentIndex(1)
        dialog.browser._on_group()
        qtbot.waitUntil(lambda: now.groupId == 5, timeout=5000)

    def test_cancel_goes_back_to_the_group_of_the_window(self, qtbot, groups):
        dialog, server, now = groups
        self.other_group(qtbot, dialog, now)
        dialog.cancel.click()
        qtbot.waitUntil(lambda: now.groupId == 1, timeout=5000)
        server.conn.SERVICE_OPTS.setOmeroGroup.assert_called_with("1")

    def test_cancel_while_the_group_is_still_being_switched(self, qtbot, groups):
        dialog, server, now = groups
        dialog.browser.group.setCurrentIndex(1)
        dialog.browser._on_group()
        dialog.cancel.click()
        qtbot.waitUntil(
            lambda: server.conn.SERVICE_OPTS.setOmeroGroup.called, timeout=5000
        )
        assert now.groupId == 1

    def test_a_set_that_is_made_keeps_its_group(self, qtbot, groups, window):
        dialog, server, now = groups
        self.other_group(qtbot, dialog, now)
        dialog.browser.pick(7)
        qtbot.waitUntil(lambda: dialog.found is not None, timeout=5000)
        create(qtbot, dialog, server)
        window.io.run(lambda: None, lambda _: None, lambda _: None).result(5)
        assert now.groupId == 5


class TestMaking:
    def test_an_invalid_field_is_named_and_nothing_is_made(self, qtbot, make):
        dialog, server = make(dataset())
        dialog.seed.setText("abc")
        dialog.make.click()
        assert "Seed" in dialog.message.text.text()
        dialog.seed.setText("")
        dialog.name.setText("  ")
        dialog.make.click()
        assert "name" in dialog.message.text.text()
        dialog.name.setText("organoids")
        dialog.learn.setValue(50)
        dialog.make.click()
        assert "only 12 images" in dialog.message.text.text()
        assert server.created == [] and dialog.isVisible()

    def test_the_criteria_end_up_in_the_methodology(self, qtbot, make):
        dialog, server = make(dataset())
        assert dialog.name.text() == "Organoids"  # the container's, to start with
        dialog.criteria.setPlainText("Every organoid, also at the edge.")
        ts = create(qtbot, dialog, server)
        criteria = ts.config.methodology.criteria
        assert criteria == "Every organoid, also at the edge."
        assert not dialog.isVisible()

    def test_a_lost_connection_keeps_the_dialog_with_its_choices(self, qtbot, make):
        dialog, server = make(dataset())
        dialog.learn.setValue(5)
        server.error = ConnectionFailed("The connection to OMERO was lost.")
        dialog.make.click()
        assert not dialog.make.isEnabled()
        dialog.reject()  # not halfway: OMERO would keep half a set
        assert dialog.isVisible()
        qtbot.waitUntil(lambda: dialog.make.isEnabled(), timeout=5000)
        assert dialog.message.text.text() == "The connection to OMERO was lost."
        assert dialog.learn.value() == 5

    def test_enter_in_the_search_field_makes_nothing(self, qtbot, make):
        dialog, server = make(dataset())
        dialog.browser.search.setFocus()
        qtbot.keyClick(dialog.browser.search, Qt.Key.Key_Return)
        qtbot.keyClick(dialog.learn, Qt.Key.Key_Return)
        assert not dialog._making and server.created == []

    def test_nothing_picked_makes_nothing(self, qtbot, make):
        dialog, _ = make(dataset())
        dialog.browser.list.clearSelection()
        assert not dialog.make.isEnabled()
        assert dialog.sample.picture.image is None


class TestSampleView:
    def test_a_slow_stack_never_holds_the_io_worker_or_the_window(
        self, qtbot, make, window
    ):
        """One slice per job: another OMERO call gets its turn between two slices."""
        import threading

        gate = threading.Event()
        dialog, server = make(dataset(size_z=5), wait=False)
        read = server.source.read_plane

        def slow(image, **kwargs):
            if len(server.source.reads) >= 2:
                gate.wait(5)
            return read(image, **kwargs)

        server.source.read_plane = slow
        qtbot.waitUntil(lambda: len(server.source.reads) >= 2, timeout=5000)
        qtbot.waitUntil(lambda: dialog.sample.picture.image is not None, timeout=5000)
        assert "reading slice" in dialog.sample.caption.text()
        others = []
        reads = server.source.reads
        window.io.run(lambda: len(reads), others.append, others.append)
        gate.set()
        qtbot.waitUntil(lambda: bool(others), timeout=5000)
        assert others[0] < 5  # it ran before the stack was complete
        qtbot.waitUntil(lambda: dialog.sample.stack(0) is not None, timeout=5000)

    def test_closing_drops_what_is_still_read(self, qtbot, make, window):
        dialog, server = make(dataset(size_z=5), wait=False)
        qtbot.waitUntil(lambda: len(server.source.reads) >= 1, timeout=5000)
        dialog.reject()
        after = len(server.source.reads)
        window.io.run(lambda: None, lambda _: None, lambda _: None).result(5)
        qtbot.wait(50)
        assert len(server.source.reads) <= after + 1
        assert dialog.sample.picture.image is None
