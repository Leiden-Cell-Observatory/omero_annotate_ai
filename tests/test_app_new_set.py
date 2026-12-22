"""A new training set in step 1: reading OMERO, picking the images, making it."""

from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

from omero_annotate_ai.app import new_set  # noqa: E402
from omero_annotate_ai.app.new_set import (
    Found,
    NewSet,  # noqa: E402
    Sizes,
    pick_images,
    spread_keys,
    starting_projection,
)
from omero_annotate_ai.errors import ConnectionFailed  # noqa: E402
from omero_annotate_ai.forms import NewSetForm  # noqa: E402
from omero_annotate_ai.napari_plugin import _wizard  # noqa: E402
from omero_annotate_ai.planning import ImageInfo, SplitSpec  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.fakes import FakeImageSource, FakeOmero  # noqa: E402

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
def make(qtbot, panel, monkeypatch):
    """``make(found, pixels)``: the form on a made-up server, its container picked."""

    def build(found: Found, pixels=None):
        server = Server(monkeypatch, found, stack() if pixels is None else pixels)
        if isinstance(pixels, dict):
            server.source.arrays = pixels
        panel.conn = server.conn
        panel.go_home()
        panel.step.new_set()
        form = panel.step.form
        form.browser.container_type.setCurrentText(server.kind)
        qtbot.waitUntil(lambda: form.browser.group.count() == 1, timeout=5000)
        form.browser.pick(7)
        qtbot.waitUntil(lambda: form.found is not None, timeout=5000)
        return form, server

    return build


def create(qtbot, form, server) -> TrainingSet:
    with qtbot.waitSignal(form.created, timeout=5000):
        form.make.click()
    return server.created[-1]


def shown(qtbot, panel) -> np.ndarray:
    """The image in napari, once it is there."""
    layers = panel.viewer.napari.layers
    panel.io.run(lambda: None, lambda _: None, print).result(5)
    qtbot.waitUntil(lambda: "Image" in layers, timeout=5000)
    qtbot.wait(20)
    return np.asarray(layers["Image"].data)


class TestTheForm:
    def test_a_dataset_becomes_a_training_set_ready_to_label(self, qtbot, panel, make):
        form, server = make(dataset(12))
        assert form.name.text() == "Organoids"
        form.number.setValue(12)
        ts = create(qtbot, form, server)
        training = ts.config.training
        assert (training.train_n, training.validate_n, training.test_n) == (8, 2, 2)
        assert ts.config.workflow.batch_size == 3  # colleagues find open images too
        assert ts.config.omero.container_id == 7
        assert ts.config.storage == "omero"
        assert panel.at == "label" and panel.ts is ts

    def test_the_number_of_images(self, qtbot, make):
        form, server = make(dataset(60))
        form.number.setValue(18)
        assert "18 of 60 images" in form.note.text()
        ts = create(qtbot, form, server)
        categories = Counter(r.category for r in ts.rows)
        assert categories == {"training": 12, "validation": 3, "test": 3}

    def test_a_plate_is_spread_over_the_treatment(self, qtbot, make):
        """Not over the barcode (names a well) or the cell line (the same everywhere)."""
        form, server = make(plate())
        assert ", some of each Treatment." in form.note.text()
        ts = create(qtbot, form, server)
        assert ts.config.split.stratify_by == ["Treatment"]
        tested = {
            r.well_metadata["Treatment"] for r in ts.rows if r.category != "training"
        }
        assert tested == set(DRUGS)

    def test_a_plate_without_conditions_keeps_its_wells_apart(self, qtbot, make):
        """A model tested on a well it was trained on looks better than it is."""
        found = plate(n_wells=12, fields=9)
        for values in found.wells.values():
            values.clear()
        form, server = make(found)
        assert "spread over" not in form.note.text()
        ts = create(qtbot, form, server)
        wells = {
            learned: {r.well for r in ts.rows if (r.category == "training") == learned}
            for learned in (True, False)
        }
        assert wells[True] and wells[False] and not wells[True] & wells[False]

    def test_images_without_the_channel_are_left_out(self, qtbot, make):
        found, arrays = mixed([(1 if i % 4 == 0 else 2, 1, 1) for i in range(24)])
        form, server = make(found, arrays)
        assert "of 24 images" in form.note.text()
        form.channel.setCurrentIndex(1)
        assert "of 18 images" in form.note.text()
        form.number.setValue(18)
        with pytest.warns(UserWarning, match="Left out"):
            ts = create(qtbot, form, server)
        assert ts.config.label_channel() == 1 and len(ts.rows) == 18

    def test_images_without_the_timepoint_are_left_out(self, qtbot, make):
        form, server = make(*mixed([(2, 1, 1), *[(2, 1, 5)] * 7, (2, 1, 1)]))
        assert "of 9 images" in form.note.text()
        form.timepoint.setValue(4)
        assert "of 7 images" in form.note.text()
        with pytest.warns(UserWarning, match="Left out"):
            ts = create(qtbot, form, server)
        assert {r.timepoint for r in ts.rows} == {4} and len(ts.rows) == 7

    def test_the_other_channels_can_be_shown_later(self, qtbot, make):
        form, server = make(dataset())
        config = create(qtbot, form, server).config
        assert config.display.context_channels == [1]
        assert config.training_channels() == [0]

    def test_channels_with_other_names_are_told(self, make):
        found = dataset(channels=("DAPI", "GFP"))
        found.channels_vary = True
        form, _ = make(found)
        assert "Not all images have the same channels" in form.note.text()

    def test_nothing_to_pick_makes_nothing(self, make):
        form, _ = make(dataset(0))
        assert not form.make.isEnabled()

    def test_a_lost_connection_keeps_the_form_with_its_choices(
        self, qtbot, panel, make
    ):
        form, server = make(dataset())
        form.number.setValue(8)
        form.name.setText("mine")
        server.error = ConnectionFailed("The connection to OMERO was lost.")
        form.make.click()
        assert not form.make.isEnabled()
        panel.ts = object()  # one that was open before
        panel.buttons["label"].setEnabled(True)
        panel.buttons["label"].click()  # not halfway: OMERO would keep half a set
        panel.ts = None
        assert panel.step.form is form
        qtbot.waitUntil(form.make.isEnabled, timeout=5000)
        assert panel.message.text.text() == "The connection to OMERO was lost."
        assert (form.number.value(), form.name.text()) == (8, "mine")


class TestMoreOptions:
    def test_they_are_folded_away_until_asked_for(self, make):
        form, _ = make(dataset())
        assert form.more.isHidden()
        form.more_button.click()
        assert not form.more.isHidden() and form.patch_fields.isHidden()

    def test_the_division_and_the_total_follow_each_other(self, qtbot, make):
        form, server = make(dataset(20))
        numbers = form.counts
        assert [box.value() for box in numbers.values()] == [12, 3, 3]
        numbers["test"].setValue(5)
        assert form.number.value() == 20
        assert numbers["training"].maximum() == 12  # there are no more images
        assert "15 to train the model with, 5 to test it" in form.note.text()
        form.number.setValue(12)
        assert [box.value() for box in numbers.values()] == [8, 2, 2]
        numbers["training"].setValue(5)
        training = create(qtbot, form, server).config.training
        assert (training.train_n, training.validate_n, training.test_n) == (5, 2, 2)

    def test_they_are_in_the_training_set(self, qtbot, make):
        form, server = make(dataset(8, channels=("BF", "GFP", "DAPI")), stack(size_c=3))
        assert list(form.others) == [1, 2]
        form.others[1].setChecked(False)
        form.channel.setCurrentIndex(2)
        assert {i: box.isChecked() for i, box in form.others.items()} == {
            0: True,
            1: False,
        }
        form.patches.setChecked(True)
        form.patch_size.setRange(16, 16)
        form.per_image.setValue(2)
        form.blind.setChecked(True)
        ts = create(qtbot, form, server)
        assert len(ts.rows) == 16
        assert {(r.patch_width, r.patch_height) for r in ts.rows} == {(16, 16)}
        assert ts.config.display.context_channels == [0]
        assert ts.config.display.blind


class TestTheImageShown:
    def test_a_stack_is_shown_as_it_will_be_labelled(self, qtbot, panel, make):
        """In focus for brightfield, the maximum for fluorescence, unless chosen."""
        pixels = stack(sharp=3)
        form, server = make(dataset(), pixels)
        assert np.array_equal(shown(qtbot, panel), pixels[0, 0, 3])
        form.channel.setCurrentIndex(1)  # GFP
        assert np.array_equal(shown(qtbot, panel), pixels[0, 1].max(axis=0))
        form.projection.setCurrentIndex(form.projection.findData("min"))
        form.projection.activated.emit(2)
        assert np.array_equal(shown(qtbot, panel), pixels[0, 1].min(axis=0))
        form.channel.setCurrentIndex(0)
        ts = create(qtbot, form, server)
        assert {row.projection for row in ts.rows} == {"min"}

    def test_flat_images_have_no_projection(self, qtbot, panel, make):
        form, server = make(dataset(size_z=1), stack(size_z=1, sharp=0))
        assert form.projection.isHidden()
        shown(qtbot, panel)
        assert create(qtbot, form, server).config.projection is None

    @pytest.mark.parametrize(
        ("name", "how"),
        [
            ("Brightfield", "focus"),
            ("TL Phase", "focus"),
            ("BF", "focus"),
            ("GFP", "max"),
            ("Channel 1", "max"),
        ],
    )
    def test_starting_projection(self, name, how):
        assert starting_projection(name) == how

    def test_too_few_images_to_train_with_are_refused(self, make):
        form, _ = make(dataset(6))
        assert not form.make.isEnabled()
        assert form.note.text().startswith("Only 6 images are here")

    def test_the_number_and_the_name_that_are_filled_in(self, panel, make):
        form, _ = make(dataset(60))
        assert (form.number.value(), form.number.minimum()) == (18, 7)
        again = NewSet(panel, ["Organoids", "Organoids 2"])
        again._show_found(dataset(60))
        assert again.name.text() == "Organoids 3"
        again.close_form()


class TestGroups:
    @pytest.fixture
    def elsewhere(self, qtbot, make):
        """The form on a server with two groups, where the second one is chosen."""
        form, server = make(dataset(7))
        now = SimpleNamespace(groupId=1)
        server.conn.getEventContext.side_effect = lambda: now
        server.conn.setGroupForSession.side_effect = lambda gid: setattr(
            now, "groupId", gid
        )
        form.browser.group.addItem("other lab", 5)
        form.browser.group.setCurrentIndex(1)
        form.browser.group.activated.emit(1)
        return form, server, now

    def test_cancel_goes_back_to_the_group_of_the_panel(self, qtbot, elsewhere):
        """Also while the group is still being switched."""
        form, server, now = elsewhere
        form.cancel.click()
        group = server.conn.SERVICE_OPTS.setOmeroGroup
        qtbot.waitUntil(lambda: group.called, timeout=5000)
        group.assert_called_with("1")
        assert now.groupId == 1

    def test_a_set_that_is_made_keeps_its_group(self, qtbot, panel, elsewhere):
        form, server, now = elsewhere
        qtbot.waitUntil(lambda: now.groupId == 5, timeout=5000)
        qtbot.waitUntil(lambda: form.found is None, timeout=5000)
        form.browser.pick(7)
        qtbot.waitUntil(lambda: form.found is not None, timeout=5000)
        create(qtbot, form, server)
        panel.io.run(lambda: None, lambda _: None, print).result(5)
        assert now.groupId == 5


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


@pytest.mark.docker
@pytest.mark.omero
class TestOnOmero:
    def test_a_plate_is_spread_over_what_its_wells_got(
        self, omero_conn, omero_seed, tmp_path
    ):
        """Read from a real plate, the plan of the form is the one the core makes."""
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
            seed = pick_images(found.images, spec, 1)
            config = NewSetForm(
                container_type="plate",
                container_ids=[plate.getId()],
                counts={"training": 1, "validation": 1, "test": 1},
                stratify_by=["Drug"],
                seed=str(seed),
                storage="local",
            ).to_config()
            ts = TrainingSet.create(config, omero_conn, home=tmp_path)
            assert ts.config.split.seed == seed
            assert {r.well_metadata["Drug"] for r in ts.rows} == {"DMSO", "Drug A"}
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
