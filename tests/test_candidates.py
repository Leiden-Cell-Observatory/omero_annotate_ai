"""The images a set was chosen from, and choosing them again."""

import numpy as np
import pytest
from bioimage_annotation_schema import datamodel as bas

from omero_annotate_ai.candidates import (
    CANDIDATES_FILE,
    Candidate,
    check_folder,
    from_csv,
    to_csv,
)
from omero_annotate_ai.errors import ConfigError
from omero_annotate_ai.planning import PLANNER
from omero_annotate_ai.trainingset import TrainingSet
from tests.fakes import (
    FakeImageSource,
    annotate,
    create_set,
    omero_set,
    plate_uris,
    reopen,
)

pytestmark = pytest.mark.unit


@pytest.fixture
def small_set(tmp_path):
    """4 of 12 images, in patches."""
    config, source, omero = omero_set(tmp_path, 12)
    source.channels = ("DAPI",)
    config.training.train_n, config.training.test_n = 3, 1
    config.sampling.patches = bas.Patches(height=4, width=4, per_image=2)
    return create_set(config, source, omero, tmp_path / "home"), source, omero


class TestFile:
    def test_every_field_survives(self):
        full = Candidate(
            "omero:image:1",
            "a, b\n.tif",
            "7",
            "B2",
            "0",
            {"drug": "10 µM"},
            (0, 2),
            "",
            (1, 2, 3, 4, 5),
            (None, 0.325, 0.325),
            ("DAPI", "GFP"),
        )
        assert from_csv(to_csv([full, Candidate("x")])) == [full, Candidate("x")]

    @pytest.mark.parametrize("change", [("uri", "url"), ("{", "[")])
    def test_a_damaged_list_is_said_in_words(self, change):
        with pytest.raises(ConfigError, match="cannot be read"):
            listed = to_csv([Candidate("x", conditions={"drug": "A"})])
            from_csv(listed.replace(*change))


class TestRecorded:
    def test_images_left_out_are_listed_with_their_reason(self, small_set):
        ts, _, _ = small_set
        listed = from_csv((ts.bundle_dir / CANDIDATES_FILE).read_text())
        assert [c.image_uri for c in listed] == [
            f"omero:image:{i}" for i in range(1, 13)
        ]
        chosen = {r.image_uri for r in ts.rows}
        assert {c.image_uri for c in listed if not c.left_out} == chosen
        assert {c.left_out for c in listed if c.left_out} == {"not drawn"}
        assert all(c.image_name for c in listed)  # those nobody opened too
        in_set = next(c for c in listed if not c.left_out)
        assert in_set.pixel_size == (1.0, 0.325, 0.325)
        assert in_set.channels == ("DAPI",)

    def test_what_made_the_set_is_recorded(self, small_set):
        ts, _, _ = small_set
        own = ts.config.own_extension()
        assert own["created_with"]["planner"] == PLANNER
        assert own["created_with"]["version"]
        assert own["choices"][0]["asked"] == {
            "train_n": 3,
            "validate_n": 0,
            "test_n": 1,
        }

    def test_another_computer_reads_them_from_omero(self, small_set, tmp_path):
        ts, source, omero = small_set
        other = reopen(ts, source, omero, home=tmp_path / "elsewhere")
        assert other.candidates() == ts.candidates()
        assert other.check_choice().same

    def test_image_without_the_channel_says_so(self, tmp_path):
        config, source, omero = omero_set(tmp_path, 4)
        source.arrays[2] = np.ones((1, 1, 1, 16, 16), np.uint16)
        for i in (1, 3, 4):
            source.arrays[i] = np.ones((1, 2, 1, 16, 16), np.uint16)
        config.sampling.label_channel = 1
        config.training.train_n, config.split.seed = 3, 2  # draws image 2 first
        with pytest.warns(UserWarning, match="Left out"):
            ts = create_set(config, source, omero, tmp_path / "home")
        reasons = {c.image_uri: c.left_out for c in ts.candidates()}
        assert reasons["omero:image:2"] == "fewer than 2 channels"
        assert ts.check_choice().same


class TestCheckChoice:
    def test_the_same_choice_after_the_container_changed(self, small_set):
        ts, source, omero = small_set
        annotate(ts)
        for gone in [i for i in source.arrays if i % 2]:
            del source.arrays[gone]
        check = reopen(ts, source, omero).check_choice()
        assert check.same
        assert "4 images" in check.words and "from 12" in check.words

    def test_the_folder_alone_is_enough(self, small_set):
        assert check_folder(small_set[0].bundle_dir).same

    def test_another_seed_is_not_the_same(self, small_set):
        folder = small_set[0].bundle_dir
        file = folder / "config.yaml"
        config = small_set[0].config
        config.split.seed += 1
        file.write_text(config.to_yaml(), encoding="utf-8")
        check = check_folder(folder)
        assert check.same is False
        assert "omero:image:" in check.words

    def test_a_moved_patch_is_found(self, small_set):
        ts = small_set[0]
        ts.rows[0].patch_x += 1
        check = ts.check_choice()
        assert check.same is False
        assert ts.rows[0].annotation_id in check.words

    def test_every_extension_is_made_again(self, tmp_path, monkeypatch):
        config, source, omero = omero_set(tmp_path, 12)
        monkeypatch.setattr(
            TrainingSet,
            "get_image_uris",
            plate_uris({i: {"drug": "ab"[i % 2]} for i in range(1, 40)}),
        )
        config.split.stratify_by = ["drug"]
        config.training.train_n, config.training.test_n = 2, 2
        ts = create_set(config, source, omero, tmp_path / "home", images=None)
        source.arrays.update(
            {i: np.ones((1, 1, 1, 16, 16), np.uint16) for i in range(13, 20)}
        )
        del source.arrays[int(ts.rows[0].image_uri.rsplit(":", 1)[1])]
        assert ts.extend(train_n=6, test_n=3) == 5
        ts = reopen(ts, source, omero)
        assert ts.extend(train_n=8) == 2
        assert [c["units_before"] for c in ts.config.own_extension()["choices"]] == [
            0,
            4,
            9,
        ]
        check = ts.check_choice()
        assert check.same, check.words
        assert "11 images" in check.words

    def test_replaced_image_of_an_extension(self, tmp_path):
        config, source, omero = omero_set(tmp_path, 3)
        config.sampling.label_channel = 1
        source = FakeImageSource(
            {i: np.ones((1, 2, 1, 16, 16), np.uint16) for i in range(1, 4)}
        )
        ts = create_set(config, source, omero, tmp_path / "home")
        source.arrays.update(
            {i: np.ones((1, 1 + i % 2, 1, 16, 16), np.uint16) for i in range(4, 20)}
        )
        ts.get_image_uris = lambda: [f"omero:image:{i}" for i in sorted(source.arrays)]
        ts.extend(train_n=9)
        assert len(ts.config.own_extension()["choices"]) > 2  # some lacked a channel
        assert ts.check_choice().same

    @pytest.mark.parametrize("seed", range(8))
    def test_wells_kept_on_one_side_are_kept_so_again(
        self, tmp_path, monkeypatch, seed
    ):
        """Several images per well, some without the channel, one gone later."""
        config, _, omero = omero_set(tmp_path, 1)
        config.sampling.label_channel = 1
        config.split.seed = seed
        config.training.train_n, config.training.test_n = 4, 2
        source = FakeImageSource(
            {i: np.ones((1, 1 + bool(i % 5), 1, 16, 16), np.uint16) for i in range(30)}
        )
        conditions = {i: {} for i in range(30)}
        monkeypatch.setattr(
            TrainingSet, "get_image_uris", plate_uris(conditions, per_well=3)
        )
        ts = create_set(config, source, omero, tmp_path / "home", images=None)
        assert ts.check_choice().same
        del source.arrays[int(ts.rows[0].image_uri.rsplit(":", 1)[1])]
        assert ts.extend(train_n=8, test_n=6) == 8
        check = ts.check_choice()
        assert check.same, check.words

    def test_a_set_of_before_cannot_say(self, small_set):
        ts, _, _ = small_set
        ts._config.extensions.clear()
        assert ts.check_choice().same is None
