"""The record that travels with a trained model."""

import json
import shlex
from dataclasses import asdict
from pathlib import Path

import pytest

from omero_annotate_ai.cli import _build_parser, parse_set
from omero_annotate_ai.processing.model_record import (
    ModelInfo,
    describe_model,
    file_sha256,
    outdated,
    weakest_condition,
)
from omero_annotate_ai.processing.scoring import Score
from omero_annotate_ai.processing.training_functions import export_training_set
from tests.fakes import annotate, create_set, omero_set

pytestmark = pytest.mark.unit


def trained_set(tmp_path: Path):
    """A local set (2 images to train on, 1 to validate, 2 to test), its export and the
    ``training_result.json`` content of a training on it."""
    config, source, omero = omero_set(tmp_path, n_images=5)
    config.name = "Organoids week 3"
    config.storage = "local"
    config.training.train_n, config.training.validate_n = 2, 1
    config.training.test_n = 2
    config.split.seed = 7
    ts = create_set(config, source, omero, tmp_path / "home")
    for row in ts.rows:
        row.well_metadata = {"drug": "none" if row.image_id == 1 else "10 µM"}
    annotate(ts)
    export = tmp_path / "export"
    export_training_set(ts.bundle_dir, export)
    model = tmp_path / "out" / "models" / "m"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"weights")
    result = {
        "trainer": "cellpose",
        "package_version": "4.2.1.1",
        "model_path": str(model),
        "output_dir": str(tmp_path / "out"),
        "params": {
            "model_name": "m",
            "epochs": 100,
            "learning_rate": 1e-5,
            "seed": 3,
            "normalize": True,
        },
        "data_root": str(export),
        "extras": {
            "device": "cuda",
            "pretrained_digest": "ab" * 32,
            "left_out": [],
            "train_losses": [0.5],
            "n_planes": 2,
        },
        "environment": {"python": "3.12.1", "packages": {"torch": "2.9.0"}},
    }
    return ts, export, result


def ids_to_test_on(ts) -> list[str]:
    return [row.annotation_id for row in ts.rows if row.category == "test"]


def described(tmp_path: Path, **changes) -> tuple:
    ts, export, result = trained_set(tmp_path)
    result["extras"].update(changes)
    first, second = ids_to_test_on(ts)
    scores = {first: Score(1, 1, 0), second: Score(4, 2, 1)}
    info = describe_model("Organoids v1", ts.config, export, result, scores)
    return ts, info


class TestDescribeModel:
    def test_names_every_image_with_the_digest_of_what_was_trained_on(self, tmp_path):
        ts, info = described(tmp_path)
        images = {i["annotation_id"]: i for i in info.record["images"]}
        assert set(images) == {row.annotation_id for row in ts.rows}
        for row in ts.rows:
            image = images[row.annotation_id]
            assert image["split"] == row.category
            assert image["image"] == row.image_uri
            assert image["conditions"] == row.well_metadata
            # the same digests as in the set's table: the record can be checked
            assert image["image_digest"] == row.input_digest
            assert image["mask_digest"] == row.mask_digest
            assert image["n_objects"] == 1

    def test_adds_up_the_test_images(self, tmp_path):
        _, info = described(tmp_path)
        assert info.trained_on == 2
        assert info.score == {"images": 2, "truth": 5, "matched": 3, "extra": 1}
        assert info.score_half is None
        tested = [i["score"] for i in info.record["images"] if "score" in i]
        assert sorted(s["matched"] for s in tested) == [1, 2]

    def test_images_the_trainer_left_out_do_not_count(self, tmp_path):
        ts, _, _ = trained_set(tmp_path / "a")
        left_out = next(r.annotation_id for r in ts.rows if r.category == "training")
        _, info = described(tmp_path / "b", left_out=[left_out])
        assert info.trained_on == 1
        unused = [i for i in info.record["images"] if not i["used"]]
        assert [i["annotation_id"] for i in unused] == [left_out]

    def test_says_how_to_repeat_it_without_paths_of_this_computer(self, tmp_path):
        ts, info = described(tmp_path)
        training = info.record["training"]
        assert training["pretrained_digest"] == "ab" * 32
        assert info.record["environment"]["packages"] == {"torch": "2.9.0"}
        assert info.record["set"]["seed"] == ts.config.split.seed
        assert str(tmp_path) not in info.to_json()
        # The command is one the command line takes, with the same settings.
        words = shlex.split(training["command"])
        assert words[0] == "omero-annotate-ai"
        args = _build_parser().parse_args(words[1:])
        assert args.trainer == "cellpose"
        assert parse_set(args.set) == {
            "model_name": "m",
            "epochs": 100,
            "learning_rate": 1e-5,
            "seed": 3,
        }


class TestModelInfo:
    def test_json_round_trip(self, tmp_path):
        _, info = described(tmp_path)
        again = ModelInfo.from_json(info.to_json())
        assert again == info and again.record == info.record
        assert "10 µM" in info.to_json()  # readable, not \u00b5

    @pytest.mark.parametrize(
        "text", ["", "[]", "{}", json.dumps({"format": "another tool"})]
    )
    def test_anything_else_is_refused(self, text):
        with pytest.raises(ValueError):
            ModelInfo.from_json(text)

    def test_the_file_name_says_which_file_it_is(self, tmp_path):
        _, info = described(tmp_path)
        digest = file_sha256(tmp_path / "out" / "models" / "m")
        assert info.digest == digest
        assert info.file_name == f"organoids-v1_{digest[:8]}"


class TestOutdated:
    def test_nothing_changed(self, tmp_path):
        ts, info = described(tmp_path)
        assert outdated(info, ts.units()) == ""
        # also from the record as another computer reads it
        assert outdated(ModelInfo.from_json(info.to_json()), ts.units()) == ""

    def test_counts_what_was_added_corrected_and_left_out(self, tmp_path):
        ts, info = described(tmp_path)
        first, second = (r for r in ts.rows if r.category == "training")
        first.mask_digest = "corrected"
        second.mark_excluded(2)
        new = first.model_copy(update={"annotation_id": "new_1"})
        later = first.model_copy(update={"annotation_id": "new_2", "processed": False})
        assert outdated(info, [*ts.rows, new, later]) == (
            "Since this model was trained: 1 image added, outlines changed in "
            "1 image, 1 image left out."
        )

    def test_a_corrected_test_image_makes_the_score_out_of_date(self, tmp_path):
        ts, info = described(tmp_path)
        next(r for r in ts.rows if r.category == "test").mask_digest = "corrected"
        assert outdated(info, ts.rows) == (
            "Test images changed, so its score is out of date."
        )


def tested_on(*images: tuple[dict[str, str], Score]) -> ModelInfo:
    """A model with these conditions and scores of its test images."""
    record = {
        "images": [{"split": "training", "conditions": {"drug": "A"}}]
        + [
            {"split": "test", "conditions": conditions, "score": asdict(score)}
            for conditions, score in images
        ]
    }
    return ModelInfo("m", None, "", 1, {}, None, "", record)


class TestWeakestCondition:
    def test_names_the_condition_with_the_numbers(self):
        info = tested_on(
            ({"drug": "none", "day": "3"}, Score(40, 40, 0)),
            ({"drug": "none", "day": "5"}, Score(31, 30, 2)),
            ({"drug": "10 µM", "day": "3"}, Score(8, 5, 0)),
            ({"drug": "10 µM", "day": "5"}, Score(12, 7, 1)),
        )
        assert weakest_condition(info) == (
            "Fewest found where drug is 10 µM: 12 of 20 in 2 test images, against "
            "70 of 71 in the others."
        )

    def test_says_when_it_rests_on_one_image(self):
        info = tested_on(
            ({"drug": "none"}, Score(4, 4, 0)), ({"drug": "B"}, Score(4, 1, 0))
        )
        assert "1 of 4 in 1 test image, against" in weakest_condition(info)

    @pytest.mark.parametrize(
        "images",
        [
            (),
            (({}, Score(4, 1, 0)), ({}, Score(4, 4, 0))),  # no conditions known
            (({"drug": "A"}, Score(4, 1, 0)), ({"drug": "A"}, Score(4, 4, 0))),
            (({"drug": "A"}, Score(4, 2, 0)), ({"drug": "B"}, Score(2, 1, 0))),
            (({"drug": "A"}, Score(4, 4, 0)), ({"drug": "B"}, Score(0, 0, 3))),
        ],
    )
    def test_nothing_to_say(self, images):
        assert weakest_condition(tested_on(*images)) == ""
