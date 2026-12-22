"""The record that travels with a trained model."""

import io
import json
import shlex
import zipfile
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pytest
import tifffile

from omero_annotate_ai.annotators import ScriptedAnnotator
from omero_annotate_ai.bundle import pixel_digest
from omero_annotate_ai.cli import _build_parser, parse_set
from omero_annotate_ai.core.annotation_config import (
    OWN_EXTENSION,
    AnnotationConfig,
)
from omero_annotate_ai.omero import model_files
from omero_annotate_ai.processing.model_record import (
    ModelInfo,
    Weakest,
    describe_model,
    file_sha256,
    outdated,
    total,
    weakest_condition,
    weakest_kept,
)
from omero_annotate_ai.processing.scoring import Score, match_objects
from omero_annotate_ai.processing.training_functions import export_training_set
from tests.fakes import annotate, create_set, image_mask, omero_set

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

    def test_a_score_can_be_counted_again_after_a_correction(self, tmp_path):
        ts, export, result = trained_set(tmp_path)
        found, scores = {}, {}
        for number, key in enumerate(ids_to_test_on(ts)):
            row = next(r for r in ts.rows if r.annotation_id == key)
            found[key] = np.full((16, 16), 5 * number, np.uint32)  # nothing, then all
            scores[key] = match_objects(ts.saved_mask(row), found[key])
        info = describe_model(
            "m",
            ts.config,
            export,
            result,
            scores,
            scored_by="cellpose4:m version=4.2.1.1 device=cuda dtype=bfloat16",
            found=found,
        )
        folder = ts.bundle_dir / "models"
        model_files.save_model(folder, Path(result["model_path"]), info, found)
        ts.review(
            ScriptedAnnotator(image_mask, review_fn=lambda _, mask: mask * 0),
            ids=ids_to_test_on(ts),
        )

        (kept,) = model_files.local_models(folder)
        scoring = kept.record["scoring"]
        assert scoring["rule"]["same_object_iou"] == 0.5
        assert "dtype=bfloat16" in scoring["model"]
        again = {}
        with zipfile.ZipFile(folder / f"{kept.file_name}.found.zip") as archive:
            for image in kept.record["images"]:
                if "score" not in image:
                    continue
                key = image["annotation_id"]
                labels = tifffile.imread(io.BytesIO(archive.read(f"{key}.tif")))
                assert pixel_digest(labels) == image["found_digest"]
                truth = ts.history.mask(key, image["mask_digest"])
                again[key] = match_objects(truth, labels)
        assert again == scores
        assert total(again) == {"images": 2, "truth": 2, "matched": 1, "extra": 0}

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

    def test_a_very_deep_one_is_refused_too(self):
        with pytest.raises(ValueError, match="Not a model record"):
            ModelInfo.from_json("[" * 200_000)

    @pytest.mark.parametrize(
        "changes",
        [
            {"digest": "/../../y"},  # part of the file name: out of the folder
            {"digest": "0" * 63},
            {"digest": 7},
            {"name": None},
            {"created": "yesterday"},
            {"created": None},
            {"score": {"images": 1}},
            {"score": {"images": 1, "truth": "9", "matched": 1, "extra": 0}},
            {"score_half": [1]},
            {"score_half": {}},
            {"score": {"images": 1, "truth": 2, "matched": -1, "extra": 0}},
            {"record": []},
        ],
    )
    def test_a_record_somebody_tampered_with_is_refused(self, tmp_path, changes):
        _, info = described(tmp_path)
        data = {**json.loads(info.to_json()), **changes}
        with pytest.raises(ValueError):
            ModelInfo.from_json(json.dumps(data))

    @pytest.mark.parametrize("name", ["../../x", "..", "C:\\x", "a/b\0c", "n" * 999])
    def test_no_name_leads_out_of_the_folder(self, tmp_path, name):
        _, info = described(tmp_path)
        file_name = replace(info, name=name).file_name
        assert Path(file_name).name == file_name and len(file_name) < 100
        assert not set(file_name) & set("/\\:\0")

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
        weakest = weakest_condition(info)
        assert weakest.words == (
            "The model misses most where drug is 10 µM: it found 12 of 20 objects in 2 "
            "test images, against 70 of 71 in the others. Its counts come out too low "
            "there, which can look like a real difference."
        )
        assert weakest.condition == ("drug", "10 µM")

    @pytest.mark.parametrize(
        "images",
        [
            [({"drug": "none"}, Score(4, 4, 0)), ({"drug": "B"}, Score(4, 1, 0))],
            # however large the gap: another image of B may be quite different
            [({"drug": "none"}, Score(40, 40, 0))] * 3
            + [({"drug": "B"}, Score(40, 1, 0))],
            [({"drug": "none"}, Score(20, 20, 0))] * 2
            + [({"drug": "B"}, Score(1, 0, 0))] * 2,
        ],
    )
    def test_too_few_test_images_to_tell(self, images):
        weakest = weakest_condition(tested_on(*images))
        assert weakest.words.startswith("Too few test images to tell")
        assert weakest.condition is None

    def test_a_gap_that_may_be_chance_is_not_told(self):
        info = tested_on(
            *[({"drug": "none"}, Score(20, 19, 0))] * 2,
            *[({"drug": "B"}, Score(20, 18, 0))] * 2,
        )
        assert weakest_condition(info) == Weakest()

    def test_drawn_but_not_there_counts_too_high(self):
        info = tested_on(
            *[({"drug": "none"}, Score(30, 29, 1))] * 2,
            *[({"drug": "B"}, Score(30, 29, 14))] * 2,
        )
        weakest = weakest_condition(info)
        assert weakest.condition == ("drug", "B")
        assert weakest.words == (
            "The model draws most objects that are not there where drug is B: 28 of "
            "the 86 it drew in 2 test images, against 2 of 60 in the others. Its counts "
            "come out too high there, which can look like a real difference."
        )

    def test_no_direction_when_the_errors_make_up_for_each_other(self):
        info = tested_on(
            *[({"drug": "none"}, Score(30, 30, 0))] * 2,
            *[({"drug": "B"}, Score(30, 18, 12))] * 2,
        )
        words = weakest_condition(info).words
        assert "misses most where drug is B" in words
        assert "It also draws most objects that are not there" in words
        assert words.endswith("A difference in counts there can come from the model.")
        assert "too low" not in words and "too high" not in words

    def test_one_odd_image_does_not_make_a_condition(self):
        """Its objects go wrong together, so they count for less than their number."""
        fine = [({"drug": "none"}, Score(40, 39, 0))] * 3
        odd = [Score(40, 15, 0), Score(40, 39, 0), Score(40, 39, 0)]
        info = tested_on(*fine, *[({"drug": "B"}, s) for s in odd])
        weakest = weakest_condition(info)
        assert weakest.condition is None
        assert weakest.words.startswith("Too few test images to tell")

    def test_chance_alone_is_hardly_ever_reported(self):
        """The model does as well everywhere; its images differ as real ones do."""
        rng = np.random.default_rng(1)

        def image(drug, found=0.9):
            right = rng.binomial(40, rng.beta(found * 35, (1 - found) * 35))
            return {"drug": drug}, Score(40, int(right), int(rng.binomial(4, 0.5)))

        def named(**found):
            tests = [image(d, found.get(d, 0.9)) for d in "ABC" for _ in range(4)]
            return weakest_condition(tested_on(*tests)).condition

        assert sum(named() is not None for _ in range(200)) <= 10
        assert sum(named(B=0.55) == ("drug", "B") for _ in range(50)) >= 45

    def test_what_a_set_keeps_of_it(self, tmp_path):
        ts, _ = described(tmp_path)
        config = ts.config
        assert weakest_kept(config) == Weakest()
        kept = Weakest("Misses most in B.", ("drug", "B"))
        config.extensions[OWN_EXTENSION] = {"run": {"weakest": asdict(kept)}}
        again = AnnotationConfig.from_yaml(config.to_yaml())
        assert weakest_kept(again) == kept
        rows = ts.rows[:1]
        rows[0].well_metadata = {"drug": "A"}
        assert not kept.concerns(rows)
        rows[0].well_metadata = {"drug": "B"}
        assert kept.concerns(rows) and not Weakest("Too few").concerns(rows)

    def test_many_conditions_make_one_gap_more_likely_by_chance(self):
        def info(others: int):
            return tested_on(
                *[({"drug": "B"}, Score(10, 7, 0))] * 2,
                *[({"drug": f"A{i % others}"}, Score(10, 10, 0)) for i in range(12)],
            )

        assert weakest_condition(tested_on()).condition is None
        few, many = weakest_condition(info(1)), weakest_condition(info(6))
        assert few.condition == many.condition == ("drug", "B")
        close = [({"drug": "B"}, Score(10, 8, 0))] * 2
        rest = [Score(10, 9, 0), Score(10, 10, 0)] * 6
        one = tested_on(*close, *[({"drug": "A"}, s) for s in rest])
        assert weakest_condition(one) == Weakest()

    @pytest.mark.parametrize(
        "images",
        [
            (),
            (({}, Score(4, 1, 0)), ({}, Score(4, 4, 0))),  # no conditions known
            (({"drug": "A"}, Score(4, 1, 0)), ({"drug": "A"}, Score(4, 4, 0))),
            [({"drug": d}, Score(10, 9, 0)) for d in ("A", "A", "B", "B")],
        ],
    )
    def test_nothing_to_say(self, images):
        assert weakest_condition(tested_on(*images)) == Weakest()
