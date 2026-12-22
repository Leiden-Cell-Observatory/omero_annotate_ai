"""What an export says about people and computers."""

import dataclasses
import json

import numpy as np
import pytest
import tifffile
from bioimage_annotation_schema import datamodel as bas
from bioimage_annotation_schema import read_set

from omero_annotate_ai.bundle import input_path, mask_path, read_pixel_size
from omero_annotate_ai.candidates import check_folder
from omero_annotate_ai.core.annotation_config import (
    AnnotationConfig,
    SessionRecord,
    create_default_config,
)
from omero_annotate_ai.errors import ConfigError, IntegrityError
from omero_annotate_ai.history import read_file
from omero_annotate_ai.processing.model_record import ModelInfo
from omero_annotate_ai.rows import read_rows
from omero_annotate_ai.sharing import (
    copying,
    public_config,
    public_names,
    public_uris,
    without_paths,
)
from omero_annotate_ai.sources.uri import normalize_zarr_uri
from tests.fakes import annotate, create_set, omero_set, reopen

pytestmark = pytest.mark.unit

ORCID = "https://orcid.org/0000-0000-0000-0001"
ADA = bas.Person(first_name="Ada", last_name="Example", orcid=ORCID)


@pytest.mark.parametrize(
    ("text", "public"),
    [
        (
            "cellpose:/home/ada/models/nuclei_4 diameter=30",
            "cellpose:nuclei_4 diameter=30",
        ),
        (r"C:\Users\Ada Example\models\nuclei.pt", "nuclei.pt"),
        (r"see \\server\lab\ada\notes.txt", "see notes.txt"),
        ("file:///data/ada/a.tif", "a.tif"),
        ("~/work/a.tif", "a.tif"),
        ("/home/ada", "home folder"),
        ("in /mnt/home/ada and /data/ada/b", "in home folder"),
        (r"C:\Users\Ada Example", "home folder"),
        ("/data/ada/plate.zarr/B/2/0", "plate.zarr/B/2/0"),
        ("https://example.org/a/b.zarr/0", "https://example.org/a/b.zarr/0"),
        ("omero:image:5", "omero:image:5"),
        ("DMSO / taxol / none, 1/2 mg/ml", "DMSO / taxol / none, 1/2 mg/ml"),
        ("models/nuclei.pt", "models/nuclei.pt"),
    ],
)
def test_paths_lose_their_folders(text, public):
    assert without_paths(text) == public
    assert without_paths({"a": [text, 1]}) == {"a": [public, 1]}


def test_two_stores_of_one_name_are_told_apart():
    config = create_default_config().model_copy(update={"source": "zarr"})
    config.zarr.uris = ["/a/p.zarr", "/b/p.zarr", "https://example.org/p.zarr"]
    first, second = (normalize_zarr_uri(uri) for uri in config.zarr.uris[:2])
    assert public_uris(config) == {first: "p.zarr", second: "2-p.zarr"}


class TestNames:
    def _config(self, *users):
        config = create_default_config()
        config.sessions = [
            SessionRecord(id=i, started=config.created, user=user)
            for i, user in enumerate(users, start=1)
        ]
        return config

    def test_numbers_follow_the_first_session(self):
        config = self._config("bob", "ada", "bob", None, "eve")
        assert public_names(config) == {
            "bob": "annotator 1",
            "ada": "annotator 2",
            "eve": "annotator 3",
        }

    def test_choosing_a_name_changes_nobody_elses(self):
        config = self._config("ada", "bob")
        config.extensions["omero_annotate_ai"] = {
            "publish": {"people": {"ada": ADA.model_dump()}}
        }
        assert public_names(config) == {"ada": "Ada Example", "bob": "annotator 2"}


@pytest.fixture
def two_people(tmp_path):
    """aexample and btest outlined; aexample wrote a note; a model was trained."""
    config, source, omero = omero_set(tmp_path, 4)
    source.channels = ("DAPI",)
    config.license = "CC-BY-4.0"
    ts = create_set(config, source, omero, tmp_path / "home")
    ts.conn.getUser.return_value.getName.return_value = "aexample"
    annotate(ts, limit=2, note="ask btest about image 3")
    other = reopen(ts, source, omero, user="btest", home=tmp_path / "other")
    annotate(other, limit=1)
    ts.refresh(sessions=True)
    omero.models = [
        ModelInfo(
            "Nuclei",
            7,
            "2026-12-01T10:00:00+00:00",
            2,
            {"images": 1, "truth": 10, "matched": 8, "extra": 1},
            "0" * 64,
            {"images": [], "training": {"start": "/home/aexample/models/start.pt"}},
        )
    ]
    return ts, other, omero


class TestHistory:
    def test_leaves_without_login_names_and_paths(self, two_people):
        ts, other, _ = two_people
        drawn = next(r.annotation_id for r in other.rows if r.session == 2)
        other.conn.getUser.return_value.getName.return_value = "cexample"
        other.history.check([drawn])  # somebody who never had a session
        other.history.publish()
        ts.refresh(sessions=True)
        event = dataclasses.replace(
            ts.history.events[0],
            time="2030-01-01T00:00:00+00:00",
            made_with="cellpose4:/home/aexample/own.pt",
        )
        ts.history._add([event])
        folder = ts.write_ro_crate().parent
        told = read_file(folder)
        assert [(e.who, e.action) for e in told] == [
            ("annotator 1", "drawn"),
            ("annotator 1", "drawn"),
            ("annotator 2", "drawn"),
            ("annotator 3", "checked"),
            ("annotator 1", "drawn"),
        ]
        assert told[-1].made_with == "cellpose4:own.pt"
        assert not (folder / "history").exists()
        crate = (folder / "ro-crate-metadata.json").read_text(encoding="utf-8")
        assert '"history.csv"' in crate


def _texts(folder):
    return {
        p.relative_to(folder).as_posix(): p.read_text(encoding="utf-8")
        for p in folder.rglob("*")
        if p.suffix in (".csv", ".yaml", ".json")
    }


class TestSharedFolder:
    def test_no_login_name_path_or_note_leaves(self, two_people, tmp_path):
        ts, _, _ = two_people
        ts.rows[0].segmented_with = "cellpose:/home/aexample/m.pt"
        folder = ts.write_ro_crate().parent
        texts = _texts(folder)
        assert {
            "config.yaml",
            "tracking_table.csv",
            "candidates.csv",
            "annotation-set.yaml",
            "annotation-records.csv",
            "ro-crate-metadata.json",
        } <= set(texts)
        for name, text in texts.items():
            for private in ("aexample", "btest", str(tmp_path)):
                assert private not in text, (private, name)
        people = [s.annotator for s in read_set(folder).sessions]
        assert people == ["annotator 1", "annotator 2"]
        # The set itself still knows
        assert {s.user for s in ts.config.sessions} == {"aexample", "btest"}
        assert ts.config.sessions[0].note

    def test_a_person_can_choose_to_be_named(self, two_people):
        ts, other, _ = two_people
        ts.name_me(ADA)
        assert ts.my_name == ADA
        other.share_notes(True)  # on another computer: keeps aexample's choice
        ts.refresh(sessions=True)
        folder = ts.write_ro_crate().parent
        described = read_set(folder)
        assert [s.annotator for s in described.sessions] == [
            "Ada Example",
            "annotator 2",
        ]
        assert [p.orcid for p in described.methodology.annotators] == [ORCID]
        assert described.sessions[0].note == "ask btest about image 3"
        crate = json.loads((folder / "ro-crate-metadata.json").read_text("utf-8"))
        person = next(e for e in crate["@graph"] if e.get("name") == "Ada Example")
        assert person["identifier"] == ORCID
        for name in ("tracking_table.csv", "history.csv", "candidates.csv"):
            assert b"\r" not in (folder / name).read_bytes()  # also on Windows
        (folder / "croissant.json").write_text('"Ada Example"')  # an earlier export
        ts.write_ro_crate()
        assert (folder / "croissant.json").exists()  # nothing changed
        ts.name_me(None)
        folder = ts.write_ro_crate().parent
        assert not (folder / "croissant.json").exists()
        assert read_set(folder).sessions[0].annotator == "annotator 1"
        assert "Example" not in "".join(_texts(folder).values())

    def test_images_and_masks_come_with_their_pixel_size(self, two_people):
        ts, _, _ = two_people
        folder = ts.write_ro_crate().parent
        done = [r for r in ts.rows if r.processed]
        assert len(done) == 3  # btest's too, whose files are on another computer
        for row in done:
            for path in (
                input_path(folder, row.annotation_id),
                mask_path(folder, row.annotation_id),
            ):
                assert read_pixel_size(path)[1:] == pytest.approx((0.325, 0.325))
        own = read_set(folder).extensions["omero_annotate_ai"]
        assert own["images"] == {
            "pixel_size_um": {"x": 0.325, "y": 0.325, "z": 1.0},
            "channels": ["DAPI"],
        }

    def test_the_choice_can_be_checked_from_the_copy(self, two_people):
        assert check_folder(two_people[0].write_ro_crate().parent).same

    def test_the_copy_opens_as_a_config_and_a_table(self, two_people):
        ts, _, _ = two_people
        folder = ts.write_ro_crate().parent
        config = AnnotationConfig.from_yaml(folder / "config.yaml")
        assert config.license == "CC-BY-4.0"
        rows = read_rows(folder / "tracking_table.csv")
        assert [r.mask_digest for r in rows] == [r.mask_digest for r in ts.rows]

    def test_an_image_left_out_later_leaves_the_folder(self, two_people):
        ts, _, _ = two_people
        folder = ts.write_ro_crate().parent
        row = next(r for r in ts.rows if r.processed)
        row.mark_excluded(session=1)
        ts.write_ro_crate()
        assert not mask_path(folder, row.annotation_id).exists()

    def test_outlining_on_does_not_mix_with_the_copy(self, two_people, tmp_path):
        ts, _, _ = two_people
        steps = copying(ts, tmp_path / "copy")
        assert next(steps) == (1, 3)
        annotate(ts, limit=1)
        assert [done for done, _ in steps] == [2, 3]
        rows = read_rows(tmp_path / "copy" / "tracking_table.csv")
        assert sum(r.processed for r in rows) == 3
        for row in rows:
            there = mask_path(tmp_path / "copy", row.annotation_id).exists()
            assert there == row.processed

    def test_a_changed_mask_stops_the_export(self, two_people):
        ts, _, omero = two_people
        row = next(r for r in ts.rows if r.processed)
        tifffile.imwrite(
            mask_path(ts.bundle_dir, row.annotation_id), np.zeros((16, 16), np.uint16)
        )
        omero.labels.clear()
        with pytest.raises(IntegrityError, match="no longer hold"):
            ts.write_ro_crate()

    def test_never_into_the_folder_of_the_set(self, two_people):
        ts, _, _ = two_people
        with pytest.raises(ValueError, match="inside"):
            ts.write_ro_crate(ts.bundle_dir)

    def test_without_a_licence_nothing_is_written(self, two_people):
        ts, _, _ = two_people
        ts.describe(license=None)
        with pytest.raises(ConfigError, match="licence"):
            ts.write_ro_crate()
        assert not ts.shared_dir().exists()


def test_blind_labelling_is_told(two_people):
    ts, _, _ = two_people
    ts._config.display.blind = True
    told = public_config(ts.config)
    assert "blind labelling" in told.methodology.method_description
    assert public_config(told).methodology == told.methodology  # not twice


class TestKnownIssue:
    WORDS = "The model misses most where drug is /home/aexample/plates/taxol."

    def test_a_condition_the_model_does_worse_under_is_told(self, two_people):
        ts, _, _ = two_people
        ts.describe(notes="Plate 3 was seeded late.")
        ts._config.extensions["omero_annotate_ai"] = {
            "run": {"weakest": {"words": self.WORDS, "condition": ["drug", "taxol"]}}
        }
        folder = ts.write_ro_crate().parent
        told = read_set(folder).notes
        assert told == (
            "Plate 3 was seeded late.\n\nThe model misses most where drug is taxol. "
            "This concerns images whose labels no person checked."
        )
        shared = AnnotationConfig.from_yaml(folder / "config.yaml")
        assert shared.notes == told
        assert public_config(shared).notes == told  # not twice in a copy of a copy
        for name, text in _texts(folder).items():
            for private in ("aexample", "btest"):
                assert private not in text, (private, name)
        assert ts.config.notes == "Plate 3 was seeded late."

    def test_nothing_is_said_without_one(self, two_people):
        ts, _, _ = two_people
        assert read_set(ts.write_ro_crate().parent).notes is None


class TestModels:
    def test_the_crate_lists_the_models_with_their_record(self, two_people):
        ts, _, _ = two_people
        folder = ts.write_ro_crate().parent
        crate = json.loads((folder / "ro-crate-metadata.json").read_text("utf-8"))
        by_id = {e["@id"]: e for e in crate["@graph"]}
        model = by_id["#model-nuclei_00000000"]
        assert "found 8 of 10" in model["description"]
        assert {"@id": model["@id"]} in by_id["./"]["mentions"]
        record = by_id[model["subjectOf"]["@id"]]
        assert {"@id": record["@id"]} in by_id["./"]["hasPart"]
        kept = ModelInfo.from_json((folder / record["@id"]).read_text("utf-8"))
        assert kept.record["training"]["start"] == "start.pt"
        assert dataclasses.replace(kept, record={}) == dataclasses.replace(
            ts.models()[0], record={}
        )
