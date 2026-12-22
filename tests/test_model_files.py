"""Models kept with their set: on disk, and attached to it on OMERO (docker)."""

import hashlib
import io
import json
import zipfile
from dataclasses import replace
from unittest.mock import patch

import numpy as np
import pytest

from omero_annotate_ai.errors import IntegrityError, RemoteError
from omero_annotate_ai.omero import model_files
from omero_annotate_ai.omero.omero_functions import (
    create_tracking_table,
    delete_training_set,
    find_model_files,
)
from omero_annotate_ai.processing.model_record import ModelInfo
from omero_annotate_ai.rows import Row

# More than one block, and not a whole number of them.
WEIGHTS = bytes(range(256)) * (model_files.BLOCK // 256 * 2 + 77)


def info_for(weights: bytes = WEIGHTS, **changes) -> ModelInfo:
    info = ModelInfo(
        name="Organoids v1",
        file_id=None,
        created="2026-12-21T10:00:00+00:00",
        trained_on=20,
        score={"images": 5, "truth": 91, "matched": 83, "extra": 6},
        score_half=None,
        digest=hashlib.sha256(weights).hexdigest(),
        record={"images": [{"image": "omero:image:1", "conditions": {"dose": "1 µM"}}]},
    )
    return replace(info, **changes)


@pytest.fixture
def trained(tmp_path):
    path = tmp_path / "trained" / "model"
    path.parent.mkdir()
    path.write_bytes(WEIGHTS)
    return path


@pytest.mark.unit
class TestOnDisk:
    def test_saved_models_are_listed_newest_first(self, tmp_path, trained):
        folder = tmp_path / "set" / "models"
        old = info_for()
        new = info_for(b"other", name="Organoids v2", created="2026-12-22T09:00:00")
        path = model_files.save_model(folder, trained, old)
        trained.write_bytes(b"other")
        model_files.save_model(folder, trained, new)
        assert path == folder / old.file_name
        assert path.read_bytes() == WEIGHTS
        assert model_files.local_models(folder) == [new, old]

    def test_a_model_or_record_alone_is_not_listed(self, tmp_path, trained):
        folder = tmp_path / "models"
        assert model_files.local_models(folder) == []
        path = model_files.save_model(folder, trained, info_for())
        (folder / "notes.json").write_text("{}")
        assert len(model_files.local_models(folder)) == 1
        path.unlink()
        assert model_files.local_models(folder) == []


@pytest.fixture
def table_id(omero_conn, omero_seed):
    """A set on two containers, removed afterwards."""
    row = Row(image_id=omero_seed.image_ids[0], image_name="a", annotation_id="a_0_0")
    with patch("builtins.print"):
        table = create_tracking_table(
            omero_conn, [row], "oai_models", "dataset", [omero_seed.dataset_id]
        )
        project = omero_conn.getObject("Project", omero_seed.project_id)
        project.linkAnnotation(omero_conn.getObject("FileAnnotation", table))
        yield table
        delete_training_set(omero_conn, table, dry_run=False)


@pytest.fixture
def other_computer(docker_omero_server):
    from tests.conftest import _connect

    conn = _connect(docker_omero_server)
    assert conn is not None
    yield conn
    conn.close()


@pytest.mark.docker
@pytest.mark.integration
class TestOnOmero:
    def test_another_computer_lists_and_fetches_the_same_model(
        self, omero_conn, other_computer, table_id, trained, tmp_path
    ):
        info = info_for()
        told: list[tuple[int, int]] = []
        file_id = model_files.attach(
            omero_conn, table_id, trained, info, progress=lambda *n: told.append(n)
        )
        assert told[-1] == (len(WEIGHTS), len(WEIGHTS)) and len(told) == 3

        (listed,) = model_files.list_models(other_computer, table_id)
        assert listed == replace(info, file_id=file_id)
        assert listed.record == info.record
        folder = tmp_path / "other" / "models"
        path = model_files.fetch(other_computer, table_id, listed, folder)
        assert path.read_bytes() == WEIGHTS
        assert model_files.local_models(folder) == [listed]

        # There already: not downloaded again. Changed on disk: replaced.
        with patch.object(model_files, "atomic_write") as write:
            assert model_files.fetch(other_computer, table_id, listed, folder) == path
            write.assert_not_called()
        path.write_bytes(b"half")
        model_files.fetch(other_computer, table_id, listed, folder)
        assert path.read_bytes() == WEIGHTS

    def test_attached_where_the_table_is_and_readable_in_omero(
        self, omero_conn, omero_seed, table_id, trained
    ):
        info = info_for()
        found = {"a_0_0": np.ones((8, 8), np.uint16)}
        trained = model_files.save_model(
            trained.parent / "models", trained, info, found
        )
        file_id = model_files.attach(omero_conn, table_id, trained, info)
        for kind, container in (
            ("Dataset", omero_seed.dataset_id),
            ("Project", omero_seed.project_id),
        ):
            linked = {
                a.getId(): a
                for a in omero_conn.getObject(kind, container).listAnnotations()
            }
            assert linked[file_id].getFile().getName() == info.file_name
            (outlines, record) = (
                next(
                    a
                    for a in linked.values()
                    if getattr(a, "getFile", None)
                    and a.getFile().getName() == f"{info.file_name}{end}"
                )
                for end in (".found.zip", ".json")
            )
        about = linked[file_id].getDescription()
        assert about.startswith(f"omero-annotate-ai:{table_id}:model:organoids-v1_")
        assert "trained on 20 images" in about
        with zipfile.ZipFile(
            io.BytesIO(b"".join(outlines.getFileInChunks()))
        ) as archive:
            assert archive.namelist() == ["a_0_0.tif"]
        text = json.loads(b"".join(record.getFileInChunks()))
        assert text["file_id"] == file_id and text["score"]["matched"] == 83

    def test_deleting_a_model_keeps_the_others(self, omero_conn, table_id, trained):
        for info in (info_for(), info_for(b"other", name="v2")):
            model_files.attach(omero_conn, table_id, trained, info)
        first, second = model_files.list_models(omero_conn, table_id)
        model_files.delete(omero_conn, table_id, first)
        assert model_files.list_models(omero_conn, table_id) == [second]
        assert len(find_model_files(omero_conn, table_id)) == 2  # and its record

    def test_works_from_another_group(self, omero_conn, table_id, trained, tmp_path):
        user_group = "1"  # OMERO's own group "user": holds no data
        omero_conn.SERVICE_OPTS.setOmeroGroup(user_group)
        try:
            model_files.attach(omero_conn, table_id, trained, info_for())
            (listed,) = model_files.list_models(omero_conn, table_id)
            model_files.fetch(omero_conn, table_id, listed, tmp_path / "models")
            assert omero_conn.SERVICE_OPTS.getOmeroGroup() == user_group
        finally:
            omero_conn.SERVICE_OPTS.setOmeroGroup("-1")

    def test_a_stopped_upload_leaves_nothing(self, omero_conn, table_id, trained):
        def stop(done: int, total: int) -> None:
            raise KeyboardInterrupt

        with pytest.raises(KeyboardInterrupt):
            model_files.attach(omero_conn, table_id, trained, info_for(), progress=stop)
        assert find_model_files(omero_conn, table_id) == {}
        assert model_files.list_models(omero_conn, table_id) == []

    def test_a_model_without_its_record_is_not_listed_but_deleted(
        self, omero_conn, table_id, trained
    ):
        class Died(BaseException):
            pass

        with (
            patch.object(ModelInfo, "to_json", side_effect=Died),
            patch.object(model_files, "_remove"),  # the program died: no cleaning up
            pytest.raises(Died),
        ):
            model_files.attach(omero_conn, table_id, trained, info_for())
        assert model_files.list_models(omero_conn, table_id) == []
        (left,) = find_model_files(omero_conn, table_id)
        assert delete_training_set(omero_conn, table_id)["models"] == [left]

    def test_a_file_that_is_not_the_attached_model_is_refused(
        self, omero_conn, table_id, trained, tmp_path
    ):
        file_id = model_files.attach(
            omero_conn, table_id, trained, info_for(b"something else")
        )
        (listed,) = model_files.list_models(omero_conn, table_id)
        assert listed.file_id == file_id
        with pytest.raises(IntegrityError, match="did not arrive"):
            model_files.fetch(omero_conn, table_id, listed, tmp_path)
        assert not any(tmp_path.glob("organoids*"))

    def test_deleting_the_set_deletes_its_models_and_only_those(
        self, omero_conn, omero_seed, trained, tmp_path
    ):
        tables = []
        for i in range(2):
            row = Row(
                image_id=omero_seed.image_ids[i], image_name="a", annotation_id="a_0_0"
            )
            with patch("builtins.print"):
                tables.append(
                    create_tracking_table(
                        omero_conn, [row], f"m{i}", "dataset", [omero_seed.dataset_id]
                    )
                )
        ids = [
            model_files.attach(omero_conn, table, trained, info_for())
            for table in tables
        ]
        with patch("builtins.print"):
            report = delete_training_set(omero_conn, tables[0], dry_run=False)
        assert ids[0] in report["models"] and len(report["models"]) == 2
        assert all(
            omero_conn.getObject("FileAnnotation", i) is None for i in report["models"]
        )
        (kept,) = model_files.list_models(omero_conn, tables[1])
        assert kept.file_id == ids[1]
        with pytest.raises(RemoteError, match="not on OMERO"):
            model_files.list_models(omero_conn, tables[0])
        with patch("builtins.print"):
            delete_training_set(omero_conn, tables[1], dry_run=False)
        with pytest.raises(RemoteError):
            model_files.fetch(omero_conn, tables[1], kept, tmp_path)
