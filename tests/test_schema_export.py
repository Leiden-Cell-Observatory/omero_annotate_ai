"""A training set as Bioimage Annotation Schema documents, and its RO-Crate,
Croissant and bioimage.io descriptions."""

import json
from pathlib import Path

import pytest
import yaml
from bioimage_annotation_schema import check_documents, read_records, read_set
from bioimage_annotation_schema import datamodel as bas
from bioimage_annotation_schema.bioimageio import BioimageioNotReady
from bioimage_annotation_schema.crate import METADATA_FILE, SPEC, build_ro_crate
from bioimage_annotation_schema.croissant import SPEC as CROISSANT_SPEC
from bioimage_annotation_schema.croissant import CroissantNotReady

from omero_annotate_ai import provenance
from omero_annotate_ai.bundle import mask_path
from omero_annotate_ai.core.annotation_config import (
    SessionRecord,
    create_default_config,
)
from omero_annotate_ai.rows import Row
from omero_annotate_ai.schema_export import (
    SPLIT_REPORT_FILE,
    annotation_records,
    annotation_set,
    presegment_tools,
    selection,
    write_schema_documents,
    write_split_report,
)
from tests.fakes import annotate, create_set, make_mifa_ready, omero_set


def _config():
    config = create_default_config()
    config.license = "CC-BY-4.0"
    return config


def _crate(tmp_path, *, n_images=3, limit=2, note="nuclei only", storage="omero"):
    config, source, omero = omero_set(tmp_path, n_images=n_images)
    config.storage, config.license = storage, "CC-BY-4.0"
    if storage == "local":  # no connection to read the server from
        config.omero_server = bas.OmeroServer(host="fake.omero:4064")
    config.authors = [
        bas.Person(
            first_name="A.",
            last_name="Researcher",
            affiliations=[bas.Organisation(name="Lab")],
        )
    ]
    ts = create_set(config, source, omero, tmp_path / "home")
    annotate(ts, limit=limit, note=note)
    ts.share_notes(True)
    path = ts.write_ro_crate()
    crate = json.loads(path.read_text(encoding="utf-8"))
    return ts, path, crate, {e["@id"]: e for e in crate["@graph"]}


def _identifiers(by_id, entity):
    """``{propertyID: value}`` of a file's identifier PropertyValues."""
    return {
        by_id[i["@id"]]["propertyID"]: by_id[i["@id"]]["value"]
        for i in _many(entity["identifier"])
    }


def _many(value):
    """A property value as a list (RO-Crate writes one value without a list)."""
    return value if isinstance(value, list) else [value]


def _refs(value):
    """Every ``{"@id": ...}`` reference inside a property value."""
    if isinstance(value, dict):
        return [value["@id"]] if set(value) == {"@id"} else []
    if isinstance(value, list):
        return [ref for item in value for ref in _refs(item)]
    return []


@pytest.mark.unit
class TestRoCrate:
    def test_descriptor_and_root_follow_the_spec(self, tmp_path):
        ts, path, crate, by_id = _crate(tmp_path)

        assert path == ts.shared_dir() / METADATA_FILE
        assert crate["@context"] == f"{SPEC}/context"
        descriptor = by_id[METADATA_FILE]
        assert descriptor["conformsTo"] == {"@id": SPEC}
        assert descriptor["about"] == {"@id": "./"}
        root = by_id["./"]
        assert root["@type"] == "Dataset"
        for key in ("name", "description", "datePublished", "license"):
            assert root[key], key
        assert by_id[root["license"]["@id"]]["name"] == "CC-BY-4.0"
        assert by_id[_many(root["author"])[0]["@id"]]["name"] == "A. Researcher"

    def test_flat_graph_with_every_reference_defined(self, tmp_path):
        _, _, crate, by_id = _crate(tmp_path)

        assert len(by_id) == len(crate["@graph"])  # ids are unique
        for entity in crate["@graph"]:
            for key, value in entity.items():
                if key.startswith("@") or key == "conformsTo":
                    continue
                assert not (isinstance(value, dict) and set(value) != {"@id"}), (
                    entity["@id"],
                    key,
                )
                for ref in _refs(value):
                    assert ref in by_id, (entity["@id"], key, ref)

    def test_files_exist_and_masks_point_to_their_images(self, tmp_path):
        ts, _, _, by_id = _crate(tmp_path)

        parts = [p["@id"] for p in by_id["./"]["hasPart"]]
        assert {
            "annotation-set.yaml",
            "annotation-records.csv",
            "split-report.yaml",
            "config.yaml",
            "tracking_table.csv",
        } <= set(parts)
        assert all((ts.shared_dir() / p).is_file() for p in parts)
        done = [r for r in ts.rows if r.processed]
        assert len(done) == 2
        for row in done:
            mask = by_id[f"annotation_output/{row.annotation_id}_mask.tif"]
            based_on = [ref["@id"] for ref in _many(mask["isBasedOn"])]
            assert based_on == [
                f"annotation_input/{row.annotation_id}.tif",
                row.image_uri,
            ]
            values = _identifiers(by_id, mask)
            assert values["pixel-sha256"] == row.mask_digest
            if row.mask_iscc:
                assert values["iscc"] == row.mask_iscc
        pending = next(r for r in ts.rows if not r.processed)
        assert f"annotation_output/{pending.annotation_id}_mask.tif" not in by_id

    def test_excluded_unit_lists_no_mask(self, tmp_path):
        ts, _, _, _ = _crate(tmp_path)
        unit = next(r for r in ts.rows if not r.processed)
        unit.mark_excluded(session=1)
        mask = mask_path(ts.shared_dir(), unit.annotation_id)
        mask.write_bytes(b"left over")  # e.g. kept after a conflicting upload

        crate = json.loads(ts.write_ro_crate().read_text(encoding="utf-8"))

        ids = {e["@id"] for e in crate["@graph"]}
        assert f"annotation_output/{unit.annotation_id}_mask.tif" not in ids

    def test_sessions_are_actions_with_agent_note_and_results(self, tmp_path):
        ts, _, _, by_id = _crate(tmp_path)

        (record,) = ts.config.sessions
        action = by_id[f"#session-{record.id}"]
        assert action["@type"] == "CreateAction"
        assert action["description"] == "nuclei only"
        assert action["actionStatus"] == "http://schema.org/CompletedActionStatus"
        software = [by_id[i["@id"]]["name"] for i in _many(action["instrument"])]
        assert any(name.startswith("omero-annotate-ai") for name in software)
        assert by_id[action["agent"]["@id"]]["@type"] == "Person"
        assert len(_many(action["result"])) == 2
        assert {"@id": action["@id"]} in _many(by_id["./"]["mentions"])

    def test_local_set_and_rewrite(self, tmp_path):
        ts, path, _, by_id = _crate(tmp_path, storage="local", limit=None)

        assert ts.is_local and len(by_id["./"]["hasPart"]) == 7 + 2 * 3
        ts.write_ro_crate()  # writing again replaces the file
        assert json.loads(path.read_text(encoding="utf-8"))["@graph"][1]["@id"] == "./"

    def test_without_the_provenance_extra_files_carry_only_the_digest(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(provenance, "_iscc_lib", lambda: None)
        ts, _, _, by_id = _crate(tmp_path)

        row = next(r for r in ts.rows if r.processed)
        assert row.mask_iscc is None
        mask = by_id[f"annotation_output/{row.annotation_id}_mask.tif"]
        assert _identifiers(by_id, mask) == {"pixel-sha256": row.mask_digest}

    def test_non_ascii_note_is_written_as_utf8(self, tmp_path):
        note = "Zellkerne – 5 µm, rand ✓"
        _, path, _, by_id = _crate(tmp_path, note=note)

        assert note in path.read_bytes().decode("utf-8")
        assert any(e.get("description") == note for e in by_id.values())

    def test_local_paths_never_enter_the_crate(self, tmp_path):
        local = "/home/someone/data/plate.zarr/A/1/0"
        url = "https://livingobjects.ebi.ac.uk/idr/zarr/v0.4/6001240.zarr"
        rows = [
            Row(image_uri=local, image_name="0", annotation_id="a_0_0"),
            Row(image_uri=url, image_name="6001240.zarr", annotation_id="b_0_0"),
        ]
        crate = build_ro_crate(
            annotation_set(_config()), annotation_records(rows), tmp_path
        )

        text = json.dumps(crate)
        assert "/home/someone" not in text
        ids = {e["@id"] for e in crate["@graph"]}
        assert url in ids
        assert any(i.startswith("#source-") for i in ids)

    def test_external_tool_session_names_the_tool_not_this_package(self):
        config = _config()
        started = config.created
        config.sessions = [
            SessionRecord(id=1, started=started, software_version="0.5.0"),
            SessionRecord(
                id=2,
                started=started,
                software_version="0.5.0",
                tool="Cellpose 4.0",
                model="cpsam",
            ),
            SessionRecord(id=3, started=started, tool="external tool"),
        ]
        sessions = annotation_set(config).sessions

        assert [(s.software, s.model) for s in sessions] == [
            ("omero-annotate-ai 0.5.0", None),
            ("Cellpose 4.0", "cpsam"),
            ("external tool", None),
        ]

    def test_similar_names_get_separate_entities(self, tmp_path):
        config = _config()
        started = config.created
        config.sessions = [
            SessionRecord(id=1, started=started, user="ab"),
            SessionRecord(id=2, started=started, user="a-b"),
        ]
        people = {"ab": ("A", "B"), "a-b": ("A-B", "C"), "x": ("Not", "Here")}
        config.extensions["omero_annotate_ai"] = {
            "publish": {
                "people": {
                    user: {"first_name": first, "last_name": last}
                    for user, (first, last) in people.items()
                }
            }
        }
        crate = build_ro_crate(annotation_set(config), [], tmp_path)

        people = [e for e in crate["@graph"] if e.get("@type") == "Person"]
        assert sorted(p["name"] for p in people) == ["A B", "A-B C"]


@pytest.mark.unit
class TestSchemaDocuments:
    """The set's folder holds the two schema documents, valid and complete."""

    def test_round_trip_through_the_schema_library(self, tmp_path):
        ts, _, _, _ = _crate(tmp_path, limit=2)

        annotation_set_ = read_set(ts.shared_dir())  # validated on read
        records = read_records(ts.shared_dir())
        assert annotation_set_.name == ts.config.name
        assert annotation_set_.sessions[0].note == "nuclei only"
        assert len(records) == len(ts.rows)
        by_id = {r.annotation_id: r for r in records}
        for row in ts.rows:
            record = by_id[row.annotation_id]
            assert record.image_uri == row.image_uri
            assert record.split == row.category
            assert record.status == ("annotated" if row.processed else "pending")
            if row.processed:
                assert record.mask_digest == row.mask_digest
                assert (ts.shared_dir() / record.mask_file).is_file()
                assert (ts.shared_dir() / record.input_file).is_file()

    def test_omero_ids_become_external_ids(self, tmp_path):
        ts, _, _, _ = _crate(tmp_path, limit=1)
        record = next(
            r for r in read_records(ts.shared_dir()) if r.status == "annotated"
        )
        row = next(r for r in ts.rows if r.annotation_id == record.annotation_id)
        assert json.loads(record.external_ids)["omero_label_image"] == str(row.label_id)

    def test_excluded_unit_has_status_and_no_mask(self, tmp_path):
        rows = [Row(image_uri="omero:image:1", image_name="a", annotation_id="a_0")]
        rows[0].mark_excluded(session=1)
        (record,) = annotation_records(rows)
        assert (record.status, record.mask_file) == ("excluded", None)

    def test_tools_come_from_the_ai_model_when_not_described(self):
        config = _config()
        (tool,) = annotation_set(config).methodology.tools
        assert (tool.name, tool.model.name) == ("micro-sam", "hvit_t_cells")

    @staticmethod
    def _rows(*values):
        return [
            Row(
                image_uri="omero:image:1",
                image_name="a",
                annotation_id=f"a_{i}",
                segmented_with=value,
            )
            for i, value in enumerate(values)
        ]

    def test_presegment_tools_one_per_distinct_value(self):
        rows = self._rows(
            "stardist:2D_versatile_fluo prob_thresh=0.5 pmin=1",
            "stardist:2D_versatile_fluo prob_thresh=0.5 pmin=1",
            "cellpose4:cp_nuclei#0123456789ab diameter=30",
            None,
        )
        tools = presegment_tools(rows)
        assert [(t.name, t.mode, t.model.name) for t in tools] == [
            ("stardist", "automatic", "2D_versatile_fluo"),
            ("cellpose4", "automatic", "cp_nuclei#0123456789ab"),
        ]
        assert tools[0].parameters == {"prob_thresh": 0.5, "pmin": 1.0}

    def test_presegment_tools_say_exactly_which_model(self):
        cellpose = "cellpose4:cpsam_v2 diameter=30 version=4.2.1.1 weights=01234567"
        rows = self._rows(f"{cellpose}; microsam:hvit_t_cells version=2.0.2", cellpose)
        first, clicks = presegment_tools(rows)
        assert (first.version, first.model.version) == ("4.2.1.1", "01234567")
        assert first.parameters == {"diameter": 30.0}
        assert (clicks.name, clicks.mode, clicks.version) == (
            "microsam",
            "interactive",
            "2.0.2",
        )

    def test_annotation_set_becomes_semi_automatic_with_proposals(self):
        config = _config()
        config.methodology.method = "manual"
        exported = annotation_set(config, self._rows("stardist:x pmin=1")).methodology
        assert exported.method == "semi_automatic"
        assert [t.name for t in exported.tools] == ["micro-sam", "stardist"]

    def test_annotation_set_without_proposals_is_unchanged(self):
        config = _config()
        config.methodology.method = "manual"
        exported = annotation_set(config, self._rows(None)).methodology
        assert exported.method == "manual"
        assert [t.name for t in exported.tools] == ["micro-sam"]

    def test_automatic_method_is_not_downgraded(self):
        config = _config()
        config.methodology.method = "automatic"
        exported = annotation_set(config, self._rows("stardist:x")).methodology
        assert exported.method == "automatic"

    def test_publication_address_is_exported(self):
        config = _config()
        config.url = "https://doi.org/10.5281/zenodo.0000000"
        assert annotation_set(config).url == config.url

    def test_omero_images_name_their_server(self, tmp_path):
        ts, _, _, by_id = _crate(tmp_path, limit=1)
        assert read_set(ts.shared_dir()).omero_server.host == "fake.omero:4064"
        assert by_id["omero:image:1"]["isPartOf"] == {"@id": "#omero-server"}

    def test_written_documents_pass_the_schema(self, tmp_path):
        config = _config()
        config.omero_server = bas.OmeroServer(host="omero.example.org:4064")
        rows = [Row(image_uri="omero:image:1", image_name="a", annotation_id="a_0")]
        set_path, records_path = write_schema_documents(config, rows, tmp_path)
        assert read_set(set_path).schema_version == "0.1.0"
        assert read_records(records_path)[0].status == "pending"
        assert (tmp_path / SPLIT_REPORT_FILE).is_file()

    def test_documents_with_proposals_pass_the_schema(self, tmp_path):
        config = _config()
        config.omero_server = bas.OmeroServer(host="omero.example.org:4064")
        rows = self._rows("stardist:2D_versatile_fluo prob_thresh=0.5", None)
        set_path, _ = write_schema_documents(config, rows, tmp_path)
        methodology = read_set(set_path).methodology
        assert methodology.method == "semi_automatic"
        assert methodology.tools[-1].parameters == {"prob_thresh": 0.5}

    def test_split_report_leaves_excluded_units_out(self, tmp_path):
        config = _config()
        config.split.unit = "well"
        config.split.rationale = "fields of one well share the same cells"
        rows = [
            Row(
                image_uri=f"omero:image:{i}",
                image_name=f"img{i}",
                annotation_id=f"a{i}",
                well="A1",
                category=category,
            )
            for i, category in enumerate(["training", "validation"])
        ]
        left_out = Row(
            image_uri="omero:image:9",
            image_name="img9",
            annotation_id="a9",
            well="B2",
            category="test",
        )
        left_out.mark_excluded(session=1)
        rows.append(left_out)
        write_split_report(config, rows, tmp_path)

        report = yaml.safe_load(
            (tmp_path / SPLIT_REPORT_FILE).read_text(encoding="utf-8")
        )
        assert report["split_unit"] == "well"
        assert report["wells"]["spanning_splits"] == ["A1"]  # excluded B2 left out
        assert report["wells"]["total"] == 1
        assert "1 of 1 wells" in report["summary"]
        assert "share the same cells" in report["summary"]

    def test_split_report_is_listed_in_the_crate(self, tmp_path):
        ts, _, _, by_id = _crate(tmp_path)
        assert (ts.shared_dir() / SPLIT_REPORT_FILE).is_file()
        assert SPLIT_REPORT_FILE in by_id

    def test_iscc_codes_come_with_how_they_were_made(self, tmp_path):
        ts, _, _, by_id = _crate(tmp_path)

        described = read_set(ts.shared_dir())
        region = described.content_codes.region
        assert (region.code_type, region.bits) == ("image_code", 64)
        assert region.preparation == provenance.PREPARATION
        assert region.implementation.startswith("omero-annotate-ai ")
        assert check_documents(described, read_records(ts.shared_dir())) == []
        row = next(r for r in ts.rows if r.processed)
        mask = by_id[f"annotation_output/{row.annotation_id}_mask.tif"]
        code = next(
            i
            for i in _many(mask["identifier"])
            if by_id[i["@id"]]["propertyID"] == "iscc"
        )
        assert "image_code" in by_id[code["@id"]]["name"]

    def test_no_codes_declared_without_codes(self):
        rows = [Row(image_uri="omero:image:1", image_name="a", annotation_id="a_0")]
        assert annotation_set(_config(), rows).content_codes is None


def _published_set(tmp_path, *, url=True, publication=True):
    """An annotated set with what Croissant and bioimage.io ask for, less the
    publication address or the paper when ``url`` or ``publication`` is false."""
    config, source, omero = omero_set(tmp_path)
    make_mifa_ready(config)
    config.description = "Nuclei in a test screen"
    config.url = "https://doi.org/10.5281/zenodo.0000000" if url else None
    config.authors = [bas.Person(first_name="A.", last_name="Researcher")]
    if publication:
        config.study.publications = [
            bas.Publication(
                title="A paper",
                authors="Researcher A.",
                doi="10.1000/example",
                year=2026,
            )
        ]
    ts = create_set(config, source, omero, tmp_path / "home")
    annotate(ts, limit=2)
    return ts


@pytest.mark.unit
class TestCroissantAndBioimageio:
    def test_croissant_describes_the_annotated_masks(self, tmp_path):
        ts = _published_set(tmp_path)
        path = ts.write_croissant()
        assert path == ts.shared_dir() / "croissant.json"
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert CROISSANT_SPEC in doc["conformsTo"]
        assert doc["url"] == ts.config.url
        files = {f["@id"]: f for f in doc["distribution"]}
        assert {"set-file", "records-file", "mask-files"} <= set(files)
        annotated = [r for r in ts.rows if r.processed and not r.excluded]
        assert len(annotated) == 2
        text = path.read_text(encoding="utf-8")
        for row in annotated:
            assert mask_path(Path(), row.annotation_id).as_posix() in text

    def test_croissant_names_what_is_missing(self, tmp_path):
        ts = _published_set(tmp_path, url=False)
        with pytest.raises(CroissantNotReady) as info:
            ts.write_croissant()
        assert info.value.missing == ["url"]

    def test_bioimageio_dataset_description(self, tmp_path):
        ts = _published_set(tmp_path)
        path = ts.write_bioimageio_dataset()
        assert path == ts.shared_dir() / "rdf.yaml"
        rdf = yaml.safe_load(path.read_text(encoding="utf-8"))
        assert (rdf["type"], rdf["source"]) == ("dataset", ts.config.url)
        assert rdf["cite"][0]["doi"] == "10.1000/example"
        assert {a["source"] for a in rdf["attachments"]} == {
            "annotation-set.yaml",
            "annotation-records.csv",
        }

    def test_bioimageio_names_what_is_missing(self, tmp_path):
        ts = _published_set(tmp_path, publication=False)
        with pytest.raises(BioimageioNotReady) as info:
            ts.write_bioimageio_dataset()
        assert info.value.missing == ["study.publications (with a doi)"]


@pytest.mark.unit
class TestSelection:
    def _plate(self):
        config = _config()
        config.omero.container_type = "plate"
        config.omero.container_ids = [7, 8]
        config.omero.well_filters = {"treatment": ["DMSO", "taxol"]}
        return config

    def test_containers_filters_and_counts_come_from_the_config(self):
        config = self._plate()
        config.training.train_n, config.training.validate_n = 4, 2
        sel = selection(config)
        assert sel.sources == ["omero:plate:7", "omero:plate:8"]
        assert [(f.key, f.values, f.level) for f in sel.filters] == [
            ("treatment", ["DMSO", "taxol"], "well")
        ]
        assert sel.filter_mode == "include"
        assert sel.strategy == "random"
        assert (sel.counts.training, sel.counts.validation, sel.counts.test) == (
            4,
            2,
            0,
        )

    def test_all_images_are_divided_by_fraction(self):
        config = self._plate()
        config.training.segment_all = True
        sel = selection(config)
        assert sel.strategy == "all" and sel.counts is None
        assert sel.fractions.training == config.training.train_fraction

    def test_rationale_and_a_manual_strategy_are_kept(self):
        config = self._plate()
        config.selection = bas.Selection(
            strategy="manual", rationale="wells with cells"
        )
        sel = selection(config)
        assert (sel.strategy, sel.rationale) == ("manual", "wells with cells")
        assert sel.counts is None and sel.sources == ["omero:plate:7", "omero:plate:8"]

    def test_local_zarr_paths_are_left_out(self):
        config = _config().model_copy(update={"source": "zarr"})
        config.zarr.uris = ["/data/plate.zarr", "https://example.org/plate.zarr"]
        config.zarr.wells = ["B2"]
        sel = selection(config)
        assert sel.sources == ["https://example.org/plate.zarr"]
        assert sel.filters[0].key == "well" and sel.filters[0].values == ["B2"]

    def test_selection_reaches_the_written_set_and_the_crate(self, tmp_path):
        ts, _, _, by_id = _crate(tmp_path, limit=1)
        assert read_set(ts.shared_dir()).selection.strategy in ("random", "all")
        assert by_id["#selection"]["description"].startswith("Selection: images")


@pytest.mark.unit
class TestProjectionExport:
    def test_projection_is_in_the_exported_document(self):
        config = _config()
        config.projection = "focus"
        extensions = annotation_set(config).extensions
        assert extensions["omero_annotate_ai"]["projection"] == "focus"

    def test_no_projection_adds_nothing(self):
        own = annotation_set(_config()).extensions["omero_annotate_ai"]
        assert "projection" not in own

    def test_each_record_says_how_its_plane_was_made(self):
        common = {"image_id": 1, "image_name": "a", "z_start": 0, "z_end": 4}
        projected, focus, plain = annotation_records(
            [
                Row(annotation_id="a", projection="max", **common),
                Row(annotation_id="b", projection="focus", z_slice=3, **common),
                Row(annotation_id="c", image_id=1, image_name="a", z_slice=2),
            ]
        )
        assert (projected.z_slice, projected.z_start, projected.z_end) == (None, 0, 4)
        assert projected.transformations == "projection=max z=0-4"
        assert (focus.z_slice, focus.z_start) == (3, None)
        assert focus.transformations == "projection=focus z=0-4"
        assert (plain.z_slice, plain.transformations) == (2, None)

    def test_the_sampling_of_a_projected_set_covers_every_slice(self):
        """sampling.z_slices is not used by a projection, so it is not claimed."""
        config = _config()
        assert annotation_set(config).sampling.z_slices.mode == "specific"
        config.projection = "max"
        assert annotation_set(config).sampling.z_slices.mode == "all"
        assert config.sampling.z_slices.mode == "specific"

    def test_records_of_a_focus_set_reach_the_written_document(self, tmp_path):
        from tests.test_trainingset import focus_set

        ts, _, _ = focus_set(tmp_path)
        annotate(ts)
        ts.describe(license="CC0-1.0")
        ts.write_ro_crate()
        (record,) = read_records(ts.shared_dir())
        assert record.z_slice == 1
        assert record.transformations == "projection=focus z=0-2"
