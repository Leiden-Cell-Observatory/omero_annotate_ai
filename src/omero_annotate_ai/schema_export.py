"""A training set as Bioimage Annotation Schema documents, and the exports built on them.

The config's schema sections are already the schema's models; this module adds what
only the tool knows: the sessions, the normalisation and model it was set up with,
and one record per row of the tracking table. The RO-Crate, Croissant, bioimage.io,
MIFA and BioImage Archive exports then come from the schema library
(``bioimage_annotation_schema``),
so every tool that writes these documents produces the same exports. What they may say
about people and computers is decided in :mod:`omero_annotate_ai.sharing`: the functions
here take the set as it is, and give what others may see.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from bioimage_annotation_schema import (
    RECORDS_FILE,
    SET_FILE,
    SchemaError,
    check_documents,
    write_records,
    write_set,
)
from bioimage_annotation_schema import datamodel as bas
from bioimage_annotation_schema.bioimageio import (
    write_bioimageio_dataset as _write_bioimageio_dataset,
)
from bioimage_annotation_schema.crate import write_ro_crate as _write_ro_crate
from bioimage_annotation_schema.croissant import write_croissant as _write_croissant
from bioimage_annotation_schema.mifa import save_bia_package as _save_bia_package

from . import provenance
from .bundle import atomic_write, input_path, mask_path
from .candidates import CANDIDATES_FILE
from .core.annotation_config import AnnotationConfig, SessionRecord
from .errors import ConfigError
from .history import HISTORY_FILE
from .rows import Row, split_report, split_summary
from .sharing import named_people, person_name, public_config, public_rows

if TYPE_CHECKING:
    from .processing.model_record import ModelInfo

SCHEMA_VERSION = "0.1.0"
SOFTWARE = "omero-annotate-ai"
SPLIT_REPORT_FILE = "split-report.yaml"
_ANNOTATION_TYPES = {t.value for t in bas.AnnotationType}
_TOOL_NAMES = {"micro_sam": "micro-sam", "cellpose": "cellpose"}

__all__ = [
    "SCHEMA_VERSION",
    "SPLIT_REPORT_FILE",
    "annotation_records",
    "annotation_set",
    "selection",
    "save_bia_package",
    "write_bioimageio_dataset",
    "write_croissant",
    "write_ro_crate",
    "write_schema_documents",
    "write_split_report",
]


def _aware(moment: datetime) -> datetime:
    """The time with its zone; the tool records local times without one."""
    return moment if moment.tzinfo is not None else moment.astimezone()


def _session(record: SessionRecord) -> bas.Session:
    """A session record; an external tool's session names that tool as software."""
    version = f" {record.software_version}" if record.software_version else ""
    software = record.tool or f"{SOFTWARE}{version}"
    return bas.Session.model_validate(
        {
            "id": record.id,
            "kind": record.kind,
            "started": _aware(record.started),
            "ended": _aware(record.ended) if record.ended else None,
            "status": record.status,
            "annotator": record.user,
            "software": software,
            "model": record.model,
            "n_annotated": record.n_annotated,
            "note": record.note,
        }
    )


def _tools(config: AnnotationConfig) -> list[bas.Tool]:
    """The annotation tools: the config's own, else the AI model it was set up with."""
    if config.methodology.tools:
        return list(config.methodology.tools)
    ai = config.ai_model
    if ai.framework not in _TOOL_NAMES:
        return []
    model_name = ai.model_name or ai.pretrained_from
    model = (
        bas.Model(
            name=model_name,
            version=None if ai.model_version == "latest" else ai.model_version,
            url=str(ai.model_url) if ai.model_url else None,
            doi=ai.model_doi,
        )
        if model_name
        else None
    )
    return [
        bas.Tool.model_validate(
            {
                "name": _TOOL_NAMES[ai.framework],
                "version": ai.framework_version,
                "mode": "interactive",
                "model": model,
            }
        )
    ]


def _parameter(value: str) -> float | str:
    try:
        return float(value)
    except ValueError:
        return value


def presegment_tools(rows: Sequence[Row]) -> list[bas.Tool]:
    """One tool per distinct model in ``Row.segmented_with`` (``; `` between them).

    The text is ``"<software>:<model> key=value ..."`` as napari-multi-segmenter's
    ``describe()`` writes it; numbers become floats. The app adds ``version`` (of the
    software) and ``weights`` (the first digits of the weights file's SHA-256, the
    model's version here).
    """
    texts = [text for r in rows for text in (r.segmented_with or "").split("; ")]
    return [_presegment_tool(text) for text in dict.fromkeys(filter(None, texts))]


def _presegment_tool(text: str) -> bas.Tool:
    head, *pairs = text.split()
    name, _, model = head.partition(":")
    values = {key: value for key, _, value in (p.partition("=") for p in pairs)}
    version, weights = values.pop("version", None), values.pop("weights", None)
    parameters = {key: _parameter(value) for key, value in values.items()}
    return bas.Tool.model_validate(
        {
            "name": name,
            "version": version,
            "mode": "interactive" if name == "microsam" else "automatic",
            "model": {"name": model, "version": weights} if model else None,
            "parameters": parameters or None,
        }
    )


def _filters(well_filters: dict[str, list[str]] | None) -> list[dict[str, Any]]:
    return [
        {"key": key, "values": [str(v) for v in values], "level": "well"}
        for key, values in (well_filters or {}).items()
    ]


def selection(config: AnnotationConfig) -> bas.Selection:
    """How the images were taken from the source data, as the schema's ``Selection``.

    Containers, well filters and the numbers or fractions per split come from the
    config sections the tool selects with (``omero`` or ``zarr``, and ``training``);
    the rationale, and a strategy other than the tool's (``manual``, ``existing``),
    from the config's own ``selection``. Local OME-Zarr paths are left out, so no
    local path enters the exports."""
    given = config.selection.model_dump(exclude_none=True) if config.selection else {}
    if config.source == "zarr":
        zarr = config.zarr
        sources = [u for u in zarr.uris if u.startswith(("http://", "https://"))]
        filters = _filters(zarr.well_filters)
        if zarr.wells:
            filters.insert(
                0, {"key": "well", "values": list(zarr.wells), "level": "well"}
            )
        mode = zarr.well_filter_mode
    else:
        omero = config.omero
        sources = [
            f"omero:{omero.container_type}:{i}" for i in omero.get_all_container_ids()
        ]
        filters = _filters(omero.well_filters)
        mode = omero.well_filter_mode
    derived: dict[str, Any] = {
        "sources": sources or None,
        "filters": filters or None,
        "filter_mode": mode if filters else None,
    }
    training = config.training
    strategy = given.get("strategy")
    if strategy in (None, "random", "all"):
        if training.segment_all:
            derived["strategy"] = "all"
            derived["fractions"] = {
                "training": training.train_fraction,
                "validation": training.validation_fraction,
                "test": training.test_fraction,
            }
        else:
            derived["strategy"] = "random"
            derived["counts"] = {
                "training": training.train_n,
                "validation": training.validate_n,
                "test": training.test_n,
            }
    derived = {k: v for k, v in derived.items() if v is not None}
    return bas.Selection.model_validate({**given, **derived})


def annotation_set(
    config: AnnotationConfig, rows: Sequence[Row] = ()
) -> bas.AnnotationSet:
    """The config as an :class:`AnnotationSet`: its schema sections plus the
    sessions, normalisation and tools the tool recorded, and, when ``rows`` carry
    ISCC codes, how those codes were made.

    Raises:
        ConfigError: Nobody chose a licence yet.
    """
    if config.license is None:
        raise ConfigError(
            "No licence was chosen for this set, and others may not use it without "
            "one. Choose CC-BY-4.0 (others name you when they use it) or CC0-1.0 (no "
            "conditions): ts.describe(license=...), or in the app under For publication"
        )
    config, rows = public_config(config), public_rows(rows, config)
    norm = config.normalization
    proposed = presegment_tools(rows)
    update: dict[str, Any] = {"tools": [*_tools(config), *proposed] or None}
    if proposed and config.methodology.method in (None, "manual"):
        # Masks proposed by a model and corrected by hand.
        update["method"] = "semi_automatic"
    methodology = config.methodology.model_copy(update=update)
    schema_fields: dict[str, Any] = {
        name: getattr(config, name)
        for name in (
            "name",
            "description",
            "created",
            "license",
            "version",
            "url",
            "changes",
            "previous_version",
            "keywords",
            "links",
            "ai_models_trained",
            "study",
            "source_dataset",
            "omero_server",
            "classes",
            "sampling",
            "split",
            "notes",
        )
    }
    schema_fields["created"] = _aware(config.created)
    if config.projection:  # projects every slice; sampling.z_slices is not used
        schema_fields["sampling"] = config.sampling.model_copy(
            update={"z_slices": bas.PlaneSelection(mode=bas.SelectionMode.all)}
        )
    return bas.AnnotationSet(
        schema_version=SCHEMA_VERSION,
        **{k: v for k, v in schema_fields.items() if v not in (None, [], "")},
        authors=config.authors or None,
        methodology=methodology,
        normalization=bas.Normalization.model_validate(
            norm.model_dump(
                include={"method", "percentile_low", "percentile_high", "clip"}
            )
        ),
        selection=selection(config),
        sessions=[_session(s) for s in config.sessions] or None,
        content_codes=bas.ContentCodes(region=provenance.code_method())
        if any(r.input_iscc or r.mask_iscc for r in rows)
        else None,
        extensions=_extensions(config),
    )


def _extensions(config: AnnotationConfig) -> dict[str, Any] | None:
    """The config's extensions, plus what the schema has no field for (projection)."""
    extensions = dict(config.extensions)
    if config.projection:
        ours = dict(extensions.get("omero_annotate_ai") or {})
        ours["projection"] = config.projection
        extensions["omero_annotate_ai"] = ours
    return extensions or None


def _status(row: Row) -> str:
    if row.excluded:
        return "excluded"
    return "annotated" if row.processed else "pending"


def _time(text: str | None) -> datetime | None:
    return _aware(datetime.fromisoformat(text)) if text else None


def _index(value: int) -> int | None:
    """``None`` for the tracking table's "not set" value (-1)."""
    return value if value >= 0 else None


def annotation_records(
    rows: Sequence[Row], config: AnnotationConfig | None = None
) -> list[bas.AnnotationRecord]:
    """One :class:`AnnotationRecord` per row of the tracking table (with the ``config``,
    OME-Zarr stores of the same name in different folders are told apart)."""
    records = []
    for row in public_rows(rows, config):
        status = _status(row)
        external = {
            key: str(value)
            for key, value in (
                ("omero_roi", row.roi_id),
                ("omero_label_image", row.label_id),
                ("omero_annotation_input", row.annotation_input_id),
            )
            if value
        }
        fields: dict[str, Any] = {
            "annotation_id": row.annotation_id,
            "image_uri": row.image_uri,
            "image_name": row.image_name or None,
            "level": row.level,
            "well": row.well or None,
            "field": row.field or None,
            "well_metadata": json.dumps(row.well_metadata)
            if row.well_metadata
            else None,
            "channel": _index(row.channel),
            "timepoint": _index(row.timepoint),
            "split": row.category,
            "status": status,
            "created_at": _time(row.annotation_created_at),
            "updated_at": _time(row.annotation_updated_at),
            "session": _index(row.session),
            "input_digest": row.input_digest,
            "input_iscc": row.input_iscc,
            "external_ids": json.dumps(external) if external else None,
        }
        if row.is_volumetric or row.projection in ("max", "min"):
            fields.update(z_start=_index(row.z_start), z_end=_index(row.z_end))
        else:
            fields["z_slice"] = _index(row.z_slice)
        if row.projection:  # the schema has no field of its own for it
            fields["transformations"] = (
                f"projection={row.projection} z={row.z_start}-{row.z_end}"
            )
        if row.is_patch:
            fields.update(
                patch_x=row.patch_x,
                patch_y=row.patch_y,
                patch_width=row.patch_width,
                patch_height=row.patch_height,
            )
        if row.processed:
            fields["input_file"] = input_path(Path(), row.annotation_id).as_posix()
        if status == "annotated":
            fields.update(
                mask_file=mask_path(Path(), row.annotation_id).as_posix(),
                mask_digest=row.mask_digest,
                mask_iscc=row.mask_iscc,
                annotation_type=row.annotation_type
                if row.annotation_type in _ANNOTATION_TYPES
                else "other",
            )
        records.append(
            bas.AnnotationRecord(**{k: v for k, v in fields.items() if v is not None})
        )
    return records


def write_split_report(
    config: AnnotationConfig, rows: Sequence[Row], folder: str | Path
) -> Path:
    """Write ``split-report.yaml`` into ``folder``: per split the number of images,
    wells and strata, and those that are in several splits or miss one (see
    :func:`~omero_annotate_ai.rows.split_report`), with a one-paragraph summary.

    Excluded rows are left out. Returns the path of the file.
    """
    split = config.split
    report = split_report(
        [r for r in public_rows(rows, config) if not r.excluded],
        split.unit or "image",
        split.stratify_by or (),
        split.rationale,
    )
    report["summary"] = split_summary(report)
    path = Path(folder) / SPLIT_REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        yaml.safe_dump(report, sort_keys=False, allow_unicode=True), encoding="utf-8"
    )
    return path


def write_schema_documents(
    config: AnnotationConfig, rows: Sequence[Row], folder: str | Path
) -> tuple[Path, Path]:
    """Write ``annotation-set.yaml`` and ``annotation-records.csv`` into ``folder``
    (validated against the schema, and against each other); returns their paths.
    The split report (``split-report.yaml``) is written next to them."""
    folder = Path(folder)
    described = annotation_set(config, rows)
    records = annotation_records(rows, config)
    if problems := check_documents(described, records):
        raise SchemaError("The set and its records", problems)
    write_split_report(config, rows, folder)
    return (
        write_set(described, folder / SET_FILE),
        write_records(records, folder / RECORDS_FILE),
    )


def write_ro_crate(
    config: AnnotationConfig,
    rows: Sequence[Row],
    folder: str | Path,
    models: Sequence[ModelInfo] = (),
) -> Path:
    """Write the schema documents and ``ro-crate-metadata.json`` into a folder that
    :func:`~omero_annotate_ai.sharing.write_shared_files` filled, with the ``models``
    it returned."""
    write_schema_documents(config, rows, folder)
    path = _write_ro_crate(
        annotation_set(config, rows),
        annotation_records(rows, config),
        folder,
        metadata_files=(
            SET_FILE,
            RECORDS_FILE,
            SPLIT_REPORT_FILE,
            "config.yaml",
            "tracking_table.csv",
            HISTORY_FILE,
            CANDIDATES_FILE,
            *(f"models/{m.file_name}.json" for m in models),
        ),
    )
    crate = json.loads(path.read_text(encoding="utf-8"))
    if config.study is not None:  # the set's own name can be a working title
        root = next(e for e in crate["@graph"] if e["@id"] == "./")
        root |= {"name": config.study.title, "alternateName": config.name}
    _add_models(crate["@graph"], models)
    _add_orcids(crate["@graph"], config)
    text = json.dumps(crate, indent=2, ensure_ascii=False)
    atomic_write(path, lambda tmp: tmp.write_text(text, encoding="utf-8"))
    return path


def _add_models(graph: list[dict[str, Any]], models: Sequence[ModelInfo]) -> None:
    """The models trained on the set, which the schema has no place for."""
    root = next(e for e in graph if e["@id"] == "./")
    for info in models:
        model, digest = f"#model-{info.file_name}", f"#model-{info.file_name}-sha256"
        record = f"models/{info.file_name}.json"
        found, truth = info.score["matched"], info.score["truth"]
        graph += [
            {
                "@id": model,
                "@type": "SoftwareApplication",
                "name": info.name,
                "description": f"Model trained on {info.trained_on} images of this set. "
                f"On {info.score['images']} test images it found {found} of {truth} "
                f"objects and drew {info.score['extra']} that are not there. The file "
                f"with its weights is not in this folder; {record} says how it was "
                "trained and on which images.",
                "dateCreated": info.created,
                "identifier": {"@id": digest},
                "isBasedOn": {"@id": "./"},
                "subjectOf": {"@id": record},
            },
            {
                "@id": digest,
                "@type": "PropertyValue",
                "propertyID": "sha256",
                "name": "SHA-256 of the model file",
                "value": info.digest,
            },
        ]
        mentions = root.get("mentions", [])
        root["mentions"] = [
            *(mentions if isinstance(mentions, list) else [mentions]),
            {"@id": model},
        ]


def _add_orcids(graph: list[dict[str, Any]], config: AnnotationConfig) -> None:
    """The ORCID of the people who chose to be named; a session holds a name only."""
    orcids = {
        person_name(p): p["orcid"]
        for p in named_people(config).values()
        if p.get("orcid")
    }
    for entity in graph:
        if entity["@id"].startswith("#annotator-") and entity["name"] in orcids:
            entity["identifier"] = orcids[entity["name"]]


def write_croissant(
    config: AnnotationConfig, rows: Sequence[Row], folder: str | Path
) -> Path:
    """Write the schema documents and ``croissant.json`` (MLCommons Croissant) into
    ``folder``; returns the path of ``croissant.json``.

    Raises ``CroissantNotReady`` naming what Croissant requires that the set lacks
    (``description``, ``authors``, ``url``, or annotated masks in the folder).
    """
    write_schema_documents(config, rows, folder)
    return _write_croissant(
        annotation_set(config, rows), annotation_records(rows, config), folder
    )


def write_bioimageio_dataset(
    config: AnnotationConfig, rows: Sequence[Row], folder: str | Path
) -> Path:
    """Write the schema documents and ``rdf.yaml`` (a bioimage.io dataset
    description) into ``folder``; returns the path of ``rdf.yaml``.

    Raises ``BioimageioNotReady`` naming the fields bioimage.io asks for that the
    set lacks (``description``, ``authors``, ``keywords``, ``url``, a publication
    with a DOI under ``study.publications``, or a name it does not accept).
    """
    write_schema_documents(config, rows, folder)
    return _write_bioimageio_dataset(
        annotation_set(config, rows), annotation_records(rows, config), folder
    )


def save_bia_package(
    config: AnnotationConfig,
    rows: Sequence[Row],
    data_dir: str | Path,
    dest_dir: str | Path,
    *,
    accession: str | None = None,
    move_data: bool = False,
) -> dict[str, Any]:
    """A BioImage Archive submission bundle (MIFA metadata, file lists, images and
    masks) of the annotated rows, built from the files in ``data_dir`` (a set's
    folder, or one filled by
    :func:`~omero_annotate_ai.processing.bia_data.prepare_bia_data_from_table`).

    The bundle also gets ``split-report.yaml``, the split report of the annotated
    rows (key ``split_report`` of the returned summary).

    Raises ``MifaNotReady`` naming the fields MIFA requires that the config lacks.
    """
    summary = _save_bia_package(
        annotation_set(config, rows),
        annotation_records(rows, config),
        data_dir,
        dest_dir,
        accession=accession,
        move_data=move_data,
    )
    summary["split_report"] = write_split_report(
        config, [r for r in rows if r.processed], summary["dir"]
    )
    return summary
