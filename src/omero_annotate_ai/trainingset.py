"""A training set: the images to annotate, their units, folder and OMERO table.

:class:`TrainingSet` is the core of omero-annotate-ai. Every front-end (the
notebook pipeline, the widgets, the napari plugin, scripts) creates or opens one and
annotates it through :class:`~omero_annotate_ai.session.AnnotationSession`.
"""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import getpass
import importlib.metadata
import logging
import secrets
import time
import uuid
import warnings
from collections.abc import (
    Callable,
    Collection,
    Iterable,
    Iterator,
    Mapping,
    Sequence,
)
from dataclasses import dataclass
from dataclasses import field as dataclass_field
from datetime import datetime
from functools import partial, wraps
from pathlib import Path
from typing import Any, Literal

import numpy as np
import tifffile
from bioimage_annotation_schema import datamodel as bas

from . import candidates as candidate_list
from . import claims
from .annotators import Annotator, Batch, BatchItem, MicroSamAnnotator
from .bundle import (
    NOT_WRITTEN,
    Accepted,
    atomic_write,
    bundles_of,
    drop_old_embeddings,
    give_back_folder,
    home_dir,
    input_path,
    local_bundle,
    mask_path,
    new_local_id,
    omero_bundle,
    pixel_digest,
    read_tiff,
    server_slug,
    take_folder,
    taken_once,
    write_tiff,
)
from .candidates import (
    CANDIDATES_FILE,
    WELL_FILTER,
    Candidate,
    ChoiceCheck,
    check_choice,
    coverage_spec,
    in_order,
    split_spec,
)
from .core.annotation_config import OWN_EXTENSION, AnnotationConfig, SessionRecord
from .errors import (
    ConfigError,
    NoWriteAccess,
    OmeroAnnotateAIError,
    SelectionError,
    SetInUse,
    TableReadError,
    TableWriteError,
    WrongServer,
)
from .events import (
    ClaimsHeld,
    ClaimsReleased,
    EventSink,
    TableWritten,
    also_logged,
    log_events,
)
from .history import BY_HAND, History, checked, from_records, read_file
from .omero import history_table, omero_functions, tracking_table
from .omero._untyped import ezomero
from .omero.model_files import ModelInfo, list_models, local_models
from .omero.omero_functions import create_tracking_table as create_omero_tracking_table
from .omero.omero_functions import replace_table_config
from .omero.omero_utils import SetAccess, set_access
from .omero.simple_connection import ensure_connected
from .omero.tracking_table import is_supported, tag_for
from .planning import (
    ImageIdentity,
    ImageInfo,
    has_planes,
    plan_extension,
    plan_usable_split,
    rng_for,
    units_for_image,
)
from .provenance import image_code, made_with
from .reconcile import reconcile
from .rows import (
    EXTERNAL_TOOL,
    Category,
    Row,
    keep_local_values,
    read_rows,
    rows_from_frame,
    rows_to_frame,
    unchecked,
    unit_noun,
)
from .session import NEEDS_REVIEW, AnnotationSession, commit_unit
from .sharing import named_people, write_shared_files
from .sources import (
    ImageMeta,
    ImageSource,
    OmeroImageSource,
    PixelSize,
    focus_slice,
    make_image_source,
    most_pixels,
    project,
)
from .sources.uri import omero_uri, parse_omero_uri
from .sources.wells import match_well_filter
from .sources.zarr_discovery import ZarrImageRef, discover_zarr_images

logger = logging.getLogger(__name__)

DESCRIPTION_FIELDS = frozenset(
    {
        "description",
        "license",
        "version",
        "url",
        "changes",
        "previous_version",
        "authors",
        "keywords",
        "links",
        "ai_models_trained",
        "study",
        "source_dataset",
        "methodology",
        "classes",
        "notes",
        "extensions",
    }
)
"""Config fields :meth:`TrainingSet.describe` may change after a set is created."""

# Where external tools (e.g. Cellpose) write masks for collect_masks.
EXTERNAL_OUTPUT = "external_output"


def _well_name(row: int, column: int) -> str:
    """Well name from 0-based plate indices: (1, 1) -> B2, (27, 11) -> AB12."""
    letters = ""
    row += 1
    while row:
        row, rest = divmod(row - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return f"{letters}{column + 1}"


class OmeroWrites:
    """Every OMERO call a training set makes to track and upload, as one object.

    Pass a subclass to :meth:`TrainingSet.create` / :meth:`TrainingSet.open` to
    observe these calls or make them fail (for example in tests). The methods look
    the functions up when called.
    """

    def create_table(
        self,
        conn: Any,
        rows: Sequence[Row],
        title: str,
        container_type: str,
        container_ids: list[int],
    ) -> int:
        """Create the tracking table holding ``rows``; returns its ID."""
        return create_omero_tracking_table(
            conn, rows, title, container_type, container_ids
        )

    def read_table(self, conn: Any, table_id: int) -> Any:
        """All rows of the tracking table (a DataFrame)."""
        return omero_functions.read_tracking_table(conn, table_id)

    def write_rows(self, conn: Any, table_id: int, rows: Sequence[Row]) -> dict:
        """Write rows to the tracking table in place."""
        return omero_functions.write_rows_to_table(conn, table_id, rows)

    def read_rows(self, conn: Any, table_id: int, keys: Sequence[str]) -> Any:
        """The current table rows for ``keys`` (a DataFrame)."""
        return tracking_table.read_rows(conn, table_id, keys)

    def update_cells(
        self,
        conn: Any,
        table_id: int,
        keys: Sequence[str],
        change: Callable[[dict[str, Any]], dict[str, Any] | None],
    ) -> list[str]:
        """Change some cells of the rows for ``keys`` in place (claims)."""
        return tracking_table.update_cells(conn, table_id, keys, change)

    def read_config(self, conn: Any, table_id: int) -> AnnotationConfig | None:
        """The set's one config YAML on OMERO, or None if it has none."""
        return omero_functions.find_annotation_config_for_table(conn, table_id)

    def access(self, conn: Any, table_id: int, image_id: int | None) -> SetAccess:
        """What this user and the group can do with the set."""
        return set_access(conn, table_id, image_id)

    def upload_label(
        self, conn: Any, image_id: int | None, label_img: np.ndarray, **fields: Any
    ) -> int:
        """Attach a mask as a label file; returns the FileAnnotation ID."""
        if image_id is None:
            raise ValueError("Only OMERO images can carry uploads")
        return omero_functions.upload_label_file(conn, image_id, label_img, **fields)

    def upload_roi(
        self, conn: Any, image_id: int | None, label_img: np.ndarray, **fields: Any
    ) -> int | None:
        """Post the mask's ROI; returns its ID, or None for an empty mask."""
        if image_id is None:
            raise ValueError("Only OMERO images can carry uploads")
        return omero_functions.upload_label_rois(conn, image_id, label_img, **fields)

    def find_tagged(
        self, conn: Any, image_id: int, tag: str
    ) -> tuple[list[int], list[int]]:
        """``(label_ids, roi_ids)`` on the image carrying exactly ``tag``."""
        return omero_functions.find_tagged(conn, image_id, tag)

    def download_label(
        self, conn: Any, label_id: int, most: Callable[[], int]
    ) -> np.ndarray | None:
        """An uploaded label file's pixels, or None if it is gone; one with more than
        ``most()`` pixels is refused."""
        return omero_functions.download_label(conn, label_id, most)

    def label_accepted(self, conn: Any, label_id: int) -> Accepted | None:
        """What an uploaded label file says about who accepted it."""
        return omero_functions.label_accepted(conn, label_id)

    def find_tables(self, conn: Any) -> list[tuple[int, str, str]]:
        """``(table_id, name, created)`` of the sets this user can see, newest first."""
        return tracking_table.find_tables(conn, limit=5000)

    def retire_label(self, conn: Any, table_id: int, label_id: int) -> None:
        """Move a replaced label file from its image to the set's table."""
        history_table.retire_label(conn, table_id, label_id)

    def retired_labels(self, conn: Any, table_id: int, tag: str) -> list[int]:
        """The replaced label files carrying exactly ``tag``."""
        return history_table.retired_labels(conn, table_id, tag)

    def read_history(self, conn: Any, table_id: int) -> list[dict[str, Any]]:
        """The set's events (see :mod:`..history`) on OMERO."""
        return history_table.read_events(conn, table_id)

    def add_history(
        self, conn: Any, table_id: int, events: list[dict[str, Any]]
    ) -> None:
        """Add events to the set's history on OMERO."""
        history_table.add_events(conn, table_id, events)

    def object_exists(self, conn: Any, kind: str, object_id: int) -> bool:
        """Whether an OMERO object (e.g. ``"Roi"``) still exists."""
        return conn.getObject(kind, int(object_id)) is not None

    def delete_objects(self, conn: Any, kind: str, ids: Sequence[int]) -> None:
        """Delete OMERO objects (e.g. duplicate uploads)."""
        conn.deleteObjects(kind, [int(i) for i in ids], wait=True)

    def replace_config(
        self,
        conn: Any,
        table_id: int,
        file_path: str,
        container_type: str,
        container_id: int,
    ) -> int:
        """Replace the set's one config YAML on OMERO."""
        return replace_table_config(
            conn, table_id, file_path, container_type, container_id
        )

    def replace_candidates(
        self,
        conn: Any,
        table_id: int,
        file_path: str,
        container_type: str,
        container_id: int,
    ) -> int:
        """Replace the list of images the set was chosen from."""
        return omero_functions.replace_candidates(
            conn, table_id, file_path, container_type, container_id
        )

    def read_candidates(self, conn: Any, table_id: int) -> str | None:
        """The list of images the set was chosen from (CSV), or None."""
        return omero_functions.read_candidates(conn, table_id)

    def list_models(self, conn: Any, table_id: int) -> list[ModelInfo]:
        """The models attached to the set, newest first."""
        return list_models(conn, table_id)

    def image_names(self, conn: Any, image_ids: Sequence[int]) -> dict[int, str]:
        """The names of images, asked for together."""
        return omero_functions.image_names(conn, image_ids)


def _hostname(host: str) -> str:
    """``omero.example.org`` from ``omero.example.org:4064`` or a websocket URL."""
    host = host.split("://", 1)[-1]
    return host.split("/", 1)[0].rsplit(":", 1)[0].lower()


def needs_omero(config: AnnotationConfig) -> bool:
    """Whether the set's tracking table or its images are on an OMERO server."""
    return config.storage != "local" or config.source == "omero"


def connected_server(conn: Any) -> bas.OmeroServer:
    """The OMERO server ``conn`` is logged in to."""
    host = str(getattr(conn, "host", None) or "omero")
    port = getattr(conn, "port", None)
    if port and "://" not in host:
        host = f"{host}:{port}"
    uuid = conn.getConfigService().getDatabaseUuid()
    return bas.OmeroServer(
        host=host, database_uuid=uuid if isinstance(uuid, str) else None
    )


def on_server(config: AnnotationConfig, conn: Any) -> bool | None:
    """Whether a set's table and images are on the server ``conn`` is logged in to;
    None if the set does not tell.

    A server can have several names, so the UUID of its database decides. Without it
    the addresses must be equal: a wrong yes would mix up images.
    """
    made_on = config.omero_server
    if made_on is None:
        port = getattr(conn, "port", None)
        same = config.identity.server == server_slug(str(conn.host), port)
        return True if same else None
    here = connected_server(conn)
    if here.database_uuid and made_on.database_uuid:
        return here.database_uuid == made_on.database_uuid
    return _address(here.host) == _address(made_on.host)


def _address(host: str) -> str:
    host = host.lower().rstrip("/")
    return host if ":" in host else f"{host}:4064"


def _with_web_url(
    connected: bas.OmeroServer | None, template: bas.OmeroServer | None
) -> bas.OmeroServer | None:
    """The server of the connection, with the template's ``web_url`` when the
    template names the same server (a web address cannot be read from a connection)."""
    if connected is None or template is None or not template.web_url:
        return connected or template
    same = _hostname(template.host) == _hostname(connected.host)
    if same and connected.web_url is None:
        return connected.model_copy(update={"web_url": template.web_url})
    return connected


def _in_turn(method: Callable[..., Any]) -> Callable[..., Any]:
    """For what changes a local set outside a session: its folder is all there is of it,
    so it is read again first and no other program changes it meanwhile."""

    @wraps(method)
    def run(self: TrainingSet, *args: Any, **kwargs: Any) -> Any:
        with self._taken() if self.is_local else contextlib.nullcontext():
            return method(self, *args, **kwargs)

    return run


class TrainingSet:
    """A training set: its definition (the config), its rows, folder and OMERO table.

    Make one with :meth:`create` (selects images, plans the units, creates the
    tracking table and the folder) or open one with :meth:`open` (by table ID or
    folder; repairs what an interrupted session left first). Annotate with
    :meth:`annotate`, or step by step through :meth:`start_session`.

    The connection is used from one thread at a time.
    """

    def __init__(
        self,
        config: AnnotationConfig,
        conn: Any = None,
        *,
        rows: Sequence[Row] = (),
        image_source: ImageSource | None = None,
        omero_writes: OmeroWrites | None = None,
        home: str | Path | None = None,
        events: EventSink | None = None,
        cancel: Callable[[], bool] | None = None,
        bundle: Path | None = None,
    ) -> None:
        """Use :meth:`create` or :meth:`open`; this only wires the parts together."""
        self._config = config
        self.rows: list[Row] = list(rows)
        self.home = home_dir(home)
        self.conn: Any = conn
        self.omero_writes = omero_writes if omero_writes is not None else OmeroWrites()
        self.events: EventSink = log_events if events is None else also_logged(events)
        self.cancel = cancel
        self._bundle = bundle
        self.history = History(self)
        self._batches_run = 0
        # What this user may do with the set on OMERO; known once it is opened.
        self.access: SetAccess | None = None
        self._only_look = False  # opened with read_only=True, or in use:
        self.in_use = ""
        """Why a set opened for work can only be looked at: another program has it, or
        nothing can be written into its folder."""
        self._holder = uuid.uuid4().hex  # who changes the folder (see take())
        self.unsettled = False  # it holds work that is not in the set yet
        # Notes set here on sessions of other computers, kept over their copy on
        # OMERO until published (see _merge_remote_config).
        self._note_edits: dict[int, str] = {}
        self._description_edits: set[str] = set()
        # A session being started: renumbered if another computer took its number.
        self._starting: SessionRecord | None = None
        _ = self._seed  # generate and store the seed before anything is planned
        self.image_source = (
            image_source
            if image_source is not None
            else make_image_source(config, conn)
        )
        self._zarr_refs: dict[str, ZarrImageRef] = {}
        # OMERO plate images: URI -> well, field and well key-value pairs
        self._omero_wells: dict[str, dict] = {}
        # OMERO plate images: URI -> plate id, so equal well names on two plates differ
        self._omero_plates: dict[str, int] = {}
        # The images the set was chosen from; None: not read yet (see candidates())
        self._candidates: list[Candidate] | None = None
        self._wells_left_out: list[Candidate] = []
        self._validate_setup()

    # --- What the set is -------------------------------------------------------

    @property
    def config(self) -> AnnotationConfig:
        """A copy of the set's config; changing it does not change the set."""
        return self._config.model_copy(deep=True)

    @property
    def name(self) -> str:
        return self._config.name

    @property
    def table_id(self) -> int | None:
        """The OMERO tracking table's ID; None for local sets."""
        return self._config.identity.table_id

    @property
    def is_local(self) -> bool:
        """Whether the set is kept only in its folder (``storage: local``)."""
        return self._config.storage == "local"

    @property
    def may_write(self) -> bool:
        """Whether this user may change the set (perhaps after opening it again)."""
        return self.access is None or self.access.write

    @property
    def read_only(self) -> bool:
        """Whether nothing is written: the set was opened only to look at (see
        :meth:`open`), or this OMERO user may not change it."""
        return self._only_look or not self.may_write

    def _writing(self) -> None:
        """Called before anything is written.

        Raises:
            NoWriteAccess: The set is :attr:`read_only`.
        """
        if not self.may_write:
            raise NoWriteAccess(
                f"You can look at {self.name}, but not outline in it: OMERO does not "
                "let you change it"
            )
        if self._only_look:
            raise NoWriteAccess(
                self.in_use
                or f"{self.name} was opened only to look at. Open it again without "
                "read_only=True to change it"
            )

    def take(self, *, repair: bool = True) -> None:
        """Keep other programs from changing the set's folder, until
        :func:`~.bundle.give_back_folder`. When another one had it since, or a session
        could not save everything (:attr:`unsettled`), the set is read again, and
        repaired like at opening: that program may have crashed. Not while a session of
        this program goes on, whose half-saved work would look like a crash.

        Raises:
            NoWriteAccess: The set is :attr:`read_only`, or (``SetInUse``) another
                program is changing it.
        """
        self._writing()
        before = take_folder(self.bundle_dir, self._holder)
        self.unsettled = self.unsettled or before not in ("", self._holder)
        if not self.unsettled:
            return
        try:
            if self._config_path().exists():
                self._config = read_set_config(self.bundle_dir)
            self.history = History(self)
            if self.is_local:
                self.rows = list((self.read_local_table() or {}).values())
            if repair and taken_once(self.bundle_dir):
                if self.table_id is not None:
                    self.ensure_connected()
                    self.rows = self._read_table_rows(self.table_id)
                self._repair()
        except BaseException:
            give_back_folder(self.bundle_dir)
            raise

    @contextlib.contextmanager
    def _taken(self, *, repair: bool = True) -> Iterator[None]:
        self.take(repair=repair)
        try:
            yield
        finally:
            give_back_folder(self.bundle_dir)

    @property
    def annotation_type(self) -> str:
        return self._config.methodology.annotation_types[0]

    @property
    def _seed(self) -> int:
        """The training set's seed; generated and stored in the config when unset."""
        seed = self._config.split.seed
        if seed is None:
            seed = secrets.randbelow(2**31)
            self._config.split.seed = seed
        return seed

    def _server(self) -> str:
        host = getattr(self.conn, "host", None) or "omero"
        return server_slug(str(host), getattr(self.conn, "port", None))

    def _connected_server(self) -> bas.OmeroServer | None:
        """The OMERO server the images are read from, recorded in the config so the
        exported set's ``omero:image:<id>`` URIs can be traced to their images."""
        if self._config.source != "omero" or self.conn is None:
            return None
        return connected_server(self.conn)

    @property
    def bundle_dir(self) -> Path:
        """This training set's folder under :attr:`home` (see :mod:`..bundle`)."""
        if self._bundle is None:
            identity, name = self._config.identity, self.name or "training_set"
            if self.is_local:
                if identity.local_uuid is None:
                    identity.local_uuid = new_local_id()
                self._bundle = local_bundle(self.home, identity.local_uuid, name)
            elif identity.table_id is None:
                raise RuntimeError(
                    "The training set's folder is named after its OMERO table, "
                    "which does not exist yet"
                )
            else:
                folder = omero_bundle(
                    self.home, self._server(), identity.table_id, name
                )
                kept = folder / "config.yaml"
                if kept.exists() and (
                    on_server(AnnotationConfig.from_yaml(kept), self.conn) is False
                ):  # another server was at this address before, with the same table ID
                    here = connected_server(self.conn).database_uuid or "other"
                    folder = folder.with_name(f"{folder.name}_{here[:8]}")
                self._bundle = folder
        return self._bundle

    def _config_path(self) -> Path:
        return self.bundle_dir / "config.yaml"

    def save_config(self) -> None:
        """Write the config into the set's folder, atomically."""
        self._writing()
        yaml_text = self._config.to_yaml()
        atomic_write(
            self._config_path(), lambda tmp: tmp.write_text(yaml_text, encoding="utf-8")
        )

    def _validate_setup(self):
        """Validate the pipeline setup."""
        # Without a connection nothing can be written back; fail now, not after annotating.
        if self.conn is None and not self.is_local:
            raise ValueError(
                "An OMERO connection is required unless the set is stored locally (storage: local)"
            )

    def _get_input_folders(self) -> dict:
        """Return input folder paths for the current workflow configuration.

        Separate channels (label_channel != training_channels):
          - 'annotation_input': the channel you annotate (e.g. fluorescence)
          - 'model_input': the channel the model consumes (e.g. brightfield)
        Single channel:
          - 'annotation_input': serves both roles
        """
        folders = {"annotation_input": self.bundle_dir / "annotation_input"}
        if self._config.uses_separate_channels():
            folders["model_input"] = self.bundle_dir / "model_input"
        return folders

    def _get_table_title(self) -> str:
        """Generate table title based on configuration."""
        if self._config.name:
            return self._config.name
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        container_ids = self._config.omero.get_all_container_ids()
        if len(container_ids) > 1:
            return f"{self._config.omero.container_type}_multi_{len(container_ids)}_{timestamp}"
        container_id = container_ids[0] if container_ids else 0
        return f"{self._config.omero.container_type}_{container_id}_{timestamp}"

    def _identity_fields(self, image_meta: ImageMeta) -> dict:
        """Row fields that say which image a unit belongs to."""
        uri = image_meta.image_uri
        fields = {
            "image_uri": uri,
            "image_id": parse_omero_uri(uri),
            "image_name": image_meta.name,
            "level": self._config.zarr.level if self._config.source == "zarr" else 0,
        }
        ref = self._zarr_refs.get(uri)
        if ref is not None:
            fields.update(
                image_name=ref.name or image_meta.name,
                well=ref.well,
                field=ref.field,
                well_metadata=dict(ref.well_metadata),
            )
        well = self._omero_wells.get(uri)
        if well is not None:
            fields.update(well, well_metadata=dict(well["well_metadata"]))
        return fields

    def _well_info(self, uri: str) -> tuple[str, str, dict[str, str]] | None:
        """(plate, well, well key-value pairs) of a plate image, else None."""
        ref = self._zarr_refs.get(uri)
        if ref is not None and ref.well:
            return ref.plate, ref.well, dict(ref.well_metadata)
        well = self._omero_wells.get(uri)
        if well is not None:
            plate = str(self._omero_plates.get(uri, ""))
            return plate, well["well"], dict(well["well_metadata"])
        return None

    def _image_info(self, uri: str) -> ImageInfo:
        """What split planning needs to know about an image."""
        info = self._well_info(uri)
        if info is None:
            return ImageInfo(uri=uri)
        plate, well, well_metadata = info
        return ImageInfo(uri=uri, plate=plate, well=well, well_metadata=well_metadata)

    def _plan_split(
        self,
        uris: list[str],
        unusable: Callable[[Sequence[str]], Iterable[str]] = lambda _: (),
    ) -> dict[str, Category]:
        """Assign images to splits, keeping every split unit within one split.

        See :func:`~omero_annotate_ai.planning.plan_usable_split`. Returns
        ``{uri: category}`` for the selected images, training first.
        """
        plan = plan_usable_split(
            [self._image_info(uri) for uri in uris],
            split_spec(self._config),
            self._seed,
            unusable,
        )
        message = plan.shortfall_message()
        if message is not None:
            warnings.warn(message, UserWarning, stacklevel=2)
        return dict(plan.assignment)

    def _identity(self, image_meta: ImageMeta) -> ImageIdentity:
        fields = self._identity_fields(image_meta)
        return ImageIdentity(
            image_uri=fields["image_uri"],
            image_name=fields["image_name"],
            image_id=fields["image_id"],
            level=fields["level"],
            well=fields.get("well", ""),
            field=fields.get("field", ""),
            well_metadata=fields.get("well_metadata", {}),
        )

    def _units_for_image(self, image: Any, category: Category) -> list[Row]:
        """Processing units (timepoints, z-slices, patches) for one image."""
        meta = self.image_source.metadata(image)
        units = units_for_image(
            meta,
            self._identity(meta),
            coverage_spec(self._config),
            category,
            self._seed,
        )
        return [Row.from_unit(unit) for unit in units]

    def prepare_item(
        self,
        annotation: Row,
        *,
        with_mask: bool = False,
        with_context: bool = True,
    ) -> BatchItem:
        """Load a unit for annotation and save its input image(s) into the bundle.

        Records the digest of the pixels shown to the annotator. ``with_mask`` adds
        the unit's saved mask (a review), ``with_context`` the channels shown on top.
        """
        self.choose_slice(annotation)
        meta = self._meta_for(annotation)
        image_obj = self.image_source.get_image(annotation.image_uri)
        pixels = self._load_image_data(image_obj, meta)
        self._save_inputs(image_obj, meta, annotation.annotation_id, pixels)
        annotation.input_digest = pixel_digest(pixels)
        annotation.input_iscc = image_code(pixels)
        return BatchItem(
            annotation_id=annotation.annotation_id,
            pixels=pixels,
            context=self._context_for(image_obj, meta) if with_context else {},
            unit=annotation.unit(),
            initial_mask=self.saved_mask(annotation) if with_mask else None,
        )

    def choose_slice(self, annotation: Row) -> None:
        """Record which slice a ``focus`` unit shows, once: from then on every channel,
        the ROI and every export use that slice."""
        if annotation.projection == "focus":
            annotation.z_slice = focus_slice(self.image_source, annotation)

    def saved_mask(self, annotation: Row) -> np.ndarray | None:
        """The unit's mask: the folder's copy if it matches the recorded digest,
        else the label file on OMERO (saved into the folder if it has none)."""
        path = mask_path(self.bundle_dir, annotation.annotation_id)
        most = partial(self.most_pixels, annotation)
        here = read_tiff(path, most) if path.exists() else None
        if here is not None and pixel_digest(here) == annotation.mask_digest:
            return here
        if not self.is_local and annotation.label_id is not None:
            pixels = self.download_mask(annotation, annotation.label_id)
            if pixels is not None:
                if here is None:
                    atomic_write(path, lambda tmp: tifffile.imwrite(tmp, pixels))
                return pixels
        return here

    def download_mask(self, annotation: Row, label_id: int) -> np.ndarray | None:
        """The pixels of a label file of this unit on OMERO, or None if it is gone.

        Raises:
            IntegrityError: It holds more pixels than the unit's image.
        """
        most = partial(self.most_pixels, annotation)
        return self.omero_writes.download_label(self.conn, label_id, most)

    def most_pixels(self, annotation: Row) -> int:
        """How many pixels a mask of this unit can have: those of the image in the
        set's folder, else of the image where it comes from."""
        path = input_path(self.bundle_dir, annotation.annotation_id)
        if path.exists():
            with tifffile.TiffFile(path) as tif:
                return tif.series[0].size
        return most_pixels(self.image_source, annotation)

    def make_batch(
        self, index: int, items: Sequence[BatchItem], scratch: Path
    ) -> Batch:
        """A batch for the annotator, writing into its own ``scratch`` folder."""
        specs = self._config.display.specs()
        return Batch(
            index=index,
            items=tuple(items),
            mask_dir=scratch,
            embedding_dir=scratch / "embeddings",
            model_type=self._config.ai_model.pretrained_from or "hvit_t_cells",
            is_volumetric=bool(self._config.sampling.volumetric),
            context_colormaps={name: cmap for _ch, name, cmap in specs},
            colormap=self._config.display.label_colormap,
        )

    def upload_fields(self, annotation: Row) -> dict[str, Any]:
        """Keyword arguments for :meth:`OmeroWrites.upload_label` / ``upload_roi``.

        A max or min projection belongs to no plane: its ROI has no z and shows on
        every slice. A ``focus`` ROI is on the slice that was chosen.
        """
        z: int | None = annotation.z_slice
        if annotation.projection in ("max", "min"):
            z = None
        elif annotation.is_volumetric:
            z = annotation.z_start
        return {
            "tag": self.upload_tag(annotation.annotation_id),
            "trainingset_name": self._config.name,
            "trainingset_description": f"Training set: {self._config.name}",
            "timepoint": annotation.timepoint,
            "z": z,
            "channel": annotation.channel,
            "patch_offset": (
                (annotation.patch_x, annotation.patch_y)
                if annotation.is_patch
                else None
            ),
        }

    def _load_image_data(self, image_obj, metadata: dict) -> np.ndarray:
        """Load the plane or volume an annotation unit refers to, cropped to its patch."""
        timepoint = metadata["timepoint"]
        channel = metadata.get("channel_override", self._config.label_channel())
        image_meta = self.image_source.metadata(image_obj)
        if channel >= image_meta.size_c:
            raise SelectionError(
                f"{image_meta.image_uri} has {image_meta.size_c} channel(s), but this "
                f"set reads channel {channel}. Exclude the image from the set, or "
                f"leave it out of the container."
            )

        region = None
        patches = self._config.sampling.patches
        if patches is not None and "patch_x" in metadata:
            # Use the actual patch dimensions from metadata instead of config
            region = (
                metadata["patch_x"],
                metadata["patch_y"],
                metadata.get("patch_width", patches.width),
                metadata.get("patch_height", patches.height),
            )

        if metadata.get("projection") in ("max", "min"):
            image_data = project(
                self.image_source.read_volume(
                    image_obj,
                    t=timepoint,
                    c=channel,
                    z_start=metadata["z_start"],
                    z_end=metadata["z_end"],
                    region=region,
                ),
                metadata["projection"],
            )
        elif metadata.get("is_volumetric", False):
            image_data = self.image_source.read_volume(
                image_obj,
                t=timepoint,
                c=channel,
                z_start=metadata.get("z_start", 0),
                z_end=metadata.get("z_end", 0),
                region=region,
            )
        else:
            image_data = self.image_source.read_plane(
                image_obj, t=timepoint, c=channel, z=metadata["z_slice"], region=region
            )

        if not image_data.any():
            image_uri = self.image_source.metadata(image_obj).image_uri
            logger.info(
                f"Warning: Image data appears to be all zeros for image {image_uri}"
            )
        return image_data

    def _load_and_stack_channels(
        self, image_obj, meta: dict, channel_indices: list[int]
    ) -> np.ndarray:
        """Load multiple channels and stack them channels-last: (Y,X,C) or (Z,Y,X,C)."""
        arrays = [
            self._load_image_data(image_obj, {**meta, "channel_override": ch})
            for ch in channel_indices
        ]
        return np.stack(arrays, axis=-1)

    def _context_for(self, image_obj, meta: dict) -> dict[str, np.ndarray]:
        """Context channels shown next to the annotated one: ``{name: pixels}``.

        A context channel the image does not have is left out (sets planned before
        images were checked for their channels can hold such images).
        """
        size_c = self.image_source.metadata(image_obj).size_c
        if meta.get("projection"):  # fluorescence on top: always the brightest
            meta = {**meta, "projection": "max"}
        context = {}
        for ch, name, _cmap in self._config.display.specs():
            if ch >= size_c:
                logger.warning(
                    "Context channel %d (%s) left out: %s has %d channel(s)",
                    ch,
                    name,
                    self.image_source.metadata(image_obj).image_uri,
                    size_c,
                )
                continue
            context[name] = self._load_image_data(
                image_obj, {**meta, "channel_override": ch}
            )
        return context

    def _channels_needed(self) -> int:
        """How many channels an image needs: one more than the highest channel the
        set reads (annotated, training and context channels)."""
        config = self._config
        return 1 + max(
            config.label_channel(),
            *config.training_channels(),
            *config.display.context_channels,
        )

    def _too_few_channels(self, images: Sequence[Any]) -> dict[str, int]:
        """``{uri: size_c}`` of the images lacking a channel the set reads."""
        needed = self._channels_needed()
        metas = [self.image_source.metadata(image) for image in images]
        return {m.image_uri: m.size_c for m in metas if m.size_c < needed}

    def _unusable(self, images: Sequence[Any]) -> dict[str, ImageMeta]:
        """The images the set cannot use: they lack a channel it reads, or have none
        of its timepoints or z-slices."""
        needed, coverage = self._channels_needed(), coverage_spec(self._config)
        metas = [self.image_source.metadata(image) for image in images]
        return {
            m.image_uri: m
            for m in metas
            if m.size_c < needed or not has_planes(m, coverage)
        }

    def _left_out_message(self, unusable: Mapping[str, ImageMeta]) -> str:
        """Which images are left out and why, a sentence per reason."""
        needed = self._channels_needed()
        short = {uri: m.size_c for uri, m in unusable.items() if m.size_c < needed}
        empty = [
            f"{uri} ({m.size_t} timepoint(s), {m.size_z} slice(s))"
            for uri, m in unusable.items()
            if uri not in short
        ]
        said = [self._channel_shortage_message(short)] if short else []
        if empty:
            more = f" and {len(empty) - 10} more" if len(empty) > 10 else ""
            said.append(
                f"Left out {len(empty)} image(s) without any of the timepoints and "
                f"z-slices of this set: {', '.join(empty[:10])}{more}"
            )
        return ". ".join(said)

    def _channel_shortage_message(self, short: dict[str, int]) -> str:
        needed = self._channels_needed()
        listed = ", ".join(f"{uri} ({n})" for uri, n in list(short.items())[:10])
        more = f" and {len(short) - 10} more" if len(short) > 10 else ""
        return (
            f"Left out {len(short)} image(s) with fewer than {needed} channels "
            f"(this set reads channel {needed - 1}): {listed}{more}"
        )

    def _save_inputs(
        self, image_obj, meta: dict, annotation_id: str, pixels: np.ndarray
    ) -> None:
        """Save the annotated pixels to ``annotation_input/{id}.tif``.

        When the model reads another channel than the one annotated, that channel
        goes to ``model_input/{id}.tif``, where reorganize_local_data_for_training()
        reads it from.
        """
        folders = self._get_input_folders()
        self._save_image_to_disk(
            pixels,
            folders["annotation_input"] / f"{annotation_id}.tif",
            self.image_source.metadata(image_obj).pixel_size,
        )
        if "model_input" in folders:
            training_channels = self._config.training_channels()
            train_meta = {**meta, "channel_override": training_channels[0]}
            self._save_training_image(
                image_obj, train_meta, annotation_id, folders["model_input"]
            )

    def _save_image_to_disk(
        self,
        image_data: np.ndarray,
        file_path: Path,
        pixel_size: PixelSize,
        axes: str | None = None,
    ) -> bool:
        """Write ``image_data`` as a TIFF, atomically; ``axes`` e.g. ``'YXC'``."""
        try:
            write_tiff(file_path, image_data, pixel_size, axes=axes)
        except OSError as e:
            logger.debug(f"Error saving image to {file_path}: {e}")
            return False
        logger.debug(f"Saved {file_path} - shape: {image_data.shape}")
        return True

    def _save_training_image(
        self, image_obj, meta: dict, annotation_id: str, output_folder: Path
    ) -> Path | None:
        """Save an image for training/annotation purposes.

        Args:
            image_obj: OMERO image object
            meta: Metadata dict with timepoint, z_slice, channel, etc.
            annotation_id: Unique identifier for the annotation
            output_folder: Directory to save the image

        Returns:
            Path to saved file, or None on failure
        """
        try:
            if not image_obj:
                logger.debug(f"No image object for annotation {annotation_id}")
                return None

            image_data = self._load_image_data(image_obj, meta)
            if image_data is None:
                logger.debug(f"No image data for annotation {annotation_id}")
                return None

            # Validate image data
            if np.all(image_data == 0):
                logger.debug(
                    f"Warning: Image {annotation_id} appears to be all black (all zeros)"
                )

            output_folder.mkdir(parents=True, exist_ok=True)
            image_file = output_folder / f"{annotation_id}.tif"

            pixel_size = self.image_source.metadata(image_obj).pixel_size
            if self._save_image_to_disk(image_data, image_file, pixel_size):
                return image_file
            return None

        except Exception as e:  # noqa: BLE001 - a bad image is skipped, not fatal
            logger.warning("Could not save the image of %s: %s", annotation_id, e)
            return None

    def _get_well_map_annotations(self, well_id: int) -> dict:
        """Get map annotations from a well as a dictionary.

        Args:
            well_id: OMERO well ID

        Returns:
            Dictionary with all key-value pairs from well map annotations
        """
        well_obj = self.conn.getObject("Well", well_id)
        if not well_obj:
            return {}
        return self._well_kv(well_obj)

    @staticmethod
    def _well_kv(well_obj) -> dict:
        """Key-value pairs of all map annotations on an OMERO well."""
        kv_pairs = {}
        for ann in well_obj.listAnnotations():
            if (
                hasattr(ann, "OMERO_TYPE")
                and ann.OMERO_TYPE.__name__ == "MapAnnotationI"
            ):
                # Get key-value pairs from this map annotation
                for kv in ann.getMapValue():
                    kv_pairs[kv.name] = kv.value

        return kv_pairs

    def _check_well_filter(
        self, well_kv_pairs: dict, filters: dict[str, list[str]]
    ) -> bool:
        """Check if well key-value pairs match filter criteria.

        Uses AND logic: ALL filter conditions must be met for a match.

        Args:
            well_kv_pairs: Key-value pairs from well map annotations
            filters: Filter criteria from config (key -> list of acceptable values)

        Returns:
            True if ALL filter conditions are met
        """
        return match_well_filter(well_kv_pairs, filters)

    def _get_image_ids_from_plate(self, container_id: int) -> list[int]:
        """Get image IDs from a single plate, applying well filters if configured.

        Args:
            container_id: The plate ID to get images from.

        Returns:
            List of image IDs from the plate (filtered if well_filters configured).
        """
        filters = self._config.omero.well_filters
        if filters:
            logger.info(f"Applying well filters: {filters}")
            logger.info(f"Filter mode: {self._config.omero.well_filter_mode}")

        well_ids = ezomero.get_well_ids(self.conn, plate=container_id)
        logger.info(f"Found {len(well_ids)} wells in plate {container_id}")

        image_ids = []
        matched_wells = 0
        for well_id in well_ids:
            well_obj = self.conn.getObject("Well", well_id)
            if well_obj is None:
                continue
            well_kv_pairs = self._well_kv(well_obj)
            well_name = _well_name(well_obj.row, well_obj.column)
            if filters:
                matches_filter = self._check_well_filter(well_kv_pairs, filters)
                if matches_filter != (self._config.omero.well_filter_mode == "include"):
                    logger.debug(f"  Well {well_id}: filtered out")
                    self._wells_left_out.append(
                        Candidate(
                            f"omero:well:{well_id}",
                            plate=str(container_id),
                            well=well_name,
                            conditions=dict(well_kv_pairs),
                            left_out=WELL_FILTER,
                        )
                    )
                    continue
            matched_wells += 1
            # The field is the WellSample index, as BlitzGateway's Well.getImage(index) uses it.
            for field, sample in enumerate(well_obj.listChildren()):
                image_id = sample.getImage().getId()
                image_ids.append(image_id)
                self._omero_wells[omero_uri(image_id)] = {
                    "well": well_name,
                    "field": str(field),
                    "well_metadata": dict(well_kv_pairs),
                }
                self._omero_plates[omero_uri(image_id)] = container_id

        if filters:
            logger.info(
                f"After well filtering: {matched_wells}/{len(well_ids)} wells matched, "
                f"{len(image_ids)} images selected"
            )
        return image_ids

    def _get_image_ids_from_single_container(
        self, container_type: str, container_id: int
    ) -> list[int]:
        """Get image IDs from a single OMERO container.

        Args:
            container_type: Type of container (dataset, project, plate, screen, image).
            container_id: The container ID.

        Returns:
            List of image IDs from the container.
        """
        if container_type == "dataset":
            return list(ezomero.get_image_ids(self.conn, dataset=container_id))
        if container_type == "project":
            dataset_ids = ezomero.get_dataset_ids(self.conn, project=container_id)
            image_ids = []
            for ds_id in dataset_ids:
                image_ids.extend(ezomero.get_image_ids(self.conn, dataset=ds_id))
            return image_ids
        if container_type == "plate":
            return self._get_image_ids_from_plate(container_id)
        if container_type == "screen":
            plate_ids = ezomero.get_plate_ids(self.conn, screen=container_id)
            image_ids = []
            for plate_id in plate_ids:
                image_ids.extend(self._get_image_ids_from_plate(plate_id))
            return image_ids
        if container_type == "image":
            return [container_id]
        raise ValueError(f"Unsupported container type: {container_type}")

    def get_image_uris(self) -> list[str]:
        """URIs of the images the config selects (OMERO container or OME-Zarr URIs).

        In a fixed order (by image ID, or by URI for OME-Zarr).
        """
        self._wells_left_out = []
        if self._config.source == "zarr":
            wells: list[ZarrImageRef] = []
            refs = discover_zarr_images(self._config.zarr, self.bundle_dir, wells)
            self._zarr_refs = {ref.uri: ref for ref in refs}
            self._wells_left_out = [
                Candidate(
                    ref.uri,
                    plate=ref.plate,
                    well=ref.well,
                    conditions=ref.well_metadata,
                    left_out=WELL_FILTER,
                )
                for ref in wells
            ]
            logger.info(f"Found {len(refs)} OME-Zarr images")
            return in_order(self._zarr_refs)
        return in_order(omero_uri(i) for i in self.get_image_ids_from_container())

    def get_image_ids_from_container(self) -> list[int]:
        """Get image IDs from the configured OMERO container(s).

        Supports multiple containers of the same type via container_ids.
        For plate containers, applies well filtering if well_filters are configured.

        Returns:
            List of unique image IDs from all configured containers.
        """
        container_type = self._config.omero.container_type
        container_ids = self._config.omero.get_all_container_ids()

        if not container_ids:
            raise ValueError("No container IDs configured")

        all_image_ids = []

        for container_id in container_ids:
            logger.info(f"Loading image IDs from {container_type} {container_id}")
            image_ids = self._get_image_ids_from_single_container(
                container_type, container_id
            )
            logger.info(
                f"  Found {len(image_ids)} image IDs from container {container_id}"
            )
            all_image_ids.extend(image_ids)

        # Remove duplicates while preserving order
        unique_image_ids = list(dict.fromkeys(all_image_ids))

        if len(container_ids) > 1:
            logger.info(
                f"Total: {len(unique_image_ids)} unique image IDs from "
                f"{len(container_ids)} containers"
            )
        else:
            logger.info(f"Found {len(unique_image_ids)} image IDs")

        return unique_image_ids

    def get_images_by_ids(self, image_ids: Sequence[int | str]) -> list[Any]:
        """Get image handles for the given image IDs, skipping ones that do not exist."""
        images = []
        for img_id in image_ids:
            try:
                images.append(self.image_source.get_image(img_id))
            except LookupError:
                logger.debug(f"Image {img_id} not found; skipped")
        logger.info(f"Loaded {len(images)} images (by ID)")
        return images

    def get_images_from_container(self) -> list[Any]:
        """Get OMERO image objects from the configured container.

        Returns:
            List of OMERO image objects
        """
        image_ids = self.get_image_ids_from_container()
        return self.get_images_by_ids(image_ids)

    def save_local_table(self) -> None:
        """Write the folder's ``tracking_table.csv`` (every mode), atomically.

        Unlike the OMERO table it also keeps each unit's last upload error.
        """
        self._writing()
        if not self.rows:
            return
        frame = rows_to_frame(self.rows, local=True)
        table_file = self.bundle_dir / "tracking_table.csv"
        atomic_write(table_file, lambda tmp: frame.to_csv(tmp, index=False))

    def read_local_table(self) -> dict[str, Row] | None:
        """The folder's ``tracking_table.csv`` as rows by ID; None if there is none."""
        path = self.bundle_dir / "tracking_table.csv"
        if not path.exists():
            return None
        return {r.annotation_id: r for r in read_rows(path)}

    def upload_tag(self, annotation_id: str) -> str:
        """Tag for an upload, tying it to this training set's table."""
        if self.table_id is None:
            raise RuntimeError(
                "The tracking table must exist before anything is uploaded"
            )
        return tag_for(self.table_id, annotation_id)

    def write_table(self, rows: Sequence[Row]) -> int:
        """Write ``rows`` to the tracking table, in place (it keeps its ID).

        Only the rows this run changed are written, so rows other computers
        annotate meanwhile are never overwritten with a stale copy.

        Raises:
            TableWriteError: The update failed (chained to the OMERO error).
        """
        self._writing()
        table_id = self.table_id
        assert table_id is not None, "local sets have no tracking table"
        try:
            result = self.omero_writes.write_rows(self.conn, table_id, rows)
        except OmeroAnnotateAIError:
            raise
        except Exception as error:
            raise TableWriteError(
                f"Could not update tracking table {table_id}; the uploads are "
                "saved locally and tagged - resume the set to repair the table"
            ) from error
        self.events(TableWritten(table_id, result["updated"] + result["added"]))
        return table_id

    def _read_table_rows(self, table_id: int) -> list[Row]:
        """The tracking table's rows.

        Raises:
            TableReadError: The table cannot be read or is empty. Opening stops here
                instead of carrying on as if the table were empty.
        """
        try:
            df = self.omero_writes.read_table(self.conn, table_id)
        except OmeroAnnotateAIError:
            raise
        except Exception as error:
            raise TableReadError(f"Could not read tracking table {table_id}") from error
        if df is None or df.empty:
            raise TableReadError(f"Tracking table {table_id} has no rows")
        rows = rows_from_frame(df)
        self._check_projection(rows)
        return rows

    def _check_projection(self, rows: Sequence[Row]) -> None:
        """Refuse rows planned with another projection than the config's.

        It would add units of another kind to the set, and export masks with a
        plane they were not drawn on.
        """
        ours = self._config.projection or ""
        planned = {r.projection for r in rows}
        if planned - {ours}:
            raise ConfigError(
                f"This set was made with projection "
                f"{', '.join(sorted(p or 'none' for p in planned))}, but its config "
                f"says {ours or 'none'}. The projection is fixed when a set is "
                "created: put it back in the set's config.yaml, or create a new set"
            )

    def update_cells(
        self,
        keys: Sequence[str],
        change: Callable[[dict[str, Any]], dict[str, Any] | None],
    ) -> list[str]:
        """Change cells of the table rows for ``keys``, mirrored into ``rows``."""
        self._writing()
        assert self.table_id is not None, "local sets have no tracking table"
        changes: dict[str, dict[str, Any]] = {}

        def record(row: dict[str, Any]) -> dict[str, Any] | None:
            cells = change(row)
            if cells:
                changes[str(row["annotation_id"])] = cells
            return cells

        changed = self.omero_writes.update_cells(self.conn, self.table_id, keys, record)
        by_id = {r.annotation_id: r for r in self.rows}
        for annotation_id in changed:
            for name, value in changes[annotation_id].items():
                setattr(by_id[annotation_id], name, value)
        if changed:
            self.save_local_table()
        return changed

    def current_rows(self, keys: Sequence[str]) -> dict[str, Row]:
        """The tracking table's rows for ``keys`` as they are now, by ID."""
        assert self.table_id is not None, "local sets have no tracking table"
        frame = self.omero_writes.read_rows(self.conn, self.table_id, keys)
        return {r.annotation_id: r for r in rows_from_frame(frame)}

    def ensure_connected(self) -> None:
        """Before remote work: restore a dropped OMERO connection.

        See :func:`omero_annotate_ai.omero.simple_connection.ensure_connected`.
        """
        if self.conn is not None:
            ensure_connected(self.conn)

    def use_connection(self, conn: Any) -> None:
        """Go on with another connection of the same user, after a new login."""
        self.conn = conn
        if isinstance(self.image_source, OmeroImageSource):
            self.image_source.conn = conn

    def refresh(self, *, sessions: bool = False) -> None:
        """Take over what other computers saved meanwhile (OMERO sets).

        Units another session annotated (or reviewed: a newer label file) get the
        table's row; rows another computer added are appended; claims are updated.
        ``sessions=True`` also reads the session records, notes and history they
        published.
        """
        if self.is_local or self.table_id is None:
            return
        self.ensure_connected()
        remote = {r.annotation_id: r for r in self._read_table_rows(self.table_id)}
        for position, row in enumerate(self.rows):
            theirs = remote.pop(row.annotation_id, None)
            if theirs is None:
                continue
            newer = (theirs.label_id or 0) > (row.label_id or 0)  # OMERO IDs only grow
            # Excluded here, then drawn, and that upload failed: our row knows what
            # it left on OMERO, and the exclusion is no news.
            drawn = row.mask_digest is not None and theirs.session == row.session
            if theirs.excluded and drawn:
                newer = False
            elif theirs.processed and not row.processed:
                newer = True
            if theirs.processed and newer:
                keep_local_values(theirs, row)
                self.rows[position] = theirs
            else:
                row.claimed_by, row.claimed_at = theirs.claimed_by, theirs.claimed_at
        self.rows.extend(remote.values())
        if sessions:
            self._merge_remote_config()
            self.history.pull()
        if not self.read_only:
            self.save_local_table()

    def publish_config(self) -> int | None:
        """Replace the set's one config YAML on OMERO with the local one.

        What other computers published meanwhile is merged in first (see
        :meth:`_merge_remote_config`).
        """
        self._writing()
        if self.table_id is None:
            return None
        self._merge_remote_config()
        self.save_config()
        file_id = self.omero_writes.replace_config(
            self.conn,
            self.table_id,
            str(self._config_path()),
            self._config.omero.container_type,
            self._config.omero.get_primary_container_id(),
        )
        self._note_edits.clear()
        self._description_edits.clear()
        return file_id

    # --- Creating and opening ----------------------------------------------------

    @classmethod
    def create(
        cls,
        config: AnnotationConfig,
        conn: Any = None,
        *,
        home: str | Path | None = None,
        image_source: ImageSource | None = None,
        omero_writes: OmeroWrites | None = None,
        events: EventSink | None = None,
        cancel: Callable[[], bool] | None = None,
        images: Sequence[Any] | None = None,
    ) -> TrainingSet:
        """A new training set: select the images, plan the units (:meth:`plan`) and
        start tracking them (:meth:`start_tracking`).

        Raises:
            ConfigError: ``config`` already belongs to a set (use :meth:`open`).
            SelectionError: Too few images for the requested counts.
        """
        ts = cls.plan(
            config,
            conn,
            home=home,
            image_source=image_source,
            omero_writes=omero_writes,
            events=events,
            cancel=cancel,
            images=images,
        )
        ts.start_tracking()
        return ts

    @classmethod
    def plan(
        cls,
        config: AnnotationConfig,
        conn: Any = None,
        *,
        home: str | Path | None = None,
        image_source: ImageSource | None = None,
        omero_writes: OmeroWrites | None = None,
        events: EventSink | None = None,
        cancel: Callable[[], bool] | None = None,
        images: Sequence[Any] | None = None,
    ) -> TrainingSet:
        """A set that is not tracked anywhere yet: its images are selected and its
        units planned, nothing is written to OMERO. ``config`` itself is not changed.

        ``images`` (image handles of the image source) limits the selection to
        those images; by default the config's container or OME-Zarr URIs are used.

        Raises:
            ConfigError: ``config`` already belongs to a set (use :meth:`open`).
            SelectionError: Too few images for the requested counts.
        """
        if conn is not None:
            ensure_connected(conn)
        identity = config.identity
        if identity.table_id is not None or identity.local_uuid is not None:
            raise ConfigError(
                "This config already belongs to a training set; open it with "
                "TrainingSet.open()"
            )
        ts = cls(
            config.model_copy(deep=True),
            conn,
            image_source=image_source,
            omero_writes=omero_writes,
            home=home,
            events=events,
            cancel=cancel,
        )
        ts.rows = ts._plan_rows(images)
        # From the connection, not from the config an earlier set was made with; only
        # the webclient address comes from the template, for the same server
        ts._config.omero_server = _with_web_url(
            ts._connected_server(), config.omero_server
        )
        return ts

    def start_tracking(self) -> None:
        """Make a planned set real.

        For ``storage: omero`` the tracking table is created (and linked to the
        containers) and the config published next to it; ``storage: local`` sets
        get a local ID. Either way the set's folder holds ``config.yaml`` and
        ``tracking_table.csv``.
        """
        self._name_candidates()
        if not self.is_local:
            self.ensure_connected()
            self._config.identity.server = self._server()
            self._config.identity.table_id = self.omero_writes.create_table(
                self.conn,
                self.rows,
                self._get_table_title(),
                self._config.omero.container_type,
                self._config.omero.get_all_container_ids(),
            )
        self.save_local_table()
        self.save_config()
        self.publish_config()
        self._save_candidates()

    # --- The images the set was chosen from ----------------------------------------

    def candidates(self) -> list[Candidate]:
        """Every image the set was chosen from, and why the others were left out (see
        :mod:`omero_annotate_ai.candidates`); empty for a set made before 0.7."""
        if self._candidates is None:
            text = None
            if self.table_id is not None:
                text = self.omero_writes.read_candidates(self.conn, self.table_id)
            file = self.bundle_dir / CANDIDATES_FILE
            if text is None and file.is_file():
                text = file.read_text(encoding="utf-8")
            self._candidates = candidate_list.from_csv(text) if text else []
        return self._candidates

    def check_choice(self) -> ChoiceCheck:
        """Choose the images again from the recorded candidates, numbers and seed, and
        say whether that gives this set. The images themselves are not needed."""
        return check_choice(self._config, self.rows, self.candidates())

    def _candidate(self, uri: str) -> Candidate:
        plate, well, conditions = self._well_info(uri) or ("", "", {})
        ref = self._zarr_refs.get(uri)
        field = ref.field if ref else self._omero_wells.get(uri, {}).get("field", "")
        return Candidate(uri, ref.name if ref else "", plate, well, field, conditions)

    def _record_choice(
        self,
        listed: Sequence[str],
        chosen: Sequence[Any],
        unusable: Mapping[str, ImageMeta],
        units_before: int,
    ) -> None:
        """Keep what images were just chosen from: ``listed`` were there, ``chosen``
        came in, and the set cannot use the ``unusable`` ones."""
        known = {c.image_uri: c for c in self.candidates()}
        for well in self._wells_left_out:
            known.setdefault(well.image_uri, well)
        own = self._config.extensions.setdefault(OWN_EXTENSION, {})
        choices = own.setdefault("choices", [])
        for uri in (*listed, *unusable):
            known.setdefault(uri, self._candidate(uri))
        for uri in listed:
            known[uri].rounds += (len(choices),)
        needed = self._channels_needed()
        for uri, meta in unusable.items():
            known[uri].left_out = (
                f"fewer than {needed} channels"
                if meta.size_c < needed
                else "none of the timepoints and z-slices"
            )
        for image in chosen:
            meta = self.image_source.metadata(image)
            candidate = known[meta.image_uri]
            candidate.left_out = ""
            candidate.describe(meta, self.image_source.channel_names(image))
        self._candidates = [known[uri] for uri in in_order(known)]
        own["images"] = candidate_list.about_images(self._candidates)
        training = self._config.training
        counts = ("train_n", "validate_n", "test_n")
        choices.append(
            {
                "when": datetime.now().astimezone().isoformat(timespec="seconds"),
                **made_with(),
                "asked": {name: getattr(training, name) for name in counts},
                "units_before": units_before,
            }
        )

    def _name_candidates(self) -> None:
        """Fill in the names of the OMERO images nobody opened."""
        unnamed = {
            image_id: c
            for c in self.candidates()
            if not c.image_name and (image_id := parse_omero_uri(c.image_uri))
        }
        if unnamed:
            names = self.omero_writes.image_names(self.conn, list(unnamed))
            for image_id, name in names.items():
                unnamed[image_id].image_name = name

    def _save_candidates(self) -> None:
        """Keep the list in the folder and next to the table on OMERO."""
        file = self.bundle_dir / CANDIDATES_FILE
        text = candidate_list.to_csv(self.candidates())
        atomic_write(file, lambda tmp: tmp.write_text(text, encoding="utf-8"))
        if self.table_id is not None:
            self.omero_writes.replace_candidates(
                self.conn,
                self.table_id,
                str(file),
                self._config.omero.container_type,
                self._config.omero.get_primary_container_id(),
            )

    @classmethod
    def open(
        cls,
        ref: int | str | Path,
        conn: Any = None,
        *,
        home: str | Path | None = None,
        image_source: ImageSource | None = None,
        omero_writes: OmeroWrites | None = None,
        events: EventSink | None = None,
        cancel: Callable[[], bool] | None = None,
        prune_duplicates: bool = False,
        read_only: bool = False,
    ) -> TrainingSet:
        """An existing training set, by tracking-table ID or by its folder.

        For OMERO sets the rows come from the tracking table and the set is
        repaired (:meth:`reconcile`) before it is returned. Sessions an earlier
        run left open are closed as ``interrupted``.

        With ``read_only``, or when this user may not change the set, none of that
        happens and nothing is written (:attr:`read_only`). So a set can be looked at
        while an interrupted session waits for repair; open it again without to work
        on it. That is also what you get while a session of another program goes on in
        the set's folder, or when nothing can be written there (:attr:`in_use` says so).

        Raises:
            ConfigError: The set has no config (on OMERO or in its folder), or its
                config names another projection than it was made with.
            WrongServer: The set's table or images are on another OMERO server than
                ``conn`` is logged in to.
            TableReadError: The tracking table cannot be read.
        """
        if conn is not None:
            ensure_connected(conn)
        writes = omero_writes if omero_writes is not None else OmeroWrites()
        root = home_dir(home)
        bundle: Path | None = None
        unknown = False  # whether this is the set's server
        if isinstance(ref, int):
            if conn is None:
                raise ConfigError(
                    "Opening a training set by table ID needs a connection"
                )
            server = server_slug(
                str(getattr(conn, "host", None) or "omero"), getattr(conn, "port", None)
            )
            local = [
                (folder, AnnotationConfig.from_yaml(folder / "config.yaml"))
                for folder in bundles_of(root / server, ref)
                if (folder / "config.yaml").exists()
            ]
            # Not those of a server that was at this address before.
            local = [x for x in local if on_server(x[1], conn) is not False]
            if local:
                bundle, config = local[0]
            else:
                found = writes.read_config(conn, ref)
                if found is None:
                    raise ConfigError(f"Training set {ref} has no config on OMERO")
                if found.storage != "omero" or found.identity.table_id not in (
                    None,
                    ref,
                ):  # anybody in the group can write it: it must not name a folder here
                    raise ConfigError(
                        f"The config of training set {ref} on OMERO belongs to another "
                        "set. Ask the owner of the set who changed it."
                    )
                config = found
        else:
            bundle = Path(ref).expanduser()
            config = read_set_config(bundle)
            if conn is not None and needs_omero(config):
                here = on_server(config, conn)
                if here is False:
                    made_on = config.omero_server
                    raise WrongServer(config.name, made_on.host if made_on else None)
                unknown = here is None
        ts = cls(
            config,
            conn,
            image_source=image_source,
            omero_writes=writes,
            home=root,
            events=events,
            cancel=cancel,
            bundle=bundle,
        )
        ts._only_look = read_only
        if ts.is_local:
            ts.rows = list((ts.read_local_table() or {}).values())
            ts._check_projection(ts.rows)
            if unknown:
                ts._check_images_are_here()
        else:
            if ts.table_id is None:
                raise ConfigError("This OMERO training set's config has no table ID")
            ts.rows = ts._read_table_rows(ts.table_id)
            if unknown:
                ts._check_images_are_here()
            image_id = ts.rows[0].image_id if ts.rows else None
            ts.access = writes.access(conn, ts.table_id, image_id)
        if not ts.read_only:
            try:
                with ts._taken(repair=False):
                    ts._repair(prune_duplicates)
                return ts
            except SetInUse as error:
                ts.in_use, ts._only_look = str(error), True
            except OSError as error:
                if error.errno not in NOT_WRITTEN:
                    raise
                logger.warning("%s cannot be changed", ts.bundle_dir, exc_info=True)
                ts = cls.open(
                    ref,
                    conn,
                    home=home,
                    image_source=image_source,
                    omero_writes=omero_writes,
                    events=events,
                    read_only=True,
                )
                ts.in_use = (
                    f"Nothing can be written into the folder {ts.bundle_dir}, so this "
                    "set can only be looked at. Check that the disk is not full and that "
                    "you may change the folder, then open the set again."
                )
                return ts
        if not ts.is_local:  # nothing may be written: no repair, no claims
            local_rows = ts.read_local_table() or {}
            for row in ts.rows:
                local = local_rows.get(row.annotation_id)
                keep_local_values(row, local)
                if local is not None and not row.processed:
                    row.error = local.error  # an upload that failed here
        if ts.history.pull():
            ts._catch_up_history()
        return ts

    def _repair(self, prune_duplicates: bool = False) -> None:
        """What opening a set does before anybody works on it."""
        local_rows = self.read_local_table()  # before anything rewrites it
        # First: it tells whether outlines found here were saved once. Without it
        # nothing is noted that other computers may know better.
        pulled = self.history.pull()
        self.unsettled = False
        reconcile(
            self, local_rows, prune_duplicates=prune_duplicates, cancel=self.cancel
        )
        if not self.is_local:
            self._release_own_claims()  # after it: nobody draws what it uploads
            self._report_claims()
        if self._config.omero_server is None:  # a set made before it was recorded
            self._config.omero_server = self._connected_server()
            if self._config.omero_server is not None:
                self.save_config()
        if pulled:
            self._catch_up_history()
        self._close_open_sessions()

    def _catch_up_history(self) -> None:
        """Write down what the rows tell that is in no history: work an interrupted run
        or version 0.6 did."""
        self.meet_sessions(self.rows)
        self.history.note(self.rows)
        self.history.publish()

    def meet_sessions(self, rows: Iterable[Row]) -> None:
        """Read the sessions of other computers that saved ``rows``: whose they are."""
        known = {s.id for s in self._config.sessions}
        if any(r.processed and r.session not in known for r in rows):
            self._merge_remote_config()

    def _check_images_are_here(self) -> None:
        """For a set that does not say which server it is on: refuse this one if its
        table, or for a local set its images, are not the set's."""
        rows = list((self.read_local_table() or {}).values())
        if self.is_local:
            rows = rows[:5]  # one may be renamed or deleted
            here = {(r.annotation_id, self._image_name(r)) for r in rows}
        else:
            here = {(r.annotation_id, r.image_name) for r in self.rows}
        if rows and not any((r.annotation_id, r.image_name) in here for r in rows):
            raise WrongServer(self.name, None)

    def _image_name(self, row: Row) -> str | None:
        try:
            image = self.image_source.get_image(row.image_uri)
        except LookupError:
            return None
        return self.image_source.metadata(image).name

    def _plan_rows(self, images: Sequence[Any] | None = None) -> list[Row]:
        """Select the images and plan their units (a new set)."""
        given = {}
        if images is not None:
            given = {self.image_source.metadata(i).image_uri: i for i in images}
        # Sorted, so that the random selection and division depend on the seed and
        # the images only, not on the order in which the server lists them.
        uris = in_order(given) if images is not None else self.get_image_uris()
        if not uris:
            where = (
                f"OME-Zarr URIs {self._config.zarr.uris}"
                if self._config.source == "zarr"
                else f"{self._config.omero.container_type} "
                f"{self._config.omero.get_all_container_ids()}"
            )
            raise SelectionError(f"No images found in {where}")
        # Images the set cannot use are left out, and the split is planned again over
        # the rest; only the chosen images are looked at.
        left_out: dict[str, ImageMeta] = {}
        chosen: list[Any] = []

        def unusable(picked: Sequence[str]) -> Iterable[str]:
            nonlocal chosen
            chosen = (
                [given[uri] for uri in picked]
                if given
                else self.get_images_by_ids(picked)
            )
            found = self._unusable(chosen)
            left_out.update(found)
            return found

        try:
            plan = self._plan_split(uris, unusable)
        except SelectionError as exc:
            if not left_out:
                raise
            raise SelectionError(f"{exc} {self._left_out_message(left_out)}") from exc
        if left_out:
            warnings.warn(self._left_out_message(left_out), UserWarning, stacklevel=2)
        rows: list[Row] = []
        for image in chosen:
            uri = self.image_source.metadata(image).image_uri
            rows.extend(self._units_for_image(image, plan[uri]))
        self._candidates = []
        own = self._config.extensions.setdefault(OWN_EXTENSION, {})
        own.update(created_with=made_with(), choices=[])
        usable = [uri for uri in uris if uri not in left_out]
        self._record_choice(usable, chosen, left_out, 0)
        logger.info("Planned %d units in %d images", len(rows), len(plan))
        return rows

    # --- Using the set -----------------------------------------------------------

    def units(self) -> tuple[Row, ...]:
        """Copies of the set's rows, one per annotation unit."""
        return tuple(r.model_copy() for r in self.rows)

    @_in_turn
    def extend(
        self,
        *,
        train_n: int | None = None,
        validate_n: int | None = None,
        test_n: int | None = None,
    ) -> int:
        """Raise the image counts and add images to reach them.

        Existing rows are never removed. Returns the number of images added.

        Raises:
            ConfigError: A count is lower than the set already has.
        """
        self.ensure_connected()
        if not self.is_local:
            self.refresh()  # rows other computers added count towards the targets
            self._merge_remote_config()
            self._candidates = None  # another computer may have extended the set
        training = self._config.training
        for key, value in (
            ("train_n", train_n),
            ("validate_n", validate_n),
            ("test_n", test_n),
        ):
            if value is None:
                continue
            if value < getattr(training, key):
                raise ConfigError(
                    f"{key} can only be raised (it is {getattr(training, key)})"
                )
            setattr(training, key, value)
        before = len(self.rows)
        added = self._extend_rows()
        if added:
            self._name_candidates()
            self.save_local_table()
            if not self.is_local:
                self.write_table(self.rows[before:])
            self._save_candidates()
            self._description_edits.add("extensions")
        self.save_config()
        self.publish_config()
        return added

    def _extend_rows(self) -> int:
        """Add images until the counts are met (see :func:`..planning.plan_extension`).

        Counts are split units, as at creation: with ``split.unit: well`` new wells
        are added whole and wells already in the set keep their split. Requests that
        cannot be met are warned about (``UserWarning``).
        """
        training = self._config.training
        if training.segment_all:
            return 0
        spec = split_spec(self._config)
        # Planning needs the plate and well of the images in the set too, also to keep
        # a well on one side of the split; listing the images fills in what
        # _image_info knows about them.
        needs_wells = (
            spec.split_unit == "well"
            or bool(spec.stratify_by)
            or any(row.well for row in self.rows)
        )
        pool: list[str] | None = self.get_image_uris() if needs_wells else None
        left_out: dict[str, ImageMeta] = {}

        def available() -> list[ImageInfo]:
            nonlocal pool
            if pool is None:
                pool = self.get_image_uris()
            return [self._image_info(uri) for uri in pool if uri not in left_out]

        added = 0
        # Picks the set cannot use are left out and replaced by planning again over
        # the images left.
        while True:
            existing = self.rows
            plan = plan_extension(
                [
                    (
                        self._row_info(a) if needs_wells else ImageInfo(a.image_uri),
                        a.category,
                    )
                    for a in existing
                ],
                spec,
                available,
                rng_for(self._seed, "extend", len(existing)),
            )
            if not any(plan.picks.values()):
                break
            before = len(existing)
            listed = [uri for uri in pool or () if uri not in left_out]
            chosen: list[Any] = []
            missing = 0
            for category, picked in plan.picks.items():
                images = self.get_images_by_ids(list(picked))
                found = self._unusable(images)
                left_out.update(found)
                missing += len(found)
                for image in images:
                    if self.image_source.metadata(image).image_uri in found:
                        continue
                    self.rows.extend(self._units_for_image(image, category))
                    chosen.append(image)
                    added += 1
            self._record_choice(listed, chosen, left_out, before)
            if not missing:
                break
        if left_out:
            logger.warning(self._left_out_message(left_out))
        for message in plan.warnings():
            logger.warning(message)
            warnings.warn(message, UserWarning, stacklevel=3)
        return added

    @_in_turn
    def add_units(
        self,
        images: Sequence[int | str],
        *,
        timepoints: Sequence[int],
        whole_plane: bool = False,
        reason: str,
    ) -> int:
        """Add other timepoints of images that are already in the set.

        For when a first look at the annotations shows that the set needs more of
        something it already holds, e.g. a condition with too few objects at the
        timepoints chosen at creation. Each image keeps its split, so nothing moves
        between training, validation and test. With ``whole_plane`` the new units
        are whole planes, also in a set of patches; otherwise they are sampled as
        the set samples (the patch position drawn for the image is used again).
        Units the set already has are skipped.

        Existing rows are never changed or removed: the new rows are appended to
        the same tracking table. What was added, when and why (``reason``) is
        recorded in the config under ``extensions["omero_annotate_ai"]
        ["added_units"]``; ``sampling`` keeps saying how the set was first sampled.
        Returns the number of units added. To add images the set does not hold,
        use :meth:`extend`.

        Raises:
            ValueError: ``reason`` or ``timepoints`` is empty.
            ConfigError: An image is not in the set.
            SelectionError: An image has no such timepoint, or lacks a channel.
        """
        reason = reason.strip()
        if not reason:
            raise ValueError("add_units needs a reason: why the units were added")
        wanted = tuple(dict.fromkeys(int(t) for t in timepoints))
        if not wanted:
            raise ValueError("add_units needs at least one timepoint")
        self.ensure_connected()
        if not self.is_local:
            self.refresh()  # rows other computers added must not be added again
            self._merge_remote_config()
        category_of: dict[str, Category] = {}
        first_row: dict[str, Row] = {}
        for row in self.rows:
            category_of.setdefault(row.image_uri, row.category)
            first_row.setdefault(row.image_uri, row)
        uris = list(
            dict.fromkeys(
                i if isinstance(i, str) and ":" in i else omero_uri(int(i))
                for i in images
            )
        )
        unknown = [uri for uri in uris if uri not in category_of]
        if unknown:
            raise ConfigError(
                f"{', '.join(unknown)} not in the set: add_units adds timepoints of "
                "images the set holds; extend() adds images"
            )
        handles = self.get_images_by_ids(uris)
        short = self._too_few_channels(handles)
        if short:
            raise SelectionError(self._channel_shortage_message(short))
        coverage = dataclasses.replace(
            coverage_spec(self._config),
            timepoint_mode="specific",
            timepoints=wanted,
            n_timepoints=None,
        )
        if whole_plane:
            coverage = dataclasses.replace(coverage, patches=None)
        have = {row.annotation_id for row in self.rows}
        new_rows: list[Row] = []
        for image in handles:
            meta = self.image_source.metadata(image)
            missing = [t for t in wanted if not 0 <= t < meta.size_t]
            if missing:
                raise SelectionError(
                    f"{meta.image_uri} has {meta.size_t} timepoint(s) (0 to "
                    f"{meta.size_t - 1}); no timepoint {missing}"
                )
            # The well, field and well metadata the image's rows already carry: a
            # set opened again has no well lookup of its own (only create fills it).
            known = first_row[meta.image_uri]
            identity = dataclasses.replace(
                self._identity(meta),
                well=known.well,
                field=known.field,
                well_metadata=dict(known.well_metadata),
            )
            units = units_for_image(
                meta,
                identity,
                coverage,
                category_of[meta.image_uri],
                self._seed,
            )
            for unit in units:
                if unit.annotation_id not in have:
                    have.add(unit.annotation_id)
                    new_rows.append(Row.from_unit(unit))
        if not new_rows:
            return 0
        self.rows.extend(new_rows)
        self.save_local_table()
        if not self.is_local:
            self.write_table(new_rows)
        added_units = self._config.own_extension().get("added_units", ())
        added = {
            "added": datetime.now().astimezone().isoformat(timespec="seconds"),
            "images": sorted({row.image_uri for row in new_rows}),
            "timepoints": sorted({row.timepoint for row in new_rows}),
            "region": "whole plane" if whole_plane else "as sampling",
            "n_units": len(new_rows),
            "reason": reason,
        }
        self._save_own(added_units=[*added_units, added])
        return len(new_rows)

    def _save_own(self, **values: Any) -> None:
        """Set values of this package's own extension, and keep and share them."""
        self._config.extensions = {
            **self._config.extensions,
            OWN_EXTENSION: {**self._config.own_extension(), **values},
        }
        self._description_edits.add("extensions")
        self.save_config()
        self.publish_config()

    def _row_info(self, row: Row) -> ImageInfo:
        """Split planning's view of an image in the set (its row's well if unlisted)."""
        info = self._image_info(row.image_uri)
        if info.well is None and row.well:
            return ImageInfo(
                uri=row.image_uri, well=row.well, well_metadata=dict(row.well_metadata)
            )
        return info

    def start_session(
        self,
        *,
        model: str | None = None,
        batch_size: int | None = None,
        review: bool = False,
        ids: Sequence[str] | None = None,
        tool: str | None = None,
    ) -> AnnotationSession:
        """A new session over the pending units, or a review of annotated ones.

        See :mod:`..session`; ``ids`` limits a session to those units, ``tool`` is
        the program that draws the outlines when it is not this one.

        Raises:
            NoWriteAccess: The set is :attr:`read_only`.
        """
        self._writing()
        self.ensure_connected()
        if not self.rows:
            raise ValueError("The training set has no units")
        return AnnotationSession(
            self,
            batch_size=batch_size or self._config.workflow.batch_size or None,
            model=model,
            cancel=self.cancel,
            review=review,
            ids=ids,
            tool=tool,
        )

    def annotate(
        self,
        annotator: Annotator | None = None,
        *,
        batch_size: int | None = None,
        model: str | None = None,
        note: str | None = None,
    ) -> int:
        """Annotate the pending units, batch by batch; returns how many were saved.

        ``annotator`` defaults to micro-SAM in napari. ``note`` is stored with the
        session (see :meth:`set_session_note` to add one afterwards).
        """
        session = self.start_session(
            model=model or self._offered_model(annotator), batch_size=batch_size
        )
        return self._run(session, annotator, note)

    def review(
        self,
        annotator: Annotator | None = None,
        *,
        ids: Sequence[str] | None = None,
        batch_size: int | None = None,
        model: str | None = None,
        note: str | None = None,
    ) -> int:
        """Correct annotated units (all, or ``ids``); returns how many changed.

        Each unit opens with its saved mask (downloaded from OMERO if the folder
        lacks it). A changed mask replaces the upload; an unchanged one is left
        alone. The session is recorded as a review, with ``note``.
        """
        session = self.start_session(
            model=model or self._offered_model(annotator),
            batch_size=batch_size,
            review=True,
            ids=ids,
        )
        return self._run(session, annotator, note)

    def _offered_model(self, annotator: Annotator | None) -> str | None:
        """The model a session with ``annotator`` works with: micro-SAM's, or none."""
        if annotator is None or isinstance(annotator, MicroSamAnnotator):
            return self._config.ai_model.pretrained_from
        return None

    def restore(self, annotation_id: str, digest: str) -> None:
        """Make earlier outlines of a unit the current ones again, as a review session.

        ``digest`` is the ``mask`` of one of its events (``history.of()``), or of
        outlines this computer has and the unit never got (``history.unsaved()``).
        What the unit has now is kept like after any correction.

        Raises:
            LookupError: Nobody kept those outlines, the unit is excluded, or a
                colleague has it open.
        """
        labels = self.history.mask(annotation_id, digest)
        if labels is None:
            raise LookupError(f"These outlines of {annotation_id} were not kept")
        events = (*self.history.of(annotation_id), *self.history.unsaved(annotation_id))
        event = next((e for e in events if e.mask == digest), None)
        made_with = None if event is None else event.made_with
        session = self.start_session(review=True, ids=[annotation_id])
        try:
            batch = session.next_batch()
            if batch is None:
                raise LookupError(f"{annotation_id} is excluded or in use")
            batch.mask_dir.mkdir(parents=True, exist_ok=True)
            path = batch.mask_dir / f"{annotation_id}.tif"
            tifffile.imwrite(path, labels, compression="zlib")
            session.save(
                batch,
                annotation_id,
                path,
                segmented_with=None if made_with == BY_HAND else made_with or None,
            )
        finally:
            session.finish(
                f"Back to the outlines of {event.time}" if event is not None else None
            )

    def _run(
        self,
        session: AnnotationSession,
        annotator: Annotator | None,
        note: str | None,
    ) -> int:
        annotator = annotator if annotator is not None else MicroSamAnnotator()
        try:
            while (batch := session.next_batch()) is not None:
                result = annotator.annotate(batch)
                # Optional: which model proposed each mask (MicroSamAnnotator with
                # the Segment with model dock, see presegment.py).
                proposed = getattr(annotator, "segmented_with", None)
                session.commit(batch, result, segmented_with=proposed)
                session.release(batch)
        except BaseException:
            session.finish(status="interrupted")
            raise
        return session.finish(note)

    def _merge_remote_config(self) -> AnnotationConfig | None:
        """Take what other computers published from the config on OMERO.

        - Sessions: this computer's records are kept, other computers' records are
          taken from OMERO - except notes set here (:meth:`set_session_note`). A
          session being started whose number another computer took meanwhile is
          renumbered (no rows carry it yet).
        - Image counts only grow (:meth:`extend`), so the larger count wins.

        - Description fields (:meth:`describe`): OMERO's copy, except fields set
          here.

        Everything else in a set's config is fixed once it is created.
        """
        if self.table_id is None:
            return None
        remote = self.omero_writes.read_config(self.conn, self.table_id)
        if remote is None:
            return None
        host = claims.host_id()
        merged = {s.id: s for s in self._config.sessions}
        for theirs in remote.sessions:
            mine = merged.get(theirs.id)
            if (
                mine is not None
                and mine is self._starting
                and (theirs.host, theirs.started) != (mine.host, mine.started)
            ):
                merged[theirs.id] = theirs
                taken = [*merged, *(t.id for t in remote.sessions)]
                taken += [r.session for r in self.rows]
                mine.id = 1 + max(taken)
                merged[mine.id] = mine
            elif (
                mine is None
                or mine.host not in (None, host)
                or (mine.status == "open" and theirs.status != "open")
            ):  # another computer's session, or one that ended since
                merged[theirs.id] = theirs
        for session_id, note in self._note_edits.items():
            if session_id in merged:
                merged[session_id].note = note
        self._config.sessions = sorted(merged.values(), key=lambda s: s.id)
        for name in DESCRIPTION_FIELDS - self._description_edits:
            setattr(self._config, name, getattr(remote, name))
        training = self._config.training
        for key in ("train_n", "validate_n", "test_n"):
            setattr(
                training,
                key,
                max(getattr(training, key), getattr(remote.training, key)),
            )
        return remote

    def begin_session(
        self,
        model: str | None,
        batch_size: int | None,
        kind: Literal["annotate", "review"] = "annotate",
        tool: str | None = None,
    ) -> int:
        """Record a new session in the config; returns its number.

        ``tool`` is the program that made the masks when it is not this one. ``model``
        is recorded as given; without it, :meth:`end_session` records the models that
        took part.

        For OMERO sets the number follows the sessions on OMERO and is published at
        once, then checked: if another computer published the same number at the
        same time, this session takes the next free one. The check comes as long
        after as publishing took: by then the other computer has published too.
        """
        self._merge_remote_config()
        known = [s.id for s in self._config.sessions] + [r.session for r in self.rows]
        record = SessionRecord(
            id=1 + max([0, *known]),  # unannotated rows carry session -1
            kind=kind,
            started=datetime.now().astimezone(),
            user=self._user(),
            host=claims.host_id(),
            software_version=_software_version(),
            tool=tool,
            model=model,
            batch_size=batch_size,
        )
        self._config.sessions.append(record)
        if self.table_id is None:
            if self._can_save():
                self.save_config()
            return record.id
        self._starting = record
        try:
            for _ in range(5):
                began = time.monotonic()
                self.publish_config()
                time.sleep(time.monotonic() - began)
                remote = self.omero_writes.read_config(self.conn, self.table_id)
                mine = (record.id, record.host, record.started)
                if remote is None or mine in [
                    (s.id, s.host, s.started) for s in remote.sessions
                ]:
                    break
        finally:
            self._starting = None
        return record.id

    def end_session(
        self,
        session_id: int,
        annotated: int,
        note: str | None,
        status: Literal["finished", "interrupted"] = "finished",
    ) -> None:
        """Close a session's record and publish the config."""
        record = self._session(session_id)
        record.ended = datetime.now().astimezone()
        record.status = status
        record.model = record.model or self.history.models(session_id)
        record.n_annotated = annotated
        if note is not None:
            record.note = note
        self.save_config()
        self.publish_config()
        self.history.publish()

    def save_checked(self, keys: Collection[str]) -> None:
        """Record that a person looked at the outlines of these units and left them as
        they are, and share it on OMERO."""
        self._writing()
        self.history.check(keys)
        if not self.is_local:
            self.ensure_connected()
        self.history.publish()

    @_in_turn
    def set_session_note(self, session_id: int, note: str) -> None:
        """Set (or replace) a session's note, locally and on OMERO.

        Works for sessions of other computers too: the note set here wins over
        their copy on OMERO.

        Raises:
            KeyError: The set has no such session.
        """
        if not self.is_local:  # a local set's note and masks need no OMERO
            self.ensure_connected()
        if self.table_id is not None:
            self._merge_remote_config()
        self._session(session_id).note = note
        self._note_edits[session_id] = note
        self.save_config()
        self.publish_config()

    @_in_turn
    def describe(self, **fields: Any) -> None:
        """Change the set's description, locally and on OMERO.

        Takes the description fields of the config (see :data:`DESCRIPTION_FIELDS`),
        e.g. ``ts.describe(version="1", keywords=["nuclei"])``: what a publication or
        a MIFA export needs and is often only known after annotating. What to
        annotate and how it is split (``sampling``, ``split``) is fixed once the
        set exists. A field set here wins over another computer's copy on OMERO.

        Raises:
            ValueError: A field is not a description field, or a value is invalid.
        """
        unknown = set(fields) - DESCRIPTION_FIELDS
        if unknown:
            raise ValueError(
                f"Not description fields: {sorted(unknown)}; describe() takes "
                f"{sorted(DESCRIPTION_FIELDS)}"
            )
        if not self.is_local:
            self.ensure_connected()
        if self.table_id is not None:
            self._merge_remote_config()
        updated = AnnotationConfig.model_validate(
            {**self._config.model_dump(), **fields}
        )
        for name in fields:
            setattr(self._config, name, getattr(updated, name))
        self._description_edits |= set(fields)
        self.save_config()
        self.publish_config()

    def name_me(self, person: bas.Person | None) -> None:
        """Be named, with your ORCID if you give it, in what is exported for others
        ("annotator 1" otherwise); None takes it back for later exports."""
        user = self._user()
        fields = None if person is None else person.model_dump(exclude_none=True)
        self._save_publish(
            lambda publish: (
                publish.setdefault("people", {}).update({user: fields})
                if fields
                else publish.get("people", {}).pop(user, None)
            )
        )

    @property
    def my_name(self) -> bas.Person | None:
        """Who the exports say you are, if you chose to be named (:meth:`name_me`)."""
        fields = named_people(self._config).get(self._user() or "")
        return bas.Person.model_validate(fields) if fields else None

    def share_notes(self, share: bool) -> None:
        """Whether session notes are in what is exported for others. They are left out
        until somebody chooses this: most are messages to colleagues."""
        self._save_publish(lambda publish: publish.update(notes=share))

    @_in_turn
    def _save_publish(self, change: Callable[[dict[str, Any]], object]) -> None:
        if not self.is_local:
            self.ensure_connected()
            self._merge_remote_config()
        publish = copy.deepcopy(self._config.own_extension().get("publish", {}))
        change(publish)
        self._save_own(publish=publish)

    def models(self) -> list[ModelInfo]:
        """The models kept with the set, newest first."""
        if self.table_id is None:
            return local_models(self.bundle_dir / "models")
        return self.omero_writes.list_models(self.conn, self.table_id)

    def _session(self, session_id: int) -> SessionRecord:
        for record in self._config.sessions:
            if record.id == session_id:
                return record
        raise KeyError(f"No session {session_id} in this training set")

    def _close_open_sessions(self) -> None:
        """Sessions a crashed run on this computer left open become ``interrupted``.

        Open sessions of other computers may still be running and stay open.
        """
        changed = False
        host = claims.host_id()
        for record in self._config.sessions:
            if record.status == "open" and record.host in (None, host):
                record.status = "interrupted"
                record.model = record.model or self.history.models(record.id)
                record.n_annotated = sum(
                    r.processed and not r.excluded and r.session == record.id
                    for r in self.rows
                )
                changed = True
        if changed:
            self.save_config()
            drop_old_embeddings(self.bundle_dir)

    def _release_own_claims(self) -> None:
        """Release the claims an earlier run of this user on this computer left."""
        held = [r.annotation_id for r in self.rows if r.claimed_by]
        if held:
            released = claims.release(
                self, claims.owner(self._user()), held, suffix=True
            )
            if released:
                self.events(ClaimsReleased(len(released)))

    def _report_claims(self) -> None:
        """Report units other sessions are annotating now (they are skipped)."""
        hours = self._config.workflow.claim_hours
        live = [
            r.claimed_by.partition("@")[2]
            for r in self.rows
            if not r.processed and claims.is_live(r.claimed_by, r.claimed_at, hours)
        ]
        if live:
            self.events(ClaimsHeld(len(live), tuple(sorted(set(live)))))

    def _can_save(self) -> bool:
        return self.is_local or self.table_id is not None or self._bundle is not None

    @property
    def user(self) -> str | None:
        """The OMERO user (or the login name without a connection)."""
        return self._user()

    def _user(self) -> str | None:
        try:
            return str(self.conn.getUser().getName())
        except Exception:  # noqa: BLE001 - no connection or no user: fall back
            return getpass.getuser()

    def reconcile(self, *, prune_duplicates: bool = False) -> bool:
        """Repair what an interrupted session left (see :mod:`..reconcile`)."""
        if not self.is_local:
            self.ensure_connected()
        with self._taken():
            return reconcile(
                self,
                self.read_local_table(),
                prune_duplicates=prune_duplicates,
                cancel=self.cancel,
            )

    def shared_dir(self) -> Path:
        """Where the copy of the set for others goes by default: a folder of its own
        under ``<home>/exports/``."""
        from .processing.training_functions import default_export_dir

        ref = self.bundle_dir if self.table_id is None else self.table_id
        folder = default_export_dir(ref, self.name, self.home)
        return folder.with_name(f"{folder.name}_shared")

    def write_ro_crate(self, folder: str | Path | None = None) -> Path:
        """Write a copy of the set for others into ``folder`` (default
        :meth:`shared_dir`) as an RO-Crate; returns the metadata file.

        The folder gets the images and masks of the annotated units, the Bioimage
        Annotation Schema documents (``annotation-set.yaml``,
        ``annotation-records.csv``) and ``ro-crate-metadata.json``: the files with
        their digests, the source images, the sessions, and the models trained on the
        set (see :mod:`omero_annotate_ai.schema_export`). It holds no login names, no
        paths of this computer and, unless chosen, no names of annotators and no notes
        (:meth:`name_me`, :meth:`share_notes`): give away this folder, not the set's.

        Raises:
            ConfigError: No licence was chosen (``describe(license=...)``).
        """
        from .schema_export import annotation_set, write_ro_crate

        annotation_set(self._config)  # what is missing is said before files are copied
        folder = Path(folder) if folder is not None else self.shared_dir()
        models = write_shared_files(self, folder)
        return write_ro_crate(self._config, self.rows, folder, models)

    def write_croissant(self, folder: str | Path | None = None) -> Path:
        """Write the copy of the set for others (see :meth:`write_ro_crate`), described
        as a Croissant dataset; returns ``croissant.json``.

        Croissant (MLCommons) is the dataset format ML frameworks load from: the set,
        its masks and image regions, splits, classes and sessions. Needs the set's
        ``description``, ``authors`` and ``url``; raises ``CroissantNotReady``
        naming what is missing (see :mod:`omero_annotate_ai.schema_export`).
        """
        from .schema_export import annotation_set, write_croissant

        annotation_set(self._config)
        folder = Path(folder) if folder is not None else self.shared_dir()
        write_shared_files(self, folder)
        return write_croissant(self._config, self.rows, folder)

    def write_bioimageio_dataset(self, folder: str | Path | None = None) -> Path:
        """Write the copy of the set for others (see :meth:`write_ro_crate`), described
        as a bioimage.io dataset; returns ``rdf.yaml``.

        Needs the set's ``description``, ``authors``, ``keywords``, ``url`` and a
        publication with a DOI (``study.publications``); raises
        ``BioimageioNotReady`` naming what is missing (see
        :mod:`omero_annotate_ai.schema_export`).
        """
        from .schema_export import annotation_set, write_bioimageio_dataset

        annotation_set(self._config)
        folder = Path(folder) if folder is not None else self.shared_dir()
        write_shared_files(self, folder)
        return write_bioimageio_dataset(self._config, self.rows, folder)

    def next_batch_index(self) -> int:
        """Number of the next batch handed out (1, 2, ...)."""
        self._batches_run += 1
        return self._batches_run

    # --- External tools (e.g. Cellpose) -------------------------------------------

    def prepare_external(self) -> int:
        """Save the pending units' images for an external tool; returns how many.

        Images go to ``annotation_input/`` (and ``model_input/`` for separate
        channels); the tool writes ``external_output/{annotation_id}_mask.tif``.
        The units stay pending until :meth:`collect_masks` finds their masks:
        ``annotation_output/`` only ever holds accepted masks, so drafts in
        ``external_output/`` are never uploaded by the repair on open.
        """
        self._writing()
        self.ensure_connected()
        pending = [r for r in self.rows if not r.processed]
        self._save_images_for_external(pending)
        (self.bundle_dir / EXTERNAL_OUTPUT).mkdir(parents=True, exist_ok=True)
        self.save_local_table()
        self.save_config()
        return len(pending)

    def _save_images_for_external(self, rows: Sequence[Row]) -> None:
        folders = self._get_input_folders()
        for row in rows:
            self.choose_slice(row)
            meta = self._meta_for(row)
            image_obj = self.image_source.get_image(row.image_uri)
            saved = self._save_training_image(
                image_obj, meta, row.annotation_id, folders["annotation_input"]
            )
            if saved is None:
                logger.warning("Could not save the image of %s", row.annotation_id)
            if "model_input" in folders:
                channels = self._config.training_channels()
                stacked = self._load_and_stack_channels(image_obj, meta, channels)
                folders["model_input"].mkdir(parents=True, exist_ok=True)
                target = folders["model_input"] / f"{row.annotation_id}.tif"
                axes = "ZYXC" if stacked.ndim == 4 else "YXC"
                size = self.image_source.metadata(image_obj).pixel_size
                if not self._save_image_to_disk(stacked, target, size, axes=axes):
                    logger.warning(
                        "Could not save the model image of %s", row.annotation_id
                    )

    def collect_masks(
        self,
        folder: str = EXTERNAL_OUTPUT,
        *,
        tool: str | None = None,
        model: str | None = None,
    ) -> int:
        """Save the masks an external tool wrote as ``{annotation_id}_mask.tif``.

        ``folder`` is relative to the set's folder and may be a glob pattern. Each
        mask goes through the same write order as a session (one new session). On
        OMERO sets the table is read first and the units claimed: units saved or
        claimed on another computer are skipped. Returns the number of units saved.

        ``tool`` (e.g. ``"Cellpose 4.0"``) and ``model`` (e.g. ``"cpsam"``) are
        recorded in the session and named in the exported metadata. Without
        ``tool`` the session records ``"external tool"`` and no model: the
        config's micro-SAM model did not make these masks.
        """
        if not self.is_local:  # a local set's note and masks need no OMERO
            self.ensure_connected()
        files: list[Path] = []
        folders = (
            list(self.bundle_dir.glob(folder))
            if "*" in folder
            else [self.bundle_dir / folder]
        )
        for found in folders:
            if found.is_dir():
                files += [*found.glob("*_mask.tif"), *found.glob("*_mask.tiff")]
        if not self.is_local:
            self.refresh()  # units saved on other computers meanwhile are skipped
        by_id = {r.annotation_id: r for r in self.rows}
        todo = {
            f.stem.removesuffix("_mask"): f
            for f in files
            if f.stem.removesuffix("_mask") in by_id
            and not by_id[f.stem.removesuffix("_mask")].processed
            # Somebody's outlines wait to be uploaded in the file it would get
            and not (by_id[f.stem.removesuffix("_mask")].error or "").startswith(
                NEEDS_REVIEW
            )
        }
        if not todo:
            return 0
        with self._taken():
            return self._collect(todo, tool or EXTERNAL_TOOL, model)

    def _collect(self, todo: dict[str, Path], tool: str, model: str | None) -> int:
        by_id = {r.annotation_id: r for r in self.rows}
        session_id = self.begin_session(model, None, tool=tool)
        token = claims.token(session_id, self._user())
        if not self.is_local:  # like a session: claim first, skip units held elsewhere
            todo = {
                k: todo[k] for k in claims.claim(self, token, list(todo), len(todo))
            }
        committed: list[Row] = []
        failed: list[str] = []
        for annotation_id, path in todo.items():
            row = by_id[annotation_id]
            if commit_unit(self, row, path, Accepted(session_id)):
                committed.append(row)
            else:
                failed.append(annotation_id)
        if not self.is_local:
            if committed:
                self.write_table(committed)
            if failed:
                claims.release(self, token, failed)
        self.history.note(committed, {})
        self.end_session(session_id, len(committed), None)
        logger.info("Saved %d annotations", len(committed))
        return len(committed)

    def _meta_for(self, annotation: Row) -> dict:
        """A unit's plane, patch and image as the image loaders expect them."""
        meta = {
            "image_id": annotation.image_id,
            "image_uri": annotation.image_uri,
            "timepoint": annotation.timepoint,
            "z_slice": annotation.z_slice,
            "z_start": annotation.z_start,
            "z_end": annotation.z_end,
            "z_length": annotation.z_length,
            "category": annotation.category,
            "channel": annotation.channel,
            "is_volumetric": annotation.is_volumetric,
            "projection": annotation.projection,
        }
        if annotation.is_patch:
            meta.update(
                patch_x=annotation.patch_x,
                patch_y=annotation.patch_y,
                patch_width=annotation.patch_width,
                patch_height=annotation.patch_height,
            )
        return meta


def _software_version() -> str | None:
    try:
        return importlib.metadata.version("omero-annotate-ai")
    except importlib.metadata.PackageNotFoundError:
        return None


# --- Read-only views (never repair, never write) -------------------------------------


@dataclass(frozen=True, slots=True)
class TrainingSetInfo:
    """A training set as an Open dialog lists it."""

    table_id: int
    name: str
    created: str


@dataclass(frozen=True, slots=True)
class TrainingSetSummary:
    """What a set holds: per split ``(done, total)`` units, and its sessions.

    Done counts annotated and excluded units; ``excluded`` holds, per split, how
    many of them were excluded.
    """

    name: str
    table_id: int | None
    storage: str
    progress: dict[str, tuple[int, int]]
    sessions: tuple[SessionRecord, ...]
    excluded: dict[str, int] = dataclass_field(default_factory=dict[str, int])
    unchecked: int = 0
    """Outlined units no person has looked at (a model drew them)."""
    noun: str = "image"
    """What a unit is: an image, or a part of one (:func:`..rows.unit_noun`)."""
    by_model: bool = False
    """A set over all images, which a model of another set outlined."""


def list_training_sets(
    conn: Any, container_type: str, container_id: int
) -> list[TrainingSetInfo]:
    """The training sets tracked on a container, newest first (read-only)."""
    ensure_connected(conn)
    found: list[TrainingSetInfo] = []
    for table in omero_functions.list_annotation_tables(
        conn, container_type, container_id
    ):
        file_ann = conn.getObject("FileAnnotation", int(table["id"]))
        if file_ann is not None and is_supported(file_ann):
            found.append(
                TrainingSetInfo(
                    int(table["id"]), str(table["name"]), str(table.get("created", ""))
                )
            )
    return found


def training_set_choices(
    conn: Any = None,
    container_type: str | None = None,
    container_id: int | None = None,
    *,
    home: str | Path | None = None,
    on_error: Callable[[str], None] | None = None,
) -> list[tuple[str, int | Path]]:
    """``(label, ref)`` for a picker: the sets on a container, then the local sets.

    ``ref`` is a table ID (OMERO set) or a folder (local set), as :func:`summarize`,
    :meth:`TrainingSet.open` and the training export take it. Read-only. With
    ``on_error``, an error listing the OMERO sets is reported there and the local sets
    are still returned; without it, it is raised.
    """
    choices: list[tuple[str, int | Path]] = []
    if conn is not None and container_type and container_id is not None:
        try:
            choices += [
                (f"{s.name} (table {s.table_id})", s.table_id)
                for s in list_training_sets(conn, container_type, int(container_id))
            ]
        except Exception as error:
            if on_error is None:
                raise
            on_error(f"Could not list training sets: {error}")
    folders = sorted((home_dir(home) / "local").glob("*/config.yaml"))
    choices += [(f"{f.parent.name} (local)", f.parent) for f in folders]
    return choices


def read_set_config(ref: int | str | Path, conn: Any = None) -> AnnotationConfig:
    """A set's config, by table ID (from OMERO) or folder, without opening it."""
    if isinstance(ref, int):
        if conn is None:
            raise ConfigError("Reading a set by table ID needs a connection")
        config = OmeroWrites().read_config(conn, ref)
        if config is None:
            raise ConfigError(f"Training set {ref} has no config on OMERO")
        return config
    config_file = Path(ref).expanduser() / "config.yaml"
    if not config_file.exists():
        raise ConfigError(f"No training set in {config_file.parent} (no config.yaml)")
    return AnnotationConfig.from_yaml(config_file)


def summarize(
    ref: int | str | Path, conn: Any = None, *, home: str | Path | None = None
) -> TrainingSetSummary:
    """Progress and sessions of a set, by table ID or folder, without opening it.

    Unlike :meth:`TrainingSet.open` nothing is repaired or written.
    """
    if conn is not None:
        ensure_connected(conn)
    config = read_set_config(ref, conn)
    by_tool = any(s.tool is not None for s in config.sessions)
    if isinstance(ref, int):
        events = OmeroWrites().read_history(conn, ref) if by_tool else []
        events = from_records(events)
        rows = rows_from_frame(omero_functions.read_tracking_table(conn, ref))
    else:
        folder = Path(ref).expanduser()
        events = read_file(folder) if by_tool else []
        csv = folder / "tracking_table.csv"
        rows = read_rows(csv) if csv.exists() else []
    progress = {
        category: (
            sum(r.processed for r in rows if r.category == category),
            sum(r.category == category for r in rows),
        )
        for category in ("training", "validation", "test")
    }
    excluded = {
        category: sum(r.excluded for r in rows if r.category == category)
        for category in progress
    }
    return TrainingSetSummary(
        name=config.name,
        table_id=config.identity.table_id,
        storage=config.storage,
        progress=progress,
        sessions=tuple(config.sessions),
        excluded=excluded,
        unchecked=len(unchecked(rows, config, checked(rows, events))),
        noun=unit_noun(rows),
        by_model=config.own_extension().get("outlined_in") is not None,
    )
