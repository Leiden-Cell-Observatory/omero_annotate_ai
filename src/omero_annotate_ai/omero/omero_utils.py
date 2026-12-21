"""
Generic OMERO utility functions for table and annotation management.

This module provides reusable utilities for common OMERO operations that are
useful across different workflows and not specific to micro-SAM annotation.
"""

import logging
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, Literal

import dask.array as da
import numpy as np
from dask.delayed import delayed

from ._untyped import ezomero, omero_rtypes, omero_sys

logger = logging.getLogger(__name__)

# =============================================================================
# Table Management Utilities
# =============================================================================


def list_user_tables(
    conn,
    container_type: str | None = None,
    container_id: int | None = None,
    namespace: str | None = None,
) -> list[dict]:
    """List all OMERO.tables accessible to the user.

    Args:
        conn: OMERO connection
        container_type: Optional container type to filter by ('dataset', 'project', etc.)
        container_id: Optional container ID to filter by
        namespace: Optional namespace to filter by (recommended for performance)

    Returns:
        List of dictionaries with table information
    """
    if conn is None:
        logger.error("Cannot list tables: OMERO connection is None")
        return []

    tables = []

    try:
        if container_type and container_id:
            # Get file annotation IDs — pass namespace for server-side filtering
            annotations = ezomero.get_file_annotation_ids(
                conn, container_type.capitalize(), container_id, ns=namespace
            )

            for ann_id in annotations:
                try:
                    file_ann = conn.getObject("FileAnnotation", ann_id)
                    if not file_ann or not hasattr(file_ann, "getFile"):
                        continue

                    original_file = file_ann.getFile()
                    if not original_file:
                        continue

                    # Check mimetype to confirm this is an OMERO.table
                    # without loading the table contents
                    mimetype = original_file.getMimetype()
                    if mimetype != "OMERO.tables":
                        continue

                    file_name = original_file.getName() or f"table_{ann_id}"
                    created = ""
                    try:
                        date = file_ann.getDate()
                        if date:
                            created = date.isoformat()
                    except Exception:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
                        pass

                    tables.append(
                        {
                            "id": ann_id,
                            "name": file_name,
                            "created": created,
                            "container_type": container_type,
                            "container_id": container_id,
                            "description": file_ann.getDescription() or "",
                            "namespace": file_ann.getNs() or "",
                        }
                    )
                except Exception:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
                    continue
        else:
            logger.info(
                "Tip: Specify container_type and container_id for more efficient search"
            )

    except Exception as e:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
        logger.error(f"Error listing tables: {e}")

    return tables


def validate_table_schema(
    conn, table_id: int, expected_columns: list[str]
) -> tuple[bool, list[str]]:
    """Validate that table has expected columns.

    Args:
        conn: OMERO connection
        table_id: ID of table to validate
        expected_columns: List of expected column names

    Returns:
        Tuple of (is_valid, missing_columns)
    """
    try:
        from .omero_functions import read_tracking_table

        df = read_tracking_table(conn, table_id)
        actual_columns = set(df.columns)
        expected_set = set(expected_columns)

        missing_columns = list(expected_set - actual_columns)
        extra_columns = list(actual_columns - expected_set)

        is_valid = len(missing_columns) == 0

        if is_valid:
            logger.info(f"Table {table_id} schema is valid")
            if extra_columns:
                logger.info(f"   Extra columns: {extra_columns}")
        else:
            logger.warning(f"Table {table_id} schema is invalid")
            logger.warning(f"   Missing columns: {missing_columns}")

        return is_valid, missing_columns

    except Exception as e:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
        logger.error(f"Error validating table {table_id}: {e}")
        return False, expected_columns


# =============================================================================
# Annotation Management Utilities
# =============================================================================


def list_annotations_by_namespace(
    conn, object_type: str, object_id: int, namespace: str
) -> list[dict]:
    """List annotations by namespace.

    Args:
        conn: OMERO connection
        object_type: Type of object ('Image', 'Dataset', etc.)
        object_id: ID of object
        namespace: Namespace to filter by

    Returns:
        List of annotation dictionaries
    """
    annotations = []

    try:
        # Pass namespace for server-side filtering
        ann_ids = ezomero.get_file_annotation_ids(
            conn, object_type, object_id, ns=namespace
        )

        for ann_id in ann_ids:
            try:
                file_ann = conn.getObject("FileAnnotation", ann_id)
                if file_ann:
                    annotations.append(
                        {
                            "id": ann_id,
                            "namespace": file_ann.getNs(),
                            "description": file_ann.getDescription() or "",
                            "file_name": file_ann.getFile().getName()
                            if file_ann.getFile()
                            else "",
                            "file_size": file_ann.getFile().getSize()
                            if file_ann.getFile()
                            else 0,
                        }
                    )
            except Exception:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
                continue

        logger.info(
            f"Found {len(annotations)} annotations with namespace '{namespace}'"
        )

    except Exception as e:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
        logger.error(f"Error listing annotations: {e}")

    return annotations


# =============================================================================
# Connection and Error Handling Utilities
# =============================================================================


def get_container_info(
    conn, container_type: str, container_id: int
) -> dict[str, Any] | None:
    """Get summary information about a container (Project, Dataset, etc.).

    Args:
        conn: OMERO connection.
        container_type: Type of container ('project', 'dataset', 'plate', 'screen').
        container_id: ID of the container.

    Returns:
        A dictionary with container information or None if an error occurs.
        Dictionary keys include:
        - container_type
        - container_id
        - container_name
        - total_images
        - sample_image_id
        - sample_image_name
        - dimensions
        - pixel_sizes
        - channel_names (from the sample image)
        - channel_names_vary (True if a few other images name channels differently)
    """
    if not conn or not conn.isConnected():
        return None

    try:
        container = conn.getObject(container_type.capitalize(), container_id)
        if not container:
            return None

        image_ids = []
        info = {
            "container_type": container_type,
            "container_id": container_id,
            "container_name": container.getName(),
            "total_images": 0,
            "sample_image_id": None,
            "sample_image_name": None,
            "dimensions": None,
            "pixel_sizes": None,
            "channel_names": None,
            "channel_names_vary": False,
        }

        if container_type == "screen":
            plate_ids = ezomero.get_plate_ids(conn, screen=container_id)
            info["total_plates"] = len(plate_ids)
            all_image_ids = []
            for plate_id in plate_ids:
                all_image_ids.extend(ezomero.get_image_ids(conn, plate=plate_id))
            image_ids = all_image_ids
        else:
            image_ids = ezomero.get_image_ids(conn, **{container_type: container_id})

        total_images = len(image_ids)
        info["total_images"] = total_images

        if total_images > 0:
            sample_image_id = image_ids[0]
            sample_image = conn.getObject("Image", sample_image_id)

            if sample_image:
                info["sample_image_id"] = sample_image_id
                info["sample_image_name"] = sample_image.getName()
                info["dimensions"] = {
                    "T": sample_image.getSizeT(),
                    "C": sample_image.getSizeC(),
                    "Z": sample_image.getSizeZ(),
                    "Y": sample_image.getSizeY(),
                    "X": sample_image.getSizeX(),
                }

                pixel_sizes = {}
                try:
                    size_x = sample_image.getPixelSizeX(units=True)
                    if size_x:
                        pixel_sizes["X"] = (size_x.getValue(), size_x.getSymbol())
                except AttributeError:
                    pass

                try:
                    size_y = sample_image.getPixelSizeY(units=True)
                    if size_y:
                        pixel_sizes["Y"] = (size_y.getValue(), size_y.getSymbol())
                except AttributeError:
                    pass

                try:
                    size_z = sample_image.getPixelSizeZ(units=True)
                    if size_z:
                        pixel_sizes["Z"] = (size_z.getValue(), size_z.getSymbol())
                except AttributeError:
                    pass

                info["pixel_sizes"] = pixel_sizes
                info["channel_names"] = _channel_labels(sample_image)
                info["channel_names_vary"] = any(
                    _channel_labels(conn.getObject("Image", image_id))
                    != info["channel_names"]
                    for image_id in _spread_sample(image_ids[1:], 4)
                )

        return info

    except Exception:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
        return None


def _channel_labels(image) -> list[str] | None:
    """Channel names of an OMERO image, or None if they cannot be read."""
    if image is None:
        return None
    try:
        return [str(label) for label in image.getChannelLabels()]
    except Exception:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
        return None


def _spread_sample(items: list[Any], n: int) -> list[Any]:
    """Up to n items spread evenly across the list, always including the last."""
    if len(items) <= n:
        return list(items)
    step = len(items) / n
    return [items[min(len(items) - 1, round((i + 1) * step) - 1)] for i in range(n)]


# =============================================================================
# Browsing: groups, owners, containers, well metadata
# =============================================================================

# OMERO's built-in groups: never hold data to annotate.
_SYSTEM_GROUPS = {"system", "user", "guest"}
# Namespace MIHCSME_py writes well conditions under (``MIHCSME/AssayConditions``).
MIHCSME_WELL_NS = "MIHCSME/AssayConditions"


def browsable_groups(conn: Any) -> list[Any]:
    """The groups the user can browse, sorted by name.

    An administrator sees every group, others the groups they are a member of.
    """
    groups = (
        conn.getObjects("ExperimenterGroup")
        if conn.isAdmin()
        else conn.getGroupsMemberOf()
    )
    found = {g.getId(): g for g in groups if g.getName() not in _SYSTEM_GROUPS}
    return sorted(found.values(), key=lambda g: g.getName().lower())


def list_groups(conn) -> list[tuple[str, int]]:
    """``(name, id)`` of the groups the user can browse, sorted by name."""
    return [(g.getName(), g.getId()) for g in browsable_groups(conn)]


Sharing = Literal["private", "look", "write"]
"""What members of a group can do with each other's sets."""


def group_sharing(group: Any) -> Sharing:
    """What an OMERO group's permissions mean for working together on a set.

    A set is worked on by updating its table, which only a read-write group allows:
    in a read-annotate group members can add their own outlines to an image, but
    not claim it or record it in the table.
    """
    permissions = group.getDetails().getPermissions()
    if permissions.isGroupWrite():
        return "write"
    return "look" if permissions.isGroupRead() else "private"


@dataclass(frozen=True, slots=True)
class SetAccess:
    """What the logged-in user, and the others in the group, can do with a set."""

    write: bool
    mine: bool
    owner: str
    group: str
    sharing: Sharing


def set_access(conn: Any, table_id: int, image_id: int | None = None) -> SetAccess:
    """Who may outline in the set of a tracking table (read-only).

    Writing takes the right to change the table and to annotate its images
    (``image_id``: one of them). OMERO computes both for the logged-in user.

    Raises:
        ValueError: The table does not exist or is not visible to this user.
    """
    table = conn.getObject("FileAnnotation", int(table_id))
    if table is None:
        raise ValueError(f"Tracking table {table_id} not found (or not visible to you)")
    image = None if image_id is None else conn.getObject("Image", int(image_id))
    owner, group = table.getOwner(), table.getDetails().getGroup()
    return SetAccess(
        write=bool(table.canEdit() and (image is None or image.canAnnotate())),
        mine=owner.getId() == conn.getUserId(),
        owner=owner.getFullName() or owner.getName(),
        group=group.getName(),
        sharing=group_sharing(group),
    )


def full_names(conn: Any, users: Iterable[str]) -> dict[str, str]:
    """The full names of OMERO login names (only those found, with a full name)."""
    found = {
        user: conn.getObject("Experimenter", attributes={"omeName": user})
        for user in users
    }
    return {u: e.getFullName() for u, e in found.items() if e and e.getFullName()}


def list_group_members(conn, group_id: int) -> list[tuple[str, int]]:
    """``(full name, id)`` of the members of a group whose data the user can see."""
    group = conn.getObject("ExperimenterGroup", group_id)
    if group is None:
        return []
    leaders, members = group.groupSummary()
    found = {(e.getFullName(), e.getId()) for e in [*leaders, *members]}
    return sorted(found, key=lambda item: item[0].lower())


def list_containers(
    conn, container_type: str, owner: int | None = None
) -> list[tuple[str, int]]:
    """``(name, id)`` of the containers of one type in the current group.

    ``owner`` limits the list to one user's containers; sorted by name.
    """
    opts = {"owner": owner} if owner is not None else None
    found = conn.getObjects(container_type.capitalize(), opts=opts)
    return sorted(
        ((c.getName() or "", c.getId()) for c in found),
        key=lambda item: (item[0].lower(), item[1]),
    )


def find_container(conn, container_type: str, container_id: int) -> int | None:
    """The group ID a container is in, searching all the user's groups; None if
    the container does not exist or cannot be read."""
    opts = conn.SERVICE_OPTS
    group = opts.getOmeroGroup()
    opts.setOmeroGroup("-1")  # any group
    try:
        found = conn.getObject(container_type.capitalize(), container_id)
    finally:
        opts.setOmeroGroup(group)
    return None if found is None else found.getDetails().getGroup().getId()


def plate_well_metadata(
    conn, container_type: str, container_ids: list[int]
) -> tuple[dict[int, dict[str, str]], set[str]]:
    """Key-value pairs per well of plates (or of the plates of screens).

    Returns ``(wells, mihcsme_keys)``: every well's merged map annotations (as the
    training set reads them when it filters wells; wells without any are included)
    and the keys MIHCSME_py wrote as assay conditions. Two queries, however many
    wells.
    """
    plate_ids = list(container_ids)
    if container_type == "screen":
        plate_ids = [
            pid
            for sid in container_ids
            for pid in ezomero.get_plate_ids(conn, screen=sid)
        ]
    if not plate_ids:
        return {}, set()
    params = omero_sys.ParametersI()
    params.add("pids", omero_rtypes.rlist([omero_rtypes.rlong(i) for i in plate_ids]))
    query = conn.getQueryService()
    wells: dict[int, dict[str, str]] = {
        row[0].val: {}
        for row in query.projection(
            "select w.id from Well w where w.plate.id in (:pids)",
            params,
            conn.SERVICE_OPTS,
        )
    }
    rows = query.projection(
        "select l.parent.id, a.ns, mv.name, mv.value from WellAnnotationLink l, "
        "MapAnnotation a join a.mapValue mv "
        "where l.child.id = a.id and l.parent.plate.id in (:pids)",
        params,
        conn.SERVICE_OPTS,
    )
    mihcsme_keys: set[str] = set()
    for well_id, ns, key, value in rows:
        wells.setdefault(well_id.val, {})[key.val] = value.val
        if ns is not None and ns.val == MIHCSME_WELL_NS:
            mihcsme_keys.add(key.val)
    return wells, mihcsme_keys


# =============================================================================
# Generic Image Loading Utilities
# =============================================================================


def _create_dask_array_for_image(
    conn, image, timepoints: list[int], channels: list[int], z_slices: list[int]
):
    """Create a dask array for a single OMERO image with lazy loading.

    This is a generic utility that could be contributed to ezomero in the future.

    Args:
        conn: OMERO connection
        image: OMERO image object
        timepoints: List of timepoint indices
        channels: List of channel indices
        z_slices: List of z-slice indices

    Returns:
        Dask array for the image
    """
    # Use first of each dimension if multiple provided
    t = timepoints[0] if timepoints else 0
    c = channels[0] if channels else 0
    z = z_slices[0] if z_slices else 0

    # Get image dimensions
    height = image.getSizeY()
    width = image.getSizeX()

    # Create delayed function for loading a single plane
    @delayed
    def load_plane(image_id, z_idx, c_idx, t_idx):
        """Delayed function to load a single plane from OMERO."""
        try:
            # Re-get the image object (connections may not be thread-safe)
            img = conn.getObject("Image", image_id)
            if not img:
                return np.zeros((height, width), dtype=np.uint16)

            pix = img.getPrimaryPixels()
            return pix.getPlane(z_idx, c_idx, t_idx)

        except Exception as e:  # noqa: BLE001 - best effort: OMERO/Ice raise many unrelated types
            logger.error(
                f"Error loading plane {z_idx},{c_idx},{t_idx} for image {image_id}: {e}"
            )
            return np.zeros((height, width), dtype=np.uint16)

    # Create delayed loading task
    delayed_plane = load_plane(image.getId(), z, c, t)

    # Convert to dask array with proper chunking
    # Use reasonable chunk size (e.g., 1024x1024 for large images)
    chunk_size = min(1024, height, width)
    chunks = (chunk_size, chunk_size)

    return da.from_delayed(
        delayed_plane,
        shape=(height, width),
        dtype=np.uint16,
        meta=np.array([], dtype=np.uint16),
    ).rechunk(chunks)
