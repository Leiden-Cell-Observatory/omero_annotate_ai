"""Errors omero-annotate-ai raises on purpose.

All derive from :class:`OmeroAnnotateAIError`; those describing bad input also derive
from the matching built-in, so ``except ValueError`` / ``except ImportError`` still work.
"""

import socket


class OmeroAnnotateAIError(Exception):
    """Base class of every error omero-annotate-ai raises on purpose."""


class SelectionError(OmeroAnnotateAIError, ValueError):
    """The requested images cannot be selected (too few, unknown stratify key, no wells)."""


class UnsupportedTableError(OmeroAnnotateAIError, ValueError):
    """The tracking table was not written by this version of omero-annotate-ai."""


class TableValueTooLongError(OmeroAnnotateAIError, ValueError):
    """A string value is longer than its tracking-table column allows."""


class AnnotatorUnavailable(OmeroAnnotateAIError, ImportError):
    """The annotation tool (e.g. micro-SAM with napari) is not installed."""


class RemoteError(OmeroAnnotateAIError):
    """Reading from or writing to OMERO failed; the original error is chained."""


class TableReadError(RemoteError):
    """The tracking table could not be read. A resume stops rather than start fresh."""


class TableWriteError(RemoteError):
    """The tracking table could not be updated. Uploads stay tagged; resume repairs."""


class IntegrityError(OmeroAnnotateAIError):
    """Pixels on disk or on OMERO no longer match the digest recorded for them."""


class Cancelled(OmeroAnnotateAIError):
    """The caller's ``cancel`` callback asked a long operation to stop."""


class ConfigError(OmeroAnnotateAIError):
    """The configuration cannot be used as given.

    Not a ``ValueError`` on purpose: pydantic re-wraps those, and the message naming
    the replacement would be buried.
    """


class RemovedConfigKey(ConfigError):
    """The configuration uses a key this version no longer has; the message names its
    replacement."""


class ConnectionFailed(OmeroAnnotateAIError):
    """Connecting or logging in to OMERO failed; the message says why."""


class SessionEnded(ConnectionFailed):
    """The login behind a connection has ended: only logging in again helps."""


class NoWriteAccess(OmeroAnnotateAIError):
    """The training set can only be looked at: its OMERO user may not change it, or it
    was opened with ``read_only=True``."""


class SetInUse(NoWriteAccess):
    """Another program is changing the training set; ``host`` is the computer it is on
    (empty: not known)."""

    def __init__(self, host: str) -> None:
        here = host in ("", socket.gethostname())
        super().__init__(
            "This set is open in another window or program on "
            f"{'this computer' if here else f'the computer {host}'}, so here it can "
            "only be looked at. Close it there, then open it again here."
        )


class InvalidTrainingData(OmeroAnnotateAIError, ValueError):
    """A training-data folder is missing a split, has unpaired files, or mismatched shapes."""


class WrongServer(ConfigError):
    """The training set is on another OMERO server than the one logged in to.

    ``host`` is the address it was made at (None: not recorded).
    """

    def __init__(self, name: str, host: str | None) -> None:
        self.host = host
        super().__init__(
            f"{name} belongs to the OMERO server {host}. Log in there to open it."
            if host
            else f"The images of {name} are not on this OMERO server, or in a group "
            "you cannot see. Log in to the server it was made on to open it."
        )
