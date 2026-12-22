"""Is this the server it was last time? Asked before a password or session key is sent.

omero-py encrypts the connection but accepts whoever answers. The desktop app calls
:func:`require`; from then on every connection it makes is checked:

- a certificate signed by an authority this computer trusts, for this name, is fine;
- any other (OMERO makes its own by default) is remembered at the first login, and a
  different one later is refused until the user accepts it (:func:`trust`);
- a server that shows none can be used, and :func:`note` says that it is unchecked.

The check looks at the connection that then carries the password. Notebooks do not call
:func:`require` and connect as before.
"""

from __future__ import annotations

import base64
import hashlib
import json
import socket
import ssl
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from omero.gateway import BlitzGateway

from ..errors import ConnectionFailed
from .private_files import write_private

_required = False
_notes: dict[str, str] = {}


class CertificateChanged(ConnectionFailed):
    """The server shows another certificate than before, or none any more."""

    def __init__(self, address: str, seen: str) -> None:
        self.address, self.seen = address, seen
        shown = " ".join(seen[i : i + 8] for i in range(0, len(seen), 8))
        super().__init__(
            f"{address} does not show the certificate it had before, so nothing was "
            "sent. Its administrator may have replaced it, or somebody pretends to be "
            "this server. Ask the administrator before you accept the new one "
            + (f"(SHA-256 {shown})." if seen else "(it shows none).")
        )


def require() -> None:
    """Check every server from now on, in this process."""
    global _required  # noqa: PLW0603 - the app decides it once, at its start
    _required = True


def servers_file() -> Path:
    return Path.home() / ".omero-annotate-ai" / "servers.json"


def _known() -> dict[str, str]:
    """``{address: SHA-256 of its certificate}``."""
    path = servers_file()
    return json.loads(path.read_text()) if path.exists() else {}


def address_of(host: str, port: int | None) -> str:
    """One spelling per server: a websocket address, else ``host:port``."""
    host = host.strip().lower()
    return host if "://" in host else f"{host}:{port or 4064}"


def note(host: str, port: int | None) -> str:
    """What the user should know about the server just logged in to ("" if nothing)."""
    return _notes.get(address_of(host, port), "")


def trust(changed: CertificateChanged) -> None:
    """Accept the server's new certificate: the user said so."""
    write_private(servers_file(), {**_known(), changed.address: changed.seen})


def _digest(pem: str) -> str:
    lines = [x for x in pem.splitlines() if x and not x.startswith("-----")]
    der = base64.b64decode("".join(lines))
    # Ice on Linux adds notes of OpenSSL behind the certificate, which says how long
    # it is in its first bytes.
    head = 2 + (der[1] & 0x7F)
    return hashlib.sha256(der[: head + int.from_bytes(der[2:head])]).hexdigest()


def _signed(address: str, seen: str) -> bool:
    """Whether an authority this computer trusts vouches for this very certificate, and
    for this name. Ice does not say, so Python asks the server for it once more."""
    url = urlsplit(address if "://" in address else f"//{address}")
    host = url.hostname or ""
    trusted = ssl.create_default_context()
    trusted.minimum_version = ssl.TLSVersion.TLSv1_2
    try:
        with (
            socket.create_connection((host, url.port or 443), timeout=10) as raw,
            trusted.wrap_socket(raw, server_hostname=host) as tls,
        ):
            shown = tls.getpeercert(binary_form=True) or b""
    except (OSError, ValueError):  # an SSLError is an OSError
        return False
    return hashlib.sha256(shown).hexdigest() == seen


def _check(address: str, connection: Any) -> None:
    """Raise :class:`CertificateChanged` unless the server is the one known before."""
    certificates = getattr(connection.getInfo(), "certs", None)
    seen = _digest(certificates[0]) if certificates else ""
    known = _known()
    before = known.get(address)
    if not seen:
        _notes[address] = (
            f"{address} shows no certificate, so nobody can check who this server is."
        )
    if before == seen:
        return
    if not (seen and _signed(address, seen)):
        if before:
            raise CertificateChanged(address, seen)
        if seen:
            _notes[address] = (
                f"No authority vouches for {address}, so nobody can check who this "
                "server is. It is remembered, and you are told if it changes."
            )
    write_private(servers_file(), {**known, address: seen})


class CheckedGateway(BlitzGateway):
    """A gateway that checks the server first, if the process asked for it."""

    _refused: CertificateChanged | None = None

    def _resetOmeroClient(self) -> None:  # noqa: N802 - omero-py's name
        super()._resetOmeroClient()
        if not _required:
            return
        # Without it the session key goes over a second, unencrypted connection.
        self.secure = True
        client: Any = self.c
        address = address_of(str(self.host), self.port)
        get_router = client.getRouter

        def checked_router(communicator: Any) -> Any:
            router = get_router(communicator)

            def create_session(user: str, password: str, context: Any = None) -> Any:
                # Not ice_getConnection(): it stops every thread, so the app's window
                # too, until the server has answered.
                asked = router.begin_ice_getConnection()
                asked.waitForCompleted()
                connection = router.end_ice_getConnection(asked)
                try:
                    _check(address, connection)
                except CertificateChanged as changed:
                    self._refused = changed
                    raise
                # Bound to this connection: should it close now, nothing is sent,
                # instead of over a new one that nobody checked.
                bound = connection.createProxy(router.ice_getIdentity())
                bound = type(router).uncheckedCast(bound)
                return bound.createSession(user, password, context)

            router.createSession = create_session
            return router

        client.getRouter = checked_router

    def connect(self, sUuid: str | None = None) -> bool:  # noqa: N803
        self._refused = None
        _notes.pop(address_of(str(self.host), self.port), None)
        try:
            return super().connect(sUuid)
        finally:
            if self._refused is not None:  # omero-py hides it when joining a session
                raise self._refused
