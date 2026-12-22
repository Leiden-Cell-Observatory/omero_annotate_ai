"""Simple OMERO connection management.

Passwords are never stored: only host, port, username and group are kept in the
connection history.
"""

import configparser
import contextlib
import json
import logging
import os
import re
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import Ice
from dotenv import dotenv_values

from ..errors import ConnectionFailed, SessionEnded
from .certificates import CertificateChanged, CheckedGateway
from .private_files import private_folder
from .tokens import (
    DEFAULT_IDLE_DAYS,
    SavedLogin,
    forget_login,
    login_for,
    save_login,
    saved_logins,
    stored_port,
)

logger = logging.getLogger(__name__)

_URL_HOST = re.compile(r"^wss?://", re.IGNORECASE)


def is_url_host(host: str | None) -> bool:
    """True for websocket URL hosts such as ``wss://server/omero-ws``."""
    return bool(host) and bool(_URL_HOST.match(host.strip()))


KEEPALIVE_SECONDS = 60


def ensure_connected(conn: Any) -> None:
    """Make sure ``conn`` still works before remote work; reconnect if it dropped.

    A dropped connection rejoins its OMERO session. If the session itself ended (an
    idle timeout on the server), the gateway logs in again with the credentials it
    holds in memory for this process; nothing is read from or written to disk. A
    connection made from a session key has no credentials, so it can only rejoin.
    Objects other than a ``BlitzGateway`` (test fakes) are left alone.

    Raises:
        SessionEnded: The login has ended; connect again.
        ConnectionFailed: The connection could not be restored now.
    """
    keep_alive = getattr(conn, "keepAlive", None)
    if keep_alive is None:
        return
    if conn.c is None:  # closed on purpose (e.g. replaced by another login)
        raise SessionEnded("This OMERO connection was closed; connect again")
    with contextlib.suppress(Exception):
        # Without a session factory keepAlive() reconnects by itself but leaves the
        # client's keep-alive pings off: handle that as a drop too. After a failed
        # reconnect asking for it raises.
        if conn.c.sf is not None and keep_alive():
            # The group this session works in (cached by the gateway), to restore it
            # should the session end.
            conn.oai_session_group = conn.getEventContext().groupId
            return
    logger.debug("The connection to OMERO was lost; reconnecting")
    group = getattr(conn, "oai_session_group", None)
    session = conn._sessionUuid
    restored = False
    try:
        # A fresh client: the old one still believes it has a session, so connect()
        # alone would report success. Private omero-py API, pinned by a Docker test.
        conn._resetOmeroClient()
        restored = conn.connect()
        if restored and group is not None and conn.getEventContext().groupId != group:
            conn.setGroupForSession(group)
    except Exception as e:  # noqa: BLE001 - any gateway/Ice failure: not restored
        raise ConnectionFailed(
            f"The connection to OMERO was lost and could not be restored: {e}"
        ) from e
    finally:
        if not restored:  # connect() forgets the session when nobody answers
            conn._sessionUuid = session
    if not restored:
        error = conn.getLastError()
        if isinstance(error, Ice.LocalException):
            raise ConnectionFailed(
                "The connection to OMERO was lost and the server does not answer"
            ) from error
        raise SessionEnded(
            "The connection to OMERO was lost and its session has ended; "
            "connect again (with your password)"
        ) from error
    if conn.c is not None:
        conn.c.enableKeepAlive(KEEPALIVE_SECONDS)
    # A warning so a notebook shows it without any logging set up.
    logger.warning(
        "The connection to OMERO was lost (laptop asleep, network change or a long "
        "pause; OMERO's 'Proxy keep alive failed' message is this) and has been "
        "restored. Nothing was lost; carrying on."
    )


class JoinedGateway(CheckedGateway):
    """A gateway on a session someone else started (OMERO.web, a script, the CLI).

    Closing it detaches: the session stays usable where it came from. (A plain
    ``BlitzGateway.close()`` ends the session for everyone.)
    """

    def close(self, hard: bool = False) -> None:
        super().close(hard=hard)


def _is_entry(entry: dict[str, Any], host: str, username: str, port: Any) -> bool:
    """Whether a history entry is this user on this server: one machine can have
    several, on different ports."""
    return (entry["host"], entry["username"], stored_port(entry.get("port"))) == (
        host,
        username,
        stored_port(port),
    )


@dataclass(frozen=True)
class KnownServer:
    """A server and user logged in to before, with its saved login (token), if any."""

    host: str
    port: int | None
    username: str
    group: str | None
    login: SavedLogin | None

    @property
    def label(self) -> str:
        server = self.host if self.port in (None, 4064) else f"{self.host}:{self.port}"
        text = f"{self.username or 'token'} @ {server}"
        if self.group:
            text += f" ({self.group})"
        return text + (" · saved login" if self.login else "")


class SimpleOMEROConnection:
    """Simple OMERO connection manager; never stores passwords."""

    # Keys read from ~/.ezomero, mapped to their config names. A ``password``
    # entry in that file is deliberately not listed: passwords are never stored,
    # and copying one into the config would spread it to every caller.
    EZOMERO_KEYS = {
        "host": "host",
        "user": "username",
        "group": "group",
        "port": "port",
    }

    def __init__(self):
        """Initialize the connection manager."""
        self.last_connection = None
        # The token the last remembered login saved (None if it could not be saved).
        self.saved_login: SavedLogin | None = None

    def load_config_files(self) -> dict[str, Any]:
        """Load configuration from .env, connection history and .ezomero files.

        Priority order: .env -> connection history -> .ezomero

        The returned dictionary never contains a password: it is always
        entered by the user.

        Returns:
            Dictionary with configuration parameters
        """
        return (
            self._load_env_config()
            or self._load_history_config()
            or self._load_ezomero_config()
        )

    @staticmethod
    def _coerce_port(value: Any) -> int | None:
        """Convert a port read from a config file or environment to an int."""
        if value is None or value == "":
            return None
        try:
            return int(value)
        except (TypeError, ValueError):
            return None

    def _load_env_config(self) -> dict[str, Any]:
        """Read connection settings from a .env file in the working directory.

        Returns:
            Dictionary with configuration parameters, empty if none found
        """
        env_path = Path(".env")
        if not env_path.exists():
            return {}

        try:
            # dotenv_values, not load_dotenv: the file may hold a password, and
            # load_dotenv would export every entry into os.environ where any
            # subprocess of this kernel could read it.
            values = dotenv_values(env_path)

            def lookup(key: str) -> str | None:
                return values.get(key) or os.environ.get(key)

            host = lookup("HOST")
            username = lookup("USER_NAME")
            if not host and not username:
                return {}

            config: dict[str, Any] = {
                "host": host,
                "username": username,
                "group": lookup("GROUP"),
                "source": ".env file",
            }

            port = self._coerce_port(lookup("PORT"))
            if port is not None:
                config["port"] = port

            logger.info("Loaded configuration from .env file")
            return config

        except Exception as e:  # noqa: BLE001 - optional local config must never block connecting
            logger.warning(f"Could not load .env file: {e}")
            return {}

    def _load_history_config(self) -> dict[str, Any]:
        """Read connection settings from the most recent saved connection.

        Returns:
            Dictionary with configuration parameters, empty if none found
        """
        try:
            connections = self.load_connection_history()
            if not connections:
                return {}

            recent = connections[0]
            # Only the source is printed: notebook outputs get committed, and
            # user@host would end up in the repository.
            logger.info("Loaded configuration from connection history")
            config: dict[str, Any] = {
                "host": recent["host"],
                "username": recent["username"],
                "group": recent.get("group"),
                "source": "connection history",
            }

            port = self._coerce_port(recent.get("port"))
            if port is not None:
                config["port"] = port

            return config

        except Exception as e:  # noqa: BLE001 - optional local config must never block connecting
            logger.warning(f"Could not load connection history: {e}")
            return {}

    def _load_ezomero_config(self) -> dict[str, Any]:
        """Read connection settings from ~/.ezomero.

        Only the keys in :attr:`EZOMERO_KEYS` are read, so a ``password`` entry
        in that file is ignored rather than copied into the returned config.

        Returns:
            Dictionary with configuration parameters, empty if none found
        """
        try:
            # Path.home() raises RuntimeError on Windows when the environment
            # has no USERPROFILE/HOMEPATH, so it belongs inside the guard.
            ezomero_path = Path.home() / ".ezomero"
            if not ezomero_path.exists():
                return {}

            parser = configparser.ConfigParser()
            parser.read(ezomero_path)

            if "default" not in parser:
                return {}

            config: dict[str, Any] = {}
            for file_key, config_key in self.EZOMERO_KEYS.items():
                value = parser["default"].get(file_key)
                if value and value.strip():
                    config[config_key] = value.strip()

            if not config:
                return {}

            port = self._coerce_port(config.pop("port", None))
            if port is not None:
                config["port"] = port

            config["source"] = ".ezomero file"
            logger.info("Loaded configuration from .ezomero file")
            return config

        except Exception as e:  # noqa: BLE001 - optional local config must never block connecting
            logger.warning(f"Could not load .ezomero file: {e}")
            return {}

    def connect(
        self,
        host: str,
        username: str,
        password: str,
        group: str | None = None,
        secure: bool = True,
        verbose: bool = True,
        port: int | None = None,
    ) -> Any:
        """Create OMERO connection.

        Args:
            host: OMERO server host, or a websocket URL (``wss://server/omero-ws``)
            username: OMERO username
            password: OMERO password
            group: OMERO group (optional)
            secure: Keep data transfer encrypted after login (default True).
                ``False`` switches to plain TCP after an encrypted login, which
                cannot work over a websocket, so it is ignored for URL hosts.
            verbose: Print connection messages (default True)
            port: OMERO server port. Ignored for URL hosts, which carry their own.

        Returns:
            The connected BlitzGateway.

        Raises:
            ConnectionFailed: The server cannot be reached or the login failed.
        """
        if is_url_host(host):
            secure = True
            port = None

        conn = None
        try:
            if verbose:
                host_display = f"{host}:{port}" if port else host
                logger.info(f"Connecting to OMERO server: {host_display}")

            # Create BlitzGateway connection
            bg_kwargs: dict[str, Any] = {
                "host": host,
                "username": username,
                "passwd": password,
                "group": group,
                "secure": secure,
            }
            if port is not None:
                bg_kwargs["port"] = port

            conn = CheckedGateway(**bg_kwargs)

            # Test connection
            if conn.connect():
                if verbose:
                    user, user_group = conn.getUser(), conn.getGroupFromContext()
                    logger.info("Connected to OMERO Server")
                    logger.info(f"User: {user.getName() if user else '?'}")
                    logger.info(f"Group: {user_group.getName() if user_group else '?'}")

                # Keep the session alive while the user annotates.
                if conn.c is not None:
                    conn.c.enableKeepAlive(KEEPALIVE_SECONDS)

                self.last_connection = conn
                return conn
            failure = conn.getLastError()  # e.g. a server that never answered
        except CertificateChanged:
            self._close_quietly(conn)
            raise
        except Exception as e:  # noqa: BLE001 - any gateway/Ice failure is a failed connection
            self._close_quietly(conn)
            raise ConnectionFailed(f"Could not connect to OMERO: {e}") from e
        self._close_quietly(conn)
        raise ConnectionFailed(
            "Could not log in to OMERO: check the server, username and password"
        ) from failure

    def join_session(
        self, host: str, session_key: str, port: int | None = None, secure: bool = True
    ) -> Any:
        """Join an existing OMERO session by its key (e.g. from OMERO.web or a token).

        The returned gateway never ends that session: closing it only detaches.
        Without a password it cannot log in again once the session has ended.

        Raises:
            ConnectionFailed: The session does not exist (any more) or the server
                cannot be reached.
        """
        if is_url_host(host):
            secure, port = True, None
        kwargs: dict[str, Any] = {"host": host, "secure": secure}
        if port is not None:
            kwargs["port"] = port
        conn = None
        try:
            conn = JoinedGateway(**kwargs)
            if conn.connect(sUuid=session_key):
                if conn.c is not None:
                    conn.c.enableKeepAlive(KEEPALIVE_SECONDS)
                self.last_connection = conn
                return conn
        except CertificateChanged:
            self._close_quietly(conn)
            raise
        except Exception as e:  # noqa: BLE001 - any gateway/Ice failure is a failed join
            self._close_quietly(conn)
            raise ConnectionFailed(f"Could not join the OMERO session: {e}") from e
        self._close_quietly(conn)
        raise ConnectionFailed("Could not join the OMERO session: it may have expired")

    @staticmethod
    def _close_quietly(conn: Any | None) -> None:
        """Close a gateway after a failed connect, so no session is left open."""
        if conn is None:
            return
        with contextlib.suppress(
            Exception
        ):  # closing a dead gateway may raise anything
            conn.close()

    def create_connection_from_config(self, widget_config: dict[str, Any]) -> Any:
        """Create connection from widget configuration.

        The password is only used to log in: it is never written anywhere.
        Host, username, group and port are saved to the connection history. With
        a ``session_key`` (and a host) that session is joined instead, and nothing
        is saved. With ``remember`` true, a password login also saves a token
        (``idle_days``, default 7), so :meth:`connect_saved` needs no password
        next time; see :mod:`omero_annotate_ai.omero.tokens`.

        Args:
            widget_config: Configuration dictionary from widget

        Returns:
            The connected BlitzGateway.

        Raises:
            ConnectionFailed: A field is missing, or connecting failed.
        """
        host = (widget_config.get("host") or "").strip()
        username = (widget_config.get("username") or "").strip()
        # Not stripped: whitespace can be part of a password.
        password = widget_config.get("password") or ""
        session_key = (widget_config.get("session_key") or "").strip()
        group = (widget_config.get("group") or "").strip() or None
        secure = widget_config.get("secure", True)
        port = widget_config.get("port")

        if host and session_key:
            # Joins someone else's session: nothing is remembered for next time.
            return self.join_session(host, session_key, port, secure)
        if not host or not username or not password:
            raise ConnectionFailed(
                "Host, and username and password (or a session key), are required"
            )

        # Create connection first to validate it works
        connection = self.connect(
            host,
            username,
            password,
            group,
            secure,
            verbose=False,
            port=port,
        )

        # Remember host/username/group/port (never the password) for next time
        self.save_connection_details(host, username, group, port, verbose=False)
        self.saved_login = None
        if widget_config.get("remember"):
            idle_days = widget_config.get("idle_days") or DEFAULT_IDLE_DAYS
            try:
                self.saved_login = save_login(
                    connection, host, port, secure=secure, idle_days=idle_days
                )
            except Exception as e:  # noqa: BLE001 - the login itself worked
                logger.warning(f"Connected, but could not save a token: {e}")

        return connection

    def connect_saved(
        self, login: SavedLogin | None = None, host: str | None = None
    ) -> Any:
        """Log in with a saved token, without a password.

        Uses ``login``, else the most recent token for ``host``, else the most recent
        token of all (:func:`~omero_annotate_ai.omero.tokens.saved_logins`).

        Raises:
            ConnectionFailed: No token saved (for ``host``), or it has expired: log in
                with the password (and ``remember``) to make a new one.
        """
        if login is None:
            logins = [x for x in saved_logins() if host is None or x.host == host]
            if not logins:
                where = f" for {host}" if host else ""
                raise ConnectionFailed(
                    f"No saved login{where}: log in with your password once and "
                    "tick 'Stay logged in'"
                )
            login = logins[0]
        try:
            return self.join_session(login.host, login.key, login.port, login.secure)
        except CertificateChanged:
            raise
        except ConnectionFailed as e:
            raise ConnectionFailed(
                f"The saved login for {login.label} no longer works (expired or "
                "ended): log in with your password to make a new one"
            ) from e

    def get_last_connection(self) -> CheckedGateway | None:
        """Get the last successful connection.

        Returns:
            Last BlitzGateway connection or None
        """
        return self.last_connection

    def _get_config_dir(self) -> Path:
        """Get the configuration directory for connection history.

        Returns:
            Path to configuration directory
        """
        return private_folder(Path.home() / ".omero-annotate-ai")

    def _get_connections_file(self) -> Path:
        """Get the path to the connections history file.

        Returns:
            Path to connections.json file
        """
        return self._get_config_dir() / "connections.json"

    def save_connection_details(
        self,
        host: str,
        username: str,
        group: str | None = None,
        port: int | None = None,
        verbose: bool = True,
    ) -> bool:
        """Save connection details to history file.

        Never stores a password.

        Args:
            host: OMERO server host
            username: OMERO username
            group: OMERO group (optional)
            port: OMERO server port (optional)
            verbose: Print a confirmation message

        Returns:
            True if saved successfully, False otherwise
        """
        try:
            connections_file = self._get_connections_file()

            # Load existing connections
            connections = []
            if connections_file.exists():
                with connections_file.open() as f:
                    connections = json.load(f)

            # Create connection entry
            connection_entry = {
                "host": host,
                "username": username,
                "group": group,
                "port": port,
                "last_used": datetime.now(UTC).isoformat(),
                "created_at": datetime.now(UTC).isoformat(),
            }

            # Check if connection already exists
            existing_index = None
            for i, conn in enumerate(connections):
                if _is_entry(conn, host, username, port):
                    existing_index = i
                    break

            if existing_index is not None:
                # Update existing connection
                connection_entry["created_at"] = connections[existing_index][
                    "created_at"
                ]
                del connections[existing_index]
            # First, so it also leads entries with the same timestamp (the sort is
            # stable; a coarse clock gives two quick saves one time).
            connections.insert(0, connection_entry)

            # Sort by last_used (most recent first)
            connections.sort(key=lambda x: x["last_used"], reverse=True)

            # Save to file
            with connections_file.open("w") as f:
                json.dump(connections, f, indent=2)

            if verbose:
                logger.info("Connection details saved to history")
            return True

        except Exception as e:  # noqa: BLE001 - optional local config must never block connecting
            logger.error(f"Error saving connection details: {e}")
            return False

    def load_connection_history(self) -> list[dict[str, Any]]:
        """Load connection history from file.

        Returns:
            List of connection dictionaries, sorted by last_used (most recent first)
        """
        try:
            connections_file = self._get_connections_file()

            if not connections_file.exists():
                return []

            with connections_file.open() as f:
                connections = json.load(f)

            # Sort by last_used (most recent first)
            connections.sort(key=lambda x: x["last_used"], reverse=True)

            return connections

        except Exception as e:  # noqa: BLE001 - optional local config must never block connecting
            logger.error(f"Error loading connection history: {e}")
            return []

    def delete_connection(
        self, host: str, username: str, port: int | None = None
    ) -> bool:
        """Delete a connection from history.

        Args:
            host: OMERO server host
            username: OMERO username
            port: OMERO server port (default 4064)

        Returns:
            True if deleted successfully, False otherwise
        """
        try:
            connections_file = self._get_connections_file()
            if not connections_file.exists():
                return False

            # Load existing connections
            with connections_file.open() as f:
                connections = json.load(f)

            # Find and remove connection
            original_count = len(connections)
            connections = [
                conn
                for conn in connections
                if not _is_entry(conn, host, username, port)
            ]

            if len(connections) < original_count:
                # Save updated connections
                with connections_file.open("w") as f:
                    json.dump(connections, f, indent=2)

                logger.info("Connection deleted from history")
                return True
            logger.debug("Connection not found in history")
            return False

        except Exception as e:  # noqa: BLE001 - optional local config must never block connecting
            logger.error(f"Error deleting connection: {e}")
            return False

    def known_servers(self) -> list[KnownServer]:
        """The servers logged in to before, each with its saved login if there is one.

        Connection history first (most recent first), then saved logins that have
        no history entry (e.g. an ``omero-user-token`` one).
        """
        servers = []
        for entry in self.load_connection_history():
            host, username = entry["host"], entry["username"]
            servers.append(
                KnownServer(
                    host=host,
                    port=entry.get("port"),
                    username=username,
                    group=entry.get("group"),
                    login=login_for(host, username, entry.get("port")),
                )
            )
        listed = {server.login for server in servers}
        servers += [
            KnownServer(login.host, login.port, login.username, None, login)
            for login in saved_logins()
            if login not in listed
        ]
        return servers

    def forget_server(self, server: KnownServer) -> bool:
        """Remove the server from the history and forget its saved login (that also
        ends the login's session on the server; returns whether it did)."""
        self.delete_connection(server.host, server.username, server.port)
        return server.login is not None and forget_login(server.login)
