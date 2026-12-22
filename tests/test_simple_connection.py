"""Tests for SimpleOMEROConnection credential and config handling.

These are unit tests: no OMERO server is contacted. They focus on the paths
where a secret could escape - the connection history, ``.env`` and
``~/.ezomero``. Passwords are never stored anywhere.
"""

import json
import logging
import os
from pathlib import Path

import Ice
import pytest

from omero_annotate_ai.errors import ConnectionFailed, SessionEnded

try:
    import omero_annotate_ai.omero.simple_connection as sc

    CONNECTION_AVAILABLE = True
except ImportError:
    CONNECTION_AVAILABLE = False

LOGGER = "omero_annotate_ai.omero.simple_connection"


pytestmark = [
    pytest.mark.unit,
    pytest.mark.skipif(
        not CONNECTION_AVAILABLE, reason="OMERO dependencies not available"
    ),
]


@pytest.fixture
def manager(tmp_path, monkeypatch):
    """A connection manager with an isolated home directory.

    The cwd is already isolated by the autouse ``isolated_cwd`` fixture, so the
    ``.env`` files these tests write land in a throwaway directory.
    """
    home = tmp_path / "home"
    home.mkdir()
    monkeypatch.setattr(Path, "home", staticmethod(lambda: home))

    return sc.SimpleOMEROConnection()


class TestEnvConfig:
    """.env is read, but never exported into the process environment."""

    def test_password_in_env_file_is_not_leaked(self, manager, monkeypatch):
        monkeypatch.delenv("PASSWORD", raising=False)
        Path(".env").write_text(
            "HOST=omero.example.org\nUSER_NAME=alice\nPASSWORD=s3cret\n"
        )

        config = manager.load_config_files()

        assert config["host"] == "omero.example.org"
        assert config["username"] == "alice"
        # The password must reach neither the config dict nor os.environ, where
        # every subprocess of the kernel would be able to read it.
        assert "password" not in config
        assert "PASSWORD" not in os.environ

    def test_env_file_does_not_pollute_os_environ(self, manager, monkeypatch):
        monkeypatch.delenv("HOST", raising=False)
        Path(".env").write_text("HOST=omero.example.org\nUSER_NAME=alice\n")

        manager.load_config_files()

        assert "HOST" not in os.environ

    def test_port_is_parsed_to_int(self, manager):
        Path(".env").write_text("HOST=omero.example.org\nUSER_NAME=alice\nPORT=6064\n")

        assert manager.load_config_files()["port"] == 6064

    def test_username_without_host(self, manager):
        """Regression: a partial .env must not crash the caller."""
        Path(".env").write_text("USER_NAME=alice\n")

        config = manager.load_config_files()

        assert config["username"] == "alice"
        assert config["host"] is None


class TestEzomeroConfig:
    """~/.ezomero is read through a whitelist."""

    def test_password_in_ezomero_is_ignored(self, manager):
        (Path.home() / ".ezomero").write_text(
            "[default]\n"
            "host=omero.example.org\n"
            "user=alice\n"
            "group=lab\n"
            "port=6064\n"
            "password=s3cret\n"
        )

        config = manager.load_config_files()

        assert config["host"] == "omero.example.org"
        assert config["username"] == "alice"
        assert config["group"] == "lab"
        assert config["port"] == 6064
        assert "password" not in config

    def test_malformed_ezomero_preserves_the_environment(self, manager, monkeypatch):
        """Regression: a parse failure used to permanently drop OMERO_* env vars."""
        monkeypatch.setenv("OMERO_PASSWORD", "from-env")
        monkeypatch.setenv("OMERO_HOST", "omero.example.org")
        (Path.home() / ".ezomero").write_text("this is not valid ini [[[\n")

        assert manager.load_config_files() == {}

        assert os.environ["OMERO_PASSWORD"] == "from-env"
        assert os.environ["OMERO_HOST"] == "omero.example.org"

    def test_unresolvable_home_directory(self, manager, monkeypatch):
        """Regression: Path.home() raises on Windows with a cleared environment.

        tests/test_omero_integration.py wipes os.environ, which leaves Windows
        with no USERPROFILE/HOMEPATH to derive a home from. POSIX falls back to
        the pwd module, so this only ever failed on Windows CI.
        """

        def no_home():
            raise RuntimeError("Could not determine home directory.")

        monkeypatch.setattr(Path, "home", staticmethod(no_home))

        assert manager.load_config_files() == {}


class TestConnectionHistory:
    """Connection history stores metadata only, never a password."""

    def test_history_file_holds_no_secret(self, manager, monkeypatch):
        monkeypatch.setattr(manager, "connect", lambda *a, **kw: object())

        manager.create_connection_from_config(
            {
                "host": "omero.example.org",
                "username": "alice",
                "password": "s3cret",
                "group": "lab",
                "port": 6064,
            }
        )

        raw = (Path.home() / ".omero-annotate-ai" / "connections.json").read_text()
        assert "s3cret" not in raw
        entry = json.loads(raw)[0]
        assert "password" not in entry
        assert entry["host"] == "omero.example.org"
        assert entry["port"] == 6064
        assert all("password" not in conn for conn in manager.load_connection_history())

    def test_delete_connection_removes_the_history_entry(self, manager):
        manager.save_connection_details("omero.example.org", "alice")

        assert manager.delete_connection("omero.example.org", "alice") is True
        assert manager.load_connection_history() == []
        assert manager.delete_connection("omero.example.org", "alice") is False

    def test_two_servers_on_one_machine_are_two_entries(self, manager):
        """They overwrote each other: the list offered only the last one."""

        def ports():
            return [s.port for s in manager.known_servers()]

        for port in (6064, 4064, None):  # 4064 is the default
            manager.save_connection_details("localhost", "alice", None, port)
        assert ports() == [None, 6064]
        first, second = manager.known_servers()
        manager.forget_server(first)
        assert ports() == [6064]
        manager.forget_server(second)
        assert ports() == []

    def test_history_round_trips_the_port(self, manager):
        manager.save_connection_details("omero.example.org", "alice", None, 6064)

        config = manager.load_config_files()

        assert config["port"] == 6064
        assert config["source"].startswith("connection history")

    def test_env_file_takes_priority_over_history(self, manager):
        manager.save_connection_details("history.example.org", "bob")
        Path(".env").write_text("HOST=env.example.org\nUSER_NAME=alice\n")

        assert manager.load_config_files()["host"] == "env.example.org"


class TestCreateConnectionFromConfig:
    """The manager connects, but does not quietly persist secrets."""

    def test_password_is_not_stripped(self, manager, monkeypatch):
        seen = {}

        def fake_connect(host, username, password, group=None, secure=True, **kwargs):
            seen["password"] = password
            return

        monkeypatch.setattr(manager, "connect", fake_connect)

        manager.create_connection_from_config(
            {
                "host": "omero.example.org",
                "username": "alice",
                "password": "  s3 cret  ",
            }
        )

        assert seen["password"] == "  s3 cret  "

    def test_never_persists_the_password(
        self, manager, monkeypatch, tmp_path, caplog, capsys
    ):
        """No file, keychain, log record or printed line holds the password."""
        import sys
        from unittest.mock import MagicMock

        keyring = MagicMock()
        monkeypatch.setitem(sys.modules, "keyring", keyring)
        monkeypatch.setattr(manager, "connect", lambda *a, **kw: object())
        caplog.set_level(logging.DEBUG)

        manager.create_connection_from_config(
            {
                "host": "omero.example.org",
                "username": "alice",
                "password": "s3cret-pw",
            }
        )

        written = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert written, "the connection history should have been written"
        for path in written:
            assert b"s3cret-pw" not in path.read_bytes(), path
        assert not keyring.mock_calls
        assert "s3cret-pw" not in caplog.text
        assert "s3cret-pw" not in capsys.readouterr().out

    def test_has_no_password_storage_api(self, manager):
        import inspect

        assert "keyring" not in inspect.getsource(sc)
        assert not [name for name in dir(manager) if "password" in name.lower()]


class TestHistoryMessage:
    def test_history_message_does_not_name_user_or_host(self, manager, caplog):
        manager.save_connection_details("omero.example.org", "alice", verbose=False)

        with caplog.at_level(logging.INFO, logger=LOGGER):
            manager.load_config_files()

        assert "connection history" in caplog.text
        assert "alice" not in caplog.text and "omero.example.org" not in caplog.text


class TestConnectGatewayArgs:
    """What connect() hands to BlitzGateway, and cleanup on failure."""

    @pytest.fixture
    def gateway(self, monkeypatch):
        from unittest.mock import MagicMock

        gw_cls = MagicMock()
        monkeypatch.setattr(sc, "CheckedGateway", gw_cls)
        return gw_cls

    @pytest.mark.parametrize(
        "host", ["wss://omero.example.org/omero-ws", "WS://omero.example.org/omero-ws"]
    )
    def test_url_host_forces_secure_and_drops_port(self, manager, gateway, host):
        manager.connect(host, "alice", "pw", secure=False, port=4064, verbose=False)

        kwargs = gateway.call_args.kwargs
        assert kwargs["secure"] is True
        assert "port" not in kwargs

    def test_plain_host_keeps_secure_and_port(self, manager, gateway):
        manager.connect(
            "omero.example.org", "alice", "pw", secure=False, port=4064, verbose=False
        )

        kwargs = gateway.call_args.kwargs
        assert kwargs["secure"] is False
        assert kwargs["port"] == 4064

    def test_gateway_closed_when_connect_returns_false(self, manager, gateway):
        gateway.return_value.connect.return_value = False
        reason = gateway.return_value.getLastError.return_value = TimeoutError()

        with pytest.raises(ConnectionFailed, match="log in") as failed:
            manager.connect("omero.example.org", "alice", "pw", verbose=False)
        assert failed.value.__cause__ is reason
        gateway.return_value.close.assert_called_once()

    def test_gateway_closed_when_connect_raises(self, manager, gateway):
        gateway.return_value.connect.side_effect = RuntimeError("router refused")

        with pytest.raises(ConnectionFailed, match="router refused"):
            manager.connect("omero.example.org", "alice", "pw", verbose=False)
        gateway.return_value.close.assert_called_once()


class FakeGateway:
    """Enough of BlitzGateway for ensure_connected: alive, or reconnects (or not)."""

    def __init__(self, alive=True, restores=True, keep_alive_raises=False):
        self.alive, self.restores, self.raises = alive, restores, keep_alive_raises
        self.resets = self.connects = 0
        self.group, self.switched_to = 5, None
        self._sessionUuid, self.error = "key", None
        self.c = type(
            "Client", (), {"sf": object(), "enableKeepAlive": lambda _self, s: None}
        )()

    def getEventContext(self):  # noqa: N802 - BlitzGateway's name
        return type("Ctx", (), {"groupId": self.group})()

    def setGroupForSession(self, group):  # noqa: N802 - BlitzGateway's name
        self.switched_to = group

    def keepAlive(self):  # noqa: N802 - BlitzGateway's name
        if self.raises:
            raise RuntimeError("Ice.ConnectionLostException")
        return self.alive

    def _resetOmeroClient(self):  # noqa: N802 - BlitzGateway's name
        self.resets += 1

    def connect(self):
        self.connects += 1
        if not self.restores:
            self._sessionUuid = None
        return self.restores

    def getLastError(self):  # noqa: N802 - BlitzGateway's name
        return self.error


@pytest.mark.unit
class TestEnsureConnected:
    def test_a_live_connection_is_left_alone(self):
        conn = FakeGateway()
        sc.ensure_connected(conn)
        assert (conn.resets, conn.connects) == (0, 0)

    @pytest.mark.parametrize("raises", [False, True])
    def test_a_dropped_connection_is_restored_on_a_fresh_client(self, raises):
        conn = FakeGateway(alive=False, keep_alive_raises=raises)
        sc.ensure_connected(conn)
        assert (conn.resets, conn.connects) == (1, 1)

    def test_an_ended_session_that_cannot_be_resumed_is_reported(self):
        conn = FakeGateway(alive=False, restores=False)
        with pytest.raises(SessionEnded, match="connect again"):
            sc.ensure_connected(conn)

    def test_a_failed_reconnect_is_not_the_last_one(self):
        # The new client has no session then, and raises when asked for it.
        class Client:
            @property
            def sf(self):
                raise RuntimeError("No session available")

            def enableKeepAlive(self, seconds):  # noqa: N802 - omero.client's name
                pass

        conn = FakeGateway(alive=False, restores=False)
        conn.error = Ice.ConnectTimeoutException()
        for _ in range(2):
            with pytest.raises(ConnectionFailed, match="does not answer") as failed:
                sc.ensure_connected(conn)
            assert not isinstance(failed.value, SessionEnded)  # waiting may help
            assert failed.value.__cause__ is conn.error  # tells what is the matter
            assert conn._sessionUuid == "key"  # to join it once there is an answer
            conn.c = Client()
        conn.restores = True
        sc.ensure_connected(conn)
        assert conn.connects == 3

    def test_a_closed_connection_is_not_logged_back_in(self):
        conn = FakeGateway()
        conn.c = None
        with pytest.raises(ConnectionFailed, match="closed"):
            sc.ensure_connected(conn)
        assert conn.connects == 0

    def test_a_client_without_session_factory_counts_as_dropped(self):
        conn = FakeGateway()
        conn.c.sf = None  # keepAlive() would reconnect without keep-alive pings
        sc.ensure_connected(conn)
        assert (conn.resets, conn.connects) == (1, 1)

    def test_a_new_session_returns_to_the_group_the_old_one_worked_in(self):
        conn = FakeGateway()
        sc.ensure_connected(conn)  # alive: records group 5
        conn.alive, conn.group = False, 3  # session ended; a new one starts in 3
        sc.ensure_connected(conn)
        assert conn.switched_to == 5

    def test_objects_that_are_not_a_gateway_are_left_alone(self):
        sc.ensure_connected(object())

    def test_a_restored_connection_is_reported_once_and_plainly(self, caplog):
        # Shown in a notebook without logging set up: one warning, after the fact,
        # that also explains Ice's own "Proxy keep alive failed" line.
        conn = FakeGateway(alive=False)
        with caplog.at_level(logging.WARNING, logger=LOGGER):
            sc.ensure_connected(conn)
        messages = [
            r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
        ]
        assert len(messages) == 1
        assert "restored" in messages[0]
        assert "Proxy keep alive failed" in messages[0]

    def test_a_live_connection_says_nothing(self, caplog):
        with caplog.at_level(logging.DEBUG, logger=LOGGER):
            sc.ensure_connected(FakeGateway())
        assert caplog.records == []


@pytest.mark.unit
class TestSessionKey:
    def test_a_session_key_joins_and_remembers_nothing(self, manager, monkeypatch):
        joined = []
        monkeypatch.setattr(
            manager, "join_session", lambda *args: joined.append(args) or "conn"
        )
        monkeypatch.setattr(
            manager, "connect", lambda *a, **kw: pytest.fail("logged in with password")
        )

        conn = manager.create_connection_from_config(
            {"host": "omero.example.org", "session_key": " abc-123 ", "port": 4064}
        )

        assert conn == "conn"
        assert joined == [("omero.example.org", "abc-123", 4064, True)]
        assert manager.load_connection_history() == []

    def test_joined_gateways_detach_on_close(self):
        import inspect

        assert (
            inspect.signature(sc.JoinedGateway.close).parameters["hard"].default
            is False
        )


class _TokenConn:
    """A logged-in connection that hands out user sessions."""

    def __init__(self, keys=("key-1",)):
        from unittest.mock import Mock

        self.idle = []
        self._keys = iter(keys)
        context = Mock(userName="alice", groupName="lab")
        self.getEventContext = lambda: context

        def create(ttl, idle, group):
            self.idle.append((ttl, idle, group))
            session = Mock()
            session.getUuid.return_value.getValue.return_value = next(self._keys)
            return session

        self.getSessionService = lambda: Mock(createUserSession=create)


@pytest.mark.unit
class TestSavedLogins:
    """Tokens: saved per server and user, readable by the user only, forgettable."""

    @pytest.fixture(autouse=True)
    def ended(self, monkeypatch, tmp_path):
        from omero_annotate_ai.omero import tokens

        monkeypatch.setenv("OMERO_USER_TOKEN_DIR", str(tmp_path / "no_user_token"))
        ended = []
        monkeypatch.setattr(tokens, "_end_session", ended.append)
        return ended

    def test_password_login_with_remember_saves_a_private_token(
        self, manager, monkeypatch
    ):
        from omero_annotate_ai.omero.tokens import saved_logins, tokens_file

        conn = _TokenConn()
        monkeypatch.setattr(manager, "connect", lambda *a, **kw: conn)
        manager.create_connection_from_config(
            {
                "host": "omero.example.org",
                "username": "alice",
                "password": "s3cret-pw",
                "port": 4064,
                "remember": True,
            }
        )

        [login] = saved_logins()
        assert (login.host, login.port, login.username, login.key) == (
            "omero.example.org",
            None,  # the default port
            "alice",
            "key-1",
        )
        assert manager.saved_login == login
        assert conn.idle == [(0, 7 * 24 * 3600 * 1000, "lab")]  # 7 days idle
        path = tokens_file()
        if os.name == "posix":  # Windows: the profile folder's ACL keeps it private
            assert path.stat().st_mode & 0o777 == 0o600
        assert b"s3cret-pw" not in path.read_bytes()

    @pytest.mark.skipif(os.name != "posix", reason="Windows keeps profiles private")
    def test_nobody_else_can_read_or_prepare_the_file(self, tmp_path, monkeypatch):
        from omero_annotate_ai.omero import tokens

        folder = tmp_path / "shared"
        folder.mkdir(mode=0o777)
        folder.chmod(0o777)
        planted = folder / "tokens.tmp"
        planted.touch()
        planted.chmod(0o666)
        monkeypatch.setattr(tokens, "tokens_file", lambda: folder / "tokens.json")
        tokens.save_login(_TokenConn(), "omero.example.org", None)
        assert (folder / "tokens.json").stat().st_mode & 0o777 == 0o600
        assert folder.stat().st_mode & 0o777 == 0o700

    def test_without_remember_nothing_is_saved(self, manager, monkeypatch):
        from omero_annotate_ai.omero.tokens import saved_logins

        monkeypatch.setattr(manager, "connect", lambda *a, **kw: _TokenConn())
        manager.create_connection_from_config(
            {"host": "h", "username": "alice", "password": "pw"}
        )
        assert saved_logins() == []

    def test_a_failed_token_does_not_fail_the_login(self, manager, monkeypatch):
        from unittest.mock import Mock

        conn = Mock()
        conn.getSessionService.side_effect = RuntimeError("not allowed")
        monkeypatch.setattr(manager, "connect", lambda *a, **kw: conn)
        result = manager.create_connection_from_config(
            {"host": "h", "username": "alice", "password": "pw", "remember": True}
        )
        assert result is conn
        assert manager.saved_login is None

    def test_one_token_per_server_and_user_newest_first(self, manager, ended):
        from omero_annotate_ai.omero.tokens import save_login, saved_logins

        conn = _TokenConn(keys=("a", "b", "c"))
        save_login(conn, "server-one", 4064)
        save_login(conn, "server-two", None)
        save_login(conn, "server-one", 4064)  # a new login to server one

        assert [(x.host, x.key) for x in saved_logins()] == [
            ("server-one", "c"),
            ("server-two", "b"),
        ]
        assert [x.key for x in ended] == ["a"]  # the replaced token was ended

    def test_the_default_port_and_none_are_one_server(self, manager, ended):
        """A login saved with port 4064 replaces one saved without a port."""
        from omero_annotate_ai.omero.tokens import login_for, save_login, saved_logins

        conn = _TokenConn(keys=("a", "b"))
        save_login(conn, "server-one", None)
        save_login(conn, "server-one", 4064)

        assert [x.key for x in saved_logins()] == ["b"]
        assert [x.key for x in ended] == ["a"]
        assert login_for("server-one", "alice", 4064).key == "b"
        assert login_for("server-one", "bob") is None
        assert login_for("server-one", "alice", 6064) is None

    def test_known_servers_join_history_and_saved_logins(self, manager, ended):
        from omero_annotate_ai.omero.tokens import save_login, saved_logins

        manager.save_connection_details("server-one", "alice", "lab", 4064)
        manager.save_connection_details("server-two", "alice")
        login = save_login(_TokenConn(), "server-one", 4064)
        token_only = save_login(_TokenConn(keys=("other",)), "server-three", None)

        servers = manager.known_servers()
        assert [(x.host, x.login) for x in servers] == [
            ("server-two", None),
            ("server-one", login),
            ("server-three", token_only),
        ]
        assert servers[1].label == "alice @ server-one (lab) · saved login"

        manager.forget_server(servers[1])
        assert ended == [login]
        assert saved_logins() == [token_only]
        assert [x.host for x in manager.known_servers()] == [
            "server-two",
            "server-three",
        ]

    def test_latest_save_leads_at_equal_timestamps(self, manager, monkeypatch):
        """A coarse clock (Windows) gives two quick saves the same time."""
        from datetime import UTC, datetime

        from omero_annotate_ai.omero import simple_connection

        class FrozenClock(datetime):
            @classmethod
            def now(cls, tz=None):
                return datetime(2026, 1, 1, tzinfo=UTC)

        monkeypatch.setattr(simple_connection, "datetime", FrozenClock)
        for host in ("server-one", "server-two", "server-one", "server-three"):
            manager.save_connection_details(host, "alice")
        assert [x["host"] for x in manager.load_connection_history()] == [
            "server-three",
            "server-one",
            "server-two",
        ]

    def test_forget_ends_the_session_and_removes_the_token(self, manager, ended):
        from omero_annotate_ai.omero.tokens import (
            forget_login,
            save_login,
            saved_logins,
        )

        login = save_login(_TokenConn(), "server-one", 4064)
        forget_login(login)
        assert ended == [login]
        assert saved_logins() == []

    def test_an_omero_user_token_is_offered_and_left_in_place(
        self, manager, monkeypatch, tmp_path, ended
    ):
        from omero_annotate_ai.omero.tokens import forget_login, saved_logins

        directory = tmp_path / "user_token"
        directory.mkdir()
        (directory / "token").write_text("abc-123@omero.example.org:4064\n")
        monkeypatch.setenv("OMERO_USER_TOKEN_DIR", str(directory))

        [login] = saved_logins()
        assert (login.host, login.port, login.key, login.source) == (
            "omero.example.org",
            None,
            "abc-123",
            "omero-user-token",
        )
        forget_login(login)
        assert ended == [login]
        assert (directory / "token").exists()  # that tool's file, not ours

    def test_connect_saved_joins_the_newest_token_of_a_host(self, manager, monkeypatch):
        from omero_annotate_ai.omero.tokens import save_login

        conn = _TokenConn(keys=("one", "two"))
        save_login(conn, "server-one", 4064)
        save_login(conn, "server-two", None, secure=False)
        joined = []
        monkeypatch.setattr(
            manager, "join_session", lambda *args: joined.append(args) or "conn"
        )

        assert manager.connect_saved(host="server-one") == "conn"
        assert manager.connect_saved() == "conn"  # newest of all
        assert joined == [
            ("server-one", "one", None, True),
            ("server-two", "two", None, False),
        ]

    def test_connect_saved_without_or_with_an_expired_token(self, manager, monkeypatch):
        from omero_annotate_ai.omero.tokens import save_login

        with pytest.raises(ConnectionFailed, match="No saved login for h"):
            manager.connect_saved(host="h")
        save_login(_TokenConn(), "h", 4064)

        def expired(*args):
            raise ConnectionFailed("Could not join the OMERO session")

        monkeypatch.setattr(manager, "join_session", expired)
        with pytest.raises(ConnectionFailed, match="no longer works"):
            manager.connect_saved(host="h")
