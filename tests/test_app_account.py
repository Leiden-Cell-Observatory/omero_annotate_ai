"""The account menu: switching logins and OMERO groups (no OpenGL, no server)."""

from unittest.mock import Mock

import pytest

pytest.importorskip("qtpy")

from omero_annotate_ai.app import account, sets_page  # noqa: E402
from omero_annotate_ai.app.account import read_account, switch_group  # noqa: E402
from omero_annotate_ai.app.login import LoginDialog  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.errors import ConnectionFailed  # noqa: E402
from omero_annotate_ai.omero.simple_connection import (  # noqa: E402
    KnownServer,
    SimpleOMEROConnection,
)
from omero_annotate_ai.omero.tokens import SavedLogin  # noqa: E402

pytestmark = pytest.mark.napari

HOST = "omero.example.org"


def omero_group(number, name, read=True, write=False):
    group = Mock()
    group.getId.return_value, group.getName.return_value = number, name
    permissions = group.getDetails.return_value.getPermissions.return_value
    permissions.isGroupRead.return_value = read
    permissions.isGroupWrite.return_value = write
    return group


def connection(user="maria"):
    """A connection of ``user``, member of a read-write and a private group."""
    lab = omero_group(3, "lab", write=True)
    private = omero_group(4, "private", read=False)
    conn = Mock(host=HOST, port=4064)
    conn.current = lab
    conn.getUser.return_value.getName.return_value = user
    conn.getUser.return_value.getFullName.return_value = user.title()
    conn.isAdmin.return_value = False
    conn.getGroupsMemberOf.return_value = [lab, private]
    conn.getGroupFromContext.side_effect = lambda: conn.current

    def choose(group_id):
        if group_id not in (3, 4):
            return False
        conn.current = {3: lab, 4: private}[group_id]
        return True

    conn.setGroupForSession.side_effect = choose
    return conn


def known(user, saved=True):
    login = SavedLogin(HOST, None, user, f"key-{user}") if saved else None
    return KnownServer(HOST, None, user, None, login)


def texts(menu) -> list[str]:
    return [a.text() for a in menu.actions() if not a.isSeparator()]


def entry(menu, text):
    (found,) = [a for a in menu.actions() if a.text() == text]
    return found


@pytest.fixture
def window(qtbot, tmp_path, monkeypatch):
    monkeypatch.setattr("omero_annotate_ai.app.sets_page.omero_sets", lambda *a: [])
    win = MainWindow(home=tmp_path / "home", models=ModelWorkers(prefix=lambda _: None))
    qtbot.addWidget(win)
    win.go_home()
    yield win
    win.close()


@pytest.fixture
def maria(qtbot, window):
    """Maria is logged in, and the menu knows her groups."""
    window.set_connection(connection("maria"), f"maria @ {HOST}")
    button = window.page.account
    qtbot.waitUntil(lambda: button.account is not None, timeout=5000)
    return button


class TestWhoIsLoggedIn:
    def test_the_button_names_user_server_and_group(self, maria):
        assert maria.text() == f"maria @ {HOST}, lab"

    def test_groups_say_what_members_can_do(self, maria):
        assert [g.sharing for g in maria.account.groups] == ["write", "private"]
        menu = entry(maria.build_menu([]), "Group: lab").menu()
        assert texts(menu) == [
            "lab: members outline together",
            "private: only you see your sets",
        ]
        assert [a.isChecked() for a in menu.actions()] == [True, False]

    def test_logged_out_without_known_logins_opens_the_login(self, window, monkeypatch):
        asked = []
        monkeypatch.setattr(window, "log_in", lambda *a, **k: asked.append(k))
        assert window.page.account.text() == "Log in"
        window.page.account.click()
        assert asked == [{}]

    def test_an_administrator_outside_the_listed_groups(self):
        conn = connection("root")
        conn.current = omero_group(0, "system")
        assert read_account(conn).group.name == "system"


class TestSwitchGroup:
    def test_refreshes_the_list_and_the_button(self, qtbot, window, maria):
        listed = []
        window.page.refresh = lambda: listed.append(window.conn.current.getName())
        groups = entry(maria.build_menu([]), "Group: lab").menu()
        entry(groups, "private: only you see your sets").trigger()
        qtbot.waitUntil(lambda: maria.text().endswith(", private"), timeout=5000)
        assert listed == ["private"]
        # ezomero leaves the old group on the connection; the lists follow this one
        window.conn.SERVICE_OPTS.setOmeroGroup.assert_called_with("4")

    def test_a_group_the_user_is_not_in(self):
        with pytest.raises(ValueError, match="not a member"):
            switch_group(connection(), 99)

    def test_a_set_is_opened_in_its_own_group(self, monkeypatch):
        conn = connection()
        monkeypatch.setattr(account, "find_container", lambda *a: 4)
        account.enter_group_of(conn, 42)
        assert conn.current.getName() == "private"

    def test_a_lost_connection_is_restored_first(self, monkeypatch):
        conn, calls = connection(), []
        monkeypatch.setattr(account, "ensure_connected", lambda c: calls.append(c))
        monkeypatch.setattr(sets_page, "ensure_connected", lambda c: calls.append(c))
        monkeypatch.setattr(sets_page, "find_tables", lambda *a: [])
        monkeypatch.setattr(account, "find_container", lambda *a: calls and 4)
        account.enter_group_of(conn, 42)
        assert calls[0] is conn and conn.current.getName() == "private"
        calls.clear()
        account.switch_group(conn, 3)
        assert calls == [conn]
        assert sets_page.omero_sets(conn, []) == [] and calls == [conn, conn]


class TestSwitchLogin:
    def test_a_saved_login_needs_no_password(self, qtbot, window, maria, monkeypatch):
        ben, used = connection("ben"), []

        def connect_saved(self, login=None, host=None):
            used.append(login.key)
            return ben

        monkeypatch.setattr(SimpleOMEROConnection, "connect_saved", connect_saved)
        before = window.conn
        menu = maria.build_menu([known("maria"), known("ben")])
        assert "Switch to maria" not in " ".join(texts(menu))
        entry(menu, f"Switch to ben @ {HOST}").trigger()
        qtbot.waitUntil(lambda: window.conn is ben, timeout=5000)
        assert window.server == f"ben @ {HOST}"
        assert used == ["key-ben"]
        qtbot.waitUntil(lambda: before.close.called, timeout=5000)

    def test_an_ended_login_asks_for_the_password(
        self, qtbot, window, maria, monkeypatch
    ):
        def ended(self, login=None, host=None):
            raise ConnectionFailed("The saved login for ben no longer works")

        monkeypatch.setattr(SimpleOMEROConnection, "connect_saved", ended)
        asked = []
        monkeypatch.setattr(window, "log_in", lambda *a, **k: asked.append(k))
        before = window.conn
        maria.switch_to(known("ben"))
        qtbot.waitUntil(lambda: bool(asked), timeout=5000)
        assert asked == [{"host": HOST, "user": "ben"}]
        assert "no longer works" in window.message.text.text()
        assert window.conn is before  # still logged in as before

    def test_somebody_else_gets_an_empty_form_for_this_server(
        self, qtbot, window, monkeypatch
    ):
        monkeypatch.setattr(
            SimpleOMEROConnection,
            "known_servers",
            lambda self: [known("maria"), known("ben", saved=False)],
        )
        someone = LoginDialog(window, HOST, "")
        ben = LoginDialog(window, HOST, "ben")
        for dialog in (someone, ben):
            qtbot.addWidget(dialog)
        assert (someone.host.text(), someone.user.text()) == (HOST, "")
        assert someone.server.currentData() is None  # not maria's saved login
        assert ben.user.text() == "ben"


class TestLogOut:
    @pytest.fixture
    def saved(self, monkeypatch):
        """Maria's saved login; returns the ones whose session was ended."""
        servers, ended = [known("maria"), known("ben")], []
        monkeypatch.setattr(SimpleOMEROConnection, "known_servers", lambda _: servers)

        def forget(login):
            servers[0] = known("maria", saved=False)
            ended.append(login.username)
            return True

        monkeypatch.setattr(account, "forget_login", forget)
        return ended

    def test_leaves_no_login_with_one_click(self, qtbot, window, maria, saved):
        servers = SimpleOMEROConnection().known_servers
        entry(maria.build_menu(servers()), "Log out").trigger()
        assert window.conn is None
        qtbot.waitUntil(lambda: saved == ["maria"], timeout=5000)
        menu = texts(window.page.account.build_menu(servers()))
        assert f"Log in as maria @ {HOST}, with password" in menu
        assert f"Log in as ben @ {HOST}" in menu  # not logged out

    def test_a_token_of_another_tool_is_left_alone(
        self, qtbot, window, maria, saved, monkeypatch
    ):
        theirs = SavedLogin(HOST, None, "maria", "key", source="omero-user-token")
        server = KnownServer(HOST, None, "maria", None, theirs)
        monkeypatch.setattr(SimpleOMEROConnection, "known_servers", lambda _: [server])
        maria.log_out()
        qtbot.wait(100)
        assert saved == []


class TestForget:
    def test_ends_the_session_and_says_so(self, qtbot, window, maria, monkeypatch):
        forgotten = []

        def forget(self, server):
            forgotten.append(server.username)
            return True

        monkeypatch.setattr(SimpleOMEROConnection, "forget_server", forget)
        menu = entry(maria.build_menu([known("ben")]), "Forget a login").menu()
        entry(menu, f"ben @ {HOST}").trigger()
        qtbot.waitUntil(lambda: bool(window.message.text.text()), timeout=5000)
        assert forgotten == ["ben"]
        assert "session on the server is ended" in window.message.text.text()
        assert window.conn is not None  # maria stays logged in

    def test_an_unreachable_server_is_not_called_ended(
        self, qtbot, window, maria, monkeypatch
    ):
        monkeypatch.setattr(SimpleOMEROConnection, "forget_server", lambda *a: False)
        maria.forget(known("ben"))
        qtbot.waitUntil(lambda: bool(window.message.text.text()), timeout=5000)
        assert "did not answer" in window.message.text.text()

    def test_forgetting_ones_own_login_logs_out_first(
        self, qtbot, window, maria, monkeypatch
    ):
        order, conn = [], window.conn
        conn.close.side_effect = lambda: order.append("closed")
        monkeypatch.setattr(
            SimpleOMEROConnection,
            "forget_server",
            lambda self, server: order.append("forgotten") or True,
        )
        menu = maria.build_menu([known("maria")])
        entry(menu, "Log out and forget this login").trigger()
        assert window.conn is None
        qtbot.waitUntil(lambda: order == ["closed", "forgotten"], timeout=5000)
        assert window.page.account.text() == "Log in"

    def test_a_token_of_another_tool_is_left_alone(self, maria):
        theirs = SavedLogin(HOST, None, "", "key", source="omero-user-token")
        menu = maria.build_menu([KnownServer(HOST, None, "", None, theirs)])
        assert "Forget a login" not in texts(menu)
