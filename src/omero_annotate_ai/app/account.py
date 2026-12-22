# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""The account menu: who is logged in, switching logins and OMERO groups.

OMERO owns the accounts and what they may do; the app only shows it and changes
which login and group it works with. *Log out* also ends the saved login's session on
the server, so nobody at this computer can use it with one click, and a copy of its
token is worth nothing; *forget* takes the server off the list as well.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QPoint, QSize, Qt
from qtpy.QtWidgets import (
    QMenu,
    QPushButton,
    QSizePolicy,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
)

from ..omero.omero_utils import (
    Sharing,
    browsable_groups,
    find_container,
    group_sharing,
)
from ..omero.simple_connection import (
    KnownServer,
    SimpleOMEROConnection,
    ensure_connected,
)
from ..omero.tokens import forget_login
from ..trainingset import on_server, read_set_config
from .labels import on_button, tip
from .login import server_label
from .models_dialog import show_models

if TYPE_CHECKING:
    from .panel import Panel

GROUP_WORDS: dict[Sharing, str] = {
    "write": "members label together",
    "look": "members see each other's sets, only the owner labels",
    "private": "only you see your sets",
}


@dataclass(frozen=True, slots=True)
class Group:
    id: int
    name: str
    sharing: Sharing


@dataclass(frozen=True, slots=True)
class Account:
    """The logged-in user and the groups they can work in."""

    user: str
    full_name: str
    group: Group
    groups: tuple[Group, ...]


def read_account(conn: Any) -> Account:
    """Ask OMERO who is logged in and in which group (IO worker)."""

    def group_of(wrapper: Any) -> Group:
        return Group(
            int(wrapper.getId()), str(wrapper.getName()), group_sharing(wrapper)
        )

    user = conn.getUser()
    return Account(
        user=str(user.getName()),
        full_name=str(user.getFullName() or ""),
        group=group_of(conn.getGroupFromContext()),
        groups=tuple(group_of(g) for g in browsable_groups(conn)),
    )


def switch_group(conn: Any, group_id: int) -> None:
    """Work in another OMERO group from now on (IO worker).

    Raises:
        ValueError: OMERO does not let this user work in that group.
    """
    ensure_connected(conn)
    if conn.setGroupForSession(group_id) is False:  # None: already in it
        raise ValueError("You are not a member of that group.")
    # ezomero pins the group of the last object it read on the connection; left
    # there, the lists would keep showing the old group.
    conn.SERVICE_OPTS.setOmeroGroup(str(group_id))


def enter_group_of(conn: Any, ref: int | Path) -> None:
    """Switch to the group a set is in, so it opens whatever group is chosen."""
    if isinstance(ref, int):
        table_id = ref
        ensure_connected(conn)  # the page may have been open for hours
    else:
        config = read_set_config(ref)
        table_id = config.identity.table_id
        if table_id is None or conn is None:
            return
        ensure_connected(conn)
        if on_server(config, conn) is False:
            return
    group = find_container(conn, "FileAnnotation", table_id)
    if group is not None:
        switch_group(conn, group)


class AccountButton(QPushButton):
    """Shows ``user @ server, group``; opens the menu, or the login when there is
    nobody to choose from."""

    def __init__(self, panel: Panel) -> None:
        super().__init__()
        self.panel = panel
        self.account: Account | None = None
        self.setProperty("role", "link")
        self.setAccessibleName("Account")
        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        self.clicked.connect(self._open)
        self.refresh()

    def minimumSizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        """A long server name is cut where the panel ends; the tooltip has all of it."""
        return QSize(48, super().minimumSizeHint().height())

    def paintEvent(self, _: Any) -> None:  # noqa: N802
        option = QStyleOptionButton()
        self.initStyleOption(option)
        mode = Qt.TextElideMode.ElideRight
        option.text = self.fontMetrics().elidedText(self.text(), mode, self.width() - 8)
        QStylePainter(self).drawControl(QStyle.ControlElement.CE_PushButton, option)

    # --- what it shows --------------------------------------------------------------

    def refresh(self) -> None:
        """Show the connection the window has now, and ask OMERO for its groups."""
        self.account = None
        conn = self.panel.conn
        self._show()
        if conn is None:
            return

        def read(account: Account) -> None:
            if self.panel.conn is conn:
                self.account = account
                self._show()

        # Without its answer the menu still switches logins: nothing to report.
        self.panel.io.run(lambda: read_account(conn), read, lambda _: None)

    def _show(self) -> None:
        text = self.panel.server if self.panel.conn is not None else "Log in"
        if self.account is not None:
            text += f", {self.account.group.name}"
        self.setText(on_button(text))
        self.setToolTip(tip(text) if self.panel.conn is not None else "")

    # --- the menu -------------------------------------------------------------------

    def _open(self) -> None:
        known = SimpleOMEROConnection().known_servers()
        if self.panel.conn is None and not known:
            self.panel.log_in()
            return
        menu = self.build_menu(known)
        menu.aboutToHide.connect(menu.deleteLater)
        corner = self.mapToGlobal(QPoint(self.width(), self.height()))
        menu.popup(corner - QPoint(menu.sizeHint().width(), 0))

    def build_menu(self, known: list[KnownServer]) -> QMenu:
        panel, account = self.panel, self.account
        menu = QMenu(self)
        connected = panel.conn is not None
        current = next((k for k in known if connected and self._is_current(k)), None)
        if connected:
            name = account.full_name if account is not None else ""
            menu.addAction(on_button(name or panel.server)).setEnabled(False)
            self._add_groups(menu)
            menu.addSeparator()
        others = [k for k in known if k is not current]
        for server in others:
            label = server_label(server.host, server.port, server.username or "token")
            text = f"Switch to {label}" if connected else f"Log in as {label}"
            if server.login is None:
                text += ", with password"
            menu.addAction(text).triggered.connect(
                lambda _=False, s=server: self.switch_to(s)
            )
        menu.addAction("Log in as someone else").triggered.connect(
            lambda: panel.log_in(host=self._address(known), user="")
        )
        # A token of omero-user-token stays in that tool's own file.
        ours = [
            k for k in others if k.login is None or k.login.source != "omero-user-token"
        ]
        if ours:
            forget = menu.addMenu("Forget a login")
            for server in ours:
                forget.addAction(
                    server_label(server.host, server.port, server.username or "token")
                ).triggered.connect(lambda _=False, s=server: self.forget(s))
        if connected:
            menu.addSeparator()
            menu.addAction("Models on this computer").triggered.connect(
                lambda: show_models(panel)
            )
            menu.addAction("Log out").triggered.connect(self.log_out)
            if current is not None and current.login is not None:
                menu.addAction("Log out and forget this login").triggered.connect(
                    lambda: self.forget(current)
                )
        return menu

    def _add_groups(self, menu: QMenu) -> None:
        account = self.account
        if account is None:
            menu.addAction("Asking OMERO for your groups").setEnabled(False)
            return
        groups = menu.addMenu(on_button(f"Group: {account.group.name}"))
        for group in account.groups or (account.group,):
            action = groups.addAction(
                on_button(f"{group.name}: {GROUP_WORDS[group.sharing]}")
            )
            action.setCheckable(True)
            action.setChecked(group.id == account.group.id)
            action.triggered.connect(lambda _=False, g=group: self.choose_group(g))

    def _address(self, known: list[KnownServer]) -> str | None:
        """The server somebody else logs in to: the one in use, else the last one."""
        if self.panel.conn is not None:
            return self.panel.server.rpartition(" @ ")[2]
        return server_label(known[0].host, known[0].port, "") if known else None

    def _is_current(self, server: KnownServer) -> bool:
        return self.panel.server == server_label(
            server.host, server.port, server.username
        )

    # --- what it does -----------------------------------------------------------------

    def choose_group(self, group: Group) -> None:
        panel, conn = self.panel, self.panel.conn
        panel.run_io(
            lambda: switch_group(conn, group.id),
            lambda _: panel.account_changed(),
            f"switch to the group {group.name}",
        )

    def switch_to(self, server: KnownServer) -> None:
        """Log in as somebody known; asks for the password if no login is saved, or
        if the saved one has ended."""
        panel, login = self.panel, server.login
        host = server_label(server.host, server.port, "")
        if login is None:
            panel.log_in(host=host, user=server.username)
            return

        def connect() -> tuple[Any, str]:
            conn = SimpleOMEROConnection().connect_saved(login)
            return conn, str(conn.getUser().getName())

        def done(result: tuple[Any, str]) -> None:
            conn, user = result
            panel.say("")
            panel.set_connection(conn, server_label(server.host, server.port, user))

        panel.run_io(
            connect,
            done,
            "switch to the saved login",
            lambda _: panel.log_in(host=host, user=server.username),
        )

    def log_out(self) -> None:
        panel, known = self.panel, SimpleOMEROConnection().known_servers()
        login = next((k.login for k in known if self._is_current(k)), None)
        panel.set_connection(None, "")
        if login is None or login.source == "omero-user-token":
            return

        def done(ended: bool) -> None:
            if not ended:
                panel.say(
                    "Logged out here, but the server did not confirm it. Your saved "
                    "login is removed; its session ends after a week without use."
                )

        panel.run_io(lambda: forget_login(login), done, "end the saved login")

    def forget(self, server: KnownServer) -> None:
        """Remove a saved login here and end its session on the server."""
        panel = self.panel
        label = server_label(server.host, server.port, server.username or "token")
        if panel.conn is not None and self._is_current(server):
            panel.set_connection(None, "")

        def done(ended: bool) -> None:
            text = f"{label} is no longer saved on this computer."
            if ended:
                text += " Its session on the server is ended too."
            elif server.login is not None:
                text += (
                    " Its session had ended already, or the server did not answer; "
                    "it then ends after a week without use."
                )
            panel.say(text)

        panel.run_io(
            lambda: SimpleOMEROConnection().forget_server(server),
            done,
            "forget the login",
        )
