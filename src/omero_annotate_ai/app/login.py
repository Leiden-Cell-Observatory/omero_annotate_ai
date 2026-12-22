# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""Log in to OMERO: a server used before (with its saved login), or a new one.

The password only travels to the server: it is cleared from the field as soon as
*Log in* is pressed, also when the login fails, and never written anywhere.
*Stay logged in* saves an OMERO session token instead (``omero/tokens.py``).
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
)

from ..omero import certificates
from ..omero.simple_connection import KnownServer, SimpleOMEROConnection, is_url_host
from .window import sentence

if TYPE_CHECKING:
    from .window import MainWindow


def split_host(text: str) -> tuple[str, int | None]:
    """``"omero.example.org:4064"`` -> host and port; URL hosts keep their port."""
    text = text.strip()
    match = re.fullmatch(r"(.+):(\d+)", text)
    if match and not is_url_host(text):
        return match.group(1), int(match.group(2))
    return text, None


def server_label(host: str, port: int | None, username: str) -> str:
    """What the window shows at the top right: ``user @ host``."""
    where = host if port in (None, 4064) else f"{host}:{port}"
    return f"{username} @ {where}" if username else where


class LoginDialog(QDialog):
    connected = Signal()

    def __init__(
        self, window: MainWindow, host: str | None = None, user: str | None = None
    ) -> None:
        super().__init__(window)
        self.window_ = window
        self.setWindowTitle("Log in to OMERO")
        self.setModal(True)
        self.setMinimumWidth(420)

        self.server = QComboBox()
        self.host = QLineEdit()
        self.host.setPlaceholderText("omero.example.org")
        self.user = QLineEdit()
        self.password = QLineEdit()
        self.password.setEchoMode(QLineEdit.EchoMode.Password)
        self.password.returnPressed.connect(self.log_in)
        self.remember = QCheckBox("Stay logged in on this computer")
        self.remember.setToolTip(
            "Saves an OMERO session token, never the password. It ends after a week "
            "without use."
        )
        self.error = QLabel()
        self.error.setProperty("role", "error")
        self.error.setWordWrap(True)
        self.error.hide()

        self.accept_new = QPushButton("Accept the new certificate")
        self.accept_new.clicked.connect(self._accept_certificate)
        self.accept_new.hide()
        self._changed: certificates.CertificateChanged | None = None

        form = QFormLayout()
        form.addRow("Server", self.server)
        form.addRow("Address", self.host)
        form.addRow("User", self.user)
        form.addRow("Password", self.password)
        form.addRow("", self.remember)

        self.cancel = QPushButton("Cancel")
        self.cancel.clicked.connect(self.reject)
        self.button = QPushButton("Log in")
        self.button.setProperty("primary", "true")
        self.button.setDefault(True)
        self.button.clicked.connect(self.log_in)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        buttons.addWidget(self.cancel)
        buttons.addWidget(self.button)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(24, 20, 24, 20)
        layout.setSpacing(12)
        layout.addLayout(form)
        layout.addWidget(self.error)
        layout.addWidget(self.accept_new)
        layout.addLayout(buttons)

        self._fill_servers(host, user)
        self.server.currentIndexChanged.connect(self._server_chosen)

    def _fill_servers(self, host: str | None, user: str | None) -> None:
        self.server.addItem("New server", None)
        servers = SimpleOMEROConnection().known_servers()
        for known in servers:
            self.server.addItem(known.label, known)
        chosen = 1 if servers else 0
        if host is not None:
            wanted = split_host(host)[0]
            chosen = next(
                (
                    i + 1
                    for i, s in enumerate(servers)
                    if s.host == wanted and user in (None, s.username)
                ),
                0,
            )
            if chosen == 0:
                self.host.setText(host)
                self.user.setText(user or "")
        self.server.setCurrentIndex(chosen)
        self._server_chosen()

    def _server_chosen(self) -> None:
        known: KnownServer | None = self.server.currentData()
        self.password.clear()
        self.password.setPlaceholderText(
            "not needed: saved login" if known and known.login else ""
        )
        if known is not None:
            self.host.setText(
                known.host
                if known.port in (None, 4064)
                else f"{known.host}:{known.port}"
            )
            self.user.setText(known.username)
        (self.password if known is not None else self.host).setFocus()

    def log_in(self) -> None:
        host, port = split_host(self.host.text())
        user, password = self.user.text().strip(), self.password.text()
        self.password.clear()  # never kept, also not after a failed login
        known: KnownServer | None = self.server.currentData()
        use_saved = (
            not password
            and known is not None
            and known.login is not None
            and known.host == host
        )
        if not use_saved and not (host and user and password):
            self._show_error("Fill in the address, your user name and your password.")
            return
        remember = self.remember.isChecked()

        def connect() -> tuple[Any, str]:
            omero = SimpleOMEROConnection()
            if use_saved and known is not None:
                return omero.connect_saved(known.login), known.username
            conn = omero.create_connection_from_config(
                {
                    "host": host,
                    "port": port,
                    "username": user,
                    "password": password,
                    "remember": remember,
                }
            )
            return conn, user

        def done(result: tuple[Any, str]) -> None:
            conn, username = result
            self.window_.set_connection(conn, server_label(host, port, username))
            self.window_.say(certificates.note(host, port))
            self.connected.emit()
            self.accept()

        def failed(exc: BaseException) -> None:
            self.button.setEnabled(True)
            self._show_error(sentence(exc, "log in")[0])
            if isinstance(exc, certificates.CertificateChanged):
                self._changed = exc
                self.accept_new.show()
            self.password.setFocus()

        self.button.setEnabled(False)
        self.error.hide()
        self.accept_new.hide()
        self.window_.io.run(connect, done, failed)

    def _accept_certificate(self) -> None:
        if self._changed is not None:
            certificates.trust(self._changed)
        self.accept_new.hide()
        self._show_error("The new certificate is accepted. Log in again.")

    def _show_error(self, text: str) -> None:
        self.error.setText(text)
        self.error.show()
