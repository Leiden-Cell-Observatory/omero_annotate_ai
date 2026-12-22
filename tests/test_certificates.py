"""Checking the server before the password is sent, against real TLS on this machine."""

import contextlib
import datetime as dt
import ipaddress
import os
import socket
import ssl
import threading
from types import SimpleNamespace

import pytest

pytest.importorskip("omero")
pytest.importorskip("cryptography")

from cryptography import x509  # noqa: E402
from cryptography.hazmat.primitives import hashes, serialization  # noqa: E402
from cryptography.hazmat.primitives.asymmetric import ec  # noqa: E402

from omero_annotate_ai.errors import ConnectionFailed  # noqa: E402
from omero_annotate_ai.omero import certificates  # noqa: E402
from omero_annotate_ai.omero.certificates import CertificateChanged  # noqa: E402
from omero_annotate_ai.omero.simple_connection import (  # noqa: E402
    SimpleOMEROConnection,
)
from omero_annotate_ai.omero.tokens import SavedLogin  # noqa: E402

pytestmark = pytest.mark.unit

PASSWORD = "made-up-pw"
KEY = "11111111-made-up-key"


def certificate(folder, name, authority=None):
    """A certificate for 127.0.0.1 in ``folder``, self-signed or by ``authority``."""
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    issuer, signer = (authority[0].subject, authority[1]) if authority else (None, key)
    now = dt.datetime.now(dt.UTC)
    here = x509.IPAddress(ipaddress.ip_address("127.0.0.1"))
    made = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer or subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - dt.timedelta(days=2))
        .not_valid_after(now + dt.timedelta(days=2))
        .add_extension(x509.SubjectAlternativeName([here]), critical=False)
        .add_extension(x509.BasicConstraints(authority is None, None), critical=True)
        .sign(signer, hashes.SHA256())
    )
    pem = made.public_bytes(serialization.Encoding.PEM)
    secret = key.private_bytes(
        serialization.Encoding.PEM,
        serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption(),
    )
    (folder / f"{name}.pem").write_bytes(pem + secret)
    return made, key


class Server:
    """Speaks enough of OMERO's protocol to be sent a password, and keeps what comes."""

    def __init__(self, folder):
        self.folder, self.received = folder, b""
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.port = self.listener.getsockname()[1]
        threading.Thread(target=self._serve, daemon=True).start()

    def show(self, name):
        self.received = b""
        self.context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        self.context.load_cert_chain(self.folder / f"{name}.pem")

    def _serve(self):
        while True:
            try:
                plain, _ = self.listener.accept()
            except OSError:  # closed: the test is over
                return
            threading.Thread(target=self._answer, args=(plain,), daemon=True).start()

    def _answer(self, plain):
        plain.settimeout(0.5)
        with (
            contextlib.suppress(OSError),
            self.context.wrap_socket(plain, server_side=True) as tls,
        ):
            tls.sendall(b"IceP\x01\x00\x01\x00\x03\x00\x0e\x00\x00\x00")
            while more := tls.recv(4096):
                self.received += more
                if PASSWORD.encode() in more or KEY.encode() in more:
                    break

    def login(self):
        """Log in, which always fails here; returns why."""
        with pytest.raises(ConnectionFailed) as failed:
            SimpleOMEROConnection().connect(
                "127.0.0.1", "anna", PASSWORD, port=self.port, verbose=False
            )
        return failed.value

    @property
    def note(self):
        return certificates.note("127.0.0.1", self.port)


@pytest.fixture
def server(tmp_path):
    server = Server(tmp_path)
    yield server
    server.listener.close()


@pytest.fixture
def required(monkeypatch):
    monkeypatch.setattr(certificates, "_required", False)  # put back afterwards
    certificates.require()


class TestSelfSigned:
    def test_another_certificate_gets_no_password(self, server, required, tmp_path):
        certificate(tmp_path, "omero")
        certificate(tmp_path, "thief")
        server.show("omero")
        assert not isinstance(server.login(), CertificateChanged)
        assert PASSWORD.encode() in server.received  # remembered at the first login
        assert "nobody can check who this server is" in server.note

        server.show("omero")
        server.login()
        assert PASSWORD.encode() in server.received
        assert server.note == ""  # said once

        server.show("thief")
        refused = server.login()
        assert isinstance(refused, CertificateChanged)
        assert PASSWORD.encode() not in server.received
        assert "\n" not in str(refused) and "nothing was sent" in str(refused)

        certificates.trust(refused)
        server.show("thief")
        assert not isinstance(server.login(), CertificateChanged)
        assert PASSWORD.encode() in server.received

    def test_a_saved_login_is_not_shown_either(self, server, required, tmp_path):
        certificate(tmp_path, "omero")
        certificate(tmp_path, "thief")
        server.show("omero")
        server.login()
        server.show("thief")
        saved = SavedLogin("127.0.0.1", server.port, "anna", KEY)
        with pytest.raises(CertificateChanged):  # not "it has expired"
            SimpleOMEROConnection().connect_saved(saved)
        assert KEY.encode() not in server.received

    def test_notebooks_connect_as_before(self, server, tmp_path):
        certificate(tmp_path, "omero")
        certificate(tmp_path, "other")
        for name in ("omero", "other"):
            server.show(name)
            assert not isinstance(server.login(), CertificateChanged)
            assert PASSWORD.encode() in server.received
        assert not certificates.servers_file().exists()


class TestSigned:
    @pytest.fixture
    def authority(self, tmp_path, monkeypatch):
        made = certificate(tmp_path, "authority")
        # What Python takes for the authorities of this computer.
        monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "authority.pem"))
        return made

    def test_needs_no_note_and_may_be_renewed(
        self, server, required, authority, tmp_path
    ):
        for name in ("this-year", "next-year"):
            certificate(tmp_path, name, authority)
            server.show(name)
            assert not isinstance(server.login(), CertificateChanged)
            assert PASSWORD.encode() in server.received
            assert server.note == ""

    def test_a_self_signed_one_cannot_take_its_place(
        self, server, required, authority, tmp_path
    ):
        certificate(tmp_path, "real", authority)
        certificate(tmp_path, "thief")
        server.show("real")
        server.login()
        server.show("thief")
        assert isinstance(server.login(), CertificateChanged)
        assert PASSWORD.encode() not in server.received


class TestWithoutCertificate:
    NONE = SimpleNamespace(getInfo=lambda: SimpleNamespace())

    def test_can_be_used_and_is_said_every_time(self):
        address = certificates.address_of("wss://h/omero-ws", None)
        for _ in range(2):
            certificates._check(address, self.NONE)
            said = certificates.note("wss://h/omero-ws", 4064)
            assert "no certificate" in said and "nobody can check" in said

    def test_not_where_there_was_one(self):
        certificates.trust(CertificateChanged("h:4064", "ab" * 32))
        with pytest.raises(CertificateChanged, match="it shows none"):
            certificates._check("h:4064", self.NONE)


def test_the_file_is_private():
    certificates.trust(CertificateChanged("h:4064", "ab" * 32))
    if os.name == "posix":
        assert certificates.servers_file().stat().st_mode & 0o777 == 0o600
