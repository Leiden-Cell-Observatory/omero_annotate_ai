"""The app window, its look, the sets page and the login dialog (no OpenGL needed)."""

import logging
import subprocess
import sys
import threading
from unittest.mock import Mock

import pytest

pytest.importorskip("qtpy")

from qtpy.QtWidgets import QWidget  # noqa: E402

from omero_annotate_ai.app import sets_page, theme  # noqa: E402
from omero_annotate_ai.app.login import LoginDialog, split_host  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.sets_page import SetEntry, SetRow  # noqa: E402
from omero_annotate_ai.app.window import MainWindow, sentence  # noqa: E402
from omero_annotate_ai.errors import ConnectionFailed  # noqa: E402
from omero_annotate_ai.omero import certificates  # noqa: E402
from omero_annotate_ai.omero.simple_connection import (  # noqa: E402
    SimpleOMEROConnection,
)
from tests.fakes import annotate, create_set, omero_set  # noqa: E402

pytestmark = pytest.mark.napari

PASSWORD = "pa55-only-in-memory"


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow(home=tmp_path / "home", models=ModelWorkers(prefix=lambda _: None))
    qtbot.addWidget(win)
    yield win
    win.close()


def local_set(tmp_path, done: int, name: str = "organoids"):
    config, source, omero = omero_set(tmp_path, n_images=3)
    config.name = name
    config.storage = "local"
    ts = create_set(config, source, omero, tmp_path / "home")
    annotate(ts, limit=done)
    return ts


def rows(page) -> list[SetRow]:
    found = []
    for i in range(page.list.count()):
        widget = page.list.itemWidget(page.list.item(i))
        assert isinstance(widget, SetRow)
        found.append(widget)
    return found


class TestSetsPage:
    def test_local_sets_are_listed_with_progress_in_words(
        self, qtbot, window, tmp_path
    ):
        local_set(tmp_path, done=2)
        window.go_home()
        page = window.page
        qtbot.waitUntil(lambda: page.list.count() == 1, timeout=5000)
        (row,) = rows(page)
        assert row.name.text() == "organoids"
        assert row.progress.text() == "2 of 3 images"
        assert row.place.text() == "on this computer"
        assert "Log in" in page.status.text()  # no server needed for these

    def test_rows_are_not_clipped(self, qtbot, qapp, window, tmp_path):
        local_set(tmp_path, done=2)
        theme.apply(qapp, "dark")  # the style sheet's padding is what clipped them
        window.go_home()
        window.show()
        page = window.page
        qtbot.waitUntil(lambda: page.list.count() == 1, timeout=5000)
        (row,) = rows(page)
        for label in (row.name, row.progress):
            qtbot.waitUntil(lambda w=label: w.width() > 0, timeout=5000)
            assert label.height() >= label.fontMetrics().height()
            assert row.rect().contains(label.geometry())

    def test_last_used_set_comes_first(self, qtbot, window, tmp_path):
        import os
        import time

        old = local_set(tmp_path, done=0, name="older")
        local_set(tmp_path, done=1, name="newer")
        table = old.bundle_dir / "tracking_table.csv"
        os.utime(table, (time.time() + 60, time.time() + 60))
        window.go_home()
        page = window.page
        qtbot.waitUntil(lambda: page.list.count() == 2, timeout=5000)
        assert [r.name.text() for r in rows(page)] == ["older", "newer"]

    def test_a_failing_omero_listing_still_shows_local_sets(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        local_set(tmp_path, done=1)

        def broken(conn, known):
            raise ConnectionFailed("Connection lost")

        monkeypatch.setattr(sets_page, "omero_sets", broken)
        window.conn = Mock(host="omero.example.org")
        window.go_home()
        page = window.page
        qtbot.waitUntil(
            lambda: "could not be listed" in page.status.text(), timeout=5000
        )
        assert [r.progress.text() for r in rows(page)] == ["1 of 3 images"]
        assert window.message.text.text() == "Connection lost"

    def test_omero_sets_follow_and_fill_in_their_progress(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        local_set(tmp_path, done=0)
        monkeypatch.setattr(
            sets_page,
            "omero_sets",
            lambda conn, known: [SetEntry(42, "shared", "OMERO omero.example.org")],
        )
        summary = Mock(progress={"training": (14, 50), "validation": (0, 10)})
        real = sets_page.summarize
        monkeypatch.setattr(
            sets_page,
            "summarize",
            lambda ref, conn=None: summary if ref == 42 else real(ref, conn),
        )
        window.conn = Mock(host="omero.example.org")
        window.go_home()
        page = window.page
        qtbot.waitUntil(lambda: page.list.count() == 2, timeout=5000)
        qtbot.waitUntil(lambda: rows(page)[1].progress.text() != "", timeout=5000)
        assert [r.name.text() for r in rows(page)] == ["organoids", "shared"]
        assert rows(page)[1].progress.text() == "14 of 60 images"

    @pytest.mark.parametrize("fails", [False, True])
    def test_a_listing_that_ends_after_leaving_is_ignored(
        self, qtbot, window, monkeypatch, fails
    ):
        asked, answer = threading.Event(), threading.Event()

        def slow(conn, known):
            asked.set()
            answer.wait(5)
            if fails:
                raise ConnectionFailed("Connection lost")
            return [SetEntry(42, "shared", "OMERO omero.example.org")]

        monkeypatch.setattr(sets_page, "omero_sets", slow)
        window.conn = Mock(host="omero.example.org")
        window.go_home()
        qtbot.waitUntil(asked.is_set, timeout=5000)
        window.show_page(QWidget())
        qtbot.wait(20)  # the page is deleted
        with qtbot.capture_exceptions() as errors:
            answer.set()
            window.io.run(lambda: None, lambda _: None, print).result(5)
            qtbot.wait(20)
        assert errors == []

    def test_no_sets_says_what_to_do(self, qtbot, window):
        window.go_home()
        page = window.page
        qtbot.waitUntil(
            lambda: page.status.text().startswith("No training"), timeout=5000
        )
        assert "New set" in page.status.text() or "new one" in page.status.text()


class TestLogin:
    def test_a_wrong_password_gives_one_sentence_and_keeps_the_user_name(
        self, qtbot, window, monkeypatch
    ):
        def refuse(self, *args, **kwargs):
            raise ConnectionFailed(
                "Could not log in to OMERO: check the server, username and password"
            )

        monkeypatch.setattr(SimpleOMEROConnection, "connect", refuse)
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        dialog.server.setCurrentIndex(0)
        dialog.host.setText("omero.example.org")
        dialog.user.setText("maria")
        dialog.password.setText(PASSWORD)
        dialog.button.click()
        assert dialog.password.text() == ""  # cleared at once, before the answer
        qtbot.waitUntil(lambda: not dialog.error.isHidden(), timeout=5000)
        text = dialog.error.text()
        assert "\n" not in text and text.count(".") <= 1
        assert "username and password" in text
        assert dialog.user.text() == "maria"
        assert dialog.button.isEnabled()
        assert window.conn is None

    def test_staying_logged_in_is_a_choice(self, qtbot, window):
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        assert not dialog.remember.isChecked()

    def test_another_certificate_is_only_accepted_on_purpose(
        self, qtbot, window, monkeypatch
    ):
        changed = certificates.CertificateChanged("omero.example.org:4064", "ab" * 32)

        def refuse(*a, **k):
            raise changed

        monkeypatch.setattr(SimpleOMEROConnection, "connect", refuse)
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        dialog.show()
        assert not dialog.accept_new.isVisible()
        dialog.host.setText("omero.example.org")
        dialog.user.setText("maria")
        dialog.password.setText(PASSWORD)
        dialog.button.click()
        qtbot.waitUntil(dialog.accept_new.isVisible, timeout=5000)
        assert "nothing was sent" in dialog.error.text()
        assert not certificates.servers_file().exists()
        dialog.accept_new.click()
        assert "ab" * 32 in certificates.servers_file().read_text()
        assert not dialog.accept_new.isVisible()

    def test_a_server_nobody_vouches_for_is_said(self, qtbot, window, monkeypatch):
        monkeypatch.setattr(SimpleOMEROConnection, "connect", lambda *a, **k: Mock())
        monkeypatch.setattr(certificates, "note", lambda host, port: f"Note on {host}")
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        dialog.host.setText("omero.example.org")
        dialog.user.setText("maria")
        dialog.password.setText(PASSWORD)
        dialog.button.click()
        qtbot.waitUntil(lambda: window.conn is not None, timeout=5000)
        assert window.message.text.text() == "Note on omero.example.org"

    def test_the_password_is_in_no_file(self, qtbot, window, tmp_path, monkeypatch):
        conn = Mock(host="omero.example.org", port=4064)
        monkeypatch.setattr(SimpleOMEROConnection, "connect", lambda *a, **k: conn)
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        connected = []
        dialog.connected.connect(lambda: connected.append(True))
        dialog.server.setCurrentIndex(0)
        dialog.host.setText("omero.example.org:4064")
        dialog.user.setText("maria")
        dialog.password.setText(PASSWORD)
        dialog.remember.setChecked(True)
        dialog.button.click()
        qtbot.waitUntil(lambda: connected == [True], timeout=5000)
        assert window.conn is conn
        assert window.server == "maria @ omero.example.org"
        window.close()  # writes what it writes when closing
        files = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert files  # the connection history at least
        for path in files:
            assert PASSWORD.encode() not in path.read_bytes(), path

    def test_missing_fields_are_named(self, qtbot, window):
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        dialog.server.setCurrentIndex(0)
        dialog.host.setText("omero.example.org")
        dialog.button.click()
        assert "user name" in dialog.error.text()

    def test_split_host(self):
        assert split_host("omero.example.org:6064") == ("omero.example.org", 6064)
        assert split_host(" omero.example.org ") == ("omero.example.org", None)
        url = "wss://idr.openmicroscopy.org/omero-ws"
        assert split_host(url) == (url, None)


class TestTheme:
    def test_dark_by_default_and_the_choice_survives_a_restart(self, qapp):
        assert theme.chosen() == "dark"
        theme.apply(qapp, "light")
        assert theme.chosen() == "light"  # read back from <home>/app.ini
        assert theme.apply(qapp) == "light"
        theme.apply(qapp, "dark")

    def test_the_window_toggles_the_theme(self, qapp, window):
        theme.apply(qapp, "dark")
        window.go_home()
        window.toggle_theme()
        assert theme.chosen() == "light"
        assert window.page.theme.text() == "Dark"
        window.toggle_theme()


class TestMessages:
    def test_unknown_errors_name_what_failed_and_offer_details(self):
        text, details = sentence(KeyError("x"), "open the set")
        assert text.startswith("Could not open the set.")
        assert "KeyError" in details

    def test_message_line_copies_details(self, qtbot, window, qapp):
        window.say("Something went wrong.", "Traceback ...")
        assert window.message.copy.isVisibleTo(window)
        window.message.copy.click()
        assert qapp.clipboard().text() == "Traceback ..."
        window.say("")
        assert not window.message.isVisibleTo(window)


class TestNoModelsInTheApp:
    def test_the_window_loads_no_model_library(self):
        code = (
            "import sys\n"
            "import omero_annotate_ai.app.window, omero_annotate_ai.app.sets_page\n"
            "import omero_annotate_ai.app.login, omero_annotate_ai.app.models\n"
            "heavy = {'torch', 'micro_sam', 'cellpose', 'stardist', 'tensorflow'}\n"
            "print(sorted(heavy & set(sys.modules)))\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"


def test_the_app_checks_servers_and_logs_no_session_key(qapp, monkeypatch):
    from omero_annotate_ai.app import __main__, window

    gateway = logging.getLogger("omero.gateway")
    monkeypatch.setattr(gateway, "level", logging.NOTSET)  # put back afterwards
    monkeypatch.setattr(certificates, "_required", False)
    monkeypatch.setattr(window, "MainWindow", Mock())
    monkeypatch.setattr(type(qapp), "exec", lambda *a: 0)
    assert __main__.main([]) == 0
    assert not gateway.isEnabledFor(logging.INFO)  # it logs the key at INFO
    assert certificates._required
