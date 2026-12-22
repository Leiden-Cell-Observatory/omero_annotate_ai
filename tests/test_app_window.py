"""The app window, its look, the sets page and the login dialog (no OpenGL needed)."""

import logging
import re
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("qtpy")

import Ice  # noqa: E402
from qtpy.compat import isalive  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtGui import QPixmap  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import QLabel, QPushButton, QWidget  # noqa: E402

from omero_annotate_ai.app import account, sets_page, theme  # noqa: E402
from omero_annotate_ai.app import window as window_module  # noqa: E402
from omero_annotate_ai.app.login import LoginDialog, split_host  # noqa: E402
from omero_annotate_ai.app.overview import OverviewPage  # noqa: E402
from omero_annotate_ai.app.page import Page  # noqa: E402
from omero_annotate_ai.app.sample import _Picture  # noqa: E402
from omero_annotate_ai.app.sets_page import SetEntry, SetRow  # noqa: E402
from omero_annotate_ai.app.window import sentence  # noqa: E402
from omero_annotate_ai.bundle import Accepted, beside, write_mask  # noqa: E402
from omero_annotate_ai.errors import ConnectionFailed  # noqa: E402
from omero_annotate_ai.omero import certificates  # noqa: E402
from omero_annotate_ai.omero.simple_connection import (  # noqa: E402
    KnownServer,
    SimpleOMEROConnection,
)
from omero_annotate_ai.omero.tokens import SavedLogin  # noqa: E402
from omero_annotate_ai.rows import rows_from_frame  # noqa: E402
from omero_annotate_ai.trainingset import TrainingSet  # noqa: E402
from tests.fakes import (  # noqa: E402
    annotate,
    another_program,
    create_set,
    omero_set,
)

pytestmark = pytest.mark.napari

PASSWORD = "pa55-only-in-memory"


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

    def test_a_long_name_leaves_room_for_the_progress(self, qtbot, window, tmp_path):
        local_set(tmp_path, done=2, name="<b>" + "organoids " * 20)
        window.go_home()
        window.show()
        page = window.page
        qtbot.waitUntil(lambda: page.list.count() == 1, timeout=5000)
        (row,) = rows(page)
        qtbot.waitUntil(lambda: row.progress.width() > 0, timeout=5000)
        assert row.width() <= page.list.viewport().width()
        assert row.progress.width() >= row.progress.sizeHint().width()
        assert row.rect().contains(row.progress.geometry())
        assert row.name.text().startswith("<b>organoids")
        assert row.name.textFormat() == Qt.TextFormat.PlainText

    def test_timepoints_are_not_called_images(self):
        parts = Mock(
            progress={"training": (1, 12)}, noun="part", unchecked=0, by_model=False
        )
        assert sets_page.progress_words(parts) == "1 of 12 parts"

    def test_a_set_outlined_by_a_model_says_so(self, qtbot, window, tmp_path):
        ts = local_set(tmp_path, done=3)
        ts._config.extensions["omero_annotate_ai"] = {"outlined_in": 812}
        ts.save_config()
        (row,) = rows(listed(qtbot, window))
        assert row.progress.text() == "3 of 3 images, outlined by a model"
        labels = [w.text() for w in window.page.findChildren(QLabel)]
        assert "Sets" in labels and "Training sets" not in labels

    def test_last_used_set_comes_first(self, qtbot, window, tmp_path):
        import os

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

    def test_a_set_whose_table_names_other_files_does_not_hide_the_rest(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        monkeypatch.setattr(
            sets_page,
            "omero_sets",
            lambda *_: [
                SetEntry(41, "changed", "OMERO"),
                SetEntry(42, "fine", "OMERO"),
            ],
        )
        table = pd.DataFrame({"annotation_id": ["../../.bashrc"]})

        def summarize(ref, conn=None):
            if ref == 41:
                rows_from_frame(table)
            return Mock(
                progress={"training": (1, 3)}, noun="image", unchecked=0, by_model=False
            )

        monkeypatch.setattr(sets_page, "summarize", summarize)
        window.conn = Mock(host="omero.example.org")
        window.go_home()
        page = window.page
        qtbot.waitUntil(lambda: page.list.count() == 2, timeout=5000)
        qtbot.waitUntil(lambda: rows(page)[1].progress.text() != "", timeout=5000)
        assert [r.progress.text() for r in rows(page)] == ["", "1 of 3 images"]

    def test_omero_sets_follow_and_fill_in_their_progress(
        self, qtbot, window, tmp_path, monkeypatch
    ):
        local_set(tmp_path, done=0)
        monkeypatch.setattr(
            sets_page,
            "omero_sets",
            lambda conn, known: [SetEntry(42, "shared", "OMERO omero.example.org")],
        )
        summary = Mock(
            progress={"training": (14, 50), "validation": (0, 10)},
            noun="image",
            unchecked=3,
            by_model=False,
        )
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
        assert rows(page)[1].progress.text() == "14 of 60 images, 3 not checked"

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
        window.show_page(Page())
        qtbot.wait(20)  # the page is deleted
        with qtbot.capture_exceptions() as errors:
            answer.set()
            window.io.run(lambda: None, lambda _: None, print).result(5)
            qtbot.wait(20)
        assert errors == []

    def test_no_sets_says_what_to_do(self, qtbot, window):
        window.go_home()
        page = window.page
        qtbot.waitUntil(lambda: page.status.text().startswith("No sets"), timeout=5000)
        assert "New set" in page.status.text() or "new one" in page.status.text()


@pytest.fixture
def servers(window, tmp_path, monkeypatch):
    """A set made on ``a.org``, and what its folder and ``b.org`` hold. Sets open with
    the fakes; ``log_in`` asks nobody: it notes the host and connects to it."""
    config, source, omero = omero_set(tmp_path, n_images=3)

    def conn(host, uuid=None):
        conn = omero.conn()
        conn.host = host
        conn.getConfigService.return_value.getDatabaseUuid.return_value = uuid or host
        return conn

    def make(storage="omero"):
        config.storage = storage
        return TrainingSet.create(
            config,
            conn("a.org"),
            home=tmp_path / "home",
            image_source=source,
            omero_writes=omero,
            images=[source.get_image(i) for i in (1, 2, 3)],
        )

    real = TrainingSet.open
    monkeypatch.setattr(
        TrainingSet,
        "open",
        lambda ref, conn, **kwargs: real(
            ref, conn, image_source=source, omero_writes=omero, **kwargs
        ),
    )
    monkeypatch.setattr(account, "find_container", lambda *a: None)
    monkeypatch.setattr(sets_page, "find_tables", lambda *a: [])
    opened, asked = [], []
    monkeypatch.setattr(window, "annotate", lambda ts, **k: opened.append(ts))

    def log_in(then=None, host=None, user=None):
        asked.append(host)
        window.set_connection(conn(str(host).partition(":")[0]), f"me @ {host}")
        then()

    monkeypatch.setattr(window, "log_in", log_in)
    return SimpleNamespace(
        conn=conn, make=make, opened=opened, asked=asked, omero=omero, source=source
    )


def listed(qtbot, window, n: int = 1):
    """The sets page, once it shows ``n`` sets and has asked OMERO for more."""
    window.go_home()
    page = window.page
    qtbot.waitUntil(
        lambda: page.list.count() == n and not page.status.text().startswith("Looking"),
        timeout=5000,
    )
    return page


class TestSetsOnOtherServers:
    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_logged_out_the_login_is_for_the_sets_server(
        self, qtbot, window, servers, storage
    ):
        """Also for a set kept on this computer: its images are on OMERO."""
        servers.make(storage)
        page = listed(qtbot, window)
        page._activated(page.list.item(0))
        qtbot.waitUntil(lambda: len(servers.opened) == 1, timeout=5000)
        assert servers.asked == ["a.org:4064"]

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_on_another_server_it_says_where_the_set_is_and_offers_the_login(
        self, qtbot, window, servers, storage, monkeypatch
    ):
        servers.make(storage)
        window.conn = servers.conn("b.org")
        page = listed(qtbot, window)
        said, say = [], window.say
        monkeypatch.setattr(window, "say", lambda *a: (said.append(a[0]), say(*a)))
        page._activated(page.list.item(0))
        qtbot.waitUntil(lambda: len(servers.opened) == 1, timeout=5000)
        assert "fake_set belongs to the OMERO server a.org:4064. Log in there" in (
            " ".join(said)
        )
        assert servers.asked == ["a.org:4064"]
        assert servers.opened[0].conn.host == "a.org"

    def test_the_same_server_under_another_name_needs_no_login(
        self, qtbot, window, servers
    ):
        servers.make()
        window.conn = servers.conn("127.0.0.1", uuid="a.org")
        page = listed(qtbot, window)
        page._activated(page.list.item(0))
        qtbot.waitUntil(lambda: len(servers.opened) == 1, timeout=5000)
        assert servers.asked == []

    def test_a_table_id_is_one_set_per_server(
        self, qtbot, window, servers, monkeypatch
    ):
        ts = servers.make()
        monkeypatch.setattr(
            sets_page, "find_tables", lambda *a: [(ts.table_id, "theirs.h5", "")]
        )
        window.conn = servers.conn("b.org")
        page = listed(qtbot, window, 2)
        assert [r.name.text() for r in rows(page)] == ["fake_set", "theirs"]
        window.conn = servers.conn("alias.of.a", uuid="a.org")
        page = listed(qtbot, window, 1)
        assert [r.name.text() for r in rows(page)] == ["fake_set"]

    def test_sets_of_the_old_login_leave_the_list_at_once(
        self, qtbot, window, servers, monkeypatch
    ):
        monkeypatch.setattr(sets_page, "find_tables", lambda *a: [(7, "x.h5", "")])
        window.conn = servers.conn("a.org")
        page = listed(qtbot, window)
        window.set_connection(None, "")
        assert page.list.count() == 0

    def test_a_folder_here_shows_the_progress_on_omero(
        self, qtbot, window, servers, monkeypatch
    ):
        """Ben finished the set on his computer."""
        servers.make()
        real = sets_page.summarize

        def summary(ref, conn=None):
            if isinstance(ref, int):
                return Mock(
                    progress={"training": (3, 3)},
                    noun="image",
                    unchecked=0,
                    by_model=False,
                )
            return real(ref, conn)

        monkeypatch.setattr(sets_page, "summarize", summary)
        monkeypatch.setattr(
            sets_page, "set_access", lambda conn, table: Mock(write=True)
        )
        window.conn = servers.conn("b.org")
        (row,) = rows(listed(qtbot, window))
        qtbot.wait(100)
        assert row.progress.text() == "0 of 3 images"  # another server: not asked
        window.conn = servers.conn("a.org")
        page = listed(qtbot, window)
        qtbot.waitUntil(
            lambda: rows(page)[0].progress.text() == "3 of 3 images", timeout=5000
        )

    def test_a_list_that_stops_says_so(self, qtbot, window, servers, monkeypatch):
        monkeypatch.setattr(sets_page, "LISTED", 3)
        monkeypatch.setattr(
            sets_page,
            "find_tables",
            lambda conn, limit: [(i, f"s{i}", "") for i in range(3)][:limit],
        )
        window.conn = servers.conn("a.org")
        page = listed(qtbot, window, 3)
        assert "3 newest are listed" in page.status.text()
        monkeypatch.setattr(sets_page, "LISTED", 4)
        assert listed(qtbot, window, 3).status.text() == ""


class TestExploreFromTheList:
    """The same guards as for opening a set to work on it."""

    @pytest.fixture
    def explored(self, window, monkeypatch):
        explored = []
        monkeypatch.setattr(window, "explore", explored.append)
        return explored

    @pytest.mark.parametrize("storage", ["omero", "local"])
    def test_a_set_of_another_server_offers_the_login_there(
        self, qtbot, window, servers, explored, storage
    ):
        servers.make(storage)
        window.conn = servers.conn("b.org")
        rows(listed(qtbot, window))[0].explore.click()
        qtbot.waitUntil(lambda: len(explored) == 1, timeout=5000)
        assert servers.asked == ["a.org:4064"] and servers.opened == []
        assert explored[0].read_only and explored[0].conn.host == "a.org"

    def test_logged_out_only_a_set_on_omero_needs_a_login(
        self, qtbot, window, servers, explored
    ):
        """What a set on this computer was made of is also kept there."""
        servers.make("local")
        rows(listed(qtbot, window))[0].explore.click()
        qtbot.waitUntil(lambda: len(explored) == 1, timeout=5000)
        assert servers.asked == []
        window.annotate = type(window).annotate.__get__(window)
        done = []
        window.show_page = done.append
        with pytest.MonkeyPatch.context() as patch:
            made = Mock(side_effect=lambda window, ts, **k: ts)
            name = "omero_annotate_ai.app.annotate_page"
            patch.setitem(sys.modules, name, Mock(AnnotatePage=made))
            window.annotate(explored[0], review=True)  # Check: now it does
            qtbot.waitUntil(lambda: bool(done), timeout=5000)
        assert servers.asked == ["a.org:4064"] and not done[0].read_only

    def test_logged_out_a_set_on_omero_asks_for_the_login(
        self, qtbot, window, servers, explored
    ):
        servers.make()
        rows(listed(qtbot, window))[0].explore.click()
        qtbot.waitUntil(lambda: len(explored) == 1, timeout=5000)
        assert servers.asked == ["a.org:4064"]

    def test_twice_or_with_opening_the_set_happens_once(
        self, qtbot, window, servers, explored
    ):
        servers.make()
        window.conn = servers.conn("a.org")
        page = listed(qtbot, window)
        rows(page)[0].explore.click()
        rows(page)[0].explore.click()
        page._activated(page.list.item(0))
        qtbot.waitUntil(lambda: bool(explored), timeout=5000)
        window.io.run(lambda: None, lambda _: None, print).result(5)
        qtbot.wait(50)
        assert len(explored) == 1 and servers.opened == []

    def test_logging_out_meanwhile_stops_it(self, qtbot, window, servers, explored):
        ts = servers.make()
        window.conn = servers.conn("a.org")
        window.explore_set(ts.table_id)
        window.set_connection(None, "")
        window.io.run(lambda: None, lambda _: None, print).result(5)
        qtbot.wait(50)
        assert explored == [] and not window.message.isVisibleTo(window)


class TestOpenSet:
    def test_a_double_click_opens_a_set_once(self, qtbot, window, tmp_path, servers):
        servers.make("local")
        window.conn = servers.conn("a.org")
        window.show()
        page = listed(qtbot, window)
        spot = page.list.visualItemRect(page.list.item(0)).center()
        port, left = page.list.viewport(), Qt.MouseButton.LeftButton
        QTest.mouseClick(port, left, pos=spot)
        QTest.mouseDClick(port, left, pos=spot)
        qtbot.waitUntil(lambda: bool(servers.opened), timeout=5000)
        window.io.run(lambda: None, lambda _: None, print).result(5)
        qtbot.wait(50)
        assert len(servers.opened) == 1
        page._activated(page.list.item(0))  # and again once that is done
        qtbot.waitUntil(lambda: len(servers.opened) == 2, timeout=5000)

    def test_a_finished_set_opens_on_its_overview(self, qtbot, window, servers):
        """There is no image left to outline: what comes next stands there."""
        ts = servers.make("local")
        annotate(ts, limit=2)
        window.open_set(ts.bundle_dir)
        qtbot.waitUntil(lambda: len(servers.opened) == 1, timeout=5000)
        annotate(ts)
        window.open_set(ts.bundle_dir)
        qtbot.waitUntil(lambda: isinstance(window.page, OverviewPage), timeout=5000)
        window.open_set(ts.bundle_dir, review=True)
        qtbot.waitUntil(lambda: len(servers.opened) == 2, timeout=5000)

    def test_outlines_that_lost_to_a_colleagues_are_said(self, qtbot, window, servers):
        ts = servers.make()
        annotate(ts)
        unit = ts.rows[0].annotation_id
        lost = Accepted(1, "what it replaced is gone")
        write_mask(
            beside(ts.bundle_dir, "unsaved", unit, lost),
            np.full((16, 16), 7, np.uint32),
            lost,
        )
        servers.omero.tables[ts.table_id]["session"] = 9
        window.conn = servers.conn("a.org")
        window.open_set(ts.table_id)
        qtbot.waitUntil(lambda: isinstance(window.page, OverviewPage), timeout=5000)
        said = window.message.text.text()
        assert f"else changed {ts.rows[0].image_name} before your outlines" in said

    def test_a_set_another_program_has_can_only_be_looked_at(
        self, qtbot, window, servers
    ):
        ts = servers.make("local")
        with another_program(ts.bundle_dir):
            window.open_set(ts.bundle_dir)
            qtbot.waitUntil(lambda: isinstance(window.page, OverviewPage), timeout=5000)
        assert "open in another window or program" in window.message.text.text()
        assert window.page.ts.read_only and servers.opened == []
        window.open_set(ts.bundle_dir)
        qtbot.waitUntil(lambda: len(servers.opened) == 1, timeout=5000)

    def test_a_set_that_cannot_be_opened_can_be_tried_again(
        self, qtbot, window, tmp_path
    ):
        for _ in range(2):
            window.open_set(tmp_path / "gone")
            qtbot.waitUntil(
                lambda: "No training set" in window.message.text.text(), timeout=5000
            )
            window.say("")

    def test_logging_out_while_a_set_opens_stops_it(self, qtbot, window, servers):
        ts = servers.make()
        window.conn = servers.conn("a.org")
        window.open_set(ts.table_id)
        window.set_connection(None, "")
        window.io.run(lambda: None, lambda _: None, print).result(5)
        qtbot.wait(50)
        assert servers.opened == []
        assert not window.message.isVisibleTo(window)

    def test_opening_waits_for_one_progress_at_most(self, qtbot, window, monkeypatch):
        """The other sets of a long list are read after it."""
        reading, go_on = [], threading.Event()

        def slow(ref, conn=None):
            reading.append(ref)
            go_on.wait(5)
            return Mock(
                progress={"training": (1, 2)}, noun="image", unchecked=0, by_model=False
            )

        monkeypatch.setattr(sets_page, "summarize", slow)
        monkeypatch.setattr(sets_page, "set_access", lambda *a: Mock(write=True))
        monkeypatch.setattr(
            sets_page, "find_tables", lambda *a: [(i, f"s{i}", "") for i in range(5)]
        )
        window.conn = Mock(host="a.org", port=4064)
        page = listed(qtbot, window, 5)
        qtbot.waitUntil(lambda: reading == [0], timeout=5000)
        before = window.io.run(lambda: list(reading), lambda _: None, print)
        go_on.set()
        assert before.result(5) == [0]
        qtbot.waitUntil(
            lambda: all(r.progress.text() == "1 of 2 images" for r in rows(page)),
            timeout=5000,
        )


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

    @pytest.fixture
    def alice(self, monkeypatch):
        """Alice logged in to two servers on one machine and saved both logins."""

        def known(port):
            login = SavedLogin("localhost", port, "alice", f"key-{port}")
            return KnownServer("localhost", port, "alice", None, login)

        monkeypatch.setattr(
            SimpleOMEROConnection, "known_servers", lambda _: [known(None), known(6064)]
        )
        answer, made = threading.Event(), []

        def connect_saved(self, login=None, host=None):
            answer.wait(5)
            made.append(Mock(host=login.host, port=login.port))
            return made[-1]

        monkeypatch.setattr(SimpleOMEROConnection, "connect_saved", connect_saved)
        return SimpleNamespace(answer=answer, made=made)

    def test_the_port_belongs_to_the_server_asked_for(self, qtbot, window, alice):
        for asked in ("localhost:6064", "localhost:4064", "localhost"):
            dialog = LoginDialog(window, asked)
            qtbot.addWidget(dialog)
            assert dialog.host.text() == asked.removesuffix(":4064")
            assert dialog.user.text() == "alice"
        dialog = LoginDialog(window, "localhost:7064")
        qtbot.addWidget(dialog)
        assert dialog.server.currentIndex() == 0  # a new one
        assert dialog.host.text() == "localhost:7064"

    @pytest.mark.parametrize(
        ("field", "text"), [("user", "bob"), ("host", "localhost:7064")]
    )
    def test_a_saved_login_is_only_for_its_user_and_server(
        self, qtbot, window, alice, field, text
    ):
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        getattr(dialog, field).setText(text)
        dialog.button.click()
        assert "password" in dialog.error.text()
        assert alice.made == [] and window.conn is None

    def test_cancel_while_connecting_logs_nobody_in(self, qtbot, window, alice):
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        went_on = []
        dialog.connected.connect(lambda: went_on.append(True))
        dialog.open()
        dialog.button.click()
        dialog.cancel.click()
        alice.answer.set()
        qtbot.waitUntil(lambda: len(alice.made) == 1, timeout=5000)
        qtbot.waitUntil(lambda: alice.made[0].close.called, timeout=5000)
        assert went_on == [] and window.conn is None

    def test_enter_twice_logs_in_once(self, qtbot, window, alice):
        dialog = LoginDialog(window)
        qtbot.addWidget(dialog)
        went_on = []
        dialog.connected.connect(lambda: went_on.append(True))
        dialog.open()
        for _ in range(2):
            QTest.keyClick(dialog.password, Qt.Key.Key_Return)
        alice.answer.set()
        qtbot.waitUntil(lambda: bool(went_on), timeout=5000)
        window.io.run(lambda: None, lambda _: None, print).result(5)
        qtbot.wait(20)
        assert len(alice.made) == 1 and went_on == [True]

    def test_a_server_that_does_not_answer_is_said_in_words(self):
        for saved in (False, True):
            try:
                try:
                    raise Ice.ConnectionRefusedException()
                except Ice.Exception as error:
                    raise ConnectionFailed(f"Could not connect: {error}") from error
            except ConnectionFailed as error:
                shown = error
            if saved:  # connect_saved adds that the login must have ended
                try:
                    raise ConnectionFailed("The saved login has ended") from shown
                except ConnectionFailed as error:
                    shown = error
            text, details = sentence(shown, "log in")
            assert text.startswith("The OMERO server does not answer.")
            assert "ConnectionRefused" in details
        text, _ = sentence(Ice.ConnectionLostException(), "open the set")
        assert text.startswith("The OMERO server does not answer.")

    def test_split_host(self):
        web = "https://omero.example.org/webclient/"
        assert split_host(web) == ("omero.example.org", None)
        assert split_host("http://omero.example.org:8080") == (
            "omero.example.org",
            None,
        )
        assert split_host("omero.example.org:6064") == ("omero.example.org", 6064)
        assert split_host(" omero.example.org ") == ("omero.example.org", None)
        url = "wss://idr.openmicroscopy.org/omero-ws"
        assert split_host(url) == (url, None)


class TestNamesOfOthers:
    """Qt would load the picture of a name that is written as HTML, also from the
    computer of whoever wrote it."""

    def test_they_are_shown_as_typed(self, qtbot, tmp_path):
        from omero_annotate_ai.app.labels import plain, tip, wrapped

        QPixmap(300, 900).save(str(tmp_path / "x.png"))
        name = f'<img src="{tmp_path / "x.png"}">'
        row = SetRow(SetEntry(1, name, f"OMERO {name}"))
        for label in (row.name, row.place, plain(name), wrapped(name)):
            qtbot.addWidget(label)
            assert label.text().endswith(name)
            assert label.sizeHint().height() < 500
        shown = QLabel(tip(name))  # Qt decides by itself what a tooltip is
        qtbot.addWidget(shown)
        assert shown.sizeHint().height() < 500
        assert tip("R & D\nA < B") == "<p>R &amp; D<br>A &lt; B</p>"


class TestTheme:
    def test_dark_by_default_and_the_choice_survives_a_restart(self, qapp):
        assert theme.chosen() == "dark"
        theme.apply(qapp, "light")
        assert theme.chosen() == "light"  # read back from <home>/app.ini
        assert theme.apply(qapp) == "light"
        theme.apply(qapp, "dark")

    @pytest.mark.parametrize("name", ["dark", "light"])
    def test_the_focus_and_links_that_cannot_be_used_show(self, qtbot, qapp, name):
        """A ring needs a contrast of 3 with what it lies on."""

        def light(color):
            parts = [int(color[i : i + 2], 16) / 255 for i in (1, 3, 5)]
            linear = [
                p / 12.92 if p <= 0.04045 else ((p + 0.055) / 1.055) ** 2.4
                for p in parts
            ]
            return 0.2126 * linear[0] + 0.7152 * linear[1] + 0.0722 * linear[2]

        def contrast(a, b):
            low, high = sorted((light(a), light(b)))
            return (high + 0.05) / (low + 0.05)

        colors = theme.THEMES[name]
        for below in (colors.background, colors.panel, colors.hover):
            assert contrast(colors.focus, below) >= 3
        assert contrast(colors.muted, colors.panel) > 2 * contrast(
            colors.faint, colors.panel
        )
        theme.apply(qapp, name)
        page = QWidget()
        qtbot.addWidget(page)
        link = QPushButton("Prev", page)
        link.setProperty("role", "link")

        def ink():
            image = page.grab().toImage()
            found = {
                image.pixelColor(x, y).name()
                for x in range(image.width())
                for y in range(image.height())
            }
            return max(contrast(c, colors.background) for c in found)

        usual = ink()
        link.setEnabled(False)
        assert ink() < usual / 1.8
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

    def test_a_screen_without_opengl_is_told_before_an_image_is_taken(
        self, window, tmp_path, monkeypatch
    ):
        ts = local_set(tmp_path, done=0)
        before = window.page
        problem = "Images cannot be drawn on this screen."
        monkeypatch.setattr(window_module, "missing_opengl", lambda: problem)
        window.annotate(ts)
        assert window.message.text.text() == problem
        assert window.page is before
        assert not any(r.claimed_by for r in ts.rows)


def run_app(code: str, timeout: float = 60) -> subprocess.CompletedProcess[str]:
    """Start the real app in a process of its own; ``code`` defines ``act(window)``,
    called once the window shows."""
    script = (
        "import sys, threading, time\n"
        "from qtpy.QtCore import QTimer\n"
        "from omero_annotate_ai.app import window as app\n"
        "from omero_annotate_ai.app.__main__ import main\n"
        + textwrap.dedent(code)
        + "\nhome = app.MainWindow.go_home\n"
        "def go_home(window):\n"
        "    home(window)\n"
        "    QTimer.singleShot(200, lambda: act(window))\n"
        "app.MainWindow.go_home = go_home\n"
        "sys.exit(main([]))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


class TestPainting:
    def test_an_error_while_painting_ends_the_painter(self, qtbot, qtlog):
        """Whoever keeps the error keeps its painter: Qt then refused to paint
        anything, and a device that goes away under its painter can end the app."""
        picture = _Picture()
        qtbot.addWidget(picture)
        picture.image = Mock(width=Mock(side_effect=ValueError("no")))
        with qtbot.capture_exceptions() as kept:
            picture.grab()
            picture.grab()
        assert len(kept) == 2
        assert [r.message for r in qtlog.records] == []

    def test_every_painter_ends_by_itself(self):
        folder = Path(window_module.__file__).parent
        found = [
            line.strip()
            for path in folder.glob("*.py")
            for line in path.read_text(encoding="utf-8").splitlines()
            if re.search(r"Q(Style)?Painter\(", line)
        ]
        assert found and all(line.startswith("with ") for line in found), found


class TestLateAnswers:
    """Answers that come after their page is gone, and errors nobody expected."""

    @pytest.fixture
    def slow_omero(self, window, monkeypatch):
        """OMERO answers nothing until the returned event is set."""
        answer = threading.Event()

        def wait(value):
            answer.wait(5)
            return value

        me = account.Account("maria", "Maria", account.Group(1, "lab", "write"), ())
        monkeypatch.setattr(sets_page, "omero_sets", lambda *a: wait([]))
        monkeypatch.setattr(account, "read_account", lambda conn: wait(me))
        window.conn, window.server = Mock(host="omero.example.org"), "maria @ x"
        yield answer
        answer.set()

    def test_leaving_the_sets_page_before_omero_answers(
        self, qtbot, window, slow_omero
    ):
        window.go_home()
        page = window.page
        window.show_page(Page())
        qtbot.waitUntil(lambda: not isalive(page), timeout=5000)
        with qtbot.capture_exceptions() as errors:
            slow_omero.set()
            window.io.run(lambda: None, lambda _: None, print).result(5)
            qtbot.wait(20)
        assert errors == []

    def test_an_error_nobody_expected_does_not_end_the_app(self):
        """It is told, with details that hold no password."""
        out = run_app(
            f"""
            def fail(password):
                raise RuntimeError("a bug")

            def told(window):
                print(window.message.text.text())
                print("details:", window.message.details)
                window.close()

            def act(window):
                QTimer.singleShot(0, lambda: fail({PASSWORD[::-1]!r}[::-1]))
                QTimer.singleShot(200, lambda: told(window))
            """
        )
        assert out.returncode == 0, out.stderr
        said, _, details = out.stdout.partition("details:")
        assert "went wrong" in said and "a bug" not in said
        assert "RuntimeError: a bug" in details
        assert PASSWORD not in out.stdout + out.stderr


class TestWaitingForOmero:
    @pytest.fixture
    def soon(self, monkeypatch):
        monkeypatch.setattr(window_module, "SLOW_SECONDS", 0.1)
        monkeypatch.setattr(window_module, "LOOK_MS", 20)

    def test_a_call_that_hangs_is_told_until_it_ends(self, qtbot, soon, window):
        window.conn = Mock()
        go_on = threading.Event()
        window.io.run(lambda: go_on.wait(5), lambda _: None, print)
        text = window.message.text.text
        qtbot.waitUntil(lambda: "Still waiting for OMERO" in text(), timeout=5000)
        go_on.set()
        qtbot.waitUntil(lambda: text() == "", timeout=5000)

    def test_it_does_not_replace_an_error_or_what_comes_after(
        self, qtbot, soon, window
    ):
        window.conn = Mock()
        go_on = threading.Event()
        window.io.run(lambda: go_on.wait(5), lambda _: None, print)
        text = window.message.text.text
        qtbot.waitUntil(lambda: "Still waiting" in text(), timeout=5000)
        window.say("The set could not be read", "details")
        qtbot.wait(150)
        assert text() == "The set could not be read"
        go_on.set()
        qtbot.wait(100)
        assert text() == "The set could not be read"

    def test_short_calls_and_work_without_omero_say_nothing(self, qtbot, soon, window):
        window.io.run(lambda: time.sleep(0.3), lambda _: None, print)
        qtbot.wait(400)
        window.conn = Mock()
        for _ in range(20):
            window.io.run(lambda: time.sleep(0.02), lambda _: None, print)
        qtbot.wait(500)
        assert window.message.text.text() == ""


class TestClosing:
    def test_the_window_goes_first_and_what_is_being_saved_is_finished(
        self, qtbot, window
    ):
        saved, seen = [], []

        class Saving(Page):
            def close_page(self):
                seen.append(window.isVisible())
                window.io.run(
                    lambda: (time.sleep(0.2), saved.append("claims released")),
                    lambda _: None,
                    print,
                )

        window.show()
        window.show_page(Saving())
        window.io.run(
            lambda: (time.sleep(0.2), saved.append("outlines")), lambda _: None, print
        )
        window.close()
        assert seen == [False]  # nobody looks at a frozen window meanwhile
        assert saved == ["outlines", "claims released"]
        assert not window.unfinished

    def test_a_network_that_is_gone_does_not_keep_the_app(self):
        """Python itself waits for its worker threads at the end, for ever."""
        out = run_app(
            """
            app.CLOSE_SECONDS = 0.5
            stuck = threading.Event()

            def act(window):
                for worker in (window.io, window.compute):
                    worker.run(stuck.wait, print, print)
                window.io.run(lambda: print("never"), print, print)
                window.close()
            """,
            timeout=30,
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout == ""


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
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    # With calls unfinished the app leaves by os._exit, and pytest with it.
    monkeypatch.setattr(window, "MainWindow", lambda: Mock(unfinished=False))
    monkeypatch.setattr(type(qapp), "exec", lambda *a: 0)
    assert __main__.main([]) == 0
    assert not gateway.isEnabledFor(logging.INFO)  # it logs the key at INFO
    assert certificates._required
