"""The panel of the app: opening a training set, logging in, exporting, closing.

Without napari's window (it needs OpenGL): that is in ``test_app_whole_job.py``."""

import logging
import os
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

pytest.importorskip("napari")
pytest.importorskip("pytestqt")

import Ice  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtGui import QPixmap  # noqa: E402
from qtpy.QtTest import QTest  # noqa: E402
from qtpy.QtWidgets import (  # noqa: E402
    QFileDialog,
    QLabel,
    QMessageBox,
    QVBoxLayout,
    QWidget,
)

from omero_annotate_ai.app import (  # noqa: E402
    account,
    look,
    run_job,
    sets,
    step_images,
)
from omero_annotate_ai.app import panel as panel_module  # noqa: E402
from omero_annotate_ai.app.image_list import (  # noqa: E402
    CONDITION,
    LABELS,
    NAME,
    ImageList,
    blind_names,
)
from omero_annotate_ai.app.labels import wrapped  # noqa: E402
from omero_annotate_ai.app.login import LoginDialog, split_host  # noqa: E402
from omero_annotate_ai.app.messages import sentence  # noqa: E402
from omero_annotate_ai.app.sets import SetEntry  # noqa: E402
from omero_annotate_ai.app.step import Step  # noqa: E402
from omero_annotate_ai.app.step_export import per_condition  # noqa: E402
from omero_annotate_ai.app.viewer import Viewer  # noqa: E402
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
from tests.fakes import annotate, another_program, create_set, omero_set  # noqa: E402

pytestmark = pytest.mark.napari

PASSWORD = "pa55-only-in-memory"
REPO = Path(__file__).parents[1]


def local_set(tmp_path, done: int, name: str = "organoids"):
    config, source, omero = omero_set(tmp_path, n_images=3)
    config.name, config.storage = name, "local"
    ts = create_set(config, source, omero, tmp_path / "home")
    annotate(ts, limit=done)
    return ts


def settle(qtbot, panel) -> None:
    """Let the IO worker finish what it has, and the panel hear of it."""
    panel.io.run(lambda: None, lambda _: None, print).result(5)
    qtbot.wait(50)


def lines(panel) -> list[tuple[str, str]]:
    """The list of training sets: name and how many images are labelled."""
    items = panel.step.list
    found = [items.topLevelItem(i) for i in range(items.topLevelItemCount())]
    return [(item.text(0), item.text(1)) for item in found]


def listed(qtbot, panel, n: int = 1) -> list[tuple[str, str]]:
    """Go to the list, wait until it has ``n`` training sets, and OMERO was asked."""
    panel.go_home()
    qtbot.waitUntil(
        lambda: (
            len(lines(panel)) == n
            and not panel.step.status.text().startswith("Looking")
        ),
        timeout=5000,
    )
    return lines(panel)


def open_first(panel) -> None:
    items = panel.step.list
    items.setCurrentItem(items.topLevelItem(0))
    panel.step.open_button.click()


def summary(done: int, total: int, by_model: bool = False):
    return Mock(progress={"training": (done, total)}, by_model=by_model)


@pytest.fixture
def on_omero(panel, monkeypatch):
    """``on_omero(names)``: logged in to an OMERO with training sets of these names."""

    def give(*names):
        found = [(i, f"{name}.h5", "") for i, name in enumerate(names)]
        monkeypatch.setattr(sets, "find_tables", lambda _, limit: found[:limit])
        monkeypatch.setattr(step_images, "summarize", lambda *_: summary(1, 3))
        panel.conn = Mock(host="omero.example.org", port=4064)

    return give


class TestTheList:
    def test_sets_of_this_computer_show_without_a_login(self, qtbot, panel, tmp_path):
        old = local_set(tmp_path, done=0, name="older")
        local_set(tmp_path, done=2, name="newer")
        soon = time.time() + 60
        os.utime(old.bundle_dir / "tracking_table.csv", (soon, soon))
        assert listed(qtbot, panel, 2) == [("older", "0 of 3"), ("newer", "2 of 3")]
        assert not panel.step.log_in.isHidden()

    def test_labels_of_a_model_on_all_images_are_not_a_training_set(
        self, qtbot, panel, tmp_path, on_omero, monkeypatch
    ):
        local_set(tmp_path, done=1)
        ts = local_set(tmp_path, done=3, name="organoids, all images")
        ts._config.extensions["omero_annotate_ai"] = {"outlined_in": 812}
        ts.save_config()
        on_omero("all of them")
        summarize = Mock(return_value=summary(3, 3, by_model=True))
        monkeypatch.setattr(step_images, "summarize", summarize)
        panel.go_home()
        qtbot.waitUntil(lambda: summarize.called, timeout=5000)
        qtbot.waitUntil(lambda: len(lines(panel)) == 1, timeout=5000)
        assert lines(panel) == [("organoids", "1 of 3")]

    def test_those_on_omero_follow_and_fill_in(
        self, qtbot, panel, tmp_path, on_omero, monkeypatch
    ):
        """One that cannot be read does not hide the rest."""
        local_set(tmp_path, done=0)
        on_omero("changed", "shared")

        def summarize(ref, conn):
            if ref == 0:
                rows_from_frame(pd.DataFrame({"annotation_id": ["../../.bashrc"]}))
            return summary(14, 60)

        monkeypatch.setattr(step_images, "summarize", summarize)
        listed(qtbot, panel, 3)
        qtbot.waitUntil(lambda: lines(panel)[2][1] != "", timeout=5000)
        assert lines(panel) == [
            ("organoids", "0 of 3"),
            ("changed", ""),
            ("shared", "14 of 60"),
        ]

    def test_what_was_chosen_stays_chosen_when_omero_answers(
        self, qtbot, panel, tmp_path, on_omero, monkeypatch
    ):
        local_set(tmp_path, done=0)
        on_omero("shared")
        answer, real = threading.Event(), step_images.omero_sets
        monkeypatch.setattr(
            step_images, "omero_sets", lambda *a: (answer.wait(5), real(*a))[1]
        )
        panel.go_home()
        qtbot.waitUntil(lambda: len(lines(panel)) == 1, timeout=5000)
        panel.step.list.setCurrentItem(panel.step.list.topLevelItem(0))
        answer.set()
        qtbot.waitUntil(lambda: len(lines(panel)) == 2, timeout=5000)
        assert panel.step.list.selectedItems()[0].text(0) == "organoids"
        assert panel.step.open_button.isEnabled()

    def test_omero_that_fails_leaves_those_of_this_computer(
        self, qtbot, panel, tmp_path, monkeypatch
    ):
        local_set(tmp_path, done=1)
        lost = Mock(side_effect=ConnectionFailed("Connection lost"))
        monkeypatch.setattr(step_images, "omero_sets", lost)
        panel.conn = Mock(host="omero.example.org")
        assert listed(qtbot, panel) == [("organoids", "1 of 3")]
        assert "could not be listed" in panel.step.status.text()
        assert panel.message.text.text() == "Connection lost"

    def test_an_empty_group_and_a_list_that_stops_are_said(
        self, qtbot, panel, on_omero, monkeypatch
    ):
        on_omero()
        listed(qtbot, panel, 0)
        assert "no training sets in this OMERO group" in panel.step.status.text()
        for module in (sets, step_images):
            monkeypatch.setattr(module, "LISTED", 3)
        on_omero(*"abcd")
        listed(qtbot, panel, 3)
        assert panel.step.status.text().startswith("The 3 newest training sets")

    def test_opening_waits_for_one_answer_at_most(
        self, qtbot, panel, on_omero, monkeypatch
    ):
        """The other sets of a long list are read after it."""
        reading, go_on = [], threading.Event()

        def slow(ref, conn):
            reading.append(ref)
            go_on.wait(5)
            return summary(1, 2)

        on_omero(*"abcde")
        monkeypatch.setattr(step_images, "summarize", slow)
        listed(qtbot, panel, 5)
        qtbot.waitUntil(lambda: reading == [0], timeout=5000)
        before = panel.io.run(lambda: list(reading), lambda _: None, print)
        go_on.set()
        assert before.result(5) == [0]
        qtbot.waitUntil(
            lambda: all(done == "1 of 2" for _, done in lines(panel)), timeout=5000
        )

    @pytest.mark.parametrize("fails", [False, True])
    def test_an_answer_after_leaving_is_ignored(self, qtbot, panel, monkeypatch, fails):
        asked, answer = threading.Event(), threading.Event()

        def slow(conn, known):
            asked.set()
            answer.wait(5)
            if fails:
                raise ConnectionFailed("Connection lost")
            return [SetEntry(42, "shared", "OMERO omero.example.org")]

        monkeypatch.setattr(step_images, "omero_sets", slow)
        panel.conn = Mock(host="omero.example.org")
        panel.go_home()
        qtbot.waitUntil(asked.is_set, timeout=5000)
        panel.show_step("label", Step(panel))
        qtbot.wait(20)  # the list is deleted
        with qtbot.capture_exceptions() as errors:
            answer.set()
            settle(qtbot, panel)
        assert errors == []


@pytest.fixture
def servers(panel, tmp_path, monkeypatch):
    """A training set made on ``a.org``, opened with the fakes. ``log_in`` asks nobody:
    it notes the host and connects to it."""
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

    real, opened, asked = TrainingSet.open, [], []

    def open_it(ref, conn, **kwargs):
        opened.append(ref)
        return real(ref, conn, image_source=source, omero_writes=omero, **kwargs)

    def log_in(then=None, host=None, user=None):
        asked.append(host)
        name = str(host).partition(":")[0]
        panel.set_connection(conn(name), f"{user or 'me'} @ {name}")
        then()

    monkeypatch.setattr(TrainingSet, "open", open_it)
    monkeypatch.setattr(account, "find_container", lambda *a: None)
    monkeypatch.setattr(sets, "find_tables", lambda *a: [])
    monkeypatch.setattr(panel, "log_in", log_in)
    return SimpleNamespace(
        conn=conn, make=make, opened=opened, asked=asked, omero=omero
    )


class TestTheHeadings:
    def test_they_say_where_the_work_is(self, qtbot, panel, tmp_path):
        badges = lambda: [panel._badges[name].text() for name, _ in panel_module.STEPS]  # noqa: E731
        assert badges() == ["1", "2", "3", "4", "5"]
        panel.use_set(local_set(tmp_path, done=1))
        panel.go_to("label")
        assert badges() == ["✓", "2", "3", "4", "5"]
        assert panel._badges["label"].property("state") == "open"
        line = panel.progress["label"]
        assert (line.value(), line.maximum(), line.isHidden()) == (1, 3, False)
        assert look.STEP_COLOURS["label"] in panel.styleSheet()
        panel.show_counts(saved=[row.annotation_id for row in panel.ts.rows])
        assert badges() == ["✓", "✓", "3", "4", "5"] and line.isHidden()
        panel.use_set(None)
        assert badges() == ["1", "2", "3", "4", "5"]

    def test_help_opens_the_guide_at_the_step(self, panel, tmp_path, monkeypatch):
        opened = []
        monkeypatch.setattr(
            panel_module.QDesktopServices, "openUrl", lambda url: opened.append(url)
        )
        panel.show_help()
        panel.use_set(local_set(tmp_path, done=0))
        panel.go_to("run")
        panel.help.click()
        assert [url.fragment() for url in opened] == ["1-images", "4-run-on-all-images"]
        heads = (REPO / "docs" / "app.md").read_text(encoding="utf-8")
        assert "\n## 1 Images\n" in heads and "\n## 4 Run on all images\n" in heads
        assert (
            opened[0]
            .toString()
            .startswith(
                "https://leiden-cell-observatory.github.io/omero_annotate_ai/app/"
            )
        )


class TestOpening:
    def opens(self, qtbot, panel, at="label") -> None:
        qtbot.waitUntil(lambda: panel.at == at, timeout=5000)

    @pytest.mark.parametrize("storage", ["omero", "local"])
    @pytest.mark.parametrize("on", ["", "b.org"])
    def test_the_login_is_for_the_server_of_the_images(
        self, qtbot, panel, servers, storage, on
    ):
        """Also for a training set kept on this computer: its images are on OMERO."""
        servers.make(storage)
        panel.conn = servers.conn(on) if on else None
        listed(qtbot, panel)
        open_first(panel)
        self.opens(qtbot, panel)
        assert servers.asked == ["a.org:4064"] and panel.ts.conn.host == "a.org"

    def test_the_same_server_under_another_name_needs_no_login(
        self, qtbot, panel, servers
    ):
        servers.make()
        panel.conn = servers.conn("127.0.0.1", uuid="a.org")
        listed(qtbot, panel)
        open_first(panel)
        self.opens(qtbot, panel)
        assert servers.asked == []

    def test_a_table_id_is_one_set_per_server(self, qtbot, panel, servers, monkeypatch):
        ts = servers.make()
        monkeypatch.setattr(
            sets, "find_tables", lambda *a: [(ts.table_id, "theirs.h5", "")]
        )
        panel.conn = servers.conn("b.org")
        assert [name for name, _ in listed(qtbot, panel, 2)] == ["fake_set", "theirs"]
        panel.conn = servers.conn("alias.of.a", uuid="a.org")
        assert [name for name, _ in listed(qtbot, panel, 1)] == ["fake_set"]

    def test_sets_of_the_old_login_leave_the_list_at_once(self, qtbot, panel, on_omero):
        on_omero("theirs")
        listed(qtbot, panel)
        panel.set_connection(None, "")
        assert lines(panel) == []

    @pytest.mark.parametrize("on", ["", "a.org"])
    def test_a_double_click_opens_it_or_asks_for_the_login_once(
        self, qtbot, panel, servers, monkeypatch, on
    ):
        servers.make("local")
        asked = []
        monkeypatch.setattr(panel, "log_in", lambda *a: asked.append(a))
        panel.conn = servers.conn(on) if on else None
        panel.show()
        listed(qtbot, panel)
        items = panel.step.list
        spot = items.visualItemRect(items.topLevelItem(0)).center()
        port, left = items.viewport(), Qt.MouseButton.LeftButton
        QTest.mouseClick(port, left, pos=spot)
        QTest.mouseDClick(port, left, pos=spot)
        qtbot.waitUntil(lambda: bool(asked or servers.opened), timeout=5000)
        settle(qtbot, panel)
        assert len(asked) + len(servers.opened) == 1

    def test_labels_that_lost_to_a_colleagues_are_said(self, qtbot, panel, servers):
        ts = servers.make()
        annotate(ts)
        unit = ts.rows[0].annotation_id
        lost = Accepted(1, "what it replaced is gone")
        path = beside(ts.bundle_dir, "unsaved", unit, lost)
        write_mask(path, np.full((16, 16), 7, np.uint32), lost)
        servers.omero.tables[ts.table_id]["session"] = 9
        panel.conn = servers.conn("a.org")
        panel.open_set(ts.table_id)
        self.opens(qtbot, panel)
        said = panel.message.text.text()
        assert f"else changed {ts.rows[0].image_name} before your labels" in said

    def test_a_set_another_program_has_does_not_open(self, qtbot, panel, servers):
        ts = servers.make("local")
        with another_program(ts.bundle_dir):
            panel.open_set(ts.bundle_dir)
            qtbot.waitUntil(
                lambda: "another window or program" in panel.message.text.text(),
                timeout=5000,
            )
        assert panel.ts is None
        panel.open_set(ts.bundle_dir)
        self.opens(qtbot, panel)

    def test_one_that_cannot_be_opened_can_be_tried_again(self, qtbot, panel, tmp_path):
        for _ in range(2):
            panel.open_set(tmp_path / "gone")
            qtbot.waitUntil(
                lambda: "No training set" in panel.message.text.text(), timeout=5000
            )
            panel.say("")

    def test_logging_out_meanwhile_stops_it(self, qtbot, panel, servers):
        ts = servers.make()
        panel.conn = servers.conn("a.org")
        panel.go_home()
        panel.open_set(ts.table_id)
        panel.set_connection(None, "")
        settle(qtbot, panel)
        assert panel.ts is None and panel.at == "images"
        assert panel.message.isHidden()

    def test_a_run_that_was_cut_off_is_offered(
        self, qtbot, panel, servers, monkeypatch
    ):
        """On its own server, and never over labels that are not saved."""
        ts = servers.make("local")
        run_job.remember_running(ts, "ada @ a.org")
        panel.server = "ben @ b.org"
        panel.use_set(ts)
        panel.go_to("label")
        qtbot.waitUntil(lambda: panel.viewer.labels is not None, timeout=5000)
        panel.viewer.labels.data_setitem(np.nonzero(np.eye(16)), 1)
        press = ["Cancel"]
        monkeypatch.setattr(QMessageBox, "exec", lambda _: 0)
        monkeypatch.setattr(
            QMessageBox,
            "clickedButton",
            lambda box: next(b for b in box.buttons() if b.text() == press[0]),
        )
        panel.offer_interrupted()
        assert "was not done with fake_set" in panel.job_line.text.text()
        panel.job_line.go.click()
        assert panel.at == "label" and servers.asked == []
        press[0] = "Do not save"
        panel.offer_interrupted()
        panel.job_line.go.click()
        qtbot.waitUntil(lambda: bool(servers.opened), timeout=5000)
        assert servers.asked == ["a.org"] and panel.server == "ada @ a.org"
        settle(qtbot, panel)


class Busy(Step):
    """A step that would lose something."""

    def busy_reason(self) -> str:
        return "The labels of this image are not saved yet."


class TestClosing:
    @pytest.fixture
    def docked(self, qtbot, panel):
        """The panel in a window, as in napari."""
        window = QWidget()
        qtbot.addWidget(window)
        panel.setParent(window)
        window.show()
        panel.show()
        yield window
        panel.setParent(None)

    def test_it_asks_before_something_is_lost(self, panel, docked, monkeypatch):
        asked, answers = [], [QMessageBox.StandardButton.Cancel]
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: (asked.append(a[2]), answers[0])[1]
        )
        panel.show_step("label", Busy(panel))
        panel.job = Mock(closing_words=lambda: "The model is not done.", conn=None)
        docked.close()
        assert docked.isVisible() and panel.step is not None
        assert asked == [
            "The labels of this image are not saved yet. The model is not done. Close "
            "anyway?"
        ]
        answers[0] = QMessageBox.StandardButton.Close
        docked.close()
        assert not docked.isVisible() and panel.job.close.called

    def test_the_window_goes_first_and_what_is_being_saved_is_finished(
        self, panel, docked
    ):
        saved, seen = [], []

        class Saving(Step):
            def close_step(self):
                seen.append(docked.isVisible())
                self.panel.io.run(
                    lambda: (time.sleep(0.2), saved.append("claims released")),
                    lambda _: None,
                    print,
                )

        panel.show_step("label", Saving(panel))
        panel.io.run(
            lambda: (time.sleep(0.2), saved.append("labels")), lambda _: None, print
        )
        docked.close()
        assert seen == [False]  # nobody looks at a frozen window meanwhile
        assert saved == ["labels", "claims released"]
        assert not panel.unfinished


def table(step) -> list[list[str]]:
    items = [step.table.topLevelItem(i) for i in range(step.table.topLevelItemCount())]
    return [[item.text(column) for column in range(4)] for item in items]


class TestExport:
    def test_labels_and_measurements(self, qtbot, panel, tmp_path, monkeypatch):
        ts = local_set(tmp_path, done=2)
        ts.rows[0].n_objects = None  # as if a colleague labelled it
        panel.use_set(ts)
        panel.go_to("export")
        step = panel.step
        qtbot.waitUntil(step.save.isEnabled, timeout=5000)
        assert step.about.text().startswith("2 images with labels: the images you")
        assert table(step) == [["Labelled images", "2", "–", "–"]]
        assert step.not_counted.isVisibleTo(step)
        monkeypatch.setattr(
            QFileDialog, "getExistingDirectory", lambda *_: str(tmp_path / "out")
        )
        step.save.click()
        qtbot.waitUntil(lambda: panel.job is None, timeout=5000)
        said = panel.message.text.text()
        assert said.startswith("Saved the labels and measurements of 2 images in ")
        assert "1 image is not labelled, so not in it." in said
        assert (tmp_path / "out/organoids_results/objects.csv").exists()
        assert [p.name for p in (tmp_path / "home/local").iterdir()] == [
            ts.bundle_dir.name
        ]

        assert table(step) == [["Labelled images", "2", "2", "1.0"]]
        assert not step.not_counted.isVisibleTo(step)

    def test_objects_per_condition(self, tmp_path):
        ts = local_set(tmp_path, done=3)
        for row, drug, n in zip(
            ts.rows, ("x 10", "x 2", "x 10"), (7, 0, 4), strict=True
        ):
            row.well_metadata, row.n_objects = {"drug": drug}, n
        assert per_condition(ts.rows, ts.config) == [("x 2", 1, 0), ("x 10", 2, 11)]
        ts.rows[0].mark_excluded(1)
        assert per_condition(ts.rows, ts.config)[1] == ("x 10", 1, 4)

    def test_without_labels_there_is_nothing_to_save(self, qtbot, panel, tmp_path):
        panel.use_set(local_set(tmp_path, done=0))
        panel.go_to("export")
        about = panel.step.about
        qtbot.waitUntil(lambda: about.text() == "There are no labels yet.")
        assert not panel.step.save.isEnabled()
        assert not panel.step.share.isEnabled()


class TestImageList:
    @pytest.fixture
    def images(self, qtbot, tmp_path):
        ts = local_set(tmp_path, done=0)
        given = ("B2", "DMSO", 9), ("", "Taxol", 10), ("A10", "DMSO", 2)
        for row, (well, drug, labels) in zip(ts.rows, given, strict=True):
            row.well, row.well_metadata = well, {"Drug": drug, "Plate": "1"}
            row.n_objects = labels
        ts._config.split.stratify_by = ["Drug", "well"]
        images = ImageList()
        qtbot.addWidget(images)
        images.show_rows(ts.rows, ts.config, [])
        images.ts = ts
        images.ids = [r.annotation_id for r in ts.rows]
        images.names = [r.image_name for r in ts.rows]
        return images

    def column(self, images, column):
        return [images.topLevelItem(i).text(column) for i in range(3)]

    def test_it_says_where_an_image_is_from(self, images):
        assert self.column(images, NAME) == ["B2", images.names[1], "A10"]
        assert self.column(images, CONDITION) == ["DMSO", "Taxol", "DMSO"]

    def test_labelling_blind_tells_nothing_of_an_image(self, images):
        ts = images.ts
        ts._config.display.blind = True
        names = blind_names(ts.rows, ts.config)
        assert blind_names(ts.rows[::-1], ts.config) == names  # not by their order
        out = list(names)[1]
        images.show_rows(ts.rows, ts.config, [], [out], names)
        assert self.column(images, NAME) == ["Image 1", "Image 2, excluded", "Image 3"]
        assert images.isColumnHidden(CONDITION)
        assert not any(images.topLevelItem(i).toolTip(NAME) for i in range(3))
        images.show_rows(ts.rows[:1], ts.config, [], blind=names)
        assert images.topLevelItem(0).text(NAME) == names[ts.rows[0].annotation_id]

    def test_parts_of_an_image_are_told_apart(self, images):
        ts = images.ts
        for part, row in enumerate(ts.rows[:2]):
            row.annotation_id, row.is_patch = f"1_0_0_{part}", True
            row.image_uri, row.well = "omero:image:1", ""
            row.image_name = "slide"
        images.show_rows(ts.rows, ts.config, [])
        assert self.column(images, NAME) == ["slide part 1", "slide part 2", "A10"]

    def test_names_sort_by_the_numbers_in_them(self, images):
        images.sortItems(NAME, Qt.SortOrder.AscendingOrder)
        assert self.column(images, NAME)[:2] == ["A10", "B2"]
        images.ts.rows[0].well = "A2"
        images.show_rows(images.ts.rows, images.ts.config, [])
        assert self.column(images, NAME)[:2] == ["A2", "A10"]

    def test_labels_sort_as_numbers(self, images):
        images.sortItems(LABELS, Qt.SortOrder.AscendingOrder)
        assert self.column(images, LABELS) == ["2", "9", "10"]

    def test_only_what_the_user_does_opens_an_image(self, images):
        chosen = []
        images.chosen.connect(chosen.append)
        images.mark(images.ids[0])
        assert chosen == []
        QTest.keyClick(images, Qt.Key.Key_Down)
        assert chosen == [images.ids[1]]


class TestViewer:
    def test_layers_of_the_user_stay(self):
        from napari.components import ViewerModel

        napari = ViewerModel()
        viewer = Viewer(napari)
        pixels = np.arange(64.0).reshape(8, 8)
        napari.add_image(pixels, name="Image")
        viewer.show(pixels, None)
        assert viewer.labels is None and len(napari.layers) == 2
        viewer.show(pixels, None, editable=True)
        assert viewer.labels is not None and viewer.labels.editable
        viewer.clear()
        assert [layer.name for layer in napari.layers] == ["Image"]


class TestMessages:
    def test_unknown_errors_name_what_failed_and_offer_details(self, panel, qapp):
        panel.problem(KeyError("x"), "open the training set")
        message = panel.message
        assert message.text.text().startswith("Could not open the training set.")
        message.copy.click()
        assert "KeyError" in qapp.clipboard().text()
        panel.say("")
        assert message.isHidden()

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

    def test_names_of_others_are_shown_as_typed(self, qtbot, tmp_path):
        """Qt would load the picture of a name that is written as HTML."""
        QPixmap(300, 900).save(str(tmp_path / "x.png"))
        name = f'<img src="{tmp_path / "x.png"}">'
        label = wrapped(name)
        qtbot.addWidget(label)
        assert label.text() == name and label.sizeHint().height() < 500

    def test_a_longer_text_moves_what_is_below_it_at_once(self, qtbot):
        """That was painted over its last lines until Qt laid it out again."""
        window, label, below = QWidget(), wrapped("Short"), QLabel("Below")
        qtbot.addWidget(window)
        QVBoxLayout(window).addWidget(label)
        window.layout().addWidget(below, 1)
        window.resize(300, 300)
        window.show()
        label.setText("Many words " * 20)
        assert label.height() == label.heightForWidth(label.width()) > 40
        assert below.y() > label.geometry().bottom()
        label.setText("Short")
        assert label.height() < 40


class TestWaitingForOmero:
    @pytest.fixture(autouse=True)
    def soon(self, monkeypatch):
        monkeypatch.setattr(panel_module, "SLOW_SECONDS", 0.1)
        monkeypatch.setattr(panel_module, "LOOK_MS", 20)

    def test_a_call_that_hangs_is_told_until_it_ends(self, qtbot, panel):
        panel.conn = Mock()
        go_on = threading.Event()
        panel.io.run(lambda: go_on.wait(5), lambda _: None, print)
        text = panel.message.text.text
        qtbot.waitUntil(lambda: "Still waiting for OMERO" in text(), timeout=5000)
        go_on.set()
        qtbot.waitUntil(lambda: text() == "", timeout=5000)

    def test_it_does_not_replace_an_error(self, qtbot, panel):
        panel.conn = Mock()
        go_on = threading.Event()
        panel.io.run(lambda: go_on.wait(5), lambda _: None, print)
        text = panel.message.text.text
        qtbot.waitUntil(lambda: "Still waiting" in text(), timeout=5000)
        panel.say("It could not be read", "details")
        qtbot.wait(150)
        go_on.set()
        qtbot.wait(100)
        assert text() == "It could not be read"

    def test_short_calls_and_work_without_omero_say_nothing(self, qtbot, panel):
        panel.io.run(lambda: time.sleep(0.3), lambda _: None, print)
        qtbot.wait(400)
        panel.conn = Mock()
        for _ in range(20):
            panel.io.run(lambda: time.sleep(0.02), lambda _: None, print)
        qtbot.wait(500)
        assert panel.message.text.text() == ""


class TestLogin:
    @pytest.fixture
    def dialog(self, qtbot, panel):
        dialog = LoginDialog(panel)
        qtbot.addWidget(dialog)
        dialog.server.setCurrentIndex(0)
        dialog.host.setText("omero.example.org")
        dialog.user.setText("maria")
        dialog.password.setText(PASSWORD)
        return dialog

    def test_a_wrong_password_gives_one_sentence_and_keeps_the_user_name(
        self, qtbot, panel, dialog, monkeypatch
    ):
        refuse = Mock(
            side_effect=ConnectionFailed(
                "Could not log in to OMERO: check the server, username and password"
            )
        )
        monkeypatch.setattr(SimpleOMEROConnection, "connect", refuse)
        dialog.button.click()
        assert dialog.password.text() == ""  # cleared at once, before the answer
        qtbot.waitUntil(lambda: not dialog.error.isHidden(), timeout=5000)
        text = dialog.error.text()
        assert "\n" not in text and text.count(".") <= 1
        assert "username and password" in text
        assert dialog.user.text() == "maria" and dialog.button.isEnabled()
        assert panel.conn is None

    def test_another_certificate_is_only_accepted_on_purpose(
        self, qtbot, dialog, monkeypatch
    ):
        changed = certificates.CertificateChanged("omero.example.org:4064", "ab" * 32)
        monkeypatch.setattr(SimpleOMEROConnection, "connect", Mock(side_effect=changed))
        assert dialog.accept_new.isHidden()
        dialog.button.click()
        qtbot.waitUntil(lambda: not dialog.accept_new.isHidden(), timeout=5000)
        assert "nothing was sent" in dialog.error.text()
        assert not certificates.servers_file().exists()
        dialog.accept_new.click()
        assert "ab" * 32 in certificates.servers_file().read_text()

    def test_a_server_nobody_vouches_for_is_said(
        self, qtbot, panel, dialog, monkeypatch
    ):
        monkeypatch.setattr(SimpleOMEROConnection, "connect", lambda *a, **k: Mock())
        monkeypatch.setattr(certificates, "note", lambda host, port: f"Note on {host}")
        dialog.button.click()
        qtbot.waitUntil(lambda: panel.conn is not None, timeout=5000)
        assert panel.message.text.text() == "Note on omero.example.org"

    def test_the_password_is_in_no_file(
        self, qtbot, panel, dialog, tmp_path, monkeypatch
    ):
        conn = Mock(host="omero.example.org", port=4064)
        monkeypatch.setattr(SimpleOMEROConnection, "connect", lambda *a, **k: conn)
        assert not dialog.remember.isChecked()  # that is a choice
        dialog.remember.setChecked(True)
        dialog.button.click()
        qtbot.waitUntil(lambda: panel.conn is conn, timeout=5000)
        assert panel.server == "maria @ omero.example.org"
        panel.shut_down()  # writes what it writes when closing
        files = [p for p in tmp_path.rglob("*") if p.is_file()]
        assert files  # the connection history at least
        for path in files:
            assert PASSWORD.encode() not in path.read_bytes(), path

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

    def test_the_port_belongs_to_the_server_asked_for(self, qtbot, panel, alice):
        for asked in ("localhost:6064", "localhost:4064", "localhost"):
            dialog = LoginDialog(panel, asked)
            qtbot.addWidget(dialog)
            assert dialog.host.text() == asked.removesuffix(":4064")
            assert dialog.user.text() == "alice"
        dialog = LoginDialog(panel, "localhost:7064")
        qtbot.addWidget(dialog)
        assert dialog.server.currentIndex() == 0  # a new one
        assert dialog.host.text() == "localhost:7064"

    @pytest.mark.parametrize(
        ("field", "text"), [("user", "bob"), ("host", "localhost:7064")]
    )
    def test_a_saved_login_is_only_for_its_user_and_server(
        self, qtbot, panel, alice, field, text
    ):
        dialog = LoginDialog(panel)
        qtbot.addWidget(dialog)
        getattr(dialog, field).setText(text)
        dialog.button.click()
        assert "your user name and your password" in dialog.error.text()
        assert alice.made == [] and panel.conn is None

    def test_cancel_while_connecting_logs_nobody_in(self, qtbot, panel, alice):
        dialog = LoginDialog(panel)
        qtbot.addWidget(dialog)
        went_on = []
        dialog.connected.connect(lambda: went_on.append(True))
        dialog.open()
        dialog.button.click()
        dialog.cancel.click()
        alice.answer.set()
        qtbot.waitUntil(lambda: len(alice.made) == 1, timeout=5000)
        qtbot.waitUntil(lambda: alice.made[0].close.called, timeout=5000)
        assert went_on == [] and panel.conn is None

    def test_enter_twice_logs_in_once(self, qtbot, panel, alice):
        dialog = LoginDialog(panel)
        qtbot.addWidget(dialog)
        went_on = []
        dialog.connected.connect(lambda: went_on.append(True))
        dialog.open()
        for _ in range(2):
            QTest.keyClick(dialog.password, Qt.Key.Key_Return)
        alice.answer.set()
        qtbot.waitUntil(lambda: bool(went_on), timeout=5000)
        settle(qtbot, panel)
        assert len(alice.made) == 1 and went_on == [True]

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


def run_app(code: str) -> subprocess.CompletedProcess[str]:
    """Start the app in a process of its own, with a plain window in place of napari's;
    ``code`` defines ``act(panel)``, called once it shows."""
    script = (
        "import sys, threading, napari\n"
        "from types import SimpleNamespace\n"
        "from napari.components import ViewerModel\n"
        "from qtpy.QtCore import QTimer\n"
        "from omero_annotate_ai.app import opengl, panel as app\n"
        "from omero_annotate_ai.app.__main__ import main\n"
        + textwrap.dedent(code)
        + "\ndef viewer(**_):\n"
        "    made = ViewerModel()\n"
        "    object.__setattr__(made, 'window', SimpleNamespace(show=lambda: None))\n"
        "    return made\n"
        "def dock(panel, viewer):\n"
        "    viewer.window.show = panel.show\n"
        "    QTimer.singleShot(200, lambda: act(panel))\n"
        "def leave(panel):\n"
        "    panel.shut_down()\n"
        "    QTimer.singleShot(0, panel.close)\n"
        "napari.Viewer, app.dock = viewer, dock\n"
        "opengl.missing_opengl = lambda: ''\n"
        "sys.exit(main([]))\n"
    )
    return subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


class TestTheApp:
    def test_an_error_nobody_expected_does_not_end_it(self):
        """It is told, with details that hold no password."""
        out = run_app(
            f"""
            def fail(password):
                raise RuntimeError("a bug")

            def told(panel):
                print(panel.message.text.text())
                print("details:", panel.message.details)
                leave(panel)

            def act(panel):
                QTimer.singleShot(0, lambda: fail({PASSWORD[::-1]!r}[::-1]))
                QTimer.singleShot(200, lambda: told(panel))
            """
        )
        assert out.returncode == 0, out.stderr
        said, _, details = out.stdout.partition("details:")
        assert "went wrong" in said and "a bug" not in said
        assert "RuntimeError: a bug" in details
        assert PASSWORD not in out.stdout + out.stderr

    def test_a_network_that_is_gone_does_not_keep_it(self):
        """Python itself waits for its worker threads at the end, for ever."""
        out = run_app(
            """
            app.CLOSE_SECONDS = 0.5
            stuck = threading.Event()

            def act(panel):
                for worker in (panel.io, panel.compute):
                    worker.run(stuck.wait, print, print)
                panel.io.run(lambda: print("never"), print, print)
                leave(panel)
            """
        )
        assert out.returncode == 0, out.stderr
        assert out.stdout == ""

    def test_it_fits_on_a_small_screen(self, qtbot):
        window = QWidget()
        qtbot.addWidget(window)
        room = window.screen().availableSize()
        window.resize(room.width() // 2, room.height() // 2)
        window.show()
        panel_module.fit_on_screen(window)
        assert not window.isMaximized()
        window.resize(room.width() + 1, room.height() // 2)
        panel_module.fit_on_screen(window)
        assert window.isMaximized()

    def test_it_loads_no_model_library(self):
        code = (
            "import sys\n"
            "import omero_annotate_ai.app.panel, omero_annotate_ai.app.step_label\n"
            "import omero_annotate_ai.app.step_run, omero_annotate_ai.app.step_train\n"
            "heavy = {'torch', 'micro_sam', 'cellpose', 'stardist', 'tensorflow'}\n"
            "print(sorted(heavy & set(sys.modules)))\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert out.stdout.strip() == "[]"

    def test_it_checks_servers_and_logs_no_session_key(self, qapp, monkeypatch):
        import napari

        from omero_annotate_ai.app import __main__, opengl

        gateway = logging.getLogger("omero.gateway")
        monkeypatch.setattr(gateway, "level", logging.NOTSET)  # put back afterwards
        monkeypatch.setattr(certificates, "_required", False)
        monkeypatch.setattr(sys, "excepthook", sys.excepthook)
        monkeypatch.setattr(opengl, "missing_opengl", lambda: "")
        monkeypatch.setattr(napari, "Viewer", Mock())
        # With calls unfinished the app leaves by os._exit, and pytest with it.
        monkeypatch.setattr(panel_module, "Panel", lambda _: Mock(unfinished=False))
        monkeypatch.setattr(panel_module, "dock", Mock())
        monkeypatch.setattr(panel_module, "fit_on_screen", Mock())
        monkeypatch.setattr(type(qapp), "exec", lambda *a: 0)
        assert __main__.main([]) == 0
        assert not gateway.isEnabledFor(logging.INFO)  # it logs the key at INFO
        assert certificates._required

    def test_it_is_also_a_widget_in_a_napari_that_is_open(
        self, qtbot, tmp_path, monkeypatch
    ):
        """What napari's Plugins menu makes: the same panel, and what is open there
        stays. (Through the menu itself: ``test_app_canvas.py``.)"""
        from napari.components import ViewerModel

        monkeypatch.setenv("OMERO_ANNOTATE_AI_HOME", str(tmp_path))
        monkeypatch.setattr(certificates, "_required", False)
        viewer = ViewerModel()
        viewer.add_image(np.zeros((8, 8)), name="my own")
        panel = panel_module.InNapari(viewer)
        qtbot.addWidget(panel)
        try:
            assert panel.at == "images" and panel.home == tmp_path
            assert certificates._required
            panel.use_set(local_set(tmp_path, done=0))
            panel.go_to("label")
            qtbot.waitUntil(lambda: panel.viewer.labels is not None, timeout=20000)
            panel.go_to("images")
            assert [layer.name for layer in viewer.layers] == ["my own"]
        finally:
            panel.shut_down()
