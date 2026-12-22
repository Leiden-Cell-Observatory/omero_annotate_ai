"""The overview of a set: conditions, people, claims and what one may do."""

import time
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qtpy")

from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QLabel, QProgressBar, QPushButton, QWidget  # noqa: E402

from omero_annotate_ai import claims, rows  # noqa: E402
from omero_annotate_ai.annotators import ScriptedAnnotator  # noqa: E402
from omero_annotate_ai.app import overview  # noqa: E402
from omero_annotate_ai.app.labels import NameLabel  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.overview import OverviewPage, access_words  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.forms import NewSetForm, Planes  # noqa: E402
from omero_annotate_ai.omero import model_files  # noqa: E402
from omero_annotate_ai.omero.omero_utils import SetAccess  # noqa: E402
from omero_annotate_ai.processing.model_record import ModelInfo  # noqa: E402
from omero_annotate_ai.rows import rows_to_frame  # noqa: E402
from tests import fakes  # noqa: E402
from tests.fakes import (  # noqa: E402
    FakeImageSource,
    annotate,
    create_set,
    image_mask,
    omero_set,
    reopen,
)
from tests.layouts import SIZES, cut_off, letters  # noqa: E402

pytestmark = pytest.mark.napari


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow(home=tmp_path / "home", models=ModelWorkers(prefix=lambda _: None))
    qtbot.addWidget(win)
    win.asked = []
    win.annotate = lambda ts, **kwargs: win.asked.append(kwargs)
    yield win
    win.close()


def draw(ts, keys):
    """Outline exactly these images, one session."""
    session = ts.start_session(ids=keys)
    batch = session.next_batch()
    masks = ScriptedAnnotator(image_mask).annotate(batch)
    session.commit(batch, masks)
    session.finish()


@pytest.fixture
def shared(tmp_path, monkeypatch):
    """Anna's set of 9 images in 3 conditions, opened by Ben on his computer.

    Anna outlined the DMSO images (0-2), Ben those of the drug (3-5)."""
    host = ["anna-pc"]
    monkeypatch.setattr(claims, "host_id", lambda: host[0])
    # A table that has the object counts, as those of projected sets do.
    monkeypatch.setattr(fakes, "new_table_frame", rows_to_frame)
    config, source, omero = omero_set(tmp_path, n_images=9)
    omero.owner = "anna"
    ts = create_set(config, source, omero, tmp_path / "a")
    ts.conn = omero.conn("anna")
    for i, row in enumerate(ts.rows):
        row.well = f"A{i + 1}"
        row.well_metadata = {"drug": ("DMSO", "Nutlin", "Taxol")[i // 3]}
    ts.write_table(ts.rows)
    ts.save_local_table()
    keys = [r.annotation_id for r in ts.rows]
    draw(ts, keys[:3])
    host[0] = "ben-pc"
    ben = reopen(ts, source, omero, user="ben", home=tmp_path / "b")
    draw(ben, keys[3:6])
    return SimpleNamespace(
        anna=ts, ben=ben, keys=keys, omero=omero, source=source, home=tmp_path
    )


def claim(ts, key, by, hours_ago=0.5):
    at = (datetime.now(UTC) - timedelta(hours=hours_ago)).isoformat()
    ts.update_cells([key], lambda row: {"claimed_by": by, "claimed_at": at})


def shown(qtbot, window, ts) -> OverviewPage:
    window.overview(ts)
    page = window.page
    qtbot.waitUntil(lambda: page.facts is not None, timeout=5000)
    return page


def lines(table) -> list[str]:
    """The visible text of a table, one string per row."""
    from qtpy.QtWidgets import QLabel

    grid, found = table.grid, []
    for row in range(grid.rowCount()):
        items = [grid.itemAtPosition(row, c) for c in range(grid.columnCount())]
        cells = [i.widget() for i in items if i is not None]
        words = [w.text() for w in dict.fromkeys(cells) if isinstance(w, QLabel)]
        text = " | ".join(t for t in words if t)
        if text:
            found.append(text)
    return found


def button(table, text):
    from qtpy.QtWidgets import QPushButton

    return [
        b
        for b in table.findChildren(QPushButton)
        if b.text() == text and not b.isHidden()
    ]


class TestConditions:
    def test_images_objects_and_people_per_condition(self, qtbot, window, shared):
        page = shown(qtbot, window, shared.ben)
        assert page.summary.text() == "6 of 9 images outlined, 6 objects"
        assert page.key.currentText() == "drug"
        assert lines(page.conditions) == [
            "DMSO | 3 of 3 images | 3 objects | anna 3",
            "Nutlin | 3 of 3 images | 3 objects | ben (you) 3",
            "Taxol | 0 of 3 images",
        ]

    @pytest.fixture
    def uncounted(self, tmp_path):
        """Maria's outlines as Ben's computer sees them: an ordinary table does not
        hold the number of objects."""
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "maria")
        annotate(ts, limit=None)
        ben = reopen(ts, source, omero, user="ben", home=tmp_path / "ben")
        assert {r.n_objects for r in ben.rows} == {None}
        return ben

    def test_objects_a_table_does_not_tell_are_counted_meanwhile(
        self, qtbot, window, uncounted
    ):
        assert [r.n_objects for r in overview.read(uncounted).rows] == [None] * 3
        page = shown(qtbot, window, uncounted)
        qtbot.waitUntil(lambda: "3 objects" in page.summary.text(), timeout=5000)
        assert "3 objects" in lines(page.people)[0]
        page = shown(qtbot, window, uncounted)  # known from now on
        assert "3 objects" in page.summary.text()

    def test_counting_stops_when_the_page_is_left(self, qtbot, window, uncounted):
        shown(qtbot, window, uncounted)
        with qtbot.capture_exceptions() as errors:
            window.show_page(QWidget())
            window.io.run(lambda: None, lambda _: None, print).result(5)
            qtbot.wait(20)
        assert errors == []

    def test_outlines_that_are_gone_stay_uncounted(self, qtbot, window, uncounted):
        uncounted.omero_writes.labels.clear()
        page = shown(qtbot, window, uncounted)
        qtbot.wait(100)
        assert "objects not counted" in page.summary.text()
        # Read again: tried again, but nothing is drawn for it.
        bars = page.conditions.findChildren(QProgressBar)
        page.refresh()
        qtbot.waitUntil(lambda: not page._reading, timeout=5000)
        qtbot.wait(100)
        assert page.conditions.findChildren(QProgressBar) == bars

    def test_a_set_without_wells_shows_one_line(self, qtbot, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        page = shown(
            qtbot, window, create_set(config, source, omero, tmp_path / "home")
        )
        assert lines(page.conditions) == ["All images | 0 of 3 images"]
        assert page.key.isHidden()

    def test_names_are_shown_as_typed(self, qtbot, window, tmp_path):
        """Not as HTML, and one long name does not widen the window."""
        config, source, omero = omero_set(tmp_path, n_images=4)
        config.name = long = "organoids_" * 20
        ts = create_set(config, source, omero, tmp_path / "home")
        for i, row in enumerate(ts.rows):
            row.well_metadata = {"drug": ("<b>5 uM</b>", long)[i % 2]}
        window.resize(1240, 800)
        window.show()
        page = shown(qtbot, window, ts)
        qtbot.wait(50)
        assert window.width() == 1240
        assert page.width() <= 1240
        names = page.findChildren(NameLabel)
        assert {long, "<b>5 uM</b>"} <= {n.text() for n in names}
        plain = Qt.TextFormat.PlainText
        assert {n.textFormat() for n in names} == {plain}
        for label in (page.news, page.warning, window.message.text):
            assert label.textFormat() == plain

    def test_the_heading_is_the_word_of_the_plate(self, qtbot, window, shared):
        def words(ts):
            labels = shown(qtbot, window, ts).findChildren(QLabel)
            return {w.text() for w in labels} & {"Images by", "drug", "Conditions"}

        assert words(shared.ben) == {"Images by"}  # by drug or well: a choice
        assert window.page.key.currentText() == "drug"
        for row in shared.ben.rows:
            row.well = ""
        assert words(shared.ben) == {"drug"}

    def test_a_large_plate_is_shown_quickly(self, qtbot, window, tmp_path):
        """384 wells with 9 outlined images each took seconds, every minute again."""
        config, source, omero = omero_set(tmp_path, n_images=1)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        ts.rows = [
            ts.rows[0].model_copy(
                update={
                    "annotation_id": f"{well}_{field}",
                    "well": f"{'ABCDEFGHIJKLMNOP'[well // 24]}{well % 24 + 1}",
                    "processed": True,
                    "n_objects": 5,
                }
            )
            for well in range(384)
            for field in range(9)
        ]
        page = shown(qtbot, window, ts)
        calls = []
        real = rows.condition
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(rows, "condition", lambda *a: (calls.append(1), real(*a))[1])
            page._show()
            assert len(calls) < 10 * len(ts.rows)
            calls.clear()
            qtbot.waitUntil(  # those of the first drawing are deleted later
                lambda: len(page.conditions.findChildren(QProgressBar)) == 384
            )
            bars = page.conditions.findChildren(QProgressBar)
            page.refresh()
            qtbot.waitUntil(lambda: not page._reading, timeout=5000)
            # Nothing new: one pass for the summary, and the same bars.
            assert len(calls) <= len(ts.rows)
            assert page.conditions.findChildren(QProgressBar) == bars


class TestParts:
    """Timepoints or patches of an image are not images."""

    @pytest.fixture
    def movie(self, tmp_path):
        source = FakeImageSource(
            {i: np.full((4, 1, 1, 16, 16), i, np.uint16) for i in (1, 2, 3)}
        )
        form = NewSetForm(
            name="movie",
            container_type="dataset",
            container_ids=[1],
            timepoints=Planes("all"),
            counts={"training": 3},
        )
        _, _, omero = omero_set(tmp_path)
        return create_set(form.to_config(), source, omero, tmp_path / "home")

    def test_are_counted_as_parts(self, qtbot, window, movie):
        annotate(movie, limit=2)
        page = shown(qtbot, window, movie)
        assert page.summary.text() == "2 of 12 parts of 3 images outlined, 2 objects"
        assert "2 of 12 parts" in lines(page.conditions)[0]
        assert "2 parts outlined" in lines(page.people)[0]
        shown_lines = [*lines(page.conditions), *lines(page.people)]
        assert "image" not in "\n".join(shown_lines).replace("All images", "")

    def test_one_part_of_each_image_is_an_image(self, qtbot, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "home")
        assert "0 of 3 images outlined" in shown(qtbot, window, ts).summary.text()

    def test_wells_of_several_plates_share_a_line_and_that_is_said(
        self, qtbot, window, shared
    ):
        """A set's rows do not know their plate."""
        said = "Wells with the same name on different plates are counted together."
        page = shown(qtbot, window, shared.ben)
        page.key.setCurrentText("well")
        assert said not in lines(page.conditions)
        shared.ben._config.omero.container_type = "plate"
        shared.ben._config.omero.container_ids = [1, 2]
        page = shown(qtbot, window, shared.ben)
        assert said not in lines(page.conditions)  # by drug it does not matter
        page.key.setCurrentText("well")
        assert lines(page.conditions)[-1] == said


class TestReadingAgain:
    def test_goes_on_after_a_failure_and_says_how_old_the_counts_are(
        self, qtbot, window, tmp_path
    ):
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "home")
        page = shown(qtbot, window, ts)

        def again():
            page.refresh()
            qtbot.waitUntil(lambda: not page._reading, timeout=5000)

        for _ in range(2):
            omero.fail = {"read": omero.calls["read"] + 1}
            again()
            assert page.timer.isActive()
            assert page.old.text().startswith("The set could not be read again.")
            assert "today" in page.old.text()
            assert "0 of 3 images" in page.summary.text()
            window.say(window.message.text.text() and "seen")
        assert window.message.text.text() == "seen"  # told once
        again()
        assert page.old.isHidden()

    def test_a_first_reading_that_fails_is_tried_again(self, qtbot, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "home")
        omero.fail = {"read": omero.calls.get("read", 0) + 1}
        window.overview(ts)
        page = window.page
        qtbot.waitUntil(lambda: "could not be" in page.summary.text(), timeout=5000)
        assert page.timer.isActive()

    def test_a_claim_made_meanwhile_shows_while_a_button_has_the_focus(
        self, qtbot, window, shared
    ):
        claim(shared.ben, shared.keys[6], "9@ben/microscope-pc")
        window.show()
        page = shown(qtbot, window, shared.ben)
        # In a visible window Qt shows a new button in the next round of events.
        qtbot.waitUntil(lambda: bool(button(page.people, "Free this image")))
        button(page.people, "Free this image")[0].setFocus()
        claim(shared.anna, shared.keys[7], "9@anna/anna-pc")
        page.refresh()
        qtbot.waitUntil(
            lambda: "Nobody else gets this image" in "\n".join(lines(page.people)),
            timeout=5000,
        )


class TestPeople:
    def test_who_did_what(self, qtbot, window, shared):
        page = shown(qtbot, window, shared.ben)
        assert lines(page.people) == [
            "anna | 3 images outlined | 3 objects | just now",
            "ben (you) | 3 images outlined | 3 objects | just now",
        ]

    def test_a_colleagues_live_claim_is_explained_not_freed(
        self, qtbot, window, shared
    ):
        claim(shared.anna, shared.keys[6], "9@anna/anna-pc")
        page = shown(qtbot, window, shared.ben)
        text = "\n".join(lines(page.people))
        assert "working on 1 image" in text
        assert "Nobody else gets this image now" in text
        assert not button(page.people, "Free this image")
        page.free_images("anna")  # also not by calling it
        qtbot.waitUntil(lambda: bool(window.message.text.text()), timeout=5000)
        assert "nothing was freed" in window.message.text.text()
        frame = shared.omero.tables[shared.ben.table_id]
        assert "9@anna/anna-pc" in list(frame["claimed_by"])

    def test_images_left_open_can_be_freed(self, qtbot, window, shared):
        for key in shared.keys[6:8]:
            claim(shared.anna, key, "9@anna/anna-pc", hours_ago=30)
        page = shown(qtbot, window, shared.ben)
        assert "2 images left open more than 6 hours ago" in "\n".join(
            lines(page.people)
        )
        (free,) = button(page.people, "Free these images")
        free.click()
        qtbot.waitUntil(
            lambda: "left open" not in "\n".join(lines(page.people)), timeout=5000
        )
        assert window.message.text.text() == "2 images can be outlined again."
        assert set(shared.omero.tables[shared.ben.table_id]["claimed_by"]) == {""}

    def test_my_own_images_on_another_computer_can_be_freed(
        self, qtbot, window, shared
    ):
        for key in shared.keys[6:]:
            claim(shared.ben, key, "9@ben/microscope-pc")
        page = shown(qtbot, window, shared.ben)
        assert page.outline.isHidden()  # they block him here
        (free,) = button(page.people, "Free these images")
        free.click()
        qtbot.waitUntil(lambda: not page.outline.isHidden(), timeout=5000)


class TestNextStep:
    def test_the_review_of_others_leaves_out_mine_and_excluded(
        self, qtbot, window, shared
    ):
        session = shared.anna.start_session(ids=[shared.keys[6]])
        batch = session.next_batch()
        session.exclude(batch, [shared.keys[6]])
        session.finish()
        page = shown(qtbot, window, shared.ben)
        assert page.check_others.text() == "Check outlines of others (3)"
        page.check_others.click()
        assert window.asked == [{"review": True, "ids": shared.keys[:3]}]

    def test_what_somebody_checked_is_not_asked_again(self, qtbot, window, shared):
        page = shown(qtbot, window, shared.ben)
        first, *others = page.others_images()
        shared.ben.mark_checked([first])
        page.refresh()
        qtbot.waitUntil(lambda: page.others_images() == others, timeout=5000)

    def test_outlines_of_a_model_nobody_checked_are_counted(
        self, qtbot, window, shared
    ):
        published = shared.omero.read_config(None, shared.ben.table_id)
        for session in (published.sessions[0], shared.ben._config.sessions[0]):
            session.tool = "Cellpose 4.2"
        shared.omero.config_text[shared.ben.table_id] = published.to_yaml()
        page = shown(qtbot, window, shared.ben)
        n = page.facts.unchecked
        assert n and page.summary.text().endswith(f", {n} not checked")

    def test_alone_there_is_nobody_to_check(self, qtbot, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        ts = create_set(config, source, omero, tmp_path / "a")
        annotate(ts, limit=None)
        page = shown(qtbot, window, ts)
        assert page.check_others.isHidden() and page.outline.isHidden()
        page.check_all.click()
        assert window.asked == [{"review": True}]

    def test_other_pages_show_when_the_window_has_them(
        self, qtbot, window, shared, monkeypatch
    ):
        monkeypatch.delattr(MainWindow, "train")
        assert "train" not in shown(qtbot, window, shared.ben).elsewhere
        opened = []
        window.train = opened.append
        page = shown(qtbot, window, shared.anna)
        page.elsewhere["train"].click()
        assert opened == [shared.anna]

    def test_explore_and_back(self, qtbot, window, shared):
        page = shown(qtbot, window, shared.anna)
        page.elsewhere["explore"].click()
        page = window.page
        qtbot.waitUntil(lambda: "6 outlined" in page.summary.text(), timeout=5000)
        page.show_view(objects=True)
        window.overview(page.ts)
        assert isinstance(window.page, OverviewPage)


def filled(page) -> list[str]:
    """What the filled buttons on the page say."""
    buttons = page.findChildren(QPushButton)
    return [
        b.text() for b in buttons if b.property("primary") == "true" and b.isVisible()
    ]


class TestEverythingOutlined:
    """The filled button is the next step, also when nothing is left to outline."""

    @pytest.fixture
    def outlined(self, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        config.storage = "local"
        ts = create_set(config, source, omero, tmp_path / "home")
        window.show()
        annotate(ts, limit=None)
        return ts

    def add_model(self, ts, matched, *, images=5):
        """A model that finds ``matched`` of 91 objects; before training it was 60."""

        def score(found, extra):
            return {"images": images, "truth": 91, "matched": found, "extra": extra}

        record = {"images": [], "scoring": {"untrained": score(60, 20)}}
        created = "2026-12-21T10:00:00+00:00"
        digest = f"{matched:064}"
        info = ModelInfo(
            "Model", None, created, 20, score(matched, 6), None, digest, record
        )
        weights = ts.home / "weights"
        weights.write_text("made up")
        folder = ts.bundle_dir / "models"
        folder.mkdir(exist_ok=True)
        model_files.save_model(folder, weights, info)

    def test_training_comes_next(self, qtbot, window, outlined):
        page = shown(qtbot, window, outlined)
        assert page.outline.isHidden()
        assert filled(page) == ["Train a model"]

    def test_images_to_outline_come_first(self, qtbot, window, shared):
        window.show()
        assert filled(shown(qtbot, window, shared.ben)) == ["Outline images"]

    def test_running_comes_after_a_good_model(self, qtbot, window, outlined):
        self.add_model(outlined, 85)
        page = shown(qtbot, window, outlined)
        assert filled(page) == ["Run on all images"]

    @pytest.mark.parametrize(("matched", "images"), [(30, 5), (0, 5), (85, 0)])
    def test_a_model_that_is_worse_or_untested_is_not_run(
        self, qtbot, window, outlined, matched, images
    ):
        self.add_model(outlined, matched, images=images)
        assert filled(shown(qtbot, window, outlined)) == ["Train a model"]

    def test_outlines_of_a_model_are_looked_at(self, qtbot, window, outlined):
        """There is nothing to train on in a set over all images."""
        own = outlined._config.own_extension()
        outlined._config.extensions["omero_annotate_ai"] = {**own, "outlined_in": 1}
        assert filled(shown(qtbot, window, outlined)) == ["Explore"]

    def test_the_models_not_being_listed_does_not_hide_the_set(
        self, qtbot, window, outlined, monkeypatch
    ):
        def lost(ts):
            raise ConnectionError("gone")

        monkeypatch.setattr(overview, "models_of", lost)
        page = shown(qtbot, window, outlined)
        assert page.summary.text().startswith("3 of 3 images outlined")


class TestSmallWindow:
    @pytest.mark.parametrize(("width", "height", "size"), SIZES)
    def test_every_button_can_be_reached(
        self, qtbot, window, shared, width, height, size
    ):
        claim(shared.anna, shared.keys[8], "9@anna/anna-pc", hours_ago=30)
        frame = shared.omero.tables[shared.ben.table_id]
        frame["well_metadata"] = ['{"drug": "DMSO"}'] * 3 + [
            '{"drug": "Nutlin-3a 10 µM for 24 hours"}'
        ] * 6  # there is a warning, with its button
        ts = reopen(
            shared.anna,
            shared.source,
            shared.omero,
            user="anna",
            home=shared.home / "d",
        )
        with letters(size):
            window.resize(width, height)
            window.show()
            page = shown(qtbot, window, ts)
            qtbot.waitUntil(lambda: page.balance.isVisible(), timeout=5000)
            qtbot.wait(50)
            assert cut_off(window) == []
            assert (window.width(), window.height()) == (width, height)


class TestWhatOneMayDo:
    def test_look_only_is_told_and_offers_nothing_that_fails(
        self, qtbot, window, shared
    ):
        shared.omero.writers = ()
        claim(shared.anna, shared.keys[6], "9@anna/anna-pc", hours_ago=30)
        chris = reopen(
            shared.anna, shared.source, shared.omero, user="chris", home=shared.home
        )
        page = shown(qtbot, window, chris)
        assert page.may.text().startswith("You can look at this set and its outlines")
        assert "belongs to anna" in page.may.text()
        for action in (page.outline, page.check_others, page.check_all, page.note):
            assert action.isHidden()
        assert not button(page.people, "Free this image")

    def test_a_set_opened_only_to_look_at_can_still_be_worked_on(
        self, qtbot, window, shared
    ):
        """Its buttons open it again for work (see ``MainWindow.annotate``)."""
        looked = reopen(
            shared.ben,
            shared.source,
            shared.omero,
            user="ben",
            home=shared.home / "b",
            read_only=True,
        )
        page = shown(qtbot, window, looked)
        assert page.may.text().startswith("Everybody in the OMERO group")
        assert not page.outline.isHidden() and not page.check_all.isHidden()
        assert page.note.isHidden()  # this one writes at once

    def test_opening_goes_to_the_overview_not_to_the_images(
        self, qtbot, window, shared, monkeypatch
    ):
        shared.omero.writers = ()
        window.conn = shared.omero.conn("chris")
        real = type(shared.ben).open

        def opened(ref, conn, *, home, read_only):
            return real(
                ref,
                conn,
                home=home,
                read_only=read_only,
                image_source=shared.source,
                omero_writes=shared.omero,
            )

        monkeypatch.setattr("omero_annotate_ai.trainingset.TrainingSet.open", opened)
        window.open_set(shared.anna.table_id)
        qtbot.waitUntil(lambda: isinstance(window.page, OverviewPage), timeout=5000)
        assert window.asked == []

    @pytest.mark.parametrize(
        ("sharing", "words"),
        [
            ("write", "Everybody in the OMERO group lab can outline"),
            ("look", "Colleagues in the OMERO group lab can look at this set, but not"),
            ("private", "Colleagues in the OMERO group lab cannot see this set"),
        ],
    )
    def test_the_owner_hears_what_colleagues_can_do(self, sharing, words):
        access = SetAccess(True, True, "Anna", "lab", sharing)
        assert access_words(access).startswith(words)

    @pytest.mark.parametrize("source", ["omero", "zarr"])
    def test_another_login_leaves_a_local_set_with_images_on_omero(
        self, qtbot, window, tmp_path, source
    ):
        config, images, omero = omero_set(tmp_path)
        config.storage = "local"
        ts = create_set(config, images, omero, tmp_path / "home")
        ts._config.zarr.uris = ["https://example.org/a.zarr"]
        ts._config.source = source
        page = shown(qtbot, window, ts)
        window.set_connection(omero.conn(), "ben @ fake.omero")
        assert (window.page is page) == (source == "zarr")

    def test_another_login_leaves_the_overview(self, qtbot, window, shared):
        shown(qtbot, window, shared.ben)
        window.set_connection(None, "")
        assert not isinstance(window.page, OverviewPage)


class TestFairComparison:
    def test_conditions_by_different_people_are_named_and_can_be_balanced(
        self, qtbot, window, shared
    ):
        page = shown(qtbot, window, shared.ben)
        assert "Nobody outlined images in both DMSO and Nutlin" in page.warning.text()
        assert page.balance.isHidden()  # no DMSO image is open any more

    def test_the_open_images_of_the_other_condition_come_next(
        self, qtbot, window, shared
    ):
        shared.omero.tables[shared.ben.table_id].loc[0, "processed"] = False
        # three of the drug, two of DMSO: too few to say anything
        shared.ben.rows[0].processed = False
        assert shown(qtbot, window, shared.ben).warning.isHidden()

        frame = shared.omero.tables[shared.ben.table_id]
        frame["well_metadata"] = ['{"drug": "DMSO"}'] * 3 + ['{"drug": "Nutlin"}'] * 6
        frame.loc[0, "processed"] = True
        ben = reopen(
            shared.anna, shared.source, shared.omero, user="ben", home=shared.home / "c"
        )
        anna = reopen(
            shared.anna,
            shared.source,
            shared.omero,
            user="anna",
            home=shared.home / "d",
        )
        assert shown(qtbot, window, ben).balance.isHidden()
        page = shown(qtbot, window, anna)
        assert page.balance.text() == "Outline images of Nutlin next"
        page.balance.click()
        assert window.asked == [{"ids": shared.keys[6:]}]

    def test_a_long_condition_fits_on_the_button(self, qtbot, window, shared):
        frame = shared.omero.tables[shared.ben.table_id]
        name = "R&D " + "x" * 300
        frame["well_metadata"] = ['{"drug": "DMSO"}'] * 3 + [
            f'{{"drug": "{name}"}}'
        ] * 6
        ts = reopen(
            shared.anna,
            shared.source,
            shared.omero,
            user="anna",
            home=shared.home / "d",
        )
        page = shown(qtbot, window, ts)
        text = page.balance.text()
        assert text.startswith("Outline images of R&&D x") and text.endswith("… next")
        assert page.balance.sizeHint().width() < 700


class TestSinceYouWereHere:
    def test_what_the_others_did_and_wrote(self, qtbot, window, shared):
        config = shared.ben.config
        assert shown(qtbot, window, shared.ben).news.isHidden()  # ben was last
        shared.ben.set_session_note(config.sessions[-1].id, "Skipped the blurry ones")
        page = shown(qtbot, window, shared.anna)
        assert page.news.text() == (
            "Since you were here (just now): ben outlined 3 images, and wrote: "
            "“Skipped the blurry ones”"
        )

    def test_a_note_goes_to_ones_own_last_session(
        self, qtbot, window, shared, monkeypatch
    ):
        monkeypatch.setattr(
            overview.QInputDialog, "getText", lambda *a, **k: ("Check A3 please", True)
        )
        page = shown(qtbot, window, shared.anna)
        page.note.click()

        def published():
            config = shared.omero.read_config(None, shared.anna.table_id)
            return [s.note for s in config.sessions]

        qtbot.waitUntil(lambda: published() == ["Check A3 please", None], timeout=5000)


class TestWords:
    def test_when(self):
        now = datetime(2026, 12, 21, 14, 0).astimezone()
        assert overview.when(now - timedelta(seconds=20), now) == "just now"
        assert overview.when(now - timedelta(minutes=30), now) == "30 minutes ago"
        assert overview.when(now - timedelta(hours=5), now) == "today 9:00"
        assert overview.when(now - timedelta(days=1), now) == "yesterday 14:00"
        assert overview.clock(now + timedelta(hours=12), now) == "tomorrow 2:00"
        assert overview.when(now - timedelta(days=9), now) == "12 December"
        assert overview.when(now - timedelta(days=400), now).endswith(" 2025")
        assert overview.when(None) == ""

    def test_times_are_those_of_this_computer(self, monkeypatch):
        """A claim is stored in UTC."""
        monkeypatch.setenv("TZ", "Europe/Amsterdam")
        time.tzset()
        try:
            until = datetime(2026, 7, 1, 23, 30, tzinfo=UTC)
            now = datetime(2026, 7, 1, 23, 0, tzinfo=UTC).astimezone()
            assert overview.clock(until, now) == "today 1:30"
        finally:
            monkeypatch.undo()
            time.tzset()
