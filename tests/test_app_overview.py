"""The overview of a set: conditions, people, claims and what one may do."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest

pytest.importorskip("qtpy")

from qtpy.QtWidgets import QWidget  # noqa: E402

from omero_annotate_ai import claims  # noqa: E402
from omero_annotate_ai.annotators import ScriptedAnnotator  # noqa: E402
from omero_annotate_ai.app import overview  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.overview import OverviewPage, access_words  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from omero_annotate_ai.omero.omero_utils import SetAccess  # noqa: E402
from omero_annotate_ai.rows import rows_to_frame  # noqa: E402
from tests import fakes  # noqa: E402
from tests.fakes import (  # noqa: E402
    annotate,
    create_set,
    image_mask,
    omero_set,
    reopen,
)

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
        assert page.summary.text() == "6 of 9 images done, 6 objects"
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

    def test_a_set_without_wells_shows_one_line(self, qtbot, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        page = shown(
            qtbot, window, create_set(config, source, omero, tmp_path / "home")
        )
        assert lines(page.conditions) == ["All images | 0 of 3 images"]
        assert page.key.isHidden()


class TestPeople:
    def test_who_did_what(self, qtbot, window, shared):
        page = shown(qtbot, window, shared.ben)
        assert lines(page.people) == [
            "anna | 3 images done | 3 objects | just now",
            "ben (you) | 3 images done | 3 objects | just now",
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
        qtbot.waitUntil(lambda: "6 done" in page.summary.text(), timeout=5000)
        page.show_view(objects=True)
        window.overview(page.ts)
        assert isinstance(window.page, OverviewPage)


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
