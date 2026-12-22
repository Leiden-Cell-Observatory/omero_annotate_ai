"""The dialog *For publication*: title, authors, licence and names, by choice, and the
copy for others."""

import errno

import pytest

pytest.importorskip("qtpy")

from bioimage_annotation_schema import datamodel as bas  # noqa: E402

from omero_annotate_ai.app import publish  # noqa: E402
from omero_annotate_ai.app.publish import PublishDialog  # noqa: E402
from tests.fakes import annotate, create_set, omero_set, reopen  # noqa: E402
from tests.layouts import SIZES, cut_off, letters, wait_end  # noqa: E402

pytestmark = pytest.mark.napari


@pytest.fixture
def omero_ts(tmp_path):
    config, source, omero = omero_set(tmp_path)
    ts = create_set(config, source, omero, tmp_path / "home")
    ts.conn = omero.conn("aexample")
    annotate(ts, limit=1)
    ts.open_anew = lambda: reopen(ts, source, omero, home=tmp_path / "other")
    return ts


def fill(person, first, last, orcid=""):
    person.first.setText(first)
    person.last.setText(last)
    person.orcid.setText(orcid)


class TestPublishDialog:
    def test_everything_is_kept_with_the_set(self, qtbot, window, omero_ts):
        dialog = PublishDialog(window, omero_ts)
        dialog.title.setText("Nuclei of made-up cells")
        dialog.description.setPlainText("Two compounds, one day.")
        dialog.criteria.setPlainText("Whole nuclei only.")
        fill(dialog.authors[0], "Ada", "Example", "0000-0000-0000-000x")
        dialog.one_more_author()
        fill(dialog.authors[1], "Bo", "Test")
        dialog.licence.setCurrentIndex(dialog.licence.findData("CC0-1.0"))
        fill(dialog.me, "Ada", "Example")
        dialog.notes.setChecked(True)
        with qtbot.waitSignal(dialog.accepted, timeout=5000):
            dialog.save()
        ts = omero_ts.open_anew()
        config = ts.config
        assert config.study.title == "Nuclei of made-up cells"
        assert config.description == "Two compounds, one day."
        assert config.methodology.criteria == "Whole nuclei only."
        assert [(p.last_name, p.orcid) for p in config.authors] == [
            ("Example", "https://orcid.org/0000-0000-0000-000X"),
            ("Test", None),
        ]
        assert config.license == "CC0-1.0"
        publish = config.own_extension()["publish"]
        assert publish["people"]["aexample"]["last_name"] == "Example"
        assert publish["notes"] is True
        # and shown again
        again = PublishDialog(window, omero_ts)
        assert again.licence.currentData() == "CC0-1.0"
        assert again.me.first.text() == "Ada"
        assert len(again.authors) == 2

    def test_nothing_is_chosen_for_the_person(self, qtbot, window, omero_ts):
        dialog = PublishDialog(window, omero_ts)
        assert dialog.licence.currentText() == "Not chosen yet"
        assert not dialog.notes.isChecked()
        with qtbot.waitSignal(dialog.accepted, timeout=5000):
            dialog.save()
        config = omero_ts.config
        assert (config.license, config.study, config.authors) == (None, None, [])
        assert "publish" not in config.own_extension()
        assert omero_ts.open_anew().config.methodology.criteria == ""  # can be read

    def test_what_other_programs_wrote_about_a_person_stays(
        self, qtbot, window, omero_ts
    ):
        omero_ts.describe(
            authors=[
                bas.Person(first_name="Ada", last_name="Example", roles=["author"])
            ],
        )
        dialog = PublishDialog(window, omero_ts)
        with qtbot.waitSignal(dialog.accepted, timeout=5000):
            dialog.save()
        assert omero_ts.config.authors[0].roles == ["author"]

    def test_what_a_colleague_filled_in_meanwhile_stays(self, qtbot, window, omero_ts):
        dialog = PublishDialog(window, omero_ts)
        theirs = omero_ts.open_anew()
        theirs.describe(license="CC0-1.0", description="Two compounds.")
        theirs.share_notes(True)
        dialog.criteria.setPlainText("Whole nuclei only.")
        with qtbot.waitSignal(dialog.accepted, timeout=5000):
            dialog.save()
        config = omero_ts.omero_writes.read_config(None, omero_ts.table_id)
        assert (config.license, config.description) == ("CC0-1.0", "Two compounds.")
        assert config.methodology.criteria == "Whole nuclei only."
        assert config.own_extension()["publish"]["notes"] is True

    @pytest.mark.parametrize(
        ("person", "words"),
        [
            (("Ada", "", ""), "first and a last name"),
            (("Ada", "Example", "12-34"), "ORCID of Ada Example"),
        ],
    )
    def test_an_incomplete_person_is_said(self, qtbot, window, omero_ts, person, words):
        dialog = PublishDialog(window, omero_ts)
        fill(dialog.authors[0], *person)
        dialog.save()
        assert words in dialog.error.text()
        assert dialog.button.isEnabled()
        assert not omero_ts.config.authors


def choose_licence(dialog):
    dialog.licence.setCurrentIndex(dialog.licence.findData("CC-BY-4.0"))


def make_copy(qtbot, window, ts):
    """Save the dialog with a licence and *make the copy*; returns its folder."""
    dialog = PublishDialog(window, ts)
    choose_licence(dialog)
    dialog.copy.click()
    qtbot.waitUntil(lambda: window.job is not None, timeout=5000)
    return ts.shared_dir()


class TestCopyForOthers:
    def test_what_is_missing_is_said_before(self, window, omero_ts):
        dialog = PublishDialog(window, omero_ts)
        assert "Choose a licence first" in dialog.missing.text()
        assert "no authors yet" in dialog.missing.text()
        assert not dialog.copy.isEnabled()
        choose_licence(dialog)
        assert "licence" not in dialog.missing.text()
        assert "no authors yet" in dialog.missing.text()
        assert dialog.copy.isEnabled()  # without authors it is of use, too
        fill(dialog.authors[0], "Ada", "Example")
        assert dialog.missing.isHidden()

    def test_a_set_without_outlines_has_nothing_to_copy(self, window, tmp_path):
        config, source, omero = omero_set(tmp_path)
        dialog = PublishDialog(
            window, create_set(config, source, omero, tmp_path / "home")
        )
        choose_licence(dialog)
        assert "Nothing is outlined yet" in dialog.missing.text()
        assert not dialog.copy.isEnabled()

    def test_makes_it_in_the_background_and_says_where(
        self, qtbot, window, omero_ts, monkeypatch
    ):
        annotate(omero_ts, limit=2)
        outlined = sum(r.processed for r in omero_ts.units())
        opened = []
        monkeypatch.setattr(publish, "open_folder", opened.append)
        folder = make_copy(qtbot, window, omero_ts)
        assert "for others" in window.job.words()
        wait_end(qtbot, window)
        said = window.message.text.text()
        assert f"The copy for others is in {folder}: {outlined} images" in said
        window.message.action.click()
        assert opened == [folder]
        assert (folder / "ro-crate-metadata.json").exists()
        assert (folder / "history.csv").exists()
        assert len(list(folder.rglob("*.tif"))) == 2 * outlined
        for file in (f for f in folder.rglob("*") if f.suffix in {".csv", ".yaml"}):
            assert "aexample" not in file.read_text("utf-8")

    def test_a_stopped_copy_is_not_for_sharing(self, qtbot, window, omero_ts):
        annotate(omero_ts, limit=2)
        make_copy(qtbot, window, omero_ts)
        window.job.stop()
        wait_end(qtbot, window)
        assert "Stopped after 1 of 3 images" in window.message.text.text()
        assert "make it again before you share it" in window.message.text.text()
        assert not (omero_ts.shared_dir() / "ro-crate-metadata.json").exists()

    def test_a_full_disk_is_said(self, qtbot, window, omero_ts, monkeypatch):
        def full(*_):
            raise OSError(errno.ENOSPC, "No space left on device")

        monkeypatch.setattr("omero_annotate_ai.sharing.write_tiff", full)
        make_copy(qtbot, window, omero_ts)
        wait_end(qtbot, window)
        assert "The disk is full" in window.message.text.text()

    def test_one_job_at_a_time(self, qtbot, window, omero_ts):
        annotate(omero_ts, limit=2)
        make_copy(qtbot, window, omero_ts)
        first = window.job
        dialog = PublishDialog(window, omero_ts)
        with qtbot.waitSignal(dialog.accepted, timeout=5000):
            dialog.copy.click()
        assert window.job in (first, None)
        assert "Wait until that is done" in window.message.text.text()
        wait_end(qtbot, window)


class TestSmallWindow:
    @pytest.mark.parametrize(("width", "height", "size"), SIZES)
    def test_everything_can_be_reached(
        self, qtbot, window, omero_ts, width, height, size
    ):
        with letters(size):
            window.resize(width, height)
            window.show()
            dialog = PublishDialog(window, omero_ts)
            dialog.show()
            for _ in range(8):
                dialog.one_more_author()
            qtbot.wait(20)
            assert cut_off(dialog) == []
            assert dialog.height() <= height
            assert dialog.scroll.geometry().bottom() < dialog.missing.y()
            dialog.reject()


class TestOverview:
    def test_the_link_is_for_those_who_may_change_the_set(
        self, qtbot, window, omero_ts
    ):
        window.overview(omero_ts)
        page = window.page
        qtbot.waitUntil(lambda: page.facts is not None, timeout=5000)
        assert not page.publish.isHidden()
        page.publish.click()
        dialog = window.findChild(PublishDialog)
        assert dialog.isVisible() or dialog.isModal()
        dialog.reject()
