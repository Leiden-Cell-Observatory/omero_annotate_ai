"""The dialog *For publication*: title, authors, licence and names, by choice."""

import pytest

pytest.importorskip("qtpy")

from bioimage_annotation_schema import datamodel as bas  # noqa: E402

from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.publish import PublishDialog  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402
from tests.fakes import annotate, create_set, omero_set, reopen  # noqa: E402

pytestmark = pytest.mark.napari


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow(home=tmp_path / "home", models=ModelWorkers(prefix=lambda _: None))
    qtbot.addWidget(win)
    yield win
    win.close()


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
