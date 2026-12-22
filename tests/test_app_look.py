"""The look of the app's panel: its colours and napari's icons."""

from __future__ import annotations

import re

import pytest

pytest.importorskip("napari")

from qtpy.QtGui import QColor  # noqa: E402
from qtpy.QtWidgets import QLabel, QPushButton, QWidget  # noqa: E402

from omero_annotate_ai.app import look, parts  # noqa: E402
from omero_annotate_ai.app.panel import STEPS  # noqa: E402

pytestmark = pytest.mark.napari


def contrast(a: str, b: str) -> float:
    """As WCAG counts it: 4.5 and more can be read."""

    def light(colour: str) -> float:
        parts = [x / 255 for x in QColor(colour).getRgb()[:3]]
        r, g, b = (
            x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in parts
        )
        return 0.2126 * r + 0.7152 * g + 0.0722 * b

    high, low = sorted((light(a), light(b)), reverse=True)
    return (high + 0.05) / (low + 0.05)


class TestColours:
    def test_every_step_has_one_that_white_text_can_be_read_on(self):
        assert list(look.STEP_COLOURS) == [name for name, _ in STEPS]
        assert len(set(look.STEP_COLOURS.values())) == len(STEPS)
        for name, colour in look.STEP_COLOURS.items():
            assert contrast(colour, look.ON_COLOUR) >= 4.5, name

    @pytest.mark.parametrize("theme", ["dark", "light"])
    def test_the_style_is_made_for_each_theme(self, qapp, theme, monkeypatch):
        from napari.settings import get_settings

        monkeypatch.setattr(get_settings().appearance, "theme", theme)
        widget = QWidget()
        for name, colour in look.STEP_COLOURS.items():
            sheet = look.style(name)
            widget.setStyleSheet(sheet)  # Qt warns about one it cannot read
            assert (
                f'QWidget[role="body"] {{ border-left: 3px solid {colour}; }}' in sheet
            )
            assert not re.search(r"\{[a-z_]+\}", sheet)  # a name that was not filled in


class TestIcons:
    def test_one_that_napari_does_not_have_is_an_error(self, qapp):
        """Not a button without its picture: a napari that renames one fails the tests
        of the step that uses it."""
        assert not parts.tool("Click", "select", print).icon().isNull()
        with pytest.raises(ValueError):
            parts.button("Save", print, "no such icon")

    def test_a_filled_button_has_a_white_one(self, qapp):
        button = parts.button("Save", print, "check")
        dark = button.icon().pixmap(16, 16).toImage()
        parts.fill(button, True)
        white = button.icon().pixmap(16, 16).toImage()
        assert dark != white
        colours = {
            white.pixelColor(x, y).name()
            for x in range(white.width())
            for y in range(white.height())
            if white.pixelColor(x, y).alpha() == 255
        }
        assert colours == {look.ON_COLOUR}

    def test_a_tool_is_one_of_several(self, qapp):
        tool = parts.tool("Box", "rectangle", print)
        assert tool.isCheckable() and tool.text() == "Box"
        assert not isinstance(tool, QPushButton)


def words(widget: QWidget) -> list[str]:
    return [label.text() for label in widget.findChildren(QLabel) if label.text()]


class TestWhatHelps:
    def test_a_hint_with_the_keys_that_help(self, qtbot):
        hint = parts.Hint("Click on an object.")
        qtbot.addWidget(hint)
        hint.show()
        hint.set_keys((("Shift+click", "add to it"), ("Del", "remove it")))
        assert hint.text() == "Click on an object."
        assert words(hint)[1:] == ["Shift+click", "add to it", "Del", "remove it"]
        hint.set_keys((("M", "next object"),))
        qtbot.waitUntil(lambda: words(hint)[1:] == ["M", "next object"])

    def test_a_hint_without_words_is_not_there(self, qtbot):
        hint = parts.Hint()
        qtbot.addWidget(hint)
        assert hint.isHidden()
        hint.setText("Reading the training set")
        assert not hint.isHidden()
        hint.hide()  # by the step: not shown again by other words
        hint.setText("36 images with labels")
        assert hint.isHidden() and hint.text() == "36 images with labels"
        hint.setText("")
        assert hint.isHidden()

    def test_chips_name_what_a_colour_means(self, qtbot):
        chips = parts.chips(("Found", "good"), ("Missed", "bad"), ("Extra", "warn"))
        qtbot.addWidget(chips)
        kinds = [chip.property("kind") for chip in chips.findChildren(QLabel)]
        assert (words(chips), kinds) == (
            ["Found", "Missed", "Extra"],
            ["good", "bad", "warn"],
        )
