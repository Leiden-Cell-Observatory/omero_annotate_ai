# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
# (conda's PyQt6 ships no type stubs, so Qt classes are unknown to pyright.)
"""How the annotate screen looks: its bars, what floats over the image, and the keys.

:class:`AnnotateView` makes the parts and puts them in place; what they do is up to
:class:`~omero_annotate_ai.app.annotate_page.AnnotatePage`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, NamedTuple

from qtpy.QtCore import QPoint, QSize, Qt
from qtpy.QtGui import QColor, QFont, QFontMetrics, QIcon, QPainter
from qtpy.QtWidgets import (
    QButtonGroup,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMenu,
    QPushButton,
    QStyle,
    QStyleOptionButton,
    QStylePainter,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from . import theme
from .canvas import Canvas, Tool
from .labels import NameLabel, plain, wrapped
from .page import Page

Action = Callable[[], Any]


class Key(NamedTuple):
    """A key of the page: as the overview names it, and what it does there."""

    name: str
    what: str
    press: tuple[str, ...] = ()
    """As Qt names it. Empty: handled by the canvas."""
    do: str = ""
    """The method of the page."""
    given: tuple[Any, ...] = ()
    repeats: bool = False
    """Holding it goes on: not for what would run through images."""


KEYS = (
    Key("S", "Click: keep the outline under the mouse", ("S",), "set_tool", ("click",)),
    Key("Drag", "Outline what is in the box"),
    Key("Alt + click", "Cut that part out of an object"),
    Key("Right click", "Remove an object or a suggestion"),
    Key(
        "B",
        "Brush: extend the selected object, or paint",
        ("B",),
        "set_tool",
        ("brush",),
    ),
    Key("E", "Erase", ("E",), "set_tool", ("erase",)),
    Key("[", "Smaller brush", ("[",), "resize_brush", (1 / 1.25,), True),
    Key("]", "Larger brush", ("]",), "resize_brush", (1.25,), True),
    Key("C", "Let the chosen model find objects", ("C",), "propose"),
    Key("F", "Keep all suggested objects (dashed)", ("F",), "keep_suggested"),
    Key("Del", "Delete the selected object", ("Del", "Backspace"), "delete"),
    Key("Esc", "Select nothing; then: no suggestions", ("Esc",), "escape"),
    Key("Ctrl Z", "Undo", ("Ctrl+Z",), "undo", (), True),
    Key("Ctrl Shift Z", "Redo", ("Ctrl+Shift+Z",), "redo", (), True),
    Key("Hold H", "Hide the outlines"),
    Key("Hold Space", "Move the image"),
    Key("Wheel", "Zoom"),
    Key("0", "Show the whole image", ("0",), "fit"),
    Key("L", "Go to the next place to look at", ("L",), "next_place"),
    Key("X", "Leave that place as it is", ("X",), "leave_place"),
    Key("W", "Read or change what counts as an object", ("W",), "open_rule"),
    Key("N", "Accept", ("N",), "accept"),
    Key("Shift N", "Skip", ("Shift+N",), "skip"),
    Key("P", "Previous image", ("P",), "previous"),
    Key("?", "Show these keys", ("?",), "show_keys"),
)


class KeyButton(QPushButton):
    """A button that names its key in a second colour."""

    GAP = 6

    def __init__(self, text: str, key: str, clicked: Action) -> None:
        super().__init__(text)
        self.key = key
        self.setAccessibleDescription(f"Key: {key}" if key else "")
        self.clicked.connect(lambda: clicked())

    def _fonts(self) -> tuple[QFont, QFont]:
        text, key = QFont(self.font()), QFont(self.font())
        strong = self.isChecked() or bool(self.property("primary"))
        text.setWeight(QFont.Weight.DemiBold if strong else QFont.Weight.Normal)
        key.setWeight(QFont.Weight.Normal)
        key.setPixelSize(12)
        return text, key

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        hint = super().sizeHint()
        if not self.key:
            return hint
        width = QFontMetrics(self._fonts()[1]).horizontalAdvance(self.key)
        # Room for the text in bold, so that choosing a tool moves nothing.
        return QSize(hint.width() + width + self.GAP + 4, hint.height())

    minimumSizeHint = sizeHint  # noqa: N815 - Qt's name

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        with QStylePainter(self) as painter:
            option = QStyleOptionButton()
            self.initStyleOption(option)
            option.text = ""
            painter.drawControl(QStyle.ControlElement.CE_PushButton, option)
            colors = theme.palette()
            primary = bool(self.property("primary"))
            ink = QColor(colors.button_text if primary else colors.ink)
            faint = QColor(ink if primary else colors.muted)
            faint.setAlphaF(0.65 if primary else 1.0)
            if not self.isEnabled():
                ink = faint = QColor(colors.muted)
                ink.setAlphaF(0.6)
            text_font, key_font = self._fonts()
            text, key = QFontMetrics(text_font), QFontMetrics(key_font)
            width = text.horizontalAdvance(self.text())
            total = width + (
                self.GAP + key.horizontalAdvance(self.key) if self.key else 0
            )
            left = (self.width() - total) // 2
            baseline = (self.height() + text.ascent()) // 2 - text.descent() // 2
            painter.setRenderHint(QPainter.RenderHint.TextAntialiasing)
            for at, font, color, words in (
                (left + width + self.GAP, key_font, faint, self.key),
                (left, text_font, ink, self.text()),
            ):
                painter.setFont(font)
                painter.setPen(color)
                painter.drawText(at, baseline, words)


class AnnotateView(Page):
    """The parts of the screen. The page has a method for each button."""

    set_tool: Callable[[Tool], None]
    leave: Action
    open_overview: Action
    propose: Action
    choose_model: Action
    keep_suggested: Action
    undo: Action
    delete: Action
    next_place: Action
    leave_place: Action
    previous: Action
    skip: Action
    leave_out: Action
    accept: Action
    open_rule: Action
    open_history: Action
    take_step: Action

    def _build(self, name: str, back: str, toggle_theme: Action) -> None:
        self.back = KeyButton(back, "", self.leave)
        title = NameLabel(name)
        self.progress = plain(role="muted")
        self.channels = _menu_button("Channels")
        self.channels.hide()
        self.overview = KeyButton("Overview", "", self.open_overview)
        self.theme = KeyButton("", "", toggle_theme)
        top = _bar("bar-top", 48)
        for widget in (self.back, title, self.progress, None):
            _add(top, widget)
        for widget in (self.channels, self.overview, self.theme):
            _add(top, widget)

        self.stage = _Stage(self.place)
        self.canvas = Canvas(self.stage)

        self.told = _float(self.stage)
        self.count, self.status = plain(role="muted"), plain()
        self.keep_button = KeyButton("", "F", self.keep_suggested)
        self.keep_button.setToolTip(
            "Dashed outlines are objects like the ones you kept. Click one to keep it,\n"
            "F keeps them all, Esc takes them away."
        )
        self.to_look_at = KeyButton("", "L", self.next_place)
        for widget in (self.count, self.status, self.keep_button, self.to_look_at):
            _add(self.told, widget)
        for button in (self.keep_button, self.to_look_at):
            button.setStyleSheet("padding: 0 6px")  # as high as the text
            button.hide()
        self.told.layout().setContentsMargins(12, 8, 12, 8)
        self.told.layout().setSpacing(12)

        self.why = _float(self.stage)  # about the place that is looked at
        self.why_text = QLabel()
        self.rule_text = plain(role="muted")  # the rule to decide by
        self.rule_text.setWordWrap(True)
        self.rule_text.setMaximumWidth(420)
        texts = QWidget()
        texts.setProperty("role", "panel")  # no background of its own
        column = QVBoxLayout(texts)
        column.setContentsMargins(0, 6, 8, 6)
        column.setSpacing(2)
        column.addWidget(self.why_text)
        column.addWidget(self.rule_text)
        _add(self.why, texts)
        _add(self.why, KeyButton("Next", "L", self.next_place))
        _add(self.why, KeyButton("Leave it", "X", self.leave_place))
        self.why.layout().setContentsMargins(12, 4, 4, 4)
        self.why.hide()

        self.popup = _float(self.stage)
        _add(self.popup, KeyButton("Edit", "B", lambda: self.set_tool("brush")))
        _add(self.popup, KeyButton("Delete", "Del", self.delete))
        self.popup.hide()

        self.tools = _float(self.stage)
        group = QButtonGroup(self)
        self.tool_buttons: dict[Tool, KeyButton] = {}
        choices: tuple[tuple[Tool, str, str, str], ...] = (
            (
                "click",
                "Click",
                "S",
                "Click an object to outline it, or drag a box around it.\n"
                "Alt-click cuts a part out of an outline.",
            ),
            (
                "brush",
                "Brush",
                "B",
                "Paint, or draw around an object to fill it. [ and ] change the size.",
            ),
            ("erase", "Erase", "E", ""),
        )
        for tool, text, key, tip in choices:
            button = KeyButton(text, key, lambda tool=tool: self.set_tool(tool))
            button.setCheckable(True)
            button.setToolTip(tip)
            group.addButton(button)
            self.tool_buttons[tool] = button
            _add(self.tools, button)
        self.find = KeyButton("", "C", self.propose)
        self.find_more = _arrow_button("Which model, and its settings")
        self.find_more.clicked.connect(lambda: self.choose_model())
        self.undo_button = KeyButton("Undo", "Ctrl Z", self.undo)
        for widget in (self.find, self.find_more, self.undo_button):
            _add(self.tools, widget)

        self.cover = QFrame(self.stage)  # over the stage while there is no image
        self.cover_text = wrapped()
        self.cover_text.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.step_button = KeyButton("", "", self.take_step)
        self.step_button.setProperty("primary", "true")
        cover = QVBoxLayout(self.cover)
        cover.addStretch(1)
        cover.addWidget(self.cover_text)
        cover.addSpacing(12)
        cover.addWidget(self.step_button, 0, Qt.AlignmentFlag.AlignHCenter)
        cover.addStretch(1)

        self.name, self.file = NameLabel("", ""), NameLabel("", "muted")
        self.previous_button = KeyButton("Previous", "P", self.previous)
        self.skip_button = KeyButton("Skip", "Shift N", self.skip)
        self.more = _arrow_button("More for this image")
        menu = QMenu(self.more)
        self.leave_out_action = menu.addAction(
            "Leave out, never show it again", lambda: self.leave_out()
        )
        menu.addSeparator()
        menu.addAction(
            "Who drew this, and earlier outlines", lambda: self.open_history()
        )
        menu.addAction("What counts as an object\tW", lambda: self.open_rule())
        menu.addAction("Keys\t?", lambda: self.show_keys())
        self.more.setMenu(menu)
        self.accept_button = KeyButton("Accept", "N", self.accept)
        self.accept_button.setProperty("primary", "true")
        bottom = _bar("bar-bottom", 56)
        for widget in (self.name, self.file, None, self.previous_button):
            _add(bottom, widget)
        for widget in (self.skip_button, self.more, self.accept_button):
            _add(bottom, widget)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top)
        layout.addWidget(self.stage, 1)
        layout.addWidget(bottom)
        self.setFocusProxy(self.canvas)

    def place(self) -> None:
        """Put the floating parts where they belong."""
        stage = self.stage.rect()
        self.canvas.setGeometry(stage)
        self.cover.setGeometry(stage)
        for bar in (self.told, self.tools, self.why):
            bar.adjustSize()
        self.told.move(16, 14)
        self.tools.move(
            (stage.width() - self.tools.width()) // 2,
            stage.height() - self.tools.height() - 16,
        )
        self.why.move((stage.width() - self.why.width()) // 2, 14)
        if self.why.x() < self.told.geometry().right() + 8:
            self.why.move(16, self.told.geometry().bottom() + 8)

    def put_popup(self, box: tuple[int, int, int, int]) -> None:
        """Move the popup to just above a part ``(x, y, width, height)`` of the image, or
        below it when there is no room; always inside the stage and off the tools."""
        x, y, width, height = box
        popup = self.popup
        popup.adjustSize()
        start = self.canvas.to_widget(y, x)
        stop = self.canvas.to_widget(y + height, x + width)
        top = round(start.y()) - popup.height() - 8
        if top < 8:
            top = round(stop.y()) + 8
        top = min(top, self.tools.y() - popup.height() - 8)
        left = min(max(round(start.x()), 8), self.stage.width() - popup.width() - 8)
        spot = QPoint(left, max(top, 8))
        for other in (self.told, self.why):
            taken = other.geometry()
            if other.isVisible() and taken.intersects(popup.rect().translated(spot)):
                spot.setY(taken.bottom() + 8)
        popup.move(spot)

    def open_above(self, panel: QWidget) -> None:
        """Open a panel over the tools."""
        panel.adjustSize()
        corner = self.tools.mapToGlobal(QPoint(self.find.x(), 0))
        panel.move(corner.x(), corner.y() - panel.height() - 6)
        panel.show()

    def open_in_corner(self, panel: QWidget) -> None:
        """Open a panel above the menu it was chosen from."""
        panel.adjustSize()
        corner = self.more.mapToGlobal(QPoint(self.more.width(), 0))
        panel.move(corner.x() - panel.width(), corner.y() - panel.height() - 14)
        panel.show()

    def show_keys(self) -> None:
        panel = QFrame(self, Qt.WindowType.Popup)
        panel.setProperty("role", "float")
        panel.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        grid = QGridLayout(panel)
        grid.setContentsMargins(16, 14, 16, 14)
        grid.setHorizontalSpacing(20)
        for row, key in enumerate(KEYS):
            name = plain(role="muted")
            name.setText(key.name)
            grid.addWidget(name, row, 0)
            grid.addWidget(QLabel(key.what), row, 1)
        self.open_in_corner(panel)

    def light_cover(self, on: bool) -> None:
        """Between two images the cover stays as dark as the image area; at the end it
        follows the theme, like any page with a button."""
        self.cover.setStyleSheet(
            "" if on else f"background: {theme.STAGE}; color: {theme.DARK.ink};"
        )


class _Stage(QWidget):
    """The image area: the canvas with everything that floats over it."""

    def __init__(self, place: Action) -> None:
        super().__init__()
        self.setProperty("role", "stage")
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.setMinimumSize(480, 320)
        self._place = place

    def resizeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        super().resizeEvent(event)
        self._place()


def _bar(role: str, height: int) -> QFrame:
    bar = QFrame()
    bar.setProperty("role", role)
    bar.setFixedHeight(height)
    layout = QHBoxLayout(bar)
    layout.setContentsMargins(12, 0, 12, 0)
    layout.setSpacing(6)
    return bar


def _float(parent: QWidget) -> QFrame:
    box = QFrame(parent)
    box.setProperty("role", "float")
    layout = QHBoxLayout(box)
    layout.setContentsMargins(4, 4, 4, 4)
    layout.setSpacing(2)
    return box


def _add(box: QFrame, widget: QWidget | None) -> None:
    layout = box.layout()
    assert isinstance(layout, QHBoxLayout)
    if widget is None:
        layout.addStretch(1)
    else:
        layout.addWidget(widget)


def _menu_button(text: str) -> QToolButton:
    button = QToolButton()
    button.setText(text)
    button.setPopupMode(QToolButton.ToolButtonPopupMode.InstantPopup)
    return button


def _arrow_button(says: str) -> QToolButton:
    button = _menu_button("")
    button.setIcon(QIcon(str(theme.ASSETS / "arrow.svg")))
    button.setIconSize(QSize(10, 6))
    button.setAccessibleName(says)
    button.setToolTip(says)
    button.setFixedWidth(28)
    button.setStyleSheet("QToolButton { padding: 7px 4px; }")
    return button
