# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""How the panel looks: its colours, its icons and its style sheet, in napari's theme.

Each step has a colour of its own: its heading while it is open, the stripe beside what
is in it, and the one button to press next. White text can be read on all five (contrast
4.7 to 1 and more). Green, yellow and red are kept for what went well or wrong.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from napari._qt.qt_resources import QColoredSVGIcon
from napari.settings import get_settings
from napari.utils.theme import get_theme
from qtpy.QtCore import QSize, Qt
from qtpy.QtGui import QColor, QIcon, QPainter, QPixmap
from qtpy.QtWidgets import QAbstractButton, QWidget

STEP_COLOURS = {
    "images": "#1f6fd0",
    "label": "#c2317a",
    "train": "#c2500f",
    "run": "#00806f",
    "export": "#6a4ce2",
}
ON_COLOUR = "#ffffff"
"""Text and icons on a step's colour."""
GOOD, BAD = "#0aac23", "#dc3c3d"
"""A tick, and what stops or went wrong."""
ICON, SMALL = 16, 12
"""The side of an icon: of a tool, and beside the words of a button."""


def _mixed(colour: str, into: str, share: float) -> str:
    """``colour`` at ``share`` over ``into``, as one opaque colour."""
    a, b = QColor(colour), QColor(into)
    parts = (
        round(share * one + (1 - share) * other)
        for one, other in zip(a.getRgb()[:3], b.getRgb()[:3], strict=True)
    )
    return QColor(*parts).name()


@lru_cache(maxsize=256)
def _pixmap(name: str, colour: str, size: int) -> QPixmap:
    return QColoredSVGIcon.from_resources(name).colored(color=colour).pixmap(size, size)


def icon(name: str, colour: str, on: str = "") -> QIcon:
    """One of napari's icons in a colour; ``on``: its colour while the button is
    checked."""
    made = QIcon()
    made.addPixmap(_pixmap(name, colour, 2 * ICON))
    if on:
        made.addPixmap(_pixmap(name, on, 2 * ICON), QIcon.Mode.Normal, QIcon.State.On)
    faint = QColor(colour)
    faint.setAlphaF(0.4)
    made.addPixmap(
        _pixmap(name, faint.name(QColor.NameFormat.HexArgb), 2 * ICON),
        QIcon.Mode.Disabled,
    )
    return made


def dot(colour: str) -> QIcon:
    """A disc in the colour a model's labels have in the viewer."""
    pixmap = QPixmap(2 * ICON, 2 * ICON)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QColor("#808080"))  # white and yellow on a light theme
        painter.setBrush(QColor(colour))
        painter.drawEllipse(6, 6, 2 * ICON - 12, 2 * ICON - 12)
    return QIcon(pixmap)


def set_icon(button: QAbstractButton, name: str, kind: str = "") -> None:
    """Give a button one of napari's icons, in the colour of the theme. ``kind``:
    "tool" for a button that is filled while it is checked."""
    button.setProperty("icon_name", name)
    button.setProperty("icon_kind", kind)
    size = ICON if kind == "tool" else SMALL
    button.setIconSize(QSize(size, size))
    paint(button)


def paint(button: QAbstractButton) -> None:
    """Colour the icon of a button: white on a filled one, else as the theme has it."""
    name = button.property("icon_name")
    if name:
        ink = get_theme(get_settings().appearance.theme).icon.as_hex()
        filled = button.property("primary") == "true"
        on = ON_COLOUR if button.property("icon_kind") == "tool" else ""
        button.setIcon(icon(name, ON_COLOUR if filled else ink, on))


def tint(panel: QWidget) -> None:
    """Colour the icons in ``panel`` again: the theme changed."""
    for button in panel.findChildren(QAbstractButton):
        paint(button)


def style(step: str) -> str:
    """The style sheet of the panel while ``step`` is open."""
    theme: Any = get_theme(get_settings().appearance.theme)
    ground, text = theme.background.as_hex(), theme.text.as_hex()
    raised, edge = theme.foreground.as_hex(), theme.primary.as_hex()
    muted = theme.icon.as_hex()
    accent = STEP_COLOURS[step]
    headers = "".join(
        f"""
        QPushButton[role="step"][step="{name}"]:checked {{ background-color: {colour}; }}
        QLabel[role="badge"][step="{name}"] {{ border-color: {colour}; }}
        QLabel[role="badge"][step="{name}"][state="done"] {{
            background-color: {colour}; color: {ON_COLOUR};
        }}
        QProgressBar[step="{name}"]::chunk {{ background-color: {colour}; }}
        """
        for name, colour in STEP_COLOURS.items()
    )
    return f"""
        QLabel[role="muted"] {{ color: {muted}; }}
        QLabel[role="strong"] {{ font-weight: bold; }}
        QLabel[role="title"] {{ font-weight: bold; font-size: 15px; }}
        QPushButton {{ padding: 5px 8px; border-radius: 4px; }}
        QTreeWidget::item {{ padding: 3px 0; }}

        QPushButton[role="step"] {{
            text-align: left; padding: 7px 8px; border-radius: 6px;
            background-color: {raised};
        }}
        QPushButton[role="step"]:hover {{ background-color: {edge}; }}
        QPushButton[role="step"]:disabled {{ background-color: {ground}; }}
        QLabel[role="step-name"] {{ background: transparent; }}
        QLabel[role="step-name"][open="true"] {{ font-weight: bold; color: {ON_COLOUR}; }}
        QLabel[role="state"] {{ background: transparent; color: {muted}; }}
        QLabel[role="state"][open="true"] {{ color: {ON_COLOUR}; }}
        QLabel[role="badge"] {{
            border: 2px solid {edge}; border-radius: 11px; font-weight: bold;
            min-width: 18px; max-width: 18px; min-height: 18px; max-height: 18px;
            background: transparent;
        }}
        QLabel[role="badge"][state="open"] {{
            background-color: {ON_COLOUR}; border-color: {ON_COLOUR}; color: {accent};
        }}
        QLabel[role="badge"][state="off"] {{ border-color: {edge}; color: {muted}; }}
        {headers}
        QWidget[role="body"] {{ border-left: 3px solid {accent}; }}

        QPushButton[primary="true"] {{
            background-color: {accent}; color: {ON_COLOUR}; font-weight: bold;
        }}
        QPushButton[primary="true"]:hover {{
            background-color: {_mixed(accent, ON_COLOUR, 0.85)};
        }}
        QPushButton[primary="true"]:disabled {{
            background-color: {edge}; color: {muted};
        }}
        QPushButton[role="link"] {{
            background: transparent; text-decoration: underline; padding: 2px 4px;
        }}
        QPushButton[role="stop"] {{ border: 1px solid {BAD}; }}
        QPushButton[role="stop"]:hover {{ background-color: {_mixed(BAD, ground, 0.3)}; }}

        QToolButton[role="tool"] {{
            padding: 4px 0; border-radius: 4px; background-color: {raised};
            font-size: 11px; min-width: 0;
        }}
        QToolButton[role="tool"]:hover {{ background-color: {edge}; }}
        QToolButton[role="tool"]:checked {{
            background-color: {accent}; color: {ON_COLOUR}; font-weight: bold;
        }}

        QFrame[role="hint"] {{
            background-color: {_mixed(accent, ground, 0.16)};
            border-left: 3px solid {accent}; border-radius: 4px;
        }}
        QFrame[role="hint"] QLabel {{ background: transparent; }}
        QLabel[role="key"] {{
            border: 1px solid {muted}; border-bottom-width: 2px; border-radius: 3px;
            padding: 0 4px; font-size: 11px; background-color: {raised}; color: {text};
        }}
        QLabel[role="key-does"] {{ font-size: 11px; color: {muted}; }}
        QLabel[role="chip"] {{
            border-radius: 8px; padding: 1px 8px; font-size: 11px; font-weight: bold;
            color: {ON_COLOUR}; background-color: {edge};
        }}
        QLabel[role="chip"][kind="good"] {{ background-color: #08821b; }}
        QLabel[role="chip"][kind="warn"] {{ background-color: #8a5a00; }}
        QLabel[role="chip"][kind="bad"] {{ background-color: #c62f30; }}

        QFrame[role="message"] {{
            border: none; border-left: 3px solid {muted}; border-radius: 4px;
            background-color: {raised};
        }}
        QFrame[role="message"][kind="problem"] {{
            border-left-color: {BAD}; background-color: {_mixed(BAD, ground, 0.18)};
        }}
        QFrame[role="message"] QLabel {{ background: transparent; }}

        QProgressBar {{
            border: none; border-radius: 3px; background-color: {raised};
            text-align: center;
        }}
        QProgressBar::chunk {{ border-radius: 3px; background-color: {accent}; }}
    """
