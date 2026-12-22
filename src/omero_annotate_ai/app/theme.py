# pyright: reportAttributeAccessIssue=false
"""The app's look: two palettes (dark by default, light as a choice), one font.

Colours come from the design: pink is only for objects and progress, one filled
button per screen, no shadows and no gradients. The image area is dark in both
themes. The choice is kept in ``<home>/app.ini`` (see :func:`settings`).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from qtpy.QtCore import QSettings
from qtpy.QtGui import QColor, QFont, QFontDatabase, QPalette
from qtpy.QtWidgets import QApplication

from ..bundle import home_dir

ASSETS = Path(__file__).parent / "assets"
FONT_FAMILY = "Schibsted Grotesk"
FONT_SIZE_PX = 14
STAGE = "#070a12"
"""Background of the image area, in both themes."""


@dataclass(frozen=True, slots=True)
class Palette:
    background: str
    panel: str
    line: str
    ink: str
    muted: str
    faint: str
    """A link that cannot be used now."""
    hover: str
    object: str
    focus: str
    """Around what has the keyboard: the pink of the objects, but darker on light, where
    that pink is hard to see as a line."""
    claimed: str
    button: str
    button_text: str


DARK = Palette(
    background="#0b0f1a",
    panel="#151b2c",
    line="#29324a",
    ink="#e8ecf4",
    muted="#98a3ba",
    faint="#5a6580",
    hover="#232c45",
    object="#f56bb5",
    focus="#f56bb5",
    claimed="#8a4270",
    button="#e8ecf4",
    button_text="#0b1230",
)
LIGHT = Palette(
    background="#e9edf4",
    panel="#fbfcfd",
    line="#d3dae7",
    ink="#111a33",
    muted="#56627a",
    faint="#9aa5b8",
    hover="#dfe5f1",
    object="#f56bb5",
    focus="#cc2e84",
    claimed="#e6a3cb",
    button="#001158",
    button_text="#ffffff",
)
THEMES = {"dark": DARK, "light": LIGHT}


def settings() -> QSettings:
    """The app's settings file, ``<home>/app.ini`` (next to the training sets)."""
    path = home_dir(None) / "app.ini"
    path.parent.mkdir(parents=True, exist_ok=True)
    return QSettings(str(path), QSettings.Format.IniFormat)


def chosen() -> str:
    """The theme chosen last, ``dark`` by default."""
    name = str(settings().value("theme", "dark"))
    return name if name in THEMES else "dark"


def palette() -> Palette:
    return THEMES[chosen()]


def load_font() -> str:
    """Register the bundled font; returns the family to use.

    One file per weight (made from Google's variable font): Qt's style sheets do not
    reach the weights inside a variable font.
    """
    families: list[str] = []
    for weight in ("Regular", "SemiBold"):
        path = str(ASSETS / f"SchibstedGrotesk-{weight}.ttf")
        font_id = QFontDatabase.addApplicationFont(path)
        if font_id >= 0:
            families += QFontDatabase.applicationFontFamilies(font_id)
    return families[0] if families else FONT_FAMILY


def apply(app: QApplication, name: str | None = None) -> str:
    """Style ``app`` with theme ``name`` (default: the one chosen last) and remember it."""
    name = name if name in THEMES else chosen()
    store = settings()
    store.setValue("theme", name)
    store.sync()
    p = THEMES[name]
    font = QFont(load_font())
    font.setPixelSize(FONT_SIZE_PX)
    app.setFont(font)
    colors = QPalette()
    for role, value in (
        (QPalette.ColorRole.Window, p.background),
        (QPalette.ColorRole.Base, p.panel),
        (QPalette.ColorRole.AlternateBase, p.background),
        (QPalette.ColorRole.Text, p.ink),
        (QPalette.ColorRole.WindowText, p.ink),
        (QPalette.ColorRole.ButtonText, p.ink),
        (QPalette.ColorRole.Button, p.panel),
        (QPalette.ColorRole.Highlight, p.hover),
        (QPalette.ColorRole.HighlightedText, p.ink),
        (QPalette.ColorRole.PlaceholderText, p.muted),
        (QPalette.ColorRole.ToolTipBase, p.panel),
        (QPalette.ColorRole.ToolTipText, p.ink),
    ):
        colors.setColor(role, QColor(value))
    app.setPalette(colors)
    app.setStyleSheet(stylesheet(p))
    return name


def scaled(pixels: float) -> int:
    """A size made for letters of 14 pixels, for those in use."""
    return round(pixels * FONT_SIZE_PX / 14)


def stylesheet(p: Palette) -> str:
    """Qt style sheet for one palette. Widgets opt in to roles with properties:
    ``role="panel"`` (bars), ``role="float"`` (floating tool bars), ``role="muted"``
    (secondary text), ``primary="true"`` (the one filled button), ``role="stage"``
    (image area), ``role="title"`` (a page's heading)."""
    check = (ASSETS / f"check-{'dark' if p is DARK else 'light'}.svg").as_posix()
    return f"""
* {{ outline: none; }}
QWidget {{ background: {p.background}; color: {p.ink}; }}
QWidget[role="panel"] {{ background: {p.panel}; }}
QFrame[role="panel"] {{ background: {p.panel}; border: 0; }}
QFrame[role="bar-top"] {{ background: {p.panel}; border-bottom: 1px solid {p.line}; }}
QFrame[role="bar-bottom"] {{ background: {p.panel}; border-top: 1px solid {p.line}; }}
QFrame[role="float"] {{
    background: {p.panel}; border: 1px solid {p.line}; border-radius: 8px;
}}
QFrame[role="float"] QLabel, QFrame[role="float"] QPushButton,
QFrame[role="bar-top"] QLabel, QFrame[role="bar-bottom"] QLabel,
QFrame[role="panel"] QLabel {{ background: transparent; }}
QFrame[role="float"] QPushButton:hover,
QFrame[role="float"] QPushButton:checked {{ background: {p.hover}; }}
QWidget[role="stage"] {{ background: {STAGE}; }}
QLabel {{ background: transparent; }}
QLabel[role="muted"] {{ color: {p.muted}; }}
QLabel[role="title"] {{ font-weight: 600; font-size: {FONT_SIZE_PX + 6}px; }}
QLabel[role="strong"] {{ font-weight: 600; }}
QLabel[role="error"] {{ font-weight: 600; }}
QPushButton, QToolButton {{
    background: transparent; color: {p.ink}; border: 0; border-radius: 6px;
    padding: 7px 12px;
}}
QPushButton:hover, QToolButton:hover {{ background: {p.hover}; }}
QPushButton:focus, QToolButton:focus {{ border: 2px solid {p.focus}; padding: 5px 10px; }}
QPushButton:checked, QToolButton:checked {{ background: {p.hover}; font-weight: 600; }}
QPushButton:disabled, QToolButton:disabled {{ color: {p.muted}; }}
QPushButton[primary="true"] {{
    background: {p.button}; color: {p.button_text}; font-weight: 600;
    padding: 10px 20px;
}}
QPushButton[primary="true"]:hover {{ background: {p.button}; }}
QPushButton[primary="true"]:focus {{ border: 2px solid {p.focus}; padding: 8px 18px; }}
QPushButton[primary="true"]:disabled {{ background: {p.line}; color: {p.muted}; }}
QPushButton[role="link"] {{ color: {p.muted}; padding: 4px 6px; }}
QPushButton[role="link"]:focus {{ padding: 2px 4px; }}
QPushButton[role="link"]:disabled {{ color: {p.faint}; }}
QToolButton::menu-indicator {{ image: none; width: 0; }}
QLineEdit, QSpinBox, QDoubleSpinBox, QComboBox, QPlainTextEdit, QTextEdit {{
    background: {p.panel}; color: {p.ink}; border: 1px solid {p.line};
    border-radius: 6px; padding: 6px 8px; selection-background-color: {p.hover};
}}
QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus, QComboBox:focus,
QPlainTextEdit:focus, QTextEdit:focus {{ border: 1px solid {p.focus}; }}
QComboBox::drop-down {{ border: 0; width: 24px; }}
QComboBox::down-arrow {{
    image: url("{(ASSETS / "arrow.svg").as_posix()}"); width: 10px; height: 6px;
}}
QComboBox QAbstractItemView {{
    background: {p.panel}; color: {p.ink}; border: 1px solid {p.line};
    selection-background-color: {p.hover};
}}
QSpinBox::up-button, QSpinBox::down-button,
QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{ width: 0; border: 0; }}
QCheckBox, QRadioButton {{ background: transparent; spacing: 8px; }}
QCheckBox::indicator, QRadioButton::indicator {{
    width: 14px; height: 14px; border: 1px solid {p.muted}; background: {p.panel};
}}
QCheckBox::indicator {{ border-radius: 3px; }}
QRadioButton::indicator {{ border-radius: 7px; }}
QCheckBox::indicator:checked, QRadioButton::indicator:checked {{
    background: {p.ink}; border: 1px solid {p.ink};
}}
QCheckBox::indicator:checked {{ image: url("{check}"); }}
QCheckBox::indicator:focus, QRadioButton::indicator:focus {{
    border: 2px solid {p.focus};
}}
QListWidget, QTreeWidget, QTableWidget, QListView, QTreeView, QTableView {{
    background: {p.panel}; border: 1px solid {p.line}; border-radius: 8px;
    alternate-background-color: {p.panel};
}}
QListWidget::item, QTreeWidget::item, QTableWidget::item {{
    padding: 8px; border-bottom: 1px solid {p.line};
}}
QListWidget[role="sets"]::item {{ padding: 0; }}
QListWidget::item:hover, QTreeWidget::item:hover, QTableWidget::item:hover {{
    background: {p.hover};
}}
QListWidget::item:selected, QTreeWidget::item:selected, QTableWidget::item:selected {{
    background: {p.hover}; color: {p.ink};
}}
QListWidget:focus, QTreeWidget:focus, QTableWidget:focus {{ border: 1px solid {p.focus}; }}
QHeaderView::section {{
    background: {p.panel}; color: {p.muted}; border: 0;
    border-bottom: 1px solid {p.line}; padding: 6px 8px;
}}
QMenu {{ background: {p.panel}; border: 1px solid {p.line}; padding: 4px; }}
QMenu::item {{ padding: 6px 18px 6px 24px; border-radius: 4px; }}
QMenu::item:selected {{ background: {p.hover}; }}
QMenu::item:disabled {{ color: {p.muted}; }}
QMenu::item:checked {{ font-weight: 600; }}
QMenu::indicator {{
    width: 10px; height: 10px; left: 6px; border: 1px solid {p.muted}; border-radius: 3px;
}}
QMenu::indicator:exclusive {{ border-radius: 6px; }}
QMenu::indicator:checked {{ background: {p.ink}; border: 1px solid {p.ink}; }}
QMenu::separator {{ height: 1px; background: {p.line}; margin: 4px 8px; }}
QProgressBar {{
    background: {p.line}; border: 0; border-radius: 3px; height: 6px;
    text-align: center; color: transparent;
}}
QProgressBar::chunk {{ background: {p.object}; border-radius: 3px; }}
QScrollArea {{ border: 0; }}
QScrollBar:vertical {{ background: transparent; width: 10px; margin: 0; }}
QScrollBar:horizontal {{ background: transparent; height: 10px; margin: 0; }}
QScrollBar::handle {{ background: {p.line}; border-radius: 5px; min-height: 24px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QToolTip {{ background: {p.panel}; color: {p.ink}; border: 1px solid {p.line}; }}
QDialog {{ background: {p.background}; }}
QTabWidget::pane {{ border: 0; }}
QTabBar::tab {{ background: transparent; padding: 8px 14px; color: {p.muted}; }}
QTabBar::tab:selected {{ color: {p.ink}; border-bottom: 2px solid {p.object}; }}
"""
