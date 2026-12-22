"""The app's pages in tests: laid out at small sizes and with large letters, to find what
is cut off; and waiting for the work in the background."""

from contextlib import contextmanager

from qtpy.QtCore import QPoint, QRect, Qt
from qtpy.QtWidgets import (
    QAbstractButton,
    QAbstractScrollArea,
    QApplication,
    QComboBox,
    QLineEdit,
)

from omero_annotate_ai.app import theme

SIZES = [(1024, 700, 14), (1240, 800, 21)]
"""Width, height and letter size: a small laptop, and letters at 150%."""


@contextmanager
def letters(size):
    """The app's theme with letters of ``size`` pixels."""
    app, usual = QApplication.instance(), theme.FONT_SIZE_PX
    theme.FONT_SIZE_PX = size
    theme.apply(app)
    try:
        yield
    finally:
        theme.FONT_SIZE_PX = usual
        theme.apply(app)


def cut_off(window) -> list[str]:
    """The visible buttons and fields that do not fit in ``window`` as it is now, not
    even after scrolling down in the area they are in."""
    kinds = (QAbstractButton, QComboBox, QLineEdit)
    fields = [w for kind in kinds for w in window.findChildren(kind) if w.isVisible()]
    found = []
    for field in fields:
        if field.objectName().startswith("qt_"):  # Qt's own parts of a widget
            continue
        name = getattr(field, "text", lambda: "")() or field.accessibleName()
        box, at = QRect(QPoint(), field.size()), field
        if field.width() < field.minimumSizeHint().width():
            found.append(f"{name!r} is squeezed to {field.width()}")
        while at is not window:
            parent = at.parentWidget()
            box.translate(at.pos())
            area = parent.parentWidget()
            scrolls = isinstance(area, QAbstractScrollArea) and (
                parent is area.viewport()
                and area.verticalScrollBarPolicy() != Qt.ScrollBarAlwaysOff
            )
            if scrolls:  # into view
                box.moveTop(0)
                box.setHeight(min(box.height(), parent.height()))
            if not parent.rect().contains(box):
                found.append(f"{name!r} at {box.getRect()} of {parent.size()}")
                break
            at = parent
    return found


def wait_end(qtbot, window) -> None:
    """Until what runs in the background of ``window`` is done."""
    qtbot.waitUntil(lambda: window.job is None, timeout=30_000)
