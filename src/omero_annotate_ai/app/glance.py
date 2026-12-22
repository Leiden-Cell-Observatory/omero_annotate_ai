# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""*Check at a glance*: outlined images side by side, eight at a time.

The person marks the images whose outlines need correcting; the marks stay on this
computer until those are corrected. The others are recorded as checked, one sheet later:
until then *Back* can still take it back. An image that could not be shown is never
recorded as checked.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING, Any

from qtpy.QtCore import QRect, QSize, Qt, Signal
from qtpy.QtGui import QColor, QKeySequence, QPainter, QPen, QPixmap, QShortcut
from qtpy.QtWidgets import (
    QAbstractButton,
    QGridLayout,
    QHBoxLayout,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from ..rows import condition
from ..trainingset import TrainingSet, needs_omero
from ..words import count
from . import parts, theme
from .account import AccountButton
from .labels import NameLabel, wrapped
from .page import Page
from .run_model import keep_marked, kept_picture, marked

if TYPE_CHECKING:
    from .window import MainWindow

COLUMNS = 4
SHEET = 8
"""Images side by side: more, and touching objects cannot be told apart any more in a
window of 1240 x 800."""


class GlancePage(Page):
    """See the module. ``ids`` are the images, in the order to show them."""

    def __init__(
        self,
        window: MainWindow,
        ts: TrainingSet,
        ids: Sequence[str],
        *,
        title: str,
        key: str,
        back: Callable[[], None],
    ) -> None:
        super().__init__()
        self.window_ = window
        self.ts = ts
        self.ids = list(ids)
        self.title = title
        self.key = key
        self.leave = back
        self.first = 0  # of the sheet shown
        self.marked = marked(ts)
        self._good: list[str] = []  # of the sheet before, not recorded yet
        self._pictures: dict[str, bytes | None] = {}  # None: it could not be shown
        self._reading = False
        self._closed = False
        self._rows = {r.annotation_id: r for r in ts.rows}

        top, bar = parts.bar("bar-top", 8, 8, 12, 8)
        self.away = parts.link("Run on all images", back)
        bar.addWidget(self.away)
        bar.addWidget(NameLabel(ts.name), 1)
        self.account = AccountButton(window)
        bar.addWidget(self.account)

        self.heading = NameLabel("", "title")
        self.progress = parts.progress_bar()
        self.progress.setMaximum(len(self.ids))
        grid = QWidget()
        cells = QGridLayout(grid)
        cells.setContentsMargins(0, 0, 0, 0)
        cells.setSpacing(12)
        self.tiles = [Tile() for _ in range(min(SHEET, len(self.ids)))]
        for i, tile in enumerate(self.tiles):
            cells.addWidget(tile, i // COLUMNS, i % COLUMNS)
            tile.toggled.connect(lambda on, i=i: self._mark(i, on))
            tile.enlarge.connect(lambda i=i: self._enlarge(i))
            tile.go.connect(lambda step, i=i: self._go(i, step))
        self.large = Tile()
        self.large.toggled.connect(lambda on: self.tiles[self.at].setChecked(on))
        self.large.enlarge.connect(self._shrink)
        self.large.go.connect(lambda step: self._enlarge_next(step))
        self.at = 0  # the enlarged one
        self.sheet = QStackedWidget()
        self.sheet.addWidget(grid)
        self.sheet.addWidget(self.large)

        self.before = parts.button("Back", self.go_back)
        self.good = parts.button("", self.next_sheet)
        self.good.setProperty("primary", "true")
        self.correct = parts.button("", self.correct_marked)
        self.hint = wrapped(role="muted")
        self.hint.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        actions = QHBoxLayout()
        actions.setSpacing(8)
        actions.addWidget(self.before)
        actions.addWidget(self.good)
        actions.addWidget(self.correct)
        actions.addWidget(self.hint, 1)

        body = QVBoxLayout()
        body.setContentsMargins(24, 16, 24, 16)
        body.setSpacing(12)
        body.addWidget(self.heading)
        body.addWidget(self.progress)
        body.addWidget(self.sheet, 1)
        body.addLayout(actions)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(top)
        layout.addLayout(body, 1)
        QShortcut(QKeySequence("Ctrl+Return"), self, activated=self.good.click)
        QShortcut(QKeySequence("Escape"), self, activated=self._shrink)
        self.setFocusProxy(self.tiles[0])
        self._show()

    # --- the sheet --------------------------------------------------------------------------

    def sheet_ids(self) -> list[str]:
        return self.ids[self.first : self.first + SHEET]

    def _show(self) -> None:
        shown = self.sheet_ids()
        for tile, key in zip(self.tiles, shown, strict=False):
            row = self._rows[key]
            words = [condition(row, self.key) if self.key else "", row.image_name]
            if row.n_objects is not None:
                words.append(count(row.n_objects, "object"))
            tile.show_image(", ".join(w for w in words if w), key in self.marked)
            self._show_picture(tile, key)
        for i, tile in enumerate(self.tiles):  # a last sheet with few images is large
            tile.setVisible(i < len(shown))
        self._shrink()
        self.tiles[0].setFocus()
        self._words()
        self._read_next()

    def _show_picture(self, tile: Tile, key: str) -> None:
        if key in self._pictures:
            tile.show_picture(self._pictures[key])

    def _words(self) -> None:
        shown = self.sheet_ids()
        last = self.first + len(shown)
        self.heading.setText(
            f"{self.title}: {self.first + 1:,} to {last:,} of {len(self.ids):,}"
            if len(self.ids) > 1
            else self.title
        )
        self.progress.setValue(self.first)
        good = self._good_ones()
        marked = sum(k in self.marked for k in shown)
        self.good.setText(
            "Next"
            if not good
            else f"Save the other {len(good):,} as checked"
            if marked
            else f"Save all {len(good):,} as checked"
            if len(good) > 1
            else "Save as checked"
        )
        self.good.setEnabled(all(k in self._pictures for k in shown))
        self.before.setEnabled(self.first > 0)
        self.correct.setVisible(bool(self.marked))
        self.correct.setText(f"Correct {count(len(self.marked), 'marked image')}")
        self.hint.setText(
            "Click or Enter: needs correcting. Space: larger. Ctrl+Enter: save "
            "the others as checked."
        )

    def _good_ones(self) -> list[str]:
        """Shown, and not marked."""
        return [
            k
            for k in self.sheet_ids()
            if self._pictures.get(k) and k not in self.marked
        ]

    def _mark(self, index: int, on: bool) -> None:
        key = self.sheet_ids()[index]
        if on and key not in self.marked:
            self.marked.append(key)
        elif not on and key in self.marked:
            self.marked.remove(key)
        keep_marked(self.ts, self.marked)
        self._words()

    # --- one image, larger -------------------------------------------------------------------

    def _enlarge(self, index: int) -> None:
        self.at = index
        tile = self.tiles[index]
        self.large.show_image(tile.text(), tile.isChecked())
        self._show_picture(self.large, self.sheet_ids()[index])
        self.sheet.setCurrentWidget(self.large)
        self.large.setFocus()

    def _enlarge_next(self, step: int) -> None:
        index = self.at + (step if abs(step) == 1 else 0)
        if 0 <= index < len(self.sheet_ids()):
            self._enlarge(index)

    def _shrink(self) -> None:
        if self.sheet.currentWidget() is self.large:
            self.sheet.setCurrentIndex(0)
            self.tiles[self.at].setFocus()

    def _go(self, index: int, step: int) -> None:
        if 0 <= index + step < len(self.sheet_ids()):
            self.tiles[index + step].setFocus()

    # --- reading the pictures ----------------------------------------------------------------

    def _read_next(self) -> None:
        """Get the pictures of this sheet, then those of the next, one at a time."""
        ahead = self.ids[self.first : self.first + 2 * SHEET]
        key = next((k for k in ahead if k not in self._pictures), None)
        if key is None or self._reading or self._closed:
            return
        self._reading = True

        def got(picture: bytes | None) -> None:
            self._reading = False
            if self._closed:
                return
            self._pictures[key] = picture
            if key in self.sheet_ids():
                index = self.sheet_ids().index(key)
                self._show_picture(self.tiles[index], key)
                if self.sheet.currentWidget() is self.large and index == self.at:
                    self._show_picture(self.large, key)
                self._words()
            self._read_next()

        row = self._rows[key]
        self.window_.io.run(
            lambda: kept_picture(self.ts, row), got, lambda _: got(None)
        )

    # --- going on ----------------------------------------------------------------------------

    def next_sheet(self) -> None:
        """Record the sheet before, and take this one as checked."""
        self._record()
        self._good = self._good_ones()
        if self.first + SHEET < len(self.ids):
            self.first += SHEET
            self._show()
        elif self.marked:
            self.correct_marked()
        else:
            self.leave()

    def go_back(self) -> None:
        """The sheet before again; what was said about it is not recorded."""
        self._good = []
        self.first -= SHEET
        self._show()

    def correct_marked(self) -> None:
        self.window_.annotate(
            self.ts, review=True, ids=list(self.marked), back=self.leave
        )

    def _record(self) -> None:
        good = [k for k in self._good if k not in self.marked]
        self._good = []
        if good:
            self.window_.run_io(
                lambda: self.ts.save_checked(good),
                lambda _: None,
                "share what you checked",
            )

    # --- window hooks -------------------------------------------------------------------------

    def theme_changed(self) -> None:
        for tile in (*self.tiles, self.large):
            tile.update()

    def connection_changed(self) -> None:
        if not needs_omero(self.ts.config):
            self.account.refresh()
        else:
            self.window_.go_home()

    def close_page(self) -> None:
        self._record()
        self._closed = True


class Tile(QAbstractButton):
    """An outlined image with a line below it. Checked: it needs correcting."""

    enlarge = Signal()
    go = Signal(int)
    """The arrow keys: how many images on."""

    def __init__(self) -> None:
        super().__init__()
        self.setCheckable(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._pixmap: QPixmap | None = None
        self._state = ""

    def sizeHint(self) -> QSize:  # noqa: N802 - Qt's name
        return QSize(260, 180)

    def show_image(self, caption: str, marked: bool) -> None:
        self.setText(caption)
        self.setChecked(marked)
        self._pixmap, self._state = None, "Reading the image"
        self.update()

    def show_picture(self, picture: bytes | None) -> None:
        if picture:
            pixmap = QPixmap()
            pixmap.loadFromData(picture)
            self._pixmap = pixmap
        else:
            self._state = "This image could not be shown"
        self.update()

    def keyPressEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        steps = {
            Qt.Key.Key_Left: -1,
            Qt.Key.Key_Right: 1,
            Qt.Key.Key_Up: -COLUMNS,
            Qt.Key.Key_Down: COLUMNS,
        }
        plain = not event.modifiers() & Qt.KeyboardModifier.ControlModifier
        if event.key() in steps:
            self.go.emit(steps[event.key()])
        elif event.key() == Qt.Key.Key_Space:
            self.enlarge.emit()
        elif event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter) and plain:
            self.click()
        else:
            event.ignore()  # QAbstractButton would press itself

    def keyReleaseEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        event.ignore()

    def paintEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        p = theme.palette()
        with QPainter(self) as painter:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            line = self.fontMetrics().height() + 8
            area = self.rect().adjusted(2, 2, -2, -2 - line)
            painter.fillRect(area, QColor(theme.STAGE))
            if self._pixmap is not None:
                size = self._pixmap.size().scaled(
                    area.size(), Qt.AspectRatioMode.KeepAspectRatio
                )
                box = QRect(area.topLeft(), size)
                box.moveCenter(area.center())
                painter.drawPixmap(box, self._pixmap)
            else:
                # The image area is always dark.
                painter.setPen(QColor(theme.DARK.muted))
                painter.drawText(area, Qt.AlignmentFlag.AlignCenter, self._state)
            caption = QRect(area.left(), area.bottom() + 1, area.width(), line)
            words, cut = self.text(), Qt.TextElideMode.ElideMiddle
            painter.setPen(QColor(p.muted))
            if self.isChecked():  # below the image, so it hides nothing of it
                painter.fillRect(caption, QColor(p.button))
                painter.setPen(QColor(p.button_text))
                caption.adjust(8, 0, -8, 0)
                words = f"Needs correcting: {words}"
                cut = Qt.TextElideMode.ElideRight  # the number of objects goes first
            painter.drawText(
                caption,
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self.fontMetrics().elidedText(words, cut, caption.width()),
            )
            if self.hasFocus():
                painter.setPen(QPen(QColor(p.focus), 2))
                painter.drawRect(area)
