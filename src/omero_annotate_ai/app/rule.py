# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""What counts as an object in a set: to read and to add to while outlining.

The text is the config's ``methodology.criteria``, which is also asked for when a set
is made and goes along with an export."""

from __future__ import annotations

from typing import Any

from qtpy.QtCore import Qt, Signal
from qtpy.QtWidgets import QFrame, QLabel, QPlainTextEdit, QVBoxLayout, QWidget


class RulePanel(QFrame):
    """Opens over the page; a click outside or Esc closes it and keeps the text."""

    changed = Signal(str)

    def __init__(self, text: str, parent: QWidget) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setProperty("role", "float")
        self.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        self._before = text
        title = QLabel("What counts as an object")
        title.setProperty("role", "strong")
        self.text = QPlainTextEdit(text)
        self.text.setAccessibleName(title.text())
        self.text.setPlaceholderText(
            "For example: every nucleus, also when it touches the edge. Nothing out of "
            "focus."
        )
        self.text.setFixedSize(360, 110)
        hint = QLabel("Kept with the set, for everybody who works on it.")
        hint.setProperty("role", "muted")
        column = QVBoxLayout(self)
        column.setContentsMargins(12, 12, 12, 12)
        column.setSpacing(8)
        for widget in (title, self.text, hint):
            column.addWidget(widget)

    def showEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        super().showEvent(event)
        self.text.setFocus()

    def closeEvent(self, event: Any) -> None:  # noqa: N802 - Qt's name
        text = self.text.toPlainText().strip()
        if text != self._before.strip():
            self._before = text
            self.changed.emit(text)
        super().closeEvent(event)
