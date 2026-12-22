# pyright: reportAttributeAccessIssue=false, reportGeneralTypeIssues=false
"""What went wrong in a sentence, and the line of the panel that says it."""

from __future__ import annotations

import traceback
from collections.abc import Callable
from typing import Any

import Ice
from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import QApplication, QFrame, QHBoxLayout, QVBoxLayout

from ..errors import ConnectionFailed, OmeroAnnotateAIError
from . import parts
from .labels import wrapped
from .models import ModelError


def sentence(exc: BaseException, doing: str) -> tuple[str, str]:
    """What to tell the user about ``exc`` (one or two sentences) and the details
    for *Copy details*."""
    details = "".join(traceback.format_exception(exc))
    if isinstance(exc, ModelError):
        return str(exc), exc.details or details
    if isinstance(exc, Ice.LocalException | ConnectionFailed):
        if _no_answer(exc):
            return (
                "The OMERO server does not answer. Check its address and the network.",
                details,
            )
        return (
            str(exc).splitlines()[0]
            or "The connection to OMERO failed. Check the network and log in again.",
            details,
        )
    if isinstance(exc, OmeroAnnotateAIError | ValueError):
        text = str(exc).strip().splitlines()[0] if str(exc).strip() else ""
        return text or f"Could not {doing}.", details
    return (
        f"Could not {doing}. Copy the details and send them to whoever looks after "
        "the app.",
        details,
    )


def _no_answer(exc: BaseException | None) -> bool:
    """Whether the network is behind ``exc``: OMERO's own library names only that."""
    while exc is not None:
        if isinstance(exc, Ice.LocalException):
            return True
        exc = exc.__cause__
    return False


class MessageLine(QFrame):
    """A message at the bottom of the panel; *Copy details* when there are any."""

    def __init__(self) -> None:
        super().__init__()
        self.setProperty("role", "message")
        layout = QVBoxLayout(self)
        self.text = wrapped()
        self.text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self.copy = parts.link("Copy details", self._copy)
        self.action = parts.link("", lambda: self._act())
        self._act: Callable[[], Any] = self.clear
        layout.addWidget(self.text)
        buttons = QHBoxLayout()
        buttons.addStretch(1)
        for button in (self.action, self.copy, parts.link("Close", self.clear)):
            buttons.addWidget(button)
        layout.addLayout(buttons)
        self.details = ""
        self.clear()

    def show_text(
        self,
        text: str,
        details: str = "",
        action: tuple[str, Callable[[], Any]] | None = None,
    ) -> None:
        """``details`` come with a problem, which is shown in red."""
        self.setProperty("kind", "problem" if details else "")
        self.style().unpolish(self)
        self.style().polish(self)
        self.text.setText(text)
        self.details = details
        self.copy.setVisible(bool(details))
        self.action.setVisible(action is not None)
        if action is not None:
            self.action.setText(action[0])
            self._act = action[1]
        self.setVisible(bool(text))

    def clear(self) -> None:
        self.show_text("")

    def _copy(self) -> None:
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(self.details)
        self.copy.setText("Copied")
        QTimer.singleShot(1500, self._copy_again)  # a method: not called once deleted

    def _copy_again(self) -> None:
        self.copy.setText("Copy details")
