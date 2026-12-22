# pyright: reportGeneralTypeIssues=false
# (conda's PyQt6 ships no type stubs, so Qt classes are unknown to pyright.)
"""What the window (:mod:`.window`) asks of the page it shows."""

from __future__ import annotations

from typing import Any

from qtpy.QtWidgets import QWidget


class Page(QWidget):
    """A page of the window. The defaults are for a page to which it does not matter."""

    job: Any = None
    """The background work this page is about: the window's line about it is hidden."""

    def busy_reason(self) -> str:
        """What is lost if the window closes now, in a sentence; empty for nothing."""
        return ""

    def connection_changed(self) -> None:
        """Another user or another OMERO group was chosen."""

    def theme_changed(self) -> None:
        """Light or dark was chosen."""

    def close_page(self) -> None:
        """The page goes away: stop what it does, and take no more answers."""
