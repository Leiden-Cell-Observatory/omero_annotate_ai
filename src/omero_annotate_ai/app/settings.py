# pyright: reportAttributeAccessIssue=false
"""What the app remembers between two starts."""

from __future__ import annotations

from qtpy.QtCore import QSettings

from ..bundle import home_dir


def settings() -> QSettings:
    """The app's settings file, ``<home>/app.ini`` (next to the training sets)."""
    path = home_dir(None) / "app.ini"
    path.parent.mkdir(parents=True, exist_ok=True)
    return QSettings(str(path), QSettings.Format.IniFormat)
