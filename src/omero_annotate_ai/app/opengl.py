"""Whether images can be drawn on this screen, and with what.

Windows without a graphics driver (a remote desktop, a virtual computer) has only
OpenGL 1.1. Qt then draws with Mesa on the processor, which comes with it, but vispy and
PyOpenGL, with which napari draws, would still ask Windows. :func:`missing_opengl` gives
them the library that Qt took.
"""

from __future__ import annotations

import ctypes
import sys
from typing import Any

from qtpy.QtGui import QGuiApplication, QOffscreenSurface, QOpenGLContext

_MESA = "opengl32sw.dll"


def missing_opengl() -> str:
    """Why images cannot be drawn on this screen, in words for the user; empty when they
    can. Call it before :mod:`.canvas` is imported: napari looks for OpenGL then, and
    fails in the middle of a page without it."""
    if QGuiApplication.platformName() == "offscreen":  # tests: nothing is drawn
        return ""
    surface = QOffscreenSurface()
    surface.create()
    context = QOpenGLContext()
    if context.create() and context.makeCurrent(surface):
        works = context.format().version() >= (2, 1)
        context.doneCurrent()
        if works:
            if sys.platform == "win32":
                _draw_as_qt_does()
            return ""
    return (
        "Images cannot be drawn on this screen: that needs OpenGL 2.1. Install the driver "
        "of the graphics card, or Mesa. Over a remote desktop it may be missing; then "
        "work at the computer itself."
    )


def _draw_as_qt_does() -> None:
    windows: Any = ctypes
    kernel = windows.WinDLL("kernel32")
    kernel.GetModuleHandleW.restype = ctypes.c_void_p
    module = kernel.GetModuleHandleW(ctypes.c_wchar_p(_MESA))
    if not module or "OpenGL" in sys.modules:  # the driver is good, or it is done
        return
    path = ctypes.create_unicode_buffer(32768)
    kernel.GetModuleFileNameW(ctypes.c_void_p(module), path, len(path))
    loader, library = windows.windll, windows.WinDLL
    loader.opengl32 = library(path.value)  # what vispy asks for
    # PyOpenGL loads it by name or by path, once, while it is imported.
    loader._dlltype = lambda name, mode=ctypes.DEFAULT_MODE: library(
        path.value if "opengl32" in name.lower() else name, mode
    )
    try:
        import OpenGL.platform  # noqa: F401
    finally:
        loader._dlltype = library
