"""The "Segment with model" integration without napari-multi-segmenter, or with a broken one."""

import pytest

from omero_annotate_ai import presegment


def test_available_is_false_without_the_package(monkeypatch):
    monkeypatch.setattr(presegment.importlib.util, "find_spec", lambda name: None)
    assert presegment.available() is False


@pytest.mark.parametrize(
    "error", [ImportError("no module"), AttributeError("no on_proposal")]
)
def test_a_broken_package_does_not_block_annotation(monkeypatch, caplog, error):
    from unittest.mock import MagicMock

    def import_module(name):
        raise error

    monkeypatch.setattr(presegment.importlib, "import_module", import_module)
    tracker = presegment.PresegmentTracker()
    tracker.attach(MagicMock(), {}.get)  # must not raise
    assert tracker.widget is None
    assert tracker.collected() == {}
    assert "Segment with model" in caplog.text
    tracker.detach()


def test_no_direct_url_dependencies():
    # PyPI refuses a release whose metadata names a dependency by URL (git+https,
    # @ file:...), in extras too: napari-multi-segmenter is installed separately.
    import tomllib
    from pathlib import Path

    project = tomllib.loads(
        (Path(__file__).parents[1] / "pyproject.toml").read_text(encoding="utf-8")
    )["project"]
    requirements = list(project.get("dependencies", []))
    for extra in project.get("optional-dependencies", {}).values():
        requirements += extra
    assert [r for r in requirements if " @ " in r or "://" in r] == []
