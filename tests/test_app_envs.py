"""Where the model environments are."""

import sys
from pathlib import Path

import pytest

from omero_annotate_ai.app import envs

pytestmark = pytest.mark.unit


def fake_env(folder: Path, windows: bool = False) -> Path:
    exe = folder / ("Scripts/python.exe" if windows else "bin/python")
    exe.parent.mkdir(parents=True)
    exe.write_text("")
    return folder


class TestEnvs:
    def test_root_follows_the_environment_variable(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path))
        assert envs.root() == tmp_path

    def test_root_defaults_next_to_the_apps_environment(self, monkeypatch):
        monkeypatch.delenv("OMERO_ANNOTATE_ENVS", raising=False)
        assert envs.root() == Path(sys.prefix).parent / "envs"

    def test_an_installed_environment_is_found(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path))
        fake_env(tmp_path / "cellpose4")
        fake_env(tmp_path / "stardist", windows=True)
        assert envs.prefix("cellpose4") == tmp_path / "cellpose4"
        assert envs.prefix("stardist") == tmp_path / "stardist"
        assert {"cellpose4", "stardist"} <= set(envs.installed())

    def test_an_empty_folder_is_not_an_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path))
        (tmp_path / "cellpose3").mkdir()
        monkeypatch.setattr(envs, "_here", lambda model: False)
        assert envs.prefix("cellpose3") is None
        assert envs.installed() == ()

    def test_a_model_importable_here_runs_on_this_python(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path))
        monkeypatch.setattr(envs, "_here", lambda model: model == "microsam")
        assert envs.prefix("microsam") == Path(sys.prefix)
        assert envs.installed() == ("microsam",)

    def test_unknown_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            envs.prefix("yolo")

    def test_weights_are_in_the_install_folder(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path / "envs"))
        monkeypatch.delenv("MICROSAM_CACHEDIR", raising=False)
        assert envs.weights("microsam") == {}  # not made by the installer
        (tmp_path / "weights").mkdir()
        folder = str(tmp_path / "weights" / "microsam")
        assert envs.weights("microsam") == {"MICROSAM_CACHEDIR": folder}
        monkeypatch.setenv("MICROSAM_CACHEDIR", "/mine")
        assert envs.weights("microsam") == {}  # the user's own choice

    def test_no_nvidia_smi_means_no_gpu(self, monkeypatch):
        monkeypatch.setattr("shutil.which", lambda name: None)
        assert envs.has_nvidia() is False
