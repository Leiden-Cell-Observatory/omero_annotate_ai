"""The *Models* dialog, with a stand-in for the installer script."""

import json

import pytest

pytest.importorskip("qtpy")

from qtpy.QtWidgets import QMessageBox  # noqa: E402

from omero_annotate_ai.app import envs, models_dialog  # noqa: E402
from omero_annotate_ai.app.models import ModelWorkers  # noqa: E402
from omero_annotate_ai.app.models_dialog import ModelsDialog, state_words  # noqa: E402
from omero_annotate_ai.app.window import MainWindow  # noqa: E402

pytestmark = pytest.mark.napari

GOOD = {"ok": True, "device": "cuda:0", "seconds": 0.42}
STANDIN = """
import json, pathlib, sys
state = pathlib.Path(__file__).with_name("state.json")
status = json.loads(state.read_text())
arguments = sys.argv[3:]
if "--status" in arguments:
    print(json.dumps(status))
    sys.exit()
name = arguments[1]
model = next(m for m in status["models"] if m["model"] == name)
if name == "cellpose3":
    print("Installing Cellpose 3", flush=True)
    sys.stdin.read()  # until the app closes it
    print("Stopped. Start again to continue.")
    sys.exit(130)
if name == "stardist":
    print("The download from pypi.org failed.")
    sys.exit(2)
model["installed"] = None if "--remove" in arguments else {
    "test": {"ok": True, "device": "cpu", "seconds": 3.0}
}
state.write_text(json.dumps(status))
print("Done.")
"""


def status(writable: bool = True, **installed):
    return {
        "why": "The models use the RTX A4000.",
        "writable": writable,
        "app": None,
        "models": [
            {
                "model": model,
                "installed": installed.get(model),
                "refusal": "",
                "gb": 2.1,
            }
            for model in envs.MODELS
        ],
    }


@pytest.fixture
def window(qtbot, tmp_path):
    win = MainWindow(home=tmp_path / "home", models=ModelWorkers(prefix=lambda _: None))
    qtbot.addWidget(win)
    yield win
    win.close()


@pytest.fixture
def folder(tmp_path, monkeypatch):
    """An install folder with the stand-in installer."""
    setup = tmp_path / "Töst app" / "setup"
    setup.mkdir(parents=True)
    (setup / "install.py").write_text(STANDIN, "utf-8")
    monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(setup.parent / "envs"))
    return setup


def dialog(qtbot, window, folder, content) -> ModelsDialog:
    (folder / "state.json").write_text(json.dumps(content), "utf-8")
    shown = models_dialog.show_models(window)
    qtbot.waitUntil(lambda: shown.computer.text() == content["why"], timeout=10000)
    return shown


class TestModelsDialog:
    def test_what_is_installed_and_where_it_runs(self, qtbot, window, folder):
        shown = dialog(qtbot, window, folder, status(cellpose4={"test": GOOD}))
        row = shown.rows["cellpose4"]
        assert "0.4 seconds for a small image on the graphics card" in row.state.text()
        assert row.button.text() == "Remove"
        assert "2.1 GB" in shown.rows["stardist"].state.text()
        assert shown.rows["stardist"].button.text() == "Add"

    def test_removing_asks_with_what_adding_costs(
        self, qtbot, window, folder, monkeypatch
    ):
        asked, answer = [], [QMessageBox.StandardButton.Cancel]
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: asked.append(a[2]) or answer[0]
        )
        shown = dialog(qtbot, window, folder, status(cellpose4={"test": GOOD}))
        row = shown.rows["cellpose4"]
        row.button.click()
        assert "Adding it again takes about 2.1 GB" in asked[0]
        assert "models you trained do not run here" in asked[0]
        assert row.button.isEnabled() and row.button.text() == "Remove"
        answer[0] = QMessageBox.StandardButton.Yes
        row.button.click()
        qtbot.waitUntil(lambda: row.button.text() == "Add", timeout=10000)

    def test_add_a_model(self, qtbot, window, folder):
        shown = dialog(qtbot, window, folder, status())
        shown.rows["microsam"].button.click()
        assert not shown.rows["stardist"].button.isEnabled()  # one at a time
        qtbot.waitUntil(
            lambda: shown.rows["microsam"].button.text() == "Remove", timeout=10000
        )
        assert "the processor" in shown.rows["microsam"].state.text()
        assert shown.rows["stardist"].button.isEnabled()

    def test_a_failed_download_is_told_with_details(self, qtbot, window, folder):
        shown = dialog(qtbot, window, folder, status())
        (folder.parent / "install.log").write_text("error sending request")
        shown.rows["stardist"].button.click()
        qtbot.waitUntil(lambda: window.message.text.text() != "", timeout=10000)
        assert window.message.text.text() == "The download from pypi.org failed."
        assert "error sending request" in window.message.details

    def test_the_bar_follows_the_size(self, qtbot, window, folder):
        shown = dialog(qtbot, window, folder, status())
        shown.show_line("Installing StarDist: 0.6 of about 1.2 GB")
        assert shown.progress.value() / shown.progress.maximum() == 0.5
        shown.show_line("Trying it")  # no size: the bar only moves
        assert shown.progress.maximum() == 0

    def test_stop(self, qtbot, window, folder):
        shown = dialog(qtbot, window, folder, status())
        shown.rows["cellpose3"].button.click()
        qtbot.waitUntil(
            lambda: shown.line.text() == "Installing Cellpose 3", timeout=10000
        )
        shown.stop.click()
        row = shown.rows["cellpose3"]
        qtbot.waitUntil(lambda: row.button.isEnabled(), timeout=10000)
        assert window.message.text.text() == ""  # asked for: not a problem
        qtbot.wait(500)  # it looks again at what is installed
        assert shown.line.text().startswith("Stopped")  # and that stays

    def test_closing_the_dialog_leaves_it_going(self, qtbot, window, folder):
        shown = dialog(qtbot, window, folder, status())
        shown.rows["cellpose3"].button.click()
        qtbot.waitUntil(
            lambda: shown.line.text() == "Installing Cellpose 3", timeout=10000
        )
        shown.close()
        assert models_dialog.show_models(window) is shown
        assert shown.line.text() == "Installing Cellpose 3"
        shown.stop.click()
        qtbot.waitUntil(lambda: shown.line.text().startswith("Stopped"), timeout=10000)

    def test_a_shared_folder_that_cannot_be_changed(self, qtbot, window, folder):
        content = status(writable=False, cellpose4={"test": GOOD})
        (folder / "state.json").write_text(json.dumps(content), "utf-8")
        shown = models_dialog.show_models(window)
        qtbot.waitUntil(lambda: "shared folder" in shown.computer.text(), timeout=10000)
        assert all(row.button.isHidden() for row in shown.rows.values())

    def test_a_copy_without_the_installer(self, window, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path / "envs"))
        monkeypatch.setattr(envs, "installed", lambda: ("microsam",))
        shown = models_dialog.show_models(window)
        assert shown.rows["microsam"].state.text() == "Installed"
        assert "not made by its installer" in shown.computer.text()
        assert shown.rows["stardist"].button.isHidden()

    def test_the_sets_page_opens_it(self, window, tmp_path, monkeypatch):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path / "envs"))
        window.go_home()
        window.page.models.click()
        shown = window.findChild(ModelsDialog)
        assert shown is not None and shown.isVisible()


class TestVersionsForAPaper:
    app = {"python": "3.12.13", "packages": {"omero-annotate-ai": "0.6.1"}}
    cellpose = {
        "build_name": "NVIDIA, CUDA 13.0",
        "packages": {"cellpose": "4.2.1.1", "torch": "2.14.1+cu130"},
        "test": GOOD,
    }
    stardist = {
        "build_name": "NVIDIA, CUDA 13.0",
        "packages": {"stardist": "0.9.2", "tensorflow-cpu": "2.20.0"},
        "test": {"ok": True, "device": "cpu", "seconds": 1.0},
    }

    def test_one_sentence_with_every_version(self):
        content = status(cellpose4=self.cellpose, stardist=self.stardist)
        content["app"] = self.app
        assert models_dialog.methods_text(content) == (
            "Objects were outlined with OMERO Annotate 0.6.1 (Python 3.12.13), using "
            "Cellpose 4.2.1.1 (PyTorch 2.14.1, on a graphics card, NVIDIA, CUDA 13.0); "
            "StarDist 0.9.2 (TensorFlow 2.20.0, on the processor)."
        )

    def test_copy(self, qtbot, qapp, window, folder):
        content = status(cellpose4=self.cellpose)
        content["app"] = self.app
        shown = dialog(qtbot, window, folder, content)
        shown.copy.click()
        assert "Cellpose 4.2.1.1" in qapp.clipboard().text()


class TestWords:
    def test_states(self):
        entry = {"installed": None, "refusal": "No.", "gb": 2.0}
        assert state_words(entry) == "No."
        entry["installed"] = {"test": {"ok": False, "problem": "no weights."}}
        assert "did not work when tried: no weights." in state_words(entry)
        entry["installed"] = {"test": {"ok": True, "device": "mps", "seconds": 1}}
        assert "on the Mac's graphics chip" in state_words(entry)

    def test_the_script_is_next_to_the_environments(self, monkeypatch, tmp_path):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path / "envs"))
        assert models_dialog.installer_script() == tmp_path / "setup" / "install.py"
