"""The installer: which PyTorch build a computer gets, the commands, and cleaning up.

uv is replaced by a recorder that makes empty environments; nothing is downloaded.
``.github/workflows/installer.yml`` does the real thing on each platform.
"""

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from omero_annotate_ai.app import envs

pytestmark = pytest.mark.unit

ROOT = Path(__file__).parent.parent


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / f"installer/{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up
    spec.loader.exec_module(module)
    return module


install = load("install")
check = load("check")

LINUX = install.Computer("Linux", "x86_64", (2, 35))
LINUX_ARM = install.Computer("Linux", "aarch64", (2, 39))
WINDOWS = install.Computer("Windows", "AMD64")
MAC = install.Computer("Darwin", "arm64", (15, 1))


def with_card(computer, **card):
    fields = {"system": computer.system, "machine": computer.machine}
    return install.Computer(**fields, version=computer.version, **card)


def nvidia(generation: float, driver: str):
    return install.Nvidia("RTX", driver, generation)


class Uv:
    """Stands in for uv and check.py: records commands, makes empty environments."""

    def __init__(self) -> None:
        self.commands: list[list[str]] = []
        self.environments: list[dict[str, str]] = []
        self.fail_at = ""
        self.test = {"ok": True, "device": "cpu", "seconds": 1.0}
        self.next_tests: list[dict[str, Any]] = []  # used before `test`

    def __call__(self, command, env) -> str:
        self.commands.append(list(command))
        self.environments.append(dict(env))
        if self.fail_at and self.fail_at in command:
            raise install.CommandFailed(
                "error: Failed to fetch: `https://download.pytorch.org/whl/torch.whl`\n"
                "  Caused by: error sending request"
            )
        if "venv" in command:
            python = install.python_in(Path(command[-1]))
            python.parent.mkdir(parents=True)
            python.write_text("")
            assets = "lib/python3.12/site-packages/omero_annotate_ai/app/assets"
            (Path(command[-1]) / assets).mkdir(parents=True)
            (Path(command[-1]) / assets / "icon.png").write_bytes(b"png")
        if "freeze" in command:
            return "torch==2.14.1\nzeroc-ice @ https://example.org/a-b/zeroc_ice-3.6.5-cp312.whl\n"
        if "check.py" not in command[1]:
            return ""
        model = "--models" in command and self.next_tests
        return json.dumps(self.next_tests.pop(0) if model else self.test)

    def tries(self) -> int:
        """How often a model was tried."""
        return sum("--models" in command for command in self.commands)

    def syncs(self) -> list[str]:
        """``group`` or ``group+extra`` of every ``uv sync``."""
        found = []
        for command in self.commands:
            if "sync" in command:
                name = command[command.index("--group") + 1]
                if "--extra" in command:
                    name += "+" + command[command.index("--extra") + 1]
                found.append(name)
        return found


def package(folder: Path, code: str) -> None:
    wheel = folder / "setup" / "omero_annotate_ai-0.6.1-py3-none-any.whl"
    with zipfile.ZipFile(wheel, "w") as content:
        content.writestr("omero_annotate_ai/__init__.py", code)


@pytest.fixture
def uv():
    return Uv()


@pytest.fixture
def target(tmp_path, monkeypatch):
    """A folder as install.sh leaves it, with a space and an umlaut in its name."""
    folder = tmp_path / "Maria's Töst folder"
    (folder / "setup").mkdir(parents=True)
    (folder / "setup" / "uv.lock").write_text("locked")
    package(folder, "one")
    monkeypatch.setattr(install, "SIZE", dict.fromkeys(install.SIZE, 0.0))
    monkeypatch.setattr(install, "TORCH_SIZE", dict.fromkeys(install.TORCH_SIZE, 0.0))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.delenv("XDG_DATA_HOME", raising=False)
    monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(folder / "envs"))
    monkeypatch.setattr(envs, "_here", lambda model: False)
    return folder


def installer(target, uv, computer=LINUX, torch="auto"):
    return install.Installer(
        target, computer, install.choose_build(computer, torch), uv
    )


class TestWhichBuild:
    @pytest.mark.parametrize(
        ("computer", "extra"),
        [
            (LINUX, "cpu"),
            (WINDOWS, "cpu"),
            (LINUX_ARM, "cpu"),
            (MAC, "cpu"),  # Apple's wheels, which hold MPS
            (with_card(LINUX, nvidia=nvidia(8.6, "580.65.06")), "cu130"),
            (with_card(WINDOWS, nvidia=nvidia(8.9, "591.44")), "cu130"),
            (with_card(LINUX, nvidia=nvidia(8.6, "550.54")), "cu126"),
            (with_card(LINUX, nvidia=nvidia(6.1, "580.65")), "cu126"),  # GTX 1080
            (with_card(LINUX, nvidia=nvidia(12.0, "580.65")), "cu130"),  # RTX 50
            (with_card(LINUX, nvidia=nvidia(12.0, "570.10")), "cpu"),
            (with_card(LINUX, nvidia=nvidia(8.6, "470.10")), "cpu"),
            (with_card(WINDOWS, nvidia=nvidia(8.6, "527.10")), "cpu"),
            (with_card(LINUX, nvidia=nvidia(3.5, "470.10")), "cpu"),
            (with_card(LINUX_ARM, nvidia=nvidia(10.0, "580.65")), "cu130"),
            (with_card(LINUX_ARM, nvidia=nvidia(7.5, "580.65")), "cpu"),
            (with_card(LINUX, amd=install.Amd("gfx1100")), "rocm72"),
            (with_card(LINUX, amd=install.Amd("gfx1036")), "cpu"),
            (with_card(LINUX, amd=install.Amd("gfx1100", usable=False)), "cpu"),
            (with_card(LINUX_ARM, amd=install.Amd("gfx1100")), "cpu"),
        ],
    )
    def test_per_computer(self, computer, extra):
        assert install.choose_build(computer).extra == extra

    def test_an_old_driver_says_which_one_to_install(self):
        card = with_card(LINUX, nvidia=nvidia(12.0, "570.10"))
        assert "Update it to 580" in install.choose_build(card).why

    def test_amd_on_arm_says_why_it_is_the_processor(self):
        why = install.choose_build(with_card(LINUX_ARM, amd=install.Amd("gfx1100"))).why
        assert "no build for AMD cards (ROCm) on ARM" in why
        assert "processor" in why

    def test_no_permission_for_the_amd_card_says_which_group(self):
        amd = install.Amd("gfx1100", usable=False)
        assert "render" in install.choose_build(with_card(LINUX, amd=amd)).why

    def test_a_build_can_be_asked_for(self):
        assert install.choose_build(LINUX, "cuda").extra == "cu130"
        assert install.choose_build(LINUX, "rocm").extra == "rocm72"
        card = with_card(LINUX, nvidia=nvidia(8.6, "580.65"))
        assert install.choose_build(card, "cpu").extra == "cpu"
        with pytest.raises(install.Unsupported, match="only for Linux"):
            install.choose_build(WINDOWS, "rocm")

    def test_tensorflow_uses_the_card_only_for_nvidia_on_linux(self):
        card = nvidia(8.6, "580.65")
        for computer, expected in (
            (with_card(LINUX, nvidia=card), "stardist-cuda"),
            (with_card(WINDOWS, nvidia=card), "stardist"),
            (with_card(LINUX, amd=install.Amd("gfx1100")), "stardist"),
        ):
            build = install.choose_build(computer)
            assert install.group("stardist", build, computer) == expected


class TestThisComputer:
    def test_the_newest_nvidia_card_counts(self, monkeypatch):
        answer = "Quadro P400, 580.65.06, 6.1\nNVIDIA RTX A4000, 580.65.06, 8.6\n"
        monkeypatch.setattr(install.shutil, "which", lambda name: "nvidia-smi")
        monkeypatch.setattr(
            install.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a, 0, answer, ""),
        )
        card = install.find_nvidia()
        assert card == install.Nvidia("NVIDIA RTX A4000", "580.65.06", 8.6)

    def test_a_driver_that_does_not_answer_is_no_card(self, monkeypatch):
        monkeypatch.setattr(install.shutil, "which", lambda name: "nvidia-smi")
        monkeypatch.setattr(
            install.subprocess,
            "run",
            lambda *a, **k: subprocess.CompletedProcess(a, 9, "failed, x, y", ""),
        )
        assert install.find_nvidia() is None

    def test_amd_chips_from_the_kernel(self, tmp_path):
        # A processor, its small built-in GPU and a card, as amdkfd lists them.
        for number, version in enumerate((0, 100306, 110001)):
            node = tmp_path / str(number)
            node.mkdir()
            (node / "properties").write_text(
                f"simd_count 4\ngfx_target_version {version}\n"
            )
        device = tmp_path / "kfd"
        assert install.find_amd(tmp_path, device) == install.Amd("gfx1101", False)
        device.write_text("")
        assert install.find_amd(tmp_path, device) == install.Amd("gfx1101", True)

    def test_chip_names_are_hexadecimal(self, tmp_path):
        (tmp_path / "1").mkdir()
        (tmp_path / "1" / "properties").write_text("gfx_target_version 90010\n")
        amd = install.find_amd(tmp_path, tmp_path)
        assert amd is not None and amd.chip == "gfx90a"

    def test_no_amd_driver(self, tmp_path):
        assert install.find_amd(tmp_path / "none", tmp_path) is None

    @pytest.mark.parametrize(
        ("computer", "words"),
        [
            (install.Computer("Darwin", "x86_64", (15, 0)), "Apple processor"),
            (install.Computer("Darwin", "arm64", (13, 6)), "macOS 14"),
            (install.Computer("Windows", "ARM64"), "Windows for ARM"),
            (install.Computer("Linux", "x86_64", (2, 17)), "glibc 2.28"),
            (install.Computer("Linux", "x86_64", ()), "glibc 2.28"),  # Alpine
            (install.Computer("Linux", "riscv64", (2, 39)), "riscv64"),
            (install.Computer("FreeBSD", "amd64"), "FreeBSD"),
        ],
    )
    def test_computers_it_does_not_run_on_get_one_sentence(self, computer, words):
        text = install.refusal(computer)
        assert words in text
        assert "\n" not in text

    def test_supported_computers(self):
        for computer in (LINUX, LINUX_ARM, WINDOWS, MAC):
            assert install.refusal(computer) == ""

    def test_linux_on_arm_has_cellpose_only(self):
        possible = [
            m for m in install.MODELS if not install.model_refusal(m, LINUX_ARM)
        ]
        assert possible == ["cellpose4", "cellpose3"]


class TestInstall:
    def test_commands(self, target, uv):
        card = with_card(LINUX, nvidia=nvidia(8.6, "580.65"))
        assert installer(target, uv, card).install(["microsam", "stardist"])
        assert uv.syncs() == ["app", "microsam+cu130", "stardist-cuda"]
        assert all("--frozen" in c for c in uv.commands if "sync" in c)
        assert envs.installed() == ("microsam", "stardist")

    @pytest.mark.parametrize("computer", [LINUX, LINUX_ARM, MAC, WINDOWS])
    def test_the_processor_build_everywhere(self, target, uv, computer):
        installer(target, uv, computer).install(["cellpose4", "cellpose3"])
        assert uv.syncs() == ["app", "cellpose4+cpu", "cellpose3+cpu"]

    def test_the_package_itself_goes_where_it_is_needed(self, target, uv):
        installer(target, uv).install(["microsam", "cellpose4"])
        wheels = [c for c in uv.commands if c[-1].endswith(".whl")]
        assert [Path(c[c.index("--python") + 1]).parts[-3] for c in wheels] == [
            ".app-new",
            ".cellpose4-new",
        ]
        assert all("--no-deps" in c for c in wheels)

    def test_everything_stays_in_the_folder(self, target, uv, monkeypatch):
        monkeypatch.setenv("PYTHONPATH", "/somewhere")
        monkeypatch.setenv("UV_CACHE_DIR", "/elsewhere")
        installer(target, uv).install([])
        for env in uv.environments:
            assert "PYTHONPATH" not in env
            assert env.get("UV_CACHE_DIR", str(target / "cache")) == str(
                target / "cache"
            )
        sync = next(i for i, c in enumerate(uv.commands) if "sync" in c)
        assert uv.environments[sync]["UV_PROJECT_ENVIRONMENT"] == str(
            target / ".app-new"
        )

    def test_each_environment_records_what_was_installed(self, target, uv):
        installer(target, uv).install(["cellpose4"])
        record = json.loads((target / "envs/cellpose4/installed.json").read_text())
        assert record["packages"] == {
            "torch": "2.14.1",
            "zeroc-ice": "3.6.5",
        }
        assert record["build"] == "cpu"
        assert record["python"] == install.PYTHON
        assert record["test"] == uv.test

    def test_a_failed_download_leaves_no_model(self, target, uv):
        uv.fail_at = "sync"
        with pytest.raises(install.Refused) as refused:
            installer(target, uv).install(["cellpose4"])
        assert "download.pytorch.org" in str(refused.value)
        assert "\n" not in str(refused.value)
        assert envs.installed() == ()
        assert not list(target.glob(".*")) and not list(target.glob("envs/*"))

    def test_a_failed_update_keeps_the_old_environment(self, target, uv):
        installer(target, uv).install(["cellpose4"])
        (target / "setup" / "uv.lock").write_text("newer")
        uv.fail_at = "sync"
        with pytest.raises(install.Refused):
            installer(target, uv).install([])
        assert envs.installed() == ("cellpose4",)

    def test_running_again_adds_models_and_keeps_the_rest(self, target, uv):
        installer(target, uv).install(["cellpose4"])
        uv.commands.clear()
        installer(target, uv).install(["stardist"])
        assert uv.syncs() == ["stardist"]
        assert envs.installed() == ("cellpose4", "stardist")

    def test_a_newer_installer_updates_what_is_there(self, target, uv):
        installer(target, uv).install(["cellpose4"])
        uv.commands.clear()
        (target / "setup" / "uv.lock").write_text("newer")
        installer(target, uv).install([])
        assert uv.syncs() == ["app", "cellpose4+cpu"]
        assert uv.commands[-1][-2:] == ["cache", "clean"]  # the old versions

    def test_other_code_of_the_app_leaves_the_models_without_it(self, target, uv):
        installer(target, uv).install(["microsam", "cellpose4"])
        uv.commands.clear()
        package(target, "two")
        installer(target, uv).install([])
        assert uv.syncs() == ["app", "cellpose4+cpu"]

    def test_another_build_replaces_only_the_model_asked_for(self, target, uv):
        installer(target, uv).install(["microsam", "cellpose4"])
        uv.commands.clear()
        installer(target, uv, torch="cuda").install(["cellpose4"])
        assert uv.syncs() == ["cellpose4+cu130"]

    def test_a_model_that_fails_its_test_is_reported_and_tried_again(
        self, target, uv, capsys
    ):
        good, uv.test = uv.test, {"ok": False, "problem": "no weights."}
        assert not installer(target, uv).install(["cellpose4"])
        assert "did not pass its test: no weights." in capsys.readouterr().out
        uv.test = good
        uv.commands.clear()
        assert installer(target, uv).install(["cellpose4"])
        assert "cellpose4+cpu" in uv.syncs()

    def test_a_gpu_build_that_finds_no_card_is_told(self, target, uv, capsys):
        installer(target, uv, torch="cuda").install(["cellpose4"])
        assert "did not find the card" in capsys.readouterr().out

    @pytest.mark.parametrize(
        ("computer", "torch"), [(MAC, "auto"), (LINUX, "cuda"), (LINUX, "rocm")]
    )
    def test_a_gpu_that_computes_wrongly_is_not_used(
        self, target, uv, capsys, computer, torch
    ):
        wrong = {"ok": False, "device": "mps", "problem": "it outlined 0 of 9."}
        uv.next_tests = [wrong]
        assert installer(target, uv, computer, torch).install(["cellpose4"])
        told = capsys.readouterr().out
        assert "will use the processor. On the card: it outlined 0 of 9." in told
        assert "works: 1.0 seconds for a small image on the processor" in told
        assert "did not find the card" not in told
        assert envs.processor_only("cellpose4")
        record = json.loads((target / "envs/cellpose4/installed.json").read_text())
        assert record["test"]["ok"] and record["gpu_test"] == wrong

    def test_a_model_wrong_on_the_processor_too(self, target, uv):
        uv.test = {"ok": False, "problem": "no weights."}
        assert not installer(target, uv, MAC).install(["cellpose4"])
        assert uv.tries() == 2 and not envs.processor_only("cellpose4")

    def test_without_a_gpu_a_model_is_tried_once(self, target, uv):
        uv.test = {"ok": False, "problem": "no weights."}
        assert not installer(target, uv).install(["cellpose4"])
        assert uv.tries() == 1

    def test_the_app_never_replaces_itself(self, target, uv, monkeypatch):
        installer(target, uv).install([])
        uv.commands.clear()
        monkeypatch.setattr(sys, "executable", str(target / "app/bin/python"))
        uv.test = {"ok": True, "device": "cpu", "seconds": 1.0}
        installer(target, uv).install(["stardist"])
        assert uv.syncs() == ["stardist"]

    def test_too_little_room(self, target, uv, monkeypatch):
        monkeypatch.setitem(install.SIZE, "app", 1e6)
        with pytest.raises(install.Refused, match="GB is free"):
            installer(target, uv).install([])
        assert uv.commands == []

    def test_stop_ends_the_command_that_runs(self, target):
        real = install.Installer(target, LINUX, install.choose_build(LINUX))
        read, write = install.os.pipe()
        install.os.close(write)  # the app closed it: stop
        with install.os.fdopen(read) as stream, pytest.raises(KeyboardInterrupt):
            real.stop_with(stream)
            real._run([sys.executable, "-c", "import time; time.sleep(60)"], {})


class TestCommandLine:
    def run(self, target, uv, *arguments, computer=LINUX):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(install, "this_computer", lambda: computer)
            return install.main(["--target", str(target), *arguments], uv)

    def test_without_a_terminal_the_usual_models_are_installed(self, target, uv):
        assert self.run(target, uv) == 0
        assert envs.installed() == ("microsam", "cellpose4")

    def test_linux_on_arm_leaves_out_what_does_not_exist(self, target, uv, capsys):
        assert self.run(target, uv, computer=LINUX_ARM) == 0
        assert envs.installed() == ("cellpose4",)
        assert (
            "micro-SAM cannot be installed on Linux for ARM" in capsys.readouterr().out
        )

    def test_a_model_asked_for_that_does_not_exist_stops_at_once(self, target, uv):
        code = self.run(target, uv, "--models", "stardist", computer=LINUX_ARM)
        assert code == 3
        assert uv.commands == []

    def test_status_for_the_models_window(self, target, uv, capsys):
        self.run(target, uv, "--models", "cellpose4")
        capsys.readouterr()
        assert self.run(target, uv, "--status") == 0
        status = json.loads(capsys.readouterr().out)
        states = {m["model"]: m["installed"] is not None for m in status["models"]}
        assert states == {
            "microsam": False,
            "cellpose4": True,
            "cellpose3": False,
            "stardist": False,
        }
        assert status["writable"]

    def test_remove_one_model(self, target, uv):
        self.run(target, uv)
        (target / "weights" / "microsam").mkdir()
        assert self.run(target, uv, "--remove", "microsam") == 0
        assert envs.installed() == ("cellpose4",)
        assert not (target / "weights" / "microsam").exists()
        assert uv.commands[-1][-2:] == ["cache", "clean"]

    def test_unknown_model(self, target, uv, capsys):
        with pytest.raises(SystemExit):
            self.run(target, uv, "--models", "yolo")
        assert "unknown model yolo" in capsys.readouterr().err


@pytest.mark.skipif(sys.platform == "win32", reason="the Windows setup makes its own")
class TestMenuAndUninstall:
    def test_the_start_script_passes_a_difficult_path_on(self, target):
        python = target / "app/bin/python"
        python.parent.mkdir(parents=True)
        python.write_text('#!/bin/sh\necho "$0|$1 $2 $3"\n')
        python.chmod(0o755)
        install.write_scripts(target, "Linux")
        done = subprocess.run(
            [str(target / "omero-annotate"), "--theme=light"],
            capture_output=True,
            text=True,
            check=True,
        )
        assert done.stdout.strip() == f"{python}|-m omero_annotate_ai.app --theme=light"

    def test_linux_menu_entry(self, target, uv):
        installer(target, uv).install([])
        install.make_shortcut(target, "Linux")
        entry = install.shortcut_path("Linux").read_text("utf-8")
        assert f'Exec="{target}/omero-annotate"\n' in entry
        install.remove_shortcut(target / "other", "Linux")
        assert install.shortcut_path("Linux").exists()  # another copy's entry
        install.remove_shortcut(target, "Linux")
        assert not install.shortcut_path("Linux").exists()

    def test_mac_application(self, target, uv):
        import plistlib

        installer(target, uv, MAC).install([])
        install.make_shortcut(target, "Darwin")
        contents = install.shortcut_path("Darwin") / "Contents"
        plist = plistlib.loads((contents / "Info.plist").read_bytes())
        assert (contents / "MacOS" / plist["CFBundleExecutable"]).stat().st_mode & 0o111
        icon = (contents / "Resources" / "icon.icns").read_bytes()
        assert icon[:4] == b"icns" and int.from_bytes(icon[4:8], "big") == len(icon)
        install.remove_shortcut(target, "Darwin")
        assert not contents.parent.exists()

    def test_uninstall_removes_all_but_the_training_sets_and_says_so(
        self, target, uv, capsys, monkeypatch, tmp_path
    ):
        sets = tmp_path / "my sets"
        sets.mkdir()
        monkeypatch.setenv("OMERO_ANNOTATE_AI_HOME", str(sets))
        made = installer(target, uv)
        made.install(["cellpose4"])
        install.write_scripts(target, "Linux")
        install.make_shortcut(target, "Linux")
        made.uninstall()
        assert not target.exists()
        assert not install.shortcut_path("Linux").exists()
        assert sets.exists()
        assert f"training sets are kept, in {sets}" in capsys.readouterr().out

    def test_uninstall_leaves_files_it_did_not_make(self, target, uv, capsys):
        made = installer(target, uv)
        made.install([])
        (target / "thesis.docx").write_text("")
        made.uninstall()
        assert [p.name for p in target.iterdir()] == ["thesis.docx"]
        assert "thesis.docx" in capsys.readouterr().out

    def test_uninstall_leaves_a_folder_that_is_not_the_app(self, tmp_path, uv):
        (tmp_path / "python").mkdir()
        with pytest.raises(install.Refused, match="is not installed in"):
            installer(tmp_path, uv).uninstall()
        assert (tmp_path / "python").exists()

    def test_uninstall_says_what_it_could_not_remove(self, target, uv, monkeypatch):
        made = installer(target, uv)
        made.install([])
        monkeypatch.setattr(install.shutil, "rmtree", lambda *_, **__: None)
        with pytest.raises(install.Refused, match="Close OMERO Annotate"):
            made.uninstall()

    @pytest.mark.parametrize(("answer", "left"), [("", True), ("y", False)])
    def test_uninstall_asks_in_a_terminal(self, target, uv, monkeypatch, answer, left):
        monkeypatch.setattr(install, "this_computer", lambda: LINUX)
        installer(target, uv).install([])
        monkeypatch.setattr(install.sys.stdin, "isatty", lambda: True, raising=False)
        monkeypatch.setattr("builtins.input", lambda _: answer)
        assert install.main(["--target", str(target), "--uninstall"], uv) == 0
        assert target.exists() is left

    @pytest.mark.skipif(sys.platform == "win32", reason="install.sh")
    def test_install_sh_keeps_out_of_a_folder_with_other_files(self, tmp_path):
        (tmp_path / "python").mkdir()
        done = subprocess.run(
            ["sh", str(ROOT / "install.sh"), "--target", str(tmp_path)],
            capture_output=True,
            text=True,
        )
        assert done.returncode == 1
        assert "already has a folder python" in done.stderr
        assert [p.name for p in tmp_path.iterdir()] == ["python"]

    @pytest.fixture
    def released(self, tmp_path):
        """install.sh as attached to a release, a stand-in for curl that hands out
        ``bundle.tar.gz``, and a current folder with a planted installer."""
        here = tmp_path / "downloads"
        (here / "installer").mkdir(parents=True)
        (here / "installer" / "install.py").write_text("planted")
        (here / "installer" / "uv.lock").write_text("planted")
        bundle = tmp_path / "bundle.tar.gz"
        bundle.write_bytes(b"not the bundle of the release")
        (tmp_path / "bin").mkdir()
        curl = tmp_path / "bin" / "curl"
        curl.write_text(
            f'#!/bin/sh\nwhile [ "$1" != -o ]; do shift; done\ncp "{bundle}" "$2"\n'
        )
        curl.chmod(0o755)
        shell = (ROOT / "install.sh").read_text("utf-8")
        shell = shell.replace('RELEASE=""', 'RELEASE="app-v9"', 1)
        return here, shell.replace('RELEASE_SUM=""', f'RELEASE_SUM="{"0" * 64}"', 1)

    @pytest.mark.skipif(sys.platform == "win32", reason="install.sh")
    def test_piped_it_takes_the_checked_release_not_the_current_folder(
        self, tmp_path, released
    ):
        here, shell = released
        target = tmp_path / "target"
        done = subprocess.run(
            ["sh", "-s", "--", "--target", str(target)],
            input=shell,
            cwd=here,
            env={"PATH": f"{tmp_path / 'bin'}:/usr/bin:/bin", "HOME": str(tmp_path)},
            capture_output=True,
            text=True,
        )
        assert done.returncode == 1
        assert "Downloading OMERO Annotate app-v9" in done.stdout
        assert "installer.tar.gz is damaged" in done.stderr
        assert not (target / "setup").exists()

    def test_weights_are_readable_for_everybody(self, tmp_path):
        weights = tmp_path / "cellpose4" / "cpsam_v2"
        weights.parent.mkdir()
        weights.write_text("")
        weights.chmod(0o600)
        umask = install.os.umask(0o022)
        try:
            install._let_everybody_read(tmp_path)
        finally:
            install.os.umask(umask)
        assert weights.stat().st_mode & 0o777 == 0o644


class TestLockedVersions:
    project = tomllib.loads((ROOT / "installer/pyproject.toml").read_text("utf-8"))

    def test_every_build_and_environment_is_locked(self):
        assert set(self.project["project"]["optional-dependencies"]) == set(
            install.BUILDS
        )
        assert set(self.project["dependency-groups"]) == set(install.SIZE)
        assert set(install.MODELS) == set(envs.MODELS)

    def test_ice_for_every_platform_and_pytorch_for_every_build(self):
        lock = tomllib.loads((ROOT / "installer/uv.lock").read_text("utf-8"))
        packages = lock["package"]
        ice = [p["source"]["url"] for p in packages if p["name"] == "zeroc-ice"]
        for part in ("linux_2_28_x86_64", "aarch64", "macosx", "win_amd64"):
            assert any(part in url for url in ice), part
        torch = {p["version"] for p in packages if p["name"] == "torch"}
        for build in ("cpu", "cu126", "cu130", "rocm7.2"):
            assert f"2.14.1+{build}" in torch

    def test_training_elsewhere_uses_the_same_versions(self):
        pytest.importorskip("qtpy")
        from omero_annotate_ai.app.training import _PACKAGES

        lock = tomllib.loads((ROOT / "installer/uv.lock").read_text("utf-8"))
        locked = {f"{p['name']}=={p.get('version')}" for p in lock["package"]}
        assert set(_PACKAGES) - {"tifffile"} <= locked

    def test_the_windows_setup_removes_only_folders_it_checked(self):
        inno = (ROOT / "installer/OMEROAnnotate.iss").read_text("utf-8")
        removed = re.findall(r'^Type: filesandordirs; Name: "{app}\\(\w+)"', inno, re.M)
        checked = re.findall(r"Occupied\('(\w+)'\)", inno)
        assert removed and sorted(removed) == sorted(checked)

    def test_the_scripts_agree_on_python_and_uv(self):
        shell = (ROOT / "install.sh").read_text("utf-8")
        windows = (ROOT / "installer/build-windows.ps1").read_text("utf-8")
        inno = (ROOT / "installer/OMEROAnnotate.iss").read_text("utf-8")
        assert f"\nPYTHON={install.PYTHON}\n" in shell
        assert f'#define Python "{install.PYTHON}"' in inno
        uv = re.search(r"^UV_VERSION=(\S+)$", shell, re.MULTILINE)
        assert uv is not None and f'$UvVersion = "{uv.group(1)}"' in windows


class TestCheck:
    class Workers:
        def __init__(self, labels):
            self.labels = labels

        def propose(self, model, image, params):
            return self.labels

        def device(self, model):
            return "cuda:0"

    def test_objects_found(self):
        _, labels = check.made_up_image()
        outcome = check.try_model(self.Workers(labels), "cellpose4")
        assert outcome["ok"] and outcome["found"] == 9
        assert outcome["device"] == "cuda:0"
        json.dumps(outcome)

    def test_a_model_that_finds_nothing_does_not_pass(self):
        nothing = np.zeros((check.SIZE, check.SIZE), np.uint32)
        outcome = check.try_model(self.Workers(nothing), "stardist")
        assert not outcome["ok"]
        assert "0 of 9" in outcome["problem"]
