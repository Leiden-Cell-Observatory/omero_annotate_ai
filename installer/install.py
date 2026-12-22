"""Install the OMERO Annotate app and its models into one folder.

    install.py --target DIR [--models microsam,cellpose4] [--torch auto]
    install.py --target DIR --remove stardist
    install.py --target DIR --shortcut      menu entry for this user (shared folder)
    install.py --target DIR --status        what is installed and possible, as JSON
    install.py --target DIR --uninstall

Everything lives in DIR: Python, one environment for the app (``app``), one per model
(``envs/<model>``), the models' weights and the download cache. ``setup`` holds this
script with uv, the lock file and the app's wheel, so the app can add models later.
Nothing needs administrator rights. Running it again adds models and keeps the rest.

Only the standard library: it runs before anything is installed. ``install.sh`` and the
Windows setup put uv, Python and the ``setup`` folder there and call it; standard output
is written for the user, one sentence per line, uv's own output goes to ``install.log``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import IO, Any

APP = "OMERO Annotate"
PYTHON = "3.12.13"
MODELS = {
    "microsam": "micro-SAM",
    "cellpose4": "Cellpose 4",
    "cellpose3": "Cellpose 3",
    "stardist": "StarDist",
}
DEFAULT_MODELS = ("microsam", "cellpose4")
WITH_PACKAGE = ("app", "microsam", "cellpose4", "cellpose3")
"""Environments that hold omero-annotate-ai itself (models are trained there)."""

RECORD = "installed.json"
"""In every environment: what was installed, for which hardware, and how it did."""

# GB on disk, measured on Linux; what is not PyTorch or TensorFlow, weights included.
SIZE = {
    "app": 1.2,
    "microsam": 2.5,
    "cellpose4": 2.1,
    "cellpose3": 0.8,
    "stardist": 2.0,
    "stardist-cuda": 6.5,
}
TORCH_SIZE = {"cpu": 0.7, "cu126": 6.4, "cu130": 5.4, "rocm72": 15.6}
"""PyTorch with the GPU libraries it needs. The environments share these files."""

ROCM_CARDS = frozenset(
    {"gfx900", "gfx906", "gfx908", "gfx90a", "gfx942", "gfx950", "gfx1030"}
    | {"gfx1100", "gfx1101", "gfx1102", "gfx1103", "gfx1150", "gfx1151"}
    | {"gfx1200", "gfx1201"}
)
"""The AMD chips PyTorch 2.14 for ROCm 7.2 is compiled for."""


class Refused(Exception):
    """Something that cannot be done or that failed; the message is for the user."""

    code = 2


class Unsupported(Refused):
    """This computer cannot run it: starting again will not help."""

    code = 3


def say(text: str) -> None:
    print(text, flush=True)


# --- this computer -----------------------------------------------------------------


@dataclass(frozen=True)
class Nvidia:
    name: str
    driver: str
    generation: float  # "compute capability": 7.5 is Turing (RTX 20), 12.0 Blackwell


@dataclass(frozen=True)
class Amd:
    chip: str  # gfx1100
    usable: bool = True  # this user may open /dev/kfd


@dataclass(frozen=True)
class Computer:
    system: str  # Linux, Darwin, Windows
    machine: str  # x86_64, aarch64, arm64, AMD64, ARM64
    version: tuple[int, ...] = ()  # of glibc or macOS; empty: unknown (musl)
    nvidia: Nvidia | None = None
    amd: Amd | None = None

    @property
    def arm(self) -> bool:
        return self.machine.lower() in ("aarch64", "arm64")


def _numbers(text: str) -> tuple[int, ...]:
    return tuple(int(n) for n in re.findall(r"\d+", text)[:2])


def find_nvidia() -> Nvidia | None:
    """The newest NVIDIA card its driver reports."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return None
    query = "--query-gpu=name,driver_version,compute_cap"
    try:
        done = subprocess.run(
            [exe, query, "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    cards = []
    for line in done.stdout.splitlines() if done.returncode == 0 else ():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 3 and re.fullmatch(r"\d+\.\d+", parts[2]):
            cards.append(Nvidia(parts[0], parts[1], float(parts[2])))
    return max(cards, key=lambda card: card.generation, default=None)


def find_amd(
    nodes: Path = Path("/sys/class/kfd/kfd/topology/nodes"),
    device: Path = Path("/dev/kfd"),
) -> Amd | None:
    """The AMD GPU Linux' compute driver (amdkfd) lists; one PyTorch can use first.

    ROCm itself need not be installed: PyTorch's wheels bring it. A processor's small
    built-in GPU is listed too, and is not one PyTorch supports.
    """
    chips = []
    for properties in sorted(nodes.glob("*/properties")):
        try:
            text = properties.read_text()
        except OSError:
            continue
        found = re.search(r"^gfx_target_version (\d+)$", text, re.MULTILINE)
        number = int(found.group(1)) if found else 0  # 0: the processor
        if number:
            major, minor, step = number // 10000, number // 100 % 100, number % 100
            chips.append(f"gfx{major}{minor:x}{step:x}")
    if not chips:
        return None
    chips.sort(key=lambda chip: chip not in ROCM_CARDS)
    return Amd(chips[0], os.access(device, os.R_OK | os.W_OK))


def this_computer() -> Computer:
    system, machine = platform.system(), platform.machine()
    version: tuple[int, ...] = ()
    if system == "Linux":
        name, number = platform.libc_ver()
        version = _numbers(number) if name == "glibc" else ()
    elif system == "Darwin":
        version = _numbers(platform.mac_ver()[0])
        if _translated():
            machine = "arm64"
    elif system == "Windows" and "ARM" in os.environ.get("PROCESSOR_IDENTIFIER", ""):
        machine = "ARM64"  # Python itself runs translated, and says AMD64
    return Computer(system, machine, version, find_nvidia(), find_amd())


def _translated() -> bool:
    """Whether this is an Intel Python on an Apple Silicon Mac."""
    done = subprocess.run(
        ["/usr/sbin/sysctl", "-n", "sysctl.proc_translated"],
        capture_output=True,
        text=True,
        check=False,
    )
    return done.stdout.strip() == "1"


def refusal(computer: Computer) -> str:
    """Why the app cannot be installed on this computer, or ``""``."""
    if computer.system == "Darwin":
        if not computer.arm:
            return (
                f"{APP} needs a Mac with an Apple processor (M1 or later): PyTorch and "
                "TensorFlow are no longer made for Intel Macs."
            )
        if computer.version < (14,):
            return f"{APP} needs macOS 14 or later, which PyTorch needs."
    elif computer.system == "Windows":
        if computer.arm:
            return (
                f"{APP} cannot be installed on Windows for ARM: OMERO's connection "
                "library (Ice 3.6) is not made for it."
            )
    elif computer.system == "Linux":
        if computer.machine not in ("x86_64", "aarch64"):
            return f"{APP} is not made for {computer.machine} processors."
        if computer.version < (2, 28):
            return (
                f"{APP} needs a Linux with glibc 2.28 or later (Ubuntu 20.04, Debian 10, "
                "Red Hat 8 or newer)."
            )
    else:
        return f"{APP} runs on Windows, macOS and Linux, not on {computer.system}."
    return ""


def model_refusal(model: str, computer: Computer) -> str:
    """Why this computer cannot run ``model``, or ``""``."""
    if (
        computer.system == "Linux"
        and computer.arm
        and model in ("microsam", "stardist")
    ):
        part = "bioimage-cpp" if model == "microsam" else "its own"
        return (
            f"{MODELS[model]} cannot be installed on Linux for ARM: there are no "
            f"{part} packages for it. Cellpose can."
        )
    return ""


@dataclass(frozen=True)
class Build:
    """The PyTorch build for this computer, and why it is this one."""

    extra: str  # the extra in pyproject.toml
    name: str
    why: str


BUILDS = {
    "cpu": "the processor",
    "cu126": "NVIDIA, CUDA 12.6",
    "cu130": "NVIDIA, CUDA 13.0",
    "rocm72": "AMD, ROCm 7.2",
}


def _nvidia_build(computer: Computer, card: Nvidia) -> tuple[str, str]:
    """CUDA 13 builds need a Turing card and driver 580, CUDA 12 builds driver 525 and
    a card before Blackwell; on ARM both start at Ampere."""
    driver = _numbers(card.driver)[0]
    oldest = 8.0 if computer.arm else 5.0
    needed = 528 if computer.system == "Windows" else 525
    if card.generation < oldest:
        return (
            "cpu",
            f"The {card.name} is too old for PyTorch, so the models run on the processor.",
        )
    if card.generation >= max(7.5, oldest) and driver >= 580:
        return "cu130", f"The models use the {card.name}."
    if card.generation < 10 and driver >= needed:
        return "cu126", f"The models use the {card.name}."
    wanted = 580 if card.generation >= 10 else needed
    return "cpu", (
        f"The NVIDIA driver ({card.driver}) is too old for PyTorch on the {card.name}, so "
        f"the models run on the processor. Update it to {wanted} or later and install "
        "again to use the card."
    )


def _amd_build(computer: Computer, card: Amd) -> tuple[str, str]:
    slow = "so the models run on the processor."
    if computer.machine != "x86_64":
        return (
            "cpu",
            f"PyTorch has no build for AMD cards (ROCm) on ARM computers, {slow}",
        )
    if card.chip not in ROCM_CARDS:
        return "cpu", f"PyTorch does not support this AMD GPU ({card.chip}), {slow}"
    if not card.usable:
        return "cpu", (
            f"This user may not use the AMD card, {slow} Ask an administrator to add "
            "you to the groups render and video, log in again and install again."
        )
    return "rocm72", f"The models use the AMD card ({card.chip})."


def choose_build(computer: Computer, wanted: str = "auto") -> Build:
    """The PyTorch build: ``auto`` for this computer's hardware, or the one asked for
    (``cpu``, ``cuda``, ``rocm``, or a name in :data:`BUILDS`)."""
    if computer.system == "Darwin":
        return Build(
            "cpu", "Apple", "The models use the graphics part of the Mac's chip."
        )
    if wanted == "rocm":
        wanted = "rocm72"
    if wanted == "cuda" and computer.nvidia is None:
        wanted = "cu130"
    if wanted in BUILDS:
        if wanted == "rocm72" and (computer.system, computer.machine) != (
            "Linux",
            "x86_64",
        ):
            raise Unsupported(
                "PyTorch has builds for AMD cards (ROCm) only for Linux on x86_64 "
                "processors. Leave --torch out to install what this computer can use."
            )
        return Build(wanted, BUILDS[wanted], f"PyTorch for {BUILDS[wanted]}, as asked.")
    if computer.nvidia is not None:
        extra, why = _nvidia_build(computer, computer.nvidia)
    elif computer.amd is not None:
        extra, why = _amd_build(computer, computer.amd)
    else:
        extra, why = (
            "cpu",
            "No NVIDIA card was found, so the models run on the processor.",
        )
        if computer.system == "Windows":
            why += " AMD cards can be used on Linux only."
        elif not computer.arm:
            why = why.replace("No NVIDIA", "No NVIDIA or AMD")
    return Build(extra, BUILDS[extra], why)


def group(environment: str, build: Build, computer: Computer) -> str:
    """The dependency group of an environment. TensorFlow has one GPU build: NVIDIA on
    Linux; elsewhere StarDist runs on the processor, which takes it seconds."""
    linux_pc = (computer.system, computer.machine) == ("Linux", "x86_64")
    if environment == "stardist" and build.extra.startswith("cu") and linux_pc:
        return "stardist-cuda"
    return environment


# --- installing --------------------------------------------------------------------

Run = Callable[[Sequence[str], Mapping[str, str]], str]
"""Runs one command and returns its output; raises :class:`CommandFailed`."""


class CommandFailed(Exception):
    def __init__(self, output: str) -> None:
        super().__init__(output)
        self.output = output


def python_in(environment: Path) -> Path:
    windows = environment / "Scripts" / "python.exe"
    return windows if os.name == "nt" else environment / "bin" / "python"


def _free_gb(folder: Path) -> float:
    while not folder.exists():
        folder = folder.parent
    return shutil.disk_usage(folder).free / 1e9


@dataclass
class Installer:
    target: Path
    computer: Computer
    build: Build
    run: Run | None = None
    setup: Path = field(init=False)
    _child: subprocess.Popen[str] | None = field(default=None, init=False)
    _stopped: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        self.setup = self.target / "setup"

    # --- what is there -------------------------------------------------------------

    def folder(self, environment: str) -> Path:
        if environment == "app":
            return self.target / "app"
        return self.target / "envs" / environment

    def record(self, environment: str) -> dict[str, Any] | None:
        """What was installed there, or None when nothing (finished) was."""
        try:
            return json.loads((self.folder(environment) / RECORD).read_text("utf-8"))
        except (OSError, ValueError):
            return None

    def installed(self) -> list[str]:
        return [model for model in MODELS if self.record(model) is not None]

    def lock(self, environment: str) -> str:
        """Identifies the locked versions, and the app's own code where it is used."""
        content = hashlib.sha256((self.setup / "uv.lock").read_bytes())
        if environment in WITH_PACKAGE:
            with zipfile.ZipFile(self.wheel()) as wheel:
                for part in wheel.infolist():
                    content.update(f"{part.filename} {part.CRC}\n".encode())
        return content.hexdigest()[:16]

    def wheel(self) -> Path:
        wheels = sorted(self.setup.glob("omero_annotate_ai-*.whl"))
        if len(wheels) != 1:
            raise Refused(
                f"The folder {self.setup} is not complete. Download the installer again."
            )
        return wheels[0]

    def size(self, environment: str) -> float:
        """About how many GB ``environment`` adds."""
        needed = SIZE[group(environment, self.build, self.computer)]
        if environment in ("microsam", "cellpose4", "cellpose3"):
            shared = (self.target / "cache").exists() and any(
                (self.record(other) or {}).get("build") == self.build.extra
                for other in ("microsam", "cellpose4", "cellpose3")
            )
            needed += 0 if shared else TORCH_SIZE[self.build.extra]
        return needed

    # --- making environments ---------------------------------------------------------

    def install(self, models: Sequence[str]) -> bool:
        """Install the app if needed, and ``models``; False when one does not work.

        Environments already there stay as they are, unless a newer installer brought
        other versions, or one asked for did not pass its test or was made for another
        PyTorch build.
        """
        asked = list(models)
        if not Path(sys.executable).is_relative_to(self.folder("app")):
            asked.insert(0, "app")  # else the app is running this: it stays as it is
        todo = []
        outdated = False
        for environment in dict.fromkeys((*asked, *self.installed())):
            record = self.record(environment)
            other = record is not None and record["lock"] != self.lock(environment)
            outdated = outdated or other
            if (
                record is None
                or other
                or (environment in asked and not self._good(environment, record))
            ):
                todo.append(environment)
            elif environment in models:
                say(f"{MODELS[environment]} is already installed.")
        self._check_space(todo)
        works = True
        for environment in todo:
            self._make(environment)
            works = self._test(environment) and works
        if outdated:
            self._clean_cache()
        return works

    def _good(self, environment: str, record: Mapping[str, Any]) -> bool:
        same = environment == "app" or record["build"] == self.build.extra
        return same and record["test"]["ok"]

    def _check_space(self, todo: Sequence[str]) -> None:
        needed = sum(SIZE[group(e, self.build, self.computer)] for e in todo)
        if any(e in ("microsam", "cellpose4", "cellpose3") for e in todo):
            needed += TORCH_SIZE[self.build.extra]
        free = _free_gb(self.target)
        if needed > free:
            raise Refused(
                f"This needs about {needed:.0f} GB in {self.target}, and {free:.0f} GB is "
                "free. Make room or choose another folder."
            )

    def _make(self, environment: str) -> None:
        """Build the environment next to its place and move it there when complete: an
        interrupted download never looks like an installed model."""
        name = APP if environment == "app" else MODELS[environment]
        final = self.folder(environment)
        new, old = (
            final.with_name(f".{environment}-{part}") for part in ("new", "old")
        )
        delete(new)
        chosen = group(environment, self.build, self.computer)
        try:
            with _Progress(name, self.target, self.size(environment)):
                self._uv("venv", "--relocatable", "--python", PYTHON, str(new))
                sync = ["sync", "--frozen", "--project", str(self.setup)]
                sync += ["--no-install-package", "omero-annotate-ai"]
                sync += ["--compile-bytecode", "--group", chosen]
                if environment in ("microsam", "cellpose4", "cellpose3"):
                    sync += ["--extra", self.build.extra]
                if environment == "microsam":
                    # Only as source on PyPI. In isolation its build would download a
                    # second PyTorch, of 5 GB; it needs none without its CUDA part.
                    sync += ["--no-build-isolation-package", "sam2"]
                self._uv(*sync, environment=new)
                python = ["--python", str(python_in(new))]
                if environment in WITH_PACKAGE:
                    self._uv("pip", "install", "--no-deps", *python, str(self.wheel()))
                packages = self._uv("pip", "freeze", *python)
            record = {
                "name": name,
                "installed": datetime.now(UTC).isoformat(timespec="seconds"),
                "python": PYTHON,
                "build": self.build.extra,
                "build_name": self.build.name,
                "why": self.build.why,
                "lock": self.lock(environment),
                "packages": _versions(packages),
                "test": {"ok": False, "problem": "It was not tested yet."},
            }
            _write_json(new / RECORD, record)
            delete(old)
            try:
                if final.exists():
                    final.rename(old)
                new.rename(final)
            except OSError as error:
                raise Refused(
                    f"{name} is in use. Close {APP} on this computer and try again."
                ) from error
        except CommandFailed as error:
            raise Refused(
                f"{name} was not installed. {explain(error.output)}"
            ) from error
        finally:
            delete(new)
            delete(old)

    def _uv(self, *args: str, environment: Path | None = None) -> str:
        uv = self.setup / ("uv.exe" if os.name == "nt" else "uv")
        env = clean_environment()
        env |= {
            "UV_CACHE_DIR": str(self.target / "cache"),
            "UV_PYTHON_INSTALL_DIR": str(self.target / "python"),
            "UV_MANAGED_PYTHON": "1",
            "UV_NO_CONFIG": "1",  # the locked versions, whatever this user configured
            "UV_SYSTEM_CERTS": "1",  # institutes that inspect HTTPS add their own
            "UV_HTTP_TIMEOUT": "120",
            "SAM2_BUILD_CUDA": "0",
        }
        if environment is not None:
            env["UV_PROJECT_ENVIRONMENT"] = str(environment)
        return self._run([str(uv), *args], env)

    def _run(self, command: Sequence[str], env: Mapping[str, str]) -> str:
        if self.run is not None:
            return self.run(command, env)
        log = self.target / "install.log"
        with log.open("a", encoding="utf-8") as out:
            out.write(f"\n$ {' '.join(command)}\n")
            out.flush()
            with subprocess.Popen(
                command,
                env=dict(env),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
                errors="replace",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ) as self._child:
                if self._stopped:
                    self._child.kill()
                output, errors = self._child.communicate()
            out.write(output + errors)
        if self._stopped:
            raise KeyboardInterrupt
        if self._child.returncode != 0:
            raise CommandFailed(output + errors)
        return output

    def stop_with(self, stream: IO[str]) -> None:
        """Stop when ``stream`` ends: the app that started this was closed, or its user
        pressed *Stop* (Windows has no signal for it)."""

        def wait() -> None:
            stream.read()
            self._stopped = True
            if self._child is not None:
                self._child.kill()

        threading.Thread(target=wait, daemon=True).start()

    # --- trying them -------------------------------------------------------------------

    def _test(self, environment: str) -> bool:
        """Run it once on a made-up image and keep the outcome in its record. This also
        downloads the weights, so nobody waits for them at the first click."""
        name = APP if environment == "app" else MODELS[environment]
        what = [] if environment == "app" else ["--models", environment]
        if environment != "app":
            say(f"Getting the weights of {name} and trying it on a test image")
        (self.target / "weights").mkdir(exist_ok=True)
        command = [str(python_in(self.folder("app"))), str(self.setup / "check.py")]
        env = clean_environment() | {"OMERO_ANNOTATE_ENVS": str(self.target / "envs")}

        def attempt() -> dict[str, Any]:
            try:
                output = self._run([*command, *(what or ["--window"])], env)
            except CommandFailed as error:
                output = error.output
            if result := _last_json(output):
                return result
            missing = self._missing_libraries() if environment == "app" else ""
            return {"ok": False, "problem": missing or _last_line(output)}

        file = self.folder(environment) / RECORD
        record = self.record(environment) or {}
        record["test"] = result = attempt()
        has_gpu = self.build.extra != "cpu" or self.computer.system == "Darwin"
        if not result["ok"] and environment != "app" and has_gpu:
            # Some cards compute wrongly without an error; the processor does not.
            _write_json(file, {**record, "processor_only": True})  # the app reads it
            again = attempt()
            if again["ok"]:
                say(
                    f"{name} did not work on the graphics card, so it will use the "
                    f"processor. On the card: {result['problem']}"
                )
                record |= {"test": again, "processor_only": True, "gpu_test": result}
                result = again
        _let_everybody_read(self.target / "weights")
        _write_json(file, record)
        if not result["ok"]:
            say(f"{name} is installed but did not pass its test: {result['problem']}")
            return False
        if environment == "app":
            return True
        device = {"cpu": "the processor", "mps": "the Mac's GPU"}.get(
            result["device"], "the graphics card"
        )
        say(
            f"{name} works: {result['seconds']:.1f} seconds for a small image on {device}."
        )
        if (
            result["device"] == "cpu"
            and self.build.extra != "cpu"
            and environment != "stardist"
            and "processor_only" not in record
        ):
            say(
                f"PyTorch for {self.build.name} was installed, but did not find the card. "
                "Check its driver, or install again with --torch cpu to save space."
            )
        return True

    def _missing_libraries(self) -> str:
        """Which system libraries the window needs that this Linux does not have."""
        plugins = "lib/python*/site-packages/PyQt6/Qt6/plugins/platforms/libqxcb.so"
        ldd = shutil.which("ldd")
        found: set[str] = set()
        for plugin in self.folder("app").glob(plugins) if ldd else ():
            done = subprocess.run(
                [str(ldd), str(plugin)], capture_output=True, text=True, check=False
            )
            found.update(
                re.findall(r"^\s*(\S+) => not found", done.stdout, re.MULTILINE)
            )
        if not found:
            return ""
        return (
            f"Linux libraries are missing: {', '.join(sorted(found))}. Ask an "
            "administrator to install them (Ubuntu and Debian: apt install "
            "libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 "
            "libxcb-shape0 libegl1 libgl1), then install again."
        )

    # --- removing ------------------------------------------------------------------------

    def remove(self, models: Sequence[str]) -> None:
        for model in models:
            folder = self.folder(model)
            if folder.exists():
                gone = folder.with_name(f".{model}-old")
                try:
                    folder.rename(gone)  # at once, or not at all
                except OSError as error:
                    raise Refused(
                        f"{MODELS[model]} is in use. Close {APP} and try again."
                    ) from error
                delete(gone)
            delete(self.target / "weights" / model)
            say(f"{MODELS[model]} is removed.")
        self._clean_cache()

    def _clean_cache(self) -> None:
        """Free what no environment uses any more. The cache and the environments
        share their files, so while it is all in use the cache takes no room, and
        spares the next model a second download of PyTorch."""
        try:
            self._uv("cache", "clean")
        except CommandFailed:
            say("The download cache could not be cleaned. That does no harm.")

    def uninstall(self) -> None:
        """Remove everything the installer made, and nothing else in the folder."""
        if not (self.setup / "uv.lock").exists():
            raise Refused(f"{APP} is not installed in {self.target}.")
        remove_shortcut(self.target, self.computer.system)
        for name in ("envs", "app", "weights", "cache", "python"):
            delete(self.target / name)
            if (self.target / name).exists():
                raise Refused(
                    f"{self.target / name} could not be removed completely. Close "
                    f"{APP} and uninstall again."
                )
        shutil.rmtree(self.setup)  # last: it says that this folder is the app's
        for name in ("install.log", *START, *UNINSTALL):
            (self.target / name).unlink(missing_ok=True)
        if self.target.exists():
            left = sorted(p.name for p in self.target.iterdir())
            if left:
                say(f"Kept in {self.target}: {', '.join(left[:5])}, not made by {APP}.")
            else:
                self.target.rmdir()
        say(f"{APP} is removed. Your training sets are kept, in {training_sets()}.")

    def status(self) -> dict[str, Any]:
        """For the *Models* window of the app."""
        return {
            "why": self.build.why,
            "writable": os.access(self.target, os.W_OK),
            "app": self.record("app"),
            "models": [
                {
                    "model": model,
                    "installed": self.record(model),
                    "refusal": model_refusal(model, self.computer),
                    "gb": round(self.size(model), 1),
                }
                for model in MODELS
            ],
        }


def training_sets() -> Path:
    home = os.environ.get("OMERO_ANNOTATE_AI_HOME")
    return Path(home).expanduser() if home else Path.home() / "omero_annotate_ai"


def clean_environment() -> dict[str, str]:
    """This process's environment without what would mix in another Python."""
    drop = (
        "PYTHONPATH",
        "PYTHONHOME",
        "VIRTUAL_ENV",
        "CONDA_PREFIX",
        "LD_LIBRARY_PATH",
    )
    env = {k: v for k, v in os.environ.items() if k not in drop}
    return {k: v for k, v in env.items() if not k.startswith("UV_")}


def _versions(freeze: str) -> dict[str, str]:
    """``uv pip freeze`` as ``{package: version}``; of a wheel by its file name."""
    line = re.compile(r"([\w.-]+)(?:==| @ \S*/[^/-]+-)([^-\s]+)")
    found = (line.match(text) for text in freeze.splitlines())
    return {match[1]: match[2] for match in found if match}


def delete(folder: Path) -> None:
    """Delete a folder as far as possible, on Windows also with paths of over 260
    characters: TensorFlow has them."""
    where = folder.absolute()
    shutil.rmtree(rf"\\?\{where}" if os.name == "nt" else where, ignore_errors=True)


def _write_json(path: Path, content: Mapping[str, Any]) -> None:
    partial = path.with_suffix(".part")
    partial.write_text(json.dumps(content, indent=1, ensure_ascii=False), "utf-8")
    partial.replace(path)


def _last_line(output: str) -> str:
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    return lines[-1] if lines else "it stopped without a message."


def _let_everybody_read(folder: Path) -> None:
    """Give downloaded weights the usual permissions: Cellpose saves them for the
    user who downloaded them only, which breaks a shared folder."""
    umask = os.umask(0)
    os.umask(umask)
    for path in folder.rglob("*"):
        path.chmod((0o777 if path.is_dir() else 0o666) & ~umask)


def _last_json(output: str) -> dict[str, Any]:
    for line in reversed(output.splitlines()):
        if line.startswith("{"):
            try:
                return json.loads(line)
            except ValueError:
                return {}
    return {}


def explain(output: str) -> str:
    """One or two sentences for uv's error output."""
    text = output.lower()
    if "no space left" in text or "os error 112" in text:
        return "The disk is full. Make room and start again; it continues where it was."
    hosts = re.findall(r"https?://([^/\s`'\")]+)", output)
    network = ("error sending request", "failed to download", "failed to fetch")
    if any(sign in text for sign in network) or "timed out" in text:
        where = f"from {hosts[-1]} " if hosts else ""
        return (
            f"The download {where}failed. Check the network (behind a proxy, set "
            "HTTPS_PROXY) and start again; what was downloaded is kept."
        )
    return f"The last message was: {_last_line(output)}"


class _Progress:
    """Says about how much is on disk, from the free space: uv reports no total."""

    def __init__(self, name: str, folder: Path, expected: float) -> None:
        self._name, self._folder, self._expected = name, folder, expected
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)

    def __enter__(self) -> None:
        self._thread.start()

    def __exit__(self, *_: object) -> None:
        self._stop.set()
        self._thread.join()

    def _watch(self) -> None:
        start, last = _free_gb(self._folder), 0.0
        say(f"Installing {self._name}: about {self._expected:.1f} GB")
        while not self._stop.wait(5):
            done = min(start - _free_gb(self._folder), self._expected)
            if done >= last + 0.1:
                last = done
                say(
                    f"Installing {self._name}: {done:.1f} of about {self._expected:.1f} GB"
                )


# --- menu entries ------------------------------------------------------------------------

START = ("omero-annotate",)
UNINSTALL = ("uninstall", "uninstall.command")


def _quoted(path: Path) -> str:
    """``path`` as one word of a shell script."""
    return "'" + str(path).replace("'", "'\\''") + "'"


def _script(path: Path, *lines: str) -> None:
    path.write_text("\n".join(("#!/bin/sh", *lines)) + "\n", "utf-8")
    path.chmod(0o755)


def write_scripts(target: Path, system: str) -> None:
    """``omero-annotate`` and ``uninstall`` in the folder (Windows has its own)."""
    if system == "Windows":
        return
    python = _quoted(python_in(target / "app"))
    drop = "unset PYTHONPATH PYTHONHOME LD_LIBRARY_PATH"
    _script(target / START[0], drop, f'exec {python} -m omero_annotate_ai.app "$@"')
    uninstall = UNINSTALL[1] if system == "Darwin" else UNINSTALL[0]
    install = f"{python} {_quoted(target / 'setup' / 'install.py')}"
    _script(
        target / uninstall, f"exec {install} --target {_quoted(target)} --uninstall"
    )


def shortcut_path(system: str) -> Path:
    if system == "Darwin":
        return Path.home() / "Applications" / f"{APP}.app"
    data = os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share"
    return Path(data) / "applications" / "omero-annotate.desktop"


def _starts(target: Path, system: str) -> str:
    """The line of the menu entry that starts the app in ``target``."""
    start = target / START[0]
    if system == "Darwin":
        return f"exec {_quoted(start)}\n"
    # The desktop entry format: quoted, with these escaped, and % doubled.
    word = re.sub(r'(["`$\\])', r"\\\1", str(start)).replace("\\", "\\\\")
    return f'Exec="{word.replace("%", "%%")}"\n'


def make_shortcut(target: Path, system: str) -> None:
    """The app in this user's menu (Linux) or Applications folder (macOS)."""
    path, starts = shortcut_path(system), _starts(target, system)
    assets = "lib/python*/site-packages/omero_annotate_ai/app/assets"
    icon = next((target / "app").glob(f"{assets}/icon.png"), None)
    if icon is None:
        raise Refused(f"{APP} is not installed in {target}.")
    if system == "Linux":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "[Desktop Entry]\nType=Application\n"
            f"Name={APP}\nComment=Outline objects in images on OMERO\n"
            f"{starts}Icon={icon}\nTerminal=false\nCategories=Science;Graphics;\n",
            "utf-8",
        )
    elif system == "Darwin":
        shutil.rmtree(path, ignore_errors=True)
        contents = path / "Contents"
        (contents / "MacOS").mkdir(parents=True)
        (contents / "Resources").mkdir()
        _script(contents / "MacOS" / "omero-annotate", starts.strip())
        (contents / "Resources" / "icon.icns").write_bytes(icns(icon.read_bytes()))
        (contents / "Info.plist").write_text(PLIST, "utf-8")


def remove_shortcut(target: Path, system: str) -> None:
    """Remove the menu entry, if it starts the app in ``target``."""
    if system == "Windows":
        return
    path = shortcut_path(system)
    mac = path / "Contents" / "MacOS" / "omero-annotate"
    entry = mac if system == "Darwin" else path
    if entry.is_file() and _starts(target, system) in entry.read_text("utf-8"):
        shutil.rmtree(path) if path.is_dir() else path.unlink()


def icns(png: bytes) -> bytes:
    """A macOS icon file holding one 512 x 512 PNG."""
    entry = b"ic09" + (len(png) + 8).to_bytes(4, "big") + png
    return b"icns" + (len(entry) + 8).to_bytes(4, "big") + entry


PLIST = f"""<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" \
"http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>CFBundleName</key><string>{APP}</string>
<key>CFBundleIdentifier</key><string>org.leiden-cell-observatory.omero-annotate</string>
<key>CFBundleExecutable</key><string>omero-annotate</string>
<key>CFBundleIconFile</key><string>icon</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>NSHighResolutionCapable</key><true/>
</dict></plist>
"""


# --- command line ------------------------------------------------------------------------


def _models(text: str) -> list[str]:
    names = [name for name in re.split(r"[,\s]+", text.strip().lower()) if name]
    if names == ["none"]:
        return []
    unknown = [name for name in names if name not in MODELS]
    if unknown:
        raise argparse.ArgumentTypeError(
            f"unknown model {', '.join(unknown)}; there are {', '.join(MODELS)} (or none)"
        )
    return names


def ask(installer: Installer) -> list[str]:
    """Which models, asked in a terminal; the default otherwise (silent install)."""
    possible = [m for m in MODELS if not model_refusal(m, installer.computer)]
    default = [m for m in DEFAULT_MODELS if m in possible]
    for model in MODELS:
        if model not in possible:
            say(model_refusal(model, installer.computer))
    if not sys.stdin.isatty() or installer.installed():
        return [] if installer.installed() else default
    say("Models that can outline objects (more can be added later in the app):")
    for model in possible:
        say(f"  {model:10} {MODELS[model]}, about {installer.size(model):.1f} GB")
    while True:
        answer = input(f"Which ones? [{','.join(default)}] ").strip()
        try:
            return _models(answer) if answer else default
        except argparse.ArgumentTypeError as error:
            say(str(error))


def main(argv: Sequence[str] | None = None, run: Run | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser(
        prog="install.py",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--target", type=Path, required=True, help="folder of the app")
    parser.add_argument(
        "--models", type=_models, help="e.g. microsam,stardist, or none"
    )
    parser.add_argument(
        "--torch", default="auto", choices=("auto", "cuda", "rocm", *BUILDS)
    )
    parser.add_argument("--no-shortcut", action="store_true", help="no menu entry")
    parser.add_argument(
        "--attended", action="store_true", help="stop when standard input is closed"
    )
    does = parser.add_mutually_exclusive_group()
    does.add_argument("--remove", type=_models, help="models to remove")
    does.add_argument("--shortcut", action="store_true", help="only the menu entry")
    does.add_argument("--status", action="store_true")
    does.add_argument("--uninstall", action="store_true")
    args = parser.parse_args(argv)
    target = args.target.expanduser().absolute()
    computer, started = this_computer(), time.monotonic()
    try:
        if args.shortcut:
            make_shortcut(target, computer.system)
            say(f"{APP} is in your menu.")
            return 0
        installer = Installer(target, computer, choose_build(computer, args.torch), run)
        if args.uninstall:
            question = f"Remove {APP} and its models from {target}? [y/N] "
            if sys.stdin.isatty() and input(question).strip().lower() != "y":
                say("Nothing was removed.")
                return 0
            installer.uninstall()
            return 0
        if args.status:
            print(json.dumps(installer.status()))
            return 0
        if args.remove is not None:
            installer.remove(args.remove)
            return 0
        if args.attended:
            installer.stop_with(sys.stdin)
        code = _install(installer, args.models, shortcut=not args.no_shortcut)
        if not args.attended:  # the app shows the last line, about the model it added
            minutes = max(1, round((time.monotonic() - started) / 60))
            say(f"{APP} is installed in {target} ({minutes} min).")
        return code
    except Refused as refused:
        say(str(refused))
        return refused.code
    except KeyboardInterrupt:
        say("Stopped. Start again to continue; what was downloaded is kept.")
        return 130


def _install(installer: Installer, models: list[str] | None, *, shortcut: bool) -> int:
    computer, target = installer.computer, installer.target
    reasons = [refusal(computer), *(model_refusal(m, computer) for m in models or ())]
    for reason in filter(None, reasons):
        raise Unsupported(reason)
    say(installer.build.why)
    if models is None:
        models = ask(installer)
    works = installer.install(models)
    write_scripts(target, computer.system)
    if shortcut and computer.system != "Windows":  # there, the setup program does it
        make_shortcut(target, computer.system)
    return 0 if works else 1


if __name__ == "__main__":
    sys.exit(main())
