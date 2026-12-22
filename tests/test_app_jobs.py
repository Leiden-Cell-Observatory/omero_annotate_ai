"""Training as its own process: output, log, failures in words, cancel."""

import os
import signal
import sys
from pathlib import Path

import pytest

pytest.importorskip("qtpy")
psutil = pytest.importorskip("psutil")

from omero_annotate_ai.app import envs  # noqa: E402
from omero_annotate_ai.app.jobs import Job  # noqa: E402

pytestmark = pytest.mark.napari


class Run:
    """A job running ``code`` in this Python, and what it told."""

    def __init__(self, tmp_path: Path, code: str, prefix=lambda _: Path(sys.prefix)):
        self.log = tmp_path / "set" / "training.log"
        self.job = Job("cellpose4", ["-c", code], self.log, prefix=prefix)
        self.lines: list[str] = []
        self.ended: list[tuple] = []
        self.job.line.connect(self.lines.append)
        self.job.done.connect(lambda: self.ended.append(("done",)))
        self.job.failed.connect(lambda *a: self.ended.append(("failed", *a)))
        self.job.cancelled.connect(lambda: self.ended.append(("cancelled",)))


@pytest.fixture
def run(qtbot, tmp_path):
    started: list[Run] = []

    def start(code: str, **kwargs) -> Run:
        result = Run(tmp_path, code, **kwargs)
        started.append(result)
        result.job.start()
        return result

    yield start
    for result in started:
        result.job.cancel()


def failure(qtbot, run: Run) -> tuple[str, str]:
    qtbot.waitUntil(lambda: bool(run.ended), timeout=20000)
    ((kind, message, details),) = run.ended
    assert kind == "failed"
    return message, details


class TestJob:
    def test_lines_come_one_by_one_and_go_to_the_log(self, qtbot, run):
        r = run("import sys; print('one µm'); print('two', file=sys.stderr)")
        qtbot.waitUntil(lambda: bool(r.ended), timeout=20000)
        assert r.ended == [("done",)]
        assert sorted(r.lines) == ["one µm", "two"]  # both streams
        assert not r.job.running
        text = r.log.read_text(encoding="utf-8")
        assert "one µm\n" in text and "two\n" in text
        assert "cellpose4" in text.splitlines()[0]  # what was run, and when

    def test_a_line_is_told_while_the_job_still_runs(self, qtbot, run):
        r = run("import time; print('epoch 1'); time.sleep(60)")
        qtbot.waitUntil(lambda: r.lines == ["epoch 1"], timeout=20000)
        assert r.job.running and r.ended == []

    @pytest.mark.parametrize("wrong_on_gpu", [True, False])
    def test_a_gpu_that_computes_wrongly_is_not_trained_on(
        self, qtbot, run, monkeypatch, wrong_on_gpu
    ):
        monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
        monkeypatch.setattr(envs, "processor_only", lambda model: wrong_on_gpu)
        r = run("import os; print(os.environ.get('CUDA_VISIBLE_DEVICES'))")
        qtbot.waitUntil(lambda: bool(r.ended), timeout=20000)
        assert r.lines == ["-1" if wrong_on_gpu else "None"]

    def test_a_progress_bar_is_told_but_not_logged(self, qtbot, run):
        r = run(
            "import sys\n"
            "for i in range(3): sys.stderr.write(f'\\r{i}% of 1.2 GB')\n"
            "sys.stderr.write('\\n')\nprint('ready')"
        )
        qtbot.waitUntil(lambda: bool(r.ended), timeout=20000)
        assert r.lines == ["0% of 1.2 GB", "1% of 1.2 GB", "2% of 1.2 GB", "ready"]
        text = r.log.read_text()
        assert "0% of" not in text and "2% of 1.2 GB\nready\n" in text

    def test_a_second_training_is_added_to_the_log(self, qtbot, run):
        for word in ("first", "second"):
            r = run(f"print('{word}')")
            qtbot.waitUntil(lambda r=r: bool(r.ended), timeout=20000)
        assert r.log.read_text().index("first") < r.log.read_text().index("second")


class TestFailure:
    def test_says_what_the_command_said(self, qtbot, run):
        r = run(
            "import sys; print('details here'); "
            "print('Error: No training image has 1 or more objects', file=sys.stderr);"
            "sys.exit(1)"
        )
        message, details = failure(qtbot, r)
        assert message == (
            "The training stopped: No training image has 1 or more objects"
        )
        assert "details here" in details

    def test_a_long_error_still_starts_with_what_went_wrong(self, qtbot, run):
        r = run("print('Error: Wrong model:' + '\\n  layer' * 300); exit(1)")
        message, details = failure(qtbot, r)
        assert message == "The training stopped: Wrong model:"
        assert details.count("layer") == 200

    @pytest.mark.parametrize(
        ("error", "words"),
        [
            ("CUDA out of memory. Tried to allocate 2 GiB", "The graphics card"),
            ("[enforce] DefaultCPUAllocator: can't allocate memory", "The computer"),
            ("<urlopen error [Errno -3] Name resolution>", "internet connection"),
        ],
    )
    def test_common_failures_say_what_to_do(self, qtbot, run, error, words):
        r = run(f"import sys; print({'Error: ' + error!r}); sys.exit(1)")
        message, details = failure(qtbot, r)
        assert words in message and "train again" in message
        assert error in details and error not in message

    @pytest.mark.skipif(os.name != "posix", reason="signals")
    def test_killed_by_the_system(self, qtbot, run):
        r = run(f"import os; os.kill(os.getpid(), {signal.SIGKILL:d})")
        message, _ = failure(qtbot, r)
        assert "ran out of memory" in message

    def test_a_model_that_is_not_installed(self, qtbot, run):
        r = run("print(1)", prefix=lambda _: None)
        message, _ = failure(qtbot, r)
        assert message == (
            "Cellpose 4 is not installed on this computer. Add it under Models on "
            "the start page."
        )
        assert not r.log.exists()

    def test_an_environment_that_does_not_start(self, qtbot, run, tmp_path):
        python = tmp_path / "env" / "bin" / "python"
        python.parent.mkdir(parents=True)
        python.write_text("not a program")
        r = run("print(1)", prefix=lambda _: tmp_path / "env")
        message, details = failure(qtbot, r)
        assert "could not be started" in message and details


class TestCancel:
    def test_ends_the_process_and_its_children(self, qtbot, run):
        r = run(
            "import subprocess, sys, time\n"
            "child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(99)'])\n"
            "print(child.pid)\ntime.sleep(99)"
        )
        qtbot.waitUntil(lambda: len(r.lines) == 1, timeout=20000)
        child = psutil.Process(int(r.lines[0]))
        parent = psutil.Process(child.ppid())
        r.job.cancel()
        assert r.ended == [("cancelled",)]  # not done, and not a failure
        assert not r.job.running

        def gone(process) -> bool:
            try:
                return process.status() == psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                return True

        qtbot.waitUntil(lambda: gone(child) and gone(parent), timeout=5000)
        assert "Cancelled" in r.log.read_text()

    def test_twice_or_after_the_end_does_nothing(self, qtbot, run):
        r = run("print(1)")
        qtbot.waitUntil(lambda: bool(r.ended), timeout=20000)
        r.job.cancel()
        r.job.cancel()
        assert r.ended == [("done",)]

    def test_a_training_does_not_outlive_the_app(self, qtbot, qapp, run):
        r = run("import time; print(1); time.sleep(99)")
        qtbot.waitUntil(lambda: r.lines == ["1"], timeout=20000)
        qapp.aboutToQuit.emit()
        assert r.ended == [("cancelled",)]
