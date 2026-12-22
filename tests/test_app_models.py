"""Model processes through Appose: stand-in workers (numpy only), real micro-SAM opt-in."""

import ast
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("appose")

from omero_annotate_ai.app import models as models_module  # noqa: E402
from omero_annotate_ai.app.models import (  # noqa: E402
    DEFAULT_SAM,
    IDENTIFY,
    MICROSAM_LOAD,
    PARAMS,
    SAM_EM,
    SCRIPTS,
    TORCH,
    ModelError,
    ModelWorkers,
    Prompt,
    Scripts,
    _Service,
    defaults,
    describe,
)
from omero_annotate_ai.app.step_label import SAM, points_along  # noqa: E402

STANDIN_LOAD = """
import numpy as np
images = {}
def embed(key, pixels):
    images[key] = pixels
def outline(key, points, around, out):
    if key not in images:
        raise KeyError(f"No embedding for {key}")
    pixels = images[key]
    if around is not None:  # what was drawn, as the model gets it
        out[:] = around
        return
    y, x = (int(v) for v in points[0])
    out[:] = pixels == pixels[y, x]
task.export(embed=embed, outline=outline)
"""

STANDIN = {
    "microsam": Scripts(
        STANDIN_LOAD,
        {
            # Next to `path`, the models asked for: one per line.
            "embed": """
embed(key, image.ndarray().copy())
with open(path + ".log", "a") as log:
    log.write(model_type + chr(10))
""",
            "outline": """
outline(key, points, None if around is None else around.ndarray(), out.ndarray())
""",
        },
    ),
    "echo": Scripts(
        "",
        {
            "run": """
if image.ndarray().max() < 0:
    raise ValueError("negative pixels are not allowed")
labels.ndarray()[:] = image.ndarray().astype("uint32")
"""
        },
    ),
}


@pytest.fixture
def workers():
    w = ModelWorkers(lambda model: Path(sys.prefix), STANDIN)
    yield w
    w.close()


def discs():
    image = np.zeros((40, 60), np.uint16)
    image[5:15, 5:15] = 3
    image[20:35, 30:50] = 7
    return image


@pytest.mark.unit
class TestStandInWorkers:
    def test_an_own_model_that_is_gone_is_not_replaced_by_another(
        self, workers, tmp_path
    ):
        gone = str(tmp_path / "organoids_ab12cd34")
        with pytest.raises(ModelError, match="organoids_ab12cd34 is no longer on"):
            workers.propose("cellpose4", discs(), {"own_model": gone})

    def test_a_model_file_cannot_run_code(self, tmp_path, monkeypatch):
        """A model may come from anybody in the OMERO group, and a pickle runs code."""
        if importlib.util.find_spec("torch") is None:
            pytest.skip("PyTorch is not installed")
        monkeypatch.setenv("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")  # the worst case
        own, ran = tmp_path / "model", tmp_path / "ran"
        own.touch()
        save = f"""
import pathlib, torch
class Model:
    def __reduce__(self):
        return pathlib.Path.touch, (pathlib.Path({str(ran)!r}),)
torch.save(Model(), own_model)
torch.load(own_model, map_location="cpu", mmap=True)  # as Cellpose 4.2.1.1 does
"""
        w = ModelWorkers(
            lambda model: Path(sys.prefix), {"cellpose4": Scripts("", {"run": save})}
        )
        try:
            with pytest.raises(ModelError, match="weights_only"):
                w.propose("cellpose4", discs(), {"own_model": str(own)})
        finally:
            w.close()
        assert not ran.exists()

    def test_released_processes_start_again(self, workers):
        workers.propose("echo", discs(), {})
        (service,) = workers._services.values()
        workers.release()
        service.service._process.wait(timeout=10)
        assert np.array_equal(workers.propose("echo", discs(), {}), discs())

    def test_labels_come_back_unchanged(self, workers):
        image = discs()
        labels = workers.propose("echo", image, {})
        assert labels.dtype == np.uint32
        assert np.array_equal(labels, image)

    def test_outline_of_an_embedded_image(self, workers, tmp_path):
        image = discs()
        workers.embed("a", image, tmp_path / "a.zarr")
        mask = workers.outline("a", Prompt(points=((25, 40, True),)))
        assert mask.dtype == bool
        assert np.array_equal(mask, image == 7)

    def test_an_image_of_an_ended_session_is_not_kept_in_its_folder(
        self, workers, tmp_path
    ):
        """An image skipped in one session comes back in the next one."""
        ended, now = tmp_path / "s1-revise", tmp_path / "s2-revise"
        workers.embed("a", discs(), ended / "a.zarr")
        shutil.rmtree(ended)
        workers.embed("a", discs(), now / "a.zarr")
        assert now.exists() and not ended.exists()

    def test_an_error_in_the_worker_is_a_readable_model_error(self, workers):
        with pytest.raises(ModelError, match="negative pixels are not allowed") as info:
            workers.propose("echo", np.full((4, 4), -1, np.int16), {})
        assert "Traceback" in info.value.details
        # The process survives a failed call.
        assert workers.propose("echo", np.ones((4, 4), np.uint8), {}).sum() == 16

    def test_says_exactly_which_model_it_was(self, workers, tmp_path, monkeypatch):
        weights = tmp_path / "weights"
        weights.write_bytes(b"weights")
        monkeypatch.setitem(
            models_module.IDENTIFY,
            "echo",
            """
task.outputs["version"], task.outputs["dtype"] = "4.2.1.1", "torch.bfloat16"
task.outputs["weights"] = own_model
""",
        )
        params = {"own_model": str(weights)}
        assert workers.made_with("echo", params) == "echo:weights"  # has done nothing
        workers._scripts["echo"] = Scripts(
            'task.outputs["device"] = "cuda:0"', STANDIN["echo"].calls
        )
        workers.propose("echo", discs(), params)
        for _ in range(2):
            assert workers.made_with("echo", params) == (
                "echo:weights version=4.2.1.1 weights=9a129038 device=cuda "
                "dtype=bfloat16"
            )
            weights.unlink(missing_ok=True)  # read once: some have gigabytes

    def test_a_model_that_cannot_say_what_it_is_still_counts(self, workers):
        workers.propose("echo", discs(), {})
        assert workers.made_with("echo", {}).startswith("echo:pretrained")

    def test_after_killing_the_process_the_next_call_works(self, workers, tmp_path):
        image = discs()
        workers.embed("a", image, tmp_path / "a.zarr")
        workers._services["microsam"].service.kill()
        workers._services["microsam"].service.wait_for()
        # The embedding is redone (from disk, for the real micro-SAM) transparently.
        mask = workers.outline("a", Prompt(points=((10, 10, True),)))
        assert np.array_equal(mask, image == 3)

    def test_a_crash_during_a_call_says_what_to_do(self, tmp_path):
        crashing = dict(STANDIN)
        crashing["echo"] = Scripts("", {"run": "import os; os._exit(3)"})
        workers = ModelWorkers(lambda model: Path(sys.prefix), crashing)
        try:
            with pytest.raises(ModelError, match="stopped") as info:
                workers.propose("echo", np.ones((4, 4), np.uint8), {})
            assert "exit code 3" in info.value.details
            with pytest.raises(ModelError, match="stopped"):  # started again, and again
                workers.propose("echo", np.ones((4, 4), np.uint8), {})
        finally:
            workers.close()

    def test_a_crash_while_loading_says_the_likely_cause(self):
        ends = {"cellpose4": Scripts("import os\nos._exit(1)", {"run": ""})}
        w = ModelWorkers(lambda model: Path(sys.prefix), ends)
        try:
            with pytest.raises(ModelError, match="loaded: .* ran out of memory"):
                w.propose("cellpose4", discs(), {})
        finally:
            w.close()

    def test_a_restart_uses_the_model_the_image_was_prepared_with(
        self, workers, tmp_path
    ):
        workers.embed("a", discs(), tmp_path / "a.zarr", "vit_b_own")
        workers._services["microsam"].service.kill()
        workers._services["microsam"].service.wait_for()
        workers.outline("a", Prompt(points=((10, 10, True),)))
        log = (tmp_path / "a.zarr" / "0.zarr.log").read_text().split()
        assert log == ["vit_b_own", "vit_b_own"]

    def test_a_process_that_died_idle_is_replaced_and_the_call_done(
        self, workers, monkeypatch
    ):
        """It died just after the check that it runs, before it got the call."""
        ones = np.ones((4, 4), np.uint8)
        workers.propose("echo", ones, {})
        dead = workers._services["echo"]
        dead.service.kill()
        dead.service.wait_for()
        answers = iter([True])
        monkeypatch.setattr(dead, "alive", lambda: next(answers, False))
        assert workers.propose("echo", ones, {}).sum() == 16
        assert workers._services["echo"] is not dead

    def test_a_process_that_stopped_listening_is_replaced(
        self, workers, tmp_path, monkeypatch
    ):
        image = discs()
        workers.embed("a", image, tmp_path / "a.zarr")
        deaf = workers._services["microsam"]
        out_of_memory = """
import threading
def no_memory(thread):
    raise RuntimeError("can't start new thread")
threading.Thread.start = no_memory
"""
        deaf.run(out_of_memory, {})
        monkeypatch.setattr(models_module, "DEAF_SECONDS", 1)
        mask = workers.outline("a", Prompt(points=((8, 8, True),)))
        assert np.array_equal(mask, image == 3)
        deaf.service._process.wait(timeout=10)

    def test_a_process_that_keeps_dying_idle_is_an_error(self, workers, monkeypatch):
        def broken(self, script, inputs):
            raise models_module._Lost("BrokenPipeError(32, 'Broken pipe')")

        ones = np.ones((4, 4), np.uint8)
        workers.propose("echo", ones, {})
        monkeypatch.setattr(models_module._Service, "run", broken)
        with pytest.raises(ModelError) as info:
            workers.propose("echo", ones, {})
        assert "BrokenPipeError" in info.value.details
        assert "unknown error" not in str(info.value)
        assert not workers._services  # nothing dead is kept

    def test_an_error_before_the_worker_sees_the_call_has_details(self, workers):
        with pytest.raises(ModelError) as info:
            workers.propose("echo", np.ones((4, 4), np.uint8), {"x": {1, 2}})
        assert "unknown error" not in str(info.value)
        assert "set" in info.value.details and "Error" in info.value.details
        assert workers.propose("echo", np.ones((4, 4), np.uint8), {}).sum() == 16

    def test_the_prepared_image_is_a_copy(self, workers, tmp_path):
        """The caller may reuse its array; a restart must prepare the same image."""
        image = discs()
        workers.embed("a", image, tmp_path / "a.zarr")
        image[:] = 1
        workers._services["microsam"].service.kill()
        workers._services["microsam"].service.wait_for()
        mask = workers.outline("a", Prompt(points=((10, 10, True),)))
        assert np.array_equal(mask, discs() == 3)

    def test_a_large_image_is_read_tile_by_tile(self, workers, tmp_path):
        image = np.zeros((600, 1300), np.uint16)
        image[530:580, 1000:1060] = 7  # over the border of a core
        workers.embed("a", image, tmp_path / "a", tile=1)
        mask = workers.outline("a", Prompt(points=((540, 1010, True),)))
        assert np.array_equal(mask, image == 7)
        # The tile below holds that one; it was not read before, but is for the answer.
        assert sorted(f.name for f in (tmp_path / "a").iterdir()) == [
            "1.zarr.log",
            "4.zarr.log",
        ]

    def test_the_same_image_in_another_set(self, workers, tmp_path, monkeypatch):
        """It has the same ID there, but another channel or another part of it, so
        micro-SAM's process must not take one for the other."""
        asked = []
        monkeypatch.setattr(
            workers, "_call", lambda _, call, inputs, doing: asked.append(inputs["key"])
        )
        for folder in ("one", "two"):
            workers.embed("a", discs(), tmp_path / folder)
            workers.outline("a", Prompt(points=((8.0, 8.0, True),)))
        assert asked[0] == asked[1] != asked[2] == asked[3]

    def test_what_is_drawn_around_an_object_reaches_the_model_filled(
        self, workers, tmp_path
    ):
        """In the part of the image the model reads, which begins elsewhere."""
        workers.embed("a", np.zeros((1024, 1024), np.uint16), tmp_path / "a")
        corners = [(600, 620), (600, 700), (680, 700), (680, 620)]
        mask = workers.outline("a", Prompt.drawn_around(corners))
        ys, xs = np.nonzero(mask)
        assert (ys.min(), ys.max(), xs.min(), xs.max()) == (600, 680, 620, 700)
        assert mask.sum() == 81 * 81
        # A point is no reason for the model to see less of it.
        prompt = Prompt.drawn_around([(8, 8), (8, 30), (30, 8)])
        assert prompt.box == (8, 8, 30, 30) and len(prompt.around) == 3

    def test_no_method_for_packed_objects_with_a_model_for_em(self, workers):
        chosen = {"variant": "hvit_s_em_mito", "method": "dense"}
        with pytest.raises(ModelError, match="not there for this model"):
            workers.propose("microsam", discs(), chosen)

    def test_a_box_is_answered_from_the_tile_that_holds_it(self):
        prompt = Prompt(points=((400, 555, True),), box=(300, 250, 500, 550))
        rows, columns = prompt.tile((1024, 1024)).crop
        assert columns.start <= 250 and columns.stop >= 555

    def test_prepared_images_are_kept_up_to_a_size(
        self, workers, tmp_path, monkeypatch
    ):
        image = discs()
        monkeypatch.setattr(models_module, "KEEP_BYTES", 2 * image.nbytes)
        point = Prompt(points=((10, 10, True),))
        workers.embed("a", image, tmp_path / "a")
        workers.embed("b", image, tmp_path / "b")
        workers.outline("a", point)  # used last, so b goes first
        workers.embed("c", image, tmp_path / "c")
        assert list(workers._embedded) == ["a", "c"]
        monkeypatch.setattr(models_module, "KEEP_BYTES", 1)
        workers.embed("d", image, tmp_path / "d")  # larger than the limit: kept
        assert workers.outline("d", point).any()

    def test_closing_during_a_call_leaves_no_process(self, tmp_path):
        slow = {
            "echo": Scripts(
                "",
                {
                    "run": """
import pathlib, time
pathlib.Path(started).touch()
time.sleep(60)
"""
                },
            )
        }
        workers = ModelWorkers(lambda model: Path(sys.prefix), slow)
        started = tmp_path / "started"
        errors = []

        def call():
            try:
                workers.propose(
                    "echo", np.ones((4, 4), np.uint8), {"started": str(started)}
                )
            except ModelError as error:
                errors.append(error)

        thread = threading.Thread(target=call)
        thread.start()
        while not started.exists():
            thread.join(0.05)
        process = workers._services["echo"].service._process
        workers.close()
        thread.join(20)
        assert not thread.is_alive() and len(errors) == 1
        assert process.wait(10) is not None
        with pytest.raises(ModelError, match="closed"):  # and none is started again
            workers.propose("echo", np.ones((4, 4), np.uint8), {})
        assert not workers._services

    def test_stopping_a_call_that_never_ends(self, tmp_path):
        hangs = """
import pathlib, time
if not pathlib.Path(started).exists():
    pathlib.Path(started).touch()
    while True:
        time.sleep(1)
labels.ndarray()[:] = 7
"""
        workers = ModelWorkers(
            lambda model: Path(sys.prefix), {"echo": Scripts("", {"run": hangs})}
        )
        started = tmp_path / "started"
        ask = partial(
            workers.propose,
            "echo",
            np.ones((4, 4), np.uint8),
            {"started": str(started)},
        )
        with ThreadPoolExecutor(1) as pool:
            hanging = pool.submit(ask)
            while not started.exists():
                time.sleep(0.05)
            workers.stop("echo")
            with pytest.raises(ModelError, match="stopped"):
                hanging.result(20)
        assert (ask() == 7).all()  # in a new process
        workers.close()

    def test_outline_for_an_image_never_embedded(self, workers):
        with pytest.raises(ModelError, match="not prepared"):
            workers.outline("never", Prompt(points=((1, 1, True),)))

    def test_where_a_model_runs(self, tmp_path):
        load = 'task.outputs["device"] = "mps"\n' + STANDIN["echo"].load
        scripts = {"echo": Scripts(load, STANDIN["echo"].calls)}
        w = ModelWorkers(lambda model: Path(sys.prefix), scripts)
        try:
            assert w.device("echo") == ""  # not started yet
            w.propose("echo", discs(), {})
            assert w.device("echo") == "mps"
        finally:
            w.close()

    @pytest.mark.parametrize("wrong_on_gpu", [False, True])
    def test_a_gpu_that_gave_wrong_results_is_not_used(
        self, tmp_path, monkeypatch, wrong_on_gpu
    ):
        monkeypatch.setenv("OMERO_ANNOTATE_ENVS", str(tmp_path))
        (tmp_path / "echo").mkdir()
        record = {"processor_only": True} if wrong_on_gpu else {}
        (tmp_path / "echo" / "installed.json").write_text(json.dumps(record))
        load = 'task.outputs["device"] = "cuda" if gpu else "cpu"\n'
        scripts = {"echo": Scripts(load + STANDIN["echo"].load, STANDIN["echo"].calls)}
        w = ModelWorkers(lambda model: Path(sys.prefix), scripts)
        try:
            w.propose("echo", discs(), {})
            assert w.device("echo") == ("cpu" if wrong_on_gpu else "cuda")
        finally:
            w.close()

    def test_the_libraries_are_loaded_before_the_process_listens(self):
        # On Windows importing NumPy later waits forever.
        early = "import sys; task.outputs['early'] = "
        script = Scripts("", {"run": early + "'csv' in sys.modules"}, "numpy, csv")
        service = _Service("echo", Path(sys.prefix), script)
        try:
            assert service.run(script.calls["run"], {})["early"]
            assert service.run(early + "'numpy' in sys.modules", {})["early"]
        finally:
            service.close()
        assert all(s.imports.startswith("numpy") for s in SCRIPTS.values())

    @pytest.mark.parametrize("model", ["cellpose4", "cellpose3"])
    def test_cellpose_takes_any_gpu(self, model):
        # Asking CUDA first would leave out Apple's GPU (MPS).
        load = SCRIPTS[model].load
        assert "assign_device(gpu=gpu)" in load and "cuda" not in load

    def test_a_model_that_is_not_installed(self):
        workers = ModelWorkers(lambda model: None, STANDIN)
        assert not workers.available("echo")
        with pytest.raises(ModelError, match="not installed"):
            workers.propose("echo", np.ones((4, 4), np.uint8), {})


@pytest.mark.unit
class TestMicroSamScript:
    """The micro-SAM worker script, run here on a stand-in for micro_sam."""

    @pytest.fixture
    def script(self, monkeypatch, tmp_path):
        built, computed = [], []

        def precompute(predictor, pixels, save_path, **_):
            computed.append((predictor.model, save_path))
            if save_path.endswith("half") and not (tmp_path / "ok").exists():
                (tmp_path / "ok").touch()
                raise KeyError("features")

        util = ModuleType("micro_sam.v2.util")

        class Sam(str):
            model_type, image_encoder = "hvit_t", None

        def build(device, model_type="", checkpoint_path=""):
            built.append(model_type or checkpoint_path)
            assert device == "cuda"
            return Sam(built[-1])

        util.get_sam2_model = build
        util.get_sam2_image_predictor = lambda model: SimpleNamespace(model=model)
        util.precompute_image_embeddings = precompute
        util.set_precomputed = lambda *_: None
        prompts = ModuleType("micro_sam.v2.prompt_based_segmentation")
        asked = []

        def outlined(predictor, **prompt):
            asked.append(prompt)
            return np.ones((1, 4, 4))

        prompts.promptable_segmentation_2d = outlined
        mps = SimpleNamespace(is_available=lambda: False)
        checked = []

        def load(path, map_location, weights_only):
            assert weights_only
            checked.append(path)

        torch = SimpleNamespace(backends=SimpleNamespace(mps=mps), load=load)
        monkeypatch.setitem(sys.modules, "torch", torch)
        for name in ("micro_sam", "micro_sam.v2"):
            monkeypatch.setitem(sys.modules, name, ModuleType(name))
        devices = ModuleType("micro_sam.util")
        devices.get_device = lambda: "cuda"
        monkeypatch.setitem(sys.modules, "micro_sam.util", devices)
        monkeypatch.setitem(sys.modules, "micro_sam.v2.util", util)
        monkeypatch.setitem(
            sys.modules, "micro_sam.v2.prompt_based_segmentation", prompts
        )
        whole = ModuleType("micro_sam.v2.automatic_segmentation")
        whole.automatic_instance_segmentation = (
            lambda predictor, how, pixels, **chosen: (how, chosen)
        )
        monkeypatch.setitem(sys.modules, whole.__name__, whole)
        parts = ModuleType("micro_sam.v2.instance_segmentation")
        parts.get_decoder = lambda *_, **__: "decoder"
        made = []

        def generator(segmentation_mode, **_):
            made.append(segmentation_mode)
            return segmentation_mode

        parts.get_instance_segmentation_generator = generator
        parts.find_decoder_checkpoint = lambda own: f"{own}_decoder"
        monkeypatch.setitem(sys.modules, parts.__name__, parts)
        task = SimpleNamespace(export=lambda **_: None, outputs={})
        scope = {"task": task, "gpu": True}
        exec(MICROSAM_LOAD, scope)
        return SimpleNamespace(
            embed=scope["embed"],
            outline=scope["outline"],
            find_all=scope["find_all"],
            asked=asked,
            made=made,
            built=built,
            computed=computed,
            checked=checked,
            device=scope["task"].outputs["device"],
        )

    def test_starting_loads_no_model(self, script):
        assert script.built == []
        assert script.device == "cuda"  # known before the first image
        script.embed("a", np.zeros((4, 4)), "p", "vit_b_own", 4)
        assert script.built == ["vit_b_own"]

    def test_another_model_prepares_the_image_again(self, script):
        pixels = np.zeros((4, 4))
        for model in ("one", "one", "two", "two"):
            script.embed("a", pixels, "p", model, 4)
        assert script.computed == [("one", "p"), ("two", "p")]

    def test_no_code_of_an_own_model_runs(self, script, tmp_path):
        """micro-SAM also reads the file of its decoder, next to it."""
        own = tmp_path / "own"
        own.touch()
        script.embed("a", np.zeros((4, 4)), "p", str(own), 4)
        assert script.checked == [str(own), f"{own}_decoder"]
        assert script.built == [str(own)]

    def test_what_was_drawn_around_goes_with_its_box(self, script):
        script.embed("a", np.zeros((4, 4)), "p", "one", 4)
        around, out = np.eye(4, dtype=np.uint8), np.zeros((4, 4), np.uint8)
        script.outline("a", [], [], [0, 0, 4, 4], around, out)
        (prompt,) = script.asked
        assert set(prompt) == {"boxes", "masks"}
        assert np.array_equal(prompt["masks"][0], np.eye(4, dtype=bool)) and out.all()
        script.outline("a", [[1, 1]], [1], None, None, out)
        assert set(script.asked[-1]) == {"points", "labels"}

    def test_the_method_and_what_is_set_are_handed_on(self, script):
        """0 leaves a threshold to micro-SAM, which has one per model."""
        sam, pixels = "one", np.zeros((4, 4))
        assert script.find_all(sam, pixels, "sparse", 0, 0) == (
            "ais",
            {"ndim": 2, "verbose": False, "device": "cuda", "mode": "sparse"},
        )
        how, chosen = script.find_all(sam, pixels, "dense", 0.5, 30.0)
        assert how == "ais" and chosen["mode"] == "dense"
        assert chosen["foreground_threshold"] == 0.5 and chosen["min_size"] == 30
        how, chosen = script.find_all(sam, pixels, "apg", 0, 0)
        assert how == "apg" and "mode" not in chosen
        script.find_all(sam, pixels, "apg", 0, 0)
        assert script.made == ["ais", "apg"]  # each made once

    def test_a_file_that_was_half_written_is_made_again(self, script, tmp_path):
        half = tmp_path / "half"
        half.mkdir()
        script.embed("a", np.zeros((4, 4)), str(half), "one", 4)
        assert script.computed == 2 * [("one", str(half))] and not half.exists()


@pytest.mark.unit
class TestTorchScripts:
    @pytest.mark.parametrize(("system", "changed"), [("26.7.3", True), ("15.8", False)])
    def test_on_a_new_macos_layers_are_done_in_steps(
        self, monkeypatch, system, changed
    ):
        torch = pytest.importorskip("torch")
        functional = torch.nn.functional
        linear, attention = functional.linear, functional.scaled_dot_product_attention
        monkeypatch.setattr(functional, "linear", linear)  # put back afterwards
        monkeypatch.setattr(functional, "scaled_dot_product_attention", attention)
        conv3d = functional.conv3d
        monkeypatch.setattr(functional, "conv3d", conv3d)
        monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
        monkeypatch.setattr("platform.mac_ver", lambda: (system, ("", "", ""), ""))
        exec(TORCH, {})
        assert (functional.linear is not linear) is changed
        x, weight, bias = torch.randn(2, 5), torch.randn(3, 5), torch.randn(3)
        for b in (bias, None):
            assert torch.allclose(functional.linear(x, weight, b), linear(x, weight, b))
        q, k, v = torch.randn(3, 2, 4, 6, 8)
        mask = torch.ones(6, 6, dtype=torch.bool).tril()
        for how in ({}, {"dropout_p": 0.0}, {"scale": 0.3}, {"attn_mask": mask}):
            ours = functional.scaled_dot_product_attention(q, k, v, **how)
            assert torch.allclose(ours, attention(q, k, v, **how), atol=1e-6)
        for deep, planes, pad in ((1, 1, 0), (3, 1, 1), (3, 4, 1), (3, 3, 0)):
            x, weight = torch.randn(2, 4, planes, 9, 9), torch.randn(6, 4, deep, 3, 3)
            how = {"stride": (1, 2, 2), "padding": (pad, 1, 1), "dilation": (1, 1, 1)}
            ours = functional.conv3d(x, weight, **how)
            assert torch.allclose(ours, conv3d(x, weight, **how), atol=1e-5)

    @pytest.mark.parametrize(
        ("device", "slow", "half"),
        [
            ("cpu", "bfloat16", False),
            ("cpu", "float32", True),
            ("cuda", "bfloat16", True),
            ("mps", "float32", False),
        ],
    )
    def test_cellpose_4_uses_the_fastest_numbers(self, monkeypatch, device, slow, half):
        clock, asked = [0.0], []
        torch = SimpleNamespace(
            backends=SimpleNamespace(mps=SimpleNamespace(is_available=lambda: False)),
            ones=lambda *_, dtype: dtype,
            bfloat16="bfloat16",
            float32="float32",
        )

        def linear(x, _):
            clock[0] += 5 if x == slow else 1

        torch.nn = SimpleNamespace(functional=SimpleNamespace(linear=linear))
        cellpose = ModuleType("cellpose")
        cellpose.core = SimpleNamespace(
            assign_device=lambda gpu: (SimpleNamespace(type=device), True)
        )
        cellpose.models = SimpleNamespace(CellposeModel=lambda **how: asked.append(how))
        monkeypatch.setitem(sys.modules, "torch", torch)
        monkeypatch.setitem(sys.modules, "cellpose", cellpose)
        monkeypatch.setattr("time.perf_counter", lambda: clock[0])
        task = SimpleNamespace(export=lambda **_: None, outputs={})
        scope = {"task": task, "gpu": True}
        exec(SCRIPTS["cellpose4"].load, scope)
        scope["get"]("cpsam_v2", "")
        assert asked[0]["use_bfloat16"] is half


@pytest.mark.unit
class TestDescribe:
    def test_variant_and_parameters_in_order(self):
        text = describe(
            "cellpose4",
            {
                "variant": "cpsam",
                "own_model": "",
                "diameter": 30.0,
                "flow_threshold": 0.4,
            },
        )
        assert text == "cellpose4:cpsam diameter=30 flow_threshold=0.4"

    def test_how_micro_sam_found_all_objects(self):
        text = describe("microsam", defaults("microsam") | {"min_size": 30.0})
        assert text == (
            "microsam:hvit_t_cells method=sparse foreground_threshold=0 min_size=30"
        )

    def test_own_model_by_file_name(self):
        text = describe("stardist", {"variant": "x", "own_model": "/m/organoids_v2"})
        assert text.startswith("stardist:organoids_v2")


class TestMicroSamContract:
    """If this fails after a micro-SAM upgrade, change the scripts in models.py and the
    version pin together."""

    def test_what_the_worker_uses_is_in_the_installed_micro_sam(self):
        pytest.importorskip("micro_sam")
        tree = ast.parse(MICROSAM_LOAD + IDENTIFY["microsam"])
        nodes = list(ast.walk(tree))
        used = {
            alias.name: getattr(importlib.import_module(node.module), alias.name)
            for node in nodes
            if isinstance(node, ast.ImportFrom) and node.module.startswith("micro_sam")
            for alias in node.names
        }
        assert {"get_sam2_model", "promptable_segmentation_2d"} <= set(used)
        for call in nodes:
            if isinstance(call, ast.Call) and getattr(call.func, "id", "") in used:
                named = {k.arg: None for k in call.keywords if k.arg}
                if len(named) < len(call.keywords):  # **kwargs, filled by name
                    named |= dict.fromkeys(
                        {
                            "get_sam2_model": ("model_type", "checkpoint_path"),
                            "promptable_segmentation_2d": (
                                "points",
                                "labels",
                                "boxes",
                                "masks",
                            ),
                            "automatic_instance_segmentation": ("mode",),
                        }[call.func.id]
                    )
                signature = inspect.signature(used[call.func.id])
                signature.bind(*call.args, **named)

    def test_the_models_and_methods_offered_are_micro_sams(self):
        pytest.importorskip("micro_sam")
        from micro_sam._model_settings import DEFAULT_POSTPROCESSING
        from micro_sam.v2 import postprocessing
        from micro_sam.v2.util import FINETUNED_MODELS, SUPPORTED_MODELS

        offered = PARAMS["microsam"]
        assert set(SAM) == {*FINETUNED_MODELS, *SUPPORTED_MODELS}
        assert sorted(offered["variant"]) == sorted(FINETUNED_MODELS)
        for name in offered["variant"]:
            tables = DEFAULT_POSTPROCESSING[name[7:]][name[:6]]
            assert ("dense" in tables) == (name not in SAM_EM), name
        taken = inspect.signature(postprocessing.flow_instance_segmentation)
        assert {"foreground_threshold", "min_size"} <= set(taken.parameters)


def disc(shape, center, radius):
    yy, xx = np.indices(shape)
    return (yy - center[0]) ** 2 + (xx - center[1]) ** 2 < radius**2


def iou(a, b):
    return (a & b).sum() / max((a | b).sum(), 1)


@pytest.mark.slow
@pytest.mark.skipif(
    os.environ.get("OAI_REAL_MICRO_SAM") != "1",
    reason="real micro-SAM (several GB, SAM on CPU): set OAI_REAL_MICRO_SAM=1",
)
class TestRealMicroSam:
    @pytest.fixture(scope="class")
    def sam(self):
        pytest.importorskip("micro_sam")
        w = ModelWorkers()
        yield w
        w.close()

    def _check(self, sam, tmp_path, shape, center, radius):
        truth = disc(shape, center, radius)
        rng = np.random.default_rng(0)
        image = (rng.normal(1000, 5, shape) + truth * 80).astype(np.uint16)  # narrow
        key = f"disc{shape[0]}"
        sam.embed(key, image, tmp_path / f"{key}.zarr")
        mask = sam.outline(key, Prompt(points=((*center, True),)))
        assert iou(mask, truth) > 0.8, iou(mask, truth)

    def test_click_on_a_disc(self, sam, tmp_path):
        self._check(sam, tmp_path, (512, 512), (256, 256), 40)
        text = sam.made_with("microsam", {"variant": DEFAULT_SAM})
        assert re.fullmatch(
            r"microsam:hvit_t_cells version=2\.\S+ weights=[0-9a-f]{8} "
            r"device=\w+ dtype=\w+",
            text,
        )

    def test_all_discs_at_once(self, sam):
        truth = disc((512, 512), (130, 130), 40) | disc((512, 512), (380, 350), 40)
        rng = np.random.default_rng(0)
        image = (rng.normal(1000, 5, truth.shape) + truth * 80).astype(np.uint16)
        found = sam.propose("microsam", image, {})
        assert found.max() == 2 and iou(found > 0, truth) > 0.8
        found = sam.propose("microsam", image, {"method": "apg"})
        assert found.max() == 2 and iou(found > 0, truth) > 0.8
        none = sam.propose("microsam", image, {"min_size": 50000.0})
        assert none.max() == 0  # no disc is that large

    def test_a_lasso_and_a_line_on_a_disc(self, sam, tmp_path):
        """Drawn closely around the disc, and a line across it."""
        shape, (y, x), radius = (512, 512), (256, 300), 40
        truth = disc(shape, (y, x), radius)
        rng = np.random.default_rng(0)
        image = (rng.normal(1000, 5, shape) + truth * 80).astype(np.uint16)
        sam.embed("lasso", image, tmp_path / "lasso.zarr")
        turns = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        far = radius + 8
        ring = [(y + far * np.sin(a), x + far * np.cos(a)) for a in turns]
        mask = sam.outline("lasso", Prompt.drawn_around(ring))
        assert iou(mask, truth) > 0.85, iou(mask, truth)
        line = points_along([(y, x - 30), (y, x + 30)], shape)
        mask = sam.outline("lasso", Prompt(points=tuple((*p, True) for p in line)))
        assert iou(mask, truth) > 0.8, iou(mask, truth)

    def test_click_on_a_disc_in_the_corner_of_a_large_image(self, sam, tmp_path):
        self._check(sam, tmp_path, (3000, 3000), (2800, 2750), 60)
