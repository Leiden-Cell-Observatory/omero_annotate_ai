"""Model processes through Appose: stand-in workers (numpy only), real micro-SAM opt-in."""

import os
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("appose")

from omero_annotate_ai.app.models import (  # noqa: E402
    ModelError,
    ModelWorkers,
    Prompt,
    Scripts,
    describe,
)

STANDIN_LOAD = """
import numpy as np
images = {}
def embed(key, pixels):
    images[key] = pixels
def outline(key, points, out):
    if key not in images:
        raise KeyError(f"No embedding for {key}")
    pixels = images[key]
    y, x = (int(v) for v in points[0])
    out[:] = pixels == pixels[y, x]
task.export(embed=embed, outline=outline)
"""

STANDIN = {
    "microsam": Scripts(
        STANDIN_LOAD,
        {
            "embed": "embed(key, image.ndarray().copy())",
            "outline": "outline(key, points, out.ndarray())",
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

    def test_an_error_in_the_worker_is_a_readable_model_error(self, workers):
        with pytest.raises(ModelError, match="negative pixels are not allowed") as info:
            workers.propose("echo", np.full((4, 4), -1, np.int16), {})
        assert "Traceback" in info.value.details
        # The process survives a failed call.
        assert workers.propose("echo", np.ones((4, 4), np.uint8), {}).sum() == 16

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

    def test_outline_for_an_image_never_embedded(self, workers):
        with pytest.raises(ModelError, match="not prepared"):
            workers.outline("never", Prompt(points=((1, 1, True),)))

    def test_a_model_that_is_not_installed(self):
        workers = ModelWorkers(lambda model: None, STANDIN)
        assert not workers.available("echo")
        with pytest.raises(ModelError, match="not installed"):
            workers.propose("echo", np.ones((4, 4), np.uint8), {})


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

    def test_own_model_by_file_name(self):
        text = describe("stardist", {"variant": "x", "own_model": "/m/organoids_v2"})
        assert text.startswith("stardist:organoids_v2")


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

    def test_click_on_a_disc_in_the_corner_of_a_large_image(self, sam, tmp_path):
        self._check(sam, tmp_path, (3000, 3000), (2800, 2750), 60)
