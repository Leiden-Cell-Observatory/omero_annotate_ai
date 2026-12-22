"""A training set's folder on disk (bundle.py)."""

import errno
import os
import signal
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import tifffile

from omero_annotate_ai.bundle import (
    HOME_ENV,
    Accepted,
    atomic_write,
    bundles_of,
    collect_masks,
    file_digest,
    fresh_scratch,
    give_back_folder,
    home_dir,
    local_bundle,
    mask_path,
    new_local_id,
    omero_bundle,
    pixel_digest,
    read_accepted,
    read_pixel_size,
    read_tiff,
    server_slug,
    take_folder,
    write_mask,
    write_tiff,
)
from omero_annotate_ai.errors import IntegrityError, SetInUse
from tests.fakes import another_program


@pytest.mark.unit
class TestHomeDir:
    def test_argument_wins_over_environment(self, tmp_path, monkeypatch):
        monkeypatch.setenv(HOME_ENV, str(tmp_path / "env"))
        assert home_dir(tmp_path / "arg") == tmp_path / "arg"

    def test_environment_wins_over_default(self, tmp_path, monkeypatch):
        monkeypatch.setenv(HOME_ENV, str(tmp_path / "env"))
        assert home_dir() == tmp_path / "env"

    def test_default_is_in_the_user_home(self, monkeypatch):
        monkeypatch.delenv(HOME_ENV, raising=False)
        assert home_dir() == Path.home() / "omero_annotate_ai"


@pytest.mark.unit
class TestFolderNames:
    @pytest.mark.parametrize(
        ("host", "port", "slug"),
        [
            ("omero.example.org", 4064, "omero.example.org-4064"),
            ("wss://omero.example.org/omero-ws", None, "omero.example.org-omero-ws"),
            ("LOCALHOST", 6064, "localhost-6064"),
        ],
    )
    def test_server_slug(self, host, port, slug):
        assert server_slug(host, port) == slug

    def test_omero_bundle_is_named_after_server_and_table(self, tmp_path):
        folder = omero_bundle(tmp_path, "localhost-6064", 42, "Nuclei set #1")
        assert folder == tmp_path / "localhost-6064" / "42_nuclei-set-1"

    def test_local_bundles_get_distinct_ids(self, tmp_path):
        first = local_bundle(tmp_path, new_local_id(), "run")
        second = local_bundle(tmp_path, new_local_id(), "run")
        assert first.parent == tmp_path / "local"
        assert first.name.endswith("_run") and first != second

    def test_a_set_is_found_by_its_id_whatever_its_name(self, tmp_path):
        server = tmp_path / "local"
        assert bundles_of(server, 12) == []
        for name in ("12_new", "12_old", "123_other"):
            (server / name).mkdir(parents=True)
        (server / "12_file").touch()
        assert [f.name for f in bundles_of(server, 12)] == ["12_new", "12_old"]

    def test_mask_path(self, tmp_path):
        assert (
            mask_path(tmp_path, "a1") == tmp_path / "annotation_output" / "a1_mask.tif"
        )


@pytest.mark.unit
class TestAtomicWrite:
    def test_writes_and_leaves_no_temp_file(self, tmp_path):
        target = tmp_path / "sub" / "table.csv"
        atomic_write(target, lambda tmp: tmp.write_text("x,y\n"))
        assert target.read_text() == "x,y\n"
        assert [p.name for p in target.parent.iterdir()] == ["table.csv"]

    def test_failed_write_keeps_the_old_file(self, tmp_path):
        target = tmp_path / "table.csv"
        target.write_text("old")

        def fail(tmp: Path) -> None:
            tmp.write_text("half")
            raise OSError("disk full")

        with pytest.raises(OSError, match="disk full"):
            atomic_write(target, fail)
        assert target.read_text() == "old"
        assert [p.name for p in tmp_path.iterdir()] == ["table.csv"]


@pytest.mark.unit
class TestScratchAndMasks:
    def test_fresh_scratch_removes_left_overs(self, tmp_path):
        stale = fresh_scratch(tmp_path, 1, 1) / "seg_00000.tif"
        stale.write_bytes(b"old")
        scratch = fresh_scratch(tmp_path, 1, 1)
        assert scratch == tmp_path / ".scratch" / "s1-b1"
        assert list(scratch.iterdir()) == []

    def test_masks_are_matched_by_exact_name(self, tmp_path):
        (tmp_path / "seg_00002.tif").write_bytes(b"")
        (tmp_path / "seg_00000.tiff").write_bytes(b"")
        (tmp_path / "other.tif").write_bytes(b"")
        masks = collect_masks(tmp_path, ["a", "b", "c"])
        assert {k: p.name for k, p in masks.items()} == {
            "a": "seg_00000.tiff",
            "c": "seg_00002.tif",
        }


class TestReadTiff:
    """A mask on OMERO can be small as a file and larger than the memory."""

    def test_the_announced_size_is_compared_with_the_image(self, tmp_path):
        path = tmp_path / "mask.tif"
        tifffile.imwrite(path, np.zeros((4100, 4100), np.uint8), compression="zlib")
        assert path.stat().st_size < 50_000
        with pytest.raises(IntegrityError, match="mask.tif holds 16810000 pixels"):
            read_tiff(path, lambda: 100)
        assert read_tiff(path, lambda: 4100 * 4100).shape == (4100, 4100)

    def test_a_small_one_asks_nothing(self, tmp_path):
        path = tmp_path / "mask.tif"
        tifffile.imwrite(path, np.zeros((64, 64), np.uint8))
        assert read_tiff(path, lambda: pytest.fail("asked")).shape == (64, 64)

    def test_a_tile_larger_than_the_image(self, tmp_path):
        path = tmp_path / "mask.tif"
        tile = {"tile": (4112, 4112), "compression": "zlib"}
        tifffile.imwrite(path, np.zeros((10, 10), np.uint8), **tile)
        with pytest.raises(IntegrityError):
            read_tiff(path, lambda: 100)


@pytest.mark.unit
class TestMask:
    @pytest.mark.parametrize("made_with", ["cellpose4:zellen_ä.pt; microsam:x", None])
    def test_a_mask_says_what_accepting_it_meant(self, tmp_path, made_with):
        labels = np.arange(12, dtype=np.uint32).reshape(3, 4)
        accepted = Accepted(3, "ab12", made_with)
        write_mask(tmp_path / "a.tif", labels, accepted)
        assert read_accepted(tmp_path / "a.tif") == accepted
        assert np.array_equal(tifffile.imread(tmp_path / "a.tif"), labels)

    def test_a_large_mask_is_written_in_few_strips_and_keeps_its_digest(self, tmp_path):
        """The app waits for it: with tifffile's own strips (here 96) an image of 10,000
        x 10,000 pixels took 5 s next to a busy thread, and now 1 s."""
        labels = np.zeros((2000, 3000), np.uint32)
        labels[100:900, 50:2500] = 70_000
        write_mask(tmp_path / "a.tif", labels, Accepted(1))
        with tifffile.TiffFile(tmp_path / "a.tif") as tif:
            page = tif.pages.first
            assert page.compression == tifffile.COMPRESSION.ADOBE_DEFLATE
            assert len(page.dataoffsets) == 4
        assert file_digest(tmp_path / "a.tif") == pixel_digest(labels)

    def test_a_mask_of_another_program_says_nothing(self, tmp_path):
        tifffile.imwrite(tmp_path / "a.tif", np.zeros((3, 4)), metadata=None)
        assert read_accepted(tmp_path / "a.tif") is None


@pytest.mark.unit
class TestTiff:
    @pytest.mark.parametrize(
        ("shape", "axes"),
        [((8, 9), None), ((3, 8, 9), None), ((1, 8, 9), None), ((8, 9, 3), "YXC")],
    )
    def test_pixels_and_their_size_survive(self, tmp_path, shape, axes):
        path = tmp_path / "a.tif"
        pixels = np.arange(np.prod(shape), dtype=np.uint16).reshape(shape)
        write_tiff(path, pixels, (1.5, 0.325, 0.65), axes=axes)
        np.testing.assert_array_equal(tifffile.imread(path), pixels)
        assert read_pixel_size(path) == pytest.approx((1.5, 0.325, 0.65))

    def test_resolution_is_what_other_programs_read(self, tmp_path):
        write_tiff(tmp_path / "a.tif", np.zeros((4, 4), np.uint32), (None, 0.5, 0.5))
        with tifffile.TiffFile(tmp_path / "a.tif") as tif:
            page = tif.pages.first
            assert page.resolutionunit == tifffile.RESUNIT.CENTIMETER
            assert page.resolution == (20000, 20000)

    def test_unknown_size_is_not_made_up(self, tmp_path):
        write_tiff(tmp_path / "a.tif", np.zeros((4, 4), np.uint8))
        assert read_pixel_size(tmp_path / "a.tif") == (None, None, None)


@pytest.mark.unit
class TestTakeFolder:
    def test_until_the_other_program_ends(self, tmp_path):
        with (
            another_program(tmp_path),
            pytest.raises(SetInUse, match="another window or program on this computer"),
        ):
            take_folder(tmp_path, "me")
        assert take_folder(tmp_path, "me") == "other"  # killed: nothing to clean up
        give_back_folder(tmp_path)

    def test_a_program_can_take_it_again(self, tmp_path):
        assert take_folder(tmp_path, "one") == ""
        assert take_folder(tmp_path, "two") == "one"
        give_back_folder(tmp_path)
        code = "import sys; from tests.fakes import *; from pathlib import Path\n"
        code += "with another_program(Path(sys.argv[1])): pass"
        run = [sys.executable, "-c", code, str(tmp_path)]
        assert subprocess.run(run, capture_output=True).returncode != 0  # still taken
        give_back_folder(tmp_path)
        assert subprocess.run(run, capture_output=True).returncode == 0

    def test_a_full_disk_does_not_leave_it_taken(self, tmp_path, monkeypatch):
        def full(*_):
            raise OSError(errno.ENOSPC, "No space left on device")

        with monkeypatch.context() as patch:
            patch.setattr("omero_annotate_ai.bundle.json.dumps", full)
            take_folder(tmp_path, "me")
        give_back_folder(tmp_path)
        with another_program(tmp_path):
            pass

    def test_a_process_started_meanwhile_does_not_keep_it(self, tmp_path):
        """A model or a training can outlive an app that was killed."""
        code = (
            "import subprocess, sys; from pathlib import Path; "
            "from omero_annotate_ai.bundle import take_folder; "
            "take_folder(Path(sys.argv[1]), 'app'); "
            "child = [sys.executable, '-c', 'import time; time.sleep(60)']; "
            "null = {'stdout': subprocess.DEVNULL, 'stderr': subprocess.DEVNULL}; "
            "print(subprocess.Popen(child, **null).pid)"
        )
        run = [sys.executable, "-c", code, str(tmp_path)]
        child = int(subprocess.run(run, capture_output=True, check=True).stdout)
        try:
            assert take_folder(tmp_path, "me") == "app"
            give_back_folder(tmp_path)
        finally:
            os.kill(child, signal.SIGTERM)

    def test_a_drive_that_cannot_lock_keeps_nobody_out(
        self, tmp_path, monkeypatch, caplog
    ):
        def refuse(file, on):
            raise OSError(errno.ENOLCK, "No locks available")

        monkeypatch.setattr("omero_annotate_ai.bundle._lock", refuse)
        take_folder(tmp_path, "me")
        assert "cannot be locked" in caplog.text
        give_back_folder(tmp_path)
