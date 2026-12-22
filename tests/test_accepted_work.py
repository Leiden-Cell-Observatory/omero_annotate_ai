"""Whatever happens, outlines somebody accepted can be found again.

Two people, each at their own computer and both at a shared one, work on one set at
random. Programs crash and calls fail before or after any single write, and at any of
them another program may do something. Then everybody opens the set, and what is in it is
compared with what was accepted.
"""

import contextlib
import itertools
import random
import time
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("qtpy")

from omero_annotate_ai import bundle, claims, session, trainingset  # noqa: E402
from omero_annotate_ai.app import loop as loop_module  # noqa: E402
from omero_annotate_ai.bundle import pixel_digest  # noqa: E402
from omero_annotate_ai.errors import ConnectionFailed, OmeroAnnotateAIError  # noqa: E402
from omero_annotate_ai.events import ReconcileAction, SessionStarted  # noqa: E402
from omero_annotate_ai.history import BY_HAND  # noqa: E402
from tests.fakes import Crash, create_set, omero_set  # noqa: E402

pytestmark = pytest.mark.napari

PEOPLE = {"a": ("anna",), "b": ("ben",), "shared": ("anna", "ben")}  # by computer
MODELS = (None, "cellpose4:cpsam_v2", "microsam:vit_b_lm")
REMOTE = """read_table write_rows read_rows update_cells read_config replace_config
upload_label upload_roi find_tagged download_label label_accepted delete_objects
retire_label retired_labels read_history add_history object_exists access"""


class Program(SimpleNamespace):
    """A program on a computer; also the IO worker of its AnnotateLoop."""

    def __init__(self, computer, person=""):
        super().__init__(computer=computer, person=person, online=True, dead=False)
        self.ts = self.loop = self.image = None
        self.queue, self.busy = deque(), False
        self.holds = {}  # the folders it has taken
        self.faults = []  # [writes until then, what, when]

    def run(self, call, done, failed=lambda error: None):
        self.queue.append((call, done, failed))


class World:
    def __init__(self, tmp_path, seed, patch):
        self.rng, self.tmp, self.now = random.Random(seed), tmp_path, None
        self.accepts, self.repairs, self.numbers = [], [], itertools.count(1)
        self.local = seed % 5 == 0
        config, self.source, self.omero = omero_set(tmp_path, self.rng.randint(1, 2))
        config.storage = "local" if self.local else "omero"
        where = ["shared"] * 3 if self.local else ["a", "b", "shared", "shared"]
        self.programs = [Program(c) for c in self.rng.sample(where, 3)]
        self.wire(patch)
        with self.at(Program("shared", "anna")):
            ts = create_set(config, self.source, self.omero, tmp_path / "shared")
        self.ref = ts.bundle_dir if self.local else ts.table_id
        self.units = [r.annotation_id for r in ts.rows]

    def wire(self, patch):
        """Every write to the disk and every call to OMERO goes through ``step``."""

        def through(real, name, remote=False):
            def call(*args, **kwargs):
                with self.step(name, remote):
                    return real(*args, **kwargs)

            return call

        def ensure(conn):
            if not self.now.online:
                raise ConnectionFailed("offline")

        patch.setattr("os.fsync", through(lambda fd: None, "fsync"))
        for name in ("replace", "unlink"):
            patch.setattr(Path, name, through(getattr(Path, name), name))
        for name in REMOTE.split():
            setattr(self.omero, name, through(getattr(self.omero, name), name, True))
        clock = SimpleNamespace(monotonic=time.monotonic, sleep=lambda _: None)
        host = SimpleNamespace(gethostname=lambda: self.now.computer)
        user = SimpleNamespace(getuser=lambda: self.now.person)
        patch.setattr(trainingset, "ensure_connected", ensure)
        patch.setattr(loop_module, "enter_group_of", lambda *_: None)
        patch.setattr(trainingset, "getpass", user)
        patch.setattr(claims, "socket", host)
        for module in (trainingset, claims):
            patch.setattr(module, "time", clock)
        patch.setattr(bundle, "_holds", {})
        patch.setattr(session, "give_back_folder", None)  # see at()

    @contextlib.contextmanager
    def step(self, name, remote):
        me, after = self.now, None
        if me is None:  # pytest itself
            yield
            return
        if me.dead:
            raise Crash
        for fault in list(me.faults):
            # OMERO tables cannot compare and set: what somebody saves between the last
            # look at a row and its write is overwritten. Nothing helps against that, so
            # here nobody else does anything at that moment.
            if fault[1] == (
                "others" if name == "write_rows" else "fail" if not remote else ""
            ):
                continue
            fault[0] -= 1
            if fault[0] > 0:
                continue
            me.faults.remove(fault)
            if fault[1] == "others":
                for _ in range(self.rng.randint(1, 6)):
                    self.anything([p for p in self.programs if p is not me])
            elif fault[2] == "after":
                after = fault[1]
            else:
                self.accident(fault[1])
        if remote and not me.online:
            raise ConnectionError("offline")
        yield
        if after:
            self.accident(after)

    def accident(self, what):
        self.now.dead = what == "crash"
        raise Crash if self.now.dead else ConnectionError("lost")

    @contextlib.contextmanager
    def at(self, program):
        """This program runs now, with its own locks."""

        def give_back(folder):
            if not program.dead:
                with self.at(program):
                    bundle.give_back_folder(folder)

        before = self.now, bundle._holds, session.give_back_folder
        self.now, bundle._holds = program, program.holds
        session.give_back_folder = give_back
        try:
            yield
        finally:
            self.now, bundle._holds, session.give_back_folder = before

    # --- what people do

    def anything(self, programs):
        """One of them does something that makes sense there."""
        if (program := self.rng.choice(programs)).busy:
            return
        does = {"fault": 6}
        if program.loop is not None:
            does |= {"io": 25, "previous": 6, "close": 4}
            if program.image is not None and not program.loop._closed:
                does |= {"accept": 30, "skip": 2, "exclude": 3}
        elif program.ts is None or program.ts.read_only:
            does |= {"open": 30}
        else:
            does |= {"open": 8, "start": 25, "restore": 4}
        (name,) = self.rng.choices(list(does), list(does.values()))
        program.busy = True  # not again, while others do something meanwhile
        try:
            with self.at(program):
                loops = name in ("previous", "skip", "exclude", "close")
                getattr(program.loop, name)() if loops else getattr(self, name)(program)
        except Crash:
            for hold in program.holds.values():
                hold.file.close()
            program.dead = True
            self.programs[self.programs.index(program)] = Program(program.computer)
        program.busy = False

    def fault(self, program):
        program.online = self.rng.random() < 0.8
        what = self.rng.choice(["crash", "fail", "others"])
        at = int(self.rng.expovariate(1 / 12)) + 1
        program.faults.append([at, what, self.rng.choice(["before", "after"])])

    def open(self, program, person=None):
        """Whatever others left there, opening it fails for the network only."""

        def hear(event):
            self.repairs += [event] if isinstance(event, ReconcileAction) else []
            if isinstance(event, SessionStarted):
                program.session = event.session

        program.person = person or self.rng.choice(PEOPLE[program.computer])
        fine, program.ts = program.online and not program.faults, None
        try:
            program.ts = trainingset.TrainingSet.open(
                self.ref,
                None if self.local else self.omero.conn(program.person),
                home=self.tmp / program.computer,
                image_source=self.source,
                omero_writes=self.omero,
                events=hear,
            )
        except (OSError, OmeroAnnotateAIError):
            assert not fine

    def start(self, program):
        review, ahead = self.rng.random() < 0.5, self.rng.randint(1, 3)
        program.loop = loop = loop_module.AnnotateLoop(
            program.ts, program, batch_size=ahead, review=review
        )
        loop.shown.connect(lambda image: setattr(program, "image", image))
        for nothing in (loop.waiting, loop.finished):
            nothing.connect(lambda *_: setattr(program, "image", None))
        loop.start()
        for _ in range(3):
            self.io(program)

    def io(self, program):
        """The IO worker does its next job."""
        loop = program.loop
        if loop is not None and not program.queue:
            for job in loop._jobs.values():
                job.due = 0.0
            loop._load_due = 0.0
            loop._pump()
        if program.queue:
            call, done, failed = program.queue.popleft()
            try:
                value = call()
            except Exception as error:  # noqa: BLE001 - as the worker does
                done, value = failed, error
            done(value)
        if loop is not None and loop._closed and not program.queue:
            program.loop = program.image = None

    def accepted(self, program, unit, labels, made):
        accept = SimpleNamespace(unit=unit, digest=pixel_digest(labels), labels=labels)
        accept.who, accept.made, accept.sure = program.person, made or BY_HAND, False
        accept.session = program.session
        self.accepts.append(accept)
        return accept

    def accept(self, program):
        made, labels = self.rng.choice(MODELS), np.zeros((16, 16), np.uint32)
        labels[2:9, 3:7] = next(self.numbers)
        accept = self.accepted(program, program.image.annotation_id, labels, made)
        program.loop.accept(labels, made)
        accept.sure = True  # the program did not end meanwhile

    def restore(self, program):
        unit, history = self.rng.choice(self.units), program.ts.history
        found = [e for e in history.of(unit) if e.mask and e.action != "checked"]
        found += history.unsaved(unit)
        if found:
            event = self.rng.choice(found)
            labels = next(a.labels for a in self.accepts if a.digest == event.mask)
            program.session = 0
            accept = self.accepted(program, unit, labels, event.made_with)
            with contextlib.suppress(OSError, OmeroAnnotateAIError, LookupError):
                program.ts.restore(unit, event.mask)
            accept.session = program.session

    # --- the end

    def everybody_opens_it(self):
        everybody = [Program(c, p) for c, people in PEOPLE.items() for p in people]
        everybody = [p for p in everybody if not self.local or p.computer == "shared"]
        for program in everybody:
            with self.at(program):
                self.open(program, program.person)
            assert not program.ts.read_only
        return everybody

    def finish(self):
        for program in self.programs:
            program.faults, program.online = [], True
            with self.at(program):
                if program.loop is not None:
                    program.loop.close()
                while program.loop is not None:
                    self.io(program)
        self.everybody_opens_it()
        self.repairs, table = [], {i: t.copy() for i, t in self.omero.tables.items()}
        everybody = self.everybody_opens_it()
        assert not self.repairs
        assert all(t.equals(table[i]) for i, t in self.omero.tables.items())
        for unit in self.units:
            self.check(unit, everybody)

    def check(self, unit, everybody):
        rows = [
            next(r for r in p.ts.rows if r.annotation_id == unit) for p in everybody
        ]
        row, current = rows[0], rows[0].mask_digest or ""
        assert {r.mask_digest or "" for r in rows} == {current}
        mine, found = [a for a in self.accepts if a.unit == unit], {current}
        right = {(a.digest, a.session, a.who, a.made) for a in mine}
        for program in everybody:
            with self.at(program):
                history = program.ts.history
                events = [e for e in history.of(unit) if e.action != "checked"]
                drawn = [e for e in events if e.mask]
                assert all(history.mask(unit, e.mask) is not None for e in drawn)
                found |= {e.mask for e in (*drawn, *history.unsaved(unit))}
            assert {(e.mask, e.session, e.who, e.made_with) for e in drawn} <= right
            if row.processed:
                assert (events[-1].mask, events[-1].session) == (current, row.session)
        known = [a for a in mine if a.sure or a.digest in found]
        for i, accept in enumerate(known):
            # Accepting again in a session replaces what waited to be saved.
            later = any(a.session == accept.session for a in known[i + 1 :])
            assert later or accept.digest in found
        if not self.local:
            there = self.omero.uploads_per_tag().get(everybody[0].ts.upload_tag(unit))
            assert there == ((1, 1) if current else None)
            if current:
                assert pixel_digest(self.omero.labels[row.label_id].pixels) == current
                assert pixel_digest(self.omero.rois[row.roi_id].pixels) == current


# These found bugs once.
SEEDS = (2052, 2084, 2102, 2158, 2161, 2175, 2193, 2260)
SEEDS += (3073, 3149, 3178, 3195, 3325, 3341, 3372, 3413)


@pytest.mark.parametrize("seed", SEEDS)
def test_accepted_outlines_are_found_again(tmp_path, monkeypatch, qapp, seed):
    world = World(tmp_path, seed, monkeypatch)
    for _ in range(45):
        world.anything(world.programs)
    world.finish()
