"""One run on several cards: the steps take effect in their order whoever finishes first, the result is that of one card bit for bit,
and a card that fails ends the run with a message."""
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import replay
from small_scenes import plate, scene_file, walls
from test_runs import PASS1, moving_job, still_job

from sionna.rt.sim.data.exportlock import holder
from sionna.rt.sim.engine import crew
from sionna.rt.sim.engine.crew import AHEAD, Answer, CardLost, Crew, Schedule, carry_out
from sionna.rt.sim.engine.run import FINISHED, PAUSED, run_job
from sionna.rt.sim.engine.stopwatch import Stopwatch


# ------------------------------------------------------------------------------------------------ the order, without any card
@dataclass(frozen=True)
class Step:
    kind: str
    at: int


class Counting:
    """A launch adds its number to the known ones, and asks once more if it is a multiple of 3. A solve must see exactly the launches
    before it."""

    def __init__(self):
        self.steps = [Step(kind, k) for k in range(12) for kind in ("launch", "solve", "solve", "store")]
        self.known, self.done, self.asked = [], [], []

    def independent(self, step):
        return step.kind == "launch"

    changes_chains = independent

    def proceed(self, step):
        if step.kind == "store":
            yield []
        elif step.kind == "launch":
            first, second = yield [("launch", step.at), ("launch", step.at + 100)]
            self.known += [first, second]
            if step.at % 3 == 0:
                more, = yield [("launch", step.at + 200)]
                self.known.append(more)
        else:
            seen, = yield [("solve", tuple(self.known))]
            assert seen == ("solve", tuple(self.known))
        self.done.append(step)

    def work(self, *task):
        self.asked.append(task)
        return task[1] if task[0] == "launch" else task


class Shuffled:
    """Cards that finish their tasks in a random order."""
    cards, ahead = 3, 3 * AHEAD

    def __init__(self, seed):
        self.random, self.open, self.most = np.random.default_rng(seed), [], 0

    def send(self, run, task):
        self.open.append((answer := Future(), run.work(*task)))
        return answer

    def has_room(self):
        return len(self.open) < 6

    def wait(self):
        self.most = max(self.most, len(self.open))
        answer, result = self.open.pop(self.random.integers(len(self.open)))
        answer.set_result(Answer(result, 3.0))


def test_steps_take_effect_in_order_whoever_is_first():
    plain = Counting()
    for step in plain.steps:
        carry_out(plain, step)
    for seed in range(20):
        run, cards = Counting(), Shuffled(seed)
        schedule = Schedule(run, cards)
        cost = [schedule.do(k) for k in range(len(run.steps))]
        assert run.done == run.steps and run.known == plain.known and sorted(run.asked) == sorted(plain.asked)
        assert cards.most == 6 and cost[0] == pytest.approx(3.0, abs=0.5)                       # three tasks of 3 s on three cards
    alone = Counting()
    schedule = Schedule(alone, crew.Alone())
    for k in range(len(alone.steps)):
        schedule.do(k)
        assert len(schedule._asked) == 0                                                          # nothing is done before its turn
    assert alone.asked == plain.asked


# ------------------------------------------------------------------------------------------------ real runs
def two() -> list[int]:
    """Two processes: on two cards if there are, else both on the one card, or on the processor."""
    import mitsuba as mi
    from sionna.rt.sim.supervise.computer import cards
    if not (mi.variant() or "").startswith("cuda"):
        return [-1, -1]
    have = [c["index"] for c in cards()]
    return have[:2] if len(have) > 1 else [have[0]] * 2


def content(run: Path) -> dict:
    """Every array of a run, as bytes."""
    out = {}
    for f in sorted(run.rglob("*.np[zy]")):
        if "scene" not in f.parts and "check" not in f.parts:
            z = np.load(f)
            for k in (z.files if f.suffix == ".npz" else [""]):
                v = z[k] if k else z
                out[f"{f.relative_to(run).as_posix()}/{k}"] = (v.dtype.str, v.shape, v.tobytes())
    return out


def same(a: Path, b: Path) -> None:
    x, y = content(a), content(b)
    assert x.keys() == y.keys() and x
    assert [k for k in x if x[k] != y[k]] == []


DIFFUSE = {"max_depth": 2, "samples_per_src": 100_000, "diffraction": False, "los": False, "diffuse_reflection": True, "seed": 7}


@pytest.fixture(scope="module")
def rough(tmp_path_factory) -> dict:
    """Fields of a job in a yard with a house, whose walls scatter."""
    folder = tmp_path_factory.mktemp("yard")
    surfaces = {"floor": (plate(folder, "floor", [-60, -60, 0], [120, 0, 0], [0, 120, 0]), "concrete_ground"),
                "house": (walls(folder, "house", [(5, 8), (15, 8), (15, 18), (5, 18), (5, 8)], 9.0), "concrete_wall"),
                "wall": (plate(folder, "wall", [-40, -12, 0], [80, 0, 0], [0, 0, 6]), "concrete_wall")}
    return {"scene": {"file": scene_file(folder, surfaces)}, "material_overrides": {"concrete_wall": {"scattering": {"S": 0.4, "K_x": 0.3, "pattern": "lambertian"}}},
            "pass2": DIFFUSE}


@pytest.fixture(scope="module")
def same_launches(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        replay.use(tmp_path_factory.mktemp("launches"), patch)
        yield


@pytest.fixture(scope="module")
def whole(rough, same_launches, tmp_path_factory) -> Path:
    folder = tmp_path_factory.mktemp("crew") / "one"
    assert run_job(moving_job(**rough, launch_max=3), folder) == FINISHED
    assert any(k.startswith("chains/A_pass2.npz/ue") and x[1][0] > 100 for k, x in content(folder).items())
    return folder


@pytest.mark.slow
def test_two_cards_give_what_one_gives(whole, rough, tmp_path):
    assert run_job(moving_job(**rough, launch_max=3), tmp_path / "two", two()) == FINISHED
    same(whole, tmp_path / "two")
    about = json.loads((tmp_path / "two/run.json").read_text())
    assert about["cards"] == 2 and about["launches"] == json.loads((whole / "run.json").read_text())["launches"] and about["seconds"]["solve_p1"] > 0


@pytest.mark.slow
def test_a_run_goes_on_with_another_number_of_cards(whole, rough, tmp_path):
    """One card, then two, then one again, each until its first checkpoint."""
    folder, job = tmp_path / "run", moving_job(**rough, launch_max=3)
    for cards in (None, two(), None, two()):
        folder.mkdir(exist_ok=True)
        (folder / "PAUSE").touch()
        assert run_job(job, folder, cards) == PAUSED
    assert run_job(job, folder, two()) == FINISHED
    same(whole, folder)


@pytest.mark.slow
def test_a_still_run_on_two_cards(rough, tmp_path):
    job = still_job(**rough, pass1={**PASS1, "seeds": [1, 2]})
    assert run_job(job, tmp_path / "one") == run_job(job, tmp_path / "two", two()) == FINISHED
    a, b = (json.loads((tmp_path / r / "metrics.json").read_text()) for r in ("one", "two"))
    h, g = np.load(tmp_path / "one/H.npy"), np.load(tmp_path / "two/H.npy")
    # A still run keeps what its launches compute, and two of these on one card differ by -42 dB as well
    assert np.sum(np.abs(h - g) ** 2) < 1e-3 * np.sum(np.abs(h) ** 2) and [m["n_paths"] for m in a] == [m["n_paths"] for m in b]


@pytest.mark.slow
def test_a_card_that_dies_ends_the_run_at_once(tmp_path, monkeypatch):
    """Its message says which one, no other process stays, and the run goes on later."""
    folder, sent, hands = tmp_path / "run", [], []

    def send(self, run, task, usual=Crew.send):
        sent.append(task)
        if len(sent) == 6:
            hands.extend(self._hands)
            self._hands[1].process.kill()
        return usual(self, run, task)
    monkeypatch.setattr(Crew, "send", send)
    begun = time.time()
    with pytest.raises(CardLost, match="ended in the middle of its work"):
        run_job(moving_job(), folder, two())
    assert time.time() - begun < 120 and all(h.process.poll() is not None for h in hands) and holder(folder, "run.lock") is None
    said = json.loads((folder / "progress.json").read_text())
    assert said["state"] == "failed" and "ended in the middle" in said["warnings"][-1] and len(said["pids"]) == 3
    monkeypatch.undo()
    assert run_job(moving_job(), folder, two()) == FINISHED


@pytest.mark.slow
def test_a_diffuse_pass_that_finds_nothing(tmp_path):
    """The materials of Sionna's own scenes do not scatter."""
    assert run_job(moving_job(pass2=DIFFUSE, window={"start_ms": 0, "stop_ms": 20}), tmp_path / "run") == FINISHED


@pytest.mark.slow
def test_what_goes_wrong_at_a_card_is_told_in_its_words(tmp_path):
    with Crew(moving_job(), two()) as cards:
        class Nothing:
            watch, news = Stopwatch(), staticmethod(lambda mark: ({}, None))
        cards.send(Nothing, ("solve again", 99, [], 0))
        with pytest.raises(CardLost, match="card -?[0-9]+: StopIteration"):
            cards.wait()
    with pytest.raises((CardLost, FileNotFoundError)):                                            # whoever says it first
        run_job(moving_job(scene={"file": "no such scene"}), tmp_path / "run", two())


@pytest.mark.slow
@pytest.mark.skipif(os.name == "nt", reason="there a process is ended by its handle, which the tests of steering try")
def test_no_card_outlives_its_run(tmp_path):
    import signal
    import subprocess
    import sys
    from test_runs import ENGINE
    file, folder = tmp_path / "job.json", tmp_path / "run"
    file.write_text(json.dumps(moving_job(window={"start_ms": 0, "stop_ms": 2000}).fields))
    code = "import sys; from sionna.rt.sim import Simulation; Simulation(sys.argv[1]).run(sys.argv[2], cards=[int(c) for c in sys.argv[3].split(',')])"
    run = subprocess.Popen([sys.executable, "-s", "-c", code, str(file), str(folder), ",".join(map(str, two()))], env={**os.environ, "PYTHONPATH": str(ENGINE)})
    while len((json.loads((folder / "progress.json").read_text()) if (folder / "progress.json").exists() else {}).get("pids") or []) < 3:
        time.sleep(0.2)
        assert run.poll() is None
    time.sleep(3)
    cards = json.loads((folder / "progress.json").read_text())["pids"][1:]
    run.send_signal(signal.SIGKILL), run.wait()
    until = time.time() + 10
    alive = lambda pid: Path(f"/proc/{pid}/stat").exists() and Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
    while any(map(alive, cards)) and time.time() < until:
        time.sleep(0.1)
    assert not any(map(alive, cards))


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["moving", "still"])
def test_the_process_that_leads_the_cards_needs_none(rough, tmp_path, kind):
    """It loads neither the scene nor the ray tracer, so it takes no memory of a card, and none has to be free for it."""
    from sionna.rt.sim import cli
    (tmp_path / "job.json").write_text(json.dumps((moving_job if kind == "moving" else still_job)(**rough).fields))
    code = (f"import sys, runpy\nsys.argv = ['cli.py', 'run', {str(tmp_path / 'job.json')!r}, {str(tmp_path / 'run')!r}, '--gpu={','.join(map(str, two()))}']\n"
            f"try: runpy.run_path({cli.__file__!r}, run_name='__main__')\nexcept SystemExit as e: assert not e.code, e.code\n"
            "assert not {'mitsuba', 'drjit'} & set(sys.modules)")
    r = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    objects = json.loads((tmp_path / "run/objects.json").read_text())
    assert {o["material"].split("~")[0] for o in objects.values()} == {"concrete_wall", "concrete_ground"} and json.loads((tmp_path / "run/run.json").read_text())["complete"]


def test_what_a_card_says_is_told_when_its_step_takes_effect():
    """The seconds and warnings of a card are taken up on the thread that also reads them, and not whenever they come in."""
    class Told(Counting):
        def __init__(self):
            super().__init__()
            self.watch, self.said = Stopwatch(), []

        def warn(self, text):
            self.said.append((threading.current_thread() is threading.main_thread(), text, len(self.done)))

    class Talking(Shuffled):
        def wait(self):
            answer, result = self.open.pop(self.random.integers(len(self.open)))
            answer.set_result(Answer(result, 1.0, {"launch_p1": 1.0}, [f"from {result}"]))
    run, cards = Told(), Talking(3)
    schedule = Schedule(run, cards)
    for k in range(len(run.steps)):
        schedule.do(k)
        assert run.watch.seconds["launch_p1"] == len(run.said) == sum(1 for *_, done in run.said if done <= k)
    assert all(here for here, *_ in run.said) and len(run.said) == len(run.asked)


def test_a_checkpoint_keeps_whose_turn_it_was_when_it_was_made():
    """The pen writes it later, while the run already goes on."""
    from types import SimpleNamespace

    from sionna.rt.sim.engine.from_users import Turns
    from sionna.rt.sim.engine.moving import MovingRun
    run, handed = MovingRun.__new__(MovingRun), []
    run.pools, run.solved, run.launched, run.stored, run.fresh, run._saved = {}, {}, {}, {}, {}, {}
    run.monitor, run.launches, run.user_launches, run.turns = SimpleNamespace(size=lambda: 0), 1, 1, Turns(2, 0.03)
    run.pen = SimpleNamespace(hand_over=lambda write, *what: handed.append(what))
    run.turns.launched(5, 0, 0.5)
    run.save(None, {})
    run.turns.launched(5, 1, 0.0), run.turns.launched(6, 1, 0.5)
    assert handed[0][1]["turns"] == {5: [0, 1, True]}
