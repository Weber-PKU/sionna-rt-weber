"""Whole runs, still and moving, on a scene that comes with Sionna, so no site is needed: what they write, that a run
killed at any moment or paused goes on to the same result, and that path modifiers reach every solution."""
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from sionna.rt.sim.data.jobspec import Job
from sionna.rt.sim.data.rawpaths import RawPaths
from sionna.rt.sim.data.trackrun import TrackRun
from sionna.rt.sim.engine import stage as stage_module
from sionna.rt.sim.engine.run import FINISHED, PAUSED, run_job

SCENE = {"file": "simple_street_canyon_with_cars"}
STATIONS = [{"name": "A", "position": [-30.0, 0.0, 10.0], "azimuth_deg": 0.0, "downtilt_deg": 10.0},
            {"name": "B", "position": [35.0, 4.0, 10.0], "azimuth_deg": 180.0, "downtilt_deg": 10.0}]
PASS1 = {"max_depth": 3, "samples_per_src": 1_000_000, "diffraction": True, "seed": 7}
WALKS = [{"ue": 0, "start": [10.0, -3.0, 1.5], "end": [12.0, -3.0, 1.5], "speed": 5.0},
         {"ue": 1, "start": [0.0, 5.0, 1.5], "end": [-3.0, 5.0, 1.5], "speed": 10.0}]
pytestmark = pytest.mark.slow
FREQS = 3.5e9 + np.linspace(-9.5e6, 9.5e6, 14)
ENGINE = Path(stage_module.__file__).resolve().parents[4]                             # the folder that holds sionna/


def still_job(**more) -> Job:
    return Job({"name": "still", "scene": SCENE, "stations": STATIONS, "points": [[10.0, -3.0, 1.5], [0.0, 5.0, 1.5]],
                "pass1": PASS1, **more})


def moving_job(**more) -> Job:
    return Job({"name": "moving", "scene": SCENE, "stations": STATIONS, "world": {"kind": "tracks", "tracks": WALKS},
                "window": {"start_ms": 0, "stop_ms": 100}, "pass1": PASS1, "discovery_ms": 10, "lookahead_ms": 20,
                "diffuse_discovery_ms": 20, "preview_ms": 20, "block_ms": 50, **more})


def channel(paths: dict) -> np.ndarray:
    return np.einsum("prt,fp->frt", paths["a"], np.exp(-2j * np.pi * FREQS[:, None] * paths["tau"][None]))


def worst_nmse_db(run_a: Path, run_b: Path, times) -> float:
    a, b = TrackRun(run_a), TrackRun(run_b)
    h, g = (np.array([[channel(r.paths_at(link["id"], t)) for t in times] for link in r.links]) for r in (a, b))
    power = lambda x: (np.abs(x) ** 2).sum((2, 3, 4))
    return float(10 * np.log10(np.maximum(power(h - g) / power(h), 1e-30)).max())


@pytest.fixture(scope="module")
def moving(tmp_path_factory) -> Path:
    """An uninterrupted moving run."""
    folder = tmp_path_factory.mktemp("runs") / "whole"
    assert run_job(moving_job(), folder) == FINISHED
    return folder


def test_a_still_run_needs_no_site(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RT_SITE_ROOT", raising=False)
    assert run_job(still_job(), tmp_path / "run") == FINISHED
    run = tmp_path / "run"
    about, links = (json.loads((run / name).read_text()) for name in ("run.json", "links.json"))
    assert about["complete"] and about["format"] == "sionna.rt.sim/still/1" and about["passes"] == [1] and about["modifiers"] == []
    assert [(l["station"], l["ue"]) for l in links] == [("A", 0), ("B", 0), ("A", 1), ("B", 1)]
    h = np.load(run / "H.npy")
    assert h.shape[0] == 4 and (np.abs(h).max((1, 2)) > 0).all()
    assert list((run / "scene" / "meshes").glob("*.ply")) and (run / "scene" / "scene.xml").exists()
    raw = RawPaths.load(run / "raw" / "A_pass1")
    objects = json.loads((run / "objects.json").read_text())
    assert {str(i) for i in raw.objects[raw.objects >= 0]} <= set(objects)
    assert json.loads((run / "progress.json").read_text())["state"] == "done" and not (run / "state").exists()


def test_a_moving_run_holds_every_instant(moving):
    run = TrackRun(moving)
    assert run.run["complete"] and len(run.links) == 4 and run.run["passes"] == [1]
    count = [[len(run.paths_at(link["id"], t)["tau"]) for t in range(0, 101)] for link in run.links]
    assert np.min(count) > 0
    line_of_sight = min(run.paths_at(0, 50)["tau"])
    assert line_of_sight == pytest.approx(np.linalg.norm([40.25, -3.0, -8.5]) / 299792458.0, rel=1e-6)   # 0.25 m walked
    assert len(run.preview("A", 40)["p1_points"]) == len(run.preview("A", 40)["p1_tau"]) > 0
    lines = [json.loads(x) for x in (moving / "monitor.jsonl").read_text().splitlines()]
    solved = [x["missed_share_max"] for x in lines if x.get("check") == "launch_vs_solved"]
    assert len(solved) == 11 * 2 and max(solved) < 1e-3


def test_a_moving_run_agrees_with_still_runs_at_its_instants(moving, tmp_path):
    """The two kinds of run are one engine: the same users at one instant give the same channel, if as many launches
    looked for paths."""
    points = [[10.0 + 5.0 * 0.05, -3.0, 1.5], [0.0 - 10.0 * 0.05, 5.0, 1.5]]                                # at 50 ms
    seeds = [PASS1["seed"] + k for k in range(11)]
    assert run_job(still_job(points=points, pass1={**PASS1, "seeds": seeds}), tmp_path / "still") == FINISHED
    run, links = TrackRun(moving), json.loads((tmp_path / "still" / "links.json").read_text())
    for station in "AB":
        raw = RawPaths.load(tmp_path / "still" / "raw" / f"{station}_pass1")
        for row, ue in enumerate([l["ue"] for l in links if l["station"] == station]):
            found = raw.valid[row]
            h = channel({"a": np.moveaxis(raw.a[row][:, :, found], 2, 0), "tau": raw.tau[row, found]})
            link = next(l["id"] for l in run.links if (l["station"], l["ue"]) == (station, ue))
            g = channel(run.paths_at(link, 50))
            assert np.sum(np.abs(h - g) ** 2) < 1e-3 * np.sum(np.abs(h) ** 2)              # other rays, a few weak paths


def start(job: Job, folder: Path) -> subprocess.Popen:
    """The run as a process of its own, as on a server."""
    file = folder.with_suffix(".json")
    file.write_text(json.dumps(job.fields))
    code = ("import json, sys; from sionna.rt.sim.data.jobspec import Job; from sionna.rt.sim.engine.run import run_job; "
            "sys.exit(run_job(Job(json.load(open(sys.argv[1]))), sys.argv[2]))")
    return subprocess.Popen([sys.executable, "-s", "-c", code, str(file), str(folder)],
                            env={**os.environ, "PYTHONPATH": str(ENGINE)}, stderr=subprocess.PIPE, text=True)


def test_a_point_that_slides_to_the_next_triangle_is_not_missing(tmp_path):
    """The floor is two triangles. The user's reflection on it crosses their common edge at 50 ms, and the launches after
    that find a second chain for the path that the store holds all the time."""
    walk = {"ue": 0, "start": [8.23, -3.0, 1.5], "end": [9.23, -3.0, 1.5], "speed": 10.0}
    folder = tmp_path / "run"
    assert run_job(moving_job(stations=STATIONS[:1], world={"kind": "tracks", "tracks": [walk]}), folder) == FINISHED
    run = TrackRun(folder)
    names, table = {int(k): o["name"] for k, o in run.objects.items()}, run.chains("A", 1)
    on_floor = [k for k in range(len(table["ue"])) if table["types"][k].tolist() == [1, 0, 0]
                and names[table["objects"][k, 0]] == "floor"]
    assert {table["prims"][k, 0] for k in on_floor} == {0, 1} and max(table["first_ms"][on_floor]) >= 50
    held = [int(np.isin(run.paths_at(0, t)["chain"], on_floor).sum()) for t in range(0, 101)]
    assert held == [1] * 101
    gaps = [json.loads(x) for x in (folder / "monitor.jsonl").read_text().splitlines() if "store_gap" in x]
    floor = run.paths_at(0, 30)
    share = (np.abs(floor["a"][np.isin(floor["chain"], on_floor)]) ** 2).sum() / (np.abs(floor["a"]) ** 2).sum()
    assert gaps and share > 0.02 and all(g["share_max"] < 0.1 * share for g in gaps)


def test_a_time_without_any_user_is_no_trouble(tmp_path, monkeypatch):
    """Users of a generated world come and go; here both are away from 30 to 59 ms, with launches and previews in between."""
    from sionna.rt.sim.world.world import TrackWorld
    there = TrackWorld.ue_state
    away = lambda self, t: ([], np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3))) if 30 <= t < 60 else there(self, t)
    monkeypatch.setattr(TrackWorld, "ue_state", away)
    assert run_job(moving_job(), tmp_path / "run") == FINISHED
    run = TrackRun(tmp_path / "run")
    count = [len(run.paths_at(0, t)["tau"]) for t in range(0, 101)]
    assert min(count[:30]) > 0 and max(count[30:60]) == 0 and min(count[60:]) > 0


def last_word(folder: Path) -> int:
    """When progress.json was written last (0: never). A session begins by writing it."""
    file = folder / "progress.json"
    return file.stat().st_mtime_ns if file.exists() else 0


@pytest.mark.skipif(os.name == "nt", reason="kill -9 is a signal of POSIX")
def test_a_run_killed_at_any_moment_goes_on_to_the_same_result(moving, tmp_path):
    """Seven times kill -9 between the first moments of a session and about its end, wherever that falls: while loading,
    launching, solving, or writing blocks and checkpoints."""
    folder, job = tmp_path / "killed", moving_job(checkpoint_s=0.1, solve_ms=0.25)       # solved more often, to last longer
    for wait in (0.0, 1.0, 1.8, 1.4, 2.2, 0.6, 1.6, None):
        before, process = last_word(folder), start(job, folder)
        while last_word(folder) == before and process.poll() is None:
            time.sleep(0.01)
        try:
            process.wait(wait)
            assert process.returncode == FINISHED, process.stderr.read()[-2000:]
            break
        except subprocess.TimeoutExpired:
            process.send_signal(signal.SIGKILL)
            process.wait()
    about = json.loads((folder / "run.json").read_text())
    assert about["complete"] and about["sessions"] >= 3                              # it did go on, not start again
    assert worst_nmse_db(moving, folder, range(0, 101, 5)) < -80
    keys = lambda run: [tuple(str(json.loads(x).get(k)) for k in ("tick", "station", "pass", "check"))
                        for x in (run / "monitor.jsonl").read_text().splitlines()]
    assert keys(folder) == keys(moving)
    assert sorted(p.name for p in folder.iterdir()) == sorted(p.name for p in moving.iterdir())


def test_a_paused_run_says_so_and_goes_on(moving, tmp_path):
    folder = tmp_path / "paused"
    folder.mkdir()
    (folder / "PAUSE").touch()
    assert run_job(moving_job(), folder) == PAUSED
    assert json.loads((folder / "progress.json").read_text())["state"] == "paused" and not (folder / "PAUSE").exists()
    assert "paused" in (folder / "summary.log").read_text().splitlines()[-1]
    assert run_job(moving_job(), folder) == FINISHED
    assert worst_nmse_db(moving, folder, range(0, 101, 20)) < -80


def test_a_paused_still_run_keeps_the_stations_it_has(tmp_path):
    whole, folder = tmp_path / "whole", tmp_path / "paused"
    assert run_job(still_job(), whole) == FINISHED
    folder.mkdir()
    (folder / "PAUSE").touch()
    assert run_job(still_job(), folder) == PAUSED
    first = (folder / "raw" / "A_pass1.npz").stat().st_mtime_ns
    assert not (folder / "raw" / "B_pass1.npz").exists()
    assert run_job(still_job(), folder) == FINISHED
    assert (folder / "raw" / "A_pass1.npz").stat().st_mtime_ns == first
    h, g = np.load(whole / "H.npy"), np.load(folder / "H.npy")
    assert np.sum(np.abs(h - g) ** 2) < 1e-8 * np.sum(np.abs(h) ** 2)


class Halving:
    """A modifier that halves the amplitude of every path with a reflection, and checks what it is given."""
    name = "halving"

    def describe(self):
        return {"name": self.name}

    def save(self, folder):
        pass

    def factor(self, points, count, t_ms):
        assert points.shape[1:] == (PASS1["max_depth"] + 2, 3) and points.dtype == np.float64 and 0 <= t_ms <= 100
        ends = points[np.arange(len(points)), count]
        assert (np.linalg.norm(points[:, 0, :2] - [-30.0, 0.0], axis=1) < 0.1).all() or (points[:, 0, 0] > 30).all()
        assert np.allclose(ends[:, 2], 1.5)                                                   # the last corner is the user
        return np.where(count > 1, 0.5, 1.0)


@pytest.mark.parametrize("kind", ["still", "moving"])
def test_modifiers_reach_every_solution(kind, moving, tmp_path, monkeypatch):
    from sionna.rt.sim import propagation
    monkeypatch.setattr(propagation, "make_modifiers", lambda *_: [Halving()])
    folder = tmp_path / "run"
    if kind == "moving":
        assert run_job(moving_job(), folder) == FINISHED
        a, b = (TrackRun(r) for r in (moving, folder))
        for t in (0, 20, 73):                                                            # with a preview and without
            p, q = a.paths_at(0, t), b.paths_at(0, t)
            power = lambda x: np.sort((np.abs(x["a"]) ** 2).sum((1, 2)) * np.where((x["types"] != 0).any(1) & (x is p), 0.25, 1))
            assert np.allclose(power(p), power(q), rtol=2e-3)
    else:
        assert run_job(still_job(), folder) == FINISHED
        monkeypatch.undo()
        assert run_job(still_job(), tmp_path / "plain") == FINISHED
        p, q = (RawPaths.load(r / "raw" / "A_pass1") for r in (tmp_path / "plain", folder))
        reflected = lambda x: x.valid & (x.types != 0).any(-1)
        # An edge of a car comes in two variants, 1 mm apart: which one a launch keeps depends on the order of its rays
        assert q.path_power()[reflected(q)].sum() == pytest.approx(0.25 * p.path_power()[reflected(p)].sum(), rel=0.02)
        assert q.path_power()[q.valid & ~reflected(q)].sum() == pytest.approx(p.path_power()[p.valid & ~reflected(p)].sum(), rel=1e-5)
    assert json.loads((folder / "run.json").read_text())["modifiers"] == [{"name": "halving"}]
