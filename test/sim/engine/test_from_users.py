"""Launches from the users' end: turned round, the chains are those of the station's launches, and they bring what these miss."""
import json
from pathlib import Path

import numpy as np
import pytest
from small_scenes import plate, scene_file, walls
from test_runs import PASS1, moving_job, still_job

from sionna.rt.sim.data.jobspec import Job
from sionna.rt.sim.data.trackrun import TrackRun
from sionna.rt.sim.engine.chains import launched_chains
from sionna.rt.sim.engine.from_users import Turns, chains_per_station, turned_round
from sionna.rt.sim.engine.moving import MovingRun
from sionna.rt.sim.engine.run import FINISHED, run_job
from sionna.rt.sim.engine.stage import Stage, Users
from sionna.rt.sim.engine.stopwatch import Stopwatch
from sionna.rt.sim.engine.trial import Trials


def test_a_chain_turned_round_twice_is_the_same():
    types = np.array([[1, 8, 1, 0], [0, 0, 0, 0], [1, 1, 1, 8]], np.uint8)
    chains = {"ue": np.arange(3), "types": types, "objects": np.where(types, np.arange(12).reshape(3, 4), -1), "prims": np.where(types, np.arange(12).reshape(3, 4) + 50, -1)}
    once = turned_round(chains)
    assert once["types"].tolist() == [[1, 8, 1, 0], [0, 0, 0, 0], [8, 1, 1, 1]] and once["objects"].tolist() == [[2, 1, 0, -1], [-1] * 4, [11, 10, 9, 8]]
    twice = turned_round(once)
    assert all(np.array_equal(twice[k], chains[k]) and twice[k].dtype == chains[k].dtype for k in chains)


def test_whose_turn_it_is():
    turns = Turns(3, 0.03, period=10)
    assert turns.next([4, 7], 0) == [4, 7]
    turns.launched(4, 0, 0.5), turns.launched(7, 0, 0.01)
    assert turns.next([4, 7, 9], 1) == [4, 9]                                          # 7 found little; 9 has just come
    turns.launched(4, 1, 0.5), turns.launched(4, 2, 0.5)
    assert turns.next([4], 3) == [] and turns.next([4, 7], 10) == [4, 7]                # as many as allowed; then everybody anew
    again = Turns(3, 0.03, 10, json.loads(json.dumps(turns.of)))                       # as a checkpoint keeps it
    turns.launched(4, 10, 0.5), again.launched(4, 10, 0.5)
    assert again.of == turns.of and again.next([4, 7], 11) == [4, 7] and Turns(0, 0.03).next([1], 0) == [] and Turns(1, 0.03).next([1], 99) == [1]


@pytest.fixture(scope="module")
def run() -> MovingRun:
    walks = [{"ue": 0, "start": [10.0, -3.0, 1.5], "end": [12.0, -3.0, 1.5], "speed": 5.0}, {"ue": 1, "start": [0.0, 3.0, 1.5], "end": [-3.0, 3.0, 1.5], "speed": 10.0}]
    job = moving_job(world={"kind": "tracks", "tracks": walks})
    return MovingRun(job, Stage.of_job(job), None, Stopwatch(), print)


@pytest.mark.slow
def test_a_chain_from_the_user_is_the_one_a_station_finds(run):
    """The same names and the same field, for reflections and diffractions alike: reciprocity of the paths."""
    stage, trace, users = run.stage, run.tracked[0], run.stage.users(0)
    key = lambda f: {tuple(np.concatenate([[f["ue"][k]], f["types"][k], f["objects"][k], f["prims"][k], [f["le"][k]]]).tolist()): f["power"][k] for k in range(len(f["ue"]))}
    both, known, kinds = 0, 0, set()
    for i, station in enumerate(stage.stations):
        there = {}
        for seed in range(12):
            there.update(key(launched_chains(stage, run.launchers[1], trace, station, users, 100 + seed)[0]))
        for row in range(len(users)):
            mine = key(chains_per_station(stage, run.launchers["users"], trace, users.part(slice(row, row + 1)), 5)[i])
            same = mine.keys() & there.keys()
            assert all(mine[k] == pytest.approx(there[k], rel=1e-2, abs=1e-6 * max(there.values())) for k in same)
            kinds |= {tuple(sorted(x for x in k[1:4] if x)) for k in same}
            power = sum(mine.values())
            both, known = both + sum(mine[k] for k in same) / power, known + 1
    assert {(), (1,), (8,), (1, 8)} <= kinds
    assert both / known > 0.97                                                             # what is not among them, twelve launches have missed


@pytest.mark.slow
def test_a_user_on_a_surface_brings_no_false_path(run):
    """At (0, 5, 1.5) lies the roof of a car. Rays that start there may go into the car, and what they find is no path from a station."""
    stage, trace = run.stage, run.tracked[0]
    there = Users(np.array([1]), np.array([[0.0, 5.0, 1.5]]), np.zeros((1, 3)))
    found = [f for i in range(3) for f in chains_per_station(stage, run.launchers["users"], trace, there, i)]
    assert not any((f["power"][(f["types"] != 0).any(1)] > 0).any() for f in found)


@pytest.fixture(scope="module")
def screen(tmp_path_factory) -> dict:
    """A thin box between the station and a user close behind it. The edges at its back are lit from the station over one of its narrow
    sides only, at a grazing angle, and lie open to the user."""
    folder = tmp_path_factory.mktemp("screen")
    surfaces = {"floor": (plate(folder, "floor", [-90, -90, 0], [180, 0, 0], [0, 180, 0]), "concrete_ground"),
                "screen": (walls(folder, "screen", [(60, -0.4), (60.05, -0.4), (60.05, 0.4), (60, 0.4), (60, -0.4)], 2.0), "concrete_wall")}
    return {"scene": {"file": scene_file(folder, surfaces)}, "stations": [{"name": "A", "position": [-60, -3, 2.6], "azimuth_deg": 0.0, "downtilt_deg": 0.0}],
            "pass1": {**PASS1, "samples_per_src": 300_000}}


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["still", "moving", "instant"])
def test_edges_that_only_the_user_sees_well_are_found(screen, tmp_path, kind):
    world = {"world": {"kind": "tracks", "tracks": [{"ue": 0, "start": [60.8, 0, 1.4], "end": [61.8, 0, 1.4], "speed": 1.0}]}, "window": {"start_ms": 0, "stop_ms": 40},
             "discovery_ms": 10, "lookahead_ms": 20, "preview_ms": 20, "block_ms": 20}
    count = {}
    for most in (0, 2):
        job, out = Job({**screen, "name": "screen", "user_launches": most, **({"points": [[60.8, 0, 1.4]]} if kind == "still" else world)}), tmp_path / str(most)
        if kind == "instant":
            answer = Trials(out).answer({"job": job.fields, "t_ms": 0, "rays": 300_000, "links": [["A", 0]]})
            assert answer["ok"], answer
            out = Path(answer["run"])
        else:
            assert run_job(job, out) == FINISHED
        if kind == "moving":
            run = TrackRun(out)
            count[most] = sum(len(run.paths_at(0, t, passes=(1,))["tau"]) for t in (0, 20, 40)) / 3
            assert (json.loads((out / "run.json").read_text())["user_launches"] > 0) == bool(most)
            lines = [json.loads(x) for x in (out / "monitor.jsonl").read_text().splitlines()]
            assert any(x.get("check") == "from_users" for x in lines) == bool(most) and all(x["missed_share_max"] < 1e-3 for x in lines if x.get("check") == "launch_vs_solved")
        else:
            count[most] = json.loads((out / "metrics.json").read_text())[0]["n_paths"]
    assert count[2] >= count[0] + 2, count


@pytest.mark.slow
def test_one_launch_of_a_user_serves_all_its_stations(tmp_path, monkeypatch):
    from sionna.rt.sim.engine import still
    asked, usual = [], still.chains_from
    monkeypatch.setattr(still, "chains_from", lambda *a: asked.append(len(a[3])) or usual(*a))
    assert run_job(still_job(launch_new_share=0.0), tmp_path / "run") == FINISHED
    notes = json.loads((tmp_path / "run/meta.json").read_text())["per_station"]
    assert asked == [2] * len(asked) and 2 <= len(asked) <= 4 and all(n["pass1_user_launches"] >= 2 for n in notes.values())
