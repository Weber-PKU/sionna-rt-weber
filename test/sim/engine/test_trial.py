"""The trial server: one instant of a job, answered in the format of a still run, one request per line."""
import io
import json
import time

import numpy as np
import pytest
from test_runs import PASS1, STATIONS, channel, moving, moving_job, still_job  # noqa: F401 (moving is a fixture)

from sionna.rt.sim.data.rawpaths import RawPaths
from sionna.rt.sim.data.trackrun import TrackRun
from sionna.rt.sim.engine.trial import Trials, serve


pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def trials(tmp_path_factory):
    return Trials(tmp_path_factory.mktemp("trials"))


def ask(trials, job, **more) -> dict:
    return trials.answer({"id": 7, "job": job.fields, "t_ms": 0, "rays": 1_000_000, "links": [["A", 0], ["B", 1]], **more})


def of_link(run, station, ue):
    """The channel of a link in a run of the still format."""
    links = [l for l in json.loads((run / "links.json").read_text()) if l["station"] == station]
    raw, row = RawPaths.load(run / "raw" / f"{station}_pass1"), [l["ue"] for l in links].index(ue)
    found = raw.valid[row]
    return channel({"a": np.moveaxis(raw.a[row][:, :, found], 2, 0), "tau": raw.tau[row, found]})


def test_an_instant_of_a_moving_job_is_what_the_run_holds(trials, moving):  # noqa: F811
    run = TrackRun(moving)
    answer = ask(trials, moving_job(), t_ms=50, rays=20_000_000)                      # as many as all launches of the run
    assert answer["ok"] and answer["id"] == 7 and answer["warnings"] == [] and 0 <= answer["missing_share"] < 0.2
    folder = moving.__class__(answer["run"])
    links = json.loads((folder / "links.json").read_text())
    assert {(l["station"], l["ue"]) for l in links} == {("A", 0), ("B", 1)} and np.load(folder / "H.npy").shape[0] == 2
    for station, ue in (("A", 0), ("B", 1)):
        h = channel(run.paths_at(next(l["id"] for l in run.links if (l["station"], l["ue"]) == (station, ue)), 50))
        assert np.sum(np.abs(h - of_link(folder, station, ue)) ** 2) < 3e-3 * np.sum(np.abs(h) ** 2)
    doppler = RawPaths.load(folder / "raw" / "A_pass1")
    assert np.abs(doppler.doppler[doppler.valid]).max() == pytest.approx(5.0 * 3.5e9 / 299792458.0, rel=0.05)   # 5 m/s


def test_a_still_job_and_the_scene_that_stays_loaded(trials):
    first, second = ask(trials, still_job()), ask(trials, still_job(name="other"), links=[["B", 0]])
    assert first["ok"] and second["ok"] and first["run"] != second["run"]
    stage = trials._stage
    assert ask(trials, still_job(), rays=1000)["ok"] and trials._stage is stage
    assert ask(trials, still_job(points=[[5.0, 0.0, 1.5]]), links=[["A", 0]])["ok"] and trials._stage is not stage


@pytest.mark.parametrize("change, words", [
    ({"rays": 3e8}, "rays must be"), ({"rays": None}, "rays must be"), ({"links": []}, "at least one"),
    ({"links": [["A", 5]]}, "no user 5"), ({"links": [["Z", 0]]}, "station Z"), ({"job": 3}, "needs a job"),
    ({"job": {"name": "x", "scene": {"file": "no such"}, "points": [[0, 0, 1]], "stations": STATIONS, "pass1": PASS1}}, "no such")])
def test_a_bad_request_is_told_and_the_next_one_works(trials, change, words):
    answer = trials.answer({"id": 1, "job": still_job().fields, "t_ms": 0, "rays": 1000, "links": [["A", 0]], **change})
    assert not answer["ok"] and words in answer["error"]
    assert ask(trials, still_job(), rays=1000)["ok"]


def test_the_server_answers_line_by_line_and_ends_when_idle(capsys):
    lines = ["not json\n", json.dumps({"id": 3, "job": still_job().fields, "rays": 1000, "links": [["A", 1]]}) + "\n"]

    def source():
        yield from lines
        time.sleep(60)                                                                 # open, but nobody asks any more
    sink, start = io.StringIO(), time.time()
    serve(source(), sink, idle_s=8)
    answers = [json.loads(x) for x in sink.getvalue().splitlines()]
    assert [a.get("ok") for a in answers] == [False, None, None, True] and answers[-1]["id"] == 3 and time.time() - start < 40
    assert answers[1:3] == [{"id": 3, "stage": "loading the scene"}, {"id": 3, "stage": "compiling for the first time, then tracing from station A (1 of 1)"}]


def test_a_trial_says_what_it_does(trials):
    """The scene is loaded once, and programs are compiled once for each kind of trace."""
    said = []
    trials.answer({"id": 1, "job": still_job(name="said", points=[[7.0, 0.0, 1.5]]).fields, "rays": 1000, "links": [["A", 0], ["B", 0]]}, said.append)
    trials.answer({"id": 2, "job": still_job(name="again", points=[[7.0, 0.0, 1.5]]).fields, "rays": 1000, "links": [["B", 0]]}, said.append)
    assert said[0] == "loading the scene" and [s.removeprefix("compiling for the first time, then ") for s in said[1:]] == [
        "tracing from station A (1 of 2)", "tracing from station B (2 of 2)", "tracing from station B (1 of 1)"] and "compiling" not in " ".join(said[2:])
    job = still_job(name="without", points=[[7.0, 0.0, 1.5]]).fields
    trials.answer({"id": 3, "job": {**job, "pass1": {**job["pass1"], "diffraction": not job["pass1"].get("diffraction", True)}}, "rays": 1000, "links": [["B", 0]]}, said.append)
    assert said[-1] == "compiling for the first time, then tracing from station B (1 of 1)"