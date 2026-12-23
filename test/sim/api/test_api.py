"""The short way in, without a graphics card: what runs is replaced by a stand-in."""
import json

import pytest

import sionna.rt.sim as sim
from sionna.rt.sim import Job, JobError, Simulation
from sionna.rt.sim.engine import run as engine_run

STATION = {"name": "A", "position": [-33, 11, 32], "azimuth_deg": 0, "downtilt_deg": 20}


def job(**more):
    return Job.new_still("first", scene={"file": "simple_street_canyon"}, users=[[10, 3, 1.5], [-10, 0, 1.5]], stations=[STATION], **more)


def test_every_name_of_the_front_door_exists():
    for name in sim.__all__:
        assert getattr(sim, name) is not None
    assert set(sim.__all__) <= set(dir(sim))
    with pytest.raises(AttributeError):
        sim.nothing


def test_a_job_comes_as_object_fields_or_file(tmp_path):
    path = job().save(tmp_path / "first.json")
    for given in (job(), job().fields, path, str(path)):
        s = Simulation(given)
        assert s.job["name"] == "first" and s.estimate()["seconds"] > 0 and isinstance(s.risks(), list)


def test_a_job_with_mistakes_is_refused_before_anything_starts():
    with pytest.raises(JobError, match="downtilt"):
        Simulation(Job.new_still("bad", scene={"file": "simple_street_canyon"}, users=[[0, 0, 1.5]],
                                 stations=[{"name": "A", "position": [0, 0, 10], "azimuth_deg": 0}]))


def test_a_paused_run_says_so_and_a_finished_one_is_opened(tmp_path, monkeypatch):
    monkeypatch.setattr(engine_run, "run_job", lambda j, folder, cards: engine_run.PAUSED)
    with pytest.raises(sim.Paused, match="go on"):
        Simulation(job()).run(tmp_path)
    monkeypatch.setattr(engine_run, "run_job", lambda j, folder, cards: engine_run.FINISHED)
    opened = []
    monkeypatch.setattr(sim.Run, "open", staticmethod(lambda folder: opened.append(folder) or "the run"))
    assert Simulation(job()).run(tmp_path) == "the run" and opened == [tmp_path]


def test_an_instant_asks_for_all_links_and_reports_what_goes_wrong(monkeypatch):
    s, asked = Simulation(job()), []

    class Trials:
        def answer(self, request):
            asked.append(request)
            return {"ok": False, "error": "no card"}
    s._trials = Trials()
    with pytest.raises(RuntimeError, match="no card"):
        s.instant(rays=1000)
    assert asked[0]["links"] == [["A", 0], ["A", 1]] and asked[0]["rays"] == 1000
    json.dumps(asked[0])                                           # as the trial server would get it


def test_an_instant_of_a_moving_scene_asks_for_the_users_that_are_there(monkeypatch):
    walks = [{"ue": u, "start": [-20, 6, 1.5], "end": [20, 6, 1.5], "speed": 1.4} for u in (0, 3)]
    moving = Job.new_moving("walk", world={"kind": "tracks", "tracks": walks}, start_ms=0, stop_ms=300, scene={"file": "simple_street_canyon"}, stations=[STATION])
    asked = []
    for given, users in ((moving, [0, 3]), (Job({**moving.fields, "ues": [3]}), [3])):
        s = Simulation(given)
        s._trials = type("Trials", (), {"answer": lambda self, request: asked.append(request) or {"ok": False, "error": "no card"}})()
        with pytest.raises(RuntimeError, match="no card"):
            s.instant(100)
        assert asked[-1]["links"] == [["A", u] for u in users] and asked[-1]["t_ms"] == 100
