"""The command line, started as a file in a process where Mitsuba cannot be imported."""
import json
import os
import subprocess
import sys

import numpy as np
import pytest
from small_runs import moving_run, still_run
from test_after_a_run import finished_still
from test_job import MOVING, STILL, site  # noqa: F401 (site: the fixture)

import sionna.rt.sim
from sionna.rt.sim import cli

CLI = os.path.join(os.path.dirname(sionna.rt.sim.__file__), "cli.py")
WITHOUT = "import sys, runpy; sys.modules.update(mitsuba=None, drjit=None); sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"


def sim(*args, text=None, code=0):
    """The output of a command, as a file and without Mitsuba."""
    r = subprocess.run([sys.executable, "-s", "-c", WITHOUT, CLI, *map(str, args)], input=text, capture_output=True, text=True, encoding="utf-8")
    assert r.returncode == code, (r.returncode, r.stdout, r.stderr)
    return r.stdout + r.stderr


@pytest.mark.slow
def test_jobs(site):  # noqa: F811
    said = sim("new", "still", "one", "--users", "channels/x/links_v1.json", "--set", "pass1.max_depth=4", "--set", "note=a try")
    job = json.loads((site / "jobs/static/one.json").read_text())
    assert job["pass1"]["max_depth"] == 4 and job["note"] == "a try" and "careful: Bounces along a path, at most: 4." in said and "[pass1.max_depth]" in said and "3 users, 2 stations" in said
    assert "one.json: OK" in sim("check", site / "jobs/static/one.json")
    (site / "bad.json").write_text(json.dumps({**job, "part": [5, 2], "name": "two"}))
    assert "every n-th user from the k-th on" in sim("check", site / "bad.json", site / "jobs/static/one.json", code=1)
    assert "exists; choose another name" in sim("save", "-", text=json.dumps(job), code=1) and "wrote" in sim("save", "-", "--overwrite", text=json.dumps(job))
    assert "one.json: OK" in sim("check", site / "jobs/static/one.json", "--same-as", site / "jobs/static/one.json")
    (site / "other.json").write_text(json.dumps({**job, "part": [0, 2]}))
    assert "not the job of" in sim("check", site / "other.json", "--same-as", site / "jobs/static/one.json", code=1)
    assert "two.json" in sim("save", "-", text=json.dumps({**job, "name": "two"}))


@pytest.mark.slow
def test_options_and_describe(site):  # noqa: F811
    users = json.loads((site / "channels/x/links_v1.json").read_text())
    for name, rows in (("links_v10", users["probes"]), ("a_corner", users["probes"][:2]), ("links_v11", [{"bs": "A", "point": 0, "id": 0, "position": [0, 0, 1]}])):     # the last: not of this version
        (site / f"channels/x/{name}.json").write_text(json.dumps({**users, "probes": rows}))
    o = json.loads(sim("options"))
    assert o["interface"] == 10 and [s["name"] for s in o["station_list"]] == ["A", "B"] and o["station_list"][0]["panel"]["num_cols"] == 8
    assert [(f["file"], f["users"]) for f in o["users_files"]] == [("channels/x/links_v10.json", 3), ("channels/x/links_v1.json", 3), ("channels/x/a_corner.json", 1)]
    assert o["users_files"][0]["stations"] == ["A", "B"] and {f["path"] for f in o["fields"]} > {"solve_ms", "points"}
    assert "foliage" not in o["tracked"] and "foliage" not in o["static"]
    (site / "modeling/x/v1/rt/crowns.json").write_text('{"trees": []}')                 # a scene that comes with crowns is offered in leaf
    o = json.loads(sim("options"))
    assert o["tracked"]["foliage"] == o["static"]["foliage"] == {"model": "crowns", "season": "leaf"}
    (site / "modeling/x/v1/rt/crowns.json").unlink()
    d = json.loads(sim("describe", "-", text=json.dumps({**STILL, "probes": "channels/x/links_v1.json", "part": [0, 2]})))
    assert d["problems"] == [] and d["links"] == 4 and len(d["users"]) == 2 and d["scene_folder"] == str(site / "modeling/x/v1/rt/simple") and d["estimate"]["seconds"] > 0
    d = json.loads(sim("describe", "-", text=json.dumps({**STILL, "stations": ["Q"], "probes": "channels/x/links_v1.json"})))
    assert d["problems"] and d["stations"] is d["links"] is d["users"] is d["estimate"] is None
    d = json.loads(sim("describe", "-", "--fit", text=json.dumps({**MOVING, "discovery_ms": 15})))
    assert d["job"]["block_ms"] == 510 and d["users"] is None and d["links"] is None                 # the world is not there


def test_a_job_on_a_scene_of_sionna(tmp_path):
    station = '[{"name": "S", "position": [0, 0, 20], "azimuth_deg": 0, "downtilt_deg": 10}]'
    said = sim("new", "still", "first", "--scene", "simple_street_canyon", "--points", "[[10, 0, 1.5]]", "--set", f"stations={station}", "--out", tmp_path / "first.json")
    assert "wrote" in said and "OK" in sim("check", tmp_path / "first.json")


def test_fields_are_explained():
    said = sim("fields", "solve_ms")
    assert "default 1" in said and "recommended 0.125 to 1" in said and "guard.batch" in sim("fields", "guard", "--all") and "--all" in sim("fields", "guard", code=1)


@pytest.mark.slow
def test_runs_and_projects(tmp_path):
    folder = finished_still(tmp_path / "s")
    assert "s: pass" in sim("check", folder)
    (tmp_path / "job.json").write_text('{"name": "s", "site": "x"}')
    assert "packed" in sim("pack", tmp_path / "p" / "s", tmp_path / "job.json", "--run", folder) and "s: OK" in sim("check", tmp_path / "p" / "s")
    assert "6 links" in sim("compare", folder, tmp_path / "p" / "s")                                # a project stands for its run
    (tmp_path / "ask.json").write_text('{"links": [0], "device": "numpy"}')
    assert "done" in sim("export", tmp_path / "p" / "s", tmp_path / "ask.json", tmp_path / "x")
    assert "neither a job file" in sim("check", tmp_path / "nothing", code=1)


@pytest.mark.slow
def test_an_export_and_its_exit_codes(tmp_path):
    moving_run(tmp_path / "m")
    (tmp_path / "ask.json").write_text('{"links": [0], "t1_ms": 104, "device": "numpy"}')
    assert "test.json" in sim("export", tmp_path / "m", tmp_path / "ask.json", tmp_path / "t", "--test") and "done" in sim("export", tmp_path / "m", tmp_path / "ask.json", tmp_path / "x")
    assert np.load(tmp_path / "x/H_link0.npy").shape == (5, 5, 2, 16)
    from sionna.rt.sim.data import exportlock
    lock = exportlock.acquire(tmp_path / "x")
    assert "another process" in sim("export", tmp_path / "m", tmp_path / "ask.json", tmp_path / "x", code=3)
    lock.close()
    (tmp_path / "ask.json").write_text('{"links": [77]}')
    assert "no link 77" in sim("export", tmp_path / "m", tmp_path / "ask.json", tmp_path / "y", code=1)


@pytest.mark.slow
def test_compare(tmp_path):
    for name, seed in (("a", 0), ("b", 0), ("c", 1)):
        still_run(tmp_path / name, seed)
    assert "6 links" in sim("compare", tmp_path / "a", tmp_path / "b")
    assert "OK" in sim("compare", tmp_path / "a", tmp_path / "b", "--repeat", tmp_path / "b") and "problem" in sim("compare", tmp_path / "a", tmp_path / "c", "--repeat", tmp_path / "b", code=1)


def test_as_a_module(capsys):
    assert cli.main(["fields", "blockage"]) == 0 and "knife_edge" in capsys.readouterr().out
    with pytest.raises(SystemExit) as e:
        cli.main(["--help"])
    assert e.value.code == 0 and "compare" in capsys.readouterr().out


def test_the_cost_of_a_job_is_said_in_fitting_units():
    from sionna.rt.sim.cli import _cost
    say = lambda seconds, users=8, stations=4: _cost({"seconds": seconds, "users": users, "stations": stations, "on": "one card", "bytes": 1.5e8})
    assert say(16, 2, 1) == "2 users, 1 station: about 16 s on one card, 0.15 GB" and "about 3 h 5 min" in say(11100) and "about 20 min" in say(1210)
