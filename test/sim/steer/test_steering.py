"""Start, pause, resume, stop and look: a whole pipeline, on the processor if there is no card, and all that is refused."""
import json
import os
import subprocess
import sys
import threading
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
from small_scenes import plate, scene_file
from test_doctor import job, project, room, under_way  # noqa: F401 (fixtures)
from test_job import site  # noqa: F401 (a fixture)

from sionna.rt.sim import cli, processes, steer
from sionna.rt.sim.data.exportlock import holder, writing
from sionna.rt.sim.data.files import read_json
from sionna.rt.sim.data.run import Run
from sionna.rt.sim.engine.checkpoint import Checkpoint
from sionna.rt.sim.steer.pipeline import LOCK, RECORD
from sionna.rt.sim.supervise import before, computer, judge

SOURCE = Path(cli.__file__).parents[3]
HAVE = [] if os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" else [c["index"] for c in computer.cards()]
CARD, OTHER = (HAVE * 2)[:2] if HAVE else (-1, -2)          # without a card, numbers that CUDA does not know: the run then takes the processor


def wait(project, *states, within_s=120) -> dict:
    """The record of the project once it is in one of these states."""
    until = time.monotonic() + within_s
    while (record := steer.status(project)[0])["state"] not in states:
        assert time.monotonic() < until, f"{record}\n{(Path(project) / 'pipeline.log').read_text()}"
        time.sleep(0.1)
    return record


@pytest.fixture
def small_job(tmp_path, monkeypatch) -> Path:
    """A small moving job of a floor and a wall."""
    surfaces = {"floor": (plate(tmp_path, "floor", [-30, -30, 0], [60, 0, 0], [0, 60, 0]), "concrete_ground"),
                "wall": (plate(tmp_path, "wall", [-20, 8, 0], [40, 0, 0], [0, 0, 6]), "concrete_wall")}
    fields = {"name": "small", "scene": {"file": scene_file(tmp_path, surfaces)}, "stations": [{"name": "A", "position": [-8, 0, 4], "azimuth_deg": 0, "downtilt_deg": 0}],
              "world": {"kind": "tracks", "tracks": [{"ue": 0, "start": [8, 0, 1.5], "end": [8, 4, 1.5], "speed": 2.0}]}, "window": {"start_ms": 0, "stop_ms": 200},
              "pass1": {"max_depth": 2, "samples_per_src": 200_000, "diffraction": False, "seed": 7}, "lookahead_ms": 20, "preview_ms": 20, "block_ms": 50, "progress_s": 1, "checkpoint_s": 10}
    cards = [{"index": k, "uuid": str(k), "name": "none", "driver": "580.1", "total": 48e9, "free": 40e9, "busy": 0.0, "programs": []} for k in {CARD, OTHER}]
    for module in (before, computer):
        monkeypatch.setattr(module, "cards", lambda looks=1: cards)
    monkeypatch.setenv("RETRY_S", "0")
    monkeypatch.delenv("RT_SITE_ROOT", raising=False)
    (tmp_path / "job.json").write_text(json.dumps(fields))
    return tmp_path / "job.json"


@pytest.mark.slow
def test_a_job_is_started_paused_resumed_stopped_and_finished(small_job, tmp_path):
    p, run = tmp_path / "projects/small", tmp_path / "projects/small/runs/scene/small"
    began = time.monotonic()
    answer = steer.start(small_job, [CARD], tmp_path / "projects")
    assert answer["ok"] and Path(answer["project"]) == p and answer["doctor"]["may_start"] and time.monotonic() - began < 20
    assert not (again := steer.start(small_job, [CARD], tmp_path / "projects"))["ok"] and again["code"] == 3 and "under way" in again["says"]
    until = time.monotonic() + 60                                      # a pause before the run is at work finds nothing to save
    while not holder(run, "run.lock") and time.monotonic() < until:
        time.sleep(0.02)
    assert steer.pause(p)["ok"] and steer.status(p)[0]["state"] == "pausing"

    paused = wait(p, "paused")
    assert paused["can"] == ["resume"] and paused["verdict"] == "ATTENTION" and paused["cards"] == [CARD] and Checkpoint(run / "state").load()[0]["steps_done"] >= 1
    assert holder(run, "run.lock") is None and holder(p, LOCK) is None and not (run / "PAUSE").exists()

    assert steer.resume(p, [OTHER])["ok"] and read_json(p / RECORD)["cards"] == [OTHER]
    while not (at_work := holder(run, "run.lock")):
        time.sleep(0.05)
    stopped = steer.stop(p)
    assert stopped["ok"] and "checkpoint" in stopped["says"] and holder(p, LOCK) is None and holder(run, "run.lock") is None and at_work["pid"] != os.getpid()
    assert (now := steer.status(p)[0])["state"] == "stopped" and now["can"] == ["resume"] and now["headline"].startswith("stopped at") and now["verdict"] == "ATTENTION"
    assert not steer.stop(p)["ok"] and not steer.pause(p)["ok"]

    assert steer.resume(p)["ok"]
    done = wait(p, "done")
    assert done["verdict"] in ("SOUND", "ATTENTION") and done["progress"]["share"] == 1 and done["can"] == [] and len(done["summary"]) > 1 and Run.open(run).complete
    assert "finished" in done["headline"] and (p / "DOCTOR.md").exists()
    assert not steer.resume(p)["ok"] and read_json(run / "progress.json")["sessions"] >= 2


@pytest.mark.slow
def test_a_run_ends_with_its_pipeline_and_goes_on_after_a_kill(small_job, tmp_path):
    p, run = tmp_path / "projects/small", tmp_path / "projects/small/runs/scene/small"
    assert steer.start(small_job, [CARD], tmp_path / "projects")["ok"]
    while not holder(run, "run.lock"):
        time.sleep(0.05)
    processes.end_holder(p, LOCK)
    until = time.monotonic() + 20
    while holder(run, "run.lock") and time.monotonic() < until:
        time.sleep(0.05)
    assert holder(run, "run.lock") is None
    broken = steer.status(p)[0]
    assert broken["state"] == "failed" and broken["verdict"] == "FAILED" and broken["can"] == ["resume"]
    assert steer.resume(p)["ok"] and wait(p, "done")["state"] == "done"


@pytest.mark.slow
def test_a_run_that_cannot_work_is_tried_again_and_then_given_up(small_job, tmp_path):
    (tmp_path / "wall.ply").unlink()
    assert steer.start(small_job, [CARD], tmp_path / "projects", tries=2)["ok"]
    failed = wait(tmp_path / "projects/small", "failed", "done")
    log = (tmp_path / "projects/small/pipeline.log").read_text()
    assert failed["state"] == "failed" and "ended rc=1" in log and "attempt 2" in log and "attempt 3" not in log and "wall.ply" in failed["headline"] + str(failed["points"]) + str(failed["warnings"]), log


# ------------------------------------------------------------------------------------------------ what is refused
def test_nothing_is_written_when_the_doctor_objects(job, room, tmp_path, monkeypatch):  # noqa: F811
    monkeypatch.setattr(steer.actions, "_launch", lambda *_: None)
    room["cards"][0]["free"] = 3e9
    answer = steer.start(job, [0], tmp_path / "projects")
    assert not answer["ok"] and answer["code"] == 1 and "3.0 GB free" in answer["says"] and answer["doctor"]["verdict"] == "ATTENTION" and not answer["doctor"]["may_start"]
    room["free"] = 0
    assert not steer.start(job, [0], tmp_path / "projects", anyway=True)["ok"] and not (tmp_path / "projects").exists()                 # FAILED never starts
    room["free"] = 1e12
    assert steer.start(job, [0], tmp_path / "projects", anyway=True)["ok"] and read_json(tmp_path / "projects/still/pipeline.json")["site"] == "x"
    room["cards"][0].update(free=40e9, busy=0.9, programs=[{"pid": 1, "bytes": 4e9}])
    assert steer.start(job, [0], tmp_path / "others")["ok"]                                                                            # slow, but nothing breaks
    with pytest.raises(ValueError, match="once"):
        steer.start(job, [0, 0], tmp_path / "projects")


def test_the_site_is_remembered_and_the_exit_codes_are_right(job, room, tmp_path, monkeypatch, capsys):  # noqa: F811
    monkeypatch.setattr(steer.actions, "_launch", lambda *_: None)
    asked = ["start", str(job), "--projects", str(tmp_path / "projects"), "--json"]
    assert cli.main(asked) == 0 and json.loads(capsys.readouterr().out)["did"] == "start"
    p = tmp_path / "projects/still"
    monkeypatch.delenv("RT_SITE_ROOT"), monkeypatch.chdir(SOURCE)
    assert cli.main(["resume", str(p), "--json"]) == 0 and read_json(p / RECORD)["site_root"] == str(tmp_path)
    with writing(p, LOCK, tidy=False):
        assert cli.main(["resume", str(p), "--json"]) == 3 and cli.main(["resume", str(p)]) == 3
    capsys.readouterr()
    assert cli.main(["stop", str(p)]) == 1 and "nothing is running" in capsys.readouterr().err


def test_a_pause_is_called_off(tmp_path, room):  # noqa: F811
    p = under_way(tmp_path / "w")
    with writing(p / "runs/x/w", "run.lock", tidy=False):
        assert steer.pause(p)["ok"] and steer.status(p)[0]["state"] == "pausing"
        assert "called off" in steer.resume(p)["says"] and steer.status(p)[0]["state"] == "running" and steer.resume(p)["code"] == 3


def test_only_the_process_that_holds_the_lock_is_ended(tmp_path):
    """The number in the file may have gone to somebody else: without the lock nobody is ended."""
    other = subprocess.Popen([sys.executable, "-c", "import time; print(1, flush=True); time.sleep(60)"], stdout=subprocess.PIPE)
    try:
        other.stdout.readline()
        (tmp_path / "run.lock").write_text(json.dumps({"pid": other.pid, "host": None}))
        assert processes.end_holder(tmp_path, "run.lock") is None and other.poll() is None
        assert processes._end(other.pid, lambda: False) is None and other.poll() is None
        assert processes._end(other.pid, lambda: True) == other.pid and other.wait(10) is not None
        assert processes._end(other.pid, lambda: True) in (None, other.pid)                         # gone already
    finally:
        other.kill()


def test_a_run_on_another_computer_is_left_alone(tmp_path, monkeypatch):
    with writing(tmp_path, "run.lock"):
        monkeypatch.setattr(processes.socket, "gethostname", lambda: "another")
        with pytest.raises(processes.Elsewhere, match="stop it there"):
            processes.end_holder(tmp_path, "run.lock")


# ------------------------------------------------------------------------------------------------ looking
def test_the_status_of_a_folder_of_projects(project, tmp_path, room, monkeypatch, capsys):  # noqa: F811
    folder = project.parent
    (project / "STATUS").write_text("DONE SOUND (see DOCTOR.md) 2026-12-23\n")
    going = under_way(folder / "w", warnings=["a word"])
    (folder / "no project").mkdir(), under_way(folder / "broken")
    (folder / "broken/runs/x/broken/progress.json").write_text("{")
    under_way(folder / "nameless")
    (folder / "nameless/.rtviewer").write_text("{}")                   # it does not say which run is its own
    (going / RECORD).write_text(json.dumps({"cards": [0], "name": "w", "site": "x", "started": "today"}))
    with writing(going / "runs/x/w", "run.lock", tidy=False):
        assert cli.main(["status", str(folder), "--json"]) == 0
        said = {r["name"]: r for r in json.loads(capsys.readouterr().out)["projects"]}
        assert {n: r["state"] for n, r in said.items()} == {"s": "done", "w": "running", "broken": "unreadable", "nameless": "unreadable"} and len({tuple(r) for r in said.values()}) == 1
        assert said["s"]["verdict"] == "SOUND" and said["w"]["verdict"] == "ATTENTION" and said["w"]["progress"]["share"] == 0.5 and said["w"]["cards"] == [0]
        assert said["w"]["warnings"] == ["a word"] and said["w"]["can"] == ["pause", "stop"] and said["w"]["bytes"] == 10 ** 6 and said["w"]["started"] == "today"
        monkeypatch.setattr(computer, "cards", lambda looks=1: room["cards"])
        assert [r["name"] for r in steer.cards(folder)[0]["runs"]] == ["w"]
        assert cli.main(["status", str(folder)]) == 0 and cli.main(["cards", "--projects", str(folder)]) == 0
        text = capsys.readouterr().out
        assert "running    on card 0 50% done" in text and "careful: a word" in text and "40.0 of 48.0 GB free" in text
    assert steer.cards(folder)[0]["runs"] == [] and cli.main(["status", str(folder / "nothing")]) == 1


@pytest.mark.slow
def test_looking_loads_no_ray_tracer(project):  # noqa: F811
    code = f"import sys, runpy\nsys.argv = ['cli.py', 'status', {str(project)!r}, '--json']\ntry: runpy.run_path({cli.__file__!r}, run_name='__main__')\nexcept SystemExit as e: assert not e.code\nassert not {{'mitsuba', 'drjit', 'torch'}} & set(sys.modules)"
    r = subprocess.run([sys.executable, "-s", "-c", code], capture_output=True, text=True)
    assert r.returncode == 0 and json.loads(r.stdout)["projects"][0]["state"] == "done", r.stderr


# ------------------------------------------------------------------------------------------------ two at a time, and at the last moment
PIPELINE = """import sys, time
sys.path.insert(0, sys.argv[1])
import types
for name, folder in (("sionna", ""), ("sionna.rt", "/rt")):
    m = types.ModuleType(name); m.__path__ = [sys.argv[1] + "/sionna" + folder]; sys.modules[name] = m
from pathlib import Path
from sionna.rt.sim.data.exportlock import writing
from sionna.rt.sim.data.files import read_json
project = Path(sys.argv[2])
time.sleep(float(sys.argv[3]))
with writing(project, "pipeline.lock", tidy=False):
    (project / "seen.json").write_text((project / "pipeline.json").read_text())
    print("holds", flush=True)
    time.sleep(float(sys.argv[4]))
    (project / "STATUS").write_text(sys.argv[5])
"""


@pytest.fixture
def pipeline(tmp_path, monkeypatch):
    """Stands for the process of a pipeline: takes its lock after a while, and holds it."""
    file, how = tmp_path / "pipeline.py", {"before": 0.5, "holds": 30, "last": "RUNNING"}
    file.write_text(PIPELINE)
    words = lambda project: [sys.executable, "-s", str(file), str(SOURCE), str(project), str(how["before"]), str(how["holds"]), how["last"]]
    monkeypatch.setattr(steer.actions, "command", lambda what, project: words(project))
    return SimpleNamespace(how=how, words=words)


def test_two_starts_at_once_do_not_mix(job, room, tmp_path, pipeline):  # noqa: F811
    """The second one must not exchange what the pipeline of the first has not read yet."""
    room["cards"].append({**room["cards"][0], "index": 1})
    pipeline.how["before"], p, answers = 1.5, tmp_path / "projects/still", {}
    begin = lambda card: answers.update({card: steer.start(job, [card], tmp_path / "projects")})
    first = threading.Thread(target=begin, args=(0,))
    first.start()
    while not (p / "STATUS").exists() or holder(p, LOCK):                              # the first has prepared the project, and its pipeline has not begun
        time.sleep(0.01)
    try:
        begin(1)
        first.join()
        assert answers[0]["ok"] and answers[1]["code"] == 3 and "being started" in answers[1]["says"], answers
        assert read_json(p / "seen.json")["cards"] == read_json(p / RECORD)["cards"] == [0]
    finally:
        processes.end_holder(p, LOCK)


def test_a_pipeline_that_does_not_begin_in_time_is_ended(job, room, tmp_path, pipeline, monkeypatch):  # noqa: F811
    monkeypatch.setattr(steer.actions, "PATIENCE_S", 0.3)
    pipeline.how["before"] = 2
    answer = steer.start(job, [0], tmp_path / "projects")
    p = tmp_path / "projects/still"
    assert answer["code"] == 1 and "was ended" in answer["says"] and (p / "STATUS").read_text().startswith("FAILED")
    time.sleep(2.5)
    assert holder(p, LOCK) is None and not (p / "seen.json").exists()


def test_a_stop_at_the_very_end_leaves_the_verdict(project, pipeline, monkeypatch):  # noqa: F811
    """The pipeline finishes after stop() has looked and before it is ended."""
    (project / "STATUS").write_text("JUDGING today\n")
    pipeline.how.update(before=0, holds=0, last="DONE SOUND (see DOCTOR.md) today")
    (project / RECORD).write_text("{}")
    words, usual = pipeline.words(project), steer.actions.end_holder

    def ended_by_itself(folder, lock):
        subprocess.run(words, check=True)
        return usual(folder, lock)
    monkeypatch.setattr(steer.actions, "end_holder", ended_by_itself)
    state = steer.actions.state_of(project)
    monkeypatch.setattr(steer.actions, "state_of", lambda folder, first=[replace(state, pipeline={"pid": 1, "host": None})], usual=steer.actions.state_of: first.pop() if first else usual(folder))
    assert "just finished" in steer.stop(project)["says"] and (project / "STATUS").read_text().startswith("DONE SOUND")
    steer.actions._record_stop(project, state, state.run)                              # nor later
    assert (project / "STATUS").read_text().startswith("DONE SOUND")


def test_a_run_with_users_inside_is_told_of_where_no_site_is(tmp_path, room, monkeypatch):  # noqa: F811
    """`sim status` and `sim doctor` are asked from anywhere, and one such run must not hide the others."""
    monkeypatch.delenv("RT_SITE_ROOT", raising=False), monkeypatch.chdir(tmp_path)
    going, other = under_way(tmp_path / "all/w"), under_way(tmp_path / "all/v")
    run = going / "runs/x/w"
    fields = json.loads((run / "job.json").read_text())
    (run / "job.json").write_text(json.dumps({**fields, "buildings": {}, "world": {"kind": "generated", "id": "somewhere"}}))
    (run / "world").mkdir()
    (run / "world/agents.json").write_text(json.dumps({"agents": [{"building": "hall"}, {}], "ues": [{"id": 0, "agent_id": 0}, {"id": 1, "agent_id": 1}]}))
    with writing(run, "run.lock", tidy=False), writing(other / "runs/x/v", "run.lock", tidy=False):
        assert {r["name"]: r["state"] for r in steer.status(tmp_path / "all")} == {"v": "running", "w": "running"}
        assert "expected" in str(judge(going).to_dict()["points"])
