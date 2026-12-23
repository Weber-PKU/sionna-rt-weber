"""The doctor's word for jobs, runs and projects in every state, sound and broken. It never changes what it looks at."""
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

import pytest
from test_after_a_run import finished_moving
from test_after_a_run import finished_still as bare_still
from test_job import MOVING, STILL, site  # noqa: F401 (site: the fixture)

from sionna.rt.sim import cli
from sionna.rt.sim.data.check import check_run
from sionna.rt.sim.data.exportlock import writing
from sionna.rt.sim.data.files import read_json
from sionna.rt.sim.data.project import pack_project
from sionna.rt.sim.supervise import before, computer, during, judge

SOURCE = Path(cli.__file__).parents[3]
MINUTE = 60


def content(folder: Path) -> dict:
    return {f.relative_to(folder).as_posix(): f.read_bytes() for f in sorted(folder.rglob("*")) if f.is_file() and f.name not in ("run.lock", "pipeline.lock")}


def word(path, *points, **how) -> str:
    """The verdict on `path`. points: (what, words that are said about it or advised). Nothing under it may have changed."""
    seen = content(path) if path.is_dir() else None
    report = judge(path, **how)
    assert seen is None or content(path) == seen
    assert report.text().startswith(report.verdict) and json.dumps(report.to_dict())
    for what, *words in points:
        said = " | ".join(f"{p.says} -> {p.do}" for p in report.points if p.what == what)
        assert all(w in said for w in words), f"{what}: {said}\n{report.text()}"
    assert all(p.do for p in report.objections())
    return report.verdict


# ------------------------------------------------------------------------------------------------ finished
def finished_still(folder: Path) -> Path:
    """A finished still run, with the figures of its links that a real one has."""
    run = bare_still(folder)
    (run / "metrics.json").write_text(json.dumps([{**m, "ue": l["ue"], "path_gain_db": -80.0 - m["id"], "has_los": float(m["id"] == 0)}
                                                  for m, l in zip(read_json(run / "metrics.json"), read_json(run / "links.json"))]))
    return run


@pytest.fixture
def project(tmp_path):
    """A small finished project, checked and packed."""
    run = finished_still(tmp_path / "s")
    check_run(run)
    pack_project(tmp_path / "p" / "s", run=run)
    return tmp_path / "p" / "s"


def test_a_sound_project(project, capsys):
    assert word(project, ("files", "complete"), ("check", "passed"), ("reading", "it opens"), ("links", "6")) == "SOUND"
    report = judge(project)
    assert [(l["id"], l["station"], l["user"]) for l in report.links][:3] == [(0, "A", 0), (1, "B", 0), (10, "A", 1)] and report.links[0]["gain_db"] < 0
    assert cli.main(["doctor", str(project), "--json"]) == 0
    said = json.loads(capsys.readouterr().out)
    assert said["verdict"] == "SOUND" and said["what"] == "project s" and set(said["points"][0]) == {"what", "state", "says", "do"} and said["next"] and len(said["links"]) == 6


@pytest.mark.slow
def test_a_sound_moving_run_tells_what_every_link_got(tmp_path):
    run = finished_moving(tmp_path / "m")
    check_run(run, gpu=False)
    assert word(run, ("late", "of the looks"), ("links", "4")) == "SOUND"
    l = judge(run).links[0]
    assert 0 < l["has_paths"] <= 1 and l["gain_db_low"] <= l["gain_db"] <= l["gain_db_high"]


def test_a_missing_file_and_a_wrong_checksum(project):
    (project / "runs/x/s/raw/A_pass1.npz").rename(project.parent / "away.npz")
    assert word(project, ("files", "missing runs/x/s/raw/A_pass1.npz", "Fetch the project again")) == "FAILED"
    (project.parent / "away.npz").rename(project / "runs/x/s/raw/A_pass1.npz")
    f = project / "runs/x/s/H.npy"
    f.write_bytes(f.read_bytes()[:-1] + b"?")
    assert word(project, ("files", "changed since packing: runs/x/s/H.npy")) == "FAILED" and cli.main(["doctor", str(project)]) == 1


def test_a_run_that_was_never_checked_or_did_not_pass(tmp_path):
    run = finished_still(tmp_path / "s")
    assert word(run, ("check", "never checked", f"sim check {run}")) == "ATTENTION" and cli.main(["doctor", str(run)]) == 2
    (run / "metrics.json").write_text(json.dumps([{**m, "n_paths": 99} for m in read_json(run / "metrics.json")]))
    check_run(run)
    assert word(run, ("check", "figures failed", "Do not use the results")) == "FAILED"


def test_links_that_do_not_fit_the_picture(tmp_path):
    run = finished_still(tmp_path / "s")
    check_run(run)
    figures, links = read_json(run / "metrics.json"), read_json(run / "links.json")
    (run / "metrics.json").write_text(json.dumps([{**m, "has_los": 1.0, "n_paths": m["n_paths"] * (m["ue"] != 1)} for m in figures]))
    assert word(run, ("links", "2 of 6 links have no path", "10 (A, user 1), 11 (B, user 1)", "inside a building")) == "ATTENTION"
    (run / "metrics.json").write_text(json.dumps([{**m, "has_los": 0.0} for m in figures]))
    (run / "links.json").write_text(json.dumps([{**l, "los": l["id"] == 1} for l in links]))
    assert word(run, ("links", "no direct path", "1 (B, user 0)")) == "ATTENTION"


def test_a_record_that_is_no_json_any_more(project):
    f = project / "runs/x/s/metrics.json"
    f.write_text(f.read_text()[:-20])
    assert word(project, ("files", "changed since packing"), ("reading", "cannot be read: JSONDecodeError")) == "FAILED"


def test_an_unfinished_export_is_no_fault_of_the_run(project):
    (project / "exports/half").mkdir()
    assert word(project, ("export", "exports/half", "not touched"), ("files", "complete")) == "ATTENTION"


# ------------------------------------------------------------------------------------------------ under way and stopped
def under_way(folder: Path, job: dict = MOVING, **progress) -> Path:
    """A project whose run has got half way, as the engine and the pipeline leave it on the disk."""
    run = folder / "runs/x" / folder.name
    finished_moving(run)
    shutil.rmtree(run / "world")
    (run / "run.json").write_text(json.dumps({**read_json(run / "run.json"), "complete": False}))
    (run / "job.json").write_text(json.dumps({**job, "name": folder.name, "site": "x"}))
    now = {"state": "running", "stage": "solve", "done": 500, "total": 1000, "unit": "ms", "elapsed_s": 300, "left_s": 300, "bytes": 10 ** 6, "warnings": [],
           "updated": datetime.now().astimezone().isoformat(timespec="seconds"), "sessions": 1}
    (run / "progress.json").write_text(json.dumps({**now, **progress}))
    (folder / "STATUS").write_text("RUNNING 2026-12-23 01:05:59 CST\n")
    return folder


@pytest.fixture
def room(monkeypatch):
    """A computer with one idle card and much room on the disk; its parts can be changed."""
    card = {"index": 0, "uuid": "a", "name": "RTX", "driver": "580.1", "total": 48e9, "free": 40e9, "busy": 0.0, "programs": []}
    have = {"cards": [card], "free": 1e12, "lacking": []}
    for module in (before, during):
        monkeypatch.setattr(module, "cards", lambda looks=1: have["cards"])
        monkeypatch.setattr(module, "free_bytes", lambda folder: have["free"])
    monkeypatch.setattr(before, "lacking_packages", lambda: have["lacking"])
    return have


def test_a_run_under_way(tmp_path, room):
    p = under_way(tmp_path / "w")
    with writing(p / "runs/x/w", "run.lock", tidy=False):
        assert word(p, ("process", str(os.getpid())), ("speed", "10 min in all"), ("disk", "still to come")) == "RUNNING"
        assert judge(p).next == "Wait, and ask again in 6 minutes." and judge(p).headline == "50% done, 5 min used, about 5 min left" and judge(p).to_dict()["progress"]["share"] == 0.5 and word(p / "runs/x/w") == "RUNNING"


def test_a_killed_run(tmp_path, room):
    """The lock file and RUNNING stay behind; the process does not."""
    p = under_way(tmp_path / "w")
    code = "import sys, time; from sionna.rt.sim.data import exportlock\nwith exportlock.writing(sys.argv[1], 'run.lock', False): print('mine', flush=True); time.sleep(60)"
    other = subprocess.Popen([sys.executable, "-s", "-c", code, str(p / "runs/x/w")], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(SOURCE)})
    try:
        assert other.stdout.readline().strip() == "mine" and word(p, ("process", str(other.pid))) == "RUNNING"
    finally:
        other.kill(), other.wait()
    assert (p / "runs/x/w/run.lock").exists() and word(p, ("process", "its process is gone", "goes on where it was")) == "FAILED"


def test_a_run_that_has_fallen_silent(tmp_path, room):
    old = (datetime.now().astimezone() - timedelta(minutes=30)).isoformat(timespec="seconds")
    p = under_way(tmp_path / "w", updated=old)
    with writing(p / "runs/x/w", "run.lock", tidy=False):
        assert word(p, ("sign", "30 min old", "may hang", "Do not stop it")) == "ATTENTION"


def test_a_slow_run_and_who_slows_it(tmp_path, room):
    p = under_way(tmp_path / "w", left_s=9 * 3600)
    with writing(p / "runs/x/w", "run.lock", tidy=False):
        assert word(p, ("speed", "were expected", "Wait")) == "ATTENTION"
        room["cards"][0]["programs"] = [{"pid": os.getpid(), "bytes": 4e9}, {"pid": 1, "bytes": 18e9}]
        assert word(p, ("speed", "1 other programs work on card 0 and hold 18.0 GB")) == "ATTENTION"


def test_a_run_that_cannot_say_yet_how_long_it_takes(tmp_path, room):
    p = under_way(tmp_path / "w", {**MOVING, "window": {"start_ms": 0, "stop_ms": 100}}, left_s=None, elapsed_s=60)
    with writing(p / "runs/x/w", "run.lock", tidy=False):
        assert word(p, ("speed", "too early to tell")) == "RUNNING" and judge(p).next == "Wait, and ask again in 2 minutes."
        (p / "runs/x/w/progress.json").write_text(json.dumps({**read_json(p / "runs/x/w/progress.json"), "elapsed_s": 3600}))
        assert word(p, ("speed", "1 h 0 min so far")) == "ATTENTION"


def test_warnings_breaks_and_a_full_disk(tmp_path, room):
    p = under_way(tmp_path / "w", warnings=["solving takes about ten times longer than it should"])
    (p / "pipeline.log").write_text("== RUNNING 1\n== attempt 1 ended rc=1; old\n== RUNNING 2\n== attempt 1 ended rc=137; disk\n== attempt 2\n")
    with writing(p / "runs/x/w", "run.lock", tidy=False):
        assert word(p, ("warning", "ten times longer"), ("breaks", "broke once")) == "ATTENTION"
        (p / "runs/x/w/progress.json").write_text(json.dumps({**read_json(p / "runs/x/w/progress.json"), "warnings": []}))
        assert word(p) == "RUNNING"
        room["free"] = 9.96e7
        assert word(p, ("disk", "100 MB free", "are missing", "Delete nothing")) == "ATTENTION"


@pytest.mark.parametrize("progress, status, says, verdict", [
    ({"state": "paused"}, "PAUSED start the same command to go on", ("process", "somebody paused it", "If the person agrees: start"), "ATTENTION"),
    ({"state": "running"}, "STOPPED 2026-12-23", ("process", "somebody stopped it", "goes on where it was"), "ATTENTION"),
    ({"state": "failed", "warnings": ["CardFull: the graphics card has 1 GB free"]}, "FAILED run did not complete after 6 attempts", ("run", "CardFull", "Wait until the card has room"), "FAILED"),
    ({"state": "failed", "warnings": ["RuntimeError: boom"]}, "FAILED run did not complete after 6 attempts", ("run", "boom", "report this message"), "FAILED")])
def test_a_run_that_stopped_says_why(tmp_path, room, progress, status, says, verdict):
    p = under_way(tmp_path / "w", **progress)
    (p / "STATUS").write_text(status)
    assert word(p, says) == verdict


def test_a_finished_run_that_was_not_packed(tmp_path, room):
    p = under_way(tmp_path / "w", state="done", done=1000)
    run = p / "runs/x/w"
    (run / "run.json").write_text(json.dumps({**read_json(run / "run.json"), "complete": True}))
    (p / "STATUS").write_text("CHECKING 2026-12-23")
    assert word(p, ("process", "stopped while it was CHECKING", "only checks and packs")) == "FAILED"


def test_a_job_that_the_pipeline_refused(tmp_path):
    p = tmp_path / "w"
    p.mkdir()
    (p / "STATUS").write_text("FAILED the job has mistakes"), (p / "pipeline.log").write_text("FAILED  job w\n  wrong job       unknown field x\n                  -> Report it\n  ok    disk      much\n== FAILED\n")
    assert word(p, ("job", "unknown field x", "Report it")) == "FAILED"


def test_why_an_attempt_broke_is_not_what_the_doctor_said_before(tmp_path, room):
    p = under_way(tmp_path / "w")
    said = lambda: during._last_words(during.state_of(p))
    (p / "pipeline.log").write_text("READY  job w\n  ok    disk      much\n== RUNNING\n== attempt 1 now\nloading\nboom\n== attempt 1 ended rc=1; disk\n")
    assert said() == "loading boom"
    (p / "pipeline.log").write_text("== attempt 1 now\nloading\nline 16: 17 Killed\n== attempt 1 ended rc=137; disk\n")
    assert "it was killed" in said()


def test_the_pipeline_at_work_between_two_attempts(tmp_path, room):
    p = under_way(tmp_path / "w")
    with writing(p, "pipeline.lock", tidy=False):
        (p / "STATUS").write_text("CHECKING 1")
        assert word(p, ("pipeline", "at work")) == "RUNNING" and "being checked" in judge(p).headline
        (p / "STATUS").write_text("RETRYING after rc=1 (attempt 1 of 6)")
        assert word(p, ("run", "starts again within a minute")) == "ATTENTION"
    assert word(p) == "FAILED"


def test_a_folder_that_is_none_of_these(tmp_path, capsys):
    assert cli.main(["doctor", str(tmp_path)]) == 1 and "neither a job file" in capsys.readouterr().err


# ------------------------------------------------------------------------------------------------ before the start
@pytest.fixture
def job(site, tmp_path):  # noqa: F811
    """A still job of the small site that can run, and the folder for projects."""
    file = tmp_path / "still.json"
    file.write_text(json.dumps({**STILL, "name": "still", "probes": "channels/x/links_v1.json"}))
    return file


def test_a_job_that_can_start(job, room, tmp_path):
    how = {"projects": tmp_path / "projects"}
    assert word(job, ("job", "no mistakes"), ("project", "will be made"), ("engine", "all packages"), ("card", "40.0 GB free"), ("disk", "1000.0 GB free"), **how) == "READY"
    assert "3 users, 2 stations; about" in judge(job, **how).headline and not (tmp_path / "projects").exists()


@pytest.mark.parametrize("change, says, verdict", [
    ({"free": 3e9}, ("card", "3.0 GB free", "No other card here is better", "Do not stop"), "ATTENTION"),
    ({"busy": 0.9, "programs": [{"pid": 1, "bytes": 4e9}]}, ("card", "works for 1 other programs", "So you may start"), "ATTENTION"),
    ({"programs": [{"pid": 1, "bytes": 4e9}]}, ("card", "hardly compute"), "READY"),
    ({"driver": "550.90"}, ("card", "older than 570"), "ATTENTION"),
    ({"index": 3}, ("card", "knows no card 0", "it lists 3", "--gpu"), "FAILED")])
def test_the_card(job, room, tmp_path, change, says, verdict):
    room["cards"][0].update(change)
    assert word(job, says, projects=tmp_path / "projects") == verdict


def test_the_physics_tests_are_tried_on_the_card_of_the_job(job, room, tmp_path, monkeypatch):
    """Also on a busy card; not where the job cannot start anyway."""
    asked = []

    def run(command, env, **_):
        asked.append((command[-1], env["CUDA_VISIBLE_DEVICES"]))
        return subprocess.CompletedProcess(command, len(asked) - 1, "...\n17 passed in 15 s\n" if len(asked) == 1 else "1 failed\n", "")
    monkeypatch.setattr(before.subprocess, "run", run)
    room["cards"][0].update(busy=0.9, programs=[{"pid": 1, "bytes": 4e9}])
    how = {"projects": tmp_path / "projects", "trying": True}
    assert word(job, ("physics", "17 passed", "exact solutions"), **how) == "ATTENTION" and asked[0][1] == "0" and Path(asked[0][0]).is_dir()
    assert word(job, ("physics", "1 failed", "does not trace rays as it should"), **how) == "FAILED"
    room["free"], before_ = 0, len(asked)
    assert word(job, **how) == "FAILED" and len(asked) == before_


def test_a_better_card_is_named(job, room, tmp_path):
    room["cards"] = [{**room["cards"][0], "free": 1e9}, {**room["cards"][0], "index": 1, "uuid": "b"}]
    assert word(job, ("card", "40.0 GB free and less to do: use that one (--gpu 1)"), projects=tmp_path / "projects") == "ATTENTION" and word(job, gpu=1, projects=tmp_path / "projects") == "READY"


def test_no_card_no_package_no_room(job, room, tmp_path):
    room.update(cards=[], free=1e6, lacking=["drjit is 1.2.0, and must be 1.5.0"])
    assert word(job, ("card", "it does not answer"), ("engine", "must be 1.5.0", "pip install"), ("disk", "must be free", "delete nothing"), projects=tmp_path / "projects") == "FAILED"


def test_a_job_with_mistakes_and_a_file_that_is_no_job(job, tmp_path, room):
    job.write_text(json.dumps({**read_json(job), "pass1": {"max_dept": 3}}))
    assert word(job, ("job", "did you mean max_depth", "start nothing")) == "FAILED"
    job.write_text("{")
    assert word(job, ("job", "start nothing")) == "FAILED"


def test_the_project_of_another_job_of_the_same_name(job, room, tmp_path):
    p = under_way(tmp_path / "projects/still", {**STILL, "probes": "channels/x/links_v1.json", "pass1": {**STILL["pass1"], "max_depth": 5}})
    before_ = content(p)
    assert word(job, ("project", "belongs to another job", "differ in pass1.max_depth", "another name"), projects=tmp_path / "projects") == "FAILED" and content(p) == before_


def test_a_job_that_was_started_before(job, room, tmp_path):
    p = under_way(tmp_path / "projects/still", read_json(job))
    assert word(job, ("project", "it goes on at 50%"), projects=tmp_path / "projects") == "READY"
    with writing(p / "runs/x/still", "run.lock", tidy=False):
        assert judge(job, projects=tmp_path / "projects").kind == "project" and word(job, projects=tmp_path / "projects") == "RUNNING"


# ------------------------------------------------------------------------------------------------ the computer
def test_the_cards_as_nvidia_smi_lists_them(monkeypatch):
    rows = {"gpu": [["0", "GPU-a", "NVIDIA GeForce RTX 4090", "580.196.11", "49140", "28811", "26"], ["1", "GPU-b", "RTX", "580.1", "49140", "17809", "[N/A]"]],
            "compute-apps": [["17", "GPU-a", "3048"], ["18", "GPU-b", "[N/A]"]]}
    monkeypatch.setattr(computer, "_ask", lambda columns, of: rows[of] if "name" in columns or of != "gpu" else [["GPU-a", "98"], ["GPU-b", "0"]])
    a, b = computer.cards()
    assert a["index"] == 0 and a["free"] == 28811 * 2 ** 20 and a["busy"] == 0.26 and a["programs"] == [{"pid": 17, "bytes": 3048 * 2 ** 20}] and b["programs"] == [] and b["busy"] == 0
    assert computer.cards(looks=2)[0]["busy"] == pytest.approx((0.26 + 0.98) / 2)


def test_the_packages_are_those_of_the_project_file():
    text = (SOURCE.parent / "pyproject.toml").read_text(encoding="utf-8")
    assert all(f'"{name}=={version}"' in text for name, version in computer.PACKAGES.items() if version)


@pytest.mark.slow
def test_the_wrapper_finds_a_python(project):
    if shutil.which("bash") is None:
        pytest.skip("no bash here")
    r = subprocess.run(["bash", (SOURCE.parent / "scripts/sim").as_posix(), "doctor", project.as_posix()], capture_output=True, text=True, env={**os.environ, "PY": Path(sys.executable).as_posix()})
    assert r.returncode == 0 and r.stdout.startswith("SOUND"), r.stderr


def test_a_folder_that_waits_for_the_project_or_holds_something_else(job, room, tmp_path):
    place = tmp_path / "projects/still"
    place.mkdir(parents=True)
    assert judge(job, projects=tmp_path / "projects").verdict == "READY"
    (place / "notes.txt").write_text("mine")
    assert word(job, ("project", "holds something else", "another name"), projects=tmp_path / "projects") == "FAILED"
