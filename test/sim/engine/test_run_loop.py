"""Around the steps of a run: which engine may run a job, the pen, the memory of the card. No GPU."""
import json
import os
import subprocess
import sys
import threading
from pathlib import Path

import pytest

from sionna.rt.sim.data import exportlock, site
from sionna.rt.sim.data.files import write_json
from sionna.rt.sim.data.jobspec import Job
from sionna.rt.sim.engine import memory
from sionna.rt.sim.engine.background import Pen
from sionna.rt.sim.engine.progress import Progress
from sionna.rt.sim.engine.run import FINISHED, _check_engine, _is_finished, run_job


@pytest.mark.parametrize("wanted, runs", [("2.2.1+weber.3", True), ("2.2.1+weber.4", True), ("2.2.1+weber.5", False), (None, True)])
def test_a_job_names_the_oldest_engine_that_may_run_it(monkeypatch, wanted, runs):
    monkeypatch.setattr(site, "engine_version", lambda: "2.2.1+weber.4")
    job = Job({"name": "x", **({"sionna_rt": wanted} if wanted else {})})
    if runs:
        _check_engine(job)
    else:
        with pytest.raises(SystemExit, match="needs sionna-rt 2.2.1\\+weber.5"):
            _check_engine(job)


SOURCE = str(Path(site.__file__).resolve().parents[4])
JOB = {"name": "mine", "scene": {"file": "simple_street_canyon"}, "stations": [{"name": "A", "position": [0, 0, 10], "azimuth_deg": 0, "downtilt_deg": 0}],
       "world": {"kind": "tracks", "tracks": [{"ue": 0, "start": [1, 0, 1], "end": [9, 0, 1], "speed": 1.0}]}, "window": {"start_ms": 0, "stop_ms": 100},
       "pass1": {"max_depth": 3, "seed": 7}}


def with_run(folder: Path, job: dict | None, about: dict | None) -> Path:
    for name, content in (("job.json", job), ("run.json", about)):
        if content is not None:
            write_json(folder / name, content)
    return folder


def test_a_run_is_never_overwritten(tmp_path):
    """The finished run of the same job is done at once, a stopped one goes on, and every other run is left alone."""
    folder = with_run(tmp_path / "run", JOB, {"complete": True})
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    assert run_job(Job(JOB), folder) == FINISHED                                                  # no scene was loaded for this
    of_no_effect = {**JOB, "note": "again", "checkpoint_s": 5, "progress_s": 5, "solve_ms": 1, "miss_alarm": None}   # two are the defaults
    assert run_job(Job(of_no_effect), folder) == FINISHED
    others = {"pass1.seed": {"pass1": {"max_depth": 3, "seed": 8}}, "window.stop_ms": {"window": {"start_ms": 0, "stop_ms": 200}}, "pass3": {"pass3": {"max_depth": 3}},
              "world": {"world": {"kind": "tracks", "tracks": []}}, "name": {"name": "yours"}}
    for field, change in others.items():
        with pytest.raises(SystemExit, match=f"run already holds a run of another job \\(mine\\), which differs in {field}: choose another folder"):
            run_job(Job({**JOB, **change}), folder)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    for about in ({"complete": True}, {"complete": False}):                                        # of an earlier engine
        with pytest.raises(SystemExit, match="does not say which job"):
            run_job(Job(JOB), with_run(tmp_path / f"old_{about['complete']}", None, about))
    assert not _is_finished(Job(JOB), with_run(tmp_path / "stopped", JOB, {"complete": False}))
    assert not _is_finished(Job(JOB), tmp_path / "nothing there")


def test_only_one_process_writes_a_run(tmp_path):
    """While a run is on, a second start of the same job stops at once and touches nothing."""
    folder = with_run(tmp_path / "run", JOB, {"complete": False})
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    code = ("import sys, time; from sionna.rt.sim.data import exportlock\n"
            "with exportlock.writing(sys.argv[1], 'run.lock'): print('mine', flush=True); time.sleep(60)")
    other = subprocess.Popen([sys.executable, "-s", "-c", code, str(folder)], stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": SOURCE})
    try:
        assert other.stdout.readline().strip() == "mine"
        with pytest.raises(exportlock.Busy, match=str(other.pid)):
            run_job(Job(JOB), folder)
        assert {p.name: p.read_bytes() for p in folder.iterdir() if p.name != "run.lock"} == before
    finally:
        other.kill()
        other.wait()


def test_a_job_that_cannot_be_loaded_leaves_the_folder_free(tmp_path):
    """The user corrects the job and starts it again in the same folder."""
    with pytest.raises(FileNotFoundError):
        run_job(Job({**JOB, "scene": {"file": "no such scene"}}), tmp_path / "run")
    assert not (tmp_path / "run/job.json").exists() and not _is_finished(Job(JOB), tmp_path / "run")
    assert json.loads((tmp_path / "run/progress.json").read_text())["state"] == "failed"


def test_files_that_vanish_while_they_are_counted(tmp_path, monkeypatch):
    """The pen replaces and removes files while the main thread adds up their sizes."""
    (tmp_path / "stays").write_bytes(b"12345")
    listing = Path.rglob
    monkeypatch.setattr(Path, "rglob", lambda self, pattern: [*listing(self, pattern), self / "part.npz.new"])
    progress = Progress(tmp_path, "x", 300, 1, 0.0)
    progress.update("solve", 1, {})
    assert (tmp_path / "progress.json").exists()


def pens() -> int:
    return sum(t.is_alive() and t.name.startswith("ThreadPoolExecutor") for t in threading.enumerate())


def test_a_pen_writes_everything_and_ends_its_thread():
    before, written = pens(), []
    with Pen() as pen:
        for k in range(5):
            pen.hand_over(written.append, k)
    assert written == [0, 1, 2, 3, 4] and pens() == before


def test_the_error_of_a_run_is_told_and_not_that_of_the_pen():
    before, written = pens(), []
    with pytest.raises(KeyError, match="of the run"), Pen() as pen:
        pen.hand_over(written.append, 1)
        pen.hand_over(int, "no number")
        raise KeyError("of the run")
    assert written == [1] and pens() == before
    with pytest.raises(ValueError, match="no number"), Pen() as pen:
        pen.hand_over(int, "no number")


@pytest.mark.parametrize("words", ["jit_malloc(): out of memory!", "CUDA_ERROR_OUT_OF_MEMORY", "CUDA error: Out of memory"])
def test_a_full_card_is_known_by_all_its_names(words):
    assert memory.is_short(RuntimeError(words)) and not memory.is_short(RuntimeError("out of range"))


def test_what_nvidia_smi_says_beside_its_table_does_no_harm(monkeypatch):
    """The error that is told must be the full card, whatever nvidia-smi answers."""
    from types import SimpleNamespace
    mine = str(memory.os.getpid())
    answers = {"compute-apps": f"Warning: persistence mode is off\n{mine}, GPU-1, 2000\n77, GPU-1, [N/A]\n", "gpu": "GPU-1, 48000, 1000\n"}
    ask = lambda command, **_: SimpleNamespace(stdout=next(v for k, v in answers.items() if k in command[1]))
    monkeypatch.setattr(memory.subprocess, "run", ask)
    assert memory.held() == {"total": 48000 << 20, "free": 1000 << 20, "mine": 2000 << 20, "others": 45000 << 20}
    answers["gpu"] = "Unable to determine the device handle\n"
    assert memory.held() is None and "A step needs more memory" in str(memory.shortage("A step"))


def test_a_run_takes_the_files_its_scene_names_and_no_others(tmp_path):
    """Beside the scene file lie other meshes, among them those of the run itself. A mesh from another place comes along as well."""
    from sionna.rt.sim.engine.records import copy_scene
    home, elsewhere = tmp_path / "home", tmp_path / "elsewhere"
    for file in (home / "meshes/wall.ply", home / "meshes/unused.ply", home / "old_run/scene/meshes/wall.ply", elsewhere / "wall.ply"):
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(file.relative_to(tmp_path).as_posix())
    shape = '<shape type="ply"><string name="filename" value="{}"/></shape>'
    names = lambda folder: sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file())

    (home / "plain.xml").write_text(f'<scene version="2.1.0">{shape.format("meshes/wall.ply")}<!-- kept --></scene>')
    copy_scene(home / "plain.xml", home / "run/scene")
    assert names(home / "run/scene") == ["meshes/wall.ply", "scene.xml"]
    assert (home / "run/scene/scene.xml").read_bytes() == (home / "plain.xml").read_bytes()

    both = shape.format("meshes/wall.ply") + shape.format((elsewhere / "wall.ply").as_posix()) + shape.format("../elsewhere/wall.ply")
    (home / "both.xml").write_text(f'<scene version="2.1.0">{both}</scene>')
    copy_scene(home / "both.xml", home / "run2/scene")
    copied = home / "run2/scene"
    assert names(copied) == ["meshes/1_wall.ply", "meshes/wall.ply", "scene.xml"]
    text = (copied / "scene.xml").read_text()
    assert text.count('"meshes/wall.ply"') == 1 and text.count('"meshes/1_wall.ply"') == 2 and "elsewhere" not in text
    assert (copied / "meshes/1_wall.ply").read_text() == "elsewhere/wall.ply"
