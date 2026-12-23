"""Start, pause, resume and stop. Each answers at once with a dict:

    ok         whether it did what was asked
    did        "start", "pause", "resume" or "stop"
    project    the folder of the project (or of a bare run)
    says       what happened, or why not, in a sentence
    code       the exit code of the command: 0 done, 1 refused, 3 a run is under way already
    doctor     what the doctor said before a start, as `sim doctor --json` gives it; None where it was not asked
"""
from __future__ import annotations

import os
import socket
import time
from pathlib import Path

from ..data import site
from ..data.exportlock import BUSY, Busy, holder, writing
from ..data.files import now, read_json, write_json, write_text
from ..data.jobspec import Job
from ..data.project import is_project
from ..supervise import before
from ..supervise.during import State, state_of
from ..supervise.report import RUNNING
from .pipeline import LOCK, LOG, RECORD, STARTING, environment, run_folder, set_status
from ..processes import command, end_holder, start_alone

PROJECTS = "~/rt_projects"
TRIES = 6
PATIENCE_S = 20                         # for the pipeline to take its lock


# ------------------------------------------------------------------------------------------------ start and resume
def start(job, cards=(0,), projects=PROJECTS, tries: int = TRIES, anyway: bool = False) -> dict:
    """Start a job file with nobody watching: run, check, pack, judge. The project is made at <projects>/<name of the job>/; if it holds
    a part of this very job already, that goes on. The doctor is asked first, and nothing is written if it objects.

    cards    graphics cards by the numbers of nvidia-smi
    tries    how often the run is started again in all if it breaks
    anyway   start although the doctor says ATTENTION and advises to wait; what it calls FAILED never starts"""
    file, projects = Path(job).resolve(), Path(projects).expanduser().resolve()
    return _begin("start", file, _numbers(cards), projects, tries, anyway, site.site_root(required=False), Path.cwd())


def resume(project, cards=None, anyway: bool = False) -> dict:
    """Go on with a project that was paused, stopped or cut off, from its last checkpoint. cards: other ones than before. A pause that
    was asked for and has not come yet is called off."""
    project = _folder(project)
    state, record, job = state_of(project), read_json(project / RECORD, {}), project / "job.json"
    if state.at_work:
        if state.run and _remove(state.run / "PAUSE"):
            return _answer("resume", project, "the pause is called off, and it goes on")
        return _answer("resume", project, "it is under way", BUSY)
    if not state.is_project or not job.exists():
        return _answer("resume", project, "this is no project that `sim start` made: start its job again with the command that began it", 1)
    if state.complete and is_project(project):
        return _answer("resume", project, "it is finished", 1)
    root = record.get("site_root")
    return _begin("resume", job, _numbers(record.get("cards", (0,)) if cards is None else cards), project.parent, record.get("tries", TRIES), anyway,
                  Path(root) if root else site.site_root(required=False), Path(record.get("folder", ".")))


def _begin(did: str, file: Path, cards: list[int], projects: Path, tries: int, anyway: bool, root: Path | None, folder: Path) -> dict:
    report = before.judge_job(file, cards, projects, False, root)
    said = report.to_dict()
    if report.kind != "job":
        project = projects / report.name
        return _answer(did, project, f"it is under way already: {report.headline}", BUSY, said)
    if not (report.may_start or anyway and report.could_start):
        return _answer(did, projects / report.name, "; ".join(p.says for p in report.objections()) + ". " + said["next"], 1, said)
    job = Job(read_json(file), root)
    project = projects / job["name"]
    try:                                                               # from the first file that it writes until its pipeline is at work, a start is alone
        with writing(project, STARTING, tidy=False):
            _prepare(project, file, job, {"name": job["name"], "site": job.site(), "site_root": root and str(root), "folder": str(folder), "cards": cards, "tries": tries,
                                          "host": socket.gethostname(), "started": now(), "engine": site.engine_version()}, report.text())
            lost = _launch(project, folder)
    except Busy:
        return _answer(did, project, "another pipeline is working on it, or is being started", BUSY, said)
    return _answer(did, project, lost[1] if lost else f"started on card{'s' * (len(cards) > 1)} {', '.join(map(str, cards))}; {report.headline}", lost[0] if lost else 0, said)


def _prepare(project: Path, file: Path, job: Job, record: dict, said: str) -> None:
    """Writes into the project what its pipeline has to know. Busy if one is at work."""
    with writing(project, LOCK, tidy=False):
        if not (project / "job.json").exists() or file != (project / "job.json").resolve():
            write_text(project / "job.json", file.read_text(encoding="utf-8"))
        write_json(project / RECORD, record)
        run = run_folder(project)
        run.mkdir(parents=True, exist_ok=True)
        _remove(run / "PAUSE")                                         # of a run that ended before it saw it
        with open(project / LOG, "a", encoding="utf-8") as log:
            log.write(said + "\n")
        set_status(project, "RUNNING")


def _launch(project: Path, folder: Path) -> tuple[int, str] | None:
    """Starts the pipeline and waits until it is at work. None if it is; else (exit code, why not)."""
    process = start_alone(command("pipeline", project), folder, environment(read_json(project / RECORD)), project / LOG)
    until = time.monotonic() + PATIENCE_S
    while process.poll() is None and time.monotonic() < until:
        if holder(project, LOCK):                                      # nobody else can have started one meanwhile (STARTING)
            return None
        time.sleep(0.05)
    if process.poll() is None:                                         # it must not begin after we have said that it did not
        process.kill()                                                 # the launcher of a venv on Windows takes the real Python with it
        process.wait()
        set_status(project, "FAILED the pipeline did not start in time (see pipeline.log)")
        return 1, f"the pipeline did not start within {PATIENCE_S} s, and was ended (see {project / LOG})"
    if process.poll() == BUSY:
        return BUSY, "another pipeline is working on it"
    if process.poll() == 0:                                            # it had nothing left to do but what takes no time
        return None
    lines = (project / LOG).read_text(encoding="utf-8", errors="replace").splitlines()
    set_status(project, "FAILED the pipeline did not start (see pipeline.log)")
    return 1, f"the pipeline did not start: {lines[-1] if lines else 'it left no message'} (see {project / LOG})"


# ------------------------------------------------------------------------------------------------ pause and stop
def pause(project) -> dict:
    """Ask a run to save its state after the step at hand and to free the card. status() says when it has."""
    project = _folder(project)
    state = state_of(project)
    if not state.at_work:
        return _answer("pause", project, "nothing is running here", 1)
    if state.complete:
        return _answer("pause", project, "the run is finished, and what is left takes only a moment", 1)
    ((state.run or run_folder(project)) / "PAUSE").touch()
    return _answer("pause", project, "it saves its state after the step at hand, and ends")


def stop(project) -> dict:
    """End the processes of a project or a bare run now. What the last checkpoint holds stays, and resume() goes on from there."""
    project = _folder(project)
    state = state_of(project)
    if not (state.pipeline or state.writer):
        return _answer("stop", project, "nothing is running here", 1)
    ended = [end_holder(project, LOCK)] if state.is_project else []     # first the one that would start the others again
    run = state.run or run_folder(project)
    ended.append(end_holder(run, "run.lock") if run else None)
    if (after := state_of(project)).complete and after.word == "DONE":
        return _answer("stop", project, "it had just finished")
    _record_stop(project, state, run)
    return _answer("stop", project, f"stopped. {_kept(run)}" if any(ended) else f"it ended by itself at this moment. {_kept(run)}")


def _record_stop(project: Path, state: State, run: Path | None) -> None:
    """Writes into the files that it did not break, but was stopped."""
    try:
        with writing(project, LOCK, tidy=False) if state.is_project else writing(run, "run.lock"):
            if state.is_project and (last := state_of(project)).complete and last.word == "DONE":
                return                                                 # it finished in the very last moment
            if state.is_project:
                set_status(project, "STOPPED")
                with open(project / LOG, "a", encoding="utf-8") as log:
                    log.write(f"== STOPPED {now()}\n")
            if run and (progress := read_json(run / "progress.json")) and progress["state"] not in ("done", "paused"):
                write_json(run / "progress.json", {**progress, "state": "stopped", "left_s": None})
            if run:
                _remove(run / "PAUSE")
    except Busy:                                                       # somebody started it again in the meantime
        pass


def _kept(run: Path | None) -> str:
    if run and read_json(run / "run.json", {}).get("complete"):
        return "The run is finished; its check and packing are still to do"
    saved = run / "state" / "state.json" if run else None
    if not saved or not saved.exists():
        return "There was no checkpoint yet, so it begins anew when it is resumed"
    from ..engine.progress import duration
    return f"It goes on from its checkpoint, made {duration(max(time.time() - saved.stat().st_mtime, 0))} ago, when it is resumed"


# ------------------------------------------------------------------------------------------------ helpers
def _answer(did: str, project: Path, says: str, code: int = 0, doctor: dict | None = None) -> dict:
    return {"ok": code == 0, "did": did, "project": str(project), "says": says, "code": code, "doctor": doctor}


def _folder(project) -> Path:
    return Path(project).expanduser().resolve()


def _numbers(cards) -> list[int]:
    chosen = [cards] if isinstance(cards, int) else [int(c) for c in cards]
    if not chosen or len(set(chosen)) < len(chosen):
        raise ValueError("name each card once, for example 0 or 0,1")
    return chosen


def _remove(file: Path) -> bool:
    """Remove a file; whether it was there."""
    try:
        file.unlink()
        return True
    except FileNotFoundError:
        return False
