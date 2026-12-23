"""Under way, or stopped: what the folder of a project or run says about the process that fills it.

A run writes progress.json and summary.log (engine/progress.py) and holds run.lock while it lives. The pipeline (steer/pipeline.py)
writes STATUS and pipeline.log beside it, and holds pipeline.lock. The files say what was meant, the locks whether it is still true.
"""
from __future__ import annotations

import re
import socket
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from ..data.estimate import estimate, rooms_of_run
from ..data.exportlock import holder
from ..data.files import read_json
from ..data.jobspec import Job
from ..data.project import is_project, run_of
from ..engine.progress import TEMPORARY, duration
from .computer import cards, free_bytes, gb
from .report import RUNNING, Report

LATE = 2                                # times progress_s, and a minute, that a run may be silent: a single step can take minutes on a busy card
SLOW, LOST_S = 2, 600                   # a run is slow if it takes so many times the estimate, and so many seconds more
MANY_BREAKS = 3
AFTER_THE_RUN = {"CHECKING": "its finished run is being checked", "PACKING": "its finished run is being packed", "JUDGING": "the doctor is at it"}
AGAIN = "Start it again with the same command, or with `sim resume`: it goes on where it was, and repeats nothing."


@dataclass
class State:
    """What a folder says about its run. The folder is a project (made by the pipeline or by packing), or a bare run."""
    folder: Path
    is_project: bool
    run: Path | None = None             # the folder of the run; None before there is one
    status: str = ""                    # the line in STATUS
    writer: dict | None = None          # {pid, host} of the process that writes the run now
    pipeline: dict | None = None        # {pid, host} of the pipeline that is at work here
    progress: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def word(self) -> str:
        return self.status.split(" ")[0]

    @property
    def at_work(self) -> bool:
        return self.word not in ("DONE", "JUDGING") and (self.writer or self.pipeline) is not None

    @property
    def complete(self) -> bool:
        """The run came to its end, whatever became of it afterwards."""
        return bool(self.info.get("complete"))

    @property
    def done(self) -> bool:
        """The run is finished, and packed if it lies in a project."""
        return not self.at_work and self.complete and (not self.is_project or is_project(self.folder))

    @property
    def share(self) -> float:
        return self.progress.get("done", 0) / max(self.progress.get("total", 0), 1)

    def how_far(self) -> dict | None:
        """How far it is, in the words of progress.json."""
        kept = ("state", "stage", "work", "done", "total", "unit", "elapsed_s", "left_s", "updated", "bytes", "sessions")
        return {"share": round(self.share, 4), **{k: self.progress.get(k) for k in kept}} if self.progress else None

    @property
    def name(self) -> str:
        return self.info.get("name") or self.folder.name


def state_of(folder: Path) -> State:
    """Read what a folder says. ValueError if it is neither a project nor a run."""
    status = folder / "STATUS"
    if any((folder / f).exists() for f in ("run.json", "progress.json", "run.lock")):
        run, project = folder, False
    elif is_project(folder) or status.exists() or (folder / "runs").is_dir():
        found = [f.parent for name in ("run.json", "progress.json", "run.lock") for f in (folder / "runs").glob(f"*/*/{name}")]
        run, project = run_of(folder) if is_project(folder) else found[0] if found else None, True
    else:
        raise ValueError(f"{folder} is neither a job file, nor a project, nor the folder of a run")
    return State(folder, project, run, status.read_text(encoding="utf-8").strip() if status.exists() else "", holder(run, "run.lock") if run else None,
                 holder(folder, "pipeline.lock") if project else None, *((read_json(run / f, {}) for f in ("progress.json", "run.json")) if run else ()))


def judge_folder(folder: Path) -> Report:
    """The report on a project or a run, whatever state it is in."""
    from .after import judge_finished
    state = state_of(folder)
    return judge_finished(state) if state.done else judge_unfinished(state)


def judge_unfinished(state: State, quick: bool = False) -> Report:
    """The report on what is under way or has stopped. quick: do not ask the graphics cards why a run is slow."""
    return _under_way(state, quick) if state.at_work else _stopped(state)


# ------------------------------------------------------------------------------------------------ under way
def _under_way(state: State, quick: bool) -> Report:
    report = Report("project" if state.is_project else "run", state.name, RUNNING, progress=state.how_far())
    report.next = f"Wait, and ask again in {_pause(state)}."
    if state.writer is None:                                                   # the pipeline alone: before, between or after the attempts
        return _between(report, state)
    p, left, age = state.progress, state.progress.get("left_s"), _age(state) or 0
    report.headline = (f"{state.share:.0%} done, {duration(p.get('elapsed_s', 0) + age)} used, "
                       + ("time left not known yet" if left is None else f"about {duration(max(left - age, 0))} left"))
    report.ok("process", f"{state.writer.get('pid')} writes it")
    _pulse(report, state)
    _speed(report, state, quick)
    for warning in p.get("warnings", []):
        report.look("warning", warning, "If this is about room, tell the person how much is missing. Otherwise note it for your report, and wait.")
    _breaks(report, state)
    _room(report, state)
    return report


def _pause(state: State) -> str:
    """When it is worth to look again: at the end if that is near, and never later than in ten minutes."""
    left = state.progress.get("left_s")
    minutes = 2 if left is None else min(int(left // 60) + 1, 10)
    return f"{minutes} minute{'' if minutes == 1 else 's'}"


def _between(report: Report, state: State) -> Report:
    """The pipeline is at work, and no run is being written."""
    since = time.time() - (state.folder / "STATUS").stat().st_mtime if state.status else 0
    if state.word == "RETRYING":
        report.look("run", f"it broke, and starts again within a minute ({state.status}): {_last_words(state)}", "Ask again in 5 minutes.")
    elif state.word in AFTER_THE_RUN:
        report.headline = AFTER_THE_RUN[state.word]
        report.ok("pipeline", f"at work for {duration(since)} on this")
    else:
        report.headline = "it is about to begin"
        report.ok("pipeline", "at work")
    return report


def _age(state: State) -> float | None:
    """Seconds since the run last wrote how far it is, which it does after a step, every few seconds; None before the first time."""
    updated = state.progress.get("updated")
    return max(time.time() - datetime.fromisoformat(updated).timestamp(), 0) if updated else None


def _pulse(report: Report, state: State):
    """Whether the run still says something from time to time."""
    age, every = _age(state), _job(state)["progress_s"]
    if age is None:
        return report.ok("sign", "none yet; the scene is being loaded")
    if age > LATE * every + 60:
        return report.look("sign", f"the last sign of life is {duration(age)} old; a summary is due every {duration(every)}",
                           "Ask again in 10 minutes. If it still says nothing then, tell the person that it may hang. Do not stop it yourself.")
    report.ok("sign", f"the last sign of life is {duration(age)} old")


def _speed(report: Report, state: State, quick: bool):
    """The time it will have taken, against the estimate; and who else is on its card, if it is slow."""
    expected, left = _estimate(state), state.progress.get("left_s")
    if expected is None:
        return report.ok("speed", "too early to tell")
    so_far = state.progress["elapsed_s"] + (_age(state) or 0)
    whole = so_far if left is None else max(state.progress["elapsed_s"] + left, so_far)
    says = f"{duration(whole)} {'so far' if left is None else 'in all'}; {duration(expected['seconds'])} were expected"
    if whole < SLOW * expected["seconds"] or whole - expected["seconds"] < LOST_S:
        return report.ok("speed", f"too early to tell; {duration(expected['seconds'])} are expected" if left is None else says)
    ours = {state.writer.get("pid"), *(state.progress.get("pids") or [])}
    where = {c["index"]: [p for p in c["programs"] if p["pid"] not in ours] for c in (() if quick else cards()) if any(p["pid"] in ours for p in c["programs"])}
    others = [f"{len(ps)} other programs work on card {i} and hold {gb(sum(p['bytes'] for p in ps))}" for i, ps in where.items() if ps]
    why = f". {'; '.join(others)}" if others else ". No other program is on its card" if where else ""
    report.look("speed", says + why, "Wait: it goes on, only slower. Tell the person the new time once.")


def _breaks(report: Report, state: State):
    """How often the pipeline had to start the run again."""
    log = state.folder / "pipeline.log"
    if not state.is_project or not log.exists():
        return
    breaks = len(re.findall(r"^== attempt \d+ ended rc=", log.read_text(encoding="utf-8", errors="replace").split("\n== RUNNING")[-1], re.M))
    if breaks >= MANY_BREAKS:
        report.look("breaks", f"it broke {breaks} times and was started again", f"Note it for your report, with the last lines of {log}. Wait: it goes on where it was.")
    elif breaks:
        report.ok("breaks", f"it broke {'once' if breaks == 1 else 'twice'} and went on by itself")


def _room(report: Report, state: State):
    """The disk against what is still to come."""
    expected, free = _estimate(state), free_bytes(state.run)
    if expected is None:
        return
    here = sum(f.stat().st_size for f in (state.run / TEMPORARY).glob("*")) if (state.run / TEMPORARY).is_dir() else 0
    needs = max(expected["bytes"] - state.progress.get("bytes", 0), 0) + max(expected["temporary_bytes"] - here, 0)
    says = f"{gb(free)} free; about {gb(needs)} are still to come"
    if free < needs:
        return report.look("disk", says, f"Tell the person that {gb(needs - free)} are missing. Delete nothing yourself. If the disk fills up, the run stops, and goes on once there is room.")
    report.ok("disk", says)


def _job(state: State) -> Job:
    return Job(read_json(state.run / "job.json", {}))


def _estimate(state: State) -> dict | None:
    """What was expected of this run; None before it has written who takes part."""
    links = read_json(state.run / "links.json")
    if not links or not state.info:
        return None
    stations = len(state.info["stations"])
    job, users = _job(state), -(-len(links) // stations)
    return estimate(job, users, stations, cards=len(state.progress.get("cards") or [0]), groups=rooms_of_run(state.run, job, users))


# ------------------------------------------------------------------------------------------------ stopped
def _stopped(state: State) -> Report:
    """Nobody works on it, and it is not finished."""
    report = Report("project" if state.is_project else "run", state.name, RUNNING, progress=state.how_far())
    report.headline = f"stopped at {state.share:.0%}" if state.progress else "stopped before the run began"
    elsewhere = state.info.get("host") not in (None, socket.gethostname())
    if elsewhere and state.progress.get("state") in ("starting", "running"):
        report.wrong("process", f"nothing writes it here; it was started on another computer ({state.info['host']})", "Ask the doctor on that computer.")
    elif state.complete:
        report.headline = "the run is finished, and was not packed"
        say, why = (report.look, "somebody stopped it") if state.word == "STOPPED" else (report.wrong, f"the pipeline stopped while it was {state.word or 'at work'}")
        say("process", why, "Start it again with the same command, or with `sim resume`: it only checks and packs the run.")
    elif "STOPPED" in (state.word, state.progress.get("state", "").upper()):
        report.look("process", "somebody stopped it", f"If the person agrees: {AGAIN[0].lower()}{AGAIN[1:]}")
    elif "PAUSED" in (state.word, state.progress.get("state", "").upper()):
        report.headline = f"paused at {state.share:.0%}"
        report.look("process", "somebody paused it", f"If the person agrees: {AGAIN[0].lower()}{AGAIN[1:]}")
    elif state.word == "FAILED" and not state.progress:
        report.wrong("job", f"it could not start: {_last_words(state)}", "Report it, and start nothing. The doctor says more about the job file itself.")
    elif state.progress.get("state") == "failed":
        full = "graphics card" in _last_words(state) and "free" in _last_words(state)
        report.wrong("run", _last_words(state), ("Wait until the card has room, or use another one. Then start it again: it goes on where it was." if full
                                                 else f"{AGAIN} If it ends the same way, report this message."))
    else:
        report.wrong("process", f"it says {state.word or state.progress.get('state') or 'nothing'}, but its process is gone: it was killed, or the computer restarted", AGAIN)
    return report


def _last_words(state: State) -> str:
    """Why it broke: what the run said last, or else what the pipeline wrote during the last attempt. What the doctor said before the first
    attempt is in the same log, and counts only if there was none."""
    if state.progress.get("warnings"):
        return state.progress["warnings"][-1]
    log = state.folder / "pipeline.log"
    lines = log.read_text(encoding="utf-8", errors="replace").splitlines() if log.exists() else []
    starts = [k for k, line in enumerate(lines) if re.match(r"== attempt \d+ (?!ended)", line)]
    if not starts:
        return "; ".join(line.split(maxsplit=2)[-1] for line in lines if line.startswith("  wrong ")) or "it left no message"
    if any("ended rc=137" in line for line in lines[starts[-1]:]):
        return "it was killed (rc=137); the computer may have run out of memory"
    said = [line.strip() for line in lines[starts[-1]:] if line.strip() and not line.startswith("==")]
    return " ".join(said[-3:]) or "it left no message"
