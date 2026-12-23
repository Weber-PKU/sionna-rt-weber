"""How all projects are, and what the graphics cards do. Fast enough to be asked every few seconds: only small files are read.

What is under way or has stopped is judged by the doctor's own rules (supervise/during.py), without the look at the cards. Of a
finished project the word is told that the doctor said when it was packed; to compare all its files again is the doctor's work, not ours.
"""
from __future__ import annotations

import os
from pathlib import Path

from ..data.files import read_json
from ..engine.progress import duration
from ..supervise import computer
from ..supervise.during import State, judge_unfinished, state_of
from ..supervise.report import ATTENTION, FAILED, SOUND
from .actions import PROJECTS
from .pipeline import RECORD, run_folder

LINES = 5                               # of the summary
AT_WORK = ("starting", "running", "pausing", "retrying", "checking", "packing", "judging")
CAN = {"starting": ["pause", "stop"], "running": ["pause", "stop"], "pausing": ["resume", "stop"], "retrying": ["pause", "stop"],
       "checking": ["stop"], "packing": ["stop"], "judging": ["stop"], "paused": ["resume"], "stopped": ["resume"], "failed": ["resume"]}


def status(folder=PROJECTS) -> list[dict]:
    """One record per project or run: of `folder` itself if it is one, else of every one in it.

    name, folder, kind ("project" or "run")
    state       starting, running, pausing, retrying, checking, packing, judging; paused, stopped, failed; done; or unreadable
    can         what may be done now: "pause", "resume", "stop"
    verdict     the doctor's word; None of a finished project that was not judged here
    headline, points, next, progress       as in `sim doctor --json`; progress also of a finished run
    cards       the graphics cards it was given, None if nobody said which
    bytes       what the run keeps so far
    warnings    of the run
    summary     the last lines of its summary.log
    started     when its pipeline was started last"""
    folder = Path(folder).expanduser()
    if not folder.is_dir():
        raise ValueError(f"there is no folder {folder}")
    one = _record(folder)
    return [one] if one else [r for d in sorted(folder.iterdir()) if d.is_dir() and (r := _record(d))]


def cards(projects=PROJECTS) -> list[dict]:
    """Every card as nvidia-smi knows it: index, uuid, name, driver, total and free (bytes), busy (share of the time it works), programs
    ([{pid, bytes}]); and `runs`, the projects in this folder that are at work on it ([{name, folder, state}])."""
    folder = Path(projects).expanduser()
    at_work = [r for r in (status(folder) if folder.is_dir() else []) if r["state"] in AT_WORK]
    return [{**card, "runs": [{k: r[k] for k in ("name", "folder", "state")} for r in at_work if card["index"] in (r["cards"] or [])]} for card in computer.cards(looks=3)]


def _record(folder: Path) -> dict | None:
    """The record of one project or run; None if the folder is neither."""
    try:
        state = state_of(folder)
    except ValueError as e:
        return None if "neither" in str(e) else _unreadable(folder, e)
    except (OSError, KeyError, TypeError, RuntimeError) as e:          # one damaged project must not hide the others
        return _unreadable(folder, e)
    try:
        return _told(state)
    except (ValueError, OSError, KeyError, TypeError, RuntimeError) as e:
        return _unreadable(folder, e)


def _unreadable(folder: Path, error: Exception) -> dict:
    return {"name": folder.name, "folder": str(folder.resolve()), "kind": "project", "state": "unreadable", "can": [], "verdict": FAILED, "headline": f"it cannot be read: {error}",
            "points": [], "next": "Ask the doctor about it.", "progress": None, "cards": None, "bytes": None, "warnings": [], "summary": [], "started": None}


def _told(state: State) -> dict:
    name, started = state_name(state), read_json(state.folder / RECORD, {})
    if name == "done":
        said = {**_finished(state), "points": [], "progress": state.how_far()}
    elif name == "judging":
        said = {"verdict": "RUNNING", "headline": "the doctor is at it", "points": [], "next": "Wait a moment.", "progress": state.how_far()}
    else:
        said = judge_unfinished(state, quick=True).to_dict()
    given = state.progress.get("cards") if state.writer else None       # what the process was given counts more than what was asked for
    return {"name": state.name, "folder": str(state.folder.resolve()), "kind": "project" if state.is_project else "run", "state": name, "can": CAN.get(name, []) if state.is_project or
            name in AT_WORK else [], **{k: said[k] for k in ("verdict", "headline", "points", "next", "progress")}, "cards": given or started.get("cards") or state.progress.get("cards"),
            "bytes": state.progress.get("bytes"), "warnings": state.progress.get("warnings", []), "summary": _last_lines(state.run / "summary.log") if state.run else [],
            "started": started.get("started")}


def state_name(state: State) -> str:
    """One word for where it stands."""
    if state.pipeline and state.word == "JUDGING":
        return "judging"
    if state.done:
        return "done"
    if not state.at_work:
        said = {state.word, state.progress.get("state", "").upper()}
        return "stopped" if "STOPPED" in said else "paused" if "PAUSED" in said and not state.complete else "failed"
    run = state.run or run_folder(state.folder)
    if run and (run / "PAUSE").exists():
        return "pausing"
    if state.writer:
        return state.progress.get("state") if state.progress.get("state") in ("running", "pausing") else "starting"
    return {"RETRYING": "retrying", "CHECKING": "checking", "PACKING": "packing"}.get(state.word, "starting")


def _finished(state: State) -> dict:
    """What is known of a finished project without looking at all its files."""
    word = state.status.split()[1] if state.word == "DONE" and len(state.status.split()) > 1 else None
    seconds = state.info.get("seconds_total", state.info.get("seconds"))
    headline = " ".join(["finished", *([str(state.info["created"])] if state.info.get("created") else []), *([f"after {duration(seconds)}"] if isinstance(seconds, (int, float)) else [])])
    see = f"Read {state.folder / 'DOCTOR.md'}." if word in (ATTENTION, FAILED) else "Look at it in the RT viewer, or read it in Python: Run.open(...)."
    return {"verdict": word if word in (SOUND, ATTENTION, FAILED) else None, "headline": headline, "next": see if word else f"Ask the doctor about it: sim doctor {state.folder}"}


def _last_lines(file: Path, size: int = 4096) -> list[str]:
    if not file.exists():
        return []
    with open(file, "rb") as f:
        f.seek(max(f.seek(0, os.SEEK_END) - size, 0))
        return f.read().decode("utf-8", errors="replace").splitlines()[-LINES:]
