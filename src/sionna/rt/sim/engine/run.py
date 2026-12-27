"""Running a job, still or moving: the loop around its steps.

A run is a list of steps that the job alone decides. After each step the loop looks whether a summary or a checkpoint is
due or someone asks for a pause; a run that is started again goes on after the step of its last checkpoint. What the steps
do is in still.py and moving.py.
"""
from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

from ..data import exportlock
from ..data.estimate import step_seconds
from ..data.files import read_json, write_json
from ..data.jobspec import Job
from ..data.site import engine_suffices, engine_version
from . import crew, memory
from .checkpoint import Checkpoint
from .memory import GpuPeak
from .moving import MovingRun
from .progress import TEMPORARY, Progress, cards_in_use
from .records import now
from .stage import Stage
from .still import StillRun
from .stopwatch import Stopwatch

FINISHED, PAUSED = 0, 75               # exit codes; 75 is "try again later" of sysexits.h


def run_job(job: Job, folder, cards: list[int] | None = None) -> int:
    """Runs a job into `folder`, or goes on with the run that was stopped there. Returns FINISHED or PAUSED.

    cards: graphics cards by the numbers of nvidia-smi, any others than before; None: the one that this process has. The result does
    not depend on them.

    A folder holds one run, which is never overwritten: a finished run of the same job is left as it is, one of another job is
    refused, and so is a folder that another process is writing. A file PAUSE in the folder stops the run after the step at hand;
    it is removed then."""
    folder = Path(folder)
    _check_engine(job)
    with exportlock.writing(folder, "run.lock"):                             # taken before anything is read or written
        if _is_finished(job, folder):
            return FINISHED
        return _session(job, folder, cards)


def _session(job: Job, folder: Path, cards: list[int] | None) -> int:
    """Begins the run, or goes on with it, and leaves behind what became of it."""
    if not _has_begun(folder):
        write_json(folder / "job.json", job.fields)
    checkpoint = Checkpoint(folder / TEMPORARY)
    state, parts = checkpoint.load() or ({"steps_done": 0, "sessions": 0, "elapsed_s": 0.0, "seconds": {}, "gpu_peak_mib": 0}, [])
    here = cards is None or cards == cards_in_use()       # one card, and it is ours: no other process is needed
    progress = Progress(folder, job["name"], job["progress_s"], state["sessions"] + 1, state["elapsed_s"], cards, state.get("work", 0.0))
    try:
        with crew.Alone() if here and len(cards or [0]) == 1 else crew.Crew(job, cards) as hands, GpuPeak(hands.pids()) as gpu:
            progress.pids = hands.pids()
            code = _run(job, folder, checkpoint, state, parts, progress, gpu, hands)
    except BaseException as error:
        if memory.is_short(error) and not isinstance(error, (memory.CardFull, crew.CardLost)):
            error = memory.shortage(f"The next step ({progress.stage})")
        progress.warn(f"{type(error).__name__}: {error}")
        progress.end("failed")
        if not _has_begun(folder):                       # a job that cannot even be loaded does not take the folder
            (folder / "job.json").unlink(missing_ok=True)
        raise error
    return code


def prepare(job: Job, folder: Path | None, watch: Stopwatch, warn, about: dict | None = None) -> MovingRun | StillRun:
    """The run of a job, with its scene loaded. folder: None in a process that writes nothing (crew.py). about: what the process of a card says of
    the scene (Stage.about), which is then not loaded here."""
    return (MovingRun if job.moving else StillRun)(job, Stage.of_job(job) if about is None else Stage.on_paper(job, about), folder, watch, warn)


def _run(job: Job, folder: Path, checkpoint: Checkpoint, state: dict, parts: list, progress: Progress, gpu: GpuPeak, hands) -> int:
    run = prepare(job, folder, Stopwatch(state["seconds"]), progress.warn, hands.about())
    expected = step_seconds(job, -(-len(run.links) // len(run.stage.stations)), len(run.stage.stations))
    progress.measures(run.total, run.unit, Counter(step.kind for step in run.steps), {**expected, **state.get("step_s", {})})
    with run.pen:                                        # everything it holds is written before the run ends, or fails
        return _steps(run, job, folder, checkpoint, state, parts, progress, gpu, hands)


def _steps(run, job: Job, folder: Path, checkpoint: Checkpoint, state: dict, parts: list, progress: Progress, gpu: GpuPeak, hands) -> int:
    """The steps that are left, and the end of the run."""
    watch, done = run.watch, state["steps_done"]
    if done:
        # Stations at one point had launches of their own before their number was noted here; the steps then mean something else
        shared = any(len(together) > 1 for together in getattr(run, "together", {}).values())
        if state.get("steps", 0 if shared else len(run.steps)) != len(run.steps):
            raise SystemExit(f"{folder} holds a run that an earlier version of the engine began, whose steps were others: go on with that version, or begin again in another folder.")
        run.resume(checkpoint, state, parts)
    else:
        run.begin()

    def facts() -> dict:
        return {"sessions": progress.sessions, "seconds": dict(watch.seconds),
                "gpu_peak_mib": max(gpu.mib, state["gpu_peak_mib"]), "cards": hands.cards}

    def save():
        run.save(checkpoint, {**facts(), "steps_done": done, "steps": len(run.steps), "elapsed_s": progress.elapsed_s, "work": progress.work,
                              "step_s": progress.times.typical({step.kind for step in run.steps})})

    saved, todo = time.time(), Counter(step.kind for step in run.steps[done:])
    schedule = crew.Schedule(run, hands)
    for step in run.steps[done:]:
        progress.times.add(step.kind, schedule.do(done))
        done += 1
        todo[step.kind] -= 1
        progress.update(step.kind, run.done(done), todo)
        paused = _asked_to_pause(folder)
        if paused:
            progress.pausing()
        if paused or time.time() - saved >= job["checkpoint_s"]:
            save()
            saved = time.time()
        if paused:
            run.pen.finish()
            progress.end("paused", todo)
            return PAUSED
    run.pen.finish()
    watch.seconds["wait_for_disk"] += run.pen.waited_s
    run.finish({**facts(), "seconds_total": progress.elapsed_s, "created": now()})
    checkpoint.clear()
    _asked_to_pause(folder)                              # too late: nothing of it may stay in a finished run
    progress.end("done")
    return FINISHED


def _asked_to_pause(folder: Path) -> bool:
    """Whether somebody made the file PAUSE. It is removed at once, so whoever wants to call it off either does or comes too late."""
    try:
        (folder / "PAUSE").unlink()
        return True
    except FileNotFoundError:
        return False


def _has_begun(folder: Path) -> bool:
    """Whether a run in this folder came so far that it wrote something of its own."""
    return (folder / "run.json").exists() or (folder / TEMPORARY).exists()


def _is_finished(job: Job, folder: Path) -> bool:
    """Whether the folder holds the finished run of this job. Stops if it holds a run of another one, or of nobody knows which."""
    if not _has_begun(folder):
        return False
    made_from, about = read_json(folder / "job.json"), read_json(folder / "run.json")
    if made_from is None:
        what = "a run that does not say which job it was made from"
    else:
        differ = Job(made_from, job._root).differences(job)
        took = (about or {}).get("library_version")                 # a job that does not name the library takes the newest, which may have changed since
        if took is not None and took != job["library_version"] and "library_version" not in differ:
            differ.append(f"library_version (this run has {took})")
        if not differ:
            return bool(about and about.get("complete"))
        what = f"a run of another job ({made_from.get('name')}), which differs in {', '.join(differ)}"
    raise SystemExit(f"{folder} already holds {what}: choose another folder, or move that run away.")


def _check_engine(job: Job) -> None:
    """A job may name the oldest engine that may run it."""
    if not engine_suffices(job["sionna_rt"]):
        raise SystemExit(f"job {job['name']} needs sionna-rt {job['sionna_rt']} or a later one of its kind; "
                         f"this is {engine_version()}")
