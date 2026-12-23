"""Before the start: can this job run here now?"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from ..data.files import read_json
from ..data.jobspec import Job
from ..data.site import CODE
from ..engine.progress import duration
from .computer import BUSY, OLDEST_DRIVER, cards, free_bytes, gb, lacking_packages
from .during import judge_folder, state_of
from .report import FAILED, READY, Report

MARGIN = 1.3                            # the estimate is good to about a third
TESTS = CODE.parents[3] / "test/sim/physics"
REPORT_IT = "Report it to whoever made the job, and start nothing."


def judge_job(file: Path, gpus: list[int], projects: Path, trying: bool, root: Path | None = None) -> Report:
    """The report on a job file, to run on these cards. If the job is under way already, the report on its project. root: the site
    folder, by default the one the current folder belongs to."""
    try:
        job = Job(read_json(file), root)
        mistakes = job.mistakes()
    except (ValueError, OSError) as e:                           # no JSON, or no site
        job, mistakes = None, [str(e)]
    if mistakes:
        report = Report("job", file.stem, READY)
        for mistake in mistakes:
            report.wrong("job", mistake, REPORT_IT)
        return report
    project = projects / job["name"]
    state = _state_in(project)
    if state and state.at_work:
        return judge_folder(project)
    cost, report = job.estimate(len(gpus)), Report("job", job["name"], READY)
    report.headline = f"{cost['users']} users, {cost['stations']} stations; about {duration(cost['seconds'])} and {gb(cost['bytes'])} on {cost['on']}"
    report.next = f"Start it: sim start {file} --gpu {','.join(map(str, gpus))}; it makes {project}."
    report.ok("job", "no mistakes" + "".join(f"; careful: {r}" for r in job.risks()))
    if "times" in cost:
        report.ok("buildings", f"users are inside {cost['buildings']} building{'s' * (cost['buildings'] > 1)}, each of which needs launches of its own: the run takes about "
                               f"{cost['times']:g} times as long as with all of them outside; the hours above count that")
    _project(report, job, project)
    _engine(report)
    _cards(report, gpus, {**cost, "moving": job.moving})
    _disk(report, project, cost)
    if trying and report.verdict != FAILED:
        _physics(report, gpus[0])
    return report


def _state_in(project: Path):
    """What the folder of a project says (during.State); None if there is no such folder, or one that is neither a project nor a run."""
    try:
        return state_of(project) if project.exists() else None
    except ValueError:
        return None


def _project(report: Report, job: Job, project: Path):
    """The folder that the job will fill: new, or its own from an earlier start."""
    if not project.exists():
        return report.ok("project", f"{project} will be made")
    state = _state_in(project)
    if state is None:
        if any(project.iterdir()):
            return report.wrong("project", f"{project} is there and holds something else", "This job needs another name, or another folder for its project. Do not touch what is there.")
        return report.ok("project", f"{project} is there, and empty")
    for held in (project / "job.json", *([state.run / "job.json"] if state.run else [])):
        differ = Job(read_json(held), job._root).differences(job) if held.exists() else []
        if differ:
            return report.wrong("project", f"{project} belongs to another job of this name; they differ in {', '.join(differ)}",
                                "This job needs another name. Ask whoever made it, and do not touch the folder.")
    if state.complete:
        return report.ok("project", f"{project} holds the finished run of this job already; starting it again only checks and packs it")
    began = state.run is not None and (state.run / "run.json").exists()
    report.ok("project", f"{project} holds this job; it goes on at {state.share:.0%}" if began else f"{project} is there, and holds no run yet")


def _engine(report: Report):
    lacking = lacking_packages()
    if lacking:
        return report.wrong("engine", f"{sys.executable}: {'; '.join(lacking)}", f"Install with: {sys.executable} -m pip install mitsuba==3.9.1 drjit==1.5.0 numpy scipy torch pyyaml")
    report.ok("engine", f"all packages are there ({sys.executable})")


def _cards(report: Report, gpus: list[int], cost: dict):
    """The graphics cards of the job: there, new enough a driver, room for it, and nobody who slows it down."""
    all_cards = cards(looks=5)
    if len(gpus) > cost["stations"] and not cost["moving"]:
        report.look("cards", f"a still scene is shared station by station: {len(gpus) - cost['stations']} of these {len(gpus)} cards would have nothing to do",
                    f"Name {cost['stations']} with --gpu. You may start: nothing breaks.")
    for gpu in gpus:
        _card(report, gpu, all_cards, [c for c in all_cards if c["index"] not in gpus], cost)


def _card(report: Report, gpu: int, all_cards: list, others: list, cost: dict):
    card = next((c for c in all_cards if c["index"] == gpu), None)
    if card is None:
        have = f"it lists {', '.join(str(c['index']) for c in all_cards)}" if all_cards else "it does not answer: no NVIDIA card, or no driver"
        return report.wrong("card", f"nvidia-smi knows no card {gpu} ({have})", "Name another card with --gpu, or use another computer.")
    needs, name = cost["gpu_bytes"], f"card {gpu} ({card['name']})"
    better = min((c for c in others if c["free"] > MARGIN * needs and c["busy"] < BUSY), key=lambda c: c["busy"], default=None)
    other = f"Card {better['index']} has {gb(better['free'])} free and less to do: use that one (--gpu {better['index']})" if better else "No other card here is better"
    if int(card["driver"].split(".")[0]) < OLDEST_DRIVER:
        report.look("card", f"{name} has the driver {card['driver']}, older than {OLDEST_DRIVER}: a trace may end with an error",
                    "Tell whoever runs this computer. weber/drjit in the repository has a library for older drivers.")
    if card["free"] < needs:
        return report.look("card", f"{name} has {gb(card['free'])} free, and the job needs about {gb(needs)}: it may stop for lack of memory",
                           f"{other}. Or wait, and ask again in 10 minutes. Do not stop the other programs.", better_wait=True)
    if card["busy"] > BUSY and card["programs"]:
        return report.look("card", f"{name} works for {len(card['programs'])} other programs: the job may take up to three times as long",
                           f"{other}{'. If it has to be this one' if better else '. So'} you may start: nothing breaks.")
    report.ok("card", f"{name} has {gb(card['free'])} free, about {gb(needs)} are needed" + (f"; {len(card['programs'])} other programs hold memory, and hardly compute" if card["programs"] else ""))


def _disk(report: Report, project: Path, cost: dict):
    """Room for what the run keeps and for what it needs on the way, less what an earlier start has written."""
    here = sum(f.stat().st_size for f in project.rglob("*") if f.is_file())
    free, needs = free_bytes(project), max(MARGIN * (cost["bytes"] + cost["temporary_bytes"]) - here, 0)
    says = f"{gb(free)} free at {project.parent}; the run keeps about {gb(cost['bytes'])} and needs {gb(cost['temporary_bytes'])} more while it runs"
    if free < needs:
        return report.wrong("disk", says, f"At least {gb(needs - free)} more must be free. Ask the person what may go; delete nothing yourself.")
    report.ok("disk", says)


def _physics(report: Report, gpu: int):
    """The tests against exact solutions, on the card of the job."""
    if not TESTS.is_dir():
        return report.look("physics", f"the tests are not here ({TESTS})", "Copy the engine again with scripts/sync_server.sh, or leave out --try.")
    r = subprocess.run([sys.executable, "-s", "-m", "pytest", "-q", "-p", "no:cacheprovider", str(TESTS)], capture_output=True, text=True,
                       env={**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(CODE.parents[2])})
    last = next((line for line in reversed((r.stdout + r.stderr).splitlines()) if line.strip()), "pytest said nothing")
    if r.returncode:
        return report.wrong("physics", last.strip("= "), f"This installation does not trace rays as it should. Report the output of: {sys.executable} -m pytest {TESTS}")
    report.ok("physics", f"{last.strip('= ')}, against exact solutions")
