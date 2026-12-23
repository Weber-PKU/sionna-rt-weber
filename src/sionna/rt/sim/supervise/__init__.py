"""Whether all is well with a simulation, and how to hand it to somebody who watches it.

    judge(path)       the report of `sim doctor` on a job file, a project or a run folder: one of five words, and what to do next
    brief(job, ...)   the page of `sim brief`: what an AI agent has to know to see a job through

    report.py         the five words, the points behind them, and how they are printed
    computer.py       what this computer has: cards, packages, room on the disk
    before.py         can this job start here now?
    during.py         is this run under way, and if not, why?
    after.py          is this finished run whole and right?
    agent.py          the page for an agent

The doctor judges and changes nothing; whoever reads it acts. So there is one place that knows what "well" means, for people,
for the pipeline (sim/steer), for the viewer and for agents alike.
"""
from .report import Report


def judge(path, gpu=0, projects="~/rt_projects", trying: bool = False) -> Report:
    """The report on `path`: a job file, a project, or the folder of a run.

    gpu        the card on which a job is to run, as nvidia-smi counts, or a list of them
    projects   the folder in which the project of a job will be made
    trying     also run the physics tests of this installation (a job only)"""
    from pathlib import Path

    from . import before, during
    path = Path(path)
    if path.is_file():
        return before.judge_job(path, [gpu] if isinstance(gpu, int) else list(gpu), Path(projects).expanduser(), trying)
    return during.judge_folder(path)


def brief(job_file, server: str | None = None, gpu=0, projects: str = "~/rt_projects", here: bool = False, remote: str = "") -> str:
    """The page for an AI agent that is to see the job in `job_file` through, in Markdown.

    server     the computer that runs it, as ssh knows it; or here=True: this one
    gpu        the card, as nvidia-smi counts, or a list of them
    projects   the folder for the project, on the computer that runs it
    remote     the folder on the server that holds the engine and the site, if it is not the home (REMOTE of scripts/sync_server.sh)"""
    from .agent import page
    return page(job_file, server, gpu, projects, here, remote)
