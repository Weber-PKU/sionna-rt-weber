"""The short way in: a job in, a run out.

    from sionna.rt.sim import Job, Simulation

    job = Job.new_still("first", scene={"file": "simple_street_canyon"}, users=[[10, 3, 1.5]],
                        stations=[{"name": "A", "position": [-33, 11, 32], "azimuth_deg": 0, "downtilt_deg": 20}])
    run = Simulation(job).run("runs/first")
    H = run.channel(link=0)                                       # [frequency, user port, station port]

Still and moving scenes work alike; the job says which it is. For the pieces underneath see sim.engine and sim.data.
"""
from __future__ import annotations

import tempfile
from pathlib import Path

from .data.jobspec import Job
from .data.run import Run

RAYS = 64_000_000                     # of a trial: a quarter of the production setting, one instant in a few seconds


class Paused(RuntimeError):
    """The run was asked to pause (a file PAUSE in its folder). It goes on when it is started again."""


class Simulation:
    """What a job will do and take, trying it at one instant, and running it."""

    def __init__(self, job: Job | dict | str | Path):
        """job: a Job, its fields, or the path of a job file. JobError names every mistake in it."""
        self.job = job if isinstance(job, Job) else Job(job) if isinstance(job, dict) else Job.load(job)
        self.job.check()
        self._trials = None

    def estimate(self, cards: int = 1) -> dict:
        """Hours and disk on so many graphics cards, and which steps take them."""
        return self.job.estimate(cards)

    def risks(self) -> list[str]:
        """Settings that run but give a result to be careful with, a sentence each."""
        return self.job.risks()

    def run(self, folder, cards: list[int] | None = None) -> Run:
        """Run the job into `folder` and open the result.

        A run of the same job that was stopped there goes on where it was; a finished one is opened at once, so a script
        that runs and then analyses can be started again. A folder with a run of another job is refused. The run takes
        the time that estimate() says; summary.log in the folder tells how far it is.

        cards: graphics cards by the numbers of nvidia-smi, for example [0, 1]; the result does not depend on them. Left out,
        it is the one that this process uses."""
        from .engine.run import PAUSED, run_job
        if run_job(self.job, folder, cards) == PAUSED:
            raise Paused(f"{folder} is paused; run it again to go on")
        return Run.open(folder)

    def instant(self, t_ms: float = 0, links: list | None = None, rays: int = RAYS) -> Run:
        """One instant of the job as a still run, in a few seconds; the scene stays loaded for the next call.

        links: [[station, user], ...], by default all of them. The run lies in a temporary folder: use it before this
        Simulation is gone. run.info["missing_share"] tells what share of a link's power one launch misses, at worst."""
        if self._trials is None:
            from .engine.trial import Trials
            self._folder = tempfile.TemporaryDirectory(prefix="sionna_instant_", ignore_cleanup_errors=True)
            self._trials = Trials(Path(self._folder.name))
        answer = self._trials.answer({"job": self.job.fields, "t_ms": t_ms, "rays": rays, "links": links or self._all_links(t_ms)})
        if not answer["ok"]:
            raise RuntimeError(answer["error"])
        run = Run.open(answer["run"])
        run.info["missing_share"] = answer["missing_share"]
        return run

    def _all_links(self, t_ms: float) -> list:
        """[station, user] of every link, the users named as a trial names them (engine/trial.py)."""
        if not self.job.moving:
            links = self.job.links()
            place = {user: k for k, user in enumerate(dict.fromkeys(l["ue"] for l in links))}
            return [[l["station"], place[l["ue"]]] for l in links]
        from .world.world import load_world
        wanted, there = self.job["ues"], load_world(self.job["world"]).ue_state(t_ms)[0]
        return [[s["name"], int(u)] for s in self.job.stations() for u in there if wanted is None or int(u) in wanted]
