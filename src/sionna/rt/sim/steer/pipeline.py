"""The process that sees one project through with nobody watching: run the job, check the run, pack it, and let the doctor judge.

actions.start() prepares the folder and starts this with `sim pipeline <project>`. What it has to know lies in the project:

    job.json          the job
    pipeline.json     how it was started: {name, site, site_root, folder, cards, tries, host, started, engine}

and this process writes there

    STATUS            one line, state and time: RUNNING, RETRYING, CHECKING, PACKING, JUDGING, then DONE with the doctor's word (SOUND,
                      ATTENTION, FAILED); or PAUSED, STOPPED, FAILED
    pipeline.log      everything that the steps print
    DOCTOR.md         what the doctor said at the end

Every step is a process of its own, which ends with this one. A run that breaks is started again and goes on where it was. While
the pipeline lives it holds pipeline.lock, so a project never has two.
"""
from __future__ import annotations

import os
import subprocess
import time
from datetime import datetime
from pathlib import Path

from ..data.exportlock import BUSY, writing
from ..data.files import read_json, write_text
from ..processes import command, tied

LOCK, RECORD, LOG = "pipeline.lock", "pipeline.json", "pipeline.log"
STARTING = "start.lock"                 # held by whoever starts a pipeline, until that is at work
FINISHED, PAUSED = 0, 75                # exit codes of a run (engine/run.py)
RETRY_S = 60


def run_folder(project: Path) -> Path | None:
    """Where the pipeline of a project puts the run; None if it was not made by one."""
    record = read_json(project / RECORD)
    return project / "runs" / record["site"] / record["name"] if record else None


def environment(record: dict) -> dict:
    """For the steps: the site of the job, and the cards by the numbers that nvidia-smi gives them."""
    env = {**os.environ, "CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": ",".join(map(str, record["cards"]))}
    env.pop("RT_SITE_ROOT", None)
    return {**env, "RT_SITE_ROOT": record["site_root"]} if record["site_root"] else env


def set_status(project: Path, words: str) -> None:
    write_text(project / "STATUS", f"{words} {datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}\n")


def work(project: Path) -> int:
    """See the project through. Returns the exit code of the process."""
    with writing(project, LOCK, tidy=False), open(project / LOG, "ab", buffering=0) as log:
        return _Pipeline(project, read_json(project / RECORD), log).work()


class _Pipeline:
    def __init__(self, project: Path, record: dict, log):
        self.project, self.run, self.record, self.log = project, run_folder(project), record, log
        self.job, self.pause = project / "job.json", self.run / "PAUSE"

    def work(self) -> int:
        code = self._run()
        if code != FINISHED:
            return code
        self.status("CHECKING")
        self.step("check", self.run)
        self.status("PACKING")
        if self.step("pack", self.project, self.job):
            self.status("FAILED packing (see pipeline.log)")
            return 1
        self.status("JUDGING")
        said = subprocess.run(command("doctor", self.project), env=tied(environment(self.record)), stdin=subprocess.DEVNULL, stdout=subprocess.PIPE,
                              stderr=self.log, encoding="utf-8").stdout.strip()
        self.note(said)
        write_text(self.project / "DOCTOR.md", f"# What the doctor says\n\nOf {datetime.now().astimezone():%Y-%m-%d %H:%M %z}, printed by `sim doctor`:\n\n```text\n{said}\n```\n")
        self.status(f"DONE {said.split(' ')[0] or 'FAILED'} (see DOCTOR.md)")
        return 0

    def _run(self) -> int:
        """The run, started again when it breaks."""
        self.status("RUNNING")
        tries = self.record["tries"]
        for k in range(1, tries + 1):
            if self.asked_to_pause():
                return PAUSED
            self.note(f"== attempt {k} {_now()}")
            code = self.step("run", self.job, self.run, "--gpu=" + ",".join(map(str, self.record["cards"])))
            if code == FINISHED:
                return code
            if code == PAUSED:
                self.status("PAUSED")
                return code
            if code == BUSY:
                self.note(f"== another process is writing {self.run}")
                self.status("FAILED another process is writing the run")
                return code
            self.note(f"== attempt {k} ended rc={128 - code if code < 0 else code}; disk: {_free(self.run)}")       # as a shell counts signals
            if k < tries:
                self.status(f"RETRYING after rc={code} (attempt {k} of {tries})")
                until = time.monotonic() + float(os.environ.get("RETRY_S", RETRY_S))
                while time.monotonic() < until and not self.pause.exists():
                    time.sleep(0.5)
        self.status(f"FAILED run did not complete after {tries} attempts (see pipeline.log)")
        return 1

    def asked_to_pause(self) -> bool:
        """While no run is there that could see it."""
        if not self.pause.exists():
            return False
        self.pause.unlink(missing_ok=True)
        self.status("PAUSED")
        return True

    def step(self, *words) -> int:
        """One command of `sim`; what it prints goes to the log."""
        return subprocess.run(command(*words), env=tied(environment(self.record)), stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log).returncode

    def status(self, words: str) -> None:
        set_status(self.project, words)
        self.note(f"== {words} {_now()}")

    def note(self, line: str) -> None:
        self.log.write((line + "\n").encode("utf-8"))


def _now() -> str:
    return f"{datetime.now().astimezone():%Y-%m-%d %H:%M:%S %z}"


def _free(folder: Path) -> str:
    from ..supervise.computer import free_bytes, gb
    return f"{gb(free_bytes(folder))} free"
