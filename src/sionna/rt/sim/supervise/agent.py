"""The page for an AI agent that is to see a job through: every command complete, and what to do on each word of the doctor.

It is filled in from the job, so nobody has to know the names of folders. A person can read it first, and it is short for that reason.
"""
from __future__ import annotations

import os
import shlex
from pathlib import Path

from ..data.files import read_json
from ..data.jobspec import Job
from ..data.site import CODE
from ..engine.progress import duration
from .computer import gb

ENGINE = "sionna-rt-weber"              # its folder on a server (scripts/sync_server.sh)
REPOSITORY = CODE.parents[3]
WINDOWS = os.name == "nt"

PAGE = """# Supervise this simulation

**Job** `{name}`: {size}. It takes about {time} on {cards} of its own and keeps {keeps}.{note}
**Where** {where}. Run all commands in {shell}, from `{folder}`.

**Your task:** start this job, see it through, and bring back a finished project. A command called the *doctor* says how things stand: one word in its first line, then the reasons, and after `->` what to do. The doctor judges, you act.

## 1. Prepare

{prepare}

- READY: go on with step 2.
- ATTENTION: do what it says. If it says that you may start, go on with step 2. If it names another card, use that number in place of {gpu} after `--gpu`, above and in step 2.
- RUNNING: the job was started before. Go on with step 3.
- FAILED: stop, and report what it says.

## 2. Start

{start}

It says that the job has started, and returns at once. The job does not need you or your connection from here on. If it says why not instead, treat that like the doctor's word above.

## 3. Watch

Look after 2 minutes, and then as often as the doctor says:

{watch}

- RUNNING: wait. Write to nobody.
- No answer, because the connection fails: try again in 5 minutes. The job goes on without it.
- ATTENTION: do what it says, once. If the same point comes three times in a row, tell the person, and go on watching. If its first line says *finished*, go on with step 4.
- FAILED: do what it says. Mostly that is step 2 once more: the job goes on where it was and repeats nothing. If it fails a third time, stop and report.
- SOUND: go on with step 4.

{fetch}

## 5. Report

At most ten lines: the doctor's word, the time taken and the size, what went wrong on the way, what you did besides waiting, and what stands out in the doctor's table of links.

## Rules

- Other people use this computer. Never stop, slow down or remove anything that is not this job.
- Change nothing: not the job, not the scene, not the engine. If a result looks odd, say so, and do not repair it.
- Never delete the folder of the project. The command of step 2 may always be given again.
- Ask the person if the card or the disk stays full, if a check fails, or if you would need a command that is not on this page.
"""

FETCH = """## 4. Fetch

{command}

The project comes to `{place}`, and the doctor looks at it there once more. It must say the same word as before."""

NOTHING_TO_FETCH = """## 4. Look once more

The project is `{place}`, on this computer. Nothing has to be fetched."""


def page(job_file, server: str | None = None, gpu=0, projects: str = "~/rt_projects", here: bool = False, remote: str = "") -> str:
    """The page for the job in `job_file` (supervise.brief)."""
    if bool(server) == here:
        raise ValueError("say where the job is to run: --server NAME, or --here")
    job, gpu = Job.load(job_file), str(gpu) if isinstance(gpu, int) else ",".join(map(str, gpu))
    if server and job["scene.file"]:
        raise ValueError("a job on a scene of Sionna has no site to copy to a server: run it with --here on that computer")
    projects, folder = projects.rstrip("/") or "/", Path.cwd() if job["scene.file"] else job.root.resolve()
    project, at = f"{projects}/{job['name']}", _Commands(server, remote.strip("/"), folder)
    file = at.job(Path(job_file).resolve(), job)
    prepare = ([f"REMOTE={at.quoted(remote)} " * bool(remote) + f"bash {at.script('sync_server.sh', local=True)} {server}",
                f"scp {at.quoted(at.local(Path(job_file)))} {server}:{at.site}/{file}"] if server else [])
    prepare.append(at.there(f"{at.sim} doctor {file} --gpu {gpu} --projects {_folder(projects)}", in_site=True))
    start = at.there(f"{at.sim} start {file} --gpu {gpu} --projects {_folder(projects)}", in_site=True)
    place = f"{Path(os.environ.get('RT_PROJECTS') or folder.parent / 'rt_projects').as_posix()}/{job['name']}"
    quoted = "'" + project.replace("'", "'\\''") + "'"                  # also where it need not be: a bare ~ would become the home of this computer
    fetch = FETCH.format(command=_block(f"bash {at.script('fetch_project.sh', local=True)} {server} {quoted}"), place=place) if server else NOTHING_TO_FETCH.format(place=project)
    cost, note = job.estimate(gpu.count(",") + 1), " ".join((job["note"] or "").split())
    return PAGE.format(name=job["name"], gpu=gpu, cards="cards" if "," in gpu else "a card", size=_size(job, cost), time=duration(cost["seconds"]), keeps=gb(cost["bytes"]), note=f" What it is for: {note}" if note else "",
                       where=f"Server `{server}`, card{'s' * (',' in gpu)} {gpu}, project `{project}` there" if server else f"This computer, card{'s' * (',' in gpu)} {gpu}, project `{project}`",
                       shell="Git Bash" if WINDOWS else "Bash", folder=folder.as_posix(), prepare=_block(*prepare), start=_block(start),
                       watch=_block(at.there(f"{at.sim} doctor {_folder(project)}")), fetch=fetch)


def _folder(path: str) -> str:
    """A folder as a shell takes it, also with spaces in its name; a ~ at its start still means the home."""
    return "~/" + shlex.quote(path[2:]) if path.startswith("~/") and path[2:] else path if path == "~" else shlex.quote(path)


def _block(*lines: str) -> str:
    return "\n".join(("```bash", *lines, "```"))


def _size(job: Job, cost: dict) -> str:
    links = f"{cost['stations']} stations x {cost['users']} users = {cost['stations'] * cost['users']} links"
    return f"{(job['window.stop_ms'] - job['window.start_ms']) / 1000:g} s of a moving scene, {links}" if job.moving else f"a still scene, {links}"


class _Commands:
    """How the commands reach the computer that runs the job, and what the folders are called there."""

    def __init__(self, server: str | None, remote: str, folder: Path):
        self.server, self.folder = server, folder
        below = f"~/{remote}/" if remote else "~/"
        self.engine = f"{below}{ENGINE}" if server else REPOSITORY.as_posix()
        self.site = f"{below}{_name_of(folder)}"[2:] if server else folder.as_posix()
        self.sim = self.script("sim")

    def quoted(self, text: str) -> str:
        return shlex.quote(text)

    def script(self, name: str, local: bool = False) -> str:
        """The path of one of the scripts, on the computer that runs the job or on this one."""
        return self.quoted(f"{REPOSITORY.as_posix()}/scripts/{name}") if local or not self.server else f"{self.engine}/scripts/{name}"

    def local(self, file: Path) -> str:
        """A file on this computer, as seen from the site folder."""
        file = file.resolve()
        return file.relative_to(self.folder).as_posix() if file.is_relative_to(self.folder) else file.as_posix()

    def job(self, file: Path, job: Job) -> str:
        """The job file as the computer that runs it knows it: a file from elsewhere is copied to the jobs of the site."""
        inside = not self.server or file.is_relative_to(self.folder)
        return self.local(file) if inside else f"jobs/{'track' if job.moving else 'static'}/{file.name}"

    def there(self, command: str, in_site: bool = False) -> str:
        """The command as it is typed here to be run on the computer of the job."""
        if not self.server:
            return command
        return f"ssh {self.server} {self.quoted(f'cd ~/{self.site} && {command}' if in_site else command)}"


def _name_of(folder: Path) -> str:
    """The folder of a site on a server, as scripts/sync_server.sh names it."""
    about = read_json(folder / ".rtsite")
    return about.get("name", about["site"])
