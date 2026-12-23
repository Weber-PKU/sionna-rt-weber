"""A copy of a project that may be given to the public: without the names of computers and people and without the places of files.

    public_copy("projects/my_run", "public/my_run")

The records of a project say on which computer and in which folder everything was made. The copy leaves that out, and the log of
the server as well. Then every file is searched, names and contents, for whatever still tells it. The copy gets its name only if
nothing is found, so a folder of that name is always a clean one. It is the same run: what was exported from the one belongs to
the other.
"""
from __future__ import annotations

import getpass
import re
import shutil
import socket
from pathlib import Path

import numpy as np

from .check import summary
from .files import read_json, write_json, write_text
from .run import Run

LEFT_OUT = ("STATUS", "pipeline.json", "pipeline.log", "DOCTOR.md")
PATHS = re.compile(rb"(?<![A-Za-z0-9])[A-Za-z]:(\\\\?|/)(?!/)[\w.-]+|(?<![\w./>)}\]-])/(home|root|Users|data\d*|mnt|srv|scratch)/[\w.-]+", re.I)
ADDRESSES = re.compile(rb"[\w.+-]+@[\w-]+\.[a-z]{2,}|\b(10|172|192)\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", re.I)
OURS = re.compile(rb"sionna[-_]rt[-_]weber|\+weber\.\d+", re.I)                    # public names of this build, which hold the name of a user
TEXTS_OF_OURS = ("code/", "rtlib/", "docs/")              # published anyway; what is a user name elsewhere may be an author's or the build's there
COMMON = {"ubuntu", "debian", "localhost", "server", "desktop", "root", "user", "admin"}               # as names of computers and users they tell nothing
BINARY = {".npz", ".npy", ".ply", ".glb", ".pt", ".jpg", ".png"}


class NotClean(ValueError):
    """The copy would still tell something private; the message says where."""


def public_copy(project, out) -> dict:
    """Copy a sound project to `out` without what is private. Returns its record; NotClean if a search of the copy finds any."""
    from .project import ProjectError, project_problems, renew
    project, out = Path(project), Path(out)
    problems = project_problems(project)
    if problems:
        raise ProjectError(f"{project} is not sound: {problems[0]}")
    if out.exists():
        raise ProjectError(f"{out} exists")
    (hosts, people), stage = private_words(project), out.with_name(out.name + ".unfinished")
    shutil.rmtree(stage, ignore_errors=True)
    try:
        shutil.copytree(project, stage, ignore=shutil.ignore_patterns(*LEFT_OUT, "*.lock", "*.new", "__pycache__"), symlinks=True)
        _clean(stage)
        record = renew(stage, public=True)
        found = search(stage, hosts, people)
        if found:
            raise NotClean("the copy would tell: " + "; ".join(f"{what} in {where}" for where, what in found[:10]))
        problems = project_problems(stage)
        if problems:
            raise ProjectError(f"the copy is not sound: {problems[0]}")
        stage.rename(out)
    finally:
        shutil.rmtree(stage, ignore_errors=True)
    return record


def _without(file: Path, *names):
    """Take fields, at any depth, out of a JSON file."""
    def cut(x):
        if isinstance(x, dict):
            return {k: cut(v) for k, v in x.items() if k not in names}
        return [cut(v) for v in x] if isinstance(x, list) else x
    if file.exists():
        write_json(file, cut(read_json(file)))


def _clean(project: Path):
    """Take the names of computers and places out of the records of a run and its exports."""
    folder, = [f.parent for f in project.glob("runs/*/*/run.json")]
    for file in (folder / "run.json", folder / "meta.json", *project.glob("exports/*/export.json")):
        _without(file, "host", "cuda_visible_devices")
    for file in (folder / "job.json", project / "job.json", *project.glob("exports/*/request.json")):
        _without(file, "server_alias")
    for file in project.glob("exports/*/export.log"):
        file.unlink()
    check = folder / "check" / "check.json"
    if check.exists():
        write_text(folder / "check" / "SUMMARY.md", summary(read_json(check), Run.open(folder)))


def private_words(project: Path) -> tuple[set[str], set[str]]:
    """The names of the computers in the records of a project, and those of people, to which this computer and its user are counted."""
    hosts, people, folder = set(), {getpass.getuser(), socket.gethostname()}, next(project.glob("runs/*/*/run.json")).parent
    records = [read_json(f, {}) for f in (folder / "run.json", folder / "meta.json", project / "PROVENANCE.json", *project.glob("exports/*/export.json"))]
    look = [(None, r) for r in records]
    while look:
        key, x = look.pop()
        if isinstance(x, (dict, list)):
            look += list(x.items()) if isinstance(x, dict) else [(key, v) for v in x]
        elif isinstance(x, str):
            if key in ("host", "alias", "server_alias"):
                hosts.add(x)
            people |= {m[1] for m in re.finditer(r"(?:/home/|[/\\]Users[/\\])([^/\\]+)", x)}
    telling = lambda words: {w for w in words if w and len(w) > 2 and w.lower() not in COMMON}
    return telling({h for h in hosts if h.lower() not in {p.lower() for p in people}}), telling(people)


def search(folder, hosts, people=()) -> list[tuple[str, str]]:
    """[(file, what it tells)]: names of computers and people, places of files, addresses, and links that lead elsewhere."""
    any_of = lambda words: re.compile(b"|".join(rb"(?<![A-Za-z0-9])" + re.escape(w.encode()) + rb"(?![A-Za-z0-9])" for w in sorted(words)) or rb"(?!)", re.I)
    hosts, people, found = any_of(hosts), any_of(people), []
    for f in sorted(Path(folder).rglob("*")):
        name = f.relative_to(folder).as_posix()
        if f.is_symlink():
            found.append((name, "a link to another place"))
        elif f.is_file():
            patterns = (hosts, PATHS, ADDRESSES, *(() if name.startswith(TEXTS_OF_OURS) else (people,)))
            for blob in (name.encode(), *_texts(f)):
                blob = OURS.sub(b"", blob)
                found += [(name, m[0].decode(errors="replace")) for p in patterns for m in [p.search(blob)] if m]
    return found


def _is_text(archive, member: str) -> bool:
    """Whether an array in an .npz file holds texts. Its header says so; reading all the numbers would take minutes."""
    with archive.open(member) as f:
        read = np.lib.format.read_array_header_1_0 if np.lib.format.read_magic(f) == (1, 0) else np.lib.format.read_array_header_2_0
        return read(f)[2].kind in "US"


def _texts(file: Path):
    """What can be read in a file as text. Of files of numbers only their headers and texts: among gigabytes of numbers every short
    word occurs by chance. Nothing is read of pictures, .npy and .pt files."""
    if file.suffix not in BINARY:
        yield file.read_bytes()
    elif file.suffix == ".npz":
        with np.load(file) as z:
            yield " ".join(z.files).encode()
            for k in z.files:
                if _is_text(z.zip, f"{k}.npy"):
                    yield " ".join(map(str, np.ravel(z[k]))).encode()
    elif file.suffix == ".ply":
        with open(file, "rb") as f:
            yield f.read(1 << 16).split(b"end_header")[0]
    elif file.suffix == ".glb":
        with open(file, "rb") as f:
            head = f.read(20)
            yield f.read(int.from_bytes(head[12:16], "little"))
