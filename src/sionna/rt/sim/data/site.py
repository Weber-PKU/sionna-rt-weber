"""Where the site is, and which version of the code and of the site this is.

A site is the folder of one place: its scene, stations, worlds, jobs and runs. The code is kept apart from it. A site is marked
by the file .rtsite at its top, a JSON object with "site", its id, and optionally "name", the folder's name on a server, and
"scene", the current scene. It is found from the environment variable RT_SITE_ROOT, else by walking up from the current folder.

    modeling/<site>/<version>/     scenes: radio meshes in rt/ and rt_<variant>/, site.json with the outlines of the buildings
    channels/<site>/               layouts of stations, users files, and worlds/<id>/
    jobs/static/, jobs/track/      job files
"""
from __future__ import annotations

import json
import os
import re
import subprocess
from functools import lru_cache
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # sionna/rt/sim: engine, data, world, propagation


class SiteError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def _find(start: str, named: str | None) -> Path | None:
    if named:
        p = Path(named).resolve()
        if not (p / ".rtsite").exists():
            raise SiteError(f"RT_SITE_ROOT={named} has no .rtsite file")
        return p
    d = Path(start).resolve()
    return next((c for c in (d, *d.parents) if (c / ".rtsite").exists()), None)


def site_root(required: bool = True) -> Path | None:
    """The site folder: RT_SITE_ROOT, else the nearest folder at or above the current directory holding .rtsite."""
    p = _find(os.getcwd(), os.environ.get("RT_SITE_ROOT"))
    if p is None and required:
        raise SiteError("no site found: run from inside a site folder (one holding a .rtsite file) or set RT_SITE_ROOT")
    return p


def site_info() -> dict:
    return json.loads((site_root() / ".rtsite").read_text(encoding="utf-8"))


def site_id() -> str:
    return site_info()["site"]


def site_scene() -> dict:
    """The site's current scene {version, detail, clutter, rt_dir}: the "scene" of .rtsite, else the newest version folder
    of modeling/<site>/ that holds an export. The tools use it unless they are told another one."""
    info = site_info()
    sc = {"detail": "simple", "clutter": True, "rt_dir": "rt", **(info.get("scene") or {})}
    if not sc.get("version"):
        base = site_root() / "modeling" / info["site"]
        have = sorted((d for d in base.glob("*") if (d / sc["rt_dir"]).is_dir()), key=lambda d: (len(d.name), d.name))
        if not have:
            raise SiteError(f"no scene: {base} holds no <version>/{sc['rt_dir']}/ (or name one in .rtsite, \"scene\")")
        sc["version"] = have[-1].name
    return {k: sc[k] for k in ("version", "detail", "clutter", "rt_dir")}


def site_footprints(version: str | None = None, root: Path | None = None, site: str | None = None) -> dict:
    """modeling/<site>/<version>/site.json: "wings", a list of [name, kind, [[x0, x1, y0, y1, height, ...], ...]], the
    buildings as rectangles; users and stations are not placed inside them. A site without the file has none ({"wings": []})."""
    f = (root or site_root()) / "modeling" / (site or site_id()) / (version or site_scene()["version"]) / "site.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {"wings": []}


def _version(folder: Path, note: Path) -> str | None:
    """The commit written into `note` when a copy was made, else the commit of the git checkout that holds `folder`."""
    if note.exists():
        return note.read_text(encoding="utf-8").strip()
    try:
        out = subprocess.run(["git", "-C", str(folder), "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout.strip() or None


def links_files(root: Path, name: str) -> list[str]:
    """The users files of a site that have a version, channels/<site>/links_v<k>.json, relative to its folder, the newest first."""
    files = {int(m[1]): f for f in (root / "channels" / name).glob("links_v*.json") if (m := re.fullmatch(r"links_v(\d+)", f.stem))}
    return [files[k].relative_to(root).as_posix() for k in sorted(files, reverse=True)]


def engine_version() -> str | None:
    """Version of the Sionna RT that this folder belongs to, read from its source: an installed one may be another."""
    init = CODE.parent / "__init__.py"
    found = re.search(r'^__version__ = "(.+)"', init.read_text(encoding="utf-8"), re.M) if init.exists() else None
    return found[1] if found else None


def engine_suffices(oldest: str | None, engine: str | None = None) -> bool:
    """Whether an engine (by default this one) may run a job whose `sionna_rt` names `oldest`: the same upstream version and
    the same or a later weber number. A version without that number counts as 0. True if the job names none."""
    if not oldest:
        return True
    read = lambda version: re.fullmatch(r"([\w.]+)(?:\+weber\.(\d+))?", version or "")
    want, have = read(oldest), read(engine or engine_version())
    return bool(want and have) and want[1] == have[1] and int(want[2] or 0) <= int(have[2] or 0)


def code_version() -> str | None:
    """Commit of this code. scripts/sync_server.sh writes it to CODE_VERSION beside src/."""
    return _version(CODE, CODE.parents[3] / "CODE_VERSION")


def site_version() -> str | None:
    """Commit of the site folder. sync_server.sh writes it to SITE_VERSION."""
    root = site_root(required=False)
    return None if root is None else _version(root, root / "SITE_VERSION")
