"""Where the code is and where the site is.

The tools (this folder, `rtflow/`) are kept apart from a site: the folder that holds one place's scene, worlds, job
files and runs (for example `campus_rt`). A site is marked by a `.rtsite` file at its top (JSON, at least
{"site": "<site id>"}; optional "name", the folder's name on a server, and "scene", the current scene). The tools find it from the environment variable RT_SITE_ROOT, else by
walking up from the current directory; run them from inside the site folder.

Paths inside a site follow one layout: modeling/<site>/<version>/ (scene exports), channels/<site>/ (layouts, links,
worlds), jobs/, rt_runs/ and results/.
"""
from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/: rtlib, worldgen, tools, scripts, radio_materials, docs
MATERIALS = CODE / "radio_materials"                 # the radio material library (versions), part of the tools


class SiteError(RuntimeError):
    pass


@lru_cache(maxsize=None)
def _find(start: str) -> Path | None:
    env = os.environ.get("RT_SITE_ROOT")
    if env:
        p = Path(env).resolve()
        if not (p / ".rtsite").exists():
            raise SiteError(f"RT_SITE_ROOT={env} has no .rtsite file")
        return p
    d = Path(start).resolve()
    for c in (d, *d.parents):
        if (c / ".rtsite").exists():
            return c
    return None


def site_root(required: bool = True) -> Path | None:
    """The site folder: RT_SITE_ROOT, else the nearest folder at or above the current directory holding .rtsite."""
    p = _find(os.getcwd())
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


def site_footprints(version: str | None = None) -> dict:
    """modeling/<site>/<version>/site.json: "wings", a list of [name, kind, [[x0, x1, y0, y1, height, ...], ...]], the
    buildings as rectangles; users are not placed inside them. A site without the file has none ({"wings": []})."""
    f = site_root() / "modeling" / site_id() / (version or site_scene()["version"]) / "site.json"
    if not f.exists():
        print(f"note: no {f}; user points inside buildings are not excluded")
        return {"wings": []}
    return json.loads(f.read_text(encoding="utf-8"))


def code_version() -> str | None:
    """CODE_VERSION written by scripts/sync_server.sh on a server copy, else the git commit of this checkout."""
    f = CODE / "CODE_VERSION"
    if f.exists():
        return f.read_text().strip()
    try:
        import subprocess
        out = subprocess.run(["git", "-C", str(CODE), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None


def site_version() -> str | None:
    """SITE_VERSION written by scripts/sync_server.sh on a server copy, else the git commit of the site folder."""
    root = site_root(required=False)
    if root is None:
        return None
    f = root / "SITE_VERSION"
    if f.exists():
        return f.read_text().strip()
    try:
        import subprocess
        out = subprocess.run(["git", "-C", str(root), "rev-parse", "--short", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip() or None
    except Exception:  # noqa: BLE001
        return None
