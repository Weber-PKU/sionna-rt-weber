"""A generated world as one HTML page to watch: every body moving through the plan of the site. The page needs no network."""
from __future__ import annotations

import json
from datetime import date
from itertools import count
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ...data.site import site_footprints, site_root, site_scene
from ..generated import STEP_MS, GeneratedWorld
from ..layout import load_layout
from ..mesh import read_ply
from ..scene import version_folder
from .clearance import TOP

KINDS = ("pedestrian", "standing", "cyclist", "car")              # in the order the page knows them


def write_replay(data, name: str | None = None, fixture: str | None = None) -> Path:
    """Write <name>_<yymmdd>.html into `data`, the folder of a world's two files, and return its path; a page of the same
    day with other content is kept. fixture: a file of the site whose panels are drawn too."""
    data = Path(data)
    name = name or (data.parent.name if data.name == "data" else data.name)
    if not name or Path(name).name != name:
        raise ValueError("expected a world name without directory components")
    payload = json.dumps(_payload(GeneratedWorld(data), name, fixture), allow_nan=False, separators=(",", ":"))
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    return _save_beside_older(data, f"{name}_{date.today():%y%m%d}",
                              template.replace("__DATA__", payload.replace("<", r"\u003c")).encode("utf-8"))


def _save_beside_older(folder: Path, stem: str, content: bytes) -> Path:
    for k in count():
        file = folder / f"{stem}{_letters(k)}.html"
        if not file.exists():
            file.write_bytes(content)
        if file.read_bytes() == content:
            return file


def _letters(k: int) -> str:
    """0, 1, 2, ... as "", "a", "b", ..., "z", "aa", ..."""
    out = ""
    while k:
        k, letter = divmod(k - 1, 26)
        out = chr(97 + letter) + out
    return out


def _payload(world: GeneratedWorld, name: str, fixture: str | None) -> dict:
    layout = load_layout()
    area = layout["user_area"]
    panels = json.loads((site_root() / fixture).read_text(encoding="utf-8"))["fixture"]["quads"] if fixture else []
    return dict(name=name, duration=world.duration_ms, agents=[_track(world, a) for a in world.agents],
                roads=area["roads"], sidewalk=area["sidewalk_width_m"], bounds=area["modelled_area"],
                wings=[w[:5] for _, _, wings in site_footprints()["wings"] for w in wings], trees=_trees(world.meta),
                panels=panels, bs=[[b["name"], *b["position"]] for b in layout["base_stations"]])


def _track(world: GeneratedWorld, agent: dict) -> list:
    """[kind, carries a user, from ms, to ms, knots]; a knot is x, y, yaw and their rates. Uniform motion needs two knots."""
    z, i = world.traj, agent["id"]
    start, end = agent["appearance_ms"], agent["departure_ms"]
    when = slice(start // STEP_MS, end // STEP_MS + 1)
    if not z["present"][when, i].all():
        raise ValueError(f"presence gap in agent {i}")
    q = np.column_stack((z["position"][when, i, :2], z["yaw"][when, i]))
    v = np.column_stack((z["velocity"][when, i, :2], z["yaw_rate"][when, i]))
    seconds = (z["time_ms"][when, None] - start) / 1000
    if np.max(abs(v - v[0])) < 1e-9 and np.max(abs(q - q[0] - seconds * v[0])) < 1e-9:
        q, v = q[[0, -1]], v[[0, -1]]
    return [KINDS.index(agent["class"]), agent["carries_ue"], start, end, np.column_stack((q, v)).tolist()]


def _trees(meta: dict) -> list:
    """Where the trunks stand in the simple mesh of the scene that a world was made for."""
    version = version_folder({"version": meta.get("scene_version") or site_scene()["version"]})
    file = version / meta["scene"] / "simple/tree_wood.ply"
    return [xy.round(2).tolist() for xy in trunks(*read_ply(file))] if file.exists() else []


def trunks(v: np.ndarray, f: np.ndarray) -> list[np.ndarray]:
    """[x, y] of every trunk of a mesh: the centre of the horizontal lid on its top. Triangles that share corners are one lid."""
    lids = f[(v[f][:, :, 2].min(1) > TOP) & (np.ptp(v[f][:, :, 2], axis=1) == 0)]
    used, corner = np.unique(lids, return_inverse=True)
    a, b, c = corner.reshape(-1, 3).T
    n, tree = connected_components(coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, c])), shape=(len(used),) * 2), directed=False)
    return sorted((v[used[tree == i], :2].mean(0) for i in range(n)), key=tuple)
