"""Export a world as one portable HTML file. No runtime network or asset reads."""
from datetime import date
from itertools import count
import json
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from rtlib.layout import load_layout
from rtlib.scene import read_ply
from rtlib.paths import site_footprints, site_id
from . import ROOT, STEP_MS, World
from .check import FIXTURE, base_scene, scene_folder

KINDS = ("pedestrian", "standing", "cyclist", "car")


def _trees(scene):
    """Locate the trunk tops in the scene's export (none without tree_wood), ignoring branches and benches."""
    file = scene_folder() / base_scene(scene) / "simple/tree_wood.ply"
    if not file.exists():
        return []
    v, f = read_ply(file)
    t = v[f]
    caps = t[(t[:, :, 2].min(1) > 1.8) & (np.ptp(t[:, :, 2], axis=1) == 0)]
    xy = np.unique(caps[:, :, :2].reshape(-1, 2), axis=0)
    tree = cKDTree(xy)
    n, labels = connected_components(tree.sparse_distance_matrix(tree, .15, output_type="coo_matrix"))
    return [xy[labels == i].mean(0).round(2).tolist() for i in range(n)]


def _track(world, agent):
    """Each knot stores x, y, yaw and their time derivatives. Collapse only affine tracks."""
    z = world.traj
    i = agent["id"]
    start, end = agent["appearance_ms"], agent["departure_ms"]
    active = slice(start // STEP_MS, end // STEP_MS + 1)
    if not z["present"][active, i].all():
        raise ValueError(f"presence gap in agent {i}")
    q = np.column_stack((z["position"][active, i, :2], z["yaw"][active, i]))
    v = np.column_stack((z["velocity"][active, i, :2], z["yaw_rate"][active, i]))
    seconds = (world.time_ms[active, None]-start)/1000
    if np.max(abs(v-v[0])) < 1e-9 and np.max(abs(q-q[0]-seconds*v[0])) < 1e-9:
        q, v = q[[0, -1]], v[[0, -1]]
    return [KINDS.index(agent["class"]), agent["carries_ue"], start, end, np.column_stack((q, v)).tolist()]


def _payload(world, name):
    layout = load_layout(version=None)
    ua = layout["user_area"]
    site = site_footprints()
    panels = []
    if world.meta["scene"] == FIXTURE:
        fixture = ROOT/"channels"/site_id()/"probes_shelter_v1.json"
        panels = json.loads(fixture.read_text(encoding="utf-8"))["fixture"]["quads"]
    return dict(name=name, duration=world.duration_ms, agents=[_track(world, a) for a in world.agents],
                roads=ua["roads"], sidewalk=ua["sidewalk_width_m"], bounds=ua["modelled_area"],
                wings=[r[:5] for _, _, wings in site["wings"] for r in wings],
                trees=_trees(world.meta["scene"]), panels=panels, bs=[[b["name"], *b["position"]] for b in layout["base_stations"]])


def _suffix(index):
    suffix = ""
    while index:
        index, letter = divmod(index-1, 26)
        suffix = chr(97+letter)+suffix
    return suffix


def write_replay(data, name=None):
    """Read the saved agents.json and traj.npz without changing them, return the dated HTML path."""
    data = Path(data)
    name = name or (data.parent.name if data.name == "data" else data.name)
    if not name or Path(name).name != name:
        raise ValueError("expected a world name without directory components")
    payload = _payload(World(data), name)
    text = json.dumps(payload, allow_nan=False, separators=(",", ":")).replace("<", r"\u003c")
    template = Path(__file__).with_name("replay.html").read_text(encoding="utf-8")
    content = template.replace("__DATA__", text).encode("utf-8")
    stamp = date.today().strftime("%y%m%d")
    for index in count():
        dest = data/f"{name}_{stamp}{_suffix(index)}.html"
        try:
            with dest.open("xb") as f:
                f.write(content)
            return dest
        except FileExistsError:
            if dest.read_bytes() == content:
                return dest
