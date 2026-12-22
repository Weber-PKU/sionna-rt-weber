"""Read a generated world without importing a solver or a geometry package."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

STEP_MS_DEFAULT = 10


def __getattr__(name):
    """ROOT (the site), WORLDS (channels/<site>/worlds) and ASSETS (modeling/<site>/agents/v01) of the current site
    (rtlib.paths), resolved when first used."""
    from rtlib.paths import site_id, site_root
    if name == "ROOT":
        return site_root()
    if name == "WORLDS":
        return site_root() / f"channels/{site_id()}/worlds"
    if name == "ASSETS":
        return site_root() / f"modeling/{site_id()}/agents/v01"
    raise AttributeError(name)


STEP_MS = 10
DT = STEP_MS / 1000


@dataclass
class Pose:
    position: np.ndarray
    yaw: np.ndarray
    velocity: np.ndarray
    yaw_rate: np.ndarray
    present: np.ndarray


@dataclass
class Receivers:
    position: np.ndarray
    velocity: np.ndarray
    orientation: np.ndarray
    present: np.ndarray


def _hermite(p, v, i, u):
    # u is dimensionless, v is per second. Subtract first to preserve small displacements.
    delta = p[i+1]-p[i]
    c = DT*v[i]
    b = 3*delta-2*c-DT*v[i+1]
    a = c+DT*v[i+1]-2*delta
    return p[i]+u*(c+u*(b+u*a)), (c+u*(2*b+3*u*a))/DT


class World:
    """All agents and UEs in ID order. The input time in ms, whole or not, is a scalar or an array."""
    kind = "generated"

    def __init__(self, data, policy="random", parts=None):
        """parts: the agent parts (as agent_parts() returns them) when the site's assets are not at hand, e.g. from a
        run's own copy (tools/track_common.py run_world)."""
        self.policy = policy
        self.parts = parts
        path = Path(data)
        self.meta = json.loads((path/"agents.json").read_text(encoding="utf-8"))
        self.agents, self.ues = self.meta["agents"], self.meta["ues"]
        self.carriers = np.array([ue["agent_id"] for ue in self.ues], dtype=int)
        self.mounts = np.array([self.agents[k]["ue_mount_m"] for k in self.carriers]).reshape(-1, 3)
        self.fixed = np.array([np.random.default_rng(1000+ue["ue_seed"]).uniform(-np.pi/2, np.pi/2, 3)
                               for ue in self.ues]).reshape(-1, 3)
        with np.load(path/"traj.npz", allow_pickle=False) as z:
            self.traj = dict(z)
        self.time_ms = self.traj["time_ms"]
        self.duration_ms = int(self.time_ms[-1])

    def pose(self, t_ms):
        t = np.asarray(t_ms)
        if t.dtype.kind not in "iuf" or not np.all((t >= 0) & (t <= self.duration_ms)):
            raise ValueError(f"expected milliseconds within the world, 0 to {self.duration_ms}")
        tick, remainder = np.divmod(t, STEP_MS)
        tick = tick.astype(np.int64)
        i = np.minimum(tick, len(self.time_ms)-2)
        u = ((t-i*STEP_MS)/STEP_MS)[..., None]
        z = self.traj
        p, v = _hermite(z["position"], z["velocity"], i, u[..., None])
        y, w = _hermite(z["yaw"], z["yaw_rate"], i, u)
        present = z["present"][tick] & ((remainder == 0)[..., None] | z["present"][i+1])
        return Pose(p, y, v, w, present)

    def ue(self, t_ms, policy=None):
        if policy is None:
            policy = self.policy
        a = self.pose(t_ms)
        k = self.carriers
        y, w = a.yaw[..., k], a.yaw_rate[..., k]
        x0, y0, z0 = self.mounts.T
        x = x0*np.cos(y)-y0*np.sin(y)
        dy = x0*np.sin(y)+y0*np.cos(y)
        zero = np.zeros_like(x)
        p = a.position[..., k, :]+np.stack([x, dy, zero+z0], -1)
        v = a.velocity[..., k, :]+np.stack([-w*dy, w*x, zero], -1)
        if policy in ("fixed", "random"):
            o = np.broadcast_to(self.fixed, p.shape)
        elif policy == "heading":
            o = np.stack([y, zero, zero], -1)
        else:
            raise ValueError("orientation policy must be random or heading")
        return Receivers(p, v, o, a.present[..., k])


    def ue_ids(self):
        return [u["id"] for u in self.ues]

    def ue_state(self, tick):
        s = self.ue(tick)
        mask = s.present
        return np.flatnonzero(mask).tolist(), s.position[mask], s.velocity[mask], s.orientation[mask]

    def agent_parts(self):
        if self.parts is not None:
            return self.parts
        assets = json.loads((__getattr__("ASSETS")/"assets.json").read_text())["assets"]
        return [dict(agent=a["id"], part=p["name"], name=f"agent{a['id']}__{p['name']}",
                     entry=p["material"], ply=str(__getattr__("ASSETS")/p["ply"]), aabb_center_m=p["aabb_center_m"])
                for a in self.agents for p in assets[a["asset_id"]]["parts"]]

    def describe(self):
        return {**self.meta, "kind": self.kind, "ue_orientation": self.policy,
                "ues": [{**ue, "carrier": ue["agent_id"]} for ue in self.ues]}


def load_world(world_id, policy="random"):
    return World(__getattr__("WORLDS")/world_id/"data", policy)
