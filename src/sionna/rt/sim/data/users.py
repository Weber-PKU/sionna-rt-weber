"""Where the bodies and users of a run are at any time, read from the run's own copy of its world.

A generated world is stored as agents.json (who there is) and traj.npz (each body's position, velocity, yaw and yaw rate
every STEP_MS). Between two entries a cubic Hermite curve meets both positions and both velocities, so any time may be asked
for, whole milliseconds or not. A user is carried by a body, at a fixed offset (`ue_mount_m`) that turns with it. Its antenna
points in a random direction drawn once per user ("random") or along the body's heading ("heading").

    Trajectories    a generated world: pose() of the bodies, users() of the users
    users_of_run()  the users of any stored run as a function of time
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

STEP_MS = 10


@dataclass
class Users:
    """The users present at one time, one row each, in the order of their ids."""
    ids: list
    position: np.ndarray            # [n, 3] m
    velocity: np.ndarray            # [n, 3] m/s
    orientation: np.ndarray         # [n, 3] yaw, pitch, roll in rad

    def row(self, ue: int) -> int | None:
        """Row of a user, None if it is not present."""
        return self.ids.index(ue) if ue in self.ids else None


@dataclass
class Pose:
    """The bodies at one time or several: arrays [..., body(, 3)]."""
    position: np.ndarray
    yaw: np.ndarray
    velocity: np.ndarray
    yaw_rate: np.ndarray
    present: np.ndarray


def random_orientation(seed: int) -> np.ndarray:
    """The orientation of a user's antenna under the policy "random": each angle uniform within 90 degrees either way."""
    return np.random.default_rng(1000 + int(seed)).uniform(-np.pi / 2, np.pi / 2, 3)


class Trajectories:
    """The bodies and users of a generated world, from the folder that holds agents.json and traj.npz."""

    def __init__(self, folder, orientation: str = "random"):
        if orientation not in ("random", "fixed", "heading"):
            raise ValueError(f"user orientation must be random or heading, not {orientation!r}")
        self.orientation = orientation
        self.meta = json.loads((Path(folder) / "agents.json").read_text(encoding="utf-8"))
        self.agents, self.ues = self.meta["agents"], self.meta["ues"]
        self.carrier = np.array([u["agent_id"] for u in self.ues], int)
        self.mount = np.array([self.agents[k]["ue_mount_m"] for k in self.carrier], float).reshape(-1, 3)
        self.fixed = np.array([random_orientation(u["ue_seed"]) for u in self.ues]).reshape(-1, 3)
        with np.load(Path(folder) / "traj.npz", allow_pickle=False) as z:
            self.traj = dict(z)
        self.duration_ms = int(self.traj["time_ms"][-1])

    def pose(self, t_ms) -> Pose:
        """The bodies at t_ms, a time or an array of times within the world."""
        t = np.asarray(t_ms)
        if t.dtype.kind not in "iuf" or not np.all((t >= 0) & (t <= self.duration_ms)):
            raise ValueError(f"expected milliseconds within the world, 0 to {self.duration_ms}")
        knot, rest = np.divmod(t, STEP_MS)
        knot = knot.astype(np.int64)
        i = np.minimum(knot, len(self.traj["time_ms"]) - 2)
        u = ((t - i * STEP_MS) / STEP_MS)[..., None]
        z = self.traj
        position, velocity = _hermite(z["position"], z["velocity"], i, u[..., None])
        yaw, yaw_rate = _hermite(z["yaw"], z["yaw_rate"], i, u)
        present = z["present"][knot] & ((rest == 0)[..., None] | z["present"][i + 1])
        return Pose(position, yaw, velocity, yaw_rate, present)

    def users(self, t_ms) -> Users:
        """The users present at the time t_ms."""
        body, k = self.pose(t_ms), self.carrier
        yaw, rate, (mx, my, mz) = body.yaw[k], body.yaw_rate[k], self.mount.T
        dx, dy = mx * np.cos(yaw) - my * np.sin(yaw), mx * np.sin(yaw) + my * np.cos(yaw)
        zero, here = np.zeros_like(dx), np.flatnonzero(body.present[k])
        position = body.position[k] + np.stack([dx, dy, zero + mz], -1)
        velocity = body.velocity[k] + np.stack([-rate * dy, rate * dx, zero], -1)
        angles = np.stack([yaw, zero, zero], -1) if self.orientation == "heading" else self.fixed
        return Users(here.tolist(), position[here], velocity[here], angles[here])


def _hermite(p, v, i, u):
    """Value and slope between the entries i and i + 1 at the fraction u, from values p and slopes v (per second). The
    difference is taken first, which keeps small displacements exact."""
    dt = STEP_MS / 1000
    delta = p[i + 1] - p[i]
    c = dt * v[i]
    b = 3 * delta - 2 * c - dt * v[i + 1]
    a = c + dt * v[i + 1] - 2 * delta
    return p[i] + u * (c + u * (b + u * a)), (c + u * (2 * b + 3 * u * a)) / dt


def straight_walk(start, end, speed: float, t_ms, t0_ms=0):
    """Position, velocity and heading (yaw, pitch, roll) at t_ms of a user who waits at `start` until t0_ms, walks to `end`
    at constant speed in m/s, and waits there."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = float(np.linalg.norm(end - start))
    along = (end - start) / max(length, 1e-12)
    s = (t_ms - t0_ms) * 1e-3 * speed
    return (start + along * min(max(s, 0.0), length), along * speed if 0 <= s < length else np.zeros(3),
            np.array([np.arctan2(along[1], along[0]), 0.0, 0.0]))


def _stored_user(ue: dict, t_ms, orientation: str):
    """Position, velocity and orientation of one user of a world.json: at rest, or on a straight track."""
    fixed = random_orientation(ue.get("ue_seed", ue["id"]))
    if "track" not in ue:
        return np.asarray(ue["position"], float), np.zeros(3), fixed
    position, velocity, heading = straight_walk(**ue["track"], t_ms=t_ms, t0_ms=ue.get("t0_ms", 0))
    return position, velocity, heading if orientation == "heading" else fixed


def users_of_run(folder, orientation: str = "random"):
    """A function t_ms -> Users for the run in `folder`, from its own copy of the world."""
    folder = Path(folder)
    if (folder / "world" / "traj.npz").exists():
        return Trajectories(folder / "world", orientation).users
    ues = json.loads((folder / "world.json").read_text(encoding="utf-8"))["ues"]

    def users(t_ms) -> Users:
        rows = [_stored_user(u, t_ms, orientation) for u in ues]
        return Users([u["id"] for u in ues], *(np.array(x) for x in zip(*rows)))
    return users
