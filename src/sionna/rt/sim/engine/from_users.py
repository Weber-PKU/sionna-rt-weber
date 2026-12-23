"""Launches from the users' end, for what the stations' launches seldom find (LESSONS 91).

A ray finds an edge only if it meets one of its two faces. The station may see these at a grazing angle, or from far away, so that
of all its rays only a few get there, while the same edge lies wide open to the user. So rays are launched from the user to all
stations as well. A chain is geometry and holds in both directions. It is turned round and solved from the station, so whatever comes
of it is what a launch of the station would have given: the same names, the same field, and a path only if it is one.

A user's launch has few rays, since a user looks for what is wide open to it, and one launch serves the links to all stations. It is
followed by another one while it finds much that is new, up to the number that the job allows (Turns).
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..data.devices import ISO_VH
from ..data.jobspec import Job
from ..data.rawpaths import NONE
from .chains import chains_of, each_chain_once, no_chains
from .launch import Launcher
from .passes import TracePass
from .stage import Stage, Users

RAYS = 64_000_000                       # of a launch from a user: a quarter of what a station sends
PERIOD_MS = 100                         # in a moving scene every user launches this often at least
SEED = 500_009                          # between the seeds of the launches of two users


def launcher_for_users(job: Job, stage: Stage, new_rays: bool) -> Launcher | None:
    """None where the stage is on paper only."""
    if stage.scene is None:
        return None
    trace = job.trace(1)
    return Launcher(stage.scene, replace(trace, samples_per_src=min(RAYS, trace.samples_per_src)), job.guard(), new_rays=new_rays,
                    diffraction_share=job["diffraction_sampling_probability"])


def chains_from(launcher: Launcher, trace: TracePass, position: np.ndarray, stations: np.ndarray, seed: int) -> dict:
    """The chains from every station to a user at `position` that a launch from there finds. Columns as chains_of gives them, but `ue` is
    the row of the station."""
    still = np.zeros_like(stations)
    ends, parts = Users(np.arange(len(stations)), stations, still), [no_chains(trace.trace.max_depth)]
    for first, last, paths, _ in launcher.launches(position, np.zeros(3), stations, tx_ports=ISO_VH, rx_velocities=still, tx_name="user", seed=seed):
        parts.append(chains_of(paths, ends.part(slice(first, last))))
    return turned_round({k: np.concatenate([p[k] for p in parts]) for k in parts[0]})


def turned_round(found: dict) -> dict:
    """The same chains from the other end."""
    count, depth = (found["types"] != NONE).sum(1), found["types"].shape[1]
    at = count[:, None] - 1 - np.arange(depth)
    swapped = lambda v, empty: np.where(at >= 0, np.take_along_axis(v, np.maximum(at, 0), 1), empty).astype(v.dtype)
    return {**found, "types": swapped(found["types"], NONE), "objects": swapped(found["objects"], -1), "prims": swapped(found["prims"], -1)}


def solved_from(stage: Stage, trace: TracePass, stations: list[dict], users: Users, found: dict, station: np.ndarray, user: np.ndarray):
    """The sionna.rt.Paths of these chains between stations[station[k]] and the user of row user[k], in the scene as it is posed now."""
    stage.place(stations, users)
    return stage.solver.evaluate_chains(
        stage.scene, station, user, found["types"], np.maximum(found["objects"], 0), np.maximum(found["prims"], 0), np.maximum(found["le"], 0),
        diffraction=trace.trace.diffraction, edge_diffraction=trace.trace.edge_diffraction, diffraction_lit_region=trace.trace.diffraction_lit_region,
        strict_objects=trace.strict_objects)


def chains_per_station(stage: Stage, launcher: Launcher, trace: TracePass, user: Users, seed: int) -> list[dict]:
    """What a launch from one user finds, per station of the stage and as launched_chains gives it."""
    stage.open_house(stage.rooms(user.position)[0][0])                          # a user inside a building looks out as if it were not there
    nothing = [no_chains(trace.trace.max_depth) for _ in stage.stations]
    found = chains_from(launcher, trace, user.position[0], np.array([s["position"] for s in stage.stations], float), seed)
    if not len(found["ue"]):
        return nothing
    paths = solved_from(stage, trace, stage.stations, user, found, found["ue"], np.zeros(len(found["ue"]), np.int64))
    at = paths.buffer_rows()["tx"]
    if not len(at):
        return nothing
    solved = chains_of(paths, user)
    return [each_chain_once({k: v[at == i] for k, v in solved.items()}, stage) for i in range(len(stage.stations))]


class Turns:
    """Whose turn it is. A user's first launch comes at once, a further one follows while the last one gave some link more than
    `new_share` of its power through new paths, up to `most`. After `period` rounds a user begins anew (None: never)."""

    def __init__(self, most: int, new_share: float, period: int | None = None, of: dict | None = None):
        self.most, self.new_share, self.period = most, new_share, period
        self.of = {int(user): list(x) for user, x in (of or {}).items()}                 # user -> [round of its first launch, launches since, whether the last one gave much]

    def next(self, users, round_: int) -> list[int]:
        """The users whose turn it is in this round."""
        return [int(u) for u in users if self.most and self._due(self.of.get(int(u)), round_)]

    def _due(self, had: list | None, round_: int) -> bool:
        return had is None or self._over(had, round_) or had[1] < self.most and had[2]

    def _over(self, had: list, round_: int) -> bool:
        return self.period is not None and round_ - had[0] >= self.period

    def launched(self, user: int, round_: int, gave: float) -> None:
        """gave: the largest share of a link's power that lies on new paths."""
        had = self.of.get(user)
        if had is None or self._over(had, round_):
            had = self.of[user] = [round_, 0, False]
        had[1], had[2] = had[1] + 1, bool(gave > self.new_share)
