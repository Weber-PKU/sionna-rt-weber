"""The diffuse pass: scatterers that a launch fixes once, solved again at any instant.

A launch with the same seed and number of rays hits the same points of everything that stands still, so the diffuse
chains of all launches of a run are pooled without weighting them anew: one random realisation of the roughness for the
whole run (LESSONS 62). A diffuse chain is told by its user, types, objects, triangles and by its points up to the last
diffuse reflection; it keeps the sampling probabilities of its launch. Points on a moving body are kept in the body's own
frame and move with it. But a later launch hits the body at other points, so chains that touch one (`dyn`) are used
only around the launch that found them.
"""
from __future__ import annotations

from functools import reduce

import numpy as np

from ..data.copies import kind_of, row_hash
from ..data.devices import ArraySpec
from ..data.rawpaths import DIFFUSE
from .chains import ChainPool
from .solve import each_path_once, merged, modifiers_at, no_paths, path_columns, weaken
from .stage import Stage, Users

GRID = 1e4                                # per metre: two points of one scatterer agree to 0.1 mm


def extra_columns(depth: int) -> dict:
    """What a diffuse chain holds beyond its identity: points (names as in the chain tables of a run), probabilities."""
    return {"vloc": ((depth, 3), np.float32), "probs": ((depth,), np.float32), "dyn": ((), bool)}


def diffuse_chains_of(paths, stage: Stage, pose, users: Users) -> dict:
    """The diffuse chains among the paths (sionna.rt.Paths) of a launch from one station to `users`: the columns of
    their pool, and the `power` of each path."""
    rows = paths.buffer_rows()
    if not len(rows["rx"]):
        return {"ue": np.zeros(0, np.int64), "power": np.zeros(0)}
    path = path_columns(paths, rows, points=True)
    diffuse = (path["types"] == DIFFUSE).any(1)
    path = {k: v[diffuse] for k, v in {**path, "probs": rows["probs"], "ue": users.ids[rows["rx"]]}.items()}
    types, depth = path["types"], path["types"].shape[1]
    last = depth - np.argmax((types == DIFFUSE)[:, ::-1], 1)                      # depth of the last diffuse reflection
    fixed = np.arange(depth) < last[:, None]
    agent = stage.agent_of(path["objects"])
    vloc = np.where(fixed[..., None], _to_bodies(path["points"].astype(np.float64), agent, pose), 0.0)
    dyn = (agent >= 0).any(1)
    grid = np.round(vloc * GRID).astype(np.int64).reshape(len(vloc), 3 * depth)
    return {"ue": path["ue"], "types": types, "objects": path["objects"], "prims": path["prims"],
            "le": row_hash(np.concatenate([grid, dyn[:, None]], 1)).astype(np.int64), "vloc": vloc, "probs": path["probs"],
            "dyn": dyn, "power": (np.abs(path["a"]) ** 2).sum((1, 2))}


def in_fixed_order(found: dict) -> dict:
    """The same chains sorted by what they are and where, since rays end in any order: a run that is repeated then numbers and stores
    them alike. objects: stable ids. Neighbours on a wall stay together, which stores smaller."""
    first = found["vloc"][:, 0]
    bits = np.concatenate([np.ascontiguousarray(found[k]).reshape(len(found["ue"]), -1).view(np.int32).astype(np.int64) for k in ("vloc", "probs")], 1)
    all_of_it = row_hash(np.concatenate([bits, *(np.asarray(found[k], np.int64).reshape(len(bits), -1) for k in ("types", "objects", "prims", "le"))], 1))
    order = np.lexsort((all_of_it, first[:, 2], first[:, 1], first[:, 0], found["prims"][:, 0], found["objects"][:, 0], found["ue"]))
    return {k: v[order] for k, v in found.items()}


def active_chains(pool: ChainPool, users: Users, t_ms, launch_ms: int, keep_ms: int) -> np.ndarray:
    """The diffuse chains to solve at t_ms, given the time of the launch before it: those of the users present, that
    launches found within keep_ms, and of those that touch a body only what that launch found."""
    table = pool.table()
    near = ~table["dyn"]
    near[pool.found_at(launch_ms)] = True
    return np.nonzero(np.isin(table["ue"], users.ids) & near
                      & (table["last_ms"] >= t_ms - keep_ms) & (table["first_ms"] <= t_ms + keep_ms))[0]


def solve_diffuse(stage: Stage, station: dict, ports: ArraySpec, table: dict, chosen: np.ndarray, t_ms,
                  samples_per_src: int, points: bool = False, orientation=None) -> dict:
    """Solves the rows `chosen` of a station's diffuse chains at t_ms, for isotropic station `ports` and its own (or
    another) orientation; a solution as in solve.py. samples_per_src: of the launches that found them."""
    nothing = {**no_paths(table["types"].shape[1], points), "a": np.zeros((0, 2, ports.num_slants), np.complex64)}
    if not len(chosen):
        return nothing
    users = stage.users(t_ms)
    rooms = stage.rooms(users.position)
    if len(rooms) > 1:                                                    # users in a building, without it
        found = [_solve_room(stage, station, ports, table, chosen[np.isin(table["ue"][chosen], users.ids[rows])], t_ms, samples_per_src, points,
                             orientation, house, nothing) for house, rows in rooms]
        return reduce(merged, found)
    return _solve_room(stage, station, ports, table, chosen, t_ms, samples_per_src, points, orientation, rooms[0][0], nothing)


def _solve_room(stage: Stage, station: dict, ports: ArraySpec, table: dict, chosen: np.ndarray, t_ms, samples_per_src: int, points: bool,
                orientation, house: int, nothing: dict) -> dict:
    """solve_diffuse with this house out of the scene."""
    stage.open_house(house)
    pose, users = stage.pose(t_ms), stage.users(t_ms)
    chosen = chosen[~stage.names_absent(table["objects"][chosen], pose)]
    if not len(chosen):
        return nothing
    stage.place([station], users, ports, station["orientation"] if orientation is None else orientation)
    chain = {k: table[k][chosen] for k in ("ue", "types", "objects", "prims", "vloc", "probs")}
    corners = _to_world(chain["vloc"].astype(np.float64), stage.agent_of(chain["objects"]), pose)
    paths = stage.solver.evaluate_chains(
        stage.scene, np.zeros(len(chosen), np.uint32), users.rows(chain["ue"]), chain["types"],
        np.maximum(chain["objects"], 0), np.maximum(chain["prims"], 0), None, corners, chain["probs"],
        samples_per_src=samples_per_src, diffraction=False, fixed_part_tolerance=_way_of_bodies(stage, pose))
    rows = paths.buffer_rows()
    solved = path_columns(paths, rows, points=True)
    solved["chain"] = chosen[rows["chain"]]
    types = solved.pop("types")
    del solved["prims"]
    solved["kind"] = kind_of(rows["rx"], types, stage.ids.stable(solved.pop("objects")))
    factors = modifiers_at(stage, t_ms)
    if factors:
        solved["a"] = weaken(solved["a"], station, users.position[rows["rx"]], solved["points"], types, factors)
    if not points:
        del solved["points"]
    return each_path_once(solved)


def _way_of_bodies(stage: Stage, pose) -> float:
    """How far a body goes until the next launch finds new points on it, in metres, and 1 mm for rounding. A chain that reaches a
    body over a mirror keeps the point of the mirror for so long, and so is wrong by as much."""
    if pose is None:
        return 0.001
    speed = np.linalg.norm(np.asarray(pose.velocity, float)[np.asarray(pose.present, bool)], axis=1).max(initial=0.0)
    return 0.001 + float(speed) * stage.diffuse_every_s


def _to_bodies(points: np.ndarray, agent: np.ndarray, pose) -> np.ndarray:
    """World points [N, D, 3] as seen from the bodies they lie on (agent [N, D], -1: none, the point stays)."""
    on, cos, sin, position = _frames(agent, pose)
    p, out = points[on] - position, points.copy()
    out[on] = np.stack([cos * p[:, 0] + sin * p[:, 1], cos * p[:, 1] - sin * p[:, 0], p[:, 2]], 1)
    return out


def _to_world(points: np.ndarray, agent: np.ndarray, pose) -> np.ndarray:
    """The inverse of _to_bodies, for the pose at another time."""
    on, cos, sin, position = _frames(agent, pose)
    p, out = points[on], points.copy()
    out[on] = np.stack([cos * p[:, 0] - sin * p[:, 1], sin * p[:, 0] + cos * p[:, 1], p[:, 2]], 1) + position
    return out


def _frames(agent: np.ndarray, pose):
    """Which points lie on a body, and that body's heading (cosine, sine) and position."""
    on = agent >= 0
    if not on.any():
        return on, np.zeros(0), np.zeros(0), np.zeros((0, 3))
    a = agent[on]
    return on, np.cos(pose.yaw[a]), np.sin(pose.yaw[a]), np.asarray(pose.position, float)[a]
