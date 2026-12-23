"""Solving known chains at one instant: which of them are paths now, and with what coefficient, delay and direction.

A solution is a dict of arrays with one row per path of one station: `chain` (row of the table), `a` [P, R, T], `tau`,
`fd`, `k_t`, `k_r` [P, 3], `kind` (a hash of the user and of the interaction types and objects) and, if asked for, `points`
[P, D, 3]. Its entry `alias` [Q, 2] names the chains that gave a path which another one gave as well: (left out, kept).
"""
from __future__ import annotations

import numpy as np

from ..data.copies import first_of_same, kind_of
from ..data.devices import C0
from ..data.rawpaths import NONE, RawPaths, unit_from_angles
from .passes import TracePass
from .stage import Stage, Users

PER_PATH = ("chain", "a", "tau", "fd", "k_t", "k_r", "kind", "points")
TELLS_APART = ("kind", "tau", "k_t", "k_r", "a")                           # the arguments of first_of_same


def solve_chains(stage: Stage, trace: TracePass, tables: list[dict], chosen: list[np.ndarray], t_ms,
                 points: bool = False) -> list[dict]:
    """Solves rows chosen[i] of the chain table tables[i] of every station i at t_ms; one solution per station.

    All stations go into one call of the solver: what a call costs whatever its size is as much as one station's chains.
    Bodies stand in their places and cut the paths they touch. Where they shade instead (Stage.shades), the chains that
    touch no body are solved without the bodies and then weakened by those that stand near.
    Users in a building are solved without it, those of each building by themselves (Stage.rooms)."""
    users, solutions = stage.users(t_ms), None
    rooms = stage.rooms(users.position, trace.number)
    for house, rows in rooms:
        stage.open_house(house)
        some = chosen if len(rooms) == 1 else [c[np.isin(table["ue"][c], users.ids[rows])] for table, c in zip(tables, chosen)]
        found = _solve_room(stage, trace, users, tables, some, t_ms, points)
        solutions = found if solutions is None else [merged(a, b) for a, b in zip(solutions, found)]
    return solutions


def _solve_room(stage: Stage, trace: TracePass, users: Users, tables: list, chosen: list, t_ms, points: bool) -> list[dict]:
    """solve_chains with the houses as they stand now."""
    always = modifiers_at(stage, t_ms)
    if stage.bodies is not None:
        pose = stage.world.pose(t_ms)
        chosen = [rows[~stage.names_absent(table["objects"][rows], pose)] for table, rows in zip(tables, chosen)]
    if stage.shades:
        solutions = _solve_shaded(stage, trace, users, tables, chosen, t_ms, always)
    else:
        stage.pose(t_ms)
        solutions = _solve(stage, trace, users, tables, chosen, points or bool(always))
        _weaken_all(stage, users, tables, solutions, always)
    if not points:                                        # they were needed to weaken the paths, and take much memory
        for solution in solutions:
            solution.pop("points", None)
    return solutions


def _solve_shaded(stage: Stage, trace: TracePass, users: Users, tables: list, chosen: list, t_ms, always: list) -> list[dict]:
    """solve_chains where bodies shade."""
    touches = [np.isin(table["objects"][rows], stage.body_ids).any(1) for table, rows in zip(tables, chosen)]
    bodies = _shading(stage, stage.pose(t_ms, bodies=False))
    free = _solve(stage, trace, users, tables, [rows[~m] for rows, m in zip(chosen, touches)], points=True)
    stage.pose(t_ms)
    touching = _solve(stage, trace, users, tables, [rows[m] for rows, m in zip(chosen, touches)], points=True)
    _weaken_all(stage, users, tables, free, [bodies, *always])
    _weaken_all(stage, users, tables, touching, always)
    return [merged(a, b) for a, b in zip(free, touching)]


def _solve(stage: Stage, trace: TracePass, users: Users, tables: list, chosen: list, points: bool) -> list[dict]:
    """solve_chains for the scene as it is posed now."""
    counts = [len(rows) for rows in chosen]
    if not sum(counts):
        return [no_paths(table["types"].shape[1], points) for table in tables]
    column = lambda k: np.concatenate([table[k][rows] for table, rows in zip(tables, chosen)])
    stage.place(stage.stations, users)
    paths = stage.solver.evaluate_chains(
        stage.scene, np.repeat(np.arange(len(tables)), counts), users.rows(column("ue")), column("types"),
        np.maximum(column("objects"), 0), np.maximum(column("prims"), 0), np.maximum(column("le"), 0),
        diffraction=trace.trace.diffraction, edge_diffraction=trace.trace.edge_diffraction,
        diffraction_lit_region=trace.trace.diffraction_lit_region, strict_objects=trace.strict_objects)
    rows = paths.buffer_rows()
    if not len(rows["rx"]):
        return [no_paths(table["types"].shape[1], points) for table in tables]
    solved = path_columns(paths, rows, points)
    solved["chain"] = np.concatenate(chosen)[rows["chain"]]
    del solved["prims"]                                                   # which triangle was hit does not tell paths apart
    types, objects = solved.pop("types"), solved.pop("objects")
    solved["kind"] = kind_of(rows["rx"], types, stage.ids.stable(objects))                # checkpoints keep it
    held = trace.holds(types, objects)
    return [each_path_once({k: v[held & (rows["tx"] == i)] for k, v in solved.items()}) for i in range(len(tables))]


def no_paths(depth: int, points: bool) -> dict:
    out = {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, 2), np.complex64), "tau": np.zeros(0), "fd": np.zeros(0),
           "k_t": np.zeros((0, 3), np.float32), "k_r": np.zeros((0, 3), np.float32), "kind": np.zeros(0, np.uint64),
           "alias": np.zeros((0, 2), np.int64)}
    return {**out, "points": np.zeros((0, depth, 3), np.float32)} if points else out


def path_columns(paths, rows: dict, points: bool) -> dict:
    """What a solver of Sionna found, one row per path as in rows (Paths.buffer_rows), in the precision that a run stores."""
    rx, tx, slot = rows["rx"], rows["tx"], rows["path"]
    per_link = lambda v: np.array(v)[rx, tx, slot]                                       # [rx, tx, path]
    per_depth = lambda v: np.moveaxis(np.array(v)[:, rx, tx, slot], 0, 1)                # [depth, rx, tx, path, ...]
    real, imag = (np.array(v)[rx, :, tx, :, slot] for v in paths.a)                      # [rx, R, tx, T, path]
    types = per_depth(paths.interactions).astype(np.uint8)
    out = {"a": (real + 1j * imag).astype(np.complex64),
           "tau": per_link(paths.tau).astype(np.float64), "fd": per_link(paths.doppler).astype(np.float64),
           "k_t": unit_from_angles(per_link(paths.theta_t), per_link(paths.phi_t)),
           "k_r": unit_from_angles(per_link(paths.theta_r), per_link(paths.phi_r)), "types": types,
           "objects": np.where(types == NONE, -1, per_depth(paths.objects).astype(np.int64)),
           "prims": np.where(types == NONE, -1, per_depth(paths.primitives).astype(np.int64))}
    if points:
        out["points"] = np.where((types == NONE)[..., None], 0, per_depth(paths.vertices)).astype(np.float32)
    return out


# ---------------------------------------------------------------------- what weakens a path
def modifiers_at(stage: Stage, t_ms) -> list:
    """The modifiers of the stage as functions (corners, number of segments) -> amplitude factor, at one time."""
    return [lambda points, count, m=m: m.factor(points, count, t_ms) for m in stage.modifiers]


def _shading(stage: Stage, pose):
    """The same for the bodies in this pose, which weaken the paths that pass near them."""
    from ..propagation.blockage import shading
    here = np.nonzero(pose.present)[0]
    boxes, wavelength = stage.body_boxes[here], C0 / stage.carrier_hz
    return lambda points, count: shading(points, count, pose.position[here], pose.yaw[here], boxes, wavelength)


def _weaken_all(stage: Stage, users: Users, tables: list, solutions: list, factors: list) -> None:
    """Applies these factors to the solutions of all stations."""
    for station, table, solution in zip(stage.stations, tables, solutions):
        chain = solution["chain"]
        if factors and len(chain):
            at = users.position[users.rows(table["ue"][chain])]
            solution["a"] = weaken(solution["a"], station, at, solution["points"], table["types"][chain], factors)


def weaken(a: np.ndarray, station: dict, users: np.ndarray, points: np.ndarray, types: np.ndarray, factors: list) -> np.ndarray:
    """The coefficients a [P, R, T] of paths from a station to users [P, 3] over points [P, D, 3], after all factors."""
    from ..propagation.blockage import corners
    way, count = corners(np.asarray(station["position"], float), users, points, types)
    for factor in factors:
        a = a * factor(way, count)[:, None, None]
    return a.astype(np.complex64)


def weaken_launched(raw: RawPaths, stage: Stage, station: dict, users: np.ndarray, t_ms=0) -> None:
    """Applies the modifiers of the stage to the paths of a launch to users [n, 3]."""
    factors = modifiers_at(stage, t_ms)
    if factors:
        row, slot = np.nonzero(raw.valid)
        raw.a[row, :, :, slot] = weaken(raw.a[row, :, :, slot], station, users[row], raw.vertices[row, slot],
                                        raw.types[row, slot], factors)


def merged(a: dict, b: dict) -> dict:
    """Two solutions of one station as one, in the order of the chains."""
    order = np.argsort(np.concatenate([a["chain"], b["chain"]]), kind="stable")
    return {**{k: np.concatenate([a[k], b[k]])[order] for k in PER_PATH if k in a},
            "alias": np.concatenate([a["alias"], b["alias"]])}


# ---------------------------------------------------------------------- one path, one row
def each_path_once(solved: dict) -> dict:
    """The solution of one station: each path from the first of the chains that gave it (data/copies.py)."""
    order = np.argsort(solved["chain"], kind="stable")
    solved = {k: v[order] for k, v in solved.items()}
    first = first_of_same(*(solved[k] for k in TELLS_APART))
    kept = first == np.arange(len(first))
    chain = solved["chain"]
    return {**{k: v[kept] for k, v in solved.items()}, "alias": np.stack([chain[~kept], chain[first[~kept]]], 1)}
