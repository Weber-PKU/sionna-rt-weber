"""Chains: what a path is, whatever the instant, and the pool of all chains a run has found.

A chain is the identity of a path: per depth the interaction type, the object and the triangle, and for a diffraction
the edge (0, 1, 2) of that triangle. Rays find chains now and then; solve.py solves the known ones at every instant, by
geometry alone. Object ids are live ones here (objects.py).
"""
from __future__ import annotations

import numpy as np

from ..data.rawpaths import DIFFRACTION
from .passes import TracePass
from .solve import path_columns
from .stage import Stage, Users

NOT_YET = np.iinfo(np.int64).max             # first_ms of a chain whose discovery is not logged yet


def launched_chains(stage: Stage, launcher, trace: TracePass, station: dict, users: Users, seed: int) -> tuple[dict, list]:
    """The chains that one launch of a pass from a station to `users` finds, each once: the columns of their pool and the
    `power` of the path. And the guard's records of the launch (Launcher.launches).

    Rays end in any order. The chains are therefore sorted by what they are, so that a run that is repeated numbers them
    alike: where several give one path, solving keeps the first of them."""
    parts, records = [no_chains(trace.trace.max_depth)], []
    for house, rows in stage.rooms(users.position, trace.number):
        stage.open_house(house)
        some = users.part(rows)
        for first, last, paths, record in launcher.launches(
                station["position"], trace.orientation(station), some.position, tx_ports=trace.ports,
                rx_velocities=some.velocity, tx_name=station["name"], seed=seed, group=house):
            found = chains_of(paths, some.part(slice(first, last)))
            held = trace.holds(found["types"], found["objects"])
            parts.append({k: v[held] for k, v in found.items()})
            records.append(record)
    found = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    return each_chain_once(found, stage), records


def each_chain_once(found: dict, stage: Stage) -> dict:
    """Each chain once, sorted by what it is."""
    identity = np.concatenate([found["ue"][:, None], found["types"], stage.ids.stable(found["objects"]), found["prims"],
                               found["le"][:, None]], 1)
    once = np.unique(identity, axis=0, return_index=True)[1]
    return {k: v[once] for k, v in found.items()}


def chains_of(paths, users: Users) -> dict:
    """The chain of every path (sionna.rt.Paths) of a launch from one station to `users`: its user `ue` [K], `types`, `objects`,
    `prims` [K, D] (-1: none) and `le`, the edge, [K] (-1: no diffraction). And the `power` [K] of the path."""
    rows = paths.buffer_rows()
    if not len(rows["rx"]):
        return no_chains(paths.interactions.shape[0])
    path = path_columns(paths, rows, points=False)
    edge = np.full(len(rows["rx"]), -1, np.int64)
    k, d = np.nonzero(path["types"] == DIFFRACTION)
    if len(k):
        edge[k] = edge_between(path["objects"][k, d], path["prims"][k, d], rows["wedge_v0"][k], rows["wedge_v1"][k])
    return {"ue": users.ids[rows["rx"]], **{name: path[name] for name in ("types", "objects", "prims")}, "le": edge,
            "power": (np.abs(path["a"]) ** 2).sum((1, 2), dtype=np.float64)}


def no_chains(depth: int) -> dict:
    nothing = np.zeros(0, np.int64)
    deep = nothing.reshape(0, depth)
    return {"ue": nothing, "types": deep.astype(np.uint8), "objects": deep, "prims": deep, "le": nothing, "power": np.zeros(0)}


def edge_between(objects, prims, start, end) -> np.ndarray:
    """The edge (0, 1, 2) of triangle prims[m] of object objects[m] that runs between the points start[m] and end[m]. The
    middles of the three edges lie far apart, while the diffraction point can lie in a corner, on two edges at once."""
    import drjit as dr
    import mitsuba as mi
    mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(np.asarray(objects, np.uint32)))
    prim, middle, away = mi.UInt(np.asarray(prims, np.uint32)), (np.asarray(start, float) + np.asarray(end, float)) / 2, []
    for edge in range(3):
        ends = mesh.edge_indices(prim, mi.UInt(edge))
        a, b = (_to_numpy(mesh.vertex_position(v)) for v in (ends.x, ends.y))
        away.append(np.linalg.norm((a + b) / 2 - middle, axis=-1))
    return np.argmin(away, axis=0)


def _to_numpy(v) -> np.ndarray:
    """[N, 3] float64 of a Mitsuba vector array."""
    return np.stack([np.array(v.x), np.array(v.y), np.array(v.z)], -1).astype(np.float64)


class ChainPool:
    """All chains found for one station and pass, over all users, each once, with the discoveries that found it.

    A pool only grows: rows are appended and never changed, and so is the log of which discovery found which chain.
    Views of the columns therefore stay valid, and a checkpoint writes only what came since the last one.
    extra: {name: (shape per chain, dtype)} of further columns that come with a new chain and do not tell chains apart."""

    KEY = ("ue", "types", "objects", "prims", "le")

    def __init__(self, depth: int, extra: dict | None = None):
        self.depth, self.size = depth, 0
        self.layout = {"ue": ((), np.int64), "types": ((depth,), np.uint8), "objects": ((depth,), np.int64),
                       "prims": ((depth,), np.int64), "le": ((), np.int64), **(extra or {})}
        self.log: list[tuple[int, np.ndarray]] = []                 # (ms, chains found then), in the order of discovery
        self._columns = {k: np.zeros((1024, *shape), t) for k, (shape, t) in self.layout.items()}
        self._found = {"first_ms": np.zeros(1024, np.int64), "last_ms": np.zeros(1024, np.int64)}
        self._index: dict[bytes, int] = {}

    def __len__(self) -> int:
        return self.size

    def add(self, found: dict, t_ms: int) -> np.ndarray:
        """Takes in the chains a launch at t_ms found (the pool's columns, one row each); returns their pool rows."""
        keys = self._keys(found)
        rows = np.fromiter((self._index.get(k, -1) for k in keys), np.int64, len(keys))
        fresh = []
        for i in np.nonzero(rows < 0)[0]:
            next_row = self.size + len(fresh)
            rows[i] = self._index.setdefault(keys[i], next_row)      # one launch may bring a chain twice
            if rows[i] == next_row:
                fresh.append(i)
        self._append({k: np.asarray(found[k])[fresh] for k in self.layout})
        self._log(t_ms, np.unique(rows))
        return rows

    def table(self) -> dict:
        """The columns as views, with the first and the last discovery of every chain (first_ms, last_ms)."""
        return {k: v[:self.size] for k, v in {**self._columns, **self._found}.items()}

    def found_at(self, t_ms: int) -> np.ndarray:
        """The chains that a discovery at t_ms found."""
        hits = [chains for t, chains in reversed(self.log) if t == t_ms]
        return np.unique(np.concatenate(hits)) if hits else np.zeros(0, np.int64)

    def discoveries(self) -> tuple[np.ndarray, np.ndarray]:
        """(start [size + 1], ms): the discoveries that found chain k, in the order of time, are ms[start[k]:start[k + 1]]."""
        count = np.zeros(self.size, np.int64)
        for _, chains in self.log:
            count[chains] += 1
        start = np.concatenate([[0], np.cumsum(count)])
        ms, free = np.zeros(start[-1], np.int64), start[:-1].copy()
        for t, chains in self.log:
            ms[free[chains]] = t
            free[chains] += 1
        return start, ms

    # ------------------------------------------------------------------ for checkpoints
    def news(self, size: int = 0, entries: int = 0) -> dict:
        """What came after the pool had `size` chains and `entries` log entries, as plain arrays (views)."""
        log = self.log[entries:]
        return {**{k: v[size:self.size] for k, v in self._columns.items()},
                "log_ms": np.array([t for t, _ in log], np.int64),
                "log_count": np.array([len(c) for _, c in log], np.int64),
                "log_chain": np.concatenate([np.zeros(0, np.int64), *(c for _, c in log)])}

    def catch_up(self, news: dict):
        """Appends what news() returned."""
        first = self.size
        self._append({k: news[k] for k in self.layout})
        self._index.update(zip(self._keys({k: news[k] for k in self.KEY}), range(first, self.size)))
        parts = np.split(news["log_chain"], np.cumsum(news["log_count"])[:-1]) if len(news["log_ms"]) else []
        for t, chains in zip(news["log_ms"].tolist(), parts):
            self._log(t, chains)

    # ------------------------------------------------------------------
    def _keys(self, rows: dict) -> list[bytes]:
        columns = [np.asarray(rows[k], np.int64) for k in self.KEY]
        return [r.tobytes() for r in np.concatenate([c if c.ndim == 2 else c[:, None] for c in columns], 1)]

    def _append(self, rows: dict):
        """New rows at the end; the columns grow by doubling."""
        size, have = self.size + len(rows["ue"]), len(self._columns["ue"])
        if size > have:
            longer = lambda v: np.concatenate([v, np.zeros((max(size, 2 * have) - have, *v.shape[1:]), v.dtype)])
            self._columns = {k: longer(v) for k, v in self._columns.items()}
            self._found = {k: longer(v) for k, v in self._found.items()}
        for k, column in self._columns.items():
            column[self.size:size] = rows[k]
        self._found["first_ms"][self.size:size] = NOT_YET
        self.size = size

    def _log(self, t_ms: int, chains: np.ndarray):
        """A discovery at t_ms found these chains. Several launches at one time are one discovery."""
        first, last = self._found["first_ms"], self._found["last_ms"]
        chains = chains[(first[chains] == NOT_YET) | (last[chains] != t_ms)]
        first[chains] = np.minimum(first[chains], t_ms)
        last[chains] = t_ms
        self.log.append((int(t_ms), chains))
