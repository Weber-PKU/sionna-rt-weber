"""How far two runs of the same links agree, path by path and channel by channel.

Use it to show that new code gives the result of old code, or what a setting changes:

    compare_paths(a, b)          two path tables of one link at one time, for example a stored one and the same chains solved again
    compare_runs(run_a, run_b)   sampled links and times of two runs
    same_as_repeat(new, repeat)  is `new` (old code against new) no worse than `repeat` (old code against itself)?

Rays are launched at random and in parallel, so two runs of one job are not bitwise equal: each misses a few weak paths that
the other finds. That is what the third function is for. A solution of given chains is repeatable; there expect a channel error
(NMSE) below -120 dB.

Paths are matched by what they are, not by their number in a table: the same interactions on the same objects, and the same
delay and directions. Triangle numbers are not used, because two triangles of one wall name the same reflection.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace

import numpy as np

from .run import Paths, Run

DELAY_TOLERANCE_S = 1e-11              # 3 mm; copies of a path agree to 1e-13 s
ANGLE_TOLERANCE_RAD = 2e-3             # stored directions are exact to 3e-4 rad
FLOOR_DB = -300.0                      # reported for two equal channels


def nmse_db(x, reference) -> float:
    """Energy of x - reference over that of the reference, in dB."""
    x, r = np.asarray(x), np.asarray(reference)
    error, size = float((np.abs(x - r) ** 2).sum()), float((np.abs(r) ** 2).sum())
    if error == 0:
        return FLOOR_DB
    return float(10 * np.log10(error / size)) if size > 0 else np.inf


# ------------------------------------------------------------------------------------------------ paths
@dataclass
class PathDifference:
    """Two path tables a and b of one link at one time."""
    paths: tuple                       # number of paths in a and in b
    matched: int
    only_a: float                      # share of a's power in paths that b lacks
    only_b: float
    power_db: float                    # total power of b over that of a
    nmse_db: float                     # of b's coefficients against a's, over the matched paths
    delay_s: float                     # largest differences among the matched paths
    doppler_hz: float
    angle_rad: float


def match_paths(a: Paths, b: Paths, by_chain: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(i, j): row i[k] of a and row j[k] of b are the same path; each row is used once at most.

    by_chain: match by chain number, for two solutions of one chain table. Otherwise by interactions, objects (their ids must
    mean the same in both), delay and directions."""
    if by_chain:
        _, i, j = np.intersect1d(a.chain, b.chain, return_indices=True)
        return i, j
    if not len(a) or not len(b):
        return np.zeros(0, int), np.zeros(0, int)
    kind = _kinds(a, b)
    # one number per path that orders them by kind, then delay in units of the tolerance: near rows are candidates
    unit = max(a.tau.max(), b.tau.max()) / DELAY_TOLERANCE_S + 2
    x, y = (k * 2 * unit + p.tau / DELAY_TOLERANCE_S for k, p in zip(np.split(kind, [len(a)]), (a, b)))
    order = np.argsort(y)
    first, last = np.searchsorted(y[order], x - 1), np.searchsorted(y[order], x + 1)
    i = np.repeat(np.arange(len(a)), last - first)
    j = order[np.arange(len(i)) - np.repeat(np.cumsum(last - first) - (last - first), last - first) + np.repeat(first, last - first)]
    turn = np.maximum(_angle(a.k_t[i], b.k_t[j]), _angle(a.k_r[i], b.k_r[j]))
    distance = np.abs(x[i] - y[j]) + turn / ANGLE_TOLERANCE_RAD
    near = turn <= ANGLE_TOLERANCE_RAD
    return _pair_up(i[near], j[near], distance[near])


def _kinds(a: Paths, b: Paths) -> np.ndarray:
    """One number for each distinct sequence of interactions and objects, for the rows of a and then of b (by a 64-bit hash)."""
    both = Paths.join([replace(p, prims=None, points=None) for p in (a, b)])
    objects = np.where(both.types == 0, -1, both.objects)
    rows = np.concatenate([both.types.astype(np.int64), objects], 1).astype(np.uint64)
    odd = np.random.default_rng(1).integers(1, 2 ** 63, rows.shape[1], dtype=np.uint64) | np.uint64(1)
    return np.unique((rows * odd).sum(1, dtype=np.uint64), return_inverse=True)[1].reshape(-1)


def _angle(u, v) -> np.ndarray:
    """Angle between unit vectors, exact also when it is small."""
    return 2 * np.arcsin(np.clip(np.linalg.norm(np.asarray(u, float) - v, axis=-1) / 2, 0, 1))


def _pair_up(i, j, distance) -> tuple[np.ndarray, np.ndarray]:
    """One-to-one pairs out of candidates, the nearest first: a pair that is the best of both its rows is taken, until none is left."""
    order = np.argsort(distance, kind="stable")
    i, j, taken = i[order], j[order], []
    while len(i):
        best = np.zeros(len(i), int)
        for rows in (i, j):
            best[np.unique(rows, return_index=True)[1]] += 1
        pick = best == 2
        taken.append((i[pick], j[pick]))
        left = ~np.isin(i, i[pick]) & ~np.isin(j, j[pick])
        i, j = i[left], j[left]
    return tuple(np.concatenate(x) for x in zip(*taken)) if taken else (np.zeros(0, int), np.zeros(0, int))


def compare_paths(a: Paths, b: Paths, by_chain: bool = False) -> PathDifference:
    """How far two path tables of one link at one time agree; by_chain as in match_paths()."""
    i, j = match_paths(a, b, by_chain)
    p, q = a.power(), b.power()
    most = lambda x: float(np.abs(x).max()) if len(x) else 0.0
    share = lambda power, rows: float(1 - power[rows].sum() / power.sum()) if power.sum() > 0 else 0.0
    return PathDifference((len(a), len(b)), len(i), max(share(p, i), 0.0), max(share(q, j), 0.0), _ratio_db(q.sum(), p.sum()), nmse_db(b.a[j], a.a[i]),
                          most(a.tau[i] - b.tau[j]), most(a.doppler[i] - b.doppler[j]),
                          most(np.maximum(_angle(a.k_t[i], b.k_t[j]), _angle(a.k_r[i], b.k_r[j]))))


def _ratio_db(x: float, y: float) -> float:
    return 0.0 if x == y else float(10 * np.log10(max(x, 1e-300) / max(y, 1e-300)))


# ------------------------------------------------------------------------------------------------ runs
@dataclass
class RunDifference:
    """Two runs at sampled links and times. `rows` holds one record per link and time at which both have paths; `only_one` and
    `neither` count those at which one of them, or both, have none."""
    a: str
    b: str
    rows: list = field(default_factory=list)
    only_one: int = 0
    neither: int = 0

    MEASURES = {"only_a": "power that only a found (share)", "only_b": "power that only b found (share)",
                "power_db": "path gain, b against a (dB, magnitude)", "channel_nmse_db": "channel, b against a (NMSE, dB)"}

    def column(self, name: str) -> np.ndarray:
        x = np.array([r[name] for r in self.rows], float)
        return np.abs(x) if name == "power_db" else x

    def summary(self) -> dict:
        """{measure: {median, p95, worst}}, and how many links and times it rests on."""
        out = {"a": self.a, "b": self.b, "links": len({r["link"] for r in self.rows}), "times": len({r["t_ms"] for r in self.rows}),
               "compared": len(self.rows), "only_one": self.only_one, "neither": self.neither}
        for name in self.MEASURES:
            x = self.column(name)
            x = x[~np.isnan(x)]
            if len(x):
                out[name] = {"median": float(np.median(x)), "p95": float(np.percentile(x, 95)), "worst": float(x.max())}
        return out

    def text(self) -> str:
        """The summary as a table."""
        s, apart = self.summary(), ""
        if self.only_one or self.neither:
            apart = f"left out: {self.only_one} links and times without a path in one of the runs, {self.neither} in both"
        lines = [f"{s['b']} (b) against {s['a']} (a): {s['links']} links at {s['times']} time{'' if s['times'] == 1 else 's'}", f"{'':44}{'median':>12}{'95 %':>12}{'worst':>12}"]
        for name, what in self.MEASURES.items():
            if name in s:
                lines.append(f"{what:44}" + "".join(f"{s[name][k]:12.3g}" for k in ("median", "p95", "worst")))
        return "\n".join([*lines, *([apart] if apart else [])])


def compare_runs(run_a, run_b, links=None, times=None, passes=(1, 3), channel: bool = True, samples: int = 8, device: str = "numpy",
                 unfinished: bool = False) -> RunDifference:
    """Compare two runs (Run objects or folders) of the same stations and users.

    links, times   link ids of run_a and times in ms (by default all links, and `samples` times spread over the run)
    passes         the passes to compare; the diffuse one (2) is compared alone
    channel        compare the channel too, of the same passes for the run's own antennas
    unfinished     take runs that did not come to their end, as far as both go; they are refused otherwise"""
    a, b = (r if isinstance(r, Run) else Run.open(r) for r in (run_a, run_b))
    for r in (a, b):
        if not (r.complete or unfinished):
            raise ValueError(f"{r.name} ({r.folder}) is not complete: finish it, or compare the part that exists (unfinished)")
    other = {(l["station"], l["ue"]): l["id"] for l in b.links}
    chosen = [a.link(i) for i in links] if links is not None else a.links
    missing = [l["id"] for l in chosen if (l["station"], l["ue"]) not in other]
    if missing:
        raise ValueError(f"{b.name} has no link for the stations and users of the links {missing} of {a.name}")
    if times is None:
        both = np.intersect1d(a.stored_times(), b.stored_times())
        if not len(both):
            raise ValueError(f"{a.name} and {b.name} have no stored time in common")
        times = both[np.unique(np.linspace(0, len(both) - 1, samples).round().astype(int))].tolist()
    ids = _ids_in(a, b)
    out = RunDifference(a.name, b.name)
    for l, t in ((l, t) for s in a.stations for t in times for l in chosen if l["station"] == s):       # the order in which runs are stored
        m = other[(l["station"], l["ue"])]
        p, q = a.paths(l["id"], t, passes), b.paths(m, t, passes)
        if not len(p) or not len(q):
            out.only_one, out.neither = out.only_one + (len(p) != len(q)), out.neither + (len(p) == len(q))
            continue
        q = replace(q, objects=np.where(q.objects < 0, -1, ids[q.objects]))
        row = {"link": l["id"], "t_ms": t, **asdict(compare_paths(p, q))}
        if channel:
            row["channel_nmse_db"] = nmse_db(b.channel(m, t, passes=passes, device=device), a.channel(l["id"], t, passes=passes, device=device))
        out.rows.append(row)
    return out


def _ids_in(a: Run, b: Run) -> np.ndarray:
    """Object id of run a for each object id of run b, by name; -2 for an object a does not have."""
    of_name = {o["name"]: k for k, o in a.objects.items()}
    table = np.full(max(b.objects, default=0) + 1, -2)
    for k, o in b.objects.items():
        table[k] = of_name.get(o["name"], -2)
    return table


# a measure may exceed that of the repeat by this factor (shares) or this many dB, and is always good enough below the last value
ALLOWED = {"only_a": (2.0, "times", 1e-4), "only_b": (2.0, "times", 1e-4), "power_db": (2.0, "times", 1e-3), "channel_nmse_db": (3.0, "plus", -60.0)}


def same_as_repeat(new: RunDifference, repeat: RunDifference) -> list[str]:
    """What makes `new` (the old run against one by new code) differ by more than `repeat` (the old run against another by
    old code) does; an empty list means the new code gives the same result. Medians and 95 % points are compared; the worst
    case of a few links is chance."""
    x, y, bad = new.summary(), repeat.summary(), []
    if not new.rows:
        bad.append("there is no link and time at which both runs have paths")
    if new.only_one > max(2 * repeat.only_one, 0.01 * len(new.rows)):
        bad.append(f"links and times without a path in one of the runs: {new.only_one}, the repeat has {repeat.only_one}")
    for name, (room, how, fine) in ALLOWED.items():
        for q in ("median", "p95"):
            if name in x and name in y:
                limit = max(fine, y[name][q] * room if how == "times" else y[name][q] + room)
                if x[name][q] > limit:
                    bad.append(f"{RunDifference.MEASURES[name]}: {q} {x[name][q]:.3g}, the repeat has {y[name][q]:.3g}")
    return bad
