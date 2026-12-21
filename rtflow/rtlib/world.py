"""Worlds for snapshot runs (WORLD_PLAN.md, RUN_FORMAT_3.md).

A world says where every UE (and later every agent) is at any integer millisecond tick:
    ue_ids()                       stable UE ids
    ue_state(tick)                 (ids present, positions [n, 3], velocities [n, 3], antenna orientations [n, 3])
    agent_parts()                  the agent objects to add to the scene (none for the worlds below)
    describe()                     what run.json records about the world
Two kinds are defined here; generated worlds (rtflow/worldgen, kind "generated") answer the same calls and also
    pose(tick)                     agents' position, yaw, velocity, yaw rate and presence
    StaticWorld  fixed probes; a static probe set is a world with one snapshot and no agents
    TrackWorld   UEs moving on straight tracks at constant velocity (tests without agents)
UE antenna orientations follow one of two policies: "random", a fixed draw per UE uniform in [-90, 90] deg for each
angle as in pre-training and stage 3 (seed 1000 + ue_seed), or "heading", yaw along the direction of motion.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

TICK_S = 1e-3
from .paths import CODE, site_root


def random_orientation(ue_seed: int) -> np.ndarray:
    return np.random.default_rng(1000 + int(ue_seed)).uniform(-np.pi / 2, np.pi / 2, 3)


def snapshot_ticks(spec) -> list[int]:
    """[ticks] from a list or from {start, stop, step} (stop included when on the grid), in integer ms."""
    if isinstance(spec, dict):
        return list(range(int(spec["start"]), int(spec["stop"]) + 1, int(spec["step"])))
    return [int(t) for t in spec]


class StaticWorld:
    kind = "static"

    def __init__(self, probes: list[dict], policy: str = "random"):
        assert policy == "random", "static UEs have no heading"
        self.probes = sorted(probes, key=lambda p: p["ue"])
        self.policy = policy

    def ue_ids(self) -> list[int]:
        return [p["ue"] for p in self.probes]

    def ue_state(self, tick: int):
        ids = self.ue_ids()
        pos = np.array([p["position"] for p in self.probes], float)
        ort = np.array([random_orientation(p.get("ue_seed", p["ue"])) for p in self.probes])
        return ids, pos, np.zeros_like(pos), ort

    def agent_parts(self) -> list[dict]:
        return []

    def describe(self) -> dict:
        return {"kind": self.kind, "ue_orientation": self.policy,
                "ues": [{"id": p["ue"], "carrier": None, "position": p["position"], "ue_seed": p.get("ue_seed", p["ue"]),
                         **({"probe": p["probe"]} if "probe" in p else {})} for p in self.probes]}

    @classmethod
    def from_probes(cls, path: str, station: str | None = None, ids=None, limit: int | None = None,
                    sample: int | None = None, seed: int = 0, policy: str = "random") -> "StaticWorld":
        """Probes of a stage-3 or links file (one UE per probe position; probes of one station when given)."""
        d = json.loads((site_root() / path).read_text())
        pr = sorted([p for p in d["probes"] if station is None or p["bs"] == station], key=lambda p: p["id"])
        if ids is not None:
            pr = [p for p in pr if p["id"] in set(ids)]
        if sample is not None:
            pick = np.random.default_rng(seed).choice(len(pr), sample, replace=False)
            pr = [pr[i] for i in sorted(pick)]
        pr = pr[:limit]
        return cls([{"ue": k, "probe": p["id"], "position": p["position"], "ue_seed": p.get("ue_seed", p["id"])}
                    for k, p in enumerate(pr)], policy)


class TrackWorld:
    kind = "tracks"

    def __init__(self, tracks: list[dict], policy: str = "random"):
        """tracks: [{ue, start [x, y, z], end [x, y, z], speed m/s, t0_ms (default 0), ue_seed (default ue)}];
        a UE waits at start before t0 and at end after arriving."""
        self.tracks = sorted(tracks, key=lambda t: t["ue"])
        self.policy = policy

    def ue_ids(self) -> list[int]:
        return [t["ue"] for t in self.tracks]

    def ue_state(self, tick: int):
        ids, P, V, O = [], [], [], []
        for t in self.tracks:
            a, b = np.asarray(t["start"], float), np.asarray(t["end"], float)
            L = float(np.linalg.norm(b - a)); u = (b - a) / max(L, 1e-12)
            s = (tick - t.get("t0_ms", 0)) * TICK_S * float(t["speed"])
            moving = 0 <= s < L                               # moving from t0 (inclusive) until it arrives
            s = min(max(s, 0.0), L)
            ids.append(t["ue"]); P.append(a + u * s); V.append(u * float(t["speed"]) if moving else np.zeros(3))
            if self.policy == "heading":
                O.append(np.array([np.arctan2(u[1], u[0]), 0.0, 0.0]))
            else:
                O.append(random_orientation(t.get("ue_seed", t["ue"])))
        return ids, np.array(P), np.array(V), np.array(O)

    def agent_parts(self) -> list[dict]:
        return []

    def describe(self) -> dict:
        return {"kind": self.kind, "ue_orientation": self.policy,
                "ues": [{"id": t["ue"], "carrier": None, "track": {k: t[k] for k in ("start", "end", "speed")},
                         "t0_ms": t.get("t0_ms", 0), "ue_seed": t.get("ue_seed", t["ue"])} for t in self.tracks]}


def load_world(spec: dict):
    """A world from the "world" field of a job."""
    kind = spec["kind"]
    policy = spec.get("ue_orientation", "random")
    if kind == "static":
        return StaticWorld.from_probes(spec["probes"], spec.get("station"), spec.get("ids"), spec.get("limit"),
                                       spec.get("sample"), spec.get("seed", 0), policy)
    if kind == "tracks":
        return TrackWorld(spec["tracks"], policy)
    if kind == "generated":                         # rtflow/worldgen (tools/make_world.py writes its data into the site)
        import sys
        if str(CODE) not in sys.path:
            sys.path.insert(0, str(CODE))
        from worldgen import load_world as _load
        return _load(spec["id"], policy)
    raise ValueError(f"unknown world kind {kind}")
