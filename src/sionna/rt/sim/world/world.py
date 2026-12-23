"""Worlds: where every user, and every moving body, is at any time. load_world() makes one from the "world" of a job:

    {"kind": "static", "probes": <file>, ...}        still users at the points of a links or probes file
    {"kind": "tracks", "tracks": [...]}              users on straight tracks at constant speed, no bodies (tests)
    {"kind": "generated", "id": <world>}             people, cyclists and cars, some of them users (world/gen)

Antennas follow "ue_orientation": "random", one fixed draw per user, or "heading", along the direction of motion.
"""
from __future__ import annotations

import json

import numpy as np

from ..data.site import site_root
from ..data.users import random_orientation, straight_walk


def load_world(spec: dict):
    """The world of a job."""
    kind, policy = spec["kind"], spec.get("ue_orientation", "random")
    if kind == "static":
        return StaticWorld.from_probes(policy=policy, **{k: v for k, v in spec.items() if k not in ("kind", "ue_orientation")})
    if kind == "tracks":
        return TrackWorld(spec["tracks"], policy)
    if kind == "generated":
        from .generated import GeneratedWorld, world_data
        return GeneratedWorld(world_data(spec["id"]), policy)
    raise ValueError(f"unknown world kind {kind}: static, tracks or generated")


class _Bodiless:
    """A world without moving bodies."""

    def agent_parts(self) -> list[dict]:
        return []

    def pose(self, t_ms):
        return None


class StaticWorld(_Bodiless):
    """Still users."""
    kind = "static"

    def __init__(self, probes: list[dict], policy: str = "random"):
        """probes: [{ue, position [x, y, z], ue_seed (default ue), probe (its id in the file, optional)}]."""
        if policy != "random":
            raise ValueError("still users have no heading")
        self.probes = sorted(probes, key=lambda p: p["ue"])
        self.policy = policy

    @classmethod
    def from_probes(cls, probes: str, station: str | None = None, ids=None, limit: int | None = None,
                    sample: int | None = None, seed: int = 0, policy: str = "random") -> "StaticWorld":
        """One user per point of a links or probes file of the site; station: only the points of this station; ids: only
        these; sample: this many, drawn with seed; limit: the first ones."""
        listed = json.loads((site_root() / probes).read_text())["probes"]
        chosen = sorted([p for p in listed if station is None or p["station"] == station], key=lambda p: p["id"])
        if ids is not None:
            chosen = [p for p in chosen if p["id"] in set(ids)]
        if sample is not None:
            pick = np.random.default_rng(seed).choice(len(chosen), sample, replace=False)
            chosen = [chosen[i] for i in sorted(pick)]
        return cls([{"ue": k, "probe": p["id"], "position": p["position"], "ue_seed": p.get("ue_seed", p["id"])}
                    for k, p in enumerate(chosen[:limit])], policy)

    def ue_ids(self) -> list[int]:
        return [p["ue"] for p in self.probes]

    def ue_state(self, t_ms):
        position = np.array([p["position"] for p in self.probes], float)
        orientation = np.array([random_orientation(p.get("ue_seed", p["ue"])) for p in self.probes])
        return self.ue_ids(), position, np.zeros_like(position), orientation

    def describe(self) -> dict:
        return {"kind": self.kind, "ue_orientation": self.policy,
                "ues": [{"id": p["ue"], "carrier": None, "position": p["position"], "ue_seed": p.get("ue_seed", p["ue"]),
                         **({"probe": p["probe"]} if "probe" in p else {})} for p in self.probes]}


class TrackWorld(_Bodiless):
    """Users that wait, walk a straight track at constant speed, and wait again."""
    kind = "tracks"

    def __init__(self, tracks: list[dict], policy: str = "random"):
        """tracks: [{ue, start [x, y, z], end [x, y, z], speed [m/s], t0_ms (default 0), ue_seed (default ue)}]."""
        self.tracks = sorted(tracks, key=lambda t: t["ue"])
        self.policy = policy

    def ue_ids(self) -> list[int]:
        return [t["ue"] for t in self.tracks]

    def ue_state(self, t_ms):
        rows = [self._row(t, t_ms) for t in self.tracks]
        position, velocity, orientation = (np.array(x) for x in zip(*rows))
        return self.ue_ids(), position, velocity, orientation

    def _row(self, track: dict, t_ms):
        position, velocity, heading = straight_walk(track["start"], track["end"], track["speed"], t_ms, track.get("t0_ms", 0))
        return position, velocity, heading if self.policy == "heading" else random_orientation(track.get("ue_seed", track["ue"]))

    def describe(self) -> dict:
        return {"kind": self.kind, "ue_orientation": self.policy,
                "ues": [{"id": t["ue"], "carrier": None, "track": {k: t[k] for k in ("start", "end", "speed")},
                         "t0_ms": t.get("t0_ms", 0), "ue_seed": t.get("ue_seed", t["ue"])} for t in self.tracks]}
