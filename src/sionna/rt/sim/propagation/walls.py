"""What a path loses on its way into a building: 3GPP TR 38.901 v19, clause 7.4.3.1, applied to every path by itself.

A user inside is traced as if its building were not there (world/houses.py). Each path then loses

    walls * L_wall  +  0.5 dB per metre that the user is behind the nearest outer wall of the floor  +  s

with the outer walls that it crosses, one for a path that comes in and ends there. L_wall is the loss through the external wall of
Table 7.4.3-2: 5 dB for waves that do not come in square, and the mean over 30 % glass and 70 % concrete (low loss), or 70 % coated
glass and 30 % concrete (high loss), with the losses of Table 7.4.3-1. At 3.5 GHz it is 12.7 and 27.5 dB.

The depth of the user is one number for all paths, as in the clause, where it is drawn once per user. The way that a path itself makes
inside is about three times as long, since it comes in at a slant or through a wall farther off, so counting that would take 7 dB more
than the standard (LESSONS 93).

s stands for what differs from room to room. The clause draws it once per user, from a normal law with 4.4 dB (low loss) or 6.5 dB
(high loss). Here it is a field over each floor with this deviation, whose values are alike within 7 m, the distance over which
Table 7.5-6 has shadow fading change for users indoors. So it is one value for all stations and paths of a user, it changes
smoothly when the user walks, and two users in one room have nearly the same.

Inside there are no rooms that waves are reflected by, and the ground below the building swallows them (houses.split_scene).
"""
from __future__ import annotations

import json
import math
import zlib
from pathlib import Path

import numpy as np

from ..world.houses import KINDS, Houses

IN_DB_PER_M = 0.5                                 # of depth
SPREAD_DB = {"low_loss": 4.4, "high_loss": 6.5}
ALIKE_M = 7.0
WAVES = 256                                       # of which the field over a floor is made
CHUNK, MM = 100_000, 1e-3                          # paths at a time; a stretch inside that is shorter than 1 mm is none
BAND_HZ = (0.5e9, 100e9)                          # of TR 38.901


def wall_loss_db(kind: str, carrier_hz: float) -> float:
    """The loss through the external wall of a building of this kind."""
    f = carrier_hz / 1e9
    glass, coated, concrete = 2 + 0.2 * f, 25.4 + 0.11 * f, 5 + 4 * f                    # Table 7.4.3-1
    pane, share = {"low_loss": (glass, 0.3), "high_loss": (coated, 0.7)}[kind]
    return 5 - 10 * math.log10(share * 10 ** (-pane / 10) + (1 - share) * 10 ** (-concrete / 10))


class Walls:
    """The path modifier. seed: of the fields; spread: without it s is 0."""
    name = "buildings"

    def __init__(self, houses: Houses, carrier_hz: float, seed: int = 0, spread: bool = True):
        if not BAND_HZ[0] <= carrier_hz <= BAND_HZ[1]:
            raise ValueError(f"the loss of walls is known from {BAND_HZ[0] / 1e9:g} to {BAND_HZ[1] / 1e9:g} GHz, not for {carrier_hz / 1e9:g} GHz")
        self.houses, self.carrier_hz, self.seed, self.spread = houses, float(carrier_hz), int(seed), bool(spread)
        self.loss = {kind: wall_loss_db(kind, carrier_hz) for kind in KINDS}

    # ------------------------------------------------------------------------------------------ in a run
    def describe(self) -> dict:
        return {"name": self.name, "model": "3GPP TR 38.901 v19, clause 7.4.3.1", "wall_db": {k: round(v, 2) for k, v in self.loss.items()},
                "inside_db_per_m": IN_DB_PER_M, "spread_db": SPREAD_DB if self.spread else None, "seed": self.seed, "buildings": self.houses.to_dicts()}

    def save(self, folder) -> None:
        Path(folder).mkdir(parents=True, exist_ok=True)
        content = {"carrier_hz": self.carrier_hz, "seed": self.seed, "spread": self.spread, "buildings": self.houses.to_dicts()}
        (Path(folder) / "buildings.json").write_text(json.dumps(content), encoding="utf-8")

    @classmethod
    def of_run(cls, folder) -> "Walls":
        kept = json.loads((Path(folder) / "buildings.json").read_text(encoding="utf-8"))
        return cls(Houses.of_dicts(kept["buildings"]), kept["carrier_hz"], kept["seed"], kept["spread"])

    # ------------------------------------------------------------------------------------------ using it
    def factor(self, points: np.ndarray, count: np.ndarray, t_ms=None) -> np.ndarray:
        """Amplitude factor [P] of each path. points [P, S + 1, 3], count [P]: as propagation.blockage.corners makes them."""
        points, count = np.asarray(points, float), np.asarray(count)
        out = np.ones(len(points))
        if not len(points):
            return out
        end = points[np.arange(len(points)), count]
        at = self.houses.at(end)
        for k in np.unique(at[at >= 0]):
            mine = np.nonzero(at == k)[0]
            house = self.houses[k]
            loss = crossed(points[mine], count[mine], house.boxes) * self.loss[house.kind] + IN_DB_PER_M * house.depth(end[mine]) + self.of_the_room(k, end[mine])
            out[mine] = 10 ** (-loss / 20)
        return out

    def of_the_room(self, k: int, position: np.ndarray) -> np.ndarray:
        """s [n] in dB at these positions [n, 3] in house k."""
        house, out = self.houses[k], np.zeros(len(position))
        if not self.spread:
            return out
        floor = house.floor_at(position) - 1
        for n in np.unique(floor):
            rng, here = np.random.default_rng([self.seed, zlib.crc32(house.name.encode()), int(n)]), floor == n
            # Waves whose lengths follow the spectrum of exp(-d / ALIKE_M) in the plane, so that the values are alike as this says
            u, turn, phase = rng.uniform(size=WAVES), rng.uniform(0, 2 * np.pi, WAVES), rng.uniform(0, 2 * np.pi, WAVES)
            k_wave = np.sqrt((1 - u) ** -2 - 1).clip(max=20.0) / ALIKE_M
            way = position[here, :1] * (k_wave * np.cos(turn)) + position[here, 1:2] * (k_wave * np.sin(turn))
            out[here] = SPREAD_DB[house.kind] * np.sqrt(2 / WAVES) * np.cos(way + phase).sum(1)
        return out


def crossed(points: np.ndarray, count: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """The outer walls [P] that paths cross on their way over a house of these boxes [n, 5]. Boxes that touch or overlap are one room: passing from
    one to the next crosses no outer wall. What counts is how often the way as a whole goes in and out, so it does not matter where a corner of
    the path lies, also if it lies on the wall itself."""
    return np.concatenate([np.zeros(0), *(_crossed(points[i:i + CHUNK], count[i:i + CHUNK], boxes) for i in range(0, len(points), CHUNK))])


def _crossed(points, count, boxes):
    segments = int(count.max())
    a, d = points[:, :segments], np.diff(points[:, :segments + 1], axis=1)                # [P, S, 3]
    low, high = np.c_[boxes[:, 0], boxes[:, 2], np.full(len(boxes), -1.0)], boxes[:, [1, 3, 4]]
    with np.errstate(divide="ignore", invalid="ignore"):
        t0, t1 = ((side - a[:, :, None]) / d[:, :, None] for side in (low, high))          # [P, S, n, 3]
    t0, t1 = np.where(np.isnan(t0), -np.inf, t0), np.where(np.isnan(t1), np.inf, t1)       # along a face counts as inside it
    enter, leave = (v.clip(0, 1) for v in (np.minimum(t0, t1).max(3), np.maximum(t0, t1).min(3)))
    small = MM / np.maximum(np.linalg.norm(d, axis=2), 1e-9)[:, :, None]                   # 1 mm, as a share of the segment
    used = (np.arange(segments) < count[:, None])[:, :, None] & (leave > enter + small)
    # The way is measured in segments: from s + enter to s + leave it is in the box. Stretches that meet are one stay inside
    s, width = np.arange(segments)[None, :, None], len(points)
    begin, end, slack = (np.broadcast_to(v, used.shape).reshape(width, -1) for v in (np.where(used, s + enter, np.inf), s + leave, small))
    order = np.argsort(begin, 1)
    begin, end, slack = (np.take_along_axis(v, order, 1) for v in (begin, end, slack))
    starts_inside = _within(points[:, 0], low + MM, high - MM)                              # a station on the facade is outside
    until, walls = np.full(width, -np.inf), np.zeros(width)
    for f, g, e in zip(begin.T, end.T, slack.T):
        there = np.isfinite(f)
        anew = there & (f > until + e)                                                     # not a part of the stay before
        walls += anew & np.isfinite(until)                                                 # it had come out
        walls += anew & ~(starts_inside & (f <= e))                                        # and goes in, unless the way began inside
        until = np.where(there, np.maximum(until, g), until)
    ends_inside = _within(points[np.arange(width), count], low, high)
    return walls + (np.isfinite(until) & ~ends_inside)


def _within(p, low, high) -> np.ndarray:
    """[P]: positions in one of the boxes."""
    return ((p[:, None] >= low) & (p[:, None] <= high)).all(2).any(1)
