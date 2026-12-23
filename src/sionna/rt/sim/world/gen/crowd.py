"""A population for the streets of a layout: people walking, standing and crossing, cyclists and cars.

Every body is proposed at random and kept if it touches nothing, so the accepted trips are those that fit. The settings of a
crowd, with the sources of their numbers, are in the README of this folder.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..generated import DT, STEP_MS
from ..houses import draw_places
from ..layout import Road, roads
from .tracks import straight, then_turn, through_waypoints

PLACEMENTS = 2000                                 # proposals for one body before giving up
ROUTES_PER_SPEED = 50                             # a new speed only after so many routes: else long, fast trips lose out
END_MARGIN_M = {"car": 2.6, "pedestrian": 0.5, "cyclist": 1.0}        # half a body, at both ends of a road
KERB_M = 0.65                                     # a cyclist keeps this far from the right edge of the road


def populate(world, cfg: dict) -> dict:
    """Fill `world` (generate.Builder) with a crowd; returns what agents.json records about it."""
    crowd = Crowd(world, cfg)
    first_ue = len(world.ues)
    crowd.walkers_of_the_section()
    for j in range(cfg["crossings"]):
        crowd.insert("pedestrian", "crossing", j, lambda v: crowd.crossing(v, j))
    for j in range(crowd.count["standing"]):
        crowd.insert("standing", "standing", j, lambda v: crowd.standing(j), j < cfg["ue_counts"]["standing"])
    for kind in ("car", "cyclist", "pedestrian"):
        for j in range(crowd.count[kind]):
            ue = j < cfg["ue_counts"].get(kind, 0)
            crowd.insert(kind, "through", j, lambda v: crowd.through(kind, v, ue), ue)
    for j in range(cfg["ue_counts"].get("indoor", 0)):
        crowd.insert("pedestrian", "indoor", j, lambda v: crowd.indoors(), True)
    if len(world.ues) - first_ue != sum(cfg["ue_counts"].values()):
        raise ValueError("UE quotas exceed available agents")
    return dict(section=dict(level=cfg["level"], area_m2=crowd.section.area, pedestrians=crowd.section.people),
                proposals=crowd.proposals)


@dataclass
class Section:
    """A stretch of sidewalk that starts with a given number of walkers (its level of service)."""
    x: float
    y: float
    width: float
    length: float
    people: int = field(default=0)

    @property
    def area(self) -> float:
        return self.width * self.length

    def holds(self, x: float, y: float) -> bool:
        return self.x <= x <= self.x + self.width and self.y <= y <= self.y + self.length


class Crowd:
    def __init__(self, world, cfg: dict):
        self.world, self.cfg, self.rng = world, cfg, world.rng
        area = world.clear.layout["user_area"]
        self.sidewalk = area["sidewalk_width_m"]
        self.roads = [r for r in roads(world.clear.layout) if _inside(r, area["modelled_area"])]
        self.section = Section(*cfg["section_xywh_m"])
        self.section.people = round(self.section.area / cfg["space_m2"][cfg["level"]])
        self.count = self._numbers()
        self.proposals = 0

    def _numbers(self) -> dict:
        """Bodies per class: a density per kilometre of road; the walkers of the section and the crossings are part of it."""
        road_km = sum(r.hi - r.lo for r in self.roads) / 1000
        count = {kind: round(density * road_km) for kind, density in self.cfg["agents_per_road_km"].items()}
        if any(n < 0 for n in count.values()):
            raise ValueError("negative population")
        count["pedestrian"] -= self.section.people + self.cfg["crossings"]
        if count["pedestrian"] < 0:
            raise ValueError("insufficient pedestrians for the requested section and crossings")
        return count

    # -------------------------------------------------------------------------------------------- placing bodies
    def insert(self, kind: str, route: str, index: int, propose, ue: bool = False) -> None:
        """Propose trips (propose(speed) -> (start_ms, track, extra) or None) until one touches nothing."""
        for attempt in range(PLACEMENTS):
            self.proposals += 1
            if attempt % ROUTES_PER_SPEED == 0:
                v = 0 if kind == "standing" else self.speed(kind)
            trip = propose(v)
            if trip is None:
                continue
            start, track, extra = trip
            if start == 0 and "building" not in extra and self.section.holds(*track["position"][0, :2]):       # the section starts with its own people only
                continue
            if self._add(kind, route, v, ue, track, start, **extra) is None:
                return
        raise ValueError(f"could not place {kind} {route} {index} after {PLACEMENTS} proposals")

    def _add(self, kind: str, route: str, speed: float, ue: bool, track: dict, start: int = 0, **extra) -> str | None:
        indoors = {k: extra.pop(k) for k in ("building", "floor") if k in extra}
        spec = {"class": kind, "asset_id": self._asset(kind), "carries_ue": ue, "start_ms": start, **indoors,
                "info": {"route": route, "cruise_mps": speed, **extra}}
        return self.world.add(spec, track)

    def _asset(self, kind: str) -> str:
        """The body of the next one of a class: always the same, or one of several by their shares, as in {saloon: 0.6, suv: 0.4}."""
        given = self.cfg["assets"][kind]
        if isinstance(given, str):
            return given
        share = np.array(list(given.values()), float)
        return str(self.rng.choice(list(given), p=share / share.sum()))

    def walkers_of_the_section(self) -> None:
        """Parallel streams of walkers, evenly spread, the faster ones ahead so that nobody has to overtake."""
        s, streams, placed = self.section, self.cfg["streams"], 0
        for stream in range(streams):
            n = len(range(stream, s.people, streams))
            speeds = sorted([self.speed("pedestrian") for _ in range(n)], reverse=True)
            x = s.x + (stream + 0.5) * s.width / streams
            for j, v in enumerate(speeds):
                y = s.y + (j + self.rng.uniform(0.25, 0.75)) * s.length / n
                self.proposals += 1
                touched = self._add("pedestrian", "section", v, placed < self.cfg["ue_counts"]["section"],
                                    straight([x, y], [0, -1], v, self.world.duration), road=0)
                if touched:
                    raise ValueError(f"section blocked by {touched}")
                placed += 1

    # -------------------------------------------------------------------------------------------- trips
    def speed(self, kind: str) -> float:
        """A draw from the class's normal law, in m/s, above 0 and at most its cap."""
        law = self.cfg["speeds"][kind]
        for _ in range(10000):
            v = self.rng.normal(law["mean"], law["sd"])
            if 0 < v <= law.get("cap", np.inf):
                return v / (3.6 if law["unit"] == "km/h" else 1)
        raise ValueError(f"empty speed distribution of {kind}")

    def through(self, kind: str, v: float, ue: bool):
        """Along a road at constant speed. Walkers and users are present throughout; others may enter late or leave early."""
        rng, whole = self.rng, self.world.duration
        road = self.roads[rng.integers(len(self.roads))]
        sign = rng.choice([-1, 1])
        margin = END_MARGIN_M[kind]
        if kind == "pedestrian":
            lane = rng.choice([-1, 1]) * (road.half_width + rng.uniform(0.8, self.sidewalk - 0.5))
        else:                                                                      # on the right
            lane = (1 if road.axis else -1) * sign * (road.half_width / 2 if kind == "car" else road.half_width - KERB_M)
        room = road.hi - road.lo - 2 * margin
        fits = room >= v * whole / 1000
        if not fits and (ue or kind == "pedestrian"):
            return None
        active = whole if fits else min(whole, int(0.9 * room / v / DT) * STEP_MS)
        if active < min(whole, self.cfg["min_active_ms"]):
            return None
        start = int(rng.integers((whole - active) // STEP_MS + 1)) * STEP_MS
        s = rng.uniform(road.lo + margin, road.hi - margin - active * v / 1000)
        if sign < 0:
            s += active * v / 1000
        order = 1 - 2 * road.axis                                                  # [along, across] to [x, y]
        return start, straight([s, road.centre + lane][::order], [sign, 0][::order], v, active), dict(road=road.index)

    def crossing(self, v: float, index: int):
        """Walk west to the kerb of the main road, wait, cross, and turn onto the sidewalk on the other side."""
        cfg, rng, whole = self.cfg, self.rng, self.world.duration
        law, turn = cfg["wait"], cfg["turn_ms"]
        wait = int(rng.choice(law["seconds"], p=law["probability"])) * 1000
        ramp = law["ramp_ms"]
        x0, x1 = cfg["cross_x_m"]
        y = cfg["cross_y_m"][index % len(cfg["cross_y_m"])]
        cross = int(np.ceil(((x0 - x1) / v + ramp / 2000) / DT)) * STEP_MS
        room = whole - cross - wait - ramp - turn
        if room < STEP_MS:
            return None
        approach = min(cfg["approach_ms"], room)
        start = int(rng.integers((room - approach) // STEP_MS + 1)) * STEP_MS
        stopped, end = approach + ramp, approach + ramp + wait + cross
        dx = v * ramp / 2000                                                       # covered while braking, or starting again
        track = through_waypoints([[0, x0 + dx + v * approach / 1000, y, v, 180], [approach, x0 + dx, y, v, 180],
                                   [stopped, x0, y, 0, 180], [stopped + wait, x0, y, 0, 180], [stopped + wait + ramp, x0 - dx, y, v, 180],
                                   [end, x0 + dx - v * cross / 1000, y, v, 180]], end)
        return start, then_turn(track, -np.sign(y) * np.pi / 2, turn, v), dict(wait_ms=wait, stop_ms=start + stopped)

    def indoors(self):
        """On a floor of a building, both drawn by the rule of TR 38.901 (houses.draw_places): straight on at the speed that "indoor" gives, 3 km/h
        if it gives none, or standing."""
        place, = draw_places(self.world.clear.houses, 1, self.rng)
        v = self.cfg.get("indoor", {}).get("speed_kmh", 3.0) / 3.6
        facing = self.rng.uniform(-np.pi, np.pi)
        return 0, straight(place["position"], [np.cos(facing), np.sin(facing)], v, self.world.duration), {**{k: place[k] for k in ("building", "floor", "depth_m")}, "cruise_mps": v}

    def standing(self, index: int):
        """At a random point of one of the sites where people stand, facing anywhere."""
        kinds = list(self.cfg["standing_sites"])
        kind = kinds[index % len(kinds)]
        sites = self.cfg["standing_sites"][kind]
        x, y, w, d = sites[self.rng.integers(len(sites))]
        p = self.rng.uniform([x, y], [x + w, y + d])
        facing = self.rng.uniform(-np.pi, np.pi)
        return 0, straight(p, [np.cos(facing), np.sin(facing)], 0, self.world.duration), dict(site=kind)


def _inside(road: Road, area: dict) -> bool:
    low, high = area["yx"[road.axis]]
    return low <= road.centre <= high
