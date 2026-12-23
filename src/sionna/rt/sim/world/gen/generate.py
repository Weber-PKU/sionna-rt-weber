"""Make a world from its description, channels/<site>/worlds/<id>.yaml, and save it if nothing touches anything.

    seed, duration_ms     duration_ms: a multiple of 10
    scene                 export variant the bodies must keep clear of, such as rt
    scene_version         version of the scene that has it, by default the site's current one
    ue_mount_m            where a user's device sits on its carrier, [forward, left, up] in m: one place for all, or one per
                          class; left out, users.MOUNTS
    scripted              bodies one by one: class, asset_id, waypoints; optional carries_ue, ue_seed, ue_mount_m, start_ms,
                          end_ms; instead of waypoints also at [x, y], heading_deg and speed_mps; for people inside a building also building, its name, and floor (1: the ground floor);
                          speed_limit_kmh for this body alone
    storey_m              height of the storeys of all buildings, 3 m if left out
    crowd                 a population of the streets (crowd.py); profile names a file with shared settings
    levels, meshes, obstacles, no_go, fixture, layout_version, speed_limit_kmh: see clearance.py
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import yaml

from ..generated import STEP_MS
from ..users import mount_of
from .clearance import Clearance
from .crowd import populate
from .tracks import straight, through_waypoints

MAX_TRIANGLES = 50_000                            # of all bodies together; more would slow every launch


def generate(path, output=None) -> dict:
    """Make the world of a YAML file and save it to `output` (default: <file without .yaml>/data). Returns
    {agents, users, triangles, seconds}."""
    start, path = time.perf_counter(), Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    world = Builder(cfg)
    for i, spec in enumerate(cfg.get("scripted", [])):
        touched = world.add_scripted(spec)
        if touched:
            raise ValueError(f"{path.stem} agent {i} failed clearance against {touched}")
    info = populate(world, _crowd_settings(cfg["crowd"], path.parent)) if "crowd" in cfg else {}
    world.save(Path(output) if output else path.with_suffix("") / "data", info)
    return {"agents": len(world.agents), "users": len(world.ues), "triangles": world.triangles(), "seconds": time.perf_counter() - start}


def describe_new(file, based_on: str | None, bodies: list[dict]) -> None:
    """Writes the YAML file of a new world: that of the world `based_on` beside it, or an empty second of the site's current scene, with more
    scripted `bodies`."""
    file = Path(file)
    if file.exists():
        raise ValueError(f"{file} exists; give the new world another name")
    if based_on:
        cfg = yaml.safe_load((file.parent / f"{based_on}.yaml").read_text(encoding="utf-8"))
    else:
        from ...data.site import site_scene
        scene = site_scene()
        cfg = {"seed": 0, "duration_ms": 1000, "scene": scene["rt_dir"], "scene_version": scene["version"]}
    cfg["scripted"] = [*cfg.get("scripted", []), *bodies]
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _crowd_settings(crowd: dict, folder: Path) -> dict:
    if "profile" not in crowd:
        return crowd
    return {**yaml.safe_load((folder / crowd["profile"]).read_text(encoding="utf-8")), **crowd}


class Builder:
    """A world while it is made: bodies are added one at a time, each only if it touches nothing."""

    def __init__(self, cfg: dict):
        self.cfg, self.duration = cfg, cfg["duration_ms"]
        if type(self.duration) is not int or self.duration <= 0 or self.duration % STEP_MS:
            raise ValueError(f"duration_ms must be a positive multiple of {STEP_MS}")
        self.clear = Clearance(cfg["scene"], cfg)
        self.rng = np.random.default_rng(cfg["seed"])
        self.agents, self.ues, self.tracks = [], [], []

    def add_scripted(self, spec: dict) -> str | None:
        """Add a body of the `scripted` list; None, or what it would touch."""
        start, end = spec.get("start_ms", 0), spec.get("end_ms", self.duration)
        if any(type(t) is not int or t % STEP_MS for t in (start, end)) or not 0 <= start < end <= self.duration:
            raise ValueError(f"start_ms and end_ms must be multiples of {STEP_MS} within the world")
        if "waypoints" in spec:
            return self.add(spec, through_waypoints(spec["waypoints"], end - start))
        if "at" not in spec:
            raise ValueError("a scripted body needs waypoints, or the place `at` which it stands or starts")
        facing = math.radians(spec.get("heading_deg", 0.0))
        return self.add(spec, straight(spec["at"], [math.cos(facing), math.sin(facing)], spec.get("speed_mps", 0.0), end - start))

    def _upstairs(self, spec: dict, track: dict) -> dict:
        """What agents.json says of the floor that a body is on, and the track lifted to it; {} for a body in the street."""
        if "building" not in spec:
            return {}
        x, y, z = self.clear.houses.place(spec["building"], spec.get("floor", 1), track["position"][0, :2])
        track["position"] = track["position"] + [0, 0, z]
        return {"building": self.clear.houses.named(spec["building"]).name, "floor": int(spec.get("floor", 1))}

    def add(self, spec: dict, track: dict) -> str | None:
        """Add a body with its track; None, or what it would touch."""
        k, uid = len(self.agents), len(self.ues)
        start = spec.get("start_ms", 0)
        end = start + (len(track["yaw"]) - 1) * STEP_MS
        if not 0 <= start < end <= self.duration or start % STEP_MS:
            raise ValueError("the time a body is present must fit the world and its samples")
        carries = spec.get("carries_ue", False)
        if spec["asset_id"] not in self.clear.assets:
            raise ValueError(f"there is no body {spec['asset_id']}: take one of {', '.join(self.clear.assets)}")
        own = self.clear.assets[spec["asset_id"]].get("ue_mount_m")
        mount = mount_of(spec["class"], spec.get("ue_mount_m", self.cfg.get("ue_mount_m")), own) if carries else None
        agent = dict(id=k, asset_id=spec["asset_id"], carries_ue=carries, appearance_ms=start, departure_ms=end, ue_mount_m=mount,
                     **{"class": spec["class"]}, **self._upstairs(spec, track), **spec.get("info", {}))
        if "speed_limit_kmh" in spec:
            agent["speed_limit_kmh"] = spec["speed_limit_kmh"]
        touched = self.clear.check(agent, track)
        if touched:
            return touched
        if carries:
            self.ues.append(dict(id=uid, agent_id=k, ue_seed=spec.get("ue_seed", uid)))
        self.agents.append(agent)
        self.tracks.append(track)
        return None

    def triangles(self) -> int:
        return sum(self.clear.assets[a["asset_id"]]["triangles"] for a in self.agents)

    def save(self, folder: Path, info: dict) -> None:
        """Write agents.json and traj.npz (generated.py says what they hold). info: more fields for agents.json."""
        if self.triangles() > MAX_TRIANGLES:
            raise ValueError(f"{self.triangles()} triangles exceed {MAX_TRIANGLES}")
        where = {k: self.cfg[k] for k in ("scene", "scene_version") if k in self.cfg}
        if any("building" in a for a in self.agents):
            where["storey_m"] = self.clear.houses[0].storey_m
        meta = dict(seed=self.cfg["seed"], duration_ms=self.duration, **where, agents=self.agents, ues=self.ues, triangles=self.triangles(), **info)
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / "traj.npz", **self._arrays())
        (folder / "agents.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    def _arrays(self) -> dict:
        time_ms = np.arange(0, self.duration + 1, STEP_MS, dtype=np.int64)
        shape = len(time_ms), len(self.agents)
        out = dict(time_ms=time_ms, present=np.zeros(shape, bool), position=np.zeros((*shape, 3)), velocity=np.zeros((*shape, 3)),
                   yaw=np.zeros(shape), yaw_rate=np.zeros(shape))
        for a, track in zip(self.agents, self.tracks):
            when = slice(a["appearance_ms"] // STEP_MS, a["departure_ms"] // STEP_MS + 1)
            out["present"][when, a["id"]] = True
            for key, values in track.items():
                out[key][when, a["id"]] = values
        return out
