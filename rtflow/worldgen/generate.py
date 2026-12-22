"""Build worlds in memory. Save only after every swept volume passes."""
import json
from pathlib import Path
import time

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator
import yaml

from . import STEP_MS
from .check import Clearance


def scripted(spec, duration):
    start = spec.get("start_ms", 0)
    end = spec.get("end_ms", duration)
    if any(type(t) is not int or t % STEP_MS for t in (start, end)) or not 0 <= start < end <= duration:
        raise ValueError("invalid start or end tick")
    wp = np.asarray(spec["waypoints"], float)
    if len(wp) == 1:
        wp = np.vstack([wp, wp])
        wp[-1, 0] = end-start
        if wp[0, 3]:
            raise ValueError("a moving agent needs at least two waypoints")
    t, _, _, speed, yaw = wp.T
    if t[0] != 0 or t[-1] != end-start or (t % STEP_MS).any() or (speed < 0).any():
        raise ValueError("waypoints must span the active ticks with nonnegative speeds")
    yaw = np.unwrap(np.deg2rad(yaw))
    direction = np.column_stack([np.cos(yaw), np.sin(yaw)])
    xy = CubicHermiteSpline(t/1000, wp[:, 1:3], direction*speed[:, None])
    heading = PchipInterpolator(t/1000, yaw)
    at = np.arange(0, end-start+1, STEP_MS)/1000
    return dict(position=np.column_stack([xy(at), np.zeros_like(at)]),
                velocity=np.column_stack([xy(at, 1), np.zeros_like(at)]),
                yaw=heading(at), yaw_rate=heading(at, 1))


class Builder:
    def __init__(self, cfg):
        self.cfg = cfg
        self.duration = cfg["duration_ms"]
        if type(self.duration) is not int or self.duration <= 0 or self.duration % STEP_MS:
            raise ValueError("duration must be a positive multiple of 10 ms")
        self.clear = Clearance(cfg["scene"], cfg)
        self.agents, self.ues, self.tracks = [], [], []
        self.rng = np.random.default_rng(cfg["seed"])

    def add(self, spec, track=None):
        if track is None:
            track = scripted(spec, self.duration)
        k = len(self.agents)
        start = spec.get("start_ms", 0)
        end = start+(len(track["yaw"])-1)*STEP_MS
        if not (0 <= start < end <= self.duration) or start % STEP_MS:
            raise ValueError("active span must fit the world on the sample grid")
        ue = spec.get("carries_ue", False)
        if ue and spec.get("ue_mount_m", self.cfg["ue_mount_m"]) is None:
            raise ValueError("missing UE mount")
        a = dict(id=k, asset_id=spec["asset_id"], carries_ue=ue, appearance_ms=start, departure_ms=end,
                 ue_mount_m=spec.get("ue_mount_m", self.cfg["ue_mount_m"]) if ue else None,
                 **{"class": spec["class"]}, **spec.get("info", {}))
        reason = self.clear.check(a, track)
        if reason:
            return reason
        if ue:
            uid = len(self.ues)
            self.ues.append(dict(id=uid, agent_id=k, ue_seed=spec.get("ue_seed", uid)))
        self.agents.append(a)
        self.tracks.append(track)
        return None

    def save(self, path, info):
        count = sum(self.clear.assets[a["asset_id"]]["triangles"] for a in self.agents)
        if count > 50000:
            raise ValueError(f"{count} triangles exceed test budget")
        meta = dict(seed=self.cfg["seed"], duration_ms=self.duration, scene=self.cfg["scene"],
                    agents=self.agents, ues=self.ues, triangles=count, **info)
        tick = np.arange(0, self.duration+1, STEP_MS, dtype=np.int64)
        shape = len(tick), len(self.agents)
        arrays = dict(time_ms=tick, present=np.zeros(shape, bool))
        for key in ("position", "velocity", "yaw", "yaw_rate"):
            arrays[key] = np.zeros(shape+((3,) if key in ("position", "velocity") else ()))
        for a, track in zip(self.agents, self.tracks):
            ix = slice(a["appearance_ms"]//STEP_MS, a["departure_ms"]//STEP_MS+1), a["id"]
            arrays["present"][ix] = True
            for key, values in track.items():
                arrays[key][ix] = values
        path.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path/"traj.npz", **arrays)
        (path/"agents.json").write_text(json.dumps(meta, indent=2)+"\n", encoding="utf-8")
        return count


def generate(path, output=None):
    before = time.perf_counter()
    path = Path(path)
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    builder = Builder(cfg)
    for i, spec in enumerate(cfg.get("scripted", [])):
        reason = builder.add(spec)
        if reason:
            raise ValueError(f"{path.stem} agent {i} failed clearance against {reason}")
    info = {}
    if "crowd" in cfg:
        from .crowd import populate
        crowd = cfg["crowd"]
        if "profile" in crowd:
            defaults = yaml.safe_load((path.parent/crowd["profile"]).read_text(encoding="utf-8"))
            crowd = {**defaults, **crowd}
        info = populate(builder, crowd)
    count = builder.save(output or path.with_suffix("")/"data", info)
    elapsed = time.perf_counter()-before
    print(f"{path.stem}  {len(builder.agents)} agents  {len(builder.ues)} UEs  {count} triangles  {elapsed:.3f} s")
    return elapsed
