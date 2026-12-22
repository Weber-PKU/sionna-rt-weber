"""What tools that read a finished tracked run share: the solved-set rules of RUN_FORMAT_4.md and
a solving setup (scene, agents, world, solver) rebuilt from the run folder. Used by track_check.py and track_export.py.
"""
from __future__ import annotations

import math

import numpy as np


def window(info: dict):
    T = dict(info["time"])
    T.setdefault("lookahead_ms", T["discovery_ms"])          # runs before 2026-12-20 09:00 discovered one step ahead
    T.setdefault("diffuse_discovery_ms", 20)
    return {k: int(T[k]) for k in ("start_ms", "stop_ms", "block_ms", "preview_ms", "discovery_ms", "lookahead_ms",
                                   "keep_ms", "diffuse_discovery_ms")}


def _found_keys(tab: dict):
    """(keys, chain index) of every found tick, sorted: key = chain * 2^32 + tick. The ticks of a chain are stored in
    discovery order (ascending), so keys are sorted and one searchsorted answers "a found tick in [lo, hi]" for every
    chain at once. Cached in the table."""
    if "_fkeys" not in tab:
        ip = np.asarray(tab["found_indptr"], np.int64)
        ch = np.repeat(np.arange(len(ip) - 1, dtype=np.int64), np.diff(ip))
        keys = (ch << 32) + np.asarray(tab["found_ticks"], np.int64)
        if len(keys) > 1 and (np.diff(keys) < 0).any():                     # not expected; keep the rule exact anyway
            keys = np.sort(keys)
        tab["_fkeys"] = keys
    return tab["_fkeys"]


class _Cursor:
    """Per chain, the index of its first found tick >= lo, for a lower bound lo that mostly grows (ticks in order): one
    searchsorted when lo goes back, else a few vectorised steps forward. Answers "a found tick in [lo, hi]"."""

    def __init__(self, tab: dict):
        self.ft = np.asarray(tab["found_ticks"], np.int64)
        ip = np.asarray(tab["found_indptr"], np.int64)
        self.end = ip[1:]
        self.ptr, self.lo = None, None
        self.c = np.arange(len(ip) - 1, dtype=np.int64)
        self.tab = tab

    def found_in(self, lo: int, hi: int) -> np.ndarray:
        if self.ptr is None or lo < self.lo:
            keys = _found_keys(self.tab)
            self.ptr = np.searchsorted(keys, (self.c << 32) + lo, side="left")
        else:
            live = np.nonzero(self.ptr < self.end)[0]
            while len(live):
                step = self.ft[self.ptr[live]] < lo
                if not step.any():
                    break
                live = live[step]
                self.ptr[live] += 1
                live = live[self.ptr[live] < self.end[live]]
        self.lo = lo
        ok = self.ptr < self.end
        out = np.zeros(len(ok), bool)
        out[ok] = self.ft[self.ptr[ok]] <= hi
        return out


def _found_in(tab: dict, lo, hi, which: str = "keep") -> np.ndarray:
    """Per chain: a found tick in [lo, hi]; one cursor per kind of query (`which`), cached in the table."""
    key = f"_cursor_{which}"
    if key not in tab:
        tab[key] = _Cursor(tab)
    return tab[key].found_in(math.ceil(lo), math.floor(hi))


def solved_set_rule(tab: dict, t, w: dict):
    """Chains solved at the time t (ms): a found tick in [t - keep_ms, D_t], D_t the first discovery >= t + lookahead_ms (or the
    last of the window). Returns the mask over the chain table and D_t. (Vectorised 2026-12-20; same mask as the
    per-chain loop it replaces, checked on the pilot run.)"""
    t0, t1, D1, LA, KEEP = w["start_ms"], w["stop_ms"], w["discovery_ms"], w["lookahead_ms"], w["keep_ms"]
    Dt = min(t0 + math.ceil((t + LA - t0) / D1) * D1, t1)
    if t - KEEP > Dt:
        return np.zeros(len(tab["ue"]), bool), Dt
    return _found_in(tab, t - KEEP, Dt), Dt


def diffuse_active(tab: dict, t, w: dict) -> np.ndarray:
    """Diffuse chains solved at the time t (as track_run's preview): static ones by the solved-set rule and first found no
    later than t + keep_ms; chains touching an agent only if the diffuse launch at floor(t / spacing) found them."""
    act, _ = solved_set_rule(tab, t, w)
    near = int(t // w["diffuse_discovery_ms"]) * w["diffuse_discovery_ms"]
    dyn_ok = _found_in(tab, near, near, which="near")
    return act & np.where(tab["dyn"], dyn_ok, tab["first_ms"] <= t + w["keep_ms"])


def run_world(R):
    """The world of a run from the run's own copy (world/, scene/agents/), so a finished run needs no site folder."""
    from rtlib.world import load_world
    spec = R.run["world"]["spec"]
    if spec.get("kind") != "generated" or not (R.dir / "world" / "traj.npz").exists():
        return load_world(spec)                                       # test worlds: described by the spec itself
    from worldgen import World
    parts = [dict(agent=int(o["agent"]), part=o["part"], name=o["name"], entry=o["entry"],
                  ply=str(R.dir / "scene" / "agents" / f"{o['part']}.ply"))
             for _, o in sorted(R.objects.items(), key=lambda kv: int(kv[0])) if o.get("dynamic")]
    parts.sort(key=lambda p: p["agent"])
    return World(R.dir / "world", spec.get("ue_orientation", "random"), parts=parts)


class Solving:
    """Scene, agents, world and a PathSolver rebuilt from a run's own copies (sionna-rt 2.2.1+weber.3, GPU); only the
    material library comes from rtflow, by the version the run names."""

    def __init__(self, R):
        import sionna.rt as rt
        from rtlib.materials import load_library
        from rtlib.scene import load_campus
        from rtlib.track import LiveIds
        from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
        import importlib.metadata as md
        info = R.run
        have = md.version("sionna-rt")
        if "weber.3" not in have:
            raise SystemExit(f"re-solving needs sionna-rt 2.2.1+weber.3; this environment has {have}")
        self.rt, self.R, self.info = rt, R, info
        sc = info["scene"]
        self.scene, _ = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True),
                                    info["library_version"], info["frequency_hz"], xml=R.dir / "scene" / "scene.xml")
        self.world = run_world(R)
        self.agents = None
        if self.world.agent_parts():
            from rtlib.agents import AgentObjects
            self.agents = AgentObjects(self.scene, self.world.agent_parts(), load_library(info["library_version"]),
                                       info["frequency_hz"])
        self.dyn_ids = ({int(o.object_id): int(ag) for o, ag in zip(self.agents.objs, self.agents.agent)}
                        if self.agents is not None else {})
        self.ids = LiveIds(self.scene, R.objects)
        from rtlib.blockage import shading_of
        self.shade = shading_of(self.agents, self.dyn_ids, info["frequency_hz"]) if info.get("blockage") == "knife_edge" else None
        SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000
        self.solver = rt.PathSolver()
        self.ue_set = set(info.get("ue_ids") or [])

    def pose(self, t, bare: bool = False):
        """Place the bodies as they stand at t ms (bare: take them out of the scene)."""
        if self.agents is None:
            return None
        ps = self.world.pose(t)
        self.agents.set_poses(ps.position, ps.yaw, ps.velocity, np.zeros_like(ps.present) if bare else ps.present)
        return ps

    def ue_rows(self, t):
        uid, pos, vel, ort = self.world.ue_state(t)
        o = [i for i in np.argsort(uid) if not self.ue_set or int(uid[i]) in self.ue_set]
        return [int(uid[i]) for i in o], pos[o], vel[o], ort[o]

    def live_tab(self, tab: dict) -> dict:
        return {**tab, "objects": self.ids.live(tab["objects"]), "ue": tab["ue"].astype(np.int64)}

    def solve(self, stations: list, tabs: list, sels: list, t, n: int, uid, pos, vel, points: bool = False) -> list[dict]:
        """The chains `sels` of pass n (live_tab tables) at t ms, solved as the run did (rtlib.track.solve_stations)."""
        from rtlib.track import solve_stations
        return solve_stations(self.solver, self.scene, stations, tabs, sels, uid, pos, vel, pose=lambda bare: self.pose(t, bare),
                              shade=self.shade, points=points, strict_objects=(n != 3),
                              diffraction=bool(self.info[f"pass{n}"].get("diffraction", True)))

    def solve_diffuse(self, station: dict, tab: dict, sel: np.ndarray, t: int, ps, uid, pos, vel, tx_ports=None,
                      orientation=None) -> dict:
        """The diffuse chains `sel` of a station at tick t (agents already posed): dt.solve with isotropic ports of the
        station's real polarization (tx_ports, default V) and orientation, V/H upright at the UEs. The scatterers are
        geometry, so any polarization can be solved; the diffuse field is not linear in it (LESSONS 16), so it must be
        solved for the one that is used."""
        from rtlib import diffuse_track as dt
        from rtlib.devices import ISO_V, ISO_VH
        rt, scene = self.rt, self.scene
        for n in list(scene.transmitters):
            scene.remove(n)
        for n in list(scene.receivers):
            scene.remove(n)
        scene.tx_array = (tx_ports or ISO_V).to_sionna(); scene.rx_array = ISO_VH.to_sionna()
        scene.add(rt.Transmitter(name=station["name"], position=[float(v) for v in station["position"]],
                                 orientation=[float(v) for v in (station["orientation"] if orientation is None
                                                                         else orientation)]))
        for i, (p, v) in enumerate(zip(pos, vel)):
            scene.add(rt.Receiver(name=f"rx{i}", position=[float(x) for x in p], orientation=[0.0, 0.0, 0.0],
                                  velocity=[float(x) for x in v]))
        pa = self.live_tab(tab)
        pa["vloc"], pa["probs"], pa["dyn"] = tab["vloc"], tab["probs"], tab["dyn"]
        row_of = {u: k for k, u in enumerate(uid)}
        return dt.solve(self.solver, scene, pa, sel, np.array([row_of[int(u)] for u in tab["ue"][sel]], np.int64),
                        int(tab["samples_per_src"]), dyn_ids=self.dyn_ids, pose=ps)
