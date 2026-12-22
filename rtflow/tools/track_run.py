"""Tracked world run (format campus_rt.rt_run/4, RUN_FORMAT_4.md): production mode of path tracking (item 66).

One process, one GPU, one world window. Every `discovery_ms` the first pass (and the third, if any) is launched from
every station to every UE present and its chains join the station's pool; every `diffuse_discovery_ms` the diffuse
pass is launched and its chains (fixed scatterers) join the diffuse pool. Every 1 ms tick the first/third-pass pool is
solved (sionna-rt 2.2.1+weber.3, PathSolver.evaluate_chains) and the solutions are stored per link in blocks of
`block_ms`. Discovery runs one step ahead, so chains found at D are also solved in (D - discovery_ms, D]. A chain
leaves the solved pool `keep_ms` after the last discovery that found it. Every `preview_ms` the strongest paths of all
passes, with their points, are stored for viewing (the diffuse pass is solved only there; it is re-solved on export).

Monitor (monitor.jsonl, one line per discovery and station): the power share of launched paths whose chain no earlier
discovery found (new_share; alarm above `miss_alarm`) and, at discovery ticks, the launched paths missing from the
solution (missed_share).

Job file (JSON; every field, its default and the production settings: rtlib/jobspec.py; tools/job.py writes and checks
one): name, note, site, scene {version, detail, clutter, rt_dir}, library_version, sionna_rt,
world (rtlib.world spec), window {start_ms, stop_ms}, stations (names; default all of stations_file), stations_file,
ues (UE ids of the world to link; default all; the other carriers stay in the world as bodies),
system (optional antennas, rtlib.devices.job_antennas; default 64 cross-polarised station ports and one
cross-polarised user pair), pass1, pass2, pass3 (optional, with transmit_entries), guard, and the spacings of
jobspec.TRACKED (discovery_ms, block_ms, preview_ms, ...).
Resumes from state/ (written at every block end; monitor.jsonl is cut back to its length at that checkpoint).
progress.json (rewritten at every block end): ticks done, seconds so far over all sessions, an estimate of the rest.
Usage (from the site folder, sionna_weber3 env, GPU): python -s $RTFLOW/tools/track_run.py <job.json> <run_dir>
"""
from __future__ import annotations

import json
import math
import pickle
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib import jobspec  # noqa: E402
from rtlib.paths import code_version, site_id, site_root, site_version  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
sys.path.insert(0, str(CODE / "tools"))
C = 299792458.0
DEFAULTS = jobspec.TRACKED


def strict(o):
    if isinstance(o, dict):
        return {str(k): strict(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strict(v) for v in o]
    if isinstance(o, np.ndarray):
        return strict(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def top_rows(link, a, k):
    """Indices of the k strongest rows per link, and the kept power share per link."""
    pw = (np.abs(a) ** 2).sum((1, 2))
    keep, share = [], {}
    for l in np.unique(link):
        m = np.nonzero(link == l)[0]
        o = m[np.argsort(-pw[m])[:k]]
        keep.append(o); share[int(l)] = float(pw[o].sum() / max(pw[m].sum(), 1e-300))
    return (np.sort(np.concatenate(keep)) if keep else np.zeros(0, np.int64)), share


def stations_of(job: dict) -> list[dict]:
    """The stations: the job's stations_file (a links or probes file), else the site's links_v1.json, else its newest layout."""
    f = ROOT / (job.get("stations_file") or f"channels/{site_id()}/links_v1.json")
    if f.exists():
        return json.loads(f.read_text())["base_stations"]
    from rtlib.layout import base_stations, load_layout
    return [{"name": b["name"], "position": b["position"].tolist(), "orientation": b["orientation"].tolist()}
            for b in base_stations(load_layout(version=None))]


def main():
    job = jobspec.load(sys.argv[1], ROOT)
    grid = jobspec.system(job)
    cfg = {**DEFAULTS, **{k: job[k] for k in DEFAULTS if k in job}}
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    import importlib.metadata as md
    have = md.version("sionna-rt")
    if job.get("sionna_rt") and have != job["sionna_rt"]:
        sys.exit(f"job {job['name']} needs sionna-rt {job['sionna_rt']}; this env has {have}")
    if "weber.3" not in have:
        sys.exit(f"path tracking needs sionna-rt 2.2.1+weber.3, this env has {have}")
    D1, D2, PV, BLK, KEEP, LA = (cfg[k] for k in ("discovery_ms", "diffuse_discovery_ms", "preview_ms", "block_ms",
                                                    "keep_ms", "lookahead_ms"))
    assert D2 % D1 == 0 and PV % D2 == 0 and BLK % D1 == 0 and LA % D1 == 0, "spacings must be multiples"
    from stage3_run import GpuPeak
    mon = GpuPeak(); mon.start()
    t_start = time.time()

    import sionna.rt as rt
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    from rtlib import diffuse_track as dt
    from rtlib.devices import ISO_VH, job_antennas
    from rtlib.materials import load_library
    from rtlib.scene import load_campus, scene_xml
    from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig
    from rtlib.track import LiveIds, Pool, chains_of_raw, evaluate, set_devices
    from rtlib.trackrun import FORMAT, PREVIEW_FORMAT, BlockWriter, save_chains, sha256
    from rtlib.world import load_world

    panel, ue_ant, diff_ports = job_antennas(job)
    sc = job["scene"]; lib_v = job.get("library_version", 1)
    scene, obj_entry = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), lib_v,
                                   grid["carrier_hz"], rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(job["world"])
    t0_ms, t1_ms = int(job["window"]["start_ms"]), int(job["window"]["stop_ms"])
    assert t0_ms % PV == 0, "the window starts on a preview tick"
    st_all = stations_of(job)
    stations = [b for b in st_all if b["name"] in (job.get("stations") or [b["name"] for b in st_all])]
    guard = GuardConfig(**job.get("guard", {}))
    tr1 = GuardedTracer(scene, TraceConfig(**job["pass1"]), guard)
    tr3, allowed3 = None, set()
    if job.get("pass3"):
        from rtlib.transmission import object_ids
        p3 = dict(job["pass3"]); entries = p3.pop("transmit_entries")
        try:
            allowed3 = {int(x) for x in object_ids(scene, obj_entry, entries, load_library(lib_v))}
            tr3 = GuardedTracer(scene, TraceConfig(**p3), guard)
        except ValueError:
            tr3 = None
    p2 = dict(job["pass2"]) if job.get("pass2") else None
    agents = None
    if world.agent_parts():
        from rtlib.agents import AgentObjects
        agents = AgentObjects(scene, world.agent_parts(), load_library(lib_v), grid["carrier_hz"])
    dyn_ids = {int(o.object_id): int(ag) for o, ag in zip(agents.objs, agents.agent)} if agents is not None else {}

    # stable object ids: rank of the object's name (as tools/world_run.py)
    names = sorted(scene.objects)
    stable = {int(scene.objects[n].object_id): k for k, n in enumerate(names)}
    stable_of_live = -np.ones(max(stable) + 1, np.int64)
    for s_id, k in stable.items():
        stable_of_live[s_id] = k
    objs = {}
    for n, obj in scene.objects.items():
        objs[str(stable[int(obj.object_id)])] = strict({"name": n, "entry": obj_entry.get(n),
                                                        "material": obj.radio_material.name, "dynamic": False,
                                                        "agent": None, "part": None})
    if agents is not None:
        objs.update({str(stable[int(k)]): v for k, v in agents.object_table().items()})
    ids = LiveIds(scene, objs)

    # ------------------------------------------------------------------ index files
    ue_ids = world.ue_ids()
    if job.get("ues") is not None:
        missing = sorted(set(int(u) for u in job["ues"]) - set(int(u) for u in ue_ids))
        if missing:
            sys.exit(f"job {job['name']}: the world has no UEs {missing}")
        ue_ids = [u for u in ue_ids if int(u) in {int(x) for x in job["ues"]}]
    ue_set = {int(u) for u in ue_ids}
    links, first_pos = [], {}
    for t in range(t0_ms, t1_ms + 1, D1):                 # each UE's position when it first appears in the window
        i_, p_, _, _ = world.ue_state(t)
        for u, p in zip(i_, p_):
            if int(u) in ue_set:
                first_pos.setdefault(int(u), p)
    for b in stations:
        for u in ue_ids:
            ref = first_pos.get(u)
            links.append({"id": len(links), "station": b["name"], "ue": int(u),
                          "tau_ref_s": None if ref is None else float(np.linalg.norm(np.asarray(b["position"]) - ref) / C)})
    link_of = {(l["station"], l["ue"]): l["id"] for l in links}
    tau_ref = {l["id"]: l["tau_ref_s"] for l in links}
    if not (out / "run.json").exists():
        src = scene_xml(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), rt_dir=sc.get("rt_dir", "rt"))
        (out / "scene").mkdir(exist_ok=True)
        shutil.copy(src, out / "scene" / "scene.xml")
        for f in src.parent.glob("*.ply"):
            shutil.copy(f, out / "scene" / f.name)
        (out / "world.json").write_text(json.dumps(strict(world.describe()), indent=1))
        if agents is not None:
            (out / "scene" / "agents").mkdir(exist_ok=True)
            for f in sorted({p["ply"] for p in world.agent_parts()}):
                shutil.copy(f, out / "scene" / "agents" / Path(f).name)
        if job["world"].get("kind") == "generated":
            from worldgen import WORLDS
            (out / "world").mkdir(exist_ok=True)
            for f in ("agents.json", "traj.npz"):
                shutil.copy(WORLDS / job["world"]["id"] / "data" / f, out / "world" / f)
        (out / "links.json").write_text(json.dumps(links, indent=0))
        (out / "stations.json").write_text(json.dumps([
            {"name": b["name"], "position": b["position"], "orientation": b["orientation"],
             "azimuth_deg": math.degrees(b["orientation"][0]), "downtilt_deg": math.degrees(b["orientation"][1]),
             "panel": panel.to_dict(),
             "traced_ports": {"pass1": ISO_VH.to_dict(), "pass2": diff_ports.to_dict(),
                              **({"pass3": ISO_VH.to_dict()} if tr3 else {})},
             # passes 1 and 3 are traced upright at the station, the diffuse pass at its real orientation
             "traced_orientation": {"pass1": [0.0, 0.0, 0.0], "pass2": [float(x) for x in b["orientation"]],
                                    **({"pass3": [0.0, 0.0, 0.0]} if tr3 else {})}} for b in stations], indent=1))
        (out / "objects.json").write_text(json.dumps(objs, indent=1))
    run = {"format": FORMAT, "name": job["name"], "note": job.get("note", ""), "site": job.get("site") or site_id(),
           "scene": sc, "library_version": lib_v, "frequency_hz": grid["carrier_hz"],
           "world": {"kind": world.kind, "ue_orientation": job["world"].get("ue_orientation", "random"),
                     "spec": job["world"]},
           "time": {"tick_s": 1e-3, "start_ms": t0_ms, "stop_ms": t1_ms, "solve_ms": 1, "discovery_ms": D1,
                    "diffuse_discovery_ms": D2, "lookahead_ms": LA, "keep_ms": KEEP, "block_ms": BLK, "preview_ms": PV},
           "pass1": job["pass1"], "pass2": job.get("pass2"), "pass3": job.get("pass3"),
           "pass_status": {"pass1": "tracked", "pass2": "scatterers" if p2 else "not_requested",
                           "pass3": "tracked" if tr3 else ("not_applicable" if job.get("pass3") else "not_requested")},
           "guard": job.get("guard", {}), "preview_top": cfg["preview_top"], "miss_alarm": cfg["miss_alarm"],
           "preview_diffuse": {k: cfg[f"preview_diffuse_{k}"] for k in ("share", "max", "min")},
           "vary_seed": cfg["vary_seed"],
           "object_ids": "stable: rank of the object name",
           "system": {"panel": panel.to_dict(), "ue": ue_ant.to_dict(),
                      **{k: grid[k] for k in ("num_prb", "scs_hz", "rbg_size")}},
           "stations": [b["name"] for b in stations], "ues": len(ue_ids), "ue_ids": [int(u) for u in ue_ids],
           "links": len(links),
           "sionna_rt": have, "host": platform.node(),
           "code_version": code_version(), "site_version": site_version()}

    # ------------------------------------------------------------------ state (resumable)
    passes = [1] + ([3] if tr3 else [])
    depth = {1: job["pass1"]["max_depth"], 3: job["pass3"]["max_depth"] if tr3 else 0}
    ck = out / "state" / "checkpoint.pkl"
    ckp = out / "state" / "pools.npz"
    if ck.exists() and ckp.exists():
        S = pickle.loads(ck.read_bytes())
        z = np.load(ckp)
        # the checkpoint holds stable object ids: live ids of static objects differ between processes (mesh load
        # order), so a resumed pool must be mapped to this process's ids
        live_of_stable = -np.ones(len(stable), np.int64)
        for l_id, k in stable.items():
            live_of_stable[k] = l_id

        def grp(prefix):
            g = {k[len(prefix):]: z[k] for k in z.files if k.startswith(prefix)}
            ob = g["objects"].astype(np.int64)
            g["objects"] = np.where(ob >= 0, live_of_stable[np.clip(ob, 0, len(live_of_stable) - 1)], -1)
            return g
        S["pools"] = {(b["name"], n): Pool.from_arrays(grp(f"p_{b['name']}_{n}_")) for b in stations for n in passes}
        S["dpools"] = {b["name"]: dt.DiffusePool.from_arrays(grp(f"d_{b['name']}_")) for b in stations} if p2 else {}
        S["sessions"] = S.get("sessions", 1) + 1
        S["elapsed_before"] = S.get("elapsed_at_ck", 0.0)
        mon_path = out / "monitor.jsonl"                # lines written after the checkpoint are written again
        if mon_path.exists() and mon_path.stat().st_size > S.get("monitor_bytes", 0):
            with open(mon_path, "r+b") as f:
                f.truncate(S.get("monitor_bytes", 0))
        print(f"resuming at tick {S['next_solve']} (last discovery {S['last_disc']}, session {S['sessions']})", flush=True)
    else:
        S = {"pools": {(b["name"], n): Pool(depth[n]) for b in stations for n in passes},
             "dpools": {b["name"]: dt.DiffusePool(p2["max_depth"]) for b in stations} if p2 else {},
             "next_solve": t0_ms, "last_disc": None, "blocks": {}, "seconds": {}, "link_power": {},
             "sessions": 1, "monitor_bytes": 0, "elapsed_before": 0.0}
        (out / "run.json").write_text(json.dumps(strict({**run, "complete": False}), indent=1))
    pools, dpools = S["pools"], S["dpools"]
    sec = S["seconds"]

    def tic(k, t):
        sec[k] = sec.get(k, 0.0) + (time.time() - t)

    def pose(tick):
        if agents is None:
            return None
        ps = world.pose(tick)
        agents.set_poses(ps.position, ps.yaw, ps.velocity, ps.present)
        return ps

    def ue_rows(tick):
        uid, pos, vel, ort = world.ue_state(tick)
        o = np.array([i for i in np.argsort(uid) if int(uid[i]) in ue_set], np.int64)
        return [int(uid[i]) for i in o], pos[o], vel[o]

    def set_diffuse_devices(b, pos, vel):
        for nme in list(scene.transmitters):
            scene.remove(nme)
        for nme in list(scene.receivers):
            scene.remove(nme)
        scene.tx_array = diff_ports.to_sionna(); scene.rx_array = ISO_VH.to_sionna()
        scene.add(rt.Transmitter(name=b["name"], position=[float(v) for v in b["position"]],
                                 orientation=[float(v) for v in b["orientation"]]))
        for i, (p, v) in enumerate(zip(pos, vel)):
            scene.add(rt.Receiver(name=f"rx{i}", position=[float(x) for x in p], orientation=[0.0, 0.0, 0.0],
                                  velocity=[float(x) for x in v]))

    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000
    solver = rt.PathSolver()
    kw2 = dict(max_depth=int(p2["max_depth"]), samples_per_src=int(p2["samples_per_src"]),
               max_num_paths_per_src=int(p2["max_num_paths_per_src"]), synthetic_array=True, los=False,
               specular_reflection=True, diffuse_reflection=True, refraction=False, diffraction=False,
               edge_diffraction=False, diffraction_lit_region=True, seed=int(p2["seed"])) if p2 else None
    monitor = open(out / "monitor.jsonl", "a")
    garr_cache = {}
    launched = {}                                  # (station, pass) -> (pool idx, link, power) at the last discovery
    writers = {}

    def block_start(t):
        return t0_ms + (t - t0_ms) // BLK * BLK

    def flush(bstart):
        for b in stations:
            w = writers.pop(b["name"], None)
            if w is None:
                continue
            p = out / "paths" / b["name"] / f"{bstart:07d}.npz"
            tt = time.time(); info = w.write(p, tau_ref); tic("write_paths", tt)
            S["blocks"][f"{b['name']}/{bstart:07d}"] = {"sha256": sha256(p), "bytes": p.stat().st_size, "links": info}
        tt = time.time()
        for (st, n), pool in pools.items():
            save_chains(out / "chains" / f"{st}_pass{n}.npz", pool.arrays(), stable_of_live)
        for st, dp in dpools.items():
            a = dp.arrays()
            save_chains(out / "chains" / f"{st}_pass2.npz", a, stable_of_live,
                        {"vloc": a["vloc"].astype(np.float32), "probs": a["probs"].astype(np.float32),
                         "dyn": a["dyn"], "samples_per_src": np.array(int(p2["samples_per_src"]))})
        tic("write_chains", tt)
        ck.parent.mkdir(exist_ok=True)
        arrs = {}
        def to_stable(o):
            o = np.asarray(o, np.int64)
            return np.where(o >= 0, stable_of_live[np.clip(o, 0, len(stable_of_live) - 1)], -1)
        for (st, n), pool in pools.items():
            arrs.update({f"p_{st}_{n}_{k}": (to_stable(v) if k == "objects" else v) for k, v in pool.arrays().items()})
        for st, dp in dpools.items():
            a = dp.arrays()
            arrs.update({f"d_{st}_{k}": (to_stable(a[k]) if k == "objects" else a[k])
                         for k in ("ue", "types", "objects", "prims", "le", "found_indptr", "found_ticks", "vloc", "probs", "dyn")})
        tmpz = ckp.with_suffix(".tmp.npz"); np.savez(tmpz, **arrs); tmpz.replace(ckp)
        monitor.flush()
        S["monitor_bytes"] = monitor.tell()
        S["elapsed_at_ck"] = S["elapsed_before"] + time.time() - t_start
        S["gpu_peak_mib"] = max(S.get("gpu_peak_mib", 0), mon.peak_mib or 0)
        tmp = ck.with_suffix(".tmp")
        tmp.write_bytes(pickle.dumps({k: v for k, v in S.items() if k not in ("pools", "dpools")})); tmp.replace(ck)
        done_ms = bstart + BLK - t0_ms; el = S["elapsed_at_ck"]
        prog = {"name": job["name"], "block_written": bstart, "ticks_done": done_ms, "ticks_total": t1_ms - t0_ms + 1,
                "seconds": round(el), "sessions": S["sessions"],
                "eta_seconds": round(el / max(done_ms, 1) * (t1_ms - t0_ms + 1 - done_ms)),
                "updated": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "seconds_per_stage": {k: round(v) for k, v in sec.items()}}
        (out / "progress.tmp").write_text(json.dumps(prog, indent=1)); (out / "progress.tmp").replace(out / "progress.json")
        print(f"block {bstart} written; {time.time() - t_start:.0f}s; " +
              ", ".join(f"{k} {v:.0f}s" for k, v in sec.items()), flush=True)

    def discover(D):
        ps = pose(D)
        uid, pos, vel = ue_rows(D)
        back = []
        for b in stations:
            st = b["name"]
            for n, tr in ((1, tr1), (3, tr3)):
                if tr is None:
                    continue
                if cfg["vary_seed"]:
                    # a new ray set at every discovery: found chains are solved deterministically, so only coverage
                    # changes; with one seed every launch samples the same rays and misses the same chains (LESSONS 65)
                    from dataclasses import replace as _replace
                    tr.cfg = _replace(tr.cfg, seed=int(job[f"pass{n}"]["seed"]) + (D - t0_ms) // D1)
                tt = time.time()
                raw = tr.trace(b["position"], np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH, rx_velocities=vel,
                               tx_name=st)
                tic(f"launch_p{n}", tt)
                if n == 3:
                    from rtlib.transmission import transmitted_mask
                    keep, _ = transmitted_mask(raw, allowed3)
                    raw = raw.masked(keep)
                # chains_of_raw maps stored ids back to live ones: hand it stable ids
                raw.objects = np.where(raw.objects >= 0, stable_of_live[np.clip(raw.objects, 0, len(stable_of_live) - 1)], -1)
                ch = chains_of_raw(raw, ids)
                ue = np.asarray(uid, np.int64)[ch["row"]]
                pool = pools[(st, n)]
                n0 = len(pool)
                idx = pool.add(ue, ch, D)
                garr_cache.pop((st, n), None)
                a_l = raw.a[ch["row"], :, :, ch["slot"]]
                pw = (np.abs(a_l) ** 2).sum((1, 2))
                lk = np.array([link_of[(st, int(u))] for u in ue], np.int64)
                launched[(st, n, D)] = (idx, lk, pw)
                if S["last_disc"] is not None:
                    newc = np.unique(idx[idx >= n0])
                    if len(newc):
                        back.append((st, n, newc))
                if S["last_disc"] is not None:
                    new = idx >= n0
                    per = {int(l): float(pw[(lk == l) & new].sum() / max(pw[lk == l].sum(), 1e-300)) for l in np.unique(lk)}
                    worst = max(per.values()) if per else 0.0
                    monitor.write(json.dumps({"tick": D, "station": st, "pass": n, "chains": len(pool),
                                              "new_share_max": worst, "new_share_median": float(np.median(list(per.values()))) if per else 0.0}) + "\n")
            if p2 and D % D2 == 0:
                tt = time.time()
                dp = dpools[st]; n0 = len(dp); new_pw, all_pw = {}, {}
                for i in range(0, len(uid), cfg["diffuse_batch"]):
                    sl = slice(i, i + cfg["diffuse_batch"])
                    set_diffuse_devices(b, pos[sl], vel[sl])
                    paths = solver(scene=scene, **kw2)
                    ch = dt.launch_chains(paths, uid[sl], dyn_ids, ps)
                    if ch is None:
                        continue
                    if len(ch["ue"]) > 0.9 * kw2["max_num_paths_per_src"]:
                        print(f"warning: diffuse launch {st} {D} near the path buffer ({len(ch['ue'])})", flush=True)
                    idx = dp.add(ch, D)
                    pw = (np.abs(ch["a"]) ** 2).sum((1, 2))
                    for u in np.unique(ch["ue"]):
                        m = ch["ue"] == u
                        new_pw[int(u)] = float(pw[m & (idx >= n0)].sum()); all_pw[int(u)] = float(pw[m].sum())
                tic("launch_p2", tt)
                if S["last_disc"] is not None and all_pw:
                    per = {link_of[(st, u)]: new_pw[u] / max(all_pw[u], 1e-300) for u in all_pw}
                    monitor.write(json.dumps({"tick": D, "station": st, "pass": 2, "chains": len(dp),
                                              "new_share_max": max(per.values()),
                                              "new_share_median": float(np.median(list(per.values())))}) + "\n")
        Dg = D - LA - D1                             # the latest tick that discovery at D no longer reaches
        if back and Dg >= t0_ms:
            pose(Dg)
            uidp, posp, velp = ue_rows(Dg)
            rowp = {u: k for k, u in enumerate(uidp)}
            for st, n, newc in back:
                pa = pools[(st, n)].arrays()
                sel = newc[np.isin(pa["ue"][newc], list(rowp))]
                if not len(sel):
                    continue
                b = next(x for x in stations if x["name"] == st)
                set_devices(scene, st, b["position"], np.zeros(3), posp, velp, ISO_VH)
                tt = time.time()
                r = evaluate(solver, scene, pa, sel, np.array([rowp[u] for u in pa["ue"][sel]], np.int64),
                             diffraction=bool(job[f"pass{n}"].get("diffraction", True)), strict_objects=(n != 3))
                tic("gapcheck", tt)
                if not len(r["chain"]):
                    continue
                lk = np.array([link_of[(st, int(u))] for u in pa["ue"][r["chain"]]], np.int64)
                pw_ = (np.abs(r["a"]) ** 2).sum((1, 2))
                ref = S["link_power"].get((st, n, Dg), {})
                per = {int(l): float(pw_[lk == l].sum() / max(ref.get(int(l), 0.0) + pw_[lk == l].sum(), 1e-300))
                       for l in np.unique(lk)}
                monitor.write(json.dumps({"tick": Dg, "station": st, "pass": n, "check": "store_gap",
                                          "share_max": max(per.values()), "share_median": float(np.median(list(per.values()))),
                                          "alarm": [l for l, v in per.items() if v > cfg["miss_alarm"]]}) + "\n")
        S["last_disc"] = D

    def solve(t):
        ps = pose(t)
        uid, pos, vel = ue_rows(t)
        row_of = {u: k for k, u in enumerate(uid)}
        prev = t % PV == 0
        blk = block_start(t)
        for b in stations:
            st = b["name"]
            w = writers.setdefault(st, BlockWriter(st, blk, min(blk + BLK - 1, t1_ms)))
            pv = {}
            for n in passes:
                g = (st, n)
                if g not in garr_cache:
                    garr_cache[g] = pools[g].arrays()
                    ip, ft = garr_cache[g]["found_indptr"], garr_cache[g]["found_ticks"]
                    garr_cache[g]["last_ms"] = ft[ip[1:] - 1] if len(ft) else np.zeros(0, np.int64)
                pa = garr_cache[g]
                active = np.isin(pa["ue"], list(row_of)) & (pa["last_ms"] >= t - KEEP)
                sel = np.nonzero(active)[0]
                set_devices(scene, st, b["position"], np.zeros(3), pos, vel, ISO_VH)
                tt = time.time()
                if len(sel):
                    r = evaluate(solver, scene, pa, sel, np.array([row_of[u] for u in pa["ue"][sel]], np.int64),
                                 diffraction=bool(job[f"pass{n}"].get("diffraction", True)), strict_objects=(n != 3),
                                 points=prev)
                else:
                    r = {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, 2), np.complex64), "tau": np.zeros(0),
                         "fd": np.zeros(0), "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)),
                         "alias": np.zeros((0, 2), np.int64)}
                tic(f"solve_p{n}", tt)
                if n == 3 and len(r["chain"]):
                    ty, ob = pa["types"][r["chain"]], pa["objects"][r["chain"]]
                    ok = ~((ty == 4) & ~np.isin(ob, list(allowed3))).any(1) & (ty == 4).any(1)
                    r = {k: (v[ok] if k in ("chain", "a", "tau", "fd", "k_t", "k_r", "points") else v) for k, v in r.items()}
                lk = np.array([link_of[(st, int(u))] for u in pa["ue"][r["chain"]]], np.int64)
                w.add(n, lk, t, r)
                if prev and "points" in r:
                    pv[n] = (lk, r)
                if t % D1 == 0:                        # stored power per link at discovery ticks (gap check)
                    pw_ = (np.abs(r["a"]) ** 2).sum((1, 2))
                    S["link_power"][(st, n, t)] = {int(l): float(pw_[lk == l].sum()) for l in np.unique(lk)}
                    for k_ in [k_ for k_ in S["link_power"] if k_[2] < t - 2 * LA - 2 * D1]:
                        del S["link_power"][k_]
                L = launched.pop((st, n, t), None)
                if L is not None:                        # launched paths at this discovery against the solution
                    idx, llk, pw = L
                    solved = set(r["chain"].tolist())
                    got = solved | {int(d_) for d_, k_ in r["alias"] if int(k_) in solved}
                    miss = np.array([int(c) not in got for c in idx], bool)
                    per = {int(l): float(pw[(llk == l) & miss].sum() / max(pw[llk == l].sum(), 1e-300)) for l in np.unique(llk)}
                    monitor.write(json.dumps({"tick": t, "station": st, "pass": n, "check": "launch_vs_solved",
                                              "missed_share_max": max(per.values()) if per else 0.0,
                                              "missed_share_median": float(np.median(list(per.values()))) if per else 0.0}) + "\n")
            if prev:
                arrays = {"format": np.array(PREVIEW_FORMAT), "tick": np.array(t), "station": np.array(st)}
                share = {}
                for n, (lk, r) in pv.items():
                    k, sh = top_rows(lk, r["a"], cfg["preview_top"])
                    share[f"pass{n}"] = sh
                    tab = pools[(st, n)].arrays() if (st, n) not in garr_cache else garr_cache[(st, n)]
                    ob = tab["objects"][r["chain"][k]]
                    arrays.update({f"p{n}_link": lk[k].astype(np.int32), f"p{n}_chain": r["chain"][k],
                                   f"p{n}_a": r["a"][k].astype(np.complex64), f"p{n}_tau": r["tau"][k],
                                   f"p{n}_k_t": r["k_t"][k].astype(np.float32), f"p{n}_k_r": r["k_r"][k].astype(np.float32),
                                   f"p{n}_points": r["points"][k], f"p{n}_types": tab["types"][r["chain"][k]],
                                   f"p{n}_objects": np.where(ob >= 0, stable_of_live[np.clip(ob, 0, len(stable_of_live) - 1)], -1).astype(np.int32)})
                if p2:
                    tt = time.time()
                    pa = dpools[st].arrays()
                    near_ok = np.ones(len(pa["ue"]), bool)
                    if pa["dyn"].any():                  # chains on agents: only those found at this tick's launch
                        ip, ft = pa["found_indptr"], pa["found_ticks"]
                        near = t // D2 * D2
                        for j in np.nonzero(pa["dyn"])[0]:
                            near_ok[j] = near in ft[ip[j]:ip[j + 1]]
                    act = np.isin(pa["ue"], list(row_of)) & near_ok & (pa["last_ms"] >= t - KEEP) & (pa["first_ms"] <= t + KEEP)
                    sel = np.nonzero(act)[0]
                    set_diffuse_devices(b, pos, vel)
                    if not len(sel):
                        sel = np.zeros(0, np.int64)
                    r = dt.solve(solver, scene, pa, sel, np.array([row_of[u] for u in pa["ue"][sel]], np.int64),
                                 int(p2["samples_per_src"]), dyn_ids=dyn_ids, pose=ps, points=True)
                    tic("preview_p2", tt)
                    if len(r["chain"]):
                        lk = np.array([link_of[(st, int(u))] for u in pa["ue"][r["chain"]]], np.int64)
                        # keep the strongest diffuse paths of each link until the omitted diffuse power is at most
                        # (1 - share) of the link's total power (first and third pass at the V transmit port, plus
                        # diffuse; per station port: V, or the mean of the two ports of a dual-polarised station), between
                        # min and max paths; count what other shares would need
                        tot1, two = {}, diff_ports.num_slants == 2
                        for n_, (lk1, r1) in pv.items():
                            w1 = (np.abs(r1["a"]) ** 2).sum((1, 2)) / 2 if two else (np.abs(r1["a"][:, :, 0]) ** 2).sum(1)
                            for l_ in np.unique(lk1):
                                tot1[int(l_)] = tot1.get(int(l_), 0.0) + float(w1[lk1 == l_].sum())
                        w2 = (np.abs(r["a"]) ** 2).sum((1, 2)) / diff_ports.num_slants
                        keep, sh, need = [], {}, {}
                        for l_ in np.unique(lk):
                            m = np.nonzero(lk == l_)[0]; o = m[np.argsort(-w2[m])]
                            tail = np.cumsum(w2[o][::-1])[::-1]          # diffuse power from rank i to the end
                            total = tot1.get(int(l_), 0.0) + float(w2[m].sum())
                            def count(q):
                                ok = np.nonzero(tail <= (1 - q) * total)[0]
                                return int(ok[0]) if len(ok) else len(o)
                            need[int(l_)] = {str(q): count(q) for q in (0.999, 0.9995, 0.9999)}
                            nk = min(max(count(cfg["preview_diffuse_share"]), cfg["preview_diffuse_min"]), cfg["preview_diffuse_max"], len(o))
                            keep.append(o[:nk]); sh[int(l_)] = float(w2[o[:nk]].sum() / max(w2[m].sum(), 1e-300))
                        k = np.sort(np.concatenate(keep))
                        share["pass2"] = sh
                        monitor.write(json.dumps({"tick": t, "station": st, "check": "preview_diffuse_counts",
                                                  "paths": {str(l_): int((lk == l_).sum()) for l_ in np.unique(lk)},
                                                  "need": need}) + "\n")
                        ob = pa["objects"][r["chain"][k]]
                        arrays.update({"p2_link": lk[k].astype(np.int32), "p2_chain": r["chain"][k],
                                       "p2_a": r["a"][k], "p2_tau": r["tau"][k],
                                       "p2_k_t": r["k_t"][k].astype(np.float32), "p2_k_r": r["k_r"][k].astype(np.float32),
                                       "p2_points": r["points"][k], "p2_types": pa["types"][r["chain"][k]],
                                       "p2_objects": np.where(ob >= 0, stable_of_live[np.clip(ob, 0, len(stable_of_live) - 1)], -1).astype(np.int32)})
                arrays["kept_power_share"] = np.array(json.dumps(share))
                p = out / "preview" / st / f"{t:07d}.npz"
                p.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(p, **arrays)

    # ------------------------------------------------------------------ main loop
    assert (t1_ms - t0_ms) % D1 == 0, "the window is a whole number of discovery steps"

    def solve_through(D):
        while S["next_solve"] <= D:
            t = S["next_solve"]
            if t != t0_ms and (t - t0_ms) % BLK == 0 and writers:          # (none right after a resume)
                tt = time.time(); flush(t - BLK); tic("flush_total", tt)   # the block that just ended (checkpoint)
            tt = time.time(); solve(t); tic("solve_total", tt)
            S["next_solve"] = t + 1
            if t % 100 == 0:
                print(f"tick {t}: pools " + ", ".join(f"{k[0]}{k[1]} {len(v)}" for k, v in pools.items()) +
                      (", diffuse " + ", ".join(f"{k} {len(v)}" for k, v in dpools.items()) if dpools else "") +
                      f"; {time.time() - t_start:.0f}s", flush=True)

    for D in range(t0_ms, t1_ms + 1, D1):            # discovery runs `lookahead_ms` ahead of solving
        if S["last_disc"] is not None and D <= S["last_disc"]:
            continue
        tt = time.time(); discover(D); tic("discover_total", tt)
        solve_through(D - LA)
    solve_through(t1_ms)
    flush(block_start(t1_ms))
    monitor.close()
    shutil.rmtree(out / "state", ignore_errors=True)        # resume state is not part of the result
    mon.stop = True
    (out / "progress.json").unlink(missing_ok=True)
    (out / "run.json").write_text(json.dumps(strict({**run, "complete": True, "blocks": S["blocks"],
                                                     "seconds": sec, "seconds_total_last_session": time.time() - t_start,
                                                     "seconds_total": S["elapsed_before"] + time.time() - t_start,
                                                     "sessions": S["sessions"],
                                                     "gpu_peak_mib": max(mon.peak_mib or 0, S.get("gpu_peak_mib", 0)),
                                                     "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}), indent=1))
    print(f"done in {time.time() - t_start:.1f}s, GPU peak {mon.peak_mib} MiB", flush=True)


if __name__ == "__main__":
    main()
