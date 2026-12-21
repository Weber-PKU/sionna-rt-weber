"""Path tracking of the diffuse pass (PATH_TRACKING.md, HANDOFF 8 follow-up): one scatterer realisation per episode.

Sionna represents diffuse scattering by the hits of the rays launched from the station; every launch of a station with
the same seed and number of samples shoots the same rays, so on static surfaces it hits the same scatterers. The
diffuse chains found by launches at several ticks are therefore pooled without reweighting (one realisation), and
solved again at every evaluation tick with PathSolver.evaluate_chains (sionna-rt 2.2.1+weber.3): fixed points up to the
last diffuse reflection (occlusion-tested), image method for the specular suffix, field with the launch's sampling
probabilities and samples_per_src. Chains that touch a moving agent are taken only from the launch nearest in time
(other launches hit the moving agent with other rays), their points carried with the agent's pose.

For a WT1 world run (its scene, world and pass-2 settings), this launches the diffuse pass at every `--disc-ms` (within
the optional window), pools, solves every `--eval-ms`, compares each launch with its chains' solutions (V0) and writes
<out>.npz in tools/track_eval.py's format (group <station>_pass2), so tools/track_analyse.py reads it (--like-pass 2).
Usage (from the site folder, sionna_weber3 env, GPU): python -s $RTFLOW/tools/track_diffuse.py <run_dir> <out_stem>
    [--disc-ms 10] [--eval-ms 1] [--window a:b]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
sys.path.insert(0, str(CODE / "tools"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--disc-ms", type=int, default=10); ap.add_argument("--eval-ms", type=int, default=1)
    ap.add_argument("--window", default="")
    ap.add_argument("--samples", type=int, default=0, help="override samples_per_src (default: the run's pass 2)")
    a = ap.parse_args()
    import importlib.metadata as md
    have = md.version("sionna-rt")
    if "weber.3" not in have:
        sys.exit(f"needs sionna-rt 2.2.1+weber.3, this env has {have}")
    import drjit as dr
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    from rtlib.agents import AgentObjects, rot_z
    from rtlib.devices import ISO_V, ISO_VH
    from rtlib.materials import load_library
    from rtlib.rawpaths import DIFFUSE, NONE, RawPaths
    from rtlib.scene import load_campus
    from rtlib.track import Pool, chain_keys
    from rtlib.world import load_world
    from stage3_run import GpuPeak

    run_dir = Path(a.run)
    R = json.loads((run_dir / "run.json").read_text()); sc = R["scene"]
    p2 = dict(R["pass2"]); N = a.samples or int(p2["samples_per_src"])
    t0 = time.time()
    scene, _ = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), R.get("library_version", 1),
                           rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(R["world"]["spec"])
    agents = AgentObjects(scene, world.agent_parts(), load_library(R.get("library_version", 1)), 3.5e9) \
        if world.agent_parts() else None
    dyn_ids = {int(o.object_id): int(ag) for o, ag in zip(agents.objs, agents.agent)} if agents is not None else {}
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    snaps = sorted(int(d.name) for d in (run_dir / "snapshots").iterdir() if (d / "DONE.json").exists())
    lo, hi = (int(x) for x in a.window.split(":")) if a.window else (snaps[0], snaps[-1])
    disc_ticks = list(range(lo, hi + 1, a.disc_ms))
    eval_ticks = list(range(lo, hi + 1, a.eval_ms))
    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000
    solver = rt.PathSolver()
    mon = GpuPeak(); mon.start()

    def pose(tick):
        if agents is None:
            return None
        ps = world.pose(tick)
        agents.set_poses(ps.position, ps.yaw, ps.velocity, ps.present)
        return ps

    def set_devices(st, pos, vel):
        for nme in list(scene.transmitters):
            scene.remove(nme)
        for nme in list(scene.receivers):
            scene.remove(nme)
        scene.tx_array = ISO_V.to_sionna(); scene.rx_array = ISO_VH.to_sionna()
        b = stations[st]
        scene.add(rt.Transmitter(name=st, position=[float(v) for v in b["position"]],
                                 orientation=[float(v) for v in b["orientation"]]))
        for i, (p, v) in enumerate(zip(pos, vel)):
            scene.add(rt.Receiver(name=f"rx{i}", position=[float(x) for x in p], orientation=[0.0, 0.0, 0.0],
                                  velocity=[float(x) for x in v]))

    kw = dict(max_depth=int(p2["max_depth"]), samples_per_src=N, max_num_paths_per_src=int(p2["max_num_paths_per_src"]),
              synthetic_array=True, los=False, specular_reflection=True, diffuse_reflection=True, refraction=False,
              diffraction=False, edge_diffraction=False, diffraction_lit_region=True, seed=int(p2["seed"]))

    # ------------------------------------------------------------------ discovery
    pools, extra, launched = {}, {}, {}
    t_disc = 0.0
    for tick in disc_ticks:
        ps = pose(tick)
        uid, pos, vel, ort = world.ue_state(tick); uid = list(uid)
        for st in stations:
            set_devices(st, pos, vel)
            tt = time.time()
            paths = solver(scene=scene, **kw)
            rows = paths.buffer_rows()
            t_disc += time.time() - tt
            if len(rows["rx"]) == 0 or "probs" not in rows:                   # no valid path (review_code3)
                continue
            raw = RawPaths.from_sionna(paths)
            rx, slot = rows["rx"], rows["path"]
            ty = raw.types[rx, slot]
            keep = (ty == DIFFUSE).any(1)
            rx, slot, ty, pr_s = rx[keep], slot[keep], ty[keep], rows["probs"][keep]
            ob = raw.objects[rx, slot].astype(np.int64); pm = raw.prims[rx, slot].astype(np.int64)
            vt = raw.vertices[rx, slot].astype(np.float64)                       # world frame at this tick
            D = ty.shape[1]
            # points in object frames for agents (static objects: world frame)
            vloc = vt.copy()
            if dyn_ids:
                for d in range(D):
                    for oid, ag in dyn_ids.items():
                        m = ob[:, d] == oid
                        if m.any():
                            Rz = rot_z(float(ps.yaw[ag])); vloc[m, d] = (vt[m, d] - np.asarray(ps.position[ag])) @ Rz
            # identity: the fixed points (up to the last diffuse reflection, 0.1 mm grid: 1 mm merged distinct hits,
            # review_code3_Sol) and the suffix's types, objects and triangles. Triangles keep reflections off two
            # facets of one mesh apart (review_code3); a suffix sliding over coplanar triangles gives several pool
            # entries that solve to one path, merged by the solved-path de-dup below (points, not triangles).
            last = D - np.argmax((ty == DIFFUSE)[:, ::-1], 1)
            fixed = (np.arange(D)[None, :] < last[:, None])
            q = np.where(fixed[..., None], np.round(vloc * 1e4), 0).astype(np.int64).reshape(len(rx), -1)
            ue = np.array([uid[i] for i in rx], np.int64)
            dyn = np.isin(ob, list(dyn_ids)).any(1) if dyn_ids else np.zeros(len(rx), bool)
            pool = pools.setdefault((st, 2), Pool(D))
            ch = {"types": ty, "objects": np.where(ty == NONE, -1, ob), "prims": np.where(ty == NONE, -1, pm),
                  "le": np.concatenate([q, dyn[:, None].astype(np.int64)], 1)}   # the key carries the points
            # Pool keys on (ue, types, objects, prims, le): put the quantised points into `le` via a hash
            hq = np.array([hash(r.tobytes()) for r in ch["le"]], np.int64)
            idx = pool.add(ue, {**ch, "le": hq}, tick)
            ex = extra.setdefault((st, 2), {})
            for k, j in enumerate(idx):
                if int(j) not in ex:
                    ex[int(j)] = {"vloc": vloc[k], "probs": pr_s[k], "dyn": bool(dyn[k]), "tick": tick,
                                  "prims": np.where(ty[k] == NONE, 0, pm[k])}
            launched[(tick, st)] = (idx, raw.a[rx, :, :, slot], raw.tau[rx, slot].astype(np.float64),
                                    raw.doppler[rx, slot].astype(np.float64))
        if tick % 100 == 0:
            print(f"discovery {tick}: pool {[len(p) for p in pools.values()]}, {t_disc:.1f}s", flush=True)

    # ------------------------------------------------------------------ evaluation
    groups = sorted(pools); garr = {g: pools[g].arrays() for g in groups}
    pre = {}
    for g in groups:
        ex = extra[g]; n_all = len(garr[g]["ue"])
        dyn = np.array([ex[j]["dyn"] for j in range(n_all)], bool)
        ip, ft = garr[g]["found_indptr"], garr[g]["found_ticks"]
        pre[g] = {"vloc": np.stack([ex[j]["vloc"] for j in range(n_all)]),
                  "probs": np.stack([ex[j]["probs"] for j in range(n_all)]), "dyn": dyn,
                  "prims": np.stack([ex[j]["prims"] for j in range(n_all)]),
                  "dyn_found": {int(j): set(ft[ip[j]:ip[j + 1]].tolist()) for j in np.nonzero(dyn)[0]}}
    sol = {k: [] for k in ("tick", "group", "chain", "a", "tau", "fd", "k_t", "k_r")}
    ue_ort, timing, v0 = [], [], []
    for tick in eval_ticks:
        ps = pose(tick)
        uid, pos, vel, ort = world.ue_state(tick); uid = list(uid)
        for u, o in zip(uid, ort):
            ue_ort.append([tick, u, *o])
        row_of = {u: k for k, u in enumerate(uid)}
        for gi, g in enumerate(groups):
            st = g[0]; pa = garr[g]; pg = pre[g]
            n_all = len(pa["ue"])
            present = np.isin(pa["ue"], list(row_of))
            # chains on agents: only those of the launch nearest in time
            near = min(disc_ticks, key=lambda d: abs(d - tick))
            ok_dyn = np.ones(n_all, bool)
            for j, f in pg["dyn_found"].items():
                ok_dyn[j] = near in f
            if dyn_ids and ps is not None:
                absent = [oid for oid, ag in dyn_ids.items() if not ps.present[ag]]
                if absent:
                    ok_dyn &= ~np.isin(pa["objects"], absent).any(1)
            sel = np.nonzero(present & ok_dyn)[0]
            D = pa["types"].shape[1]
            vw = pg["vloc"][sel].copy()
            if dyn_ids and len(sel):
                obs = pa["objects"][sel]
                for d in range(D):
                    for oid, ag in dyn_ids.items():
                        m = obs[:, d] == oid
                        if m.any():
                            vw[m, d] = vw[m, d] @ rot_z(float(ps.yaw[ag])).T + np.asarray(ps.position[ag])
            prb = pg["probs"][sel]
            set_devices(st, pos, vel)
            te = time.time()
            types = pa["types"][sel].astype(np.uint32)
            objs = np.where(pa["objects"][sel] < 0, 0, pa["objects"][sel]).astype(np.uint32)
            prims = pg["prims"][sel].astype(np.uint32)                       # the real triangles (suffix: first found)
            paths = solver.evaluate_chains(scene, np.zeros(len(sel), np.uint32),
                                           np.array([row_of[u] for u in pa["ue"][sel]], np.uint32), types, objs, prims,
                                           None, vw, prb, samples_per_src=N, diffraction=False, strict_objects=True)
            rows = paths.buffer_rows()
            if len(rows["rx"]) == 0:
                timing.append({"tick": tick, "group": gi, "chains": int(len(sel)), "valid": 0, "eval_s": round(time.time() - te, 4)})
                continue
            raw = RawPaths.from_sionna(paths)
            rx, slot = rows["rx"], rows["path"]; chn = sel[rows["chain"]]
            # one solution per solved path (same receiver, types, objects, points on a 1 mm grid; not triangles, so
            # coplanar-slide copies of one history merge): keep the lowest chain
            vkey = np.round(raw.vertices[rx, slot] * 1e3).astype(np.int64).reshape(len(rx), -1)
            okey = [np.concatenate([[rx[i]], raw.types[rx[i], slot[i]].astype(np.int64), raw.objects[rx[i], slot[i]].astype(np.int64),
                                    vkey[i]]).tobytes() for i in range(len(rx))]
            order = np.argsort(chn, kind="stable"); seen = set(); kept = []
            for i in order:
                if okey[i] not in seen:
                    seen.add(okey[i]); kept.append(i)
            kept = np.sort(np.array(kept, np.int64))
            ndup = len(rx) - len(kept)
            rx, slot, chn = rx[kept], slot[kept], chn[kept]
            te = time.time() - te
            k = len(chn)
            sol["tick"].append(np.full(k, tick)); sol["group"].append(np.full(k, gi)); sol["chain"].append(chn)
            sol["a"].append(raw.a[rx, :, :, slot]); sol["tau"].append(raw.tau[rx, slot].astype(np.float64))
            sol["fd"].append(raw.doppler[rx, slot].astype(np.float64))
            sol["k_t"].append(raw.k_t[rx, slot]); sol["k_r"].append(raw.k_r[rx, slot])
            timing.append({"tick": tick, "group": gi, "chains": int(len(sel)), "valid": k, "duplicates": int(ndup), "eval_s": round(te, 4)})
            lk = launched.get((tick, st))
            if lk is not None:
                idx_l, a_l, tau_l, fd_l = lk
                pos_of = {int(c): jj for jj, c in enumerate(chn)}
                pw = (np.abs(a_l) ** 2).sum((1, 2))
                hit = np.array([int(c) in pos_of for c in idx_l], bool)
                j = np.array([pos_of[int(c)] for c in idx_l[hit]], np.int64)
                a_e = raw.a[rx, :, :, slot]
                da = (np.abs(a_e[j] - a_l[hit]) ** 2).sum((1, 2)) / np.maximum(pw[hit], 1e-300)
                tot = (np.abs(a_e) ** 2).sum()
                v0.append({"tick": tick, "launched": int(len(idx_l)), "recalled": int(hit.sum()),
                           "missed_power_share": float(pw[~hit].sum() / max(pw.sum(), 1e-300)),
                           "a_rel_err_powerweighted": float((da * pw[hit]).sum() / max(pw[hit].sum(), 1e-300)) if hit.any() else None,
                           "a_rel_err_max": float(da.max()) if hit.any() else None,
                           "tau_abs_err_max_s": float(np.abs(raw.tau[rx, slot][j] - tau_l[hit]).max()) if hit.any() else None,
                           "solved_power_vs_launched": float(tot / max(pw.sum(), 1e-300))})
        if tick % 100 == 0:
            x = timing[-1]
            print(f"eval {tick}: {x['valid']}/{x['chains']} in {x['eval_s']}s", flush=True)
    mon.stop = True
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"sol_{k}": np.concatenate(v) for k, v in sol.items()}
    arrays["sol_a"] = arrays["sol_a"].astype(np.complex64)
    arrays["ue_orientation"] = np.array(ue_ort, np.float64)
    arrays["groups"] = np.array([f"{s}_pass{n}" for s, n in groups])
    arrays["alias"] = np.zeros((0, 4), np.int64)
    for gi, g in enumerate(groups):
        for k, v in garr[g].items():
            arrays[f"pool{gi}_{k}"] = v
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    ev = np.array([x["eval_s"] for x in timing])
    summ = {"run": str(run_dir), "sionna_rt": have, "samples_per_src": N, "disc_ms": a.disc_ms, "eval_ms": a.eval_ms,
            "window": [lo, hi], "pool_sizes": [len(pools[g]) for g in groups], "discovery_s": round(t_disc, 1),
            "discovery_s_per_launch": round(t_disc / max(len(disc_ticks) * len(stations), 1), 3),
            "eval_s_median": float(np.median(ev[1:])) if len(ev) > 1 else None, "eval_s_first": float(ev[0]),
            "valid_per_tick_median": float(np.median([x["valid"] for x in timing])), "gpu_peak_mib": mon.peak_mib,
            "total_s": round(time.time() - t0, 1),
            "v0": {"ticks": len(v0), "recall_min": min(x["recalled"] / max(x["launched"], 1) for x in v0),
                   "missed_power_share_max": max(x["missed_power_share"] for x in v0),
                   "missed_power_share_median": float(np.median([x["missed_power_share"] for x in v0])),
                   "a_rel_err_powerweighted_max": max((x["a_rel_err_powerweighted"] or 0) for x in v0),
                   "a_rel_err_powerweighted_median": float(np.median([(x["a_rel_err_powerweighted"] or 0) for x in v0])),
                   "tau_abs_err_max_s": max((x["tau_abs_err_max_s"] or 0) for x in v0),
                   "solved_power_vs_launched_median": float(np.median([x["solved_power_vs_launched"] for x in v0]))} if v0 else None,
            "timing": timing, "v0_ticks": v0}
    out.with_suffix(".json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("timing", "v0_ticks")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
