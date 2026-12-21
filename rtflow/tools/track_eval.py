"""Path tracking on a traced world run (PATH_TRACKING.md): pool the chains of every snapshot, then solve the pool
deterministically at the evaluation ticks (sionna-rt 2.2.1+weber.3, PathSolver.evaluate_chains).

For a world run (campus_rt.rt_run/3) that kept the interaction points of its first pass (and third pass), this
  1. reads every snapshot's launched paths, recovers each path's chain (types, objects, triangles, and the edge of a
     diffraction from its point) in the scene posed at that snapshot, and pools the chains per (station, pass), with
     the ticks each chain was found at; checks that stored points lie on their named triangles and edges;
  2. at every evaluation tick poses the agents and UEs and solves the whole pool;
  3. at evaluation ticks that are also snapshots, compares each launched path with its chain's solution (V0).
Output <out>.npz: the pools (pool_<g>_*), the solutions (sol_*: tick, group, chain, a, tau, fd, k_t, k_r) and UE
orientations per tick; <out>.json: checks, V0 and timing.
Usage (from the site folder, sionna_weber3 env, GPU): python -s $RTFLOW/tools/track_eval.py <run_dir> <out_stem> [--eval-ms 5]
    [--passes 1,3]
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
    ap.add_argument("--eval-ms", type=int, default=5)
    ap.add_argument("--passes", default="1,3")
    ap.add_argument("--max-ticks", type=int, default=0, help="debug: only the first N snapshots")
    ap.add_argument("--grid-ms", type=int, default=0,
                    help="evaluate every N ms between the first and last snapshot (not only at snapshots)")
    ap.add_argument("--window", default="", help="with --grid-ms: only ticks in a:b")
    a = ap.parse_args()
    import importlib.metadata as md
    have = md.version("sionna-rt")
    if "weber.3" not in have:
        sys.exit(f"needs sionna-rt 2.2.1+weber.3, this env has {have}")
    import sionna.rt as rt
    from rtlib.agents import AgentObjects
    from rtlib.devices import ISO_VH
    from rtlib.materials import load_library
    from rtlib.rawpaths import RawPaths
    from rtlib.scene import load_campus
    from rtlib.track import LiveIds, Pool, chains_of_raw, evaluate, set_devices
    from rtlib.world import load_world
    from stage3_run import GpuPeak

    run_dir = Path(a.run)
    run = json.loads((run_dir / "run.json").read_text())
    sc = run["scene"]
    lib_v = run.get("library_version", 1)
    t0 = time.time()
    scene, obj_entry = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), lib_v,
                           rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(run["world"]["spec"])
    agents = AgentObjects(scene, world.agent_parts(), load_library(lib_v), 3.5e9) if world.agent_parts() else None
    ids = LiveIds(scene, json.loads((run_dir / "objects.json").read_text()))
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    ticks = sorted(int(d.name) for d in (run_dir / "snapshots").iterdir() if (d / "DONE.json").exists())
    if a.max_ticks:
        ticks = ticks[:a.max_ticks]
    passes = [int(x) for x in a.passes.split(",")]
    depth = {1: run["pass1"]["max_depth"]}
    if run.get("pass3"):
        depth[3] = run["pass3"]["max_depth"]
    mon = GpuPeak(); mon.start()
    allowed3 = set()
    if run.get("pass3") and 3 in passes:
        from rtlib.transmission import object_ids
        allowed3 = {int(x) for x in object_ids(scene, obj_entry, run["pass3"]["transmit_entries"], load_library(lib_v))}

    def pose(tick):
        if agents is not None:
            ps = world.pose(tick)
            agents.set_poses(ps.position, ps.yaw, ps.velocity, ps.present)

    # ------------------------------------------------------------------ 1. discovery: pool the launched chains
    pools: dict[tuple, Pool] = {}
    checks = {"plane_dist_max_m": 0.0, "plane_dist_over_1cm": 0, "edge_dist_max_m": 0.0, "edge_dist_over_1cm": 0,
              "specular_points": 0, "diffraction_points": 0}
    launched = {}                                   # (tick, station, pass) -> (pool idx, ue, a, tau, fd)
    t_disc = time.time()
    for tick in ticks:
        pose(tick)
        for st in stations:
            for n in passes:
                stem = run_dir / "snapshots" / f"{tick:07d}" / "raw" / f"{st}_pass{n}"
                if not stem.with_suffix(".npz").exists():
                    continue
                raw = RawPaths.load(stem)
                ch = chains_of_raw(raw, ids)
                ue = np.asarray(raw.meta["ue_ids"], np.int64)[ch["row"]]
                pool = pools.setdefault((st, n), Pool(raw.types.shape[-1]))
                idx = pool.add(ue, ch, tick)
                for k, v in (("plane", ch["plane_dist"]), ("edge", ch["edge_dist"])):
                    if len(v):
                        checks[f"{k}_dist_max_m"] = max(checks[f"{k}_dist_max_m"], float(v.max()))
                        checks[f"{k}_dist_over_1cm"] += int((v > 0.01).sum())
                checks["specular_points"] += len(ch["plane_dist"]); checks["diffraction_points"] += len(ch["edge_dist"])
                if tick % a.eval_ms == 0:
                    r, s = ch["row"], ch["slot"]
                    launched[(tick, st, n)] = (idx, ue, raw.a[r, :, :, s], raw.tau[r, s].astype(np.float64),
                                               raw.doppler[r, s].astype(np.float64))
    t_disc = time.time() - t_disc
    print(f"discovery: {len(ticks)} snapshots in {t_disc:.1f}s; pools " +
          ", ".join(f"{k}: {len(p)}" for k, p in pools.items()) + f"; checks {checks}", flush=True)

    # ------------------------------------------------------------------ 2. evaluation
    solver = rt.PathSolver()
    eval_ticks = [t for t in ticks if t % a.eval_ms == 0]
    if a.grid_ms:
        lo, hi = (int(x) for x in a.window.split(":")) if a.window else (ticks[0], ticks[-1])
        eval_ticks = list(range(lo, hi + 1, a.grid_ms))
    groups = sorted(pools)
    garr = {g: pools[g].arrays() for g in groups}
    sol = {k: [] for k in ("tick", "group", "chain", "a", "tau", "fd", "k_t", "k_r")}
    alias = []                                      # rows (tick, group, dropped chain, kept chain)
    ue_ort = []
    timing, v0 = [], {}
    for tick in eval_ticks:
        tp = time.time(); pose(tick); tp = time.time() - tp
        uid, pos, vel, ort = world.ue_state(tick)
        uid = list(uid)
        for u, o in zip(uid, ort):
            ue_ort.append([tick, u, *o])
        row_of = {u: k for k, u in enumerate(uid)}
        for gi, g in enumerate(groups):
            st, n = g
            pa = garr[g]
            present = np.array([u in row_of for u in pa["ue"]])
            sel = np.nonzero(present)[0]
            rx_index = np.array([row_of[u] for u in pa["ue"][sel]], np.int64)
            set_devices(scene, st, stations[st]["position"], np.zeros(3), pos, vel, ISO_VH)
            te = time.time()
            # Strict object checks reject valid refraction chains (check_track_engine, street canyon), so the third
            # pass is solved without them and keeps, as world_run does, only paths refracted by allowed objects
            r = evaluate(solver, scene, pa, sel, rx_index, diffraction=bool(run[f"pass{n}"].get("diffraction", True)),
                         strict_objects=(n != 3))
            if n == 3 and len(r["chain"]):
                D = pa["types"].shape[1]
                kk = np.stack([np.frombuffer(x, np.int64) for x in r["out_key"]])
                ty, ob = kk[:, 1:1 + D], kk[:, 1 + D:1 + 2 * D]
                ok = ~((ty == 4) & ~np.isin(ob, list(allowed3))).any(1) & (ty == 4).any(1)
                for k2 in ("chain", "a", "tau", "fd", "k_t", "k_r"):
                    r[k2] = r[k2][ok]
                r["out_key"] = [v for v, o in zip(r["out_key"], ok) if o]
                r["alias"] = r["alias"][np.isin(r["alias"][:, 1], r["chain"])]
            te = time.time() - te
            k = len(r["chain"])
            al = r["alias"]
            if len(al):
                alias.append(np.column_stack([np.full(len(al), tick), np.full(len(al), gi), al]))
            sol["tick"].append(np.full(k, tick)); sol["group"].append(np.full(k, gi)); sol["chain"].append(r["chain"])
            for f in ("a", "tau", "fd", "k_t", "k_r"):
                sol[f].append(r[f])
            timing.append({"tick": tick, "group": gi, "chains": int(len(sel)), "valid": k,
                           "duplicates": int(r.get("duplicates", 0)), "eval_s": round(te, 4), "pose_s": round(tp, 4)})
            lk = launched.get((tick, st, n))
            if lk is not None:                      # V0: launched paths against their chains' solutions
                idx_l, ue_l, a_l, tau_l, fd_l = lk
                pos_of = {int(c): jj for jj, c in enumerate(r["chain"])}      # chain (kept or alias) -> solution
                for d_, k_ in r["alias"]:
                    if int(k_) in pos_of:
                        pos_of[int(d_)] = pos_of[int(k_)]
                pw = (np.abs(a_l) ** 2).sum((1, 2))
                hit = np.array([int(c) in pos_of for c in idx_l], bool)
                j = np.array([pos_of[int(c)] for c in idx_l[hit]], np.int64)
                keys_l = idx_l
                da = (np.abs(r["a"][j] - a_l[hit]) ** 2).sum((1, 2)) / np.maximum(pw[hit], 1e-300)
                v0.setdefault(f"{st}_pass{n}", []).append({
                    "tick": tick, "launched": int(len(keys_l)), "recalled": int(hit.sum()),
                    "missed_power_share": float(pw[~hit].sum() / max(pw.sum(), 1e-300)),
                    "a_rel_err_powerweighted": float((da * pw[hit]).sum() / max(pw[hit].sum(), 1e-300)) if hit.any() else None,
                    "a_rel_err_max": float(da.max()) if hit.any() else None,
                    "tau_abs_err_max_s": float(np.abs(r["tau"][j] - tau_l[hit]).max()) if hit.any() else None,
                    "fd_abs_err_max_hz": float(np.abs(r["fd"][j] - fd_l[hit]).max()) if hit.any() else None,
                    "extra_valid_chains": int(k - len(np.unique(j))),
                    "extra_power_share": float(((np.abs(r["a"]) ** 2).sum((1, 2)).sum() - (np.abs(r["a"][np.unique(j)]) ** 2).sum())
                                               / max((np.abs(r["a"]) ** 2).sum(), 1e-300))})
        if tick % 100 == 0:
            last = [x for x in timing if x["tick"] == tick]
            print(f"tick {tick}: " + "; ".join(f"g{x['group']} {x['valid']}/{x['chains']} in {x['eval_s']}s" for x in last),
                  flush=True)
    mon.stop = True

    # ------------------------------------------------------------------ 3. write
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"sol_{k}": np.concatenate(v) if v else np.zeros(0) for k, v in sol.items()}
    arrays["sol_a"] = arrays["sol_a"].astype(np.complex64)
    arrays["sol_k_t"] = arrays["sol_k_t"].astype(np.float32); arrays["sol_k_r"] = arrays["sol_k_r"].astype(np.float32)
    arrays["ue_orientation"] = np.array(ue_ort, np.float64)
    arrays["alias"] = np.concatenate(alias).astype(np.int64) if alias else np.zeros((0, 4), np.int64)
    arrays["groups"] = np.array([f"{s}_pass{n}" for s, n in groups])
    for gi, g in enumerate(groups):
        for k, v in garr[g].items():
            arrays[f"pool{gi}_{k}"] = v
    np.savez_compressed(out.with_suffix(".npz"), **arrays)
    ev = np.array([x["eval_s"] for x in timing])
    summ = {"run": str(run_dir), "sionna_rt": have, "snapshots": len(ticks), "eval_ticks": len(eval_ticks),
            "groups": [f"{s}_pass{n}" for s, n in groups], "pool_sizes": [len(pools[g]) for g in groups],
            "checks": checks, "discovery_s": round(t_disc, 1),
            "eval_s_first": float(ev[0]) if len(ev) else None,
            "eval_s_median": float(np.median(ev[1:])) if len(ev) > 1 else None,
            "eval_s_total": float(ev.sum()), "gpu_peak_mib": mon.peak_mib, "total_s": round(time.time() - t0, 1),
            "valid_per_tick_median": float(np.median([x["valid"] for x in timing])) if timing else None,
            "duplicates_max": int(max((x["duplicates"] for x in timing), default=0)),
            "v0": {g: {"ticks": len(v), "recall_min": min(x["recalled"] / max(x["launched"], 1) for x in v),
                       "missed_power_share_max": max(x["missed_power_share"] for x in v),
                       "a_rel_err_powerweighted_max": max((x["a_rel_err_powerweighted"] or 0) for x in v),
                       "a_rel_err_max": max((x["a_rel_err_max"] or 0) for x in v),
                       "tau_abs_err_max_s": max((x["tau_abs_err_max_s"] or 0) for x in v),
                       "fd_abs_err_max_hz": max((x["fd_abs_err_max_hz"] or 0) for x in v),
                       "extra_power_share_median": float(np.median([x["extra_power_share"] for x in v]))}
                   for g, v in v0.items()},
            "timing": timing, "v0_ticks": v0}
    out.with_suffix(".json").write_text(json.dumps(summ, indent=1))
    print(json.dumps({k: v for k, v in summ.items() if k not in ("timing", "v0_ticks")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
