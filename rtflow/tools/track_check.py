"""Acceptance checks of a tracked world run (campus_rt.rt_run/4), run after tools/track_run.py (TRACK_PIPELINE.md).

Writes <run>/check/check.json (every check with its value, criterion and verdict), <run>/check/series.npz (per link and
ms: stored first/third-pass power at the V-V port, and for a V transmitter and both receive ports, and path count) and <run>/check/SUMMARY.md (the same, for people).

Checks (criteria in TRACK_PIPELINE.md, section "Acceptance"):
  complete     run.json says complete; every block, chain table and preview file that the window needs exists
  integrity    every block's SHA-256 and size equal the values run.json recorded
  decode       every block decodes for every link and pass; ticks inside the block; chain ids inside the chain table;
               all values finite
  continuity   per link, 1 ms steps of the stored power (information: real switches make some large steps)
  monitor      store_gap alarms (paths found too late, store lacks them) and launch_vs_solved
  resolve      (GPU) at sampled (link, tick): the stored paths solved again from the chain table equal the store to its
               quantisation; the chains of the rebuilt solved set that are valid but not stored carry no power
  diffuse      (GPU) at sampled preview ticks: the diffuse pass re-solved from the scatterer set equals the preview
Usage (from the site folder; GPU checks need the sionna_weber3 env): python -s $RTFLOW/tools/track_check.py <run_dir> [--no-gpu]
       [--samples 16] [--diffuse-samples 4] [--series]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root(required=False)   # the site (.rtsite); needed by the GPU checks only
sys.path.insert(0, str(CODE / "tools"))
from rtlib.trackrun import TrackRun, sha256  # noqa: E402

CRIT = {"resolve_nmse_db": -45.0, "resolve_unstored_share": 1e-4, "diffuse_nmse_db": -45.0,
        "store_gap_alarm_share": 0.10}   # measured 4.8-5.6 % (brief reflections off moving people, accepted); 10 % flags a regression


def verdict(ok):
    return "pass" if ok else "FAIL"


def solved_set_rule(tab, t, t0, t1, D1, LA, KEEP):
    """Chains solved at tick t (RUN_FORMAT_4.md): a found tick in [t - keep, D_t]."""
    Dt = min(t0 + math.ceil((t + LA - t0) / D1) * D1, t1)
    ip, ft = tab["found_indptr"], tab["found_ticks"]
    out = np.zeros(len(tab["ue"]), bool)
    for j in range(len(out)):
        f = ft[ip[j]:ip[j + 1]]
        out[j] = bool(((f >= t - KEEP) & (f <= Dt)).any())
    return out, Dt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--diffuse-samples", type=int, default=4)
    ap.add_argument("--series", action="store_true", help="only write check/series.npz again (no GPU), e.g. for a run checked before it held power_v")
    a = ap.parse_args()
    run_dir = Path(a.run)
    out = run_dir / "check"; out.mkdir(exist_ok=True)
    t_start = time.time()
    R = TrackRun(run_dir)
    info = R.run
    T = info["time"]; t0, t1 = int(T["start_ms"]), int(T["stop_ms"])
    BLK, PV, D1, LA, KEEP = (int(T[k]) for k in ("block_ms", "preview_ms", "discovery_ms", "lookahead_ms", "keep_ms"))
    stations = [s["name"] for s in R.stations]
    passes = [n for n in (1, 3) if info["pass_status"].get(f"pass{n}") == "tracked"]
    res = {"run": str(run_dir), "name": info["name"], "checked": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
           "criteria": CRIT, "checks": {}}
    C = res["checks"]

    # ---------------------------------------------------------------- complete, integrity
    starts = list(range(t0, t1 + 1, BLK))
    missing = []
    for st in stations:
        for b in starts:
            if not (run_dir / "paths" / st / f"{b:07d}.npz").exists():
                missing.append(f"paths/{st}/{b:07d}.npz")
        for n in passes + ([2] if info["pass_status"].get("pass2") == "scatterers" else []):
            if not (run_dir / "chains" / f"{st}_pass{n}.npz").exists():
                missing.append(f"chains/{st}_pass{n}.npz")
        for tp in range(t0, t1 + 1, PV):
            if not (run_dir / "preview" / st / f"{tp:07d}.npz").exists():
                missing.append(f"preview/{st}/{tp:07d}.npz")
    C["complete"] = {"value": {"complete_flag": bool(info.get("complete")), "missing_files": missing[:20],
                               "n_missing": len(missing), "sessions": info.get("sessions"),
                               "seconds_total": info.get("seconds_total")},
                     "criterion": "complete flag set, no file missing",
                     "verdict": verdict(bool(info.get("complete")) and not missing)}
    bad = []
    blocks = info.get("blocks", {})
    for key, rec in blocks.items():
        p = run_dir / "paths" / f"{key}.npz"
        if not p.exists() or p.stat().st_size != rec["bytes"] or sha256(p) != rec["sha256"]:
            bad.append(key)
    C["integrity"] = {"value": {"blocks_recorded": len(blocks), "blocks_expected": len(starts) * len(stations),
                                "mismatched": bad[:20]},
                      "criterion": "every block recorded, SHA-256 and size equal",
                      "verdict": verdict(not bad and len(blocks) == len(starts) * len(stations))}

    # ---------------------------------------------------------------- decode, continuity, series
    links = R.links
    nT = t1 - t0 + 1
    power = np.zeros((len(links), nT), np.float64)        # V-V port, first + third pass
    power_v = np.zeros((len(links), nT), np.float64)      # V transmitter, both receive ports: the path gain of the viewer
    count = np.zeros((len(links), nT), np.int32)
    errs = []
    for st in stations:
        tabs = {n: R.chains(st, n) for n in passes}
        for b in starts:
            for l in [l for l in links if l["station"] == st]:
                for n in passes:
                    try:
                        s = R.link_store(l["id"], n, b)
                    except Exception as e:                    # noqa: BLE001 (reported)
                        errs.append(f"{st}/{b} link {l['id']} pass {n}: {type(e).__name__}: {e}"); continue
                    if s is None:
                        continue
                    tk, ch = s["kn_tick"], s["kn_chain"]
                    if len(tk) and (tk.min() < b or tk.max() > min(b + BLK - 1, t1)):
                        errs.append(f"{st}/{b} link {l['id']} pass {n}: ticks outside the block")
                    if len(ch) and ch.max() >= len(tabs[n]["ue"]):
                        errs.append(f"{st}/{b} link {l['id']} pass {n}: chain id beyond the table")
                    if len(ch) and (tabs[n]["ue"][ch] != l["ue"]).any():
                        errs.append(f"{st}/{b} link {l['id']} pass {n}: chains of another UE")
                    for f in ("kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr"):
                        if not np.isfinite(np.asarray(s[f])).all():
                            errs.append(f"{st}/{b} link {l['id']} pass {n}: non-finite {f}")
                    pw = np.abs(s["kn_a"][:, 0, 0]) ** 2
                    np.add.at(power[l["id"]], tk - t0, pw)
                    np.add.at(power_v[l["id"]], tk - t0, (np.abs(s["kn_a"][:, :, 0]) ** 2).sum(1))
                    np.add.at(count[l["id"]], tk - t0, 1)
    C["decode"] = {"value": {"errors": errs[:20], "n_errors": len(errs), "rows": int(count.sum())},
                   "criterion": "no error", "verdict": verdict(not errs)}
    present = count > 0
    db = 10 * np.log10(np.maximum(power, 1e-30))
    step = np.abs(np.diff(db, axis=1)); both = present[:, 1:] & present[:, :-1]
    step = np.where(both, step, 0.0)
    worst = np.unravel_index(np.argmax(step), step.shape) if step.size else (0, 0)
    C["continuity"] = {"value": {"steps": int(both.sum()), "steps_over_1db": int((step > 1).sum()),
                                 "steps_over_3db": int((step > 3).sum()), "steps_over_10db": int((step > 10).sum()),
                                 "p999_db": float(np.quantile(step[both], 0.999)) if both.any() else None,
                                 "worst_db": float(step.max()) if step.size else None,
                                 "worst_at": {"link": int(worst[0]), "tick": int(t0 + worst[1] + 1)},
                                 "link_ticks_without_paths": int((~present).sum())},
                       "criterion": "information (real blockage switches give large steps; inspect the worst)",
                       "verdict": "info"}
    if a.series and errs:
        sys.exit(f"not every block decodes, series.npz left as it was: {errs[0]}")
    np.savez_compressed(out / "series.npz", t0=t0, power_vv=power.astype(np.float32), power_v=power_v.astype(np.float32), count=count,
                        link=np.array([l["id"] for l in links]))

    if a.series:
        return print(f"{info['name']}: check/series.npz written; pack the project again (tools/pack_project.py) to renew its checksums")

    # ---------------------------------------------------------------- monitor
    rows = [json.loads(x) for x in (run_dir / "monitor.jsonl").read_text().splitlines() if x.strip()]
    gap = [r for r in rows if r.get("check") == "store_gap"]
    lvs = [r for r in rows if r.get("check") == "launch_vs_solved"]
    keys = [(r.get("tick"), r.get("station"), r.get("pass"), r.get("check")) for r in rows]
    alarms = sum(len(r["alarm"]) for r in gap)
    link_checks = len(gap) * max(1, len(links) // max(1, len(stations)))
    C["monitor"] = {"value": {"lines": len(rows), "duplicate_lines": len(keys) - len(set(keys)),
                              "store_gap_checks": len(gap), "store_gap_alarms": alarms,
                              "store_gap_alarm_share_of_link_checks": alarms / max(link_checks, 1),
                              "store_gap_worst": max((r["share_max"] for r in gap), default=None),
                              "store_gap_median_of_medians": float(np.median([r["share_median"] for r in gap])) if gap else None,
                              "launch_vs_solved_worst": max((r["missed_share_max"] for r in lvs), default=None),
                              "launch_vs_solved_median_of_max": float(np.median([r["missed_share_max"] for r in lvs])) if lvs else None},
                    "criterion": f"no duplicate lines; store_gap alarms on at most {CRIT['store_gap_alarm_share']:.0%} of link checks",
                    "verdict": verdict(len(keys) == len(set(keys)) and alarms / max(link_checks, 1) <= CRIT["store_gap_alarm_share"])}

    # ---------------------------------------------------------------- GPU: re-solve from the chain tables
    if not a.no_gpu:
        resolve_checks(R, run_dir, info, C, a, passes, stations, (t0, t1, BLK, PV, D1, LA, KEEP), power)

    # ---------------------------------------------------------------- sizes, verdict, summary
    sizes = {}
    for d in ("paths", "chains", "preview", "scene", "world"):
        q = run_dir / d
        sizes[d] = sum(f.stat().st_size for f in q.rglob("*") if f.is_file()) if q.is_dir() else 0
    res["sizes_bytes"] = sizes
    res["seconds"] = info.get("seconds"); res["seconds_total"] = info.get("seconds_total")
    res["check_seconds"] = round(time.time() - t_start, 1)
    res["verdict"] = "pass" if all(c["verdict"] in ("pass", "info", "skipped") for c in C.values()) else "FAIL"
    (out / "check.json").write_text(json.dumps(res, indent=1, default=float))
    (out / "SUMMARY.md").write_text(summary_md(res, info))
    parts = ", ".join(k + " " + v["verdict"] for k, v in C.items())
    print(f"{info['name']}: {res['verdict']} ({parts})", flush=True)
    sys.exit(0 if res["verdict"] == "pass" else 2)


def resolve_checks(R, run_dir, info, C, a, passes, stations, tm, power):
    t0, t1, BLK, PV, D1, LA, KEEP = tm
    import sionna.rt as rt
    from rtlib import diffuse_track as dt
    from rtlib.devices import ISO_VH, ArraySpec
    from rtlib.materials import load_library
    from rtlib.scene import load_campus
    from rtlib.track import LiveIds, evaluate, set_devices
    from rtlib.world import load_world
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator

    sc = info["scene"]; lib_v = info["library_version"]
    scene, _ = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), lib_v, rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(info["world"]["spec"])
    agents = None
    if world.agent_parts():
        from rtlib.agents import AgentObjects
        agents = AgentObjects(scene, world.agent_parts(), load_library(lib_v), info["frequency_hz"])
    dyn_ids = {int(o.object_id): int(ag) for o, ag in zip(agents.objs, agents.agent)} if agents is not None else {}
    ids = LiveIds(scene, R.objects)
    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000
    solver = rt.PathSolver()
    st_pos = {s["name"]: s for s in R.stations}
    ue_set = set(info.get("ue_ids") or [])

    def pose(t):
        if agents is None:
            return None
        ps = world.pose(t); agents.set_poses(ps.position, ps.yaw, ps.velocity, ps.present); return ps

    def ue_rows(t):
        uid, pos, vel, _ = world.ue_state(t)
        o = [i for i in np.argsort(uid) if not ue_set or int(uid[i]) in ue_set]
        return [int(uid[i]) for i in o], pos[o], vel[o]

    def live_tab(tab):
        return {**tab, "objects": ids.live(tab["objects"]), "ue": tab["ue"].astype(np.int64)}

    rng = np.random.default_rng(20261220)
    links = R.links
    # samples: ticks spread over the window, links drawn among those with stored paths there
    ticks = np.linspace(t0, t1, a.samples).round().astype(int)
    samples = []
    for t in ticks:
        cand = [l["id"] for l in links if power[l["id"], t - t0] > 0]
        if cand:
            samples.append((int(rng.choice(cand)), int(t)))
    nm, unstored, rows = [], [], []
    for lid, t in samples:
        l = R._link[lid]; st = l["station"]
        ps = pose(t); uid, pos, vel = ue_rows(t); row_of = {u: k for k, u in enumerate(uid)}
        if l["ue"] not in row_of:
            continue
        set_devices(scene, st, st_pos[st]["position"], np.zeros(3), pos, vel, ISO_VH)
        for n in passes:
            tab = live_tab(R.chains(st, n))
            stored = R.paths_at(lid, t, passes=(n,))
            act, Dt = solved_set_rule(tab, t, t0, t1, D1, LA, KEEP)
            sel = np.nonzero(act & (tab["ue"] == l["ue"]))[0]
            if not len(sel):
                continue
            r = evaluate(solver, scene, tab, sel, np.full(len(sel), row_of[l["ue"]], np.int64),
                         diffraction=bool(info[f"pass{n}"].get("diffraction", True)), strict_objects=(n != 3))
            if n == 3:
                pass                                       # the run's transmission filter is applied in the store
            got = {int(c): k for k, c in enumerate(r["chain"])}
            sa = stored["a"]; sc_ = stored["chain"]
            m = [k for k, c in enumerate(sc_) if int(c) in got]
            ref = np.stack([r["a"][got[int(sc_[k])]] for k in m]) if m else np.zeros((0, 2, 2), np.complex64)
            num = float((np.abs(sa[m] - ref) ** 2).sum()) if m else 0.0
            den = float((np.abs(sa) ** 2).sum())
            lost = len(sc_) - len(m)                                     # stored but not valid on re-solve
            extra = [k for k, c in enumerate(r["chain"]) if int(c) not in set(sc_.tolist())]
            ex_pw = float((np.abs(r["a"][extra]) ** 2).sum()) if extra else 0.0
            tot = float((np.abs(r["a"]) ** 2).sum())
            e = 10 * math.log10(max(num, 1e-300) / max(den, 1e-300)) if den > 0 else None
            nm.append(e if e is not None else -300.0); unstored.append(ex_pw / max(tot, 1e-300))
            rows.append({"link": lid, "tick": t, "pass": n, "stored": int(len(sc_)), "resolved": int(len(r["chain"])),
                         "stored_not_resolved": int(lost), "resolved_not_stored": len(extra),
                         "nmse_db": e, "unstored_share": ex_pw / max(tot, 1e-300)})
    C["resolve"] = {"value": {"samples": rows, "worst_nmse_db": max(nm) if nm else None,
                              "worst_unstored_share": max(unstored) if unstored else None},
                    "criterion": f"NMSE of the store against a fresh solve <= {CRIT['resolve_nmse_db']} dB; power of "
                                 f"solved-but-unstored chains <= {CRIT['resolve_unstored_share']:.0e} of the link",
                    "verdict": verdict(bool(nm) and max(nm) <= CRIT["resolve_nmse_db"] and max(unstored) <= CRIT["resolve_unstored_share"])}

    # ---------------------------------------------------------------- diffuse: re-solve against the preview
    p2 = info.get("pass2")
    if not p2 or info["pass_status"].get("pass2") != "scatterers":
        C["diffuse"] = {"value": None, "criterion": "no diffuse pass", "verdict": "skipped"}
        return
    D2 = int(info["time"]["diffuse_discovery_ms"])
    pts = np.linspace(t0 // PV, t1 // PV, a.diffuse_samples).round().astype(int) * PV
    drows, dn = [], []
    for k, t in enumerate(pts):
        st = stations[k % len(stations)]
        tab = R.chains(st, 2)
        pa = live_tab(tab)
        pa["vloc"] = tab["vloc"]; pa["probs"] = tab["probs"]; pa["dyn"] = tab["dyn"]
        ps = pose(int(t)); uid, pos, vel = ue_rows(int(t)); row_of = {u: j for j, u in enumerate(uid)}
        act, Dt = solved_set_rule(tab, int(t), t0, t1, D1, LA, KEEP)
        ip, ft = tab["found_indptr"], tab["found_ticks"]
        near = int(t) // D2 * D2
        dyn_ok = np.array([near in ft[ip[j]:ip[j + 1]] for j in range(len(act))], bool)
        act &= np.where(tab["dyn"], dyn_ok, tab["first_ms"] <= t + KEEP) & np.isin(tab["ue"], list(row_of))
        sel = np.nonzero(act)[0]
        for nme in list(scene.transmitters):
            scene.remove(nme)
        for nme in list(scene.receivers):
            scene.remove(nme)
        scene.tx_array = ArraySpec.from_dict(st_pos[st]["traced_ports"]["pass2"]).to_sionna(); scene.rx_array = ISO_VH.to_sionna()
        b = st_pos[st]
        scene.add(rt.Transmitter(name=st, position=[float(v) for v in b["position"]], orientation=[float(v) for v in b["orientation"]]))
        for i, (p, v) in enumerate(zip(pos, vel)):
            scene.add(rt.Receiver(name=f"rx{i}", position=[float(x) for x in p], orientation=[0.0, 0.0, 0.0],
                                  velocity=[float(x) for x in v]))
        r = dt.solve(solver, scene, pa, sel, np.array([row_of[u] for u in tab["ue"][sel]], np.int64),
                     int(tab["samples_per_src"]), dyn_ids=dyn_ids, pose=ps)
        pv = R.preview(st, int(t))
        if "p2_chain" not in pv:
            continue
        got = {int(c): j for j, c in enumerate(r["chain"])}
        m = [j for j, c in enumerate(pv["p2_chain"]) if int(c) in got]
        ref = np.stack([r["a"][got[int(pv["p2_chain"][j])]] for j in m]) if m else None
        num = float((np.abs(pv["p2_a"][m] - ref) ** 2).sum()) if m else 0.0
        den = float((np.abs(pv["p2_a"]) ** 2).sum())
        e = 10 * math.log10(max(num, 1e-300) / max(den, 1e-300)) if den > 0 else None
        dn.append(e if e is not None else -300.0)
        drows.append({"station": st, "tick": int(t), "solved": int(len(r["chain"])), "preview": int(len(pv["p2_chain"])),
                      "preview_not_resolved": int(len(pv["p2_chain"]) - len(m)), "nmse_db": e})
    C["diffuse"] = {"value": {"samples": drows, "worst_nmse_db": max(dn) if dn else None},
                    "criterion": f"preview paths equal a fresh solve from the scatterer set (NMSE <= {CRIT['diffuse_nmse_db']} dB, none missing)",
                    "verdict": verdict(bool(dn) and max(dn) <= CRIT["diffuse_nmse_db"] and all(r_["preview_not_resolved"] == 0 for r_ in drows))}


def summary_md(res, info) -> str:
    C = res["checks"]
    gb = lambda b: f"{b / 2**30:.2f} GB"
    L = [f"# Check of {res['name']}", "",
         f"Verdict: **{res['verdict']}** (checked {res['checked']}). Run: {info['time']['start_ms']}–{info['time']['stop_ms']} ms, "
         f"{len(info['stations'])} stations × {info['ues']} UEs = {info['links']} links, sionna-rt {info['sionna_rt']}, "
         f"code {info.get('code_version')}, host {info.get('host')}.", "",
         "| Check | Verdict | Criterion | Value |", "|---|---|---|---|"]
    for k, c in C.items():
        v = c["value"]
        if k == "resolve" and v:
            v = {"worst_nmse_db": v["worst_nmse_db"], "worst_unstored_share": v["worst_unstored_share"], "samples": len(v["samples"])}
        if k == "diffuse" and v:
            v = {"worst_nmse_db": v["worst_nmse_db"], "samples": len(v["samples"])}
        L.append(f"| {k} | {c['verdict']} | {c['criterion']} | `{json.dumps(v, default=float)[:300]}` |")
    s = res["sizes_bytes"]
    L += ["", "Sizes: " + ", ".join(f"{k} {gb(v)}" for k, v in s.items()) + f"; total {gb(sum(s.values()))}.", "",
          f"Time: {res['seconds_total'] or 0:.0f} s over {info.get('sessions')} session(s); per stage: " +
          ", ".join(f"{k} {v:.0f} s" for k, v in (res["seconds"] or {}).items()) + ".", ""]
    return "\n".join(L)


if __name__ == "__main__":
    main()
