"""Acceptance checks of a tracked world run, run after tools/track_run.py (TRACK_PIPELINE.md).

Writes <run>/check/check.json (every check with its value, criterion and verdict), <run>/check/series.npz (curves
over time of every link, rtlib/curves.py: power, spreads, Doppler, channel gain ...) and <run>/check/SUMMARY.md (the checks, for people).

Checks (criteria in TRACK_PIPELINE.md, section "Acceptance"):
  complete     run.json says complete; every block, chain table and preview file that the window needs exists
  integrity    every block's SHA-256 and size equal the values run.json recorded
  decode       every block decodes for every link and pass; ticks inside the block; chain ids inside the chain table;
               all values finite
  continuity   per link, changes of the stored power from one step to the next (information: real switches make some large)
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
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root(required=False)   # the site (.rtsite); needed by the GPU checks only
sys.path.insert(0, str(CODE / "tools"))
from rtlib import clock  # noqa: E402
from rtlib.curves import GAIN_MS, Curves, class_of, layer_gain  # noqa: E402
from rtlib.trackrun import TrackRun, sha256  # noqa: E402

CRIT = {"resolve_nmse_db": -45.0, "resolve_unstored_share": 1e-4, "diffuse_nmse_db": -45.0,
        "store_gap_alarm_share": 0.10}   # measured 4.8-5.6 % (brief reflections off moving people, accepted); 10 % flags a regression


def verdict(ok):
    return "pass" if ok else "FAIL"


def free_gb() -> float:
    """Memory free now: decoding a busy block takes up to 3 GB."""
    if Path("/proc/meminfo").exists():
        with open("/proc/meminfo") as f:                                       # what can be had without swapping, file cache included
            return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 2 ** 20
    import ctypes
    m = (ctypes.c_ulonglong * 8)(64)                                         # MEMORYSTATUSEX: length (and load), total, free, ...
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return m[2] / 2 ** 30


def read_station(run_dir: str, st: str):
    """Decodes every block of one station: (rows of its links in links.json, their curves, what is wrong)."""
    R = TrackRun(run_dir); info, us = R.run, R.solve_us
    t0, t1, BLK = (int(info["time"][k]) for k in ("start_ms", "stop_ms", "block_ms"))
    passes = [n for n in (1, 3) if info["pass_status"].get(f"pass{n}") == "tracked"]
    rows = [i for i, l in enumerate(R.links) if l["station"] == st]
    curves, errs = Curves(len(rows), t0 * 1000 // us, (t1 - t0) * 1000 // us + 1), []
    tabs = {n: R.chains(st, n) for n in passes}
    cls = {n: class_of(tabs[n]["types"]) for n in passes}
    for b in range(t0, t1 + 1, BLK):
        b0, b1 = b * 1000 // us, min((b + BLK) * 1000 // us - 1, t1 * 1000 // us)
        for q, l in enumerate(R.links[i] for i in rows):
            got = {}
            for n in passes:
                where = f"{st}/{b} link {l['id']} pass {n}"
                try:
                    s = got[n] = R.decode(l["id"], n, b)
                except Exception as e:                    # noqa: BLE001 (reported)
                    errs.append(f"{where}: {type(e).__name__}: {e}"); continue
                if s is None or not len(s["kn_tick"]):
                    continue
                tk, ch = s["kn_tick"], s["kn_chain"]
                bad = [f"non-finite {f}" for f in ("kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr") if not np.isfinite(np.asarray(s[f])).all()]
                if tk.min() < b0 or tk.max() > b1:
                    bad.append("steps outside the block")
                if ch.max() >= len(tabs[n]["ue"]):
                    bad.append("chain id beyond the table")
                elif (tabs[n]["ue"][ch] != l["ue"]).any():
                    bad.append("chains of another UE")
                errs += [f"{where}: {x}" for x in bad]
                if bad:
                    got.pop(n)
            curves.add(q, got, cls, l["tau_ref_s"] or 0.0, b0, b1)
    return rows, curves.values, errs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--no-gpu", action="store_true")
    ap.add_argument("--samples", type=int, default=16)
    ap.add_argument("--diffuse-samples", type=int, default=4)
    ap.add_argument("--series", action="store_true", help="only write check/series.npz again, e.g. for a run checked before it held all the curves")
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
    us = R.solve_us; k0, nT = t0 * 1000 // us, (t1 - t0) * 1000 // us + 1             # solving steps (rtlib.clock)
    curves, errs = Curves(len(links), k0, nT), []
    with ProcessPoolExecutor(max(1, min(len(stations), (os.cpu_count() or 2) // 2, int(free_gb() / 4)))) as pool:       # one station per process
        for rows, values, bad in pool.map(read_station, [str(run_dir)] * len(stations), stations):
            errs += bad
            for k, v in values.items():
                curves.values[k][rows] = v
    power, count = curves.values["power_vv"].astype(np.float64), curves.values["count"]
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
                                 "worst_at": {"link": int(worst[0]), "tick": clock.ms_of(k0 + int(worst[1]) + 1, us)}, "step_ms": us / 1000,
                                 "link_ticks_without_paths": int((~present).sum())},
                       "criterion": "information (real blockage switches give large steps; inspect the worst)",
                       "verdict": "info"}
    if a.series and errs:
        sys.exit(f"not every block decodes, series.npz left as it was: {errs[0]}")
    series = {**curves.values, "count": count.astype(np.int32), "link": np.array([l["id"] for l in links]), "t0": t0, "step_ms": us / 1000}
    try:
        series.update(gains(R, info, "cpu" if a.no_gpu else "cuda"))
    except Exception as e:                                                     # noqa: BLE001 (the other curves stand without it)
        print(f"no channel gain in series.npz: {type(e).__name__}: {e}", flush=True)
    np.savez_compressed(out / "series.npz", **series)
    if a.series:
        return print(f"{info['name']}: check/series.npz written; pack the project again (tools/pack_project.py) to renew its checksums")

    # ---------------------------------------------------------------- monitor
    rows = [json.loads(x) for x in (run_dir / "monitor.jsonl").read_text().splitlines() if x.strip()]
    gap = [r for r in rows if r.get("check") == "store_gap"]
    lvs = [r for r in rows if r.get("check") == "launch_vs_solved"]
    keys = [(r.get("tick"), r.get("station"), r.get("pass"), r.get("check"), r.get("launch")) for r in rows]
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
        resolve_checks(R, info, C, a, passes, stations, power)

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


def gains(R, info, device: str) -> dict:
    """gain_db [link, one value every GAIN_MS] of the run's own antennas, by the export's code; the diffuse preview is
    included where the run has one that fits them."""
    from rtlib import exportspec as xs
    from track_export import Exporter
    T, us = info["time"], R.solve_us
    ask = {"step_ms": max(GAIN_MS, us / 1000), "device": device}
    try:
        p = xs.plan(info, R.links, R.stations, R.objects, {**ask, "diffuse": "preview"})
    except xs.ExportError:
        p = xs.plan(info, R.links, R.stations, R.objects, ask)
    ex = Exporter(R, p); row = {l["id"]: k for k, l in enumerate(R.links)}
    out = np.full((len(R.links), len(p.ticks)), np.nan, np.float32); Q = p.ue_element.num_slants
    for name, ls in ex.by_station.items():
        ex.open(name)
        for i in range(0, len(p.ticks), ex.batch):
            for l, ti, h, _ in ex.channels(ls, p.ticks[i:i + ex.batch], None, i):
                g = layer_gain(h.reshape(p.F, Q, -1))
                out[row[l["id"]], ti] = 10 * np.log10(g) if g > 0 else np.nan
    return {"gain_db": out, "gain_step_ms": p.step_ms, "gain_diffuse": np.array(p.diffuse)}


def resolve_checks(R, info, C, a, passes, stations, power):
    """Solve sampled links and times again from the chain tables and the run's own scene and world."""
    from track_common import Solving, diffuse_active, solved_set_rule, window
    w = window(info); t0, t1, PV = w["start_ms"], w["stop_ms"], w["preview_ms"]
    G = Solving(R); st_pos = {s["name"]: s for s in R.stations}
    rng = np.random.default_rng(20261220)
    # samples: steps spread over the window, links drawn among those with stored paths there
    k0 = t0 * 1000 // R.solve_us
    samples = []
    for k in np.linspace(0, power.shape[1] - 1, a.samples).round().astype(int):
        cand = [l["id"] for l, p in zip(R.links, power[:, k]) if p > 0]
        if cand:
            samples.append((int(rng.choice(cand)), clock.ms_of(k0 + int(k), R.solve_us)))
    nm, unstored, rows = [], [], []
    for lid, t in samples:
        l = R._link[lid]; st = l["station"]
        uid, pos, vel, _ = G.ue_rows(t)
        if l["ue"] not in uid:
            continue
        for n in passes:
            tab = G.live_tab(R.chains(st, n))
            stored = R.paths_at(lid, t, passes=(n,))
            act, _ = solved_set_rule(tab, t, w)
            sel = np.nonzero(act & (tab["ue"] == l["ue"]))[0]
            if not len(sel):
                continue
            r = G.solve([st_pos[st]], [tab], [sel], t, n, uid, pos, vel)[0]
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
    if not info.get("pass2") or info["pass_status"].get("pass2") != "scatterers":
        C["diffuse"] = {"value": None, "criterion": "no diffuse pass", "verdict": "skipped"}
        return
    from rtlib.devices import ArraySpec
    drows, dn = [], []
    for k, t in enumerate(np.linspace(t0 // PV, t1 // PV, a.diffuse_samples).round().astype(int) * PV):
        t = int(t); b = st_pos[stations[k % len(stations)]]; st = b["name"]
        tab = R.chains(st, 2); uid, pos, vel, _ = G.ue_rows(t); ps = G.pose(t)
        sel = np.nonzero(diffuse_active(tab, t, w) & np.isin(tab["ue"], uid))[0]
        r = G.solve_diffuse(b, tab, sel, t, ps, uid, pos, vel, ArraySpec.from_dict(b["traced_ports"]["pass2"]), b["orientation"])
        pv = R.preview(st, t)
        if "p2_chain" not in pv:
            continue
        got = {int(c): j for j, c in enumerate(r["chain"])}
        m = [j for j, c in enumerate(pv["p2_chain"]) if int(c) in got]
        ref = np.stack([r["a"][got[int(pv["p2_chain"][j])]] for j in m]) if m else None
        num = float((np.abs(pv["p2_a"][m] - ref) ** 2).sum()) if m else 0.0
        den = float((np.abs(pv["p2_a"]) ** 2).sum())
        e = 10 * math.log10(max(num, 1e-300) / max(den, 1e-300)) if den > 0 else None
        dn.append(e if e is not None else -300.0)
        drows.append({"station": st, "tick": t, "solved": int(len(r["chain"])), "preview": int(len(pv["p2_chain"])),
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
