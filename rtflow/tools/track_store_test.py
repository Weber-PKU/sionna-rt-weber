"""Distortion and size of the path-track store (rtlib.trackstore) against the exact tracked channel.

Input: a run solved at every 1 ms (tools/track_eval.py --grid-ms 1, or tools/track_diffuse.py --eval-ms 1). For each
configuration (knot spacing or adaptive tolerance, pruning of weak chains), the store is built, quantised, read back
at every 1 ms tick, and compared with the exact solution through the 4 x 8 panel at the 14 RBG centres:
NMSE per tick (median, p95, max) and the stored bytes per link and second.
Usage (from the site folder, GPU): python -s $RTFLOW/tools/track_store_test.py <run_dir> <track_stem> <out.json>
    [--knots 1,5,10,20,50] [--prune 0,60,50] [--adaptive 1e-5,1e-4] [--like-pass 1]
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


def panel_series(syn, inst, ticks, ort, tau_ref, chunk=100):
    """Panel channels [T, 448] of instantaneous path sets inst[tick] (dicts of lists), batched."""
    out = []
    for i in range(0, len(ticks), chunk):
        tt = ticks[i:i + chunk]
        P = max(1, max(len(inst[t]["tau"]) for t in tt))
        R, T = None, None
        for t in tt:
            if len(inst[t]["a"]):
                R, T = np.asarray(inst[t]["a"][0]).shape; break
        if R is None:
            out.append(np.zeros((len(tt), 448), complex)); continue
        a = np.zeros((len(tt), P, R, T), complex); tau = np.zeros((len(tt), P))
        kt = np.zeros((len(tt), P, 3)); kr = np.zeros((len(tt), P, 3)); kt[..., 2] = 1; kr[..., 2] = 1
        for j, t in enumerate(tt):
            n = len(inst[t]["tau"])
            if n:
                a[j, :n] = np.asarray(inst[t]["a"]); tau[j, :n] = inst[t]["tau"]
                kt[j, :n] = inst[t]["k_t"]; kr[j, :n] = inst[t]["k_r"]
        out.append(syn.panel({"a": a, "tau": tau, "k_t": kt, "k_r": kr}, [ort[t] for t in tt], tau_ref))
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("track"); ap.add_argument("out")
    ap.add_argument("--knots", default="1,5,10,20,50"); ap.add_argument("--prune", default="0,60,50")
    ap.add_argument("--adaptive", default="1e-5,1e-4"); ap.add_argument("--like-pass", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from rtlib.rawpaths import RawPaths
    from rtlib.trackstore import build, compressed_bytes, delta_encode, encode, quantise, reconstruct, size_bytes
    from track_analyse import Synth, Track
    run_dir = Path(a.run)
    tr = Track(Path(a.track))
    links = [l for l in json.loads((run_dir / "links.json").read_text()) if l["tau_ref_s"] is not None]
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    snap0 = min(int(d.name) for d in (run_dir / "snapshots").iterdir() if (d / "DONE.json").exists())
    res = {"run": str(run_dir), "track": a.track, "links": {}}
    for l in links:
        st, ue = l["station"], l["ue"]
        like = RawPaths.load(run_dir / "snapshots" / f"{snap0:07d}" / "raw" / f"{st}_pass{a.like_pass}")
        syn = Synth(run_dir, stations[st], like, a.device)
        ticks = [int(t) for t in tr.ticks if (int(t), ue) in tr.ort]
        rows = np.concatenate([tr.rows(t, st, ue) for t in ticks])
        if not len(rows):
            continue
        tk, ch = tr.t[rows], tr.gid[rows]
        A, TAU, FDv, KT, KR = tr.a[rows], tr.tau[rows], tr.fd[rows], tr.k_t[rows], tr.k_r[rows]
        pw = (np.abs(A) ** 2).sum((1, 2))
        lp = {}; lmax = {}
        for t in np.unique(tk):
            m = tk == t; lp[int(t)] = float(pw[m].sum()); lmax[int(t)] = float(pw[m].max())
        ort = {t: tr.ort[(t, ue)] for t in ticks}
        exact = {t: {"a": [], "tau": [], "k_t": [], "k_r": []} for t in ticks}
        for i in range(len(rows)):
            e = exact[int(tk[i])]; e["a"].append(A[i]); e["tau"].append(TAU[i]); e["k_t"].append(KT[i]); e["k_r"].append(KR[i])
        H0 = panel_series(syn, exact, ticks, ort, l["tau_ref_s"])
        D = 6; R, T = A.shape[1], A.shape[2]
        dur_s = (ticks[-1] - ticks[0] + 1) * 1e-3
        cfgs = [("knots", k, p) for p in [float(x) for x in a.prune.split(",")] for k in [int(x) for x in a.knots.split(",")]]
        cfgs += [("adaptive", float(x), 0.0) for x in a.adaptive.split(",") if x]
        out = {}
        for kind, val, prune in cfgs:
            t0 = time.time()
            keep = None
            if prune > 0:
                rel = pw / np.array([lmax[int(t)] for t in tk])
                keep = np.unique(ch[rel >= 10 ** (-prune / 10)])
            if kind == "knots":
                stv = build(tk, ch, A, TAU, FDv, KT, KR, knot_ms=int(val), keep=keep)
            else:
                stv = build(tk, ch, A, TAU, FDv, KT, KR, knot_ms=200, keep=keep, adaptive_tol=val, link_power=lp)
            q = quantise(stv, l["tau_ref_s"])
            # chain table: types, object ids, triangles, local edge (first pass: 43 B); diffuse chains also keep their
            # fixed points and launch probabilities (about 90 B)
            table = len(stv["chain"]) * (90 if a.like_pass == 2 else 43)
            rec = reconstruct(q, ticks)
            H = panel_series(syn, rec, ticks, ort, l["tau_ref_s"])
            e = 10 * np.log10(np.sum(np.abs(H - H0) ** 2, 1) / np.maximum(np.sum(np.abs(H0) ** 2, 1), 1e-300))
            name = f"{kind}{val:g}_prune{prune:g}"
            out[name] = {"nmse_median_db": float(np.median(e)), "nmse_p95_db": float(np.percentile(e, 95)),
                         "nmse_max_db": float(e.max()), "chains": int(len(stv["chain"])), "intervals": int(len(stv["iv"])),
                         "knots": int(len(stv["kn_tick"])),
                         "kbytes_per_s": size_bytes(stv, D, R * T) / 1e3 / dur_s,
                         "kbytes_per_s_compressed": (compressed_bytes(encode(stv, l["tau_ref_s"])) + table) / 1e3 / dur_s,
                         "kbytes_per_s_delta": (compressed_bytes(delta_encode(encode(stv, l["tau_ref_s"]))) + table) / 1e3 / dur_s,
                         "seconds": round(time.time() - t0, 1)}
            print(l["id"], name, {k: round(v, 2) if isinstance(v, float) else v for k, v in out[name].items()}, flush=True)
        res["links"][str(l["id"])] = {"ticks": len(ticks), "exact_paths_per_tick_median": float(np.median([len(exact[t]["tau"]) for t in ticks])),
                                      "configs": out}
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
