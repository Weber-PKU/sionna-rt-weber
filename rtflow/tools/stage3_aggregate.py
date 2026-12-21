"""Aggregate stage-3 jobs: agreement with a reference job and metric distributions, split by line of sight.

Usage (from the site folder): python -s $RTFLOW/tools/stage3_aggregate.py <batch_dir> <reference_job> [job ...]
<batch_dir> holds one folder per job (metrics.json, H.npy, meta.json). Writes summary.json and summary.md there.
Agreement per probe: complex correlation of the 4 x 8 panel channel over 14 RBGs, and its power difference (dB).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

METRICS = ["path_gain_db", "panel_power_db", "ds_ns", "asd_deg", "asa_deg", "zsd_deg", "zsa_deg", "k_factor_db",
           "et2_loss_db", "spatial_pr", "n_paths", "power_share_diffraction", "power_share_diffuse"]


def load(d: Path):
    m = json.loads((d / "metrics.json").read_text())
    return m, np.load(d / "H.npy"), json.loads((d / "meta.json").read_text())


def pct(x, q):
    x = np.asarray([v for v in x if v is not None and np.isfinite(v)], float)
    return None if len(x) == 0 else float(np.percentile(x, q))


def main():
    root = Path(sys.argv[1]); ref = sys.argv[2]
    jobs = sys.argv[3:] or sorted(p.name for p in root.iterdir() if (p / "metrics.json").exists())
    mr, Hr, _ = load(root / ref)
    los = np.array([r["los_geom"] for r in mr])
    out = {"reference": ref, "probes": len(mr), "los_probes": int(los.sum()), "jobs": {}}
    for j in jobs:
        m, H, meta = load(root / j)
        assert [r["id"] for r in m] == [r["id"] for r in mr], f"{j}: probe ids differ from the reference"
        a, b = H.reshape(len(H), -1), Hr.reshape(len(Hr), -1)
        corr = np.abs((np.conj(b) * a).sum(1)) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)
        dp = 10 * np.log10(np.maximum((np.abs(a) ** 2).sum(1), 1e-300) / np.maximum((np.abs(b) ** 2).sum(1), 1e-300))
        agree = {}
        for lab, sel in (("all", np.ones(len(m), bool)), ("los", los), ("nlos", ~los)):
            if sel.any():
                agree[lab] = {"corr_median": float(np.median(corr[sel])), "corr_p5": float(np.percentile(corr[sel], 5)),
                              "corr_min": float(corr[sel].min()), "abs_dp_median": float(np.median(np.abs(dp[sel]))),
                              "abs_dp_p95": float(np.percentile(np.abs(dp[sel]), 95)), "abs_dp_max": float(np.abs(dp[sel]).max())}
        dist = {}
        for k in METRICS:
            for lab, sel in (("los", los), ("nlos", ~los)):
                vals = [r.get(k) for r, s in zip(m, sel) if s]
                dist[f"{k}|{lab}"] = {"p10": pct(vals, 10), "median": pct(vals, 50), "p90": pct(vals, 90)}
        out["jobs"][j] = {"note": meta["job"].get("note", ""), "seconds": meta["seconds"], "gpu_peak_mib": meta["gpu_peak_mib"],
                          "host": meta.get("host"), "code_version": meta.get("code_version"), "agreement": agree,
                          "distributions": dist}
    (root / "summary.json").write_text(json.dumps(out, indent=1))

    f = lambda x, n=3: "" if x is None else f"{x:.{n}f}"
    L = [f"# Stage 3 summary: {root.name} (reference {ref}; {len(mr)} probes, {int(los.sum())} with line of sight)", "",
         "## Agreement with the reference (4 x 8 panel channel over 14 RBGs)", "",
         "| Job | Time (min) | GPU (GiB) | Corr. median / p5 / min (LOS) | Corr. median / p5 / min (NLOS) | abs dP median / p95 / max (dB, all) | Note |",
         "|---|---|---|---|---|---|---|"]
    for j, v in out["jobs"].items():
        A = v["agreement"]; lo = A.get("los", {}); nl = A.get("nlos", {}); al = A["all"]
        L.append(f"| {j} | {v['seconds'] / 60:.1f} | {v['gpu_peak_mib'] / 1024:.1f} | "
                 f"{f(lo.get('corr_median'), 4)} / {f(lo.get('corr_p5'), 4)} / {f(lo.get('corr_min'), 4)} | "
                 f"{f(nl.get('corr_median'), 4)} / {f(nl.get('corr_p5'), 4)} / {f(nl.get('corr_min'), 4)} | "
                 f"{f(al['abs_dp_median'], 2)} / {f(al['abs_dp_p95'], 2)} / {f(al['abs_dp_max'], 2)} | {v['note']} |")
    L += ["", "## Medians of the metrics (LOS / NLOS)", "",
          "| Job | " + " | ".join(METRICS) + " |", "|---|" + "---|" * len(METRICS)]
    for j, v in out["jobs"].items():
        D = v["distributions"]
        L.append(f"| {j} | " + " | ".join(f"{f(D[k + '|los']['median'], 2)} / {f(D[k + '|nlos']['median'], 2)}"
                                           for k in METRICS) + " |")
    (root / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:len(out["jobs"]) + 6]))


if __name__ == "__main__":
    main()
