"""Compare stage-3 or RT runs link by link (paired per-probe differences, LESSONS 36).

Usage (from the site folder): python -s $RTFLOW/tools/compare_runs.py <reference run dir> <run dir> [<run dir> ...] [--out report.md]
Links are matched by id (a run may hold a subset of the reference's links). For each run against the reference:
  * panel channel (H.npy, 4 x 8 panel at the 14 RBG centres): correlation over antennas and RBGs, power difference;
  * metrics.json: per-link differences, run - reference, separately for links with and without geometric line of
    sight: median with a 90 % bootstrap interval, and the 10th and 90th percentiles of the per-link change;
  * cost from run.json / meta.json: seconds, GPU peak, per-station pass times.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ["path_gain_db", "panel_power_db", "ds_ns", "asa_deg", "asd_deg", "zsa_deg", "zsd_deg", "et2_loss_db",
        "spatial_pr", "k_factor_db", "power_share_diffraction", "power_share_diffuse", "n_paths", "n_with_diffraction",
        "n_with_refraction"]


def load(run: Path):
    m = json.loads((run / "metrics.json").read_text())
    H = np.load(run / "H.npy")
    ids = [r["id"] for r in m]
    meta = json.loads((run / "meta.json").read_text()) if (run / "meta.json").exists() else {}
    return {i: (r, H[k]) for k, (i, r) in enumerate(zip(ids, m))}, meta


def boot(x, rng, n=2000):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    if len(x) == 0:
        return (np.nan,) * 5
    med = np.median(x)
    bs = np.median(rng.choice(x, (n, len(x))), axis=1)
    return med, np.percentile(bs, 5), np.percentile(bs, 95), np.percentile(x, 10), np.percentile(x, 90)


def compare(ref, run, rng):
    common = sorted(set(ref) & set(run))
    out = {"links": len(common)}
    Ha = np.stack([ref[i][1] for i in common]); Hb = np.stack([run[i][1] for i in common])
    pa = np.sum(np.abs(Ha) ** 2, (1, 2)); pb = np.sum(np.abs(Hb) ** 2, (1, 2))
    corr = np.abs(np.sum(np.conj(Ha) * Hb, (1, 2))) / np.sqrt(pa * pb)
    dp = 10 * np.log10(pb / pa)
    out["corr_p5"], out["corr_median"], out["corr_min"] = float(np.percentile(corr, 5)), float(np.median(corr)), float(corr.min())
    out["dP_abs_p95"], out["dP_median"] = float(np.percentile(np.abs(dp), 95)), float(np.median(dp))
    out["per_link"] = {int(i): {"corr": float(c), "dP_db": float(d)} for i, c, d in zip(common, corr, dp)}
    for cls, sel in (("LOS", True), ("NLOS", False)):
        ids = [i for i in common if bool(ref[i][0].get("los_geom")) == sel]
        out[cls] = {"links": len(ids)}
        for k in KEYS:
            a = np.array([ref[i][0].get(k) if ref[i][0].get(k) is not None else np.nan for i in ids], float)
            b = np.array([run[i][0].get(k) if run[i][0].get(k) is not None else np.nan for i in ids], float)
            if np.all(np.isnan(a)) and np.all(np.isnan(b)):
                continue
            out[cls][k] = dict(zip(("median", "ci_lo", "ci_hi", "p10", "p90"), map(float, boot(b - a, rng))),
                               ref_median=float(np.nanmedian(a)) if not np.all(np.isnan(a)) else None,
                               run_median=float(np.nanmedian(b)) if not np.all(np.isnan(b)) else None)
    return out


def cost(run: Path, meta):
    rj = json.loads((run / "run.json").read_text()) if (run / "run.json").exists() else {}
    per = meta.get("per_bs", {})
    tot = lambda k: float(sum(v.get(k, 0) for v in per.values()))
    return {"seconds": meta.get("seconds"), "gpu_peak_mib": meta.get("gpu_peak_mib"), "sionna_rt": meta.get("sionna_rt"),
            "host": meta.get("host"), "pass1_s": tot("pass1_s"), "pass2_s": tot("pass2_s"), "pass3_s": tot("pass3_s"),
            "format": rj.get("format")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref"); ap.add_argument("runs", nargs="+"); ap.add_argument("--out")
    a = ap.parse_args()
    rng = np.random.default_rng(0)
    ref, rmeta = load(Path(a.ref))
    res = {"reference": a.ref, "reference_cost": cost(Path(a.ref), rmeta), "runs": {}}
    lines = [f"# Runs against {Path(a.ref).name}", "",
             f"Reference: {a.ref} (sionna-rt {rmeta.get('sionna_rt')}, {rmeta.get('seconds', 0):.0f} s, "
             f"GPU peak {rmeta.get('gpu_peak_mib')} MiB).", ""]
    for r in a.runs:
        run, meta = load(Path(r))
        c = compare(ref, run, rng); c["cost"] = cost(Path(r), meta)
        res["runs"][r] = c
        cc = c["cost"]
        lines += [f"## {Path(r).name}", "",
                  f"sionna-rt {cc['sionna_rt']} on {cc['host']}; {cc['seconds'] or 0:.0f} s (passes {cc['pass1_s']:.0f} / "
                  f"{cc['pass2_s']:.0f} / {cc['pass3_s']:.0f} s), GPU peak {cc['gpu_peak_mib']} MiB; {c['links']} common links.", "",
                  f"Panel channel: correlation median {c['corr_median']:.4f}, p5 {c['corr_p5']:.4f}, min {c['corr_min']:.4f}; "
                  f"power difference median {c['dP_median']:+.3f} dB, |dP| p95 {c['dP_abs_p95']:.3f} dB.", "",
                  "| metric | class | ref median | run median | paired median (90 % CI) | p10 / p90 of the change |",
                  "|---|---|---|---|---|---|"]
        for cls in ("LOS", "NLOS"):
            for k in KEYS:
                v = c[cls].get(k)
                if not v:
                    continue
                f = lambda x: "-" if x is None or not np.isfinite(x) else f"{x:.3g}"
                lines.append(f"| {k} | {cls} ({c[cls]['links']}) | {f(v['ref_median'])} | {f(v['run_median'])} | "
                             f"{v['median']:+.3g} ({v['ci_lo']:+.3g}, {v['ci_hi']:+.3g}) | {v['p10']:+.3g} / {v['p90']:+.3g} |")
        lines.append("")
    txt = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(txt, encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(res, indent=1, default=float))
    print(txt)


if __name__ == "__main__":
    main()
