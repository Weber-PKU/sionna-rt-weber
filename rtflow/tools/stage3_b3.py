"""Batch-B3 analysis: the diffuse pass on the depth-6 first pass.

Usage (from the site folder, CUDA): python -s $RTFLOW/tools/stage3_b3.py results/campus_pku/v04/sim_check/stage3
Reads B3/<job>/{metrics.json, H.npy, meta.json, raw/} and B2/{r256_d6, u4x128_d6}; writes B3/analysis.json and
B3/analysis.md, and caches each job's first-pass and diffuse channels in B3/<job>/H_parts.npz.

Each job's channel is split into its first-pass part H1 and its diffuse part Hd by synthesising the stored raw
paths again (rtlib.synth, the same call as tools/stage3_run.py); the script checks that H1 + Hd reproduces H.npy.
Questions:
 1. Is the first pass reproducible? Jobs with the same configuration and seed are compared as path sets
    (RawPaths.path_keys) and as channels.
 2. How much power does the diffuse pass add (omni, and through the panel), with how many paths and how many
    effective scatterers per probe?
 3. How do the statistics move with the facade S, the pattern, the diffuse depth and the mesh?
 4. Monte Carlo behaviour. The diffuse field is a sum over many point scatterers (ray hits): its power should
    converge with the samples while its realisation (the per-probe phase pattern) changes with every sample set.
    Measured on Hd alone and on the total channel with one common first pass, so first-pass noise does not enter.
 5. Does the first-pass ray-set difference of B2 (2.56e8 rays against four merged seeds x 1.28e8) still matter once
    the diffuse part is present?
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results

from rtlib.devices import ISO_V, PANEL_4x8_V  # noqa: E402
from rtlib.metrics import compare, panel_metrics, propagation_metrics  # noqa: E402
from rtlib.rawpaths import DIFFUSE, RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

# jobs whose first pass has the configuration and seed of p1_lib (library S; the pattern does not touch the
# specular scaling)
SAME_P1 = ["d2_fs3", "d2_fs3_lamb", "d1_fs3", "d3_fs3", "d2_fs3_n4", "d2_fs3_seed2", "d2_fs3_seed11"]
DIFFUSE_JOBS = ["d2_fs2", "d2_fs3", "d2_fs4", "d2_fs3_lamb", "d1_fs3", "d3_fs3", "d2_fs3_n4", "d2_fs3_seed2",
                "d2_fs3_seed11", "d2_fs3_full", "d2_fs3_full_occ10"]
ORDER = ["p1_s0", "p1_lib"] + DIFFUSE_JOBS
STATS = ["path_gain_db", "panel_power_db", "ds_ns", "asd_deg", "asa_deg", "zsd_deg", "zsa_deg", "k_factor_db",
         "et2_loss_db", "spatial_pr", "n_paths", "power_share_diffuse"]
BS = ["N", "J", "S", "E"]
PAIRED = ["path_gain_db", "ds_ns", "asd_deg", "asa_deg", "zsa_deg", "et2_loss_db", "spatial_pr"]
_PRB = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])


def load(d: Path):
    return json.loads((d / "metrics.json").read_text()), np.load(d / "H.npy"), json.loads((d / "meta.json").read_text())


def col(m, k):
    return np.array([np.nan if r.get(k) is None else float(r[k]) for r in m])


def q(x, p):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return None if len(x) == 0 else float(np.percentile(x, p))


def probe_info(probes_file: Path):
    """Per station: global rows (sorted by id) of its probes in traced order, UE orientations, station orientation."""
    P = json.loads(probes_file.read_text())
    ids = sorted(p["id"] for p in P["probes"])
    row = {i: k for k, i in enumerate(ids)}
    info = {}
    for b in P["base_stations"]:
        pr = [p for p in P["probes"] if p["bs"] == b["name"]]
        info[b["name"]] = {"rows": np.array([row[p["id"]] for p in pr]),
                           "ue": np.array([np.random.default_rng(1000 + p.get("ue_seed", p["id"])).uniform(-np.pi / 2, np.pi / 2, 3)
                                           for p in pr]),
                           "orientation": np.array(b["orientation"])}
    return info, len(ids)


def split_channels(jd: Path, info, n):
    """(H1, Hd) [n, 14, 32] of a job from its raw paths (cached in H_parts.npz); Hd = 0 without a diffuse pass."""
    cache = jd / "H_parts.npz"
    if cache.exists():
        z = np.load(cache)
        return z["H1"], z["Hd"]
    H1 = np.zeros((n, 14, 32), np.complex64); Hd = np.zeros_like(H1)
    for b, I in info.items():
        for k, Hx in ((1, H1), (2, Hd)):
            f = jd / "raw" / f"{b}_pass{k}"
            if f.with_suffix(".npz").exists():
                r = RawPaths.load(f)
                Hx[I["rows"]] = synthesize(r, PANEL_4x8_V, I["orientation"], ISO_V, FREQS, [0.0],
                                           ue_orientations=I["ue"]).cpu().numpy()[:, 0]
    H = np.load(jd / "H.npy")
    err = np.linalg.norm((H1 + Hd - H).reshape(n, -1), axis=1) / np.maximum(np.linalg.norm(H.reshape(n, -1), axis=1), 1e-30)
    assert err.max() < 1e-3, f"{jd.name}: re-synthesis differs from H.npy (max rel. error {err.max():.2e})"
    np.savez_compressed(cache, H1=H1, Hd=Hd)
    return H1, Hd


def path_set_difference(x: RawPaths, r: RawPaths):
    """Per receiver: share of the omni power of x in paths that r lacks and of r in paths that x lacks (keys of
    RawPaths.path_keys; the order of the paths in the arrays is not reproducible), and the number of such paths."""
    kx, kr = x.path_keys(), r.path_keys()
    px, pr = (np.abs(x.a) ** 2).sum(axis=(1, 2)), (np.abs(r.a) ** 2).sum(axis=(1, 2))
    share = np.zeros((x.num_rx, 2)); cnt = np.zeros((x.num_rx, 2), int)
    for i in range(x.num_rx):
        vx, vr = np.nonzero(x.valid[i])[0], np.nonzero(r.valid[i])[0]
        sx = {tuple(k) for k in kx[i, vx]}; sr = {tuple(k) for k in kr[i, vr]}
        ox = np.array([tuple(k) not in sr for k in kx[i, vx]], bool)
        orr = np.array([tuple(k) not in sx for k in kr[i, vr]], bool)
        share[i] = [px[i, vx][ox].sum() / max(px[i, vx].sum(), 1e-300), pr[i, vr][orr].sum() / max(pr[i, vr].sum(), 1e-300)]
        cnt[i] = [ox.sum(), orr.sum()]
    return share, cnt


def first_pass_identity(b3: Path, jobs, H1, ref_job="p1_lib"):
    out = {}
    ref = {b: RawPaths.load(b3 / ref_job / "raw" / f"{b}_pass1") for b in BS}
    for j in jobs:
        share, cnt, tot = [], [], []
        for b in BS:
            x = RawPaths.load(b3 / j / "raw" / f"{b}_pass1")
            s, c = path_set_difference(x, ref[b])
            share.append(s); cnt.append(c); tot.append(ref[b].valid.sum(1))
        s, c, t = np.concatenate(share), np.concatenate(cnt), np.concatenate(tot)
        cmp = compare(H1[j], H1[ref_job])
        out[j] = {"receivers_differing": int((c.sum(1) > 0).sum()), "paths_differing_median": float(np.median(c.sum(1))),
                  "paths_median": float(np.median(t)), "power_share_differing_p95": float(np.percentile(s.max(1), 95)),
                  "power_share_differing_max": float(s.max()), "h1_corr_min": float(cmp["corr"].min()),
                  "h1_corr_p5": float(np.percentile(cmp["corr"], 5)), "h1_abs_dp_max": float(np.abs(cmp["dp_db"]).max())}
    return out


def diffuse_scatterers(jd: Path, info, n):
    """Per probe: number of diffuse paths, their effective number (sum p)^2 / sum p^2, the strongest one's share."""
    cnt, neff, top = np.full(n, np.nan), np.full(n, np.nan), np.full(n, np.nan)
    for b, I in info.items():
        f = jd / "raw" / f"{b}_pass2"
        if not f.with_suffix(".npz").exists():
            return None
        x = RawPaths.load(f)
        p = np.where(x.valid & x.has_type(DIFFUSE), (np.abs(x.a) ** 2).sum(axis=(1, 2)), 0.0)
        s1, s2 = p.sum(1), (p ** 2).sum(1)
        cnt[I["rows"]] = (p > 0).sum(1)
        neff[I["rows"]] = np.where(s2 > 0, s1 ** 2 / np.maximum(s2, 1e-300), 0)
        top[I["rows"]] = np.where(s1 > 0, p.max(1) / np.maximum(s1, 1e-300), np.nan)
    return {"n_diffuse": cnt, "n_eff": neff, "top_share": top}


def recombined_metrics(p1_job: Path, p2_job: Path, info, n):
    """Omni metrics of the first pass of one job with the diffuse pass of another (V transmit port)."""
    keys = ("path_gain_db", "ds_ns", "asd_deg", "asa_deg", "zsa_deg")
    out = {k: np.full(n, np.nan) for k in keys}
    for b, I in info.items():
        a = RawPaths.load(p1_job / "raw" / f"{b}_pass1")
        d = RawPaths.load(p2_job / "raw" / f"{b}_pass2")
        a = RawPaths(a.a[:, :, :1], a.tau, a.k_t, a.k_r, a.doppler, a.types, a.valid, a.meta, a.prims)
        m = propagation_metrics(RawPaths.concat_paths([a, d]))
        for k in keys:
            out[k][I["rows"]] = m[k]
    return out


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    s3 = Path(sys.argv[1])
    b3, b2 = s3 / "B3", s3 / "B2"
    jobs = [j for j in ORDER if (b3 / j / "metrics.json").exists()]
    D = {j: load(b3 / j) for j in jobs}
    m0 = D[jobs[0]][0]
    los = np.array([r["los_geom"] for r in m0])
    ids = [r["id"] for r in m0]
    assert all([r["id"] for r in D[j][0]] == ids for j in jobs), "probe ids differ between jobs"
    info, n = probe_info(ROOT / D[jobs[0]][2]["job"]["probes"])
    res = {"jobs": jobs, "probes": n, "los_probes": int(los.sum())}
    sel = {"los": los, "nlos": ~los}
    H1, Hd = {}, {}
    for j in jobs:
        H1[j], Hd[j] = split_channels(b3 / j, info, n)
    pw = lambda H: (np.abs(H) ** 2).reshape(len(H), -1).sum(1)

    # 1. first-pass reproducibility
    rep = first_pass_identity(b3, [j for j in SAME_P1 if j in D], H1) if "p1_lib" in D else {}
    if "p1_lib" in D and (b2 / "r256_d6/H.npy").exists():
        c = compare(np.load(b2 / "r256_d6/H.npy"), H1["p1_lib"])
        rep["B2/r256_d6 (channel only)"] = {"h1_corr_min": float(c["corr"].min()), "h1_corr_p5": float(np.percentile(c["corr"], 5)),
                                            "h1_abs_dp_max": float(np.abs(c["dp_db"]).max())}
    if all(j in D for j in ("p1_s0", "p1_lib")):
        c = compare(H1["p1_lib"], H1["p1_s0"])
        res["specular_scaling"] = {lab: {"corr_p5": q(c["corr"][s], 5), "dp_median": q(c["dp_db"][s], 50),
                                         "dp_p5": q(c["dp_db"][s], 5)} for lab, s in sel.items()}
    res["first_pass_reproducibility"] = rep

    # 2. diffuse power, paths and effective scatterers
    dif = {}
    for j in [j for j in DIFFUSE_JOBS if j in D]:
        share = col(D[j][0], "power_share_diffuse")
        pshare = pw(Hd[j]) / np.maximum(pw(H1[j] + Hd[j]), 1e-300)
        sc = diffuse_scatterers(b3 / j, info, n)
        rec = {}
        for lab, s in sel.items():
            rec[lab] = {"share_p10": q(share[s], 10), "share_median": q(share[s], 50), "share_p90": q(share[s], 90),
                        "panel_share_median": q(pshare[s], 50), "panel_share_p90": q(pshare[s], 90),
                        "panel_share_max": q(pshare[s], 100)}
            if sc is not None:
                rec[lab].update({"n_diffuse_median": q(sc["n_diffuse"][s], 50), "n_eff_p10": q(sc["n_eff"][s], 10),
                                 "n_eff_median": q(sc["n_eff"][s], 50), "top_share_p90": q(sc["top_share"][s], 90)})
        dif[j] = rec
    res["diffuse"] = dif

    # 3. statistics per job (p10 / median / p90 per LOS class)
    res["stats"] = {j: {f"{k}|{lab}": [q(col(D[j][0], k)[s], 10), q(col(D[j][0], k)[s], 50), q(col(D[j][0], k)[s], 90)]
                        for k in STATS for lab, s in sel.items()} for j in jobs}

    # 4. Monte Carlo behaviour of the diffuse part, on one common first pass (that of p1_lib)
    mc = {}
    if "p1_lib" in D:
        Hc = H1["p1_lib"]

        def pinc(j):         # incoherent diffuse power per probe [linear], from the omni metrics
            m = D[j][0]
            return 10 ** (col(m, "path_gain_db") / 10) * col(m, "power_share_diffuse")

        pairs = [("d2_fs3", "d2_fs3_seed2"), ("d2_fs3", "d2_fs3_seed11"), ("d2_fs3_seed2", "d2_fs3_seed11"),
                 ("d2_fs3", "d2_fs3_n4"), ("d2_fs3_seed2", "d2_fs3_n4"), ("d2_fs3_seed11", "d2_fs3_n4"),
                 ("d1_fs3", "d2_fs3"), ("d1_fs3", "d3_fs3"), ("d2_fs3", "d3_fs3"), ("d2_fs3_n4", "d3_fs3"),
                 ("d2_fs3", "d2_fs3_lamb")]
        for a, b in pairs:
            if a not in D or b not in D:
                continue
            cd = compare(Hd[a], Hd[b])
            ct = compare(Hc + Hd[a], Hc + Hd[b])
            dpi = 10 * np.log10(np.maximum(pinc(a), 1e-300) / np.maximum(pinc(b), 1e-300))
            dpp = 10 * np.log10(np.maximum(pw(Hd[a]), 1e-300) / np.maximum(pw(Hd[b]), 1e-300))
            mc[f"{a}|{b}"] = {lab: {"hd_corr_median": q(cd["corr"][s], 50), "hd_panel_dp_abs_median": q(np.abs(dpp[s]), 50),
                                    "hd_panel_dp_median": q(dpp[s], 50),
                                    "incoh_dp_abs_median": q(np.abs(dpi[s]), 50), "incoh_dp_abs_p95": q(np.abs(dpi[s]), 95),
                                    "incoh_dp_median": q(dpi[s], 50),
                                    "total_corr_median": q(ct["corr"][s], 50), "total_corr_p5": q(ct["corr"][s], 5),
                                    "total_dp_abs_p95": q(np.abs(ct["dp_db"][s]), 95)} for lab, s in sel.items()}
        for j in ("d2_fs3", "d2_fs3_n4"):            # how much adding the diffuse part changes the channel
            if j in D:
                c = compare(Hc + Hd[j], Hc)
                mc[f"{j}|p1_lib"] = {lab: {"total_corr_median": q(c["corr"][s], 50), "total_corr_p5": q(c["corr"][s], 5),
                                           "total_dp_median": q(c["dp_db"][s], 50)} for lab, s in sel.items()}
    res["monte_carlo"] = mc

    # 5. first-pass ray set with the diffuse part present (diffuse part of d2_fs3_n4 added to both)
    fp, fp_rows = {}, None
    if "d2_fs3_n4" in D and (b2 / "u4x128_d6/H.npy").exists():
        Hu = np.load(b2 / "u4x128_d6/H.npy")              # B2 traced the first pass only
        Ha, Hb = H1["d2_fs3_n4"] + Hd["d2_fs3_n4"], Hu + Hd["d2_fs3_n4"]
        c1, c2 = compare(Hu, H1["d2_fs3_n4"]), compare(Hb, Ha)
        pa, pb = panel_metrics(Ha), panel_metrics(Hb)
        rm = recombined_metrics(b2 / "u4x128_d6", b3 / "d2_fs3_n4", info, n)
        pg, ds = rm["path_gain_db"], rm["ds_ns"]
        fp_rows = {**rm, "et2_loss_db": np.asarray(pb["et2_loss_db"], float), "spatial_pr": np.asarray(pb["spatial_pr"], float)}
        mn = D["d2_fs3_n4"][0]
        for lab, s in sel.items():
            fp[lab] = {"first_pass_only": {"corr_median": q(c1["corr"][s], 50), "corr_p5": q(c1["corr"][s], 5),
                                           "abs_dp_p95": q(np.abs(c1["dp_db"][s]), 95)},
                       "with_diffuse": {"corr_median": q(c2["corr"][s], 50), "corr_p5": q(c2["corr"][s], 5),
                                        "abs_dp_p95": q(np.abs(c2["dp_db"][s]), 95)},
                       "medians": {"2.56e8 + diffuse": {"path_gain_db": q(col(mn, "path_gain_db")[s], 50),
                                                        "ds_ns": q(col(mn, "ds_ns")[s], 50),
                                                        "et2_loss_db": q(pa["et2_loss_db"][s], 50),
                                                        "spatial_pr": q(pa["spatial_pr"][s], 50)},
                                   "4 x 1.28e8 + diffuse": {"path_gain_db": q(pg[s], 50), "ds_ns": q(ds[s], 50),
                                                            "et2_loss_db": q(pb["et2_loss_db"][s], 50),
                                                            "spatial_pr": q(pb["spatial_pr"][s], 50)}}}
    res["first_pass_ray_set"] = fp

    # 7. paired per-probe differences (the median of 75 NLOS probes has a sampling noise of about 1 dB for the
    # eType II loss, so job-to-job comparisons use the per-probe differences on the same probes)
    per = {j: {k: col(D[j][0], k) for k in PAIRED} for j in jobs}
    if fp_rows is not None:
        per["u4x128_d6 + diffuse of d2_fs3_n4"] = fp_rows
    pairs = [("d2_fs2", "d2_fs3", "facade S 0.2 against 0.3"), ("d2_fs4", "d2_fs3", "facade S 0.4 against 0.3"),
             ("d2_fs3_lamb", "d2_fs3", "Lambertian against directive"), ("d1_fs3", "d2_fs3", "diffuse depth 1 against 2"),
             ("d3_fs3", "d2_fs3", "diffuse depth 3 against 2"), ("d2_fs3_n4", "d2_fs3", "4e6 against 1e6 samples"),
             ("d2_fs3_seed2", "d2_fs3", "diffuse seed 2 against 7"), ("d2_fs3_seed11", "d2_fs3", "diffuse seed 11 against 7"),
             ("d2_fs3_n4", "p1_lib", "diffuse part added (4e6)"), ("p1_lib", "p1_s0", "specular scaled by sqrt(1 - S^2)"),
             ("d2_fs3_full_occ10", "d2_fs3", "full against simplified mesh, with diffuse"),
             ("u4x128_d6 + diffuse of d2_fs3_n4", "d2_fs3_n4", "first pass 4 x 1.28e8 against 2.56e8 rays, with diffuse")]
    rng = np.random.default_rng(0)
    pd_ = {}
    for a, b, lab in pairs:
        if a not in per or b not in per:
            continue
        rec = {"label": lab}
        for cl, s in sel.items():
            for k in PAIRED:
                d = per[a][k][s] - per[b][k][s]
                d = d[np.isfinite(d)]
                if len(d) == 0:
                    continue
                boot = np.median(rng.choice(d, (2000, len(d))), axis=1)
                rec[f"{k}|{cl}"] = [float(np.median(d)), float(np.percentile(boot, 5)), float(np.percentile(boot, 95))]
        pd_[f"{a}|{b}"] = rec
    res["paired"] = pd_

    # 6. cost
    cost = {}
    for j in jobs:
        meta = D[j][2]
        p1 = [v.get("pass1_s") for v in meta["per_bs"].values() if v.get("pass1_s") is not None]
        p2 = [v.get("pass2_s") for v in meta["per_bs"].values() if v.get("pass2_s") is not None]
        cost[j] = {"minutes": meta["seconds"] / 60, "gpu_peak_gib": meta["gpu_peak_mib"] / 1024, "host": meta.get("host"),
                   "pass1_s_per_probe": sum(p1) / n if p1 else None, "pass2_s_per_probe": sum(p2) / n if p2 else None}
    res["cost"] = cost
    (b3 / "analysis.json").write_text(json.dumps(res, indent=1))
    write_md(b3 / "analysis.md", res)
    print((b3 / "analysis.md").read_text(encoding="utf-8"))


def write_md(path: Path, r: dict):
    f = lambda x, n=2: "–" if x is None else f"{x:.{n}f}"
    SEP = " \\| "
    two = lambda v, k, n=2: SEP.join(f(v[lab].get(k), n) for lab in ("los", "nlos"))
    L = [f"# Stage 3 · B3 analysis (diffuse pass; {r['probes']} probes, {r['los_probes']} with line of sight)", "",
         "Generated by `tools/stage3_b3.py` from each job's `metrics.json`, `H.npy` and `raw/`. Cells with two values "
         "give LOS \\| NLOS. H1 and Hd are the first-pass and diffuse parts of the panel channel.", "",
         "## 1. First-pass reproducibility (against p1_lib: same configuration and seed)", "",
         "| Job | Receivers whose path sets differ | Paths differing (median) / paths (median) | Power in differing paths p95 / max | H1 corr. p5 / min | H1 abs dP max (dB) |",
         "|---|---|---|---|---|---|"]
    for j, v in r["first_pass_reproducibility"].items():
        if "receivers_differing" in v:
            L.append(f"| {j} | {v['receivers_differing']} | {v['paths_differing_median']:.0f} / {v['paths_median']:.0f} | "
                     f"{v['power_share_differing_p95']:.1e} / {v['power_share_differing_max']:.1e} | "
                     f"{v['h1_corr_p5']:.5f} / {v['h1_corr_min']:.5f} | {v['h1_abs_dp_max']:.3f} |")
        else:
            L.append(f"| {j} | – | – | – | {v['h1_corr_p5']:.5f} / {v['h1_corr_min']:.5f} | {v['h1_abs_dp_max']:.3f} |")
    if "specular_scaling" in r:
        v = r["specular_scaling"]
        L += ["", "Specular scaling by sqrt(1 − S²) (p1_lib against p1_s0): power change median / p5 " +
              "; ".join(f"{lab} {f(v[lab]['dp_median'])} / {f(v[lab]['dp_p5'])} dB, corr. p5 {f(v[lab]['corr_p5'], 4)}"
                        for lab in ("los", "nlos")) + "."]
    L += ["", "## 2. Diffuse power, paths and effective scatterers", "",
          "| Job | Omni share p10 / median / p90 | Panel share median / p90 / max | Diffuse paths (median) | Effective scatterers p10 / median | Strongest path's share p90 |",
          "|---|---|---|---|---|---|"]
    for j, v in r["diffuse"].items():
        c1 = SEP.join(" / ".join(f(v[lab].get(k), 3) for k in ("share_p10", "share_median", "share_p90")) for lab in ("los", "nlos"))
        c2 = SEP.join(" / ".join(f(v[lab].get(k), 3) for k in ("panel_share_median", "panel_share_p90", "panel_share_max"))
                      for lab in ("los", "nlos"))
        c3 = two(v, "n_diffuse_median", 0)
        c4 = SEP.join(" / ".join(f(v[lab].get(k), 0) for k in ("n_eff_p10", "n_eff_median")) for lab in ("los", "nlos"))
        L.append(f"| {j} | {c1} | {c2} | {c3} | {c4} | {two(v, 'top_share_p90', 3)} |")
    L += ["", "## 3. Medians per job", ""]
    keys = ["path_gain_db", "ds_ns", "asd_deg", "asa_deg", "zsa_deg", "k_factor_db", "et2_loss_db", "spatial_pr", "n_paths"]
    L += ["| Job | " + " | ".join(keys) + " |", "|---|" + "---|" * len(keys)]
    for j, v in r["stats"].items():
        cells = []
        for k in keys:
            nd = 0 if k == "n_paths" else (2 if k == "spatial_pr" else 1)
            cells.append(f(v[f"{k}|los"][1], nd) + SEP + f(v[f"{k}|nlos"][1], nd))
        L.append(f"| {j} | " + " | ".join(cells) + " |")
    L += ["", "## 4. Monte Carlo behaviour of the diffuse part (one common first pass, that of p1_lib)", "",
          "| Pair | Hd corr. median | Hd panel power abs diff. median (dB) | Incoherent diffuse power diff. median, abs median / p95 (dB) | Total corr. median / p5 | Total abs dP p95 (dB) |",
          "|---|---|---|---|---|---|"]
    for p, v in r["monte_carlo"].items():
        if "hd_corr_median" not in v["los"]:
            continue
        inc = SEP.join(f(v[lab]["incoh_dp_median"]) + ", " + f(v[lab]["incoh_dp_abs_median"]) + " / " + f(v[lab]["incoh_dp_abs_p95"])
                       for lab in ("los", "nlos"))
        tot = SEP.join(f(v[lab]["total_corr_median"], 4) + " / " + f(v[lab]["total_corr_p5"], 4) for lab in ("los", "nlos"))
        L.append(f"| {p} | {two(v, 'hd_corr_median', 3)} | {two(v, 'hd_panel_dp_abs_median')} | {inc} | {tot} | "
                 f"{two(v, 'total_dp_abs_p95')} |")
    for p, v in r["monte_carlo"].items():
        if "hd_corr_median" in v["los"]:
            continue
        L.append(f"\nAdding the diffuse part ({p}): total corr. median / p5 " + "; ".join(
            f"{lab} {f(v[lab]['total_corr_median'], 4)} / {f(v[lab]['total_corr_p5'], 4)}, power change median {f(v[lab]['total_dp_median'])} dB"
            for lab in ("los", "nlos")) + ".")
    fp = r["first_pass_ray_set"]
    if fp:
        L += ["", "## 5. First-pass ray set (2.56e8 against four merged seeds × 1.28e8, depth 6) with the diffuse part of d2_fs3_n4", "",
              "| | First pass only: corr. median / p5, abs dP p95 | With the diffuse part: corr. median / p5, abs dP p95 |",
              "|---|---|---|"]
        for lab in ("los", "nlos"):
            a, b = fp[lab]["first_pass_only"], fp[lab]["with_diffuse"]
            L.append(f"| {lab} | {f(a['corr_median'], 4)} / {f(a['corr_p5'], 4)}, {f(a['abs_dp_p95'])} dB | "
                     f"{f(b['corr_median'], 4)} / {f(b['corr_p5'], 4)}, {f(b['abs_dp_p95'])} dB |")
        L += ["", "| Medians | path gain (dB) | DS (ns) | eType II loss (dB) | participation ratio |", "|---|---|---|---|---|"]
        for lab in ("los", "nlos"):
            for k, v in fp[lab]["medians"].items():
                L.append(f"| {lab}: {k} | {f(v['path_gain_db'])} | {f(v['ds_ns'], 1)} | {f(v['et2_loss_db'])} | {f(v['spatial_pr'])} |")
    if r.get("paired"):
        L += ["", "## 7. Paired per-probe differences (median of the per-probe differences, bootstrap 90 % interval over probes)", "",
              "The median over 75 NLOS probes moves by about 1 dB of eType II loss between equivalent runs, so the differences "
              "between jobs are taken probe by probe.", "",
              "| Comparison | " + " | ".join(PAIRED) + " |", "|---|" + "---|" * len(PAIRED)]
        for k_, v in r["paired"].items():
            cells = []
            for k in PAIRED:
                nd = 3 if k == "spatial_pr" else (1 if k in ("ds_ns", "asd_deg", "asa_deg", "zsa_deg") else 2)
                cells.append(SEP.join(("–" if f"{k}|{cl}" not in v else
                                       f"{v[f'{k}|{cl}'][0]:+.{nd}f} [{v[f'{k}|{cl}'][1]:+.{nd}f}, {v[f'{k}|{cl}'][2]:+.{nd}f}]")
                                      for cl in ("los", "nlos")))
            L.append(f"| {v['label']} | " + " | ".join(cells) + " |")
    L += ["", "## 6. Cost", "", "| Job | Minutes | GPU peak (GiB) | Host | First pass s/probe | Diffuse pass s/probe |",
          "|---|---|---|---|---|---|"]
    for j, v in r["cost"].items():
        L.append(f"| {j} | {v['minutes']:.1f} | {v['gpu_peak_gib']:.1f} | {v['host']} | {f(v['pass1_s_per_probe'])} | "
                 f"{f(v['pass2_s_per_probe'])} |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
