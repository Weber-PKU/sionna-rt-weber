"""Stage-4 analysis: the RT channels of every user point against TR 38.901 UMi and the pre-training UMi channels.

Usage (from the site folder, CUDA): python -s $RTFLOW/tools/stage4_analysis.py <batch_dir> <links.json> <umi_ref_dir>
<batch_dir> holds stage-3-style job folders (metrics.json, H.npy, meta.json) that together cover every link of
<links.json> (tools/make_links.py: id = point * n_bs + station). Writes analysis.json, analysis.md and figures there.

Level 1, propagation (omni path gain with unpolarised isotropic antennas, rtlib.metrics):
    path loss against distance per geometric LOS class, residual to the 38.901 UMi-Street Canyon formula;
    LOS probability against 2D distance (all station-point links);
    delay and angle spreads and K-factor of the serving links against the 38.901 log-normal parameters.
Level 2, what the scheduler sees (serving station = largest mean panel power, the RSRP of the panel):
    SNR of the pre-training noise model (flat 20 dB IoT);
    SINR with the three other stations as full-load interferers with random precoders (mean |h^T w|^2 = |h|^2 / M)
    and thermal noise only (-174 dBm/Hz + 7 dB NF), and the interference-over-thermal this implies;
    eType II loss, spatial participation ratio, and the squared cosine of user pairs within one cell
    (8 users drawn among the points a station serves, like one pre-training episode).
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
from rtlib import umi_ref as U  # noqa: E402
from rtlib.metrics import snr_db  # noqa: E402

P_TOT_DBM, N0_DBM_HZ, NF_DB, M = 30.0, -174.0, 7.0, 32
BW_HZ = 106 * 12 * 15e3
FC = 3.5e9
D_BINS = [10, 25, 50, 75, 100, 150, 200, 300, 600]


def q(x, ps=(10, 50, 90)):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return {f"p{p}": (float(np.percentile(x, p)) if len(x) else None) for p in ps} | {"n": int(len(x))}


def load_links(batch: Path, n_links: int):
    rows, H = [None] * n_links, None
    for d in sorted(p for p in batch.iterdir() if (p / "metrics.json").exists()):
        m = json.loads((d / "metrics.json").read_text())
        h = np.load(d / "H.npy")
        if H is None:
            H = np.zeros((n_links,) + h.shape[1:], np.complex64)
        for r, hr in zip(m, h):
            assert rows[r["id"]] is None, f"link {r['id']} appears twice ({d.name})"
            rows[r["id"]] = r; H[r["id"]] = hr
    missing = [i for i, r in enumerate(rows) if r is None]
    assert not missing, f"{len(missing)} links missing, e.g. {missing[:5]}"
    return rows, H


def pair_cos2(Hu):
    """Hu [K, G, M] -> squared cosine of every user pair, mean over RBGs."""
    Hn = Hu / np.maximum(np.linalg.norm(Hu, axis=-1, keepdims=True), 1e-30)
    C = np.abs(np.einsum("kgm,lgm->klg", Hn.conj(), Hn)) ** 2
    i, j = np.triu_indices(Hu.shape[0], 1)
    return C[i, j].mean(-1)


def main():
    batch, links_file, umi_dir = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    L = json.loads(links_file.read_text())
    names = [b["name"] for b in L["base_stations"]]
    nb, npt = len(names), L["user_points"]
    rows, H = load_links(batch, len(L["probes"]))
    col = lambda k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows]).reshape(npt, nb)
    pg, los = col("path_gain_db"), col("los_geom").astype(bool)
    d2d, d3d = col("d2d_m"), col("d3d_m")
    ppow = col("panel_power_db")
    Hp = H.reshape(npt, nb, *H.shape[1:])                                   # [point, station, G, M]
    res = {"links": len(rows), "points": npt, "stations": names}

    # ---------------------------------------------------------------- level 1: path loss and LOS probability
    reached = np.isfinite(pg) & (pg > -250)
    res["unreached_links"] = int((~reached).sum())
    pl = -pg
    pl_ref = np.where(los, U.pathloss_db(d2d, d3d, FC, los=True), U.pathloss_db(d2d, d3d, FC, los=False))
    resid = pl - pl_ref
    pl_tab = {}
    for cond, sel in (("los", los), ("nlos", ~los)):
        for lo, hi in zip(D_BINS[:-1], D_BINS[1:]):
            s = sel & reached & (d2d >= lo) & (d2d < hi)
            if s.sum() >= 5:
                pl_tab[f"{cond}|{lo}-{hi}"] = {"n": int(s.sum()), "pl_rt_median": float(np.median(pl[s])),
                                               "pl_3gpp_median": float(np.median(pl_ref[s])),
                                               "resid_median": float(np.median(resid[s])), "resid_std": float(np.std(resid[s]))}
        s = sel & reached & (d2d >= 10)
        pl_tab[f"{cond}|all"] = {"n": int(s.sum()), "resid_median": float(np.median(resid[s])),
                                 "resid_std": float(np.std(resid[s])), "sf_sigma_3gpp": U.SF_DB[cond]}
    res["path_loss"] = pl_tab
    lp = {}
    for lo, hi in zip(D_BINS[:-1], D_BINS[1:]):
        s = (d2d >= lo) & (d2d < hi)
        if s.sum():
            lp[f"{lo}-{hi}"] = {"n": int(s.sum()), "rt": float(los[s].mean()), "3gpp": float(U.los_probability(d2d[s]).mean())}
    res["los_probability"] = lp

    # ---------------------------------------------------------------- serving station
    serv = np.nanargmax(np.where(np.isfinite(ppow), ppow, -np.inf), 1)
    ar = np.arange(npt)
    s_los = los[ar, serv]
    res["serving"] = {"per_station": {n: int((serv == k).sum()) for k, n in enumerate(names)},
                      "los_share": float(s_los.mean()), "d2d": q(d2d[ar, serv])}

    # LSPs of the serving links against 38.901
    lsp = {}
    for cond, sel in (("los", s_los), ("nlos", ~s_los)):
        for k, key, scale in (("ds", "ds_ns", 1e-9), ("asd", "asd_deg", 1), ("asa", "asa_deg", 1), ("zsa", "zsa_deg", 1),
                              ("zsd", "zsd_deg", 1)):
            v = col(key)[ar, serv][sel] * scale
            v = v[np.isfinite(v) & (v > 0)]
            lg = np.log10(v)
            mu, sd = U.lsp_log10(k, cond, FC / 1e9, d2d[ar, serv][sel] if k == "zsd" else None)
            lsp[f"{k}|{cond}"] = {"n": int(len(v)), "rt_mu": float(lg.mean()) if len(v) else None,
                                  "rt_sigma": float(lg.std()) if len(v) else None,
                                  "3gpp_mu": float(np.mean(mu)), "3gpp_sigma": float(sd),
                                  "rt_median": float(np.median(v)) if len(v) else None,
                                  "3gpp_median": float(10 ** np.mean(mu))}
    kf = col("k_factor_db")[ar, serv][s_los]
    kf = kf[np.isfinite(kf)]
    lsp["k|los"] = {"n": int(len(kf)), "rt_mean_db": float(kf.mean()), "rt_std_db": float(kf.std()),
                    "3gpp_mean_db": U.K_DB["los"][0], "3gpp_std_db": U.K_DB["los"][1]}
    res["lsp"] = lsp

    # ---------------------------------------------------------------- level 2: the scheduler's view
    snr_flat = snr_db(ppow[ar, serv])
    g2 = (np.abs(Hp) ** 2).sum(-1)                                          # [point, station, G]
    p_g = 10 ** ((P_TOT_DBM - 30) / 10) / Hp.shape[2]                       # equal power per RBG (equal RBG widths)
    n_g = 10 ** ((N0_DBM_HZ + NF_DB - 30) / 10) * BW_HZ / Hp.shape[2]
    S = p_g * g2[ar, serv].sum(-1)
    other = np.ones((npt, nb), bool); other[ar, serv] = False
    I = (p_g * g2.sum(-1) / M * other).sum(1)
    N = n_g * Hp.shape[2]
    sinr = 10 * np.log10(S / (I + N))
    iot = 10 * np.log10((I + N) / N)
    from rtlib.metrics import panel_metrics
    pm = panel_metrics(Hp[ar, serv])
    umi = json.loads((umi_dir / "umi_ref.json").read_text())
    rng = np.random.default_rng(0)
    pairs = []
    for k in range(nb):
        idx = np.nonzero(serv == k)[0]
        if len(idx) < 8:
            continue
        for _ in range(int(round(500 * len(idx) / npt))):
            pairs += pair_cos2(Hp[rng.choice(idx, 8, replace=False), k]).tolist()
    ps = (5, 10, 25, 50, 75, 90, 95)
    res["scheduler_view"] = {
        "rt": {"snr_flat_db": q(snr_flat, ps), "snr_flat_above_30db": float((snr_flat > 30).mean()),
               "sinr_explicit_db": q(sinr, ps), "sinr_explicit_above_30db": float((sinr > 30).mean()),
               "iot_explicit_db": q(iot, ps), "et2_loss_db": q(pm["et2_loss_db"], ps), "spatial_pr": q(pm["spatial_pr"], ps),
               "single_direction_share_pr_below_1_5": float((pm["spatial_pr"] < 1.5).mean()),
               "pair_cos2": q(pairs, ps)},
        "umi": {"snr_flat_db": umi["dist"]["snr_flat_db"], "snr_flat_above_30db": umi["snr_above_30db"],
                "et2_loss_db": umi["dist"]["et2_loss_db"], "spatial_pr": umi["dist"]["spatial_pr"],
                "single_direction_share_pr_below_1_5": umi["single_direction_share_pr_below_1_5"],
                "pair_cos2": umi["pair_cos2"]}}
    np.savez_compressed(batch / "analysis_rows.npz", serv=serv, snr_flat=snr_flat, sinr=sinr, iot=iot,
                        et2=pm["et2_loss_db"], pr=pm["spatial_pr"], pg=pg, los=los, d2d=d2d, d3d=d3d,
                        pair_cos2=np.array(pairs, np.float32))
    (batch / "analysis.json").write_text(json.dumps(res, indent=1))
    figures(batch, pl, pl_ref, los, d2d, d3d, reached, snr_flat, sinr, pm, pairs, umi_dir)
    print(json.dumps(res, indent=1)[:6000])


def figures(out, pl, pl_ref, los, d2d, d3d, reached, snr_flat, sinr, pm, pairs, umi_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u = np.load(umi_dir / "umi_ref_rows.npz")
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    dd = np.logspace(1, np.log10(600), 100)
    d3 = np.sqrt(dd ** 2 + 8.5 ** 2)
    for cond, sel, c in (("LOS", los, "C0"), ("NLOS", ~los, "C3")):
        s = sel & reached & (d2d >= 10)
        ax[0].scatter(d3d[s], pl[s], s=3, alpha=0.3, color=c, label=f"RT {cond}")
        ax[0].plot(d3, U.pathloss_db(dd, d3, FC, los=cond == "LOS"), color=c, lw=2, label=f"38.901 UMi {cond}")
    ax[0].set_xscale("log"); ax[0].set_xlabel("3D distance (m)"); ax[0].set_ylabel("path loss (dB)"); ax[0].legend(fontsize=7)
    ax[0].invert_yaxis()
    cen, rt, ref = [], [], []
    for lo, hi in zip(D_BINS[:-1], D_BINS[1:]):
        s = (d2d >= lo) & (d2d < hi)
        if s.sum():
            cen.append(math.sqrt(lo * hi)); rt.append(los[s].mean()); ref.append(U.los_probability(d2d[s]).mean())
    ax[1].plot(cen, rt, "o-", label="RT (geometric, all station-point links)")
    ax[1].plot(cen, ref, "s--", label="38.901 UMi")
    ax[1].set_xscale("log"); ax[1].set_xlabel("2D distance (m)"); ax[1].set_ylabel("LOS probability"); ax[1].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "level1_pathloss_los.png", dpi=130); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.6))
    cdf = lambda a, x, **k: a.plot(np.sort(x), np.linspace(0, 1, len(x)), **k)
    cdf(ax[0], snr_flat, label="RT, flat 20 dB IoT"); cdf(ax[0], sinr, label="RT, explicit neighbours")
    cdf(ax[0], u["snr_flat_db"], label="pre-training UMi, flat IoT", ls="--")
    ax[0].axvline(30, color="k", lw=0.5); ax[0].set_xlabel("SNR / SINR (dB)")
    cdf(ax[1], pm["et2_loss_db"], label="RT"); cdf(ax[1], u["et2_loss_db"], label="UMi", ls="--"); ax[1].set_xlabel("eType II loss (dB)")
    cdf(ax[2], pm["spatial_pr"], label="RT"); cdf(ax[2], u["spatial_pr"], label="UMi", ls="--"); ax[2].set_xlabel("spatial participation ratio")
    cdf(ax[3], np.array(pairs), label="RT"); cdf(ax[3], u["pair_cos2"], label="UMi", ls="--"); ax[3].set_xlabel("user-pair squared cosine")
    for a in ax:
        a.legend(fontsize=7); a.set_ylabel("CDF")
    fig.tight_layout(); fig.savefig(out / "level2_scheduler_view.png", dpi=130); plt.close(fig)


if __name__ == "__main__":
    main()
