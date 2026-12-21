"""Stage-5 validation of the time evolution (rtlib.mobility) on the walks of trajectories_v1.json.

Usage (from the site folder, CUDA): python -s $RTFLOW/tools/stage5_validate.py <batch_dir> <trajectories.json> [every=16] [speed=1.5]
<batch_dir> holds one run folder per walk (tools/stage3_run.py with "traj": [t]), named w<t>. For every walk:
    reference  each position's own first-pass and diffuse paths. One trace serves all positions, so the diffuse
               scatterers (ray hits) are the same for all of them. Position n is reached at t_n = n * step / speed.
    method     first-pass solves every `every` positions (16 x 1.5 cm = 0.24 m) carried by Doppler and blended
               with a linear cross-fade, plus the diffuse pass of the first position carried by Doppler.
    no re-solve  the first position's paths carried by Doppler for the whole walk (shows what re-solving buys).
One reference delay per walk: the shortest delay at the first position (LESSONS 7).
Metrics: correlation and power error against the reference over time; the step-to-step correlation of the
reference (ray-sampling flicker between neighbouring positions); temporal autocorrelation against lag.
Writes analysis.json, analysis.md and stage5_walks.png to <batch_dir>.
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
from rtlib.metrics import compare  # noqa: E402
from rtlib.mobility import at_solves, evolve  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402

_PRB = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])
LAGS = [1, 2, 5, 10, 20, 50, 100]                          # in steps (10 ms each at 1.5 m/s)


def autocorr(H, lags):
    out = {}
    for l in lags:
        if l < len(H):
            out[l] = float(np.mean(compare(H[l:], H[:-l])["corr"]))
    return out


def q(x, p):
    x = np.asarray(x, float)
    return float(np.percentile(x[np.isfinite(x)], p))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    bd, tf = Path(sys.argv[1]), Path(sys.argv[2])
    every = int(sys.argv[3]) if len(sys.argv) > 3 else 16
    speed = float(sys.argv[4]) if len(sys.argv) > 4 else 1.5
    T = json.loads(tf.read_text())
    bss = {b["name"]: b for b in T["base_stations"]}
    res, curves = {"every": every, "speed_mps": speed, "step_m": T["step_m"], "walks": {}}, {}
    for w in T["walks"]:
        t = w["traj"]
        run = bd / f"w{t}"
        if not (run / "raw").exists():
            continue
        b = bss[w["bs"]]
        pr = [p for p in T["probes"] if p["traj"] == t]
        n = len(pr)
        r1 = RawPaths.load(run / "raw" / f"{w['bs']}_pass1")
        r2p = run / "raw" / f"{w['bs']}_pass2"
        r2 = RawPaths.load(r2p) if r2p.with_suffix(".npz").exists() else None
        assert r1.num_rx == n, f"walk {t}: {r1.num_rx} traced positions, {n} expected"
        ue = np.random.default_rng(1000 + pr[0]["ue_seed"]).uniform(-np.pi / 2, np.pi / 2, 3)
        o = np.array(b["orientation"])
        tau_ref = float(r1.tau[0][r1.valid[0]].min())
        dt = T["step_m"] / speed
        times = np.arange(n) * dt
        vel = speed * np.array(w["direction"])
        args = (PANEL_4x8_V, o, ISO_V, ue, FREQS)
        Href = at_solves(r1, list(range(n)), tau_ref, *args)
        if r2 is not None:
            Href = Href + at_solves(r2, list(range(n)), tau_ref, *args)
        idx = sorted(set(list(range(0, n, every)) + [n - 1]))
        Hm = evolve(r1, idx, times[idx], times, vel, tau_ref, *args, diffuse=r2, diffuse_idx=0, diffuse_time=0.0)
        H0 = evolve(r1, [0], [0.0], times, vel, tau_ref, *args, diffuse=r2, diffuse_idx=0, diffuse_time=0.0)
        cm, c0 = compare(Hm, Href), compare(H0, Href)
        nm = np.sum(np.abs(Hm - Href) ** 2, axis=(1, 2)) / np.sum(np.abs(Href) ** 2, axis=(1, 2))
        flick = compare(Href[1:], Href[:-1])["corr"]
        jump = lambda H: np.linalg.norm((H[1:] - H[:-1]).reshape(n - 1, -1), axis=1) / np.linalg.norm(H[:-1].reshape(n - 1, -1), axis=1)
        p = lambda H: 10 * np.log10(np.sum(np.abs(H) ** 2, axis=(1, 2)))
        res["walks"][t] = {
            "kind": w["kind"], "bs": w["bs"], "los_steps": w["los_steps"], "steps": n, "solves": len(idx),
            "method": {"corr_median": q(cm["corr"], 50), "corr_p5": q(cm["corr"], 5), "corr_min": float(cm["corr"].min()),
                       "nmse_db_median": q(10 * np.log10(nm), 50), "nmse_db_p95": q(10 * np.log10(nm), 95),
                       "abs_dp_p95": q(np.abs(cm["dp_db"]), 95)},
            "no_resolve": {"corr_median": q(c0["corr"], 50), "corr_p5": q(c0["corr"], 5), "corr_min": float(c0["corr"].min()),
                           "abs_dp_p95": q(np.abs(c0["dp_db"]), 95)},
            "reference_step_corr": {"median": q(flick, 50), "p1": q(flick, 1), "min": float(flick.min())},
            "step_jump": {"reference_max": float(jump(Href).max()), "method_max": float(jump(Hm).max()),
                          "reference_p99": q(jump(Href), 99), "method_p99": q(jump(Hm), 99)},
            "autocorr": {"reference": autocorr(Href, LAGS), "method": autocorr(Hm, LAGS)},
            "power_span_db": float(p(Href).max() - p(Href).min())}
        curves[t] = (times, p(Href), p(Hm), cm["corr"], flick)
    (bd / "analysis.json").write_text(json.dumps(res, indent=1))
    write_md(bd / "analysis.md", res)
    plot(bd / "stage5_walks.png", res, curves)
    print((bd / "analysis.md").read_text(encoding="utf-8"))


def write_md(path, r):
    f = lambda x, n=3: f"{x:.{n}f}"
    L = [f"# Stage 5 · validation of the time evolution (speed {r['speed_mps']} m/s, positions every {r['step_m'] * 100:.1f} cm, "
         f"first-pass solves every {r['every']} positions)", "",
         "Reference: every position's own paths. Method: solves every 0.24 m with Doppler and cross-fade, the diffuse pass of "
         "the first position carried by Doppler. No re-solve: the first position's paths carried by Doppler.", "",
         "| Walk | Kind | Station | LOS steps | Method corr. median / p5 / min | Method NMSE median / p95 (dB) | No re-solve corr. median / p5 / min | Reference step corr. p1 / min | Step jump p99, reference / method |",
         "|---|---|---|---|---|---|---|---|---|"]
    for t, v in r["walks"].items():
        m, z, s, j = v["method"], v["no_resolve"], v["reference_step_corr"], v["step_jump"]
        L.append(f"| {t} | {v['kind']} | {v['bs']} | {v['los_steps']}/{v['steps']} | {f(m['corr_median'], 4)} / {f(m['corr_p5'], 4)} / "
                 f"{f(m['corr_min'], 4)} | {f(m['nmse_db_median'], 1)} / {f(m['nmse_db_p95'], 1)} | {f(z['corr_median'], 3)} / "
                 f"{f(z['corr_p5'], 3)} / {f(z['corr_min'], 3)} | {f(s['p1'], 4)} / {f(s['min'], 4)} | "
                 f"{f(j['reference_p99'])} / {f(j['method_p99'])} |")
    L += ["", "Temporal autocorrelation (mean channel correlation at a lag; 1 step = 10 ms):", "",
          "| Walk | " + " | ".join(f"{l * 10} ms ref / method" for l in LAGS) + " |", "|---|" + "---|" * len(LAGS)]
    for t, v in r["walks"].items():
        a, b = v["autocorr"]["reference"], v["autocorr"]["method"]
        L.append(f"| {t} | " + " | ".join(f"{a.get(str(l), a.get(l, float('nan'))):.3f} / {b.get(str(l), b.get(l, float('nan'))):.3f}"
                                           for l in LAGS) + " |")
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def plot(path, r, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(curves)
    if not n:
        return
    fig, ax = plt.subplots(2, n, figsize=(3.2 * n, 5.2), squeeze=False)
    for c, (t, (tm, pr, pm, cm, fl)) in enumerate(curves.items()):
        v = r["walks"][t]
        ax[0, c].plot(tm, pr, label="reference (every position)")
        ax[0, c].plot(tm, pm, "--", label="solves every 0.24 m")
        ax[0, c].set_title(f"walk {t}: {v['kind']}, {v['bs']}", fontsize=9)
        ax[0, c].set_xlabel("time (s)"); ax[0, c].set_ylabel("channel power (dB)")
        ax[1, c].plot(tm, cm, label="method vs reference")
        ax[1, c].plot(tm[1:], fl, ":", label="reference step to step")
        ax[1, c].set_xlabel("time (s)"); ax[1, c].set_ylabel("correlation"); ax[1, c].set_ylim(0.5, 1.01)
    ax[0, 0].legend(fontsize=7); ax[1, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
