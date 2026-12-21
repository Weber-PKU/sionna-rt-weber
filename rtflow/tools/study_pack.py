"""Storage of the diffuse pass: size against channel distortion (rtlib.pathpack).

Usage (from the site folder, CUDA): python -s $RTFLOW/tools/study_pack.py <run_dir> <out_dir>
<run_dir>: a run with raw/<bs>_pass1 and raw/<bs>_pass2 (stage-3 job folder or RUN_FORMAT run). For each station it
writes the passes in several forms into a scratch folder, measures their size on disk and compares the channel
synthesised from each form with the one from the stored pass:
    stored     the file as the run wrote it (padded float arrays, compressed npz)
    pack       pack format 1, every path kept
    pack_e4    ... without the weakest paths beyond 99.99 % of each link's diffuse power
    pack_e3    ... beyond 99.9 %
    pack_e2    ... beyond 99 %
Channel: the 4 x 8 panel at 106 PRB centres, at t = 0 and after 0.25 m (the user walking at 1.5 m/s along +x).
Errors: NMSE of the diffuse channel, and of the total channel (first pass + diffuse), per link; eType II loss and
participation ratio of the total channel at the 14 RBG centres (t = 0), paired against the stored form.
Writes pack_study.json and pack_study.md to <out_dir>.
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
from rtlib.devices import ISO_V, PANEL_4x8_V  # noqa: E402
from rtlib.metrics import panel_metrics  # noqa: E402
from rtlib.mobility import select_rx  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

PRB = np.array([(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)])
RBG = np.array([np.mean(PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])
TIMES = [0.0, 0.25 / 1.5]
FORMS = {"pack": None, "pack_e4": 0.9999, "pack_e3": 0.999, "pack_e2": 0.99}


def links_of(run: Path):
    """Per station: user orientations in traced order (links.json, else the probe file of the job)."""
    if (run / "links.json").exists():
        L = json.loads((run / "links.json").read_text())
        st = {s["name"]: s for s in json.loads((run / "stations.json").read_text())}
        by = {}
        for l in L:
            by.setdefault(l["bs"], []).append(l)
        return {b: (np.array([l["ue_orientation"] for l in v]), np.array(st[b]["orientation"])) for b, v in by.items()}
    job = json.loads((run / "meta.json").read_text())["job"]
    P = json.loads((ROOT / job["probes"]).read_text())
    out = {}
    for b in P["base_stations"]:
        pr = [p for p in P["probes"] if p["bs"] == b["name"]]
        out[b["name"]] = (np.array([np.random.default_rng(1000 + p.get("ue_seed", p["id"])).uniform(-np.pi / 2, np.pi / 2, 3)
                                    for p in pr]), np.array(b["orientation"]))
    return out


def channel(raw: RawPaths, k0: int, k1: int, ue, bs_ort, freqs, times):
    r = select_rx(raw, list(range(k0, k1)))
    r = r.masked(r.valid)
    v = np.tile([1.5, 0.0, 0.0], (k1 - k0, 1))
    return synthesize(r, PANEL_4x8_V, bs_ort, ISO_V, freqs, times, ue_orientations=ue[k0:k1], velocities=v).cpu().numpy()


def nmse_db(x, ref, denom):
    return 10 * np.log10(np.maximum((np.abs(x - ref) ** 2).reshape(len(x), -1).sum(1), 1e-300) /
                         np.maximum((np.abs(denom) ** 2).reshape(len(x), -1).sum(1), 1e-300))


def main():
    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="pack_study_"))
    ue_bs = links_of(run)
    size = {k: 0 for k in ["pass1_stored", "pass1_pack", "pass2_stored"] + [f"pass2_{f}" for f in FORMS]}
    paths = {"pass1": 0, "pass2": 0, **{f"pass2_{f}": 0 for f in FORMS}}
    err = {f: {"d0": [], "d1": [], "t0": [], "t1": [], "et2": [], "pr": []} for f in FORMS}
    n_links = 0
    for b, (ue, o) in ue_bs.items():
        f1, f2 = run / "raw" / f"{b}_pass1", run / "raw" / f"{b}_pass2"
        if not f2.with_suffix(".npz").exists():
            continue
        r1, r2 = RawPaths.load(f1), RawPaths.load(f2)
        n = r2.num_rx; n_links += n
        size["pass1_stored"] += f1.with_suffix(".npz").stat().st_size
        size["pass2_stored"] += f2.with_suffix(".npz").stat().st_size
        r1.save(tmp / f"{b}_p1", pack="compact", keep_prims=True)
        size["pass1_pack"] += (tmp / f"{b}_p1.npz").stat().st_size
        paths["pass1"] += int(r1.valid.sum()); paths["pass2"] += int(r2.valid.sum())
        forms = {}
        for fname, e in FORMS.items():
            r2.save(tmp / f"{b}_{fname}", pack="compact", energy=e, vertex_top=2000)
            size[f"pass2_{fname}"] += (tmp / f"{b}_{fname}.npz").stat().st_size
            forms[fname] = RawPaths.load(tmp / f"{b}_{fname}")
            paths[f"pass2_{fname}"] += int(forms[fname].valid.sum())
        for k0 in range(0, n, 5):
            k1 = min(n, k0 + 5)
            H1 = channel(r1, k0, k1, ue, o, PRB, TIMES)
            Hd = channel(r2, k0, k1, ue, o, PRB, TIMES)
            H1g = channel(r1, k0, k1, ue, o, RBG, [0.0])[:, 0]
            Hdg = channel(r2, k0, k1, ue, o, RBG, [0.0])[:, 0]
            pm_ref = panel_metrics(H1g + Hdg)
            for fname, rf in forms.items():
                Hf = channel(rf, k0, k1, ue, o, PRB, TIMES)
                Hfg = channel(rf, k0, k1, ue, o, RBG, [0.0])[:, 0]
                for t in (0, 1):
                    err[fname][f"d{t}"] += nmse_db(Hf[:, t], Hd[:, t], Hd[:, t]).tolist()
                    err[fname][f"t{t}"] += nmse_db(Hf[:, t], Hd[:, t], H1[:, t] + Hd[:, t]).tolist()
                pm = panel_metrics(H1g + Hfg)
                err[fname]["et2"] += (pm["et2_loss_db"] - pm_ref["et2_loss_db"]).tolist()
                err[fname]["pr"] += (pm["spatial_pr"] - pm_ref["spatial_pr"]).tolist()
        print(b, "done", flush=True)
    per_link = {k: v / n_links / 1e6 for k, v in size.items()}
    q = lambda x, p: float(np.percentile(np.asarray(x), p))
    res = {"run": str(run), "links": n_links, "paths_per_link": {k: v / n_links for k, v in paths.items()},
           "mb_per_link": per_link,
           "ratio_to_pass1_stored": {k: v / per_link["pass1_stored"] for k, v in per_link.items() if k.startswith("pass2")},
           "ratio_to_pass1_pack": {k: v / per_link["pass1_pack"] for k, v in per_link.items() if k.startswith("pass2")},
           "errors": {f: {k: {"median": q(v, 50), "p95": q(v, 95), "max": float(np.max(v))} for k, v in e.items()}
                      for f, e in err.items()}}
    (out / "pack_study.json").write_text(json.dumps(res, indent=1))
    L = [f"# Diffuse-pass storage: {run.name} ({n_links} links)", "",
         "| Form | Paths per link | MB per link | × first pass (stored / packed) | Diffuse NMSE median / max, t = 0 (dB) | Diffuse NMSE max after 0.25 m (dB) | Total-channel NMSE median / max (dB) | eType II loss abs change max (dB) | Participation ratio abs change max |",
         "|---|---|---|---|---|---|---|---|---|",
         f"| first pass, stored | {paths['pass1'] / n_links:.0f} | {per_link['pass1_stored']:.3f} | 1 | – | – | – | – | – |",
         f"| first pass, packed (lossless in practice) | {paths['pass1'] / n_links:.0f} | {per_link['pass1_pack']:.3f} | – | – | – | – | – | – |",
         f"| diffuse, stored | {paths['pass2'] / n_links:.0f} | {per_link['pass2_stored']:.3f} | {res['ratio_to_pass1_stored']['pass2_stored']:.1f} / {res['ratio_to_pass1_pack']['pass2_stored']:.1f} | 0 | 0 | 0 | 0 | 0 |"]
    for f in FORMS:
        e = res["errors"][f]
        L.append(f"| diffuse, {f} | {paths['pass2_' + f] / n_links:.0f} | {per_link['pass2_' + f]:.3f} | "
                 f"{res['ratio_to_pass1_stored']['pass2_' + f]:.1f} / {res['ratio_to_pass1_pack']['pass2_' + f]:.1f} | "
                 f"{e['d0']['median']:.1f} / {e['d0']['max']:.1f} | {e['d1']['max']:.1f} | {e['t0']['median']:.1f} / {e['t0']['max']:.1f} | "
                 f"{max(abs(e['et2']['max']), abs(np.percentile(err[f]['et2'], 0))):.3f} | "
                 f"{max(abs(e['pr']['max']), abs(np.percentile(err[f]['pr'], 0))):.4f} |")
    (out / "pack_study.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
