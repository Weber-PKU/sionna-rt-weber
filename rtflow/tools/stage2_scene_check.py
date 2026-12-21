"""Stage 2 check: scene v04 (full and simplified radio meshes) against v03, all bound to material library v1.

1. Radio map of the four draft base stations (one 38.901 element each, +15 dB array gain), refraction off,
   diffraction on, depth 3, no diffuse scattering: walkway points without any path, and the walkway SNR
   with the pre-training noise model (30 dBm, -174 dBm/Hz + 7 dB NF + 20 dB IoT).
2. Path discovery on eight receivers of base station B2 (first pass, depth 3, one receiver per call):
   valid paths and channel change against the largest ray count.

Usage (from the site folder, GPU): python -s $RTFLOW/tools/stage2_scene_check.py <out_dir>
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
import sionna.rt as rt  # noqa: E402
from rtlib.devices import ISO_V, PANEL_4x8_V, look_at_orientation, random_ue_orientations  # noqa: E402
from rtlib.scene import load_campus  # noqa: E402
from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
ALL = {"v03": dict(version="v03"), "v04_full": dict(version="v04", detail="full"),
       "v04_simple": dict(version="v04", detail="simple")}
SCENES = [(n, ALL[n]) for n in (sys.argv[2].split(",") if len(sys.argv) > 2 else ALL)]
BS = [("B1", (9, 185, 10), (0, 110, 1.5)), ("B2", (-9, -9, 10), (40, 40, 1.5)),
      ("B3", (9, -165, 10), (0, -90, 1.5)), ("B4", (160, -8, 10), (90, 0, 1.5))]
ns = {"np": np}
exec((ROOT / "results/campus_pku/v03/sim_check/prelim_261219/walk_all.py").read_text(), ns)
PTS = ns["pts"]
NOISE = -174 + 7 + 20 + 10 * math.log10(106 * 12 * 15e3)
CX, CY, SX, SY = 17.0, 10.0, 280.0, 410.0
RX = np.array([[8.5, 30, 1.5], [8.5, 60, 1.5], [30, 7.5, 1.5], [60, -7.5, 1.5], [-8.5, 40, 1.5], [0, -45, 1.5],
               [-38, 22, 1.5], [-20, 30, 1.5]])
_prb = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_prb[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])
ORT = random_ue_orientations(len(RX), np.random.default_rng(0))
res = {}

for name, kw in SCENES:
    scene, bound = load_campus(**kw)
    r = {"bound": sorted(set(bound.values()))}
    # 1. radio map
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="tr38901", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for n, p, la in BS:
        scene.add(rt.Transmitter(name=n, position=list(map(float, p)), look_at=list(map(float, la))))
    t0 = time.time()
    rm = rt.RadioMapSolver()(scene=scene, center=[CX, CY, 1.5], orientation=[0.0, 0.0, 0.0], size=[SX, SY],
                             cell_size=[2.0, 2.0], samples_per_tx=20_000_000, max_depth=3, los=True,
                             specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True)
    pg = 10 * np.log10(np.maximum(np.array(rm.path_gain.numpy()), 1e-30))
    np.save(OUT / f"pg_{name}.npy", pg)
    j = np.clip(((PTS[:, 0] - (CX - SX / 2)) / 2).astype(int), 0, pg.shape[2] - 1)
    i = np.clip(((PTS[:, 1] - (CY - SY / 2)) / 2).astype(int), 0, pg.shape[1] - 1)
    best = pg[:, i, j].max(0)
    ok = best > -200
    snr = 30 + best + 15 - NOISE
    r["radio_map"] = {"seconds": time.time() - t0, "walkway_points": int(len(PTS)), "no_path": int((~ok).sum()),
                      "snr_pct_5_25_50_75_95": np.percentile(snr[ok], [5, 25, 50, 75, 95]).round(1).tolist(),
                      "share_above_30db": float((snr[ok] > 30).mean())}
    for n, _, _ in BS:
        scene.remove(n)
    print(name, json.dumps(r["radio_map"]), flush=True)
    # 2. path discovery
    o = look_at_orientation((-9, -9, 10), (40, 40, 1.5))
    conv = {}
    for smp in (16_000_000, 64_000_000, 128_000_000):
        cfg = TraceConfig(max_depth=3, samples_per_src=smp, max_num_paths_per_src=1_000_000, los=True,
                          specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True,
                          seed=7)
        t0 = time.time()
        raw = GuardedTracer(scene, cfg, GuardConfig(batch=1)).trace((-9, -9, 10), np.zeros(3), RX)
        r.setdefault("guard", {})[str(smp)] = raw.meta["batches"]
        H = synthesize(raw, PANEL_4x8_V, o, ISO_V, FREQS, [0.0], ue_orientations=ORT).cpu().numpy()[:, 0]
        conv[smp] = (H, raw.valid.sum(1).tolist(), time.time() - t0)
    ref = conv[128_000_000][0]
    r["convergence"] = {}
    for smp, (H, npaths, sec) in conv.items():
        c = [float(abs(np.vdot(ref[k].ravel(), H[k].ravel())) / (np.linalg.norm(ref[k]) * np.linalg.norm(H[k])))
             for k in range(len(RX))]
        dp = (10 * np.log10((np.abs(H) ** 2).sum((1, 2)) / (np.abs(ref) ** 2).sum((1, 2)))).tolist()
        r["convergence"][str(smp)] = {"paths": npaths, "seconds": sec, "corr_vs_1.28e8": c, "dP_db_vs_1.28e8": dp}
        print(f"  {name} {smp:.1e}: {sec:.1f}s paths {npaths} min corr {min(c):.4f} max |dP| {max(map(abs, dp)):.3f}",
              flush=True)
    res[name] = r

(OUT / f"stage2_scene_check_{'_'.join(res)}.json").write_text(json.dumps(res, indent=1))
