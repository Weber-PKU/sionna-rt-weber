"""Build the stage-3 probe set: user points of a layout, associated with their strongest base station.

Association: radio map of every base station (one 38.901 element at its real orientation), 1 m cells at 1.5 m,
refraction off, diffraction on, depth 3, no diffuse scattering. Line of sight: geometric ray test.
Selection: per base station, `per_bs` probes drawn with a fixed seed, spread over the roads in proportion to
their served points (at least `min_per_road` where available). The line-of-sight mix is left as it is.

Usage (from the site folder, GPU): python -s $RTFLOW/tools/make_probes.py <layout_version> <out.json> [per_bs=60]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_footprints, site_root, site_scene  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
import mitsuba as mi  # noqa: E402
import sionna.rt as rt  # noqa: E402
from rtlib.layout import base_stations, check_roads, load_layout, user_points  # noqa: E402
from rtlib import jobspec  # noqa: E402
from rtlib.scene import load_campus  # noqa: E402

lv, out = int(sys.argv[1]), Path(sys.argv[2])
per_bs = int(sys.argv[3]) if len(sys.argv) > 3 else 60
min_per_road, seed = 4, 0
L = load_layout(version=lv); check_roads(L)
SC = site_scene()                  # the site's current scene (.rtsite)
site = site_footprints(SC["version"])
pts, cls, road = user_points(L, site, ("sidewalk",))
bss = base_stations(L)

scene, _ = load_campus(SC["version"], SC["detail"], SC["clutter"], jobspec.LIBRARY, scattering=False, rt_dir=SC["rt_dir"])
scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="tr38901", polarization="V")
scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
for b in bss:
    scene.add(rt.Transmitter(name=b["name"], position=b["position"].tolist(), orientation=b["orientation"].tolist()))
lo, hi = pts[:, :2].min(0) - 2, pts[:, :2].max(0) + 2
center = (lo + hi) / 2; size = hi - lo
rm = rt.RadioMapSolver()(scene=scene, center=[float(center[0]), float(center[1]), 1.5], orientation=[0.0, 0.0, 0.0],
                         size=[float(size[0]), float(size[1])], cell_size=[1.0, 1.0], samples_per_tx=50_000_000,
                         max_depth=3, los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
                         diffraction=True)
pg = 10 * np.log10(np.maximum(np.array(rm.path_gain.numpy()), 1e-30))            # [tx, ny, nx]
j = np.clip(((pts[:, 0] - (center[0] - size[0] / 2)) / 1.0).astype(int), 0, pg.shape[2] - 1)
i = np.clip(((pts[:, 1] - (center[1] - size[1] / 2)) / 1.0).astype(int), 0, pg.shape[1] - 1)
G = pg[:, i, j].T                                                                    # [n, tx]
best = G.argmax(1)
reached = G.max(1) > -200

# geometric line of sight from each point to its serving base station
P = np.array([b["position"] for b in bss])[best]
d = pts - P
dist = np.linalg.norm(d, axis=1)
rays = mi.Ray3f(mi.Point3f(P[:, 0], P[:, 1], P[:, 2]), mi.Vector3f(*(d / dist[:, None]).T))
rays.maxt = mi.Float(dist - 1e-3)
los = ~np.array(scene.mi_scene.ray_test(rays))

rng = np.random.default_rng(seed)
probes, stats = [], {}
for k, b in enumerate(bss):
    idx = np.nonzero(reached & (best == k))[0]
    roads = sorted(set(road[q] for q in idx))
    counts = {r: sum(1 for q in idx if road[q] == r) for r in roads}
    quota = {r: max(min(min_per_road, counts[r]), int(round(per_bs * counts[r] / max(len(idx), 1)))) for r in roads}
    while sum(quota.values()) > min(per_bs, len(idx)):                     # trim the largest roads first
        r = max(quota, key=lambda x: quota[x] - min_per_road); quota[r] -= 1
    chosen = []
    for r in roads:
        cand = [q for q in idx if road[q] == r]
        chosen += list(rng.choice(cand, size=min(quota[r], len(cand)), replace=False))
    for q in sorted(chosen):
        probes.append({"id": len(probes), "bs": b["name"], "position": [round(float(v), 3) for v in pts[q]],
                       "road": road[q], "los": bool(los[q]), "d2d_m": round(float(np.linalg.norm(d[q, :2])), 2),
                       "path_gain_map_db": round(float(G[q, k]), 2)})
    stats[b["name"]] = {"served_points": int(len(idx)), "probes": len(chosen),
                        "los_share_served": float(los[idx].mean()) if len(idx) else None,
                        "los_share_probes": float(np.mean([los[q] for q in chosen])) if chosen else None,
                        "per_road": {r: quota[r] for r in roads}}
res = {"layout_version": lv, "scene": SC, "user_points": int(len(pts)),
       "unreached_points": int((~reached).sum()), "seed": seed, "per_bs": per_bs, "stats": stats,
       "base_stations": [{"name": b["name"], "position": b["position"].tolist(), "orientation": b["orientation"].tolist(),
                          "downtilt_deg": b["downtilt_deg"]} for b in bss],
       "probes": probes}
out.write_text(json.dumps(res, indent=1))
print(json.dumps({k: res[k] for k in ("user_points", "unreached_points", "stats")}, indent=1))
