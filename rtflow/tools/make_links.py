"""Build the stage-4 link set: every user point of a layout with every base station.

Stage 4 compares the scene with 38.901 UMi through what the scheduler sees, which needs the channel of each user
from every base station (association by received power, SINR with explicit neighbours). The output has the probe
format of tools/stage3_run.py, one entry per (point, base station), so stage-3 jobs run it unchanged:
    id        = point * n_bs + bs index
    point     index of the user point (same for its n_bs links)
    ue_seed   = point: the UE orientation is drawn from it, so one user keeps one orientation towards every station
    los       geometric line of sight to that station (ray test on the site's current scene)
Usage (from the site folder, GPU): python -s $RTFLOW/tools/make_links.py <layout_version> <out.json> [classes=sidewalk]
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
from rtlib.layout import base_stations, check_roads, load_layout, user_points  # noqa: E402
from rtlib import jobspec  # noqa: E402
from rtlib.scene import load_campus  # noqa: E402

lv, out = int(sys.argv[1]), Path(sys.argv[2])
classes = tuple(sys.argv[3].split(",")) if len(sys.argv) > 3 else ("sidewalk",)
L = load_layout(version=lv); check_roads(L)
SC = site_scene()                  # the site's current scene (.rtsite)
site = site_footprints(SC["version"])
pts, cls, road = user_points(L, site, classes)
bss = base_stations(L)
scene, _ = load_campus(SC["version"], SC["detail"], SC["clutter"], jobspec.LIBRARY, scattering=False, rt_dir=SC["rt_dir"])

links = []
los_share = {}
for k, b in enumerate(bss):
    P = np.broadcast_to(b["position"], pts.shape)
    d = pts - P
    dist = np.linalg.norm(d, axis=1)
    rays = mi.Ray3f(mi.Point3f(*np.ascontiguousarray(P.T)), mi.Vector3f(*np.ascontiguousarray((d / dist[:, None]).T)))
    rays.maxt = mi.Float(dist - 1e-3)
    los = ~np.array(scene.mi_scene.ray_test(rays))
    los_share[b["name"]] = float(los.mean())
    for q in range(len(pts)):
        links.append({"id": q * len(bss) + k, "point": q, "ue_seed": q, "bs": b["name"],
                      "position": [round(float(v), 3) for v in pts[q]], "class": cls[q], "road": road[q],
                      "los": bool(los[q]), "d2d_m": round(float(np.linalg.norm(d[q, :2])), 2),
                      "d3d_m": round(float(dist[q]), 2)})
links.sort(key=lambda x: x["id"])
res = {"layout_version": lv, "scene": SC, "classes": list(classes), "user_points": int(len(pts)),
       "links": len(links), "los_share_per_bs": los_share,
       "base_stations": [{"name": b["name"], "position": b["position"].tolist(), "orientation": b["orientation"].tolist(),
                          "downtilt_deg": b["downtilt_deg"]} for b in bss],
       "probes": links}
out.write_text(json.dumps(res, indent=0))
print(json.dumps({k: res[k] for k in ("user_points", "links", "los_share_per_bs")}, indent=1))
