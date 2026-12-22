"""Plan view of a base-station layout (channels/<site>/layout_v<k>.yaml) over the scene footprints, with
clearance checks. Usage: python -s $RTFLOW/tools/plot_layout.py <scene_version> <layout_version> <out.png>"""
import json
import math
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_footprints, site_id, site_root, site_scene  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
from rtlib.layout import base_stations, check_roads, load_layout, user_points, walkway_points  # noqa: E402
from rtlib.scene import read_ply  # noqa: E402

ver, lv, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
site = site_footprints(ver)
L = load_layout(version=lv)
bs = base_stations(L)
if "user_area" in L:
    check_roads(L)
    pts, names, _ = user_points(L, site, ("sidewalk",))
    road_pts, _, _ = user_points(L, site, ("road",))
else:
    pts, names = walkway_points(L); road_pts = None
rects = [w for _, _, ws in site["wings"] for w in ws]

def dist_to_rect(p, w):
    x0, x1, y0, y1 = w[:4]
    dx = max(x0 - p[0], 0, p[0] - x1); dy = max(y0 - p[1], 0, p[1] - y1)
    return math.hypot(dx, dy)

trees = None
tw = ROOT / "modeling" / site_id() / ver / site_scene()["rt_dir"] / "simple/tree_wood.ply"
if tw.exists():
    V, _ = read_ply(tw); trees = V[V[:, 2] < 0.05][:, :2]
report = {"base_stations": [], "user_points": int(len(pts)),
          "road_points": None if road_pts is None else int(len(road_pts))}
for b in bs:
    p = b["position"]
    db = min((dist_to_rect(p, w) for w in rects), default=math.inf)
    dt = float(np.min(np.linalg.norm(trees - p[:2], axis=1))) if trees is not None else None
    report["base_stations"].append({"name": b["name"], "position": p.tolist(), "azimuth_deg": b["azimuth_deg"],
                                    "downtilt_deg": round(b["downtilt_deg"], 2), "to_building_m": round(db, 2) if math.isfinite(db) else None,
                                    "to_trunk_m": None if dt is None else round(dt, 2)})
P = np.array([b["position"][:2] for b in bs])
report["inter_site_m"] = {f"{bs[i]['name']}-{bs[j]['name']}": round(float(np.linalg.norm(P[i] - P[j])), 1)
                          for i in range(len(bs)) for j in range(i + 1, len(bs))}
print(json.dumps(report, indent=1))
out.with_suffix(".json").write_text(json.dumps(report, indent=1))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge
fig, ax = plt.subplots(figsize=(8.5, 12), dpi=110)
for w in rects:
    ax.add_patch(Rectangle((w[0], w[2]), w[1] - w[0], w[3] - w[2], fc=plt.cm.Greys(0.35 + 0.5 * min(w[4], 26) / 26),
                           ec="k", lw=.3, zorder=2))
ax.scatter(pts[:, 0], pts[:, 1], s=3, c="#8c6d31", zorder=3, label="user points, sidewalks (2 m)")
if road_pts is not None:
    ax.scatter(road_pts[:, 0], road_pts[:, 1], s=2, c="#999999", zorder=3, label="road lanes (cyclists)")
cols = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
for b, c in zip(bs, cols * len(bs)):
    p = b["position"]
    ax.add_patch(Wedge(p[:2], 70, b["azimuth_deg"] - 60, b["azimuth_deg"] + 60, color=c, alpha=.15, zorder=1))
    ax.plot(*p[:2], "^", ms=13, color=c, mec="k", zorder=5)
    ax.annotate(f"{b['name']}  {b['downtilt_deg']:.1f} deg", p[:2], xytext=(6, 6), textcoords="offset points",
                color=c, weight="bold")
    ax.add_patch(plt.Circle(p[:2], L["min_ue_distance_2d_m"], fill=False, ls=":", color=c, zorder=4))
xy = np.vstack([pts[:, :2], P] + [np.reshape(w[:4], (2, 2)).T for w in rects])
ax.set_xlim(xy[:, 0].min() - 8, xy[:, 0].max() + 8); ax.set_ylim(xy[:, 1].min() - 8, xy[:, 1].max() + 8); ax.set_aspect("equal"); ax.grid(alpha=.2)
ax.set_xlabel("x (m, about east)"); ax.set_ylabel("y (m, about north)")
ax.set_title(f"{site_id()} layout v{lv} on scene {ver}: {L['height_m']:g} m poles, sector +-60 deg, dotted: {L['min_ue_distance_2d_m']:g} m exclusion")
ax.legend(loc="lower left", fontsize=8)
fig.tight_layout(); fig.savefig(out)
