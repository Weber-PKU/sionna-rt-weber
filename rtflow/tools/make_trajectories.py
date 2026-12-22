"""Validation trajectories for the stage-5 time evolution: straight 3 m walks along sidewalk centrelines.

Three kinds, two of each, picked with a fixed seed from the stage-4 link set (tools/make_links.py):
    open     line of sight to the station, 30-100 m, within 45 degrees of its boresight
    corner   the line of sight to the station changes between two neighbouring user points (2 m apart)
    shadow   no line of sight, 40-120 m, within 60 degrees of the boresight
Each walk is 3.0 m long, centred on the chosen point (corner: between the two points), sampled every 1.5 cm, i.e.
every 10 ms at 1.5 m/s (the reference of the plan). Positions keep 0.5 m from any surface at the UE height
(16 horizontal ray tests). Output in the probe format of tools/stage3_run.py, one probe per position:
    id, traj (index), kind, step (index along the walk), bs, position, road, los (geometric), d2d_m,
    ue_seed = traj (one UE orientation per walk), direction (unit vector of the walk)
Usage (from the site folder, GPU): python -s $RTFLOW/tools/make_trajectories.py <links.json> <out.json>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib import jobspec  # noqa: E402
from rtlib.paths import site_root, site_scene  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
import mitsuba as mi  # noqa: E402
from rtlib.scene import load_campus  # noqa: E402

LENGTH, STEP, CLEAR = 3.0, 0.015, 0.5
SC = site_scene()                  # the site's current scene (.rtsite)


def los_test(scene, src, pts):
    d = pts - src
    dist = np.linalg.norm(d, axis=1)
    S = np.broadcast_to(src, pts.shape)
    rays = mi.Ray3f(mi.Point3f(*np.ascontiguousarray(S.T)), mi.Vector3f(*np.ascontiguousarray((d / dist[:, None]).T)))
    rays.maxt = mi.Float(dist - 1e-3)
    return ~np.array(scene.mi_scene.ray_test(rays))


def clear(scene, pts):
    ang = np.arange(16) * 2 * math.pi / 16
    ok = np.ones(len(pts), bool)
    for a in ang:
        dvec = np.array([math.cos(a), math.sin(a), 0.0])
        rays = mi.Ray3f(mi.Point3f(*np.ascontiguousarray(pts.T)), mi.Vector3f(*np.broadcast_to(dvec, pts.shape).T.copy()))
        rays.maxt = mi.Float(np.full(len(pts), CLEAR))
        ok &= ~np.array(scene.mi_scene.ray_test(rays))
    return ok


def main():
    L = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    scene, _ = load_campus(SC["version"], SC["detail"], SC["clutter"], jobspec.LIBRARY, scattering=False, rt_dir=SC["rt_dir"])
    bss = {b["name"]: b for b in L["base_stations"]}
    nb = len(bss)
    names = [b["name"] for b in L["base_stations"]]
    pr = L["probes"]
    npt = L["user_points"]
    pos = np.array([pr[q * nb]["position"] for q in range(npt)])
    road = [pr[q * nb]["road"] for q in range(npt)]
    los = np.array([[pr[q * nb + k]["los"] for k in range(nb)] for q in range(npt)])
    d2d = np.array([[pr[q * nb + k]["d2d_m"] for k in range(nb)] for q in range(npt)])
    az = np.zeros_like(d2d)
    for k, n in enumerate(names):
        b = bss[n]
        v = pos[:, :2] - np.array(b["position"][:2])
        a = np.degrees(np.arctan2(v[:, 1], v[:, 0]) - b["orientation"][0])
        az[:, k] = np.abs((a + 180) % 360 - 180)
    # neighbours along a sidewalk: same road, 2 m apart
    from scipy.spatial import cKDTree
    tree = cKDTree(pos[:, :2])
    pairs = [(i, j) for i, j in tree.query_pairs(2.05) if road[i] == road[j] and abs(np.linalg.norm(pos[i] - pos[j]) - 2.0) < 0.05]
    rng = np.random.default_rng(0)
    cand = {"open": [], "corner": [], "shadow": []}
    for i, j in pairs:
        for k in range(nb):
            if los[i, k] != los[j, k] and 20 <= d2d[i, k] <= 120 and az[i, k] <= 60:
                cand["corner"].append((i, j, k))
            elif los[i, k] and los[j, k] and 30 <= d2d[i, k] <= 100 and az[i, k] <= 45:
                cand["open"].append((i, j, k))
            elif not los[i, k] and not los[j, k] and 40 <= d2d[i, k] <= 120 and az[i, k] <= 60:
                cand["shadow"].append((i, j, k))
    walks = []
    for kind in ("open", "corner", "shadow"):
        order = rng.permutation(len(cand[kind]))
        used_roads = set()
        for o in order:
            i, j, k = cand[kind][o]
            if (road[i], names[k]) in used_roads:
                continue
            u = (pos[j] - pos[i]) / np.linalg.norm(pos[j] - pos[i])
            c = (pos[i] + pos[j]) / 2 if kind == "corner" else pos[i]
            s = np.arange(-LENGTH / 2, LENGTH / 2 + 1e-9, STEP)
            P = c[None] + s[:, None] * u[None]
            if not clear(scene, P).all():
                continue
            walks.append((kind, k, P, u, road[i])); used_roads.add((road[i], names[k]))
            if sum(w[0] == kind for w in walks) == 2:
                break
    probes = []
    for t, (kind, k, P, u, rd) in enumerate(walks):
        b = bss[names[k]]
        lo = los_test(scene, np.array(b["position"]), P)
        for s_, p in enumerate(P):
            probes.append({"id": len(probes), "traj": t, "kind": kind, "step": s_, "bs": names[k],
                           "position": [round(float(x), 4) for x in p], "road": rd, "los": bool(lo[s_]),
                           "d2d_m": round(float(np.linalg.norm(p[:2] - np.array(b["position"][:2]))), 2),
                           "ue_seed": 5000 + t, "direction": [round(float(x), 6) for x in u]})
    res = {"length_m": LENGTH, "step_m": STEP, "clearance_m": CLEAR, "seed": 0, "base_stations": L["base_stations"],
           "walks": [{"traj": t, "kind": kind, "bs": names[k], "road": rd, "start": P[0].round(3).tolist(),
                      "direction": u.round(6).tolist(), "los_steps": int(sum(p["los"] for p in probes if p["traj"] == t)),
                      "steps": len(P)} for t, (kind, k, P, u, rd) in enumerate(walks)],
           "probes": probes}
    out.write_text(json.dumps(res, indent=0))
    print(json.dumps(res["walks"], indent=1))


if __name__ == "__main__":
    main()
