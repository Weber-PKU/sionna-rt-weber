"""Test fixture for the third (transmission) pass: v04 with one glass bus shelter, and probes around it.

campus_pku v04 has no thin transmitting object outdoors (its glass belongs to hollow building shells), so the third
pass is validated on a copy of the scene with a bus shelter of 10 mm toughened glass (library entry glass_shelter):
a back panel 4 m wide and 2.4 m high, two side panels 1.5 m deep, and a roof, each a single sheet. The shelter
stands on the line of sight of one stage-3 probe, 2 m in front of it, with its back panel facing the base station,
so that the probe's direct path crosses the back panel. Probes: a 3 x 3 grid around that probe (1 m apart, the
nearest row inside the shelter), two points beside the shelter (5 m off the line) as controls, all 1.5 m above the
ground. The shelter is placed where no other surface lies within 3 m of it (horizontal rays at three heights).

Writes modeling/campus_pku/v04/rt_shelter/simple/ (the simplified export plus glass_shelter.ply, both XML files)
and channels/campus_pku/probes_shelter_v1.json (one base station; probe ids from 100000).
Usage (from the site folder): python -s $RTFLOW/tools/make_fixture_shelter.py
"""
from __future__ import annotations

import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results

SRC = ROOT / "modeling/campus_pku/v04/rt/simple"
DST = ROOT / "modeling/campus_pku/v04/rt_shelter/simple"
PROBES = ROOT / "channels/campus_pku/probes_v1.json"
OUT_PROBES = ROOT / "channels/campus_pku/probes_shelter_v1.json"
WIDTH, DEPTH, HEIGHT, GAP, FRONT = 4.0, 1.5, 2.4, 0.1, 2.0     # back panel width, side depth, panel height, ground gap,
                                                               # distance of the back panel in front of the probe


def frame(bs, p):
    u = np.array(p[:2]) - np.array(bs[:2]); u /= np.linalg.norm(u)       # horizontal direction base station -> probe
    w = np.array([-u[1], u[0]])
    return u, w


def panels(p, u, w):
    """Four quads (4 x 3 vertices): back, two sides, roof. The back panel lies FRONT m before the probe."""
    c = np.array(p[:2]) - FRONT * u                                    # centre of the back panel's foot line
    z0, z1 = GAP, GAP + HEIGHT
    P = lambda a, b, z: [*(c + a * u + b * w), z]                       # a along u (towards the probe), b along w
    hw = WIDTH / 2
    back = [P(0, -hw, z0), P(0, hw, z0), P(0, hw, z1), P(0, -hw, z1)]
    left = [P(0, -hw, z0), P(DEPTH, -hw, z0), P(DEPTH, -hw, z1), P(0, -hw, z1)]
    right = [P(0, hw, z0), P(DEPTH, hw, z0), P(DEPTH, hw, z1), P(0, hw, z1)]
    roof = [P(0, -hw, z1 + 0.1), P(DEPTH, -hw, z1 + 0.1), P(DEPTH, hw, z1 + 0.1), P(0, hw, z1 + 0.1)]
    return [back, left, right, roof], c


def clearance(scene, c, u, w):
    """Smallest distance to another surface along horizontal rays from the shelter's middle at three heights."""
    import mitsuba as mi
    mid = c + (DEPTH / 2) * u
    best = math.inf
    for z in (0.5, 1.5, 2.3):
        for a in np.radians(np.arange(0, 360, 10)):
            d = np.array([math.cos(a), math.sin(a), 0.0])
            si = scene.mi_scene.ray_intersect(mi.Ray3f(mi.Point3f(float(mid[0]), float(mid[1]), z), mi.Vector3f(float(d[0]), float(d[1]), 0.0)))
            t = float(np.array(si.t)[0])
            best = min(best, t)
    return best


def main():
    from rtlib.scene import load_campus
    probes = json.loads(PROBES.read_text())
    bss = {b["name"]: b for b in probes["base_stations"]}
    scene, _ = load_campus("v04", "simple", True)
    cand = sorted((p for p in probes["probes"] if p["los"] and 25 <= p["d2d_m"] <= 60), key=lambda p: p["d2d_m"])
    chosen = None
    for p in cand:
        b = bss[p["bs"]]
        u, w = frame(b["position"], p["position"])
        quads, c = panels(p["position"], u, w)
        cl = clearance(scene, c, u, w)
        # the probe's line of sight must cross the back panel below its top
        frac = FRONT / np.linalg.norm(np.array(p["position"][:2]) - np.array(b["position"][:2]))
        z_cross = p["position"][2] + frac * (b["position"][2] - p["position"][2])
        if cl > WIDTH / 2 + 3.0 and GAP < z_cross < GAP + HEIGHT:
            chosen = (p, b, u, w, quads, c, cl, z_cross)
            break
    assert chosen is not None, "no probe with a clear 3 m margin around the shelter"
    p, b, u, w, quads, c, cl, z_cross = chosen
    # the scene copy with the shelter
    if DST.exists():
        shutil.rmtree(DST)
    shutil.copytree(SRC, DST)
    V = [v for q in quads for v in q]
    Fc = [(4 * k, 4 * k + 1, 4 * k + 2) for k in range(4)] + [(4 * k, 4 * k + 2, 4 * k + 3) for k in range(4)]
    hdr = (f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
           f"element face {len(Fc)}\nproperty list uchar int vertex_indices\nend_header\n")
    (DST / "glass_shelter.ply").write_text(hdr + "".join(f"{x:.4f} {y:.4f} {z:.4f}\n" for x, y, z in V)
                                           + "".join(f"3 {a} {b_} {c_}\n" for a, b_, c_ in Fc))
    add = ('<bsdf type="itu-radio-material" id="mat-placeholder-glass_shelter"><string name="type" value="glass"/>'
           '<float name="thickness" value="0.01"/></bsdf>\n<shape type="ply" id="mesh-campus-glass_shelter"><string '
           'name="filename" value="glass_shelter.ply"/><boolean name="face_normals" value="true"/><ref '
           'id="mat-placeholder-glass_shelter" name="bsdf"/></shape>\n</scene>')
    for xml in DST.glob("*.xml"):
        t = xml.read_text()
        assert t.rstrip().endswith("</scene>")
        xml.write_text(t.rstrip()[: -len("</scene>")] + add + "\n")
    # probes
    pts, pid = [], 100000
    base = np.array(p["position"][:2])
    for a in (-1.0, 0.0, 1.5):                   # -1 m: inside the shelter (under the roof), 0: the probe, +1.5 m behind
        for bb in (-1.0, 0.0, 1.0):
            xy = base + a * u + bb * w
            pts.append({"id": pid, "bs": b["name"], "position": [float(xy[0]), float(xy[1]), p["position"][2]],
                        "road": p["road"], "los": False, "d2d_m": float(np.linalg.norm(xy - np.array(b["position"][:2]))),
                        "point": "behind_back_panel" if a >= 0 else "inside_shelter"})
            pid += 1
    for bb in (-5.0, 5.0):
        xy = base + bb * w
        pts.append({"id": pid, "bs": b["name"], "position": [float(xy[0]), float(xy[1]), p["position"][2]],
                    "road": p["road"], "los": True, "d2d_m": float(np.linalg.norm(xy - np.array(b["position"][:2]))),
                    "point": "control_beside"})
        pid += 1
    OUT_PROBES.write_text(json.dumps({
        "layout_version": probes.get("layout_version"), "scene": {"version": "v04", "rt_dir": "rt_shelter"},
        "fixture": {"what": "glass bus shelter, 10 mm toughened glass (library entry glass_shelter)",
                    "source_probe": p["id"], "bs": b["name"], "back_panel_centre_xy": c.tolist(),
                    "u_bs_to_probe": u.tolist(), "w": w.tolist(), "width_m": WIDTH, "depth_m": DEPTH, "height_m": HEIGHT,
                    "ground_gap_m": GAP, "front_m": FRONT, "clearance_m": cl, "los_crossing_height_m": float(z_cross),
                    "quads": quads},
        "base_stations": [b], "probes": pts}, indent=1))
    print(f"shelter before probe {p['id']} (bs {b['name']}, d2d {p['d2d_m']:.1f} m), clearance {cl:.1f} m, "
          f"LOS crosses the back panel at {z_cross:.2f} m; wrote {DST} and {OUT_PROBES.name}")


if __name__ == "__main__":
    main()
