"""Continuous, conservative swept-volume tests for v04 and the shelter fixture."""
import json


import numpy as np

from rtlib.layout import check_roads, load_layout
from rtlib.scene import read_ply
from . import ASSETS, DT, ROOT

CLEAR = .1
EPS = 1e-4
TOP = 1.8
SITE = ROOT/"modeling/campus_pku/v04"


def boxes(a, b):
    return np.concatenate([a, b], axis=-1)


def overlaps(a, b):
    return ((a[..., 0] <= b[..., 2]) & (a[..., 1] <= b[..., 3]) &
            (a[..., 2] >= b[..., 0]) & (a[..., 3] >= b[..., 1]))


def envelope(q):
    return boxes(q[:, :2].min(0), q[:, 2:].max(0))


def outside(ua):
    """Partition the complement of the sidewalk + road union inside the site."""
    x, y = ua["modelled_area"]["x"], ua["modelled_area"]["y"]
    r = np.asarray(ua["roads"], float)
    half = r[:, 2:]/2
    half[np.arange(len(r)), np.argmin(half, axis=1)] += ua["sidewalk_width_m"]
    rect = boxes(r[:, :2]-half, r[:, :2]+half)
    edges = [np.unique(np.clip(np.r_[bounds, rect[:, k::2].flatten()], *bounds))
             for k, bounds in enumerate([x, y])]
    for a, b in zip(edges[0], edges[0][1:]):
        for c, d in zip(edges[1], edges[1][1:]):
            m = [(a+b)/2, (c+d)/2]
            if not overlaps(np.tile(m, 2), rect).any():
                yield [a, c, b, d]


def projected(tri):
    relevant = (tri[:, :, 2].min(1) <= TOP) & (tri[:, :, 2].max(1) > 0)
    t = tri[relevant, :, :2]
    return boxes(t.min(1), t.max(1))


def sweep(track, lengths, mount):
    """Constrain cubic Hermite centres and rotations by their Bezier control hulls."""
    p, v = track["position"][:, :2], track["velocity"][:, :2]
    y, w = track["yaw"], track["yaw_rate"]
    p1, p2 = p[:-1]+DT/3*v[:-1], p[1:]-DT/3*v[1:]
    speed = max(np.linalg.norm(x, axis=-1).max() for x in (v, (p2-p1)*(3/DT)))
    lo = np.minimum.reduce([p[:-1], p1, p2, p[1:]])
    hi = np.maximum.reduce([p[:-1], p1, p2, p[1:]])
    delta = np.maximum.reduce([abs(w[:-1]*DT/3), abs(y[1:]-y[:-1]-w[1:]*DT/3), abs(np.diff(y))])
    c, s = np.cos(y[:-1]), np.sin(y[:-1])
    h = np.column_stack([abs(c), abs(s)])
    half = np.asarray(lengths[:2])/2
    radius = np.linalg.norm(half)
    ext = np.column_stack([h@half, h@half[::-1]])+radius*delta[:, None]
    if mount is not None:
        x, b = mount[:2]
        offset = np.column_stack([c*x-s*b, s*x+c*b])
        ext = np.maximum(ext, abs(offset)+CLEAR+np.hypot(x, b)*delta[:, None])
    # Include the exact first and last instants for two tracks meeting at the same tick.
    q = boxes(lo-ext-EPS, hi+ext+EPS)
    return np.vstack([q, q[-1]]), float(speed)


class Clearance:
    def __init__(self, scene):
        self.layout = load_layout(version=2)
        check_roads(self.layout)
        ua = self.layout["user_area"]
        self.borders = np.array(list(ua["modelled_area"][k] for k in ("x", "y"))).T
        self.bs = np.array([b["position"] for b in self.layout["base_stations"]])
        self.assets = json.loads((ASSETS/"assets.json").read_text())["assets"]
        self.own = {}
        for key, asset in self.assets.items():
            tri = []
            for part in asset["parts"]:
                v, f = read_ply(ASSETS/part["ply"])
                tri.extend(v[f])
            self.own[key] = np.array(tri)
            assert np.max(self.own[key][:, :, 2]) < TOP
        site = json.loads((SITE/"site.json").read_text())
        blocks = [[x, y, X, Y] for _, _, wings in site["wings"] for x, X, y, Y, *_ in wings]
        static = [np.array(blocks), np.array(list(outside(ua)))]
        levels = ["rt_t12/full", "rt_t12/simple"]
        if scene == "rt_shelter":
            levels.append("rt_shelter/simple")
        for level in levels:
            folder = SITE/level
            for key in ("brick_wall", "concrete_wall", "tree_wood", "concrete_ground",
                        "street_clutter_metal", "architectural_metal", "window_glass", "coated_glass"):
                path = folder/(key+".ply")
                # Both levels must be present so a missing obstacle file fails closed.
                v, f = read_ply(path)
                static.append(projected(v[f]))
        # Include the projection of each trunk cap to exclude the interior.
        v, f = read_ply(SITE/"rt_t12/simple/tree_wood.ply")
        base = v[f]
        # Top caps are horizontal and above walking height. Their projections cover the axis.
        caps = base[(base[:, :, 2].min(1) > TOP) & (np.ptp(base[:, :, 2], axis=1) == 0)]
        static.append(boxes(caps[:, :, :2].min(1), caps[:, :, :2].max(1)))
        # Ground at z=0 supports the agents. Exclude planted beds separately.
        v, f = read_ply(SITE/"rt_t12/full/lawn_ground.ply")
        static.append(boxes(v[f, :2].min(1), v[f, :2].max(1)))
        if scene == "rt_shelter":
            obj = json.loads((ROOT/"channels/campus_pku/probes_shelter_v1.json").read_text())
            static.append(projected(np.asarray(obj["fixture"]["quads"])))
        elif scene != "rt_t12":
            raise ValueError(scene)
        self.static = np.unique(np.vstack(static), axis=0)
        self.accepted = []

    def check(self, a, track):
        key = a["asset_id"]
        asset = self.assets[key]
        if asset["class"] != ("pedestrian" if a["class"] == "standing" else a["class"]):
            raise ValueError("wrong asset class")
        mount = a["ue_mount_m"]
        if mount is not None:
            # A separating plane at the mount height proves exteriority even for a closed cabin.
            t = self.own[key]
            if np.shape(mount) != (3,) or not np.all(np.isfinite(mount)):
                raise ValueError("expected a finite 3D mount")
            near = (t[:, :, 2].min(1) <= mount[2]+CLEAR+EPS) & (t[:, :, 2].max(1) >= mount[2]-CLEAR-EPS)
            if near.any():
                xy = t[near, :, :2]
                gap = np.maximum(xy.min((0, 1))-mount[:2], mount[:2]-xy.max((0, 1)))
                if gap.max() < CLEAR+EPS:
                    raise ValueError("mount too close to carrier")
            if not CLEAR+EPS < mount[2] <= TOP-CLEAR-EPS:
                raise ValueError("mount outside checked height")
        if not all(np.isfinite(z).all() for z in track.values()) or np.any(track["position"][:, 2]) or np.any(track["velocity"][:, 2]):
            raise ValueError("expected finite ground-level poses")
        q, speed = sweep(track, asset["dimensions_m"], mount)
        if speed > {"car": 20/3.6, "cyclist": 25/3.6, "standing": 0, "pedestrian": np.inf}[a["class"]] + 1e-8:
            raise ValueError(f"speed limit exceeded at or between ticks ({speed})")
        big = envelope(q)
        if (big[:2] < self.borders[0]).any() or (big[2:] > self.borders[1]).any():
            return "modelled area"
        for obstacle in self.static[overlaps(big, self.static)]:
            if overlaps(q, obstacle).any():
                return f"static or outside road {obstacle}"
        if mount is not None:
            for bs in self.bs:
                dist = np.maximum(0, np.maximum(q[:, :2]-bs, bs-q[:, 2:]))
                if np.min(np.sum(dist**2, axis=1)) < self.layout["min_ue_distance_2d_m"]**2:
                    return "station setback"
        start = a["appearance_ms"]//10
        for other, j, z, area in self.accepted:
            if overlaps(big, area):
                left, right = max(start, j), min(start+len(q), j+len(z))
                if right > left and overlaps(q[left-start:right-start], z[left-j:right-j]).any():
                    return f"agent {other}"
        self.accepted.append((a["id"], start, q, big))
        return None
