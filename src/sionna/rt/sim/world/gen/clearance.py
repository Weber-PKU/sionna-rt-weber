"""Does a body, over its whole track, keep clear of the scene, of the stations and of every other body?

The test covers all times, not only the samples. Between two samples a body's centre follows a cubic, which stays inside
the box of its four control points. That box grows by the body's footprint, turned as at the first sample, plus the
footprint's corner radius times the largest change of yaw in the interval. A device gets the same treatment with a margin of
CLEAR around it. These boxes are compared with those of the scene and of the other bodies at the same times, so a pass
between two samples is found too. The boxes are generous: a near miss may be refused.
"""
from __future__ import annotations

import json

import numpy as np

from ...data.site import site_footprints, site_root, site_scene
from ...propagation.materials import load_library
from ..generated import DT, STEP_MS, assets_folder
from ..houses import STOREY_M, Houses
from ..layout import check_roads, load_layout
from ..mesh import read_ply
from ..scene import version_folder

CLEAR = 0.1                                       # m, between a device and every surface
EPS = 1e-4                                        # m, for the rounding of coordinates stored in single precision
TOP = 2.1                                         # m: nothing above this height is in a body's way
SPEED_LIMIT_KMH = {"car": 20.0, "cyclist": 25.0, "standing": 0.0}         # unless the world says otherwise; pedestrians have none
FASTEST_KMH = {"car": 60.0}                       # the highest limit that a world may set
# What bodies must not touch and the ground they must stay off, by entry of the material library, in both levels of detail.
# A world may name its own (obstacles, no_go, levels, meshes). A named file that is missing stops the generation: an obstacle is
# never left out silently.
OBSTACLES = ("brick_wall", "concrete_wall", "tree_wood", "concrete_ground", "street_clutter_metal", "architectural_metal",
             "window_glass", "coated_glass")
NO_GO = ("lawn_ground",)
LEVELS = ("full", "simple")


# ------------------------------------------------------------------------------------------ boxes: [..., x0, y0, x1, y1]
def _box(lo, hi):
    return np.concatenate([lo, hi], axis=-1)


def _overlap(a, b):
    return (a[..., 0] <= b[..., 2]) & (a[..., 1] <= b[..., 3]) & (a[..., 2] >= b[..., 0]) & (a[..., 3] >= b[..., 1])


def _around(q):
    return _box(q[:, :2].min(0), q[:, 2:].max(0))


def _footprint_boxes(tri: np.ndarray) -> np.ndarray:
    """Seen from above, of the triangles [n, 3, 3] that reach into the height of the bodies."""
    low = tri[(tri[:, :, 2].min(1) <= TOP) & (tri[:, :, 2].max(1) > 0), :, :2]
    return _box(low.min(1), low.max(1))


def _off_the_streets(area: dict) -> np.ndarray:
    """The modelled area without its roads and sidewalks, cut into boxes along the edges of the roads."""
    x, y = area["modelled_area"]["x"], area["modelled_area"]["y"]
    road = np.asarray(area["roads"], float)
    half = road[:, 2:] / 2
    half[np.arange(len(road)), np.argmin(half, axis=1)] += area["sidewalk_width_m"]
    street = _box(road[:, :2] - half, road[:, :2] + half)
    xs, ys = (np.unique(np.clip(np.r_[ends, street[:, k::2].flatten()], *ends)) for k, ends in enumerate([x, y]))
    cells = [[a, c, b, d] for a, b in zip(xs, xs[1:]) for c, d in zip(ys, ys[1:])]
    off = [q for q in cells if not _overlap(np.tile([(q[0] + q[2]) / 2, (q[1] + q[3]) / 2], 2), street).any()]
    return np.array(off, float).reshape(-1, 4)


def swept(track: dict, size, mount) -> tuple[np.ndarray, float]:
    """(boxes [n, 4], greatest speed): what a body of `size` (length, width) with a device at `mount` covers in each interval
    of its track. The last box is repeated for the final instant, where two tracks may meet."""
    p, v = track["position"][:, :2], track["velocity"][:, :2]
    yaw, rate = track["yaw"], track["yaw_rate"]
    p1, p2 = p[:-1] + DT / 3 * v[:-1], p[1:] - DT / 3 * v[1:]                      # inner control points of the cubics
    speed = max(np.linalg.norm(x, axis=-1).max() for x in (v, (p2 - p1) * (3 / DT)))
    lo = np.minimum.reduce([p[:-1], p1, p2, p[1:]])
    hi = np.maximum.reduce([p[:-1], p1, p2, p[1:]])
    turned = np.maximum.reduce([abs(rate[:-1] * DT / 3), abs(yaw[1:] - yaw[:-1] - rate[1:] * DT / 3), abs(np.diff(yaw))])
    c, s = np.cos(yaw[:-1]), np.sin(yaw[:-1])
    shown = np.column_stack([abs(c), abs(s)])
    half = np.asarray(size[:2]) / 2
    reach = np.column_stack([shown @ half, shown @ half[::-1]]) + np.linalg.norm(half) * turned[:, None]
    if mount is not None:
        x, y = mount[:2]
        device = np.column_stack([c * x - s * y, s * x + c * y])
        reach = np.maximum(reach, abs(device) + CLEAR + np.hypot(x, y) * turned[:, None])
    q = _box(lo - reach - EPS, hi + reach + EPS)
    return np.vstack([q, q[-1]]), float(speed)


class Clearance:
    """The scene of a world, and the bodies accepted so far. cfg: the world's own settings (levels, meshes, obstacles,
    no_go, fixture, layout_version, speed_limit_kmh: {class: km/h})."""

    def __init__(self, scene: str, cfg: dict | None = None):
        cfg = cfg or {}
        self.layout = load_layout(version=cfg.get("layout_version"))
        check_roads(self.layout)
        area = self.layout["user_area"]
        self.area = np.array([area["modelled_area"][k] for k in ("x", "y")]).T
        self.stations = np.array([b["position"] for b in self.layout["base_stations"]])
        self.limit_kmh = {**SPEED_LIMIT_KMH, **cfg.get("speed_limit_kmh", {})}
        for kind, limit in self.limit_kmh.items():
            _check_limit(kind, limit)
        listed = json.loads((assets_folder() / "assets.json").read_text())
        self.assets, self.library_version = listed["assets"], listed["library_version"]
        glass = {e for e, entry in load_library(self.library_version)["entries"].items() if entry.get("transmission")}
        self.parts = {k: [(_triangles([assets_folder() / p["ply"]]), p["material"] in glass) for p in a["parts"]] for k, a in self.assets.items()}
        for key, asset in self.assets.items():
            assert asset["dimensions_m"][2] < TOP, f"asset {key} is taller than the height that is checked"
        self.static = np.unique(np.vstack([_off_the_streets(area), *_scene_boxes(scene, cfg)]), axis=0)
        version = cfg.get("scene_version") or site_scene()["version"]
        self.houses = Houses.of_outlines(site_footprints(version)["wings"], storey_m=cfg.get("storey_m", STOREY_M))
        self.accepted = []                                                        # (id, floor, first sample, boxes, box around all)

    def check(self, agent: dict, track: dict) -> str | None:
        """None: the body is clear of everything, and is remembered. Else what it would touch."""
        asset, mount = self.assets[agent["asset_id"]], agent["ue_mount_m"]
        if asset["class"] != ("pedestrian" if agent["class"] == "standing" else agent["class"]):
            raise ValueError("wrong asset class")
        floor = (agent["building"], agent["floor"]) if "building" in agent else None
        if floor and asset["class"] != "pedestrian":
            raise ValueError("only people can be inside a building")
        if mount is not None:
            _check_mount(self.parts[agent["asset_id"]], mount)
        if not all(np.isfinite(v).all() for v in track.values()) or (track["position"][:, 2].any() and not floor) or track["velocity"][:, 2].any():
            raise ValueError("expected finite poses on the ground")
        q, speed = swept(track, asset["dimensions_m"], mount)
        kind, own = agent["class"], agent.get("speed_limit_kmh")
        limit = self.limit_kmh.get(kind, np.inf) if own is None else own
        _check_limit(kind, limit)
        if speed * 3.6 > limit + 1e-6:
            most = FASTEST_KMH.get(kind)
            raise ValueError(f"a {kind} reaches {speed * 3.6:.1f} km/h, at one of its waypoints or between them, and the speed limit is {limit:g} km/h: let it go slower, or give the world or "
                             f"this body a higher speed_limit_kmh" + (f", up to {most:g} for a {kind}" if most else ""))
        around = _around(q)
        if floor and not self._keeps_inside(agent, track, q):
            return f"the walls of {agent['building']}"
        if floor:
            return self._among_the_bodies(agent, floor, q, around)
        if (around[:2] < self.area[0]).any() or (around[2:] > self.area[1]).any():
            return "modelled area"
        for obstacle in self.static[_overlap(around, self.static)]:
            if _overlap(q, obstacle).any():
                return f"static or outside road {obstacle}"
        if mount is not None and self._too_close_to_a_station(q):
            return "station setback"
        return self._among_the_bodies(agent, None, q, around)

    def _keeps_inside(self, agent: dict, track: dict, q: np.ndarray) -> bool:
        """Does a body on a floor stay clear of the outer walls, and in parts of the building that have this floor? q: its boxes."""
        house = self.houses.named(agent["building"])
        z = track["position"][0, 2] + 1.0
        for k in range(2):                                                        # both ends of each box, moved off the walls
            corner = q[:, 2 * k:2 * k + 2] + (CLEAR if k else -CLEAR)
            if not house.inside(np.column_stack([corner, np.full(len(q), z)])).all():
                return False
        return True

    def _among_the_bodies(self, agent: dict, floor, q: np.ndarray, around: np.ndarray) -> str | None:
        """None, and the body is remembered, or the body on the same floor (None: in the street) that it would touch."""
        first = agent["appearance_ms"] // STEP_MS
        for other, level, j, z, box in self.accepted:
            if level == floor and _overlap(around, box):
                a, b = max(first, j), min(first + len(q), j + len(z))              # samples both are present at
                if b > a and _overlap(q[a - first:b - first], z[a - j:b - j]).any():
                    return f"agent {other}"
        self.accepted.append((agent["id"], floor, first, q, around))
        return None

    def _too_close_to_a_station(self, q: np.ndarray) -> bool:
        away = [np.maximum(0, np.maximum(q[:, :2] - b, b - q[:, 2:])) for b in self.stations]
        return any((d ** 2).sum(axis=1).min() < self.layout["min_ue_distance_2d_m"] ** 2 for d in away)


def _check_limit(kind: str, limit) -> None:
    most = FASTEST_KMH.get(kind, np.inf)
    if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 <= limit <= most:
        raise ValueError(f"speed_limit_kmh of a {kind} must be a number from 0 to {most:g}, not {limit!r}")


def _check_mount(parts: list, mount) -> None:
    """A device keeps CLEAR from every surface of its own carrier, and is in no part of it but one of glass, such as the space
    behind the windows of a car. parts: (triangles [n, 3, 3], is it of glass)."""
    if np.shape(mount) != (3,) or not np.all(np.isfinite(mount)):
        raise ValueError("expected a finite 3D mount")
    if not CLEAR + EPS < mount[2] <= TOP - CLEAR - EPS:
        raise ValueError("mount outside checked height")
    for tri, glass in parts:
        if _distance(np.asarray(mount, float), tri) < CLEAR + EPS:
            raise ValueError("mount too close to carrier")
        if not glass and _inside(np.asarray(mount, float), tri):
            raise ValueError("mount inside carrier")


def _distance(p: np.ndarray, tri: np.ndarray) -> float:
    """From a point to the nearest of the triangles [n, 3, 3]."""
    a, sides = tri[:, 0], np.roll(tri, -1, axis=1) - tri
    n = np.cross(sides[:, 0], sides[:, 1])
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    height = ((p - a) * n).sum(1)
    foot = p - height[:, None] * n                                                 # on the plane of each triangle
    over = (np.einsum("ijk,ijk->ij", np.cross(sides, foot[:, None] - tri), n[:, None].repeat(3, 1)) >= 0).all(1)
    along = np.clip(((p - tri) * sides).sum(2) / (sides ** 2).sum(2), 0, 1)
    edges = np.linalg.norm(tri + along[..., None] * sides - p, axis=2).min(1)
    return float(np.where(over, np.abs(height), edges).min())


def _inside(p: np.ndarray, tri: np.ndarray) -> bool:
    """Is the point inside the closed surface? By the solid angle the surface fills as seen from it (van Oosterom, Strackee)."""
    a, b, c = (tri - p).transpose(1, 0, 2)
    la, lb, lc = (np.linalg.norm(x, axis=1) for x in (a, b, c))
    over = (a * np.cross(b, c)).sum(1)
    under = la * lb * lc + (a * b).sum(1) * lc + (b * c).sum(1) * la + (c * a).sum(1) * lb
    return abs(np.arctan2(over, under).sum()) > np.pi


def _triangles(files) -> np.ndarray:
    return np.concatenate([v[f] for v, f in map(read_ply, files)])


def _scene_boxes(scene: str, cfg: dict) -> list[np.ndarray]:
    """What stands in the way in the scene: buildings, the obstacles of every level, tree trunks, ground to stay off, and
    the panels of a test fixture. levels: the levels of detail of `scene`; meshes: instead, folders of the scene version."""
    version = version_folder({"version": cfg.get("scene_version") or site_scene()["version"]})
    levels = [version / k for k in cfg.get("meshes") or [f"{scene}/{level}" for level in cfg.get("levels", LEVELS)]]
    obstacles = cfg.get("obstacles", OBSTACLES)
    wings = [w for _, _, ws in site_footprints()["wings"] for w in ws]
    boxes = [np.array([[x0, y0, x1, y1] for x0, x1, y0, y1, *_ in wings], float).reshape(-1, 4)]
    boxes += [_footprint_boxes(_triangles([folder / f"{key}.ply"])) for folder in levels for key in obstacles]
    if "tree_wood" in obstacles:
        boxes += [_trunks(_triangles([folder / "tree_wood.ply"])) for folder in levels]
    for key in cfg.get("no_go", NO_GO):
        tri = _triangles([levels[0] / f"{key}.ply"])[:, :, :2]
        boxes.append(_box(tri.min(1), tri.max(1)))
    if cfg.get("fixture"):
        panels = json.loads((site_root() / cfg["fixture"]).read_text(encoding="utf-8"))["fixture"]["quads"]
        boxes.append(_footprint_boxes(np.asarray(panels)))
    return boxes


def _trunks(wood: np.ndarray) -> np.ndarray:
    """A trunk's walls leave its inside free, so the lid on top of each trunk stands for it."""
    lids = wood[(wood[:, :, 2].min(1) > TOP) & (np.ptp(wood[:, :, 2], axis=1) == 0), :, :2]
    return _box(lids.min(1), lids.max(1))
