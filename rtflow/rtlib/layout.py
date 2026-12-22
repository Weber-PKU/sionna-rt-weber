"""Base-station layouts and walkway graphs of a site (channels/<site>/layout_v<k>.yaml)."""
from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np

from .devices import look_at_orientation

from .paths import site_id, site_root


def newest_layout(site: str | None = None, root: Path | None = None) -> int:
    """The highest k of the site's channels/<site>/layout_v<k>.yaml."""
    root = site_root() if root is None else Path(root)
    ks = [int(m[1]) for f in (root / f"channels/{site or site_id()}").glob("layout_v*.yaml") if (m := re.match(r"layout_v(\d+)$", f.stem))]
    if not ks:
        raise FileNotFoundError(f"no layout_v<k>.yaml in {root / 'channels' / (site or site_id())}")
    return max(ks)


def load_layout(site: str | None = None, version: int | None = 1, root: Path | None = None) -> dict:
    """version None: the newest layout of the site."""
    import yaml
    root = site_root() if root is None else Path(root)
    site = site_id() if site is None else site
    version = newest_layout(site, root) if version is None else version
    return yaml.safe_load((root / f"channels/{site}/layout_v{version}.yaml").read_text(encoding="utf-8"))


def base_stations(layout: dict) -> list[dict]:
    """name, position (3,), orientation (yaw, pitch, roll) [rad], downtilt_deg for every base station."""
    h, d = layout["height_m"], layout["aim_distance_m"]
    out = []
    for b in layout["base_stations"]:
        p = np.array([*b["position"], h], float)
        az = math.radians(b["azimuth_deg"])
        target = p + np.array([d * math.cos(az), d * math.sin(az), -h])       # a point on the ground, d away
        o = look_at_orientation(p, target)
        out.append({"name": b["name"], "position": p, "orientation": o, "downtilt_deg": math.degrees(o[1]),
                    "azimuth_deg": b["azimuth_deg"]})
    return out


def walkway_points(layout: dict, step_m: float = 2.0) -> tuple[np.ndarray, list[str]]:
    """Points every step_m along the walkway polylines (duplicates removed) and the name of their walkway;
    points closer than min_ue_distance_2d_m to any base station are dropped."""
    pts, names = [], []
    for name, poly in layout["walkways"].items():
        P = np.asarray(poly, float)
        for a, b in zip(P[:-1], P[1:]):
            L = float(np.linalg.norm(b - a))
            n = max(1, int(round(L / step_m)))
            for t in np.arange(n) / n:
                pts.append(a + t * (b - a)); names.append(name)
        pts.append(P[-1]); names.append(name)
    pts = np.asarray(pts)
    _, keep = np.unique(np.round(pts, 3), axis=0, return_index=True)
    keep = np.sort(keep)
    pts, names = pts[keep], [names[i] for i in keep]
    bs = np.array([b["position"][:2] for b in base_stations(layout)])
    d = np.linalg.norm(pts[:, None, :] - bs[None], axis=-1).min(1)
    ok = d >= layout["min_ue_distance_2d_m"]
    z = np.full((ok.sum(), 1), layout["ue_height_m"])
    return np.hstack([pts[ok], z]), [n for n, k in zip(names, ok) if k]


def _inside_buildings(pts: np.ndarray, site: dict, margin: float) -> np.ndarray:
    inside = np.zeros(len(pts), bool)
    for _, _, wings in site["wings"]:
        for w in wings:
            x0, x1, y0, y1 = w[:4]
            inside |= (pts[:, 0] > x0 - margin) & (pts[:, 0] < x1 + margin) & (pts[:, 1] > y0 - margin) & \
                      (pts[:, 1] < y1 + margin)
    return inside


def check_roads(layout: dict, root: Path | None = None) -> None:
    """The roads of the layout must equal the scene's roads list when the layout names where that list is
    (user_area.roads_source, a file with a line `roads=[...]`)."""
    import ast
    ua = layout["user_area"]
    if not ua.get("roads_source"):
        return
    root = site_root() if root is None else Path(root)
    src = (root / ua["roads_source"]).read_text(encoding="utf-8")
    m = re.search(r"^roads=(\[.*\])$", src, re.M)
    scene_roads = [list(t) for t in ast.literal_eval(m.group(1))]
    if scene_roads != ua["roads"]:
        raise ValueError(f"layout roads differ from {ua['roads_source']}: {scene_roads}")


def user_points(layout: dict, site: dict, classes=("sidewalk",)) -> tuple[np.ndarray, list[str], list[str]]:
    """User positions [n, 3] on the roads and next to them (layout version 2), their class (sidewalk / road) and
    the road they belong to (index into user_area.roads). Points inside buildings, outside the modelled area or
    closer than min_ue_distance_2d_m to a base station are dropped."""
    ua = layout["user_area"]
    step, sw = ua["step_m"], ua["sidewalk_width_m"]
    (xa, xb), (ya, yb) = ua["modelled_area"]["x"], ua["modelled_area"]["y"]
    pts, cls, rid = [], [], []
    for k, (cx, cy, ex, ey) in enumerate(ua["roads"]):
        along_x = ex >= ey                                   # road axis along the longer extent
        half_w = (ey if along_x else ex) / 2
        lo, hi = (cx - ex / 2, cx + ex / 2) if along_x else (cy - ey / 2, cy + ey / 2)
        lo, hi = (max(lo, xa), min(hi, xb)) if along_x else (max(lo, ya), min(hi, yb))
        if hi <= lo:
            continue
        t = np.arange(lo, hi + 1e-9, step)
        offsets = []
        if "sidewalk" in classes:
            offsets += [("sidewalk", +(half_w + sw / 2)), ("sidewalk", -(half_w + sw / 2))]
        if "road" in classes:
            offsets += [("road", +half_w / 2), ("road", -half_w / 2)]
        for c, off in offsets:
            P = np.stack([t, np.full_like(t, cy + off)], 1) if along_x else np.stack([np.full_like(t, cx + off), t], 1)
            pts.append(P); cls += [c] * len(P); rid += [str(k)] * len(P)
    pts = np.concatenate(pts)
    keep = (pts[:, 0] >= xa) & (pts[:, 0] <= xb) & (pts[:, 1] >= ya) & (pts[:, 1] <= yb)
    keep &= ~_inside_buildings(pts, site, ua["building_margin_m"])
    bs = np.array([b["position"][:2] for b in base_stations(layout)])
    keep &= np.linalg.norm(pts[:, None, :] - bs[None], axis=-1).min(1) >= layout["min_ue_distance_2d_m"]
    _, first = np.unique(np.round(pts, 3), axis=0, return_index=True)
    uniq = np.zeros(len(pts), bool); uniq[first] = True
    keep &= uniq
    z = np.full((keep.sum(), 1), layout["ue_height_m"])
    return np.hstack([pts[keep], z]), [c for c, k in zip(cls, keep) if k], [r for r, k in zip(rid, keep) if k]
