"""Base stations of a site and the places where its users may be: channels/<site>/layout_v<k>.yaml.

    height_m, aim_distance_m     stations stand this high and point at the ground this far away, which sets their downtilt
    base_stations                [{name, position [x, y], azimuth_deg}]
    min_ue_distance_2d_m         no user closer to a station than this, seen from above
    ue_height_m                  height of the users' devices
    user_area                    roads [[centre x, centre y, extent x, extent y], ...], sidewalk_width_m, step_m,
                                 modelled_area {x: [from, to], y: [from, to]}, building_margin_m, and roads_source, the
                                 script of the scene whose roads the list must equal
"""
from __future__ import annotations

import ast
import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..data.devices import look_at_orientation
from ..data.site import site_id, site_root


def _folder(site: str | None, root) -> Path:
    return (site_root() if root is None else Path(root)) / f"channels/{site or site_id()}"


def newest_layout(site: str | None = None, root=None) -> int:
    """The highest version among the site's layouts."""
    folder = _folder(site, root)
    versions = [int(m[1]) for f in folder.glob("layout_v*.yaml") if (m := re.fullmatch(r"layout_v(\d+)", f.stem))]
    if not versions:
        raise FileNotFoundError(f"no layout_v<k>.yaml in {folder}")
    return max(versions)


def load_layout(site: str | None = None, version: int | None = None, root=None) -> dict:
    """A layout of the site, the newest unless a version is named."""
    import yaml
    version = newest_layout(site, root) if version is None else version
    return yaml.safe_load((_folder(site, root) / f"layout_v{version}.yaml").read_text(encoding="utf-8"))


def base_stations(layout: dict) -> list[dict]:
    """name, position [3], orientation (yaw, pitch, roll) [rad], downtilt_deg and azimuth_deg of every station."""
    height, reach = layout["height_m"], layout["aim_distance_m"]
    out = []
    for b in layout["base_stations"]:
        position = np.array([*b["position"], height], float)
        azimuth = math.radians(b["azimuth_deg"])
        aim = position + np.array([reach * math.cos(azimuth), reach * math.sin(azimuth), -height])
        orientation = look_at_orientation(position, aim)
        out.append({"name": b["name"], "position": position, "orientation": orientation,
                    "downtilt_deg": math.degrees(orientation[1]), "azimuth_deg": b["azimuth_deg"]})
    return out


def check_roads(layout: dict, root=None) -> None:
    """Stop when the roads of the layout differ from those of the scene (the line `roads=[...]` of roads_source)."""
    area = layout["user_area"]
    if not area.get("roads_source"):
        return
    source = (site_root() if root is None else Path(root)) / area["roads_source"]
    line = re.search(r"^roads=(\[.*\])$", source.read_text(encoding="utf-8"), re.M)
    scene_roads = [list(r) for r in ast.literal_eval(line.group(1))]
    if scene_roads != area["roads"]:
        raise ValueError(f"layout roads differ from {area['roads_source']}: {scene_roads}")


@dataclass(frozen=True)
class Road:
    """A straight road clipped to the modelled area: it runs along x (axis 0) or y (axis 1) from lo to hi, around `centre`."""
    index: int                                    # in user_area.roads
    axis: int
    lo: float
    hi: float
    centre: float
    half_width: float

    def points(self, along: np.ndarray, across: float) -> np.ndarray:
        """[n, 2] scene coordinates of points `along` the road at the offset `across` from its centre line."""
        side = np.full_like(along, self.centre + across)
        return np.stack([side, along] if self.axis else [along, side], 1)


def roads(layout: dict) -> list[Road]:
    """The roads that reach into the modelled area, each along its longer extent."""
    area, out = layout["user_area"], []
    for k, (x, y, w, h) in enumerate(area["roads"]):
        axis = int(h > w)
        along, across = (y, x) if axis else (x, y)
        ends = area["modelled_area"]["xy"[axis]]
        lo, hi = max(ends[0], along - max(w, h) / 2), min(ends[1], along + max(w, h) / 2)
        if lo < hi:
            out.append(Road(k, axis, lo, hi, across, min(w, h) / 2))
    return out


def user_points(layout: dict, footprints: dict, classes=("sidewalk",)) -> tuple[np.ndarray, list[str], list[str]]:
    """Where users may be: (points [n, 3], class of each, road of each). "sidewalk": the middle of both sidewalks of every
    road; "road": the middle of both lanes. Every step_m metres, outside the buildings (footprints: site_footprints()),
    inside the modelled area and not too close to a station."""
    area = layout["user_area"]
    offset = {"sidewalk": lambda r: r.half_width + area["sidewalk_width_m"] / 2, "road": lambda r: r.half_width / 2}
    points, kind, road = [], [], []
    for r in roads(layout):
        along = np.arange(r.lo, r.hi + 1e-9, area["step_m"])
        for c in offset:
            for side in (1, -1) if c in classes else ():
                points.append(r.points(along, side * offset[c](r)))
                kind += [c] * len(along)
                road += [str(r.index)] * len(along)
    points = np.concatenate(points)
    keep = np.nonzero(_allowed(points, layout, footprints) & _first_of_equal(points))[0]
    return (np.hstack([points[keep], np.full((len(keep), 1), layout["ue_height_m"])]),
            [kind[k] for k in keep], [road[k] for k in keep])


def _allowed(points: np.ndarray, layout: dict, footprints: dict) -> np.ndarray:
    area = layout["user_area"]
    x, y = points.T
    (x0, x1), (y0, y1) = area["modelled_area"]["x"], area["modelled_area"]["y"]
    ok = (x >= x0) & (x <= x1) & (y >= y0) & (y <= y1)
    margin = area["building_margin_m"]
    for _, _, wings in footprints["wings"]:
        for a, b, c, d, *_ in wings:
            ok &= ~((x > a - margin) & (x < b + margin) & (y > c - margin) & (y < d + margin))
    stations = np.array([b["position"][:2] for b in base_stations(layout)])
    return ok & (np.linalg.norm(points[:, None] - stations[None], axis=-1).min(1) >= layout["min_ue_distance_2d_m"])


def _first_of_equal(points: np.ndarray) -> np.ndarray:
    """Roads cross, so a point may come twice: the first one stays."""
    out = np.zeros(len(points), bool)
    out[np.unique(np.round(points, 3), axis=0, return_index=True)[1]] = True
    return out
