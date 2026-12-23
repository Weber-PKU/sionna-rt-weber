"""Plan view of a layout: stations and their sectors, user points and buildings, with the distances worth checking."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..data.site import site_footprints, site_id, site_root, site_scene
from .layout import base_stations, check_roads, load_layout, newest_layout, user_points
from .mesh import read_ply

SECTOR_M = 70
COLOURS = ("#4C72B0", "#DD8452", "#55A868", "#C44E52")


def plot_layout(out, layout_version: int | None = None) -> dict:
    """Draw the layout (default: the newest) over the site's current scene into the image `out`; returns {base_stations:
    [{name, position, azimuth_deg, downtilt_deg, to_building_m, to_trunk_m}], user_points, road_points, inter_site_m}."""
    version = newest_layout() if layout_version is None else layout_version
    layout = load_layout(version=version)
    check_roads(layout)
    buildings = [w for _, _, wings in site_footprints()["wings"] for w in wings]
    stations = base_stations(layout)
    points = {c: user_points(layout, site_footprints(), (c,))[0] for c in ("sidewalk", "road")}
    trunks = _trunk_feet()
    report = {"base_stations": [{"name": b["name"], "position": b["position"].tolist(), "azimuth_deg": b["azimuth_deg"],
                                 "downtilt_deg": round(b["downtilt_deg"], 2), "to_building_m": _nearest([_to_box(b["position"], w) for w in buildings]),
                                 "to_trunk_m": _nearest(np.linalg.norm(trunks - b["position"][:2], axis=1))} for b in stations],
              "user_points": len(points["sidewalk"]), "road_points": len(points["road"]),
              "inter_site_m": {f"{a['name']}-{b['name']}": round(float(np.linalg.norm((a["position"] - b["position"])[:2])), 1)
                               for i, a in enumerate(stations) for b in stations[i + 1:]}}
    _draw(Path(out), f"{site_id()}, layout v{version} on scene {site_scene()['version']}", layout, buildings, stations, points)
    return report


def _nearest(distances) -> float | None:
    return round(float(min(distances)), 2) if len(distances) else None


def _to_box(p, box) -> float:
    x0, x1, y0, y1 = box[:4]
    return math.hypot(max(x0 - p[0], 0, p[0] - x1), max(y0 - p[1], 0, p[1] - y1))


def _trunk_feet() -> np.ndarray:
    scene = site_scene()
    file = site_root() / "modeling" / site_id() / scene["version"] / scene["rt_dir"] / "simple/tree_wood.ply"
    if not file.exists():
        return np.zeros((0, 2))
    v, _ = read_ply(file)
    return v[v[:, 2] < 0.05, :2]


def _draw(out: Path, title: str, layout: dict, buildings: list, stations: list, points: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Circle, Rectangle, Wedge
    fig, ax = plt.subplots(figsize=(8.5, 12), dpi=110)
    for x0, x1, y0, y1, height, *_ in buildings:
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=plt.cm.Greys(0.35 + 0.5 * min(height, 26) / 26), ec="k", lw=0.3, zorder=2))
    ax.scatter(*points["sidewalk"][:, :2].T, s=3, c="#8c6d31", zorder=3, label=f"user points, sidewalks ({layout['user_area']['step_m']:g} m)")
    ax.scatter(*points["road"][:, :2].T, s=2, c="#999999", zorder=3, label="user points, road lanes")
    for k, b in enumerate(stations):
        at, colour = b["position"][:2], COLOURS[k % len(COLOURS)]
        ax.add_patch(Wedge(at, SECTOR_M, b["azimuth_deg"] - 60, b["azimuth_deg"] + 60, color=colour, alpha=0.15, zorder=1))
        ax.add_patch(Circle(at, layout["min_ue_distance_2d_m"], fill=False, ls=":", color=colour, zorder=4))
        ax.plot(*at, "^", ms=13, color=colour, mec="k", zorder=5)
        ax.annotate(f"{b['name']}  {b['downtilt_deg']:.1f} deg", at, xytext=(6, 6), textcoords="offset points", color=colour, weight="bold")
    everything = np.vstack([points["sidewalk"][:, :2], [b["position"][:2] for b in stations], *[np.reshape(w[:4], (2, 2)).T for w in buildings]])
    ax.set(xlim=(everything[:, 0].min() - 8, everything[:, 0].max() + 8), ylim=(everything[:, 1].min() - 8, everything[:, 1].max() + 8),
           aspect="equal", xlabel="x (m, about east)", ylabel="y (m, about north)",
           title=f"{title}: {layout['height_m']:g} m poles, sectors +-60 deg, dotted: {layout['min_ue_distance_2d_m']:g} m exclusion")
    ax.grid(alpha=0.2)
    ax.legend(loc="lower left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
