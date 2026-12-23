"""User points of a layout, as the files that still-scene jobs read ("probes"). The first two need a GPU for the ray tests.

    user_links()         every user point with every station: association and interference
    dropped_users()      users drawn by the rule of 3GPP TR 38.901, a share of them inside buildings
    strongest_probes()   a sample of the points, each with its strongest station: checks of materials and settings

Each returns {..., "base_stations": [...], "probes": [{id, ue, ue_seed, station, position, road, los, d2d_m, ...}]}, to be saved as JSON.
"""
from __future__ import annotations

import numpy as np

from ..data.site import site_footprints, site_scene
from .layout import base_stations, check_roads, load_layout, newest_layout, user_points
from .scene import load_scene



def visible(scene, a, b) -> np.ndarray:
    """[n]: does nothing stand between the points a [3] or [n, 3] and b [n, 3]?"""
    import mitsuba as mi
    b = np.asarray(b, float)
    a = np.broadcast_to(np.asarray(a, float), b.shape)
    d = b - a
    distance = np.linalg.norm(d, axis=1)
    rays = _rays(mi, a, d / distance[:, None], distance - 1e-3)
    return ~np.array(scene.mi_scene.ray_test(rays))


def _rays(mi, origin, direction, length):
    column = lambda v: np.ascontiguousarray(np.asarray(v).T)
    rays = mi.Ray3f(mi.Point3f(*column(origin)), mi.Vector3f(*column(direction)))
    rays.maxt = mi.Float(length)
    return rays


def _setting(layout_version: int | None, classes=("sidewalk",)):
    """(what every file records, the stations, the user points with their classes and roads, the bare scene)."""
    version = newest_layout() if layout_version is None else layout_version
    layout = load_layout(version=version)
    check_roads(layout)
    where = site_scene()
    stations = base_stations(layout)
    head = _head(version, where, stations)
    scene, _ = load_scene(where, scattering=False)
    return head, stations, user_points(layout, site_footprints(where["version"]), classes), scene


def _head(version: int, where: dict, stations: list) -> dict:
    return {"layout_version": version, "scene": where,
            "base_stations": [{"name": b["name"], "position": b["position"].tolist(), "orientation": b["orientation"].tolist(),
                               "downtilt_deg": b["downtilt_deg"]} for b in stations]}


def _place(point) -> list[float]:
    return [round(float(v), 3) for v in point]


def user_links(layout_version: int | None = None, classes=("sidewalk",)) -> dict:
    """Every user point with every station. id = ue * stations + station; ue_seed = ue, so a user keeps one antenna orientation
    towards all stations."""
    head, stations, (points, kind, road), scene = _setting(layout_version, classes)
    links, share = [], {}
    for k, b in enumerate(stations):
        d = points - b["position"]
        los = visible(scene, b["position"], points)
        share[b["name"]] = float(los.mean())
        links += [{"id": q * len(stations) + k, "ue": q, "ue_seed": q, "station": b["name"], "position": _place(points[q]), "class": kind[q],
                   "road": road[q], "los": bool(los[q]), "d2d_m": round(float(np.linalg.norm(d[q, :2])), 2),
                   "d3d_m": round(float(np.linalg.norm(d[q])), 2)} for q in range(len(points))]
    return {**head, "classes": list(classes), "user_points": len(points), "links": len(links), "los_share_per_station": share,
            "probes": sorted(links, key=lambda x: x["id"])}


def dropped_users(count: int, indoor_share: float = 0.8, seed: int = 0, storey_m: float | None = None, layout_version: int | None = None) -> dict:
    """`count` users with every station: the share indoor_share inside buildings, as houses.draw_places draws them, the others anywhere on the sidewalks.
    Whether a station is in sight is not told. storey_m: of the buildings, 3 m by default; the job must have the same."""
    from .houses import STOREY_M, Houses, draw_places
    version = newest_layout() if layout_version is None else layout_version
    layout, where, rng = load_layout(version=version), site_scene(), np.random.default_rng(seed)
    footprints = site_footprints(where["version"])
    inside = draw_places(Houses.of_outlines(footprints["wings"], storey_m=storey_m or STOREY_M), round(indoor_share * count), rng) if indoor_share else []
    points, _, road = user_points(layout, footprints)
    chosen = rng.choice(len(points), count - len(inside), replace=count - len(inside) > len(points))
    users = [{**u, "class": "indoor"} for u in inside] + [{"position": points[q], "class": "sidewalk", "road": road[q]} for q in chosen]
    stations, links = base_stations(layout), []
    for q, u in enumerate(users):
        for k, b in enumerate(stations):
            away = np.asarray(u["position"]) - b["position"]
            links.append({"id": q * len(stations) + k, "ue": q, "ue_seed": q, "station": b["name"], **u, "position": _place(u["position"]),
                          "d2d_m": round(float(np.linalg.norm(away[:2])), 2), "d3d_m": round(float(np.linalg.norm(away)), 2)})
    return {**_head(version, where, stations), "indoor_share": indoor_share, "seed": seed, "user_points": len(users), "links": len(links), "probes": links}


def strongest_probes(layout_version: int | None = None, per_station: int = 60, min_per_road: int = 4, seed: int = 0) -> dict:
    """per_station points of each station, drawn from the sidewalk points where it is the strongest, spread over the roads in
    proportion to their share of them (at least min_per_road where there are so many)."""
    head, stations, (points, _, road), scene = _setting(layout_version)
    gain = _map_gain(scene, stations, points)                                      # dB [points, stations]
    best = gain.argmax(1)
    reached = gain.max(1) > -200
    away = points - np.array([b["position"] for b in stations])[best]
    los = visible(scene, points - away, points)
    rng = np.random.default_rng(seed)
    probes, stats = [], {}
    for k, b in enumerate(stations):
        served = np.nonzero(reached & (best == k))[0]
        chosen, quota = _spread_over_roads(served, road, per_station, min_per_road, rng)
        probes += [{"id": len(probes) + i, "ue": len(probes) + i, "ue_seed": len(probes) + i, "station": b["name"], "position": _place(points[q]), "road": road[q], "los": bool(los[q]),
                    "d2d_m": round(float(np.linalg.norm(away[q, :2])), 2), "path_gain_map_db": round(float(gain[q, k]), 2)}
                   for i, q in enumerate(chosen)]
        stats[b["name"]] = {"served_points": len(served), "probes": len(chosen),
                            "los_share_served": float(los[served].mean()) if len(served) else None,
                            "los_share_probes": float(np.mean(los[chosen])) if chosen else None, "per_road": quota}
    return {**head, "user_points": len(points), "unreached_points": int((~reached).sum()), "seed": seed, "per_station": per_station,
            "stats": stats, "probes": probes}


def _map_gain(scene, stations: list, points: np.ndarray) -> np.ndarray:
    """Path gain [points, stations] in dB from a radio map: 1 m cells at 1.5 m, reflection and diffraction up to depth 3,
    one 38.901 element at each station's own orientation."""
    import sionna.rt as rt
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="tr38901", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    for b in stations:
        scene.add(rt.Transmitter(name=b["name"], position=b["position"].tolist(), orientation=b["orientation"].tolist()))
    lo, hi = points[:, :2].min(0) - 2, points[:, :2].max(0) + 2
    centre, size = (lo + hi) / 2, hi - lo
    radio_map = rt.RadioMapSolver()(scene=scene, center=[float(centre[0]), float(centre[1]), 1.5], orientation=[0.0, 0.0, 0.0],
                                    size=[float(v) for v in size], cell_size=[1.0, 1.0], samples_per_tx=50_000_000, max_depth=3,
                                    los=True, specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True)
    gain = 10 * np.log10(np.maximum(np.array(radio_map.path_gain.numpy()), 1e-30))                  # [station, y, x]
    x, y = (np.clip((points[:, i] - (centre[i] - size[i] / 2)).astype(int), 0, gain.shape[2 - i] - 1) for i in (0, 1))
    return gain[:, y, x].T


def _spread_over_roads(served: np.ndarray, road: list, wanted: int, min_per_road: int, rng) -> tuple[list, dict]:
    """(chosen points in order, how many per road)."""
    on = {r: [q for q in served if road[q] == r] for r in sorted({road[q] for q in served})}
    quota = {r: max(min(min_per_road, len(q)), int(round(wanted * len(q) / len(served)))) for r, q in on.items()}
    while sum(quota.values()) > min(wanted, len(served)):                          # the road with the most gives one up
        quota[max(quota, key=quota.get)] -= 1
    chosen = [q for r in on for q in rng.choice(on[r], size=min(quota[r], len(on[r])), replace=False)]
    return sorted(int(q) for q in chosen), quota
