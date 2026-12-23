"""A small made-up site: one street of 260 m, a building east of it, one tree. No part of it needs a GPU."""
import json

import numpy as np
import pytest
import yaml

from sionna.rt.sim.world.mesh import write_ply

STREET = {
    "version": 1, "height_m": 10.0, "aim_distance_m": 55.0, "min_ue_distance_2d_m": 10.0, "ue_height_m": 1.5,
    "base_stations": [{"name": "A", "position": [8.5, 100.0], "azimuth_deg": -90}, {"name": "B", "position": [-8.5, -100.0], "azimuth_deg": 90}],
    "user_area": {"roads": [[0, 0, 12, 260], [30, -60, 48, 8]], "sidewalk_width_m": 3.5, "building_margin_m": 0.5, "step_m": 2.0,
                  "modelled_area": {"x": [-50, 50], "y": [-120, 120]}}}
TREE = (8.6, 20.0)
CROWD = {
    "level": "A", "assets": {"pedestrian": "adult", "standing": "adult", "cyclist": "bicycle", "car": "car_glass"},
    "agents_per_road_km": {"pedestrian": 60, "standing": 15, "cyclist": 15, "car": 10}, "ue_counts": {"section": 1, "standing": 1, "pedestrian": 2},
    "section_xywh_m": [-9.4, 60, 2.4, 20], "streams": 3, "space_m2": {"A": 8}, "min_active_ms": 4000, "crossings": 1,
    "speeds": {"pedestrian": {"unit": "m/s", "mean": 1.34, "sd": 0.26}, "cyclist": {"unit": "km/h", "mean": 21.66, "sd": 5.21, "cap": 25},
               "car": {"unit": "km/h", "mean": 18, "sd": 4.8, "cap": 20}},
    "cross_x_m": [7.4, -6.9], "turn_ms": 1200, "cross_y_m": [-55.0], "approach_ms": 2000,
    "wait": {"seconds": [1, 2], "probability": [0.5, 0.5], "ramp_ms": 1000}, "standing_sites": {"edge": [[6.6, 40, 0.6, 20]]}}


def box(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    f = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    return v, f


@pytest.fixture
def site(tmp_path, monkeypatch):
    """The site's folder; the code under test finds it as the current site."""
    (tmp_path / ".rtsite").write_text(json.dumps({"site": "toy", "scene": {"version": "v01", "rt_dir": "rt"}}))
    monkeypatch.setenv("RT_SITE_ROOT", str(tmp_path))
    x, y = TREE
    for detail in ("full", "simple"):
        folder = tmp_path / "modeling/toy/v01/rt" / detail
        folder.mkdir(parents=True)
        write_ply(folder / "brick_wall.ply", *box(20, 40, -20, 40, 0, 12))
        write_ply(folder / "tree_wood.ply", *box(x - 0.2, x + 0.2, y - 0.2, y + 0.2, 0, 5))
        (folder / "toy.xml").write_text("placeholder-brick_wall placeholder-tree_wood")
    (tmp_path / "modeling/toy/v01/site.json").write_text(json.dumps({"wings": [["house", "brick", [[20, 40, -20, 40, 12]]]]}))
    (tmp_path / "channels/toy/worlds").mkdir(parents=True)
    (tmp_path / "channels/toy/layout_v1.yaml").write_text(yaml.safe_dump(STREET))
    return tmp_path


def settings(**more) -> dict:
    """The settings of a world of this site."""
    return {"scene": "rt", "duration_ms": 20000, "seed": 1, "ue_mount_m": [0.3, 0, 1.3], "obstacles": ["brick_wall", "tree_wood"], "no_go": [], **more}


def crowd(**more) -> dict:
    return {**CROWD, **more}
