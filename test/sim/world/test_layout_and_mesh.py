"""Layouts, user points, scene files and meshes."""
import json

import numpy as np
import pytest
import yaml

from conftest import STREET, box
from sionna.rt.sim.data.site import site_footprints
from sionna.rt.sim.world.bodies import make
from sionna.rt.sim.world.layout import base_stations, check_roads, load_layout, newest_layout, roads, user_points
from sionna.rt.sim.world.mesh import audit_mesh, read_ply, write_ply
from sionna.rt.sim.world.scene import scene_file


def test_the_newest_layout_is_used(site):
    (site / "channels/toy/layout_v10.yaml").write_text(yaml.safe_dump({**STREET, "version": 10}))
    assert newest_layout() == 10 and load_layout()["version"] == 10 and load_layout(version=1)["version"] == 1


def test_stations_point_at_the_ground_at_the_aim_distance():
    b = base_stations(STREET)[0]
    assert b["downtilt_deg"] == pytest.approx(np.degrees(np.arctan(10 / 55))) and b["orientation"][0] == pytest.approx(-np.pi / 2)


def test_user_points_keep_to_the_streets(site):
    points, kind, road = user_points(STREET, site_footprints(), ("sidewalk", "road"))
    assert set(kind) == {"sidewalk", "road"} and set(road) == {"0", "1"} and set(points[:, 2]) == {1.5}
    assert set(np.abs(points[[r == "0" and k == "sidewalk" for r, k in zip(road, kind)], 0])) == {7.75}
    assert len(np.unique(points, axis=0)) == len(points) and np.linalg.norm(points[:, :2] - [8.5, 100], axis=1).min() >= 10
    assert [(r.axis, r.lo, r.hi, r.half_width) for r in roads(STREET)] == [(1, -120, 120, 6), (0, 6, 50, 4)]


def test_a_layout_must_have_the_roads_of_its_scene(site):
    layout = {**STREET, "user_area": {**STREET["user_area"], "roads_source": "streets.py"}}
    (site / "streets.py").write_text("roads=[(0,0,12,260),(30,-60,48,8)]\n")
    check_roads(layout)
    (site / "streets.py").write_text("roads=[(0,0,12,261)]\n")
    with pytest.raises(ValueError, match="differ"):
        check_roads(layout)


def test_the_file_of_a_scene(site):
    folder = site / "modeling/toy/v01"
    assert scene_file({"version": "v01"}) == folder / "rt/simple/toy.xml"
    assert scene_file({"version": "v01", "detail": "full", "clutter": False, "rt_dir": "rt_b"}) == folder / "rt_b/full/toy_noclutter.xml"


def test_a_box_has_twelve_edges_that_diffract(tmp_path):
    v, f = box(0, 1, 0, 2, 0, 3)
    write_ply(tmp_path / "box.ply", v, f)
    w, g = read_ply(tmp_path / "box.ply")
    assert np.array_equal(v, w) and np.array_equal(f, g)
    write_ply(tmp_path / "open.ply", v, f[2:])
    audit = audit_mesh(tmp_path)
    assert audit["box"] == {"triangles": 12, "open": 0, "manifold": 18, "non_manifold": 0, "sharp_wedges": 12, "sharp_wedge_length_m": 24}
    assert audit["open"]["open"] == 4 and audit["open"]["sharp_wedges"] == 8


def test_the_stored_bodies_are_what_their_script_makes(tmp_path):
    """Compared as shapes: which diagonal cuts a flat face into triangles depends on the version of SciPy."""
    made, stored = make.make(tmp_path), json.loads((make.HERE / "assets.json").read_text())
    plain = lambda assets: {k: {**a, "parts": [{n: v for n, v in p.items() if n != "sha256"} for p in a["parts"]]} for k, a in assets.items()}
    assert plain(made["assets"]) == plain(stored["assets"])
    corners = lambda v: v[np.lexsort(v.T)]
    volume = lambda v, f: np.linalg.det(v[f]).sum() / 6
    for file in sorted(tmp_path.glob("*.ply")):
        (v, f), (w, g) = read_ply(file), read_ply(make.HERE / file.name)
        assert np.array_equal(corners(v), corners(w)) and volume(v, f) == pytest.approx(volume(w, g)), file.name


def test_the_lowest_point_of_a_scene(tmp_path):
    """The ground of a scene that is not ours. Nothing is said of a scene whose shapes are moved or are no plain meshes."""
    from sionna.rt.sim.world.mesh import lowest_point
    corners = np.array([[0, 0, -1.5], [1, 0, 0], [0, 1, 4.0]])
    write_ply(tmp_path / "a.ply", corners, np.array([[0, 1, 2]]))
    write_ply(tmp_path / "b.ply", corners + [0, 0, 3], np.array([[0, 1, 2]]))
    shape = lambda name, more="": f'<shape type="ply"><string name="filename" value="{name}.ply"/>{more}</shape>'
    lowest = lambda *shapes: (tmp_path / "s.xml").write_text(f"<scene>{''.join(shapes)}</scene>") and lowest_point(tmp_path / "s.xml")
    assert lowest(shape("b")) == 1.5 and lowest(shape("b"), shape("a")) == -1.5
    assert lowest(shape("b"), shape("a", '<transform name="to_world"/>')) == lowest('<shape type="sphere"/>') == -np.inf
