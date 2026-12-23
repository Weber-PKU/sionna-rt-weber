"""Buildings that hold users: which walls they have, where users are inside, and taking them out of the scene's meshes."""
from xml.etree import ElementTree

import numpy as np
import pytest

from conftest import box, settings
from sionna.rt.sim.world.gen.generate import Builder
from sionna.rt.sim.world.generated import GeneratedWorld
from sionna.rt.sim.world.houses import KINDS, Houses, draw_places, piece_of, split_scene
from sionna.rt.sim.world.mesh import read_ply, write_ply

TWO = [["hall", "brick", [[0, 40, 0, 20, 16.5, 4]]], ["court", "brick", [[60, 70, 0, 40, 10], [70, 100, 0, 12, 13]]]]


def test_the_share_of_high_loss_walls_is_kept_and_the_seed_says_which():
    many = [[f"b{k}", "", [[20 * k, 20 * k + 10, 0, 10, 12]]] for k in range(10)]
    high = lambda seed, **more: {h.name for h in Houses.of_outlines(many, 0.3, seed=seed, **more).houses if h.kind == "high_loss"}
    assert len(high(1)) == 3 and high(1) == high(1) and len({frozenset(high(s)) for s in range(8)}) > 4
    assert "b7" in high(1, walls={"b7": "high_loss"}) and len(high(1, walls={"b7": "high_loss"})) == 1 + round(0.3 * 9)
    for walls in ({"b77": "high_loss"}, {"b7": "glass"}):
        with pytest.raises(ValueError, match="there is no"):
            Houses.of_outlines(many, walls=walls)


def test_a_place_is_named_by_building_and_floor():
    houses = Houses.of_outlines(TWO)
    assert houses.place("hall", 5, [10, 10], 1.5) == [10, 10, 13.5] and houses[0].floors() == 5
    assert houses.at([[10, 10, 13.5], [10, 10, 17], [65, 30, 1], [80, 30, 1]]).tolist() == [0, -1, 1, -1]
    assert [h.name for h in houses.holding([[65, 30, 1], [-5, 0, 1]]).houses] == ["court"]
    for name, floor, at, says in (("hall", 6, [10, 10], "floors 1 to 5"), ("court", 4, [65, 30], "floors 1 to 3"), ("hall", 1, [50, 10], "not inside"), ("barn", 1, [1, 1], "no building")):
        with pytest.raises(ValueError, match=says):
            houses.place(name, floor, at)


def test_users_are_drawn_as_the_standard_says():
    wide = Houses.of_outlines([["wide", "", [[0, 200, 0, 200, 60]]]])
    drawn = draw_places(wide, 4000, np.random.default_rng(1))
    depth = np.array([d["depth_m"] for d in drawn])
    assert depth.mean() == pytest.approx(25 / 3, abs=0.4) and depth.max() < 25                           # the mean of the smaller of two draws
    share = np.bincount([d["floor"] for d in drawn], minlength=9)[1:] / len(drawn)
    assert share == pytest.approx([sum(1 / n for n in range(4, 9) if n >= f) / 5 for f in range(1, 9)], abs=0.02)
    assert all(d["position"][2] == 3 * (d["floor"] - 1) + 1.5 for d in drawn)
    small = Houses.of_outlines(TWO)
    inside = draw_places(small, 500, np.random.default_rng(1))
    assert (small.at([d["position"] for d in inside]) >= 0).all() and {d["building"] for d in inside} == {"hall", "court"}


def test_a_house_becomes_objects_of_its_own_and_nothing_else_changes(tmp_path):
    a, b, tree = box(0, 40, 0, 20, 0, 16.5), box(60, 100, 0, 40, 0, 10), box(-1, -0.6, 5, 5.4, 0, 6)
    v, f = np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1] + 8])
    write_ply(tmp_path / "brick_wall.ply", v, f)
    write_ply(tmp_path / "tree_wood.ply", *tree)
    shape = '<bsdf type="itu-radio-material" id="mat-placeholder-{0}"><string name="type" value="brick"/></bsdf><shape type="ply" id="mesh-toy-{0}"><string name="filename" value="{0}.ply"/><ref id="mat-placeholder-{0}" name="bsdf"/></shape>'
    (tmp_path / "toy.xml").write_text(f'<scene version="2.1.0">{shape.format("brick_wall")}{shape.format("tree_wood")}</scene>')
    xml = split_scene(tmp_path / "toy.xml", Houses.of_outlines([TWO[0]]), tmp_path / "split")
    shapes = {s.get("id"): (s.find("string").get("value"), s.find("ref").get("id")) for s in ElementTree.parse(xml).getroot().iter("shape")}
    assert set(shapes) == {"mesh-toy-brick_wall", "mesh-toy-tree_wood", "mesh-toy-brick_wall-house0", "mesh-floor-of-houses"}
    assert shapes["mesh-toy-brick_wall-house0"][1] == "mat-placeholder-brick_wall~0"
    assert [piece_of(s.removeprefix("mesh-")) for s in sorted(shapes)] == [-1, -1, 0, -1]
    triangles = lambda *files: sorted(t for name in files for v, f in [read_ply(tmp_path / name)] for t in v[f].reshape(-1, 9).tolist())
    assert triangles("split/brick_wall.ply", "split/brick_wall-house0.ply") == triangles("brick_wall.ply")
    assert len(read_ply(tmp_path / "split/brick_wall-house0.ply")[1]) == 10                               # its underside stays with the ground
    with pytest.raises(ValueError, match="no walls at the outline"):
        split_scene(tmp_path / "toy.xml", Houses.of_outlines([["gone", "", [[200, 210, 0, 9, 9]]]]), tmp_path / "again")


def person(floor, at, **more):
    return {"class": "standing", "asset_id": "adult", "carries_ue": True, "building": "house", "floor": floor, "waypoints": [[0, *at, 0, 0]], **more}


def test_a_world_puts_people_on_floors(site):
    b = Builder(settings(duration_ms=1000))
    assert b.add_scripted(person(3, [30, 10])) is None and b.add_scripted(person(3, [30, 10.2])) == "agent 0"      # somebody stands there
    assert b.add_scripted(person(2, [30, 10])) is None                                                             # but not one floor below
    assert b.add_scripted(person(1, [20.2, 10])) == "the walls of house"
    with pytest.raises(ValueError, match="floors 1 to 4"):
        b.add_scripted(person(5, [30, 10]))
    with pytest.raises(ValueError, match="only people"):
        b.add_scripted(person(1, [30, 0], **{"class": "car", "asset_id": "van"}))
    with pytest.raises(ValueError, match="no body bus: take one of"):
        b.add_scripted(person(1, [30, 0], asset_id="bus"))
    b.save(site / "world", {})
    w = GeneratedWorld(site / "world")
    assert w.ue_state(500)[1][:, 2].tolist() == pytest.approx([6 + 1.3, 3 + 1.3]) and w.meta["storey_m"] == 3.0
    assert [(a["building"], a["floor"]) for a in w.agents] == [("house", 3), ("house", 2)]
    assert set(KINDS) == {"low_loss", "high_loss"}


def test_the_command_line_adds_users_on_floors_and_in_cars(site, capsys):
    import json

    from sionna.rt.sim.cli import main
    file = site / "channels/toy/worlds/first.yaml"
    file.write_text(__import__("yaml").safe_dump({k: v for k, v in settings(duration_ms=1000).items() if k != "ue_mount_m"}))
    upstairs = {k: v for k, v in person(2, [30, 10]).items() if k != "waypoints"} | {"at": [30, 10]}
    driving = {"class": "car", "asset_id": "suv", "carries_ue": True, "at": [3, -40], "heading_deg": 90, "speed_mps": 5}
    assert not main(["world", "second", "--from", "first", "--add", json.dumps(upstairs), "--add", json.dumps(driving)])
    w = GeneratedWorld(site / "channels/toy/worlds/second/data")
    phone = json.loads((__import__("sionna.rt.sim.world.generated", fromlist=["x"]).assets_folder() / "assets.json").read_text())["assets"]["suv"]["ue_mount_m"]
    x, y, z = phone
    assert w.ue_state(1000)[1] == pytest.approx(np.array([[30.3, 10, 4.3], [3 - y, -35 + x, z]]))
    assert main(["world", "second", "--add", json.dumps(driving)]) == 1 and "exists" in capsys.readouterr().err


def test_the_estimate_counts_the_buildings(site):
    from sionna.rt.sim.data.jobspec import Job
    from sionna.rt.sim.data.options import buildings, cars, world
    b = Builder(settings(duration_ms=1000))
    assert b.add_scripted(person(3, [30, 10])) is None
    assert b.add_scripted({"class": "standing", "asset_id": "adult", "carries_ue": True, "waypoints": [[0, -8, 0, 0, 0]]}) is None
    assert b.add_scripted({"class": "car", "asset_id": "van", "carries_ue": True, "at": [3, -40]}) is None
    b.cfg["scene_version"] = "v01"
    b.save(site / "channels/toy/worlds/w/data", {})
    job = Job.new_moving("w", "w", 0, 1000, {"version": "v01"}, buildings={})
    cost, outside = job.estimate(), Job({k: v for k, v in job.fields.items() if k != "buildings"}).estimate()
    assert cost["buildings"] == 1 and 1 < cost["times"] < 3 and cost["seconds"] > outside["seconds"] and "times" not in outside
    assert any("lets no waves into buildings" in m for m in Job({k: v for k, v in job.fields.items() if k != "buildings"}).mistakes())
    assert any("van" in r and "vehicle_film_glass" in r for r in job.risks())
    assert any("made with 3 m, not 4 m" in m for m in Job({**job.fields, "buildings": {"storey_m": 4}}).mistakes())
    assert buildings(job) == [{"name": "house", "boxes": [[20, 40, -20, 40, 12]], "storey_m": 3.0, "floors": 4, "floors_of": [4]}]
    assert {c["id"] for c in cars()} == {"saloon", "suv", "van"}
    told = world(site / "channels/toy/worlds/w")
    assert (told["users"], told["inside"], told["in_cars"]) == ([0, 1, 2], [0], [2])


def test_describe_says_who_is_inside_and_what_the_walls_take(site, capsys):
    import json

    from sionna.rt.sim.cli import main
    from sionna.rt.sim.data.jobspec import Job
    b = Builder({k: v for k, v in settings(duration_ms=1000, scene_version="v01").items() if k != "ue_mount_m"})
    assert b.add_scripted({"class": "standing", "asset_id": "adult", "carries_ue": True, "waypoints": [[0, -8, 0, 0, 0]]}) is None
    assert b.add_scripted(person(3, [30, 10], **{"class": "pedestrian", "waypoints": [[0, 30, 10, 1, 0], [1000, 31, 10, 1, 0]]})) is None
    b.save(site / "channels/toy/worlds/w/data", {})

    def said(job, *more):
        job.save(site / "job.json", overwrite=True)
        assert not main(["describe", str(site / "job.json"), *more])
        return json.loads(capsys.readouterr().out)
    moving = Job.new_moving("w", "w", 0, 1000, {"version": "v01"}, buildings={"walls": {"house": "high_loss"}})
    one, two = said(moving), said(moving, "--gpu", "0,1")
    assert one["problems"] == [] and one["indoors"] == [{"user": 1, "building": "house", "floor": 3, "walls": "high_loss"}]
    assert one["wall_db"] == {"low_loss": 12.7, "high_loss": 27.5} and one["buildings"][0]["walls"] == "high_loss"
    assert 0.45 < two["estimate"]["seconds"] / one["estimate"]["seconds"] < 0.7
    still = said(Job.new_still("s", [[-8, 0, 1.5], {"building": "house", "floor": 2, "at": [30, 0]}], {"version": "v01"}, buildings={}))
    assert [(u["user"], u["floor"]) for u in still["indoors"]] == [(1, 2)]
    outside = said(Job.new_still("s", [[-8, 0, 1.5]], {"version": "v01"}))
    assert outside["indoors"] == [] and outside["buildings"] is outside["wall_db"] is None


def test_users_are_dropped_inside_and_outside(site):
    import json

    from sionna.rt.sim.cli import main
    from sionna.rt.sim.data.jobspec import Job
    assert not main(["users", "--drop", "50", "--indoor", "0.8", "--seed", "3", "--out", "channels/toy/drop.json"])
    made = json.loads((site / "channels/toy/drop.json").read_text())
    assert len(made["probes"]) == 100 and sum(p["class"] == "indoor" for p in made["probes"]) == 80
    job = Job.new_still("drop", "channels/toy/drop.json", {"version": "v01"}, buildings={})
    links = job.links()
    assert all((l.get("building") == "house") == (l["class"] == "indoor") for l in links) and all(l["floor"] == round((l["position"][2] - 1.5) / 3) + 1 for l in links if "building" in l)
    assert any("Users are inside house" in m for m in Job({k: v for k, v in job.fields.items() if k != "buildings"}).mistakes())


def test_a_building_that_is_entered_for_a_moment_is_opened(site):
    """Somebody cuts a corner of the house within 10 ms, between two looks and at the speed of a car."""
    from sionna.rt.sim.data.jobspec import Job
    from sionna.rt.sim.engine.stage import houses_with_users
    from sionna.rt.sim.world.world import load_world
    walk = lambda start, end, speed: {"kind": "tracks", "tracks": [{"ue": 0, "start": start, "end": end, "speed": speed}]}
    held = lambda world, **more: houses_with_users(job := Job.new_moving("w", world, 0, 1000, {"version": "v01"}, buildings={}, **more), load_world(job["world"]))
    corner = walk([19, -19.1, 1.5], [21, -21.1, 1.5], 14.0)                                        # inside for 0.14 m
    assert [h.name for h in held(corner).houses] == ["house"]
    assert held(walk([15, -30, 1.5], [15, 30, 1.5], 14.0)) is None and held(walk([19, -19.1, 12.5], [21, -21.1, 12.5], 14.0)) is None      # beside it, above it
    assert held({"kind": "tracks", "tracks": corner["tracks"] + [{**corner["tracks"][0], "ue": 1, "start": [0, 0, 1.5], "end": [0, 9, 1.5]}]}, ues=[1]) is None
