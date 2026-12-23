"""Generated worlds: nothing touches anything, at any time, and the same description gives the same world."""
import json
import re
import shutil
import subprocess

import numpy as np
import pytest
import yaml

from conftest import TREE, crowd, settings
from sionna.rt.sim.world.gen.generate import Builder, generate
from sionna.rt.sim.world.gen.replay import write_replay
from sionna.rt.sim.world.generated import GeneratedWorld
from sionna.rt.sim.world.users import MOUNTS, mount_of


def walker(waypoints, **more):
    return {"class": "pedestrian", "asset_id": "adult", "waypoints": waypoints, **more}


def test_bodies_that_would_touch_are_refused(site):
    b = Builder(settings(duration_ms=2000))
    turn = walker([[0, 7, -80, 1, 90], [1000, 7.65, -79.35, 1, 0]], carries_ue=True, start_ms=500, end_ms=1500)
    assert b.add_scripted(turn) is None and b.add_scripted(turn) == "agent 0"
    assert b.add_scripted(walker([[0, 0, 0, 0, 0]])) is None
    assert b.add_scripted(walker([[0, 30, 10, 0, 0]])).startswith("static")                     # in the building
    assert b.add_scripted(walker([[0, *TREE, 0, 0]])).startswith("static")                      # in the trunk
    assert b.add_scripted(walker([[0, 7.9, 95, 0, 0]], carries_ue=True)) == "station setback"
    assert b.add_scripted(walker([[0, 0, 121, 0, 0]])) == "modelled area"
    assert len(b.agents) == 2 and len(b.ues) == 1


CARRIERS = [("standing", "adult", [[0, -8, 0, 0, 0]]), ("pedestrian", "adult", [[0, 8, -40, 1, 90], [2000, 8, -38, 1, 90]]),
            ("cyclist", "bicycle", [[0, 5, -30, 5, 90], [2000, 5, -20, 5, 90]]), ("car", "car_glass", [[0, -3, 30, 5, -90], [2000, -3, 20, 5, -90]])]


def test_every_class_can_carry_a_user(site):
    b = Builder({k: v for k, v in settings(duration_ms=2000).items() if k != "ue_mount_m"})
    for kind, asset, waypoints in CARRIERS:
        assert b.add_scripted({"class": kind, "asset_id": asset, "waypoints": waypoints, "carries_ue": True}) is None
    b.save(site / "world", {})
    w = GeneratedWorld(site / "world")
    ids, position, velocity, _ = w.ue_state(1000)
    assert ids == [0, 1, 2, 3] and [tuple(u["mount_m"]) for u in w.describe()["ues"]] == [MOUNTS[k] for k, *_ in CARRIERS]
    assert position[2] == pytest.approx([5, -25 + 0.42, 1.12]) and velocity[2] == pytest.approx([0, 5, 0])
    assert position[3] == pytest.approx([-3 - 0.37, 25 - 0.35, 1.0])                             # the car drives south, so its right is west


def test_a_world_may_place_the_device_of_one_class():
    assert mount_of("car", {"car": [0, 0.3, 1.0]}) == [0, 0.3, 1.0] and mount_of("cyclist", {"car": [0, 0.3, 1.0]}) == list(MOUNTS["cyclist"])
    assert mount_of("car", [0.3, 0, 1.3]) == [0.3, 0, 1.3]
    with pytest.raises(ValueError, match="names bus"):
        mount_of("car", {"bus": [0, 0, 1]})


@pytest.mark.parametrize("kind, mount, says", [("car", [0, 0, 1.3], "too close"), ("car", [0, 0, 0.5], "inside carrier"), ("standing", [0, 0, 0.9], "inside carrier"),
                                               ("cyclist", [0.3, 0, 1.05], "too close"), ("car", [0, 0, 0.05], "checked height")])
def test_a_device_is_neither_in_nor_on_its_carrier(site, kind, mount, says):
    _, asset, waypoints = next(c for c in CARRIERS if c[0] == kind)
    with pytest.raises(ValueError, match=says):
        Builder(settings(duration_ms=2000)).add_scripted({"class": kind, "asset_id": asset, "waypoints": waypoints, "carries_ue": True, "ue_mount_m": mount})


def test_a_meeting_between_two_samples_is_found(site):
    b = Builder(settings(duration_ms=2000))
    b.add_scripted(walker([[0, 0, 0, 0, 0]]))
    assert b.add_scripted(walker([[0, -1, 0, 200, 0], [10, 1, 0, 200, 0]], end_ms=10)) == "agent 0"


@pytest.mark.parametrize("spec, says", [
    (walker([[0, 7, -70, 0, 0]], carries_ue=True, ue_mount_m=[0.2, 0, 1.3]), "mount too close"),
    ({"class": "car", "asset_id": "car_glass", "waypoints": [[0, 3, 30, 6, 90], [2000, 3, 42, 6, 90]]}, r"reaches 21\.6 km/h.*limit is 20 km/h.*up to 60"),
    ({"class": "car", "asset_id": "car_glass", "waypoints": [[0, 3, 30, 5, 90], [2000, 3, 40, 5, 90]], "speed_limit_kmh": 80}, "from 0 to 60, not 80"),
    (walker([[0, 0, 0, 1, 0]]), "two waypoints"), (walker([[0, 0, 0, 0, 0], [15, 0, 0, 0, 0]]), "waypoints must span"),
    (walker([[0, 0, 0, 0, 0]], start_ms=5), "multiples of 10"), ({**walker([[0, 0, 0, 0, 0]]), "class": "car"}, "wrong asset class")])
def test_descriptions_that_make_no_sense_are_refused(site, spec, says):
    with pytest.raises(ValueError, match=says):
        Builder(settings(duration_ms=2000)).add_scripted(spec)


def test_a_named_obstacle_that_is_missing_stops_the_generation(site):
    with pytest.raises(FileNotFoundError):
        Builder(settings(obstacles=["brick_wall", "coated_glass"]))


@pytest.fixture
def street(site):
    file = site / "channels/toy/worlds/street.yaml"
    file.write_text(yaml.safe_dump(settings(crowd=crowd())))
    generate(file)
    return file, GeneratedWorld(file.with_suffix("") / "data")


def test_a_crowd_has_the_people_it_was_asked_for(street):
    _, w = street
    kinds = [a["class"] for a in w.agents]
    km = (240 + 46) / 1000                                         # the street, and the side street inside the area
    assert {k: kinds.count(k) for k in ("pedestrian", "standing", "cyclist", "car")} == {
        "pedestrian": round(60 * km), "standing": round(15 * km), "cyclist": round(15 * km), "car": round(10 * km)}
    assert len(w.ues) == 4 and w.traj["present"][:, w.carrier].all() and w.meta["section"]["pedestrians"] == 6
    crossing, = [a for a in w.agents if a["route"] == "crossing"]
    speed = np.linalg.norm(w.traj["velocity"][:, crossing["id"]], axis=1)[w.traj["present"][:, crossing["id"]]]
    assert ((speed < 1e-8).sum() - 1) * 10 == crossing["wait_ms"]


def test_a_crowd_may_have_users_on_wheels(site):
    file = site / "channels/toy/worlds/wheels.yaml"
    file.write_text(yaml.safe_dump(settings(ue_mount_m=None, crowd=crowd(ue_counts={"section": 0, "standing": 1, "cyclist": 1, "car": 1}), duration_ms=8000, seed=4)
                                   | {"crowd": crowd(ue_counts={"section": 0, "standing": 1, "cyclist": 1, "car": 1}, crossings=0)}))
    generate(file)
    w = GeneratedWorld(file.with_suffix("") / "data")
    assert sorted(w.agents[k]["class"] for k in w.carrier) == ["car", "cyclist", "standing"] and w.traj["present"][:, w.carrier].all()


def test_no_two_bodies_of_a_crowd_come_closer_than_their_size(street):
    _, w = street
    t = np.arange(0, w.duration_ms, 7)                             # not the samples of the file
    s = w.pose(t)
    half = np.array([{"pedestrian": 0.1, "standing": 0.1, "cyclist": 0.28, "car": 0.88}[a["class"]] for a in w.agents])
    d = np.linalg.norm(s.position[:, :, None] - s.position[:, None], axis=-1)
    d[:, np.arange(len(half)), np.arange(len(half))] = np.inf
    d[~(s.present[:, :, None] & s.present[:, None])] = np.inf
    assert (d.min(0) > half[:, None] + half[None]).all()


def test_the_same_description_gives_the_same_world(street, tmp_path):
    file, _ = street
    generate(file, tmp_path / "again")
    for f in ("traj.npz", "agents.json"):
        assert (tmp_path / "again" / f).read_bytes() == (file.with_suffix("") / "data" / f).read_bytes()


def test_the_replay_page_holds_the_world_and_needs_no_network(street):
    file, w = street
    page = write_replay(file.with_suffix("") / "data")
    assert write_replay(file.with_suffix("") / "data") == page and page.name.startswith("street_")
    text = page.read_text(encoding="utf-8")
    held = json.loads(re.search(r"const D = (.*);", text)[1])
    assert held["duration"] == 20000 and len(held["agents"]) == len(w.agents) and held["trees"] == [list(TREE)]
    assert not re.search(r"(?i)\b(?:src|href)\s*=|\bfetch\s*\(|https?://|__DATA__", text)


@pytest.mark.skipif(not shutil.which("node"), reason="runs the page's own JavaScript with Node.js")
def test_the_replay_moves_the_bodies_as_the_simulation_does(street):
    file, w = street
    page = write_replay(file.with_suffix("") / "data").read_text(encoding="utf-8")
    agents = json.loads(re.search(r"const D = (.*);", page)[1])["agents"]
    times = sorted({*range(0, 20001, 337), 20000})
    program = page[page.index("function at("):page.index("function view(")] + (
        "const {agents, times} = JSON.parse(require('fs').readFileSync(0, 'utf8'));"
        "console.log(JSON.stringify(times.map(t => agents.map(a => at(a, t)))));")
    shown = json.loads(subprocess.run(["node", "-e", program], input=json.dumps({"agents": agents, "times": times}), text=True, capture_output=True, check=True).stdout)
    for t, frame in zip(times, shown):
        s = w.pose(t)
        assert [p is not None for p in frame] == s.present.tolist()
        assert np.allclose([p for p in frame if p is not None], np.c_[s.position[:, :2], s.yaw][s.present], atol=1e-8, rtol=0)


def test_a_world_or_a_body_may_have_a_higher_speed_limit(site):
    """The other rules stay: the lane must be long enough, and nobody is run over."""
    fast = lambda y, **more: {"class": "car", "asset_id": "saloon", "carries_ue": True, "at": [3, y], "heading_deg": 90, "speed_mps": 60 / 3.6, **more}
    plain = {k: v for k, v in settings(duration_ms=2000).items() if k != "ue_mount_m"}
    b = Builder(plain)
    with pytest.raises(ValueError, match="60.0 km/h"):
        b.add_scripted(fast(-60))
    assert b.add_scripted(fast(-60, speed_limit_kmh=60)) is None and b.agents[0]["speed_limit_kmh"] == 60
    b = Builder({**plain, "speed_limit_kmh": {"car": 60}})
    assert b.add_scripted(walker([[0, 3, -40, 0, 0]])) is None
    assert b.add_scripted(fast(-60)) == "agent 0" and b.add_scripted(fast(95)) == "modelled area" and b.add_scripted(fast(-35)) is None
    b.save(site / "world", {})
    w = GeneratedWorld(site / "world")
    ids, position, velocity, _ = w.ue_state(1005)
    assert velocity[0] == pytest.approx([0, 60 / 3.6, 0]) and position[0][1] == pytest.approx(-35 + 1.005 * 60 / 3.6 + w.mount[0][0], abs=1e-6)
    with pytest.raises(ValueError, match="from 0 to 60"):
        Builder({**plain, "speed_limit_kmh": {"car": 90}})


def test_a_crowd_may_drive_faster(site):
    file = site / "channels/toy/worlds/fast.yaml"
    speeds = {**crowd()["speeds"], "car": {"unit": "km/h", "mean": 55, "sd": 5, "cap": 60}}
    file.write_text(yaml.safe_dump(settings(ue_mount_m=None, duration_ms=2000, speed_limit_kmh={"car": 60}) | {"crowd": crowd(speeds=speeds, min_active_ms=1000, crossings=0)}))
    generate(file)
    w = GeneratedWorld(file.with_suffix("") / "data")
    assert max(a["cruise_mps"] for a in w.agents if a["class"] == "car") * 3.6 > 40
