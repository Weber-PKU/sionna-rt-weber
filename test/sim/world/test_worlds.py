"""Who is where: still users, straight tracks, and generated worlds at any time."""
import json

import numpy as np
import pytest
import yaml

from conftest import settings
from sionna.rt.sim.world.gen.generate import generate
from sionna.rt.sim.world.generated import world_data
from sionna.rt.sim.data.users import random_orientation
from sionna.rt.sim.world.world import StaticWorld, load_world


def test_still_users_come_from_a_probes_file(site):
    probes = [{"id": k, "station": "AB"[k % 2], "position": [k, 0, 1.5], "ue_seed": 40 + k} for k in range(6)]
    (site / "probes.json").write_text(json.dumps({"probes": probes}))
    w = load_world({"kind": "static", "probes": "probes.json", "station": "B", "limit": 2})
    ids, position, velocity, orientation = w.ue_state(12.5)
    assert ids == [0, 1] and position[:, 0].tolist() == [1, 3] and not velocity.any()
    assert np.array_equal(orientation[1], random_orientation(43)) and [u["probe"] for u in w.describe()["ues"]] == [1, 3]
    assert load_world({"kind": "static", "probes": "probes.json", "ids": [2, 5]}).ue_state(0)[1][:, 0].tolist() == [2, 5]
    assert w.agent_parts() == [] and w.pose(0) is None
    with pytest.raises(ValueError, match="heading"):
        StaticWorld(probes, "heading")


def test_a_user_on_a_track_waits_walks_and_waits():
    w = load_world({"kind": "tracks", "ue_orientation": "heading", "tracks": [{"ue": 3, "start": [0, 0, 1], "end": [0, 2, 1], "speed": 2, "t0_ms": 100}]})
    at = {t: w.ue_state(t) for t in (50, 100, 600.5, 1100, 5000)}
    assert [at[t][1][0, 1] for t in at] == pytest.approx([0, 0, 1.001, 2, 2])
    assert [at[t][2][0, 1] for t in at] == [0, 2, 2, 0, 0] and at[50][3][0, 0] == pytest.approx(np.pi / 2)


def test_an_unknown_kind_is_refused():
    with pytest.raises(ValueError, match="unknown world"):
        load_world({"kind": "flying"})


def scripted_turn(site):
    """A walker with a phone turns left within a second, present from 500 to 1500 ms of 2 s."""
    walker = {"class": "pedestrian", "asset_id": "adult", "carries_ue": True, "start_ms": 500, "end_ms": 1500,
              "waypoints": [[0, 7, -80, 1, 90], [1000, 7.65, -79.35, 1, 0]]}
    (site / "channels/toy/worlds/turn.yaml").write_text(yaml.safe_dump(settings(duration_ms=2000, scripted=[walker])))
    generate(site / "channels/toy/worlds/turn.yaml")
    return load_world({"kind": "generated", "id": "turn"})


def test_a_generated_world_is_smooth_between_its_samples(site):
    w = scripted_turn(site)
    t, h = np.arange(501, 1499, 7) + 0.3, 0.5
    slope = (w.pose(t + h).position - w.pose(t - h).position) / (2 * h * 1e-3)
    assert np.abs(slope - w.pose(t).velocity).max() < 2e-6
    phone = lambda t_ms: w.ue_state(t_ms)[1][0]                      # it also moves because its carrier turns
    for at in t[::10]:
        assert (phone(at + h) - phone(at - h)) / (2 * h * 1e-3) == pytest.approx(w.ue_state(at)[2][0], abs=2e-6)
    heading = load_world({"kind": "generated", "id": "turn", "ue_orientation": "heading"})
    assert heading.ue_state(900.5)[3][0, 0] == w.pose(900.5).yaw[0] and np.array_equal(w.ue_state(700)[3][0], random_orientation(0))


def test_users_come_and_go_with_their_carrier(site):
    w = scripted_turn(site)
    assert [w.ue_state(t)[0] for t in (499, 499.9, 500, 1500, 1500.1)] == [[], [], [0], [0], []]
    with pytest.raises(ValueError, match="within the world"):
        w.pose(2001)
    with pytest.raises(ValueError, match="orientation"):
        load_world({"kind": "generated", "id": "turn", "ue_orientation": "up"})


def test_what_a_run_records_about_a_generated_world(site):
    w = scripted_turn(site)
    user, = w.describe()["ues"]
    assert user["carrier"] == 0 and w.describe()["agents"][0]["class"] == "pedestrian"
    part, = w.agent_parts()                                        # a site without bodies of its own uses the library's
    assert part["name"] == "agent0__body" and part["ply"].endswith("body.ply") and world_data("turn").is_dir()
