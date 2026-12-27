"""Users inside a building and outside, in one run: each gets what it would get alone (needs a GPU)."""
import json

import numpy as np
import pytest

from sionna.rt.sim.data.check import check_run
from sionna.rt.sim.data.jobspec import Job
from sionna.rt.sim.data.resolve import Resolver
from sionna.rt.sim.data.run import Run
from sionna.rt.sim.engine.run import FINISHED, run_job
from sionna.rt.sim.propagation.walls import Walls, wall_loss_db
from sionna.rt.sim.world.houses import Houses
from sionna.rt.sim.world.mesh import write_ply

pytestmark = pytest.mark.slow
INSIDE, OUTSIDE, UPSTAIRS = [14, 5, 1.5], [5, 12, 1.5], [16, -3, 7.5]
WAVELENGTH = 299792458 / 3.5e9
PASS1 = {"max_depth": 3, "samples_per_src": 4_000_000, "seed": 7}
PASS2 = {"max_depth": 2, "samples_per_src": 200_000, "seed": 7}


def box(x0, x1, y0, y1, z0, z1):
    v = np.array([[x, y, z] for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)], float)
    return v, np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1], [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    """A street between two houses, on a floor of concrete."""
    root = tmp_path_factory.mktemp("street")
    folder = root / "modeling/street/v01/rt/simple"
    folder.mkdir(parents=True)
    (v, f), (w, g) = box(10, 24, -20, 20, 0, 12), box(-22, -8, -20, 20, 0, 12)
    write_ply(folder / "brick_wall.ply", np.concatenate([v, w]), np.concatenate([f, g + 8]))
    write_ply(folder / "asphalt_road.ply", np.array([[-60, -60, 0], [60, -60, 0], [60, 60, 0], [-60, 60, 0]], float), np.array([[0, 1, 2], [0, 2, 3]]))
    shape = ('<bsdf type="itu-radio-material" id="mat-placeholder-{0}"><string name="type" value="concrete"/></bsdf><shape type="ply" id="mesh-street-{0}">'
             '<string name="filename" value="{0}.ply"/><boolean name="face_normals" value="true"/><ref id="mat-placeholder-{0}" name="bsdf"/></shape>')
    (folder / "street.xml").write_text(f'<scene version="2.1.0">{shape.format("brick_wall")}{shape.format("asphalt_road")}</scene>')
    (root / "modeling/street/v01/site.json").write_text(json.dumps({"wings": [["east", "", [[10, 24, -20, 20, 12]]], ["west", "", [[-22, -8, -20, 20, 12]]]]}))
    (root / "channels/street").mkdir(parents=True)
    (root / "channels/street/layout_v1.yaml").write_text("height_m: 8\naim_distance_m: 40\nbase_stations: [{name: A, position: [0, -30], azimuth_deg: 90}]\n")
    (root / ".rtsite").write_text(json.dumps({"site": "street", "scene": {"version": "v01"}}))
    return root


def fields(**more) -> dict:
    return {"name": "street", "site": "street", "scene": {"version": "v01"}, "stations": [{"name": "A", "position": [0, -30, 8], "azimuth_deg": 90, "downtilt_deg": 5}],
            "pass1": PASS1, "buildings": {"walls": {"east": "high_loss"}, "high_loss_share": 0}, **more}


def still(site, points, **more) -> Job:
    return Job(fields(points=points, **more), site)


def walks(site, *tracks, **more) -> Job:
    tracks = [{"ue": k, "start": a, "end": b, "speed": 20.0} for k, (a, b) in enumerate(tracks)]
    return Job(fields(world={"kind": "tracks", "tracks": tracks}, window={"start_ms": 0, "stop_ms": 40}, discovery_ms=10, lookahead_ms=20, preview_ms=20, block_ms=20,
                      diffuse_discovery_ms=20, **more), site)


def run(job, folder):
    assert not job.mistakes() and run_job(job, folder) == FINISHED
    return Run.open(folder)


def test_users_inside_and_outside_get_what_they_get_alone(site, tmp_path):
    more = {"pass2": PASS2}
    together = run(still(site, [INSIDE, OUTSIDE, UPSTAIRS], **more), tmp_path / "all")
    for k, place in enumerate((INSIDE, OUTSIDE, UPSTAIRS)):
        alone = run(still(site, [place], **more), tmp_path / f"only{k}")
        for number in (1, 2):
            a, b = (r.raw("A", number) for r in (together, alone))
            mine, own = a.valid[k], b.valid[0]
            assert mine.sum() == own.sum() > 0
            for name in ("tau", "k_r"):
                assert np.allclose(np.sort(getattr(a, name)[k][mine], 0), np.sort(getattr(b, name)[0][own], 0), atol=1e-6 if name == "k_r" else 1e-13)
            one, other = np.sort(a.path_power()[k][mine]), np.sort(b.path_power()[0][own])
            if number == 1:
                assert one == pytest.approx(other, rel=1e-4)
            else:                                                  # the weight of a mirror after a rough point is counted with rays of its own (LESSONS 89): sums of one job vary by 1 to 2 %
                assert np.isclose(one, other, rtol=1e-4).mean() > 0.99 and one.sum() == pytest.approx(other.sum(), rel=0.03)
    assert check_run(tmp_path / "all")["verdict"] == "pass"
    raw = together.raw("A", 1)                                     # nothing comes off the ground below the building
    low = (raw.vtx[2][..., 2] < 0.05) & (raw.vtx[2][..., 0] > 10.01) & (raw.vtx[2][..., 0] < 24)
    assert not (low & (raw.types[2][raw.vtx_idx[2]] != 0) & (raw.vtx_idx[2] >= 0)[:, None]).any() and (raw.path_power()[raw.valid] > 0).all()
    links = json.loads((tmp_path / "all/links.json").read_text())
    assert [(l.get("building"), l.get("floor"), l.get("walls")) for l in links] == [("east", 1, "high_loss"), (None, None, None), ("east", 3, "high_loss")]


def test_who_stands_outside_notices_nothing_of_the_houses_that_hold_users(site, tmp_path):
    job = still(site, [INSIDE, OUTSIDE])
    opened = run(job, tmp_path / "opened").raw("A", 1)
    plain = run(Job({k: v for k, v in {**job.fields, "points": [OUTSIDE]}.items() if k != "buildings"}, site), tmp_path / "plain").raw("A", 1)
    assert np.sort(opened.tau[1][opened.valid[1]]) == pytest.approx(np.sort(plain.tau[0][plain.valid[0]]), abs=1e-13)
    assert opened.path_power()[1].sum() == pytest.approx(plain.path_power()[0].sum(), rel=1e-4)


def test_the_direct_path_loses_what_the_standard_says(site, tmp_path):
    raw = run(still(site, [INSIDE]), tmp_path / "run").raw("A", 1)
    first = np.argmin(np.where(raw.valid[0], raw.tau[0], 1))
    way = np.array(INSIDE) - [0, -30, 8]
    room = Walls(Houses.of_outlines([["east", "", [[10, 24, -20, 20, 12]]]], walls={"east": "high_loss"}), 3.5e9).of_the_room(0, np.array([INSIDE]))[0]
    free = 2 * (WAVELENGTH / (4 * np.pi * np.linalg.norm(way))) ** 2
    assert 10 * np.log10(free / raw.path_power()[0, first]) == pytest.approx(wall_loss_db("high_loss", 3.5e9) + 0.5 * (14 - 10) + room, abs=0.02)


def test_a_moving_run_opens_the_house_of_each_user_at_every_instant(site, tmp_path):
    """One user walks inside, one in the street, and one through the wall. Solved again from the run's folder, all is as it was."""
    inside, outside, enters = ([14, 5, 1.5], [14, 5.8, 1.5]), ([5, 12, 1.5], [5, 12.8, 1.5]), ([9.79, 0, 1.5], [10.59, 0, 1.5])
    all_three = run(walks(site, inside, outside, enters, pass2=PASS2), tmp_path / "all")
    for k, track in enumerate((inside, outside)):
        alone = run(walks(site, track, pass2=PASS2), tmp_path / f"only{k}")
        for t in (0, 17, 40):
            a, b = (r.store.paths_at(link, t, passes=(1,)) for r, link in ((all_three, k), (alone, 0)))
            assert len(a["tau"]) == len(b["tau"]) > 0 and np.sort(a["tau"]) == pytest.approx(np.sort(b["tau"]), abs=1e-13)
            assert (np.abs(a["a"]) ** 2).sum() == pytest.approx((np.abs(b["a"]) ** 2).sum(), rel=1e-3)
    power = np.array([10 * np.log10((np.abs(all_three.store.paths_at(2, t, passes=(1,))["a"]) ** 2).sum()) for t in range(0, 41)])
    step = np.diff(power)
    assert np.argmin(step) == 10 and step[10] < -20 and np.abs(np.delete(step, 10)).max() < 3    # it is through the wall between 10 and 11 ms
    again = Resolver(all_three)
    for t in (5, 30):
        for link in range(3):
            stored = all_three.store.paths_at(link, t, passes=(1,))
            solved = again.solve("A", 1, stored["chain"], t)
            order = np.argsort(solved["chain"]), np.argsort(stored["chain"])
            assert np.array_equal(solved["chain"][order[0]], stored["chain"][order[1]])
            assert np.allclose(solved["a"][order[0]], stored["a"][order[1]], rtol=2e-3, atol=1e-3 * np.abs(stored["a"]).max())
    assert check_run(tmp_path / "all")["verdict"] == "pass"


def test_two_cards_give_what_one_gives_for_users_inside_and_outside(site, tmp_path):
    """Bit for bit, with launches from the stations and from the users, once both runs have the same launches (replay.py)."""
    import replay
    from test_crew import same, two
    job = walks(site, ([14, 5, 1.5], [14, 5.8, 1.5]), ([5, 12, 1.5], [5, 12.8, 1.5]), ([9.79, 0, 1.5], [10.59, 0, 1.5]), pass2=PASS2, launch_max=2)
    assert job["user_launches"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("RT_SITE_ROOT", str(site))
        replay.use(tmp_path / "launches", patch)
        assert run_job(job, tmp_path / "one") == run_job(job, tmp_path / "two", two()) == FINISHED
    same(tmp_path / "one", tmp_path / "two")


def test_launches_from_users_inside_find_what_the_stations_find(site):
    """The building of the user is out of the scene for them as well: chains turned round are those of the station, with its field."""
    from sionna.rt.sim.data.tracing import TraceConfig
    from sionna.rt.sim.engine.chains import launched_chains
    from sionna.rt.sim.engine.from_users import chains_per_station
    from sionna.rt.sim.engine.launch import Launcher
    from sionna.rt.sim.engine.passes import TracePass
    from sionna.rt.sim.engine.stage import Stage
    stage = Stage.of_job(walks(site, (INSIDE, INSIDE), (OUTSIDE, OUTSIDE)))
    trace = TracePass(1, TraceConfig(**PASS1))
    launcher, users = Launcher(stage.scene, trace.trace), stage.users(0)
    from_station = launched_chains(stage, launcher, trace, stage.stations[0], users, 7)[0]
    for row in (0, 1):
        from_user, = chains_per_station(stage, launcher, trace, users.part(slice(row, row + 1)), 7)
        mine = from_station["ue"] == users.ids[row]
        strong = lambda f, m: {(*t, *p, int(e)): w for t, p, e, w in zip(f["types"][m].tolist(), f["prims"][m].tolist(), f["le"][m], f["power"][m]) if w > 1e-3 * f["power"][m].sum()}
        a, b = strong(from_station, mine), strong(from_user, np.ones(len(from_user["ue"]), bool))
        assert len(a.keys() & b.keys()) >= 0.8 * len(a) > 0
        assert all(a[k] == pytest.approx(b[k], rel=1e-3) for k in a.keys() & b.keys())


def test_a_trial_opens_the_building_whatever_was_asked_before(site, tmp_path, monkeypatch):
    """The user walks from the street into the house. A trial that was outside comes first, and one outside its own window."""
    from sionna.rt.sim.engine.trial import Trials
    monkeypatch.setenv("RT_SITE_ROOT", str(site))
    world = {"kind": "tracks", "tracks": [{"ue": 0, "start": [7, 3, 1.5], "end": [15, 3, 1.5], "speed": 20.0}]}
    at = lambda start, stop: Job(fields(world=world, window={"start_ms": start, "stop_ms": stop}, discovery_ms=10, lookahead_ms=20, preview_ms=20, block_ms=20, diffuse_discovery_ms=20), site).fields
    gain = lambda trials, job, t: Run.open(answer["run"]).figures(0)["path_gain_db"] if (answer := trials.answer({"id": 1, "job": job, "t_ms": t, "rays": 1_000_000, "links": [["A", 0]]}))["ok"] else answer
    warm = Trials(tmp_path / "warm")
    outside = gain(warm, at(0, 40), 0)
    inside = gain(warm, at(200, 240), 220)
    assert outside - inside > 20 and inside == pytest.approx(gain(Trials(tmp_path / "fresh"), at(200, 240), 220), abs=0.2)
    assert inside == pytest.approx(gain(warm, at(0, 40), 220), abs=0.2)
