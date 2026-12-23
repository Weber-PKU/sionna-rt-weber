"""Run.open: what was written is what is read, whatever the format, and the channel is the sum over the paths."""
import json

import numpy as np
import pytest
from small_runs import CARRIER, PANEL, moving_run, still_run

from sionna.rt.sim.data.channel import prb_centres, rbg_centres
from sionna.rt.sim.data.run import MovingRun, Paths, Run, StillRun
from sionna.rt.sim.data.users import Trajectories, Users, users_of_run
from sionna.rt.sim.world.world import TrackWorld


def test_a_still_run_gives_back_its_paths(tmp_path):
    raw = still_run(tmp_path / "s")
    run = Run.open(tmp_path / "s")
    assert isinstance(run, StillRun) and run.passes == (1, 2) and run.times_ms.tolist() == [0] and not run.moving
    assert [(l["station"], l["ue"]) for l in run.links[:3]] == [("A", 0), ("B", 0), ("A", 1)]
    for user, link in enumerate((1, 11, 21)):                                   # station B
        r, p = raw["B", 1], run.paths(link)
        v = r.valid[user]
        assert len(p) == v.sum() and np.array_equal(p.a, r.a[user][:, :, v].transpose(2, 0, 1)) and np.array_equal(p.types, r.types[user, v])
        assert np.allclose(p.points, r.vertices[user, v]) and np.array_equal(p.objects, r.objects[user, v]) and set(p.number) == {1}
        d = run.paths(link, passes=(2,))                                        # packed: sorted by delay, 5 paths with points
        order = np.argsort(r2 := raw["B", 2].tau[user][w := raw["B", 2].valid[user]])
        assert np.allclose(d.tau, r2[order], atol=1e-13) and np.allclose(d.a, raw["B", 2].a[user][:, :, w].transpose(2, 0, 1)[order], rtol=2e-3)
        assert (~np.isnan(d.points[:, 0, 0])).sum() == min(5, w.sum())
    with pytest.raises(ValueError, match="time 0 only"):
        run.paths(0, 5)
    with pytest.raises(ValueError, match="different ports"):
        run.paths(0, passes=(1, 2))
    with pytest.raises(KeyError, match="no link 7"):
        run.paths(7)


@pytest.mark.parametrize("solve_ms", [1, 0.5])
def test_a_moving_run_gives_back_its_paths(tmp_path, solve_ms):
    truth = moving_run(tmp_path / "m", solve_ms=solve_ms)
    run = Run.open(tmp_path / "m")
    assert isinstance(run, MovingRun) and len(run.times_ms) == 19 / solve_ms + 1 and run.passes == (1, 2)
    for (station, t), (chain, a, tau, fd, k_t, k_r) in truth.items():
        for ue in (0, 1):
            p, m = run.paths(2 * ue + "AB".index(station), t), chain % 2 == ue
            order = np.argsort(p.chain)
            assert np.array_equal(p.chain[order], chain[m]) and np.allclose(p.a[order], a[m], rtol=2e-3, atol=1e-12)
            assert np.allclose(p.tau[order], tau[m], atol=1e-14) and np.allclose(p.doppler[order], fd[m], atol=0.006)
            assert np.allclose(p.k_r[order], k_r[m], atol=1e-4)
    with pytest.raises(ValueError, match="between two solutions"):
        run.paths(0, 100.3)
    assert np.array_equal(run.paths(0, 104, passes=(2,)).a, run.paths(0, 100, passes=(2,)).a)       # the preview nearest in time


def test_the_channel_is_the_sum_over_the_paths(tmp_path):
    """Isotropic V antennas: the formula written out. The panel: element 1 stands below element 0."""
    moving_run(tmp_path / "m")
    run = Run.open(tmp_path / "m")
    p, f = run.paths(1, 107), np.array([-1e6, 0.0, 2e6])
    one = {"num_rows": 1, "num_cols": 1, "pattern": "iso", "polarization": "V"}
    upright = dict(bs_orientation=[0, 0, 0], ue_orientation=[0, 0, 0], passes=(1,))
    H = run.channel(1, 107, bs=one, ue=one, freq=f, **upright)
    want = (p.a[:, 0, 0, None] * np.exp(-2j * np.pi * (CARRIER + f) * p.tau[:, None])).sum(0)
    assert H.shape == (3, 1, 1) and np.allclose(H[:, 0, 0], want, rtol=1e-5)
    two = run.channel(1, 107, bs={**one, "num_rows": 2}, ue=one, freq=f, **upright)
    below = (p.a[:, 0, 0, None] * np.exp(-2j * np.pi * (CARRIER + f) * p.tau[:, None]) * np.exp(-1j * np.pi * p.k_t[:, 2:] * 0.5)).sum(0)
    assert np.allclose(two[:, 0, 1], below, rtol=1e-5)
    assert run.channel(1, [105, 107], freq="prb").shape == (2, 20, 2, 16) and np.array_equal(run.channel(1, [105, 107])[1], run.channel(1, 107))
    assert np.allclose(run.channel(1, 107), run.channel(1, 107, passes=(1,)) + run.channel(1, 107, passes=(2,)), atol=1e-12)


@pytest.mark.parametrize("device", ["cpu"])
def test_numpy_and_torch_agree(tmp_path, device):
    pytest.importorskip("torch")
    still_run(tmp_path / "s")
    run = Run.open(tmp_path / "s")
    x, y = run.channel(11), run.channel(11, device=device)
    assert np.abs(x - y).max() < 1e-6 * np.abs(x).max()


def test_stored_diffuse_paths_hold_for_one_antenna(tmp_path):
    still_run(tmp_path / "s")
    run = Run.open(tmp_path / "s")
    with pytest.raises(ValueError, match="cross-polarised station only"):
        run.channel(0, bs={"polarization": "V"})
    with pytest.raises(ValueError, match="own orientation"):
        run.channel(0, bs_orientation=[0.5, 0.1, 0])
    assert run.channel(0, bs={"polarization": "V"}, passes=(1, 3)).shape == (5, 2, PANEL.num_rows * PANEL.num_cols)


def test_delays_from_the_straight_distance(tmp_path):
    still_run(tmp_path / "s")
    run = Run.open(tmp_path / "s")
    straight = np.linalg.norm(np.array([0, 0, 10]) - [5, 3, 1.5]) / 299792458.0
    f = np.array([0.0, 1e6])
    late, los = run.channel(10, freq=f, passes=(1,)), run.channel(10, freq=f, passes=(1,), tau_ref="los")
    assert np.allclose(late, los * np.exp(-2j * np.pi * (CARRIER + f) * straight)[:, None, None], rtol=1e-4)


def test_users_of_a_moving_run(tmp_path):
    moving_run(tmp_path / "m")
    run = Run.open(tmp_path / "m")
    u = run.users(104.5)
    assert u.ids == [0, 1] and u.row(2) is None                                 # user 2 is no link of the run
    walk = np.array([5 + 0.1045, 0.5 * 0.1045, 1.3])
    ahead = 0.3 * np.array([1, 0.5]) / np.hypot(1, 0.5)
    assert np.allclose(u.position[0], walk + [*ahead, 0]) and np.allclose(u.velocity[0], [1, 0.5, 0])
    world = Trajectories(tmp_path / "m" / "world")
    assert world.users(105).ids == [0, 1] and world.users(100).ids == [0, 1, 2]
    assert np.allclose(Trajectories(tmp_path / "m" / "world", "heading").users(0).orientation[1], [-np.pi / 2, 0, 0])


@pytest.mark.parametrize("policy", ["random", "heading"])
def test_a_run_reads_back_users_on_straight_tracks(tmp_path, policy):
    world = TrackWorld([{"ue": 3, "start": [0, 0, 1], "end": [0, 2, 1], "speed": 2, "t0_ms": 100}, {"ue": 1, "start": [4, 0, 1], "end": [1, 4, 1], "speed": 1.5}], policy)
    (tmp_path / "world.json").write_text(json.dumps(world.describe()))
    users = users_of_run(tmp_path, policy)
    for t in (0, 100, 600.25, 1100, 4000):                                      # before, during and after the walks
        ids, *state = world.ue_state(t)
        got = users(t)
        assert got.ids == ids == [1, 3] and all(np.array_equal(a, b) for a, b in zip((got.position, got.velocity, got.orientation), state))


def test_a_user_who_has_left_has_no_diffuse_paths(tmp_path, monkeypatch):
    """The nearest preview is of a time at which the user was still there."""
    moving_run(tmp_path / "m")
    run = Run.open(tmp_path / "m")
    everybody = run._users
    monkeypatch.setitem(run.__dict__, "_users", lambda t: everybody(t) if t <= 101 else Users([0], *(getattr(everybody(t), k)[:1] for k in ("position", "velocity", "orientation"))))
    assert len(run.paths(2, 101, passes=(2,))) and not len(run.paths(2, 102, passes=(2,))) and len(run.paths(0, 102, passes=(2,)))
    assert run.channel(2, 101, passes=(2,)).any() and not run.channel(2, 102, passes=(2,)).any()


def test_an_unknown_reference_of_delays_is_refused(tmp_path):
    still_run(tmp_path / "s")
    with pytest.raises(ValueError, match="tau_ref must be absolute or los, not 'absolut'"):
        Run.open(tmp_path / "s").channel(0, tau_ref="absolut")


def test_passes_with_other_axes_are_not_joined(tmp_path):
    """A station whose diffuse pass was traced with V and H as the others, but tilted."""
    still_run(tmp_path / "s")
    stations = json.loads((tmp_path / "s/stations.json").read_text())
    for s in stations:
        s["traced_ports"]["pass2"] = s["traced_ports"]["pass1"]
    (tmp_path / "s/stations.json").write_text(json.dumps(stations))
    with pytest.raises(ValueError, match="turned differently"):
        Run.open(tmp_path / "s").paths(0, passes=(1, 2))
    for s in stations:
        s["traced_orientation"] = {"pass1": [0, 0, 0], "pass2": [0, 0, 0]}
    (tmp_path / "s/stations.json").write_text(json.dumps(stations))
    run = Run.open(tmp_path / "s")
    assert len(run.paths(0, passes=(1, 2))) == len(run.paths(0, passes=(1,))) + len(run.paths(0, passes=(2,)))


def test_an_unknown_format_is_named(tmp_path):
    (tmp_path / "run.json").write_text('{"format": "other/1", "name": "x"}')
    with pytest.raises(ValueError, match="other/1.*this version reads sionna.rt.sim/still/1 and sionna.rt.sim/moving/1 only"):
        Run.open(tmp_path)
    with pytest.raises(FileNotFoundError, match="no run.json"):
        Run.open(tmp_path / "nothing")


def test_joined_tables_pad_their_depth():
    a, b = Paths.none(2, 2), Paths.none(2, 5)
    assert Paths.join([a, b]).types.shape == (0, 5) and Paths.join([a, b]).points is None


def test_frequency_grid():
    f = prb_centres(106, 15e3)
    assert len(f) == 106 and np.allclose(np.diff(f), 180e3) and np.isclose(f[0], -9457.5e3)
    g = rbg_centres(106, 15e3, 8)
    assert len(g) == 14 and np.isclose(g[0], f[:8].mean()) and np.isclose(g[-1], f[104:].mean())
