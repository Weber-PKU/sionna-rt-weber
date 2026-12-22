"""Time steps other than 1 ms, the curves of a run, the chain pool and the shading of bodies: everything that needs no GPU and
no scene. Synthetic data, answers known."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(CODE), str(CODE / "tools")]
from rtlib import blockage, clock, exportspec as xs, jobspec as js, trackstore as ts  # noqa: E402
from rtlib.curves import CURVES, Curves, class_of, layer_gain  # noqa: E402
from rtlib.estimate import estimate  # noqa: E402
from rtlib.track import Pool, first_of_equal  # noqa: E402
from rtlib.trackrun import FORMAT, BlockWriter, TrackRun, save_chains  # noqa: E402

LAM = 299792458.0 / 3.5e9


# ------------------------------------------------------------------------------------------------ time
def test_steps_and_milliseconds():
    assert clock.solve_us({}) == 1000 and clock.solve_us({"solve_ms": 0.125}) == 125
    assert [clock.ms_of(k, 125) for k in (0, 1, 8, 12)] == [0, 0.125, 1, 1.5] and isinstance(clock.ms_of(8, 125), int)
    assert clock.step_of(1.5, 125) == 12 and clock.step_of(7, 1000) == 7
    with pytest.raises(ValueError, match="0.5 ms apart"):
        clock.step_of(1.25, 500)


@pytest.mark.parametrize("ms, ok", [(1, True), (0.5, True), (0.125, True), (2, True), (10, True), (3, False), (0.3, False), (0.01, False), (20, False)])
def test_a_solving_interval_divides_the_discovery_interval(ms, ok):
    bad = js.problems(js.new_tracked("a", "w", 0, 1000, {"version": "v"}, solve_ms=ms))
    assert (bad == []) is ok, bad


def test_advice_and_fit():
    job = lambda **k: js.new_tracked("a", "w", 0, 1000, {"version": "v"}, **k)
    assert js.advice(job()) == js.advice(job(solve_ms=5)) == [] and "discovery_ms 40" in js.advice(js.fit(job(discovery_ms=40)))[0]
    assert js.problems(job(discovery_ms=40)) and js.problems(js.fit(job(discovery_ms=40))) == [] and js.fit(job()) == job()
    a, b = estimate(job(), 8, 4), estimate(job(solve_ms=0.5), 8, 4)
    assert b["parts"]["solving them"] == pytest.approx(2 * a["parts"]["solving them"], rel=0.01) and b["parts"]["finding paths"] == a["parts"]["finding paths"]


def test_an_export_step_is_a_multiple_of_the_run_step():
    from test_export import INFO, LINKS, OBJECTS, STATIONS
    info = {**INFO, "time": {**INFO["time"], "solve_ms": 0.5}}
    plan = lambda **k: xs.plan(info, LINKS, STATIONS, OBJECTS, k)
    assert plan(t1_ms=2, step_ms=0.5).ticks == [0, 0.5, 1, 1.5, 2] and plan(t1_ms=2).ticks == [0, 1, 2]
    d = plan(step_ms=0.5, layout="dataset")
    assert d.ticks_per_episode == 2000 and d.summary()["step_ms"] == 0.5
    with pytest.raises(xs.ExportError, match="multiple of the 0.5 ms"):
        plan(step_ms=0.75)


# ------------------------------------------------------------------------------------------------ store and curves
def paths(rng, chains, tau0=1e-6):
    n = len(chains); k = rng.normal(size=(n, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True)
    a = (rng.normal(size=(n, 2, 2)) + 1j * rng.normal(size=(n, 2, 2))) * 1e-5
    return {"chain": np.asarray(chains), "a": a, "tau": tau0 + rng.uniform(0, 1e-6, n), "fd": rng.normal(size=n) * 50, "k_t": k, "k_r": k[:, [1, 2, 0]]}


def test_the_store_without_a_loop_equals_the_general_one():
    rng = np.random.default_rng(1); rows = [(t, c) for c in (5, 2, 9) for t in range(30) if (t // (c + 1)) % 2 == 0]; p = paths(rng, [c for _, c in rows])
    args = (np.array([t for t, _ in rows]), p["chain"], p["a"], p["tau"], p["fd"], p["k_t"], p["k_r"])
    fast, slow = ts.build(*args, knot_ms=1), ts.build(*args, knot_ms=1, keep=[2, 5, 9])
    for k in slow:
        assert np.array_equal(fast[k], slow[k]), k


def test_half_ms_run_round_trip_and_curves(tmp_path):
    """A run solved every 0.5 ms over two blocks: read back at each time, and its curves equal those of the paths written."""
    rng = np.random.default_rng(2); d = tmp_path; types = np.zeros((4, 3), np.uint8); types[1, 0] = 1; types[2, 0] = 8; types[3, :2] = 1
    w = lambda f, x: (d / f).write_text(json.dumps(x))
    w("links.json", [{"id": 0, "station": "S", "ue": 3, "tau_ref_s": 1e-6}]); w("stations.json", []); w("objects.json", {})
    w("run.json", {"format": FORMAT, "time": {"start_ms": 10, "stop_ms": 19, "block_ms": 5, "preview_ms": 5, "solve_ms": 0.5}})
    save_chains(d / "chains/S_pass1.npz", {"ue": np.full(4, 3), "types": types, "objects": -np.ones((4, 3)), "prims": -np.ones((4, 3)), "le": -np.ones(4),
                                          "found_indptr": np.arange(5), "found_ticks": np.full(4, 10)}, np.arange(2))
    truth = {}
    for b in (10, 15):
        bw = BlockWriter("S", b, b + 4.5)
        for k in range(2 * b, min(2 * b + 10, 39)):
            truth[k] = p = paths(rng, [c for c in range(4) if c == 0 or (k // (3 + c)) % 2])
            bw.add(1, np.zeros(len(p["chain"]), int), k, p)
        bw.write(d / "paths/S" / f"{b:07d}.npz", {0: 1e-6})
    R = TrackRun(d); C = Curves(1, 20, 19)
    for b in (10, 15):
        C.add(0, {1: R.link_store(0, 1, b)}, {1: class_of(types)}, 1e-6, 2 * b, min(2 * b + 9, 38))
    with pytest.raises(ValueError):
        R.paths_at(0, 10.25)
    before = None
    for k, p in truth.items():
        q = R.paths_at(0, clock.ms_of(k, 500), passes=(1,))
        assert np.array_equal(q["chain"], p["chain"]) and np.allclose(q["a"], p["a"], rtol=2e-3, atol=1e-12)
        pw = (np.abs(p["a"][:, :, 0]) ** 2).sum(1); tot = pw.sum(); i = k - 20; v = {n: C.values[n][0, i] for n in CURVES}
        ds = 1e9 * np.sqrt((pw * p["tau"] ** 2).sum() / tot - ((pw * p["tau"]).sum() / tot) ** 2)
        az = np.arctan2(p["k_r"][:, 1], p["k_r"][:, 0]); asa = np.degrees(np.sqrt(-2 * np.log(abs((pw * np.exp(1j * az)).sum()) / tot)))
        want = {"power_v": tot, "count": len(pw), "strongest": pw.max(), "delay_ns": ds, "asa_deg": asa, "los": pw[p["chain"] == 0].sum(),
                "diffraction": pw[p["chain"] == 2].sum(), "doppler_hz": np.abs(p["fd"])[pw >= 0.01 * pw.max()].max()}
        for n, x in want.items():
            assert v[n] == pytest.approx(x, rel=5e-3, abs=0.05 if n in ("asa_deg", "delay_ns") else 1e-15), (k, n)
        now = dict(zip(p["chain"].tolist(), pw))
        if before is not None:
            on = sum(x for c, x in now.items() if c not in before) / tot; off = sum(x for c, x in before.items() if c not in now) / sum(before.values())
            assert v["switched"] == pytest.approx(min(max(on, off), 1), rel=1e-2, abs=1e-6), k
        else:
            assert np.isnan(v["switched"])
        before = now


def test_layer_gain_is_the_largest_singular_value():
    rng = np.random.default_rng(0); H = rng.normal(size=(5, 14, 2, 16)) + 1j * rng.normal(size=(5, 14, 2, 16))
    assert np.allclose(layer_gain(H), (np.linalg.svd(H, compute_uv=False)[..., 0] ** 2).mean(-1))


# ------------------------------------------------------------------------------------------------ pool
def test_pool_and_equal_rows():
    rng = np.random.default_rng(4); p, seen = Pool(3), {}
    for tick in (0, 10, 10, 20):
        n = 3000; ch = {"types": rng.integers(0, 2, (n, 3)).astype(np.uint8), "objects": rng.integers(-1, 6, (n, 3)), "prims": rng.integers(0, 3, (n, 3)), "le": np.zeros(n, int)}
        ue = rng.integers(0, 3, n); idx = p.add(ue, ch, tick)
        for k, j in enumerate(idx):
            key = (ue[k], *ch["types"][k], *ch["objects"][k], *ch["prims"][k])
            assert seen.setdefault(key, [j, set()])[0] == j; seen[key][1].add(tick)
    a = p.arrays(); assert len(p) == len(seen) == len(a["ue"])
    for key, (j, ticks) in list(seen.items())[:500]:
        assert a["found_ticks"][a["found_indptr"][j]:a["found_indptr"][j + 1]].tolist() == sorted(ticks) and p.live()["last_ms"][j] == max(ticks)
        assert tuple(np.r_[a["ue"][j], a["types"][j], a["objects"][j], a["prims"][j]]) == key
    q = Pool.from_arrays(a); b = q.arrays()
    assert all(np.array_equal(a[k], b[k]) for k in a) and np.array_equal(q.live()["last_ms"], p.live()["last_ms"])
    K = rng.integers(0, 3, (500, 4)); first, of = first_of_equal(K)
    assert np.array_equal(K[first[of]], K) and len(first) == len(np.unique(K, axis=0)) and all((K[:f] != K[f]).any(1).all() for f in first)


# ------------------------------------------------------------------------------------------------ shading
def loss_db(points, count, at, yaw=0.0, box=(-.15, -.25, 0, .15, .25, 1.75)):
    pytest.importorskip("torch")
    return 20 * np.log10(blockage.shading(np.array(points, float), np.array(count), np.array([at], float), np.array([yaw]), np.array([box], float), LAM, "cpu"))


def test_knife_edge_limits():
    path, wall = [[[0, 0, 1.3], [50, 0, 1.3]]], (-.1, -1e3, -1e3, .1, 0, 1e3)
    assert loss_db(path, [1], (45, 0, 0), box=wall)[0] == pytest.approx(-6.02, abs=0.05)              # an edge on the path takes half the field
    assert loss_db(path, [1], (45, 100, 0), box=wall)[0] < -40 and abs(loss_db(path, [1], (45, -100, 0), box=wall)[0]) < 0.1     # deep shadow; well clear
    assert loss_db(path, [1], (45, 0, 0))[0] < loss_db(path, [1], (45, .5, 0))[0] < loss_db(path, [1], (45, 3, 0))[0] <= 0.01
    assert loss_db(path, [1], (50.3, 0, 0))[0] == 0                                                   # behind the user
    walk = np.array([loss_db(path, [1], (45, y, 0))[0] for y in np.arange(-2, 2, 0.01)])
    assert np.abs(np.diff(walk)).max() < 0.1 and np.allclose(walk, walk[::-1], atol=0.1)               # gradual, and the same from both sides


def test_only_the_leg_near_the_body_is_shaded():
    leg = [[[0, 0, 5], [20, 10, 3], [50, 0, 1.3]]]
    u = np.array([30, -10]) / np.hypot(30, 10); at = (*(np.array([50, 0]) - 4 * u), 0)
    c, n = blockage.corners(np.array([0, 0, 5.0]), np.array([[50, 0, 1.3]]), np.array([[[20, 10, 3], [9, 9, 9]]], float), np.array([[1, 0]]))
    assert n[0] == 2 and np.allclose(c[0, :3], leg[0])
    assert loss_db(leg, [2], at)[0] < -2 and loss_db([[[0, 0, 5], [20, 10, 3], [50, 0, 1.3]]], [1], at)[0] == 0


def test_a_crowd_equals_its_bodies_one_by_one():
    """Many paths and bodies at campus coordinates: the choice of near pairs loses less than 0.05 dB per body."""
    torch = pytest.importorskip("torch"); rng = np.random.default_rng(7); A, P = 40, 60
    at = np.c_[rng.uniform(300, 380, A), rng.uniform(-200, -120, A), np.zeros(A)]; yaw = rng.uniform(-3, 3, A)
    box = np.tile([-.15, -.25, 0, .15, .25, 1.75], (A, 1)); pts = np.stack([np.c_[rng.uniform(300, 380, P), rng.uniform(-200, -120, P), rng.uniform(1, 9, P)] for _ in range(4)], 1)
    at[:10, :2] = (pts[:10, 0, :2] + pts[:10, 1, :2]) / 2 + 0.2                                # ten of them stand on a path
    n = rng.integers(1, 4, P); all_ = blockage.shading(pts, n, at, yaw, box, LAM, "cpu")
    reach, blockage.REACH_M = blockage.REACH_M, 1e6
    try:
        full = blockage.shading(pts, n, at, yaw, box, LAM, "cpu")
        one = np.prod([blockage.shading(pts, n, at[[k]], yaw[[k]], box[[k]], LAM, "cpu") for k in range(A)], 0)
    finally:
        blockage.REACH_M = reach
    assert np.allclose(full, one, rtol=1e-9) and np.abs(20 * np.log10(all_ / full)).max() < 0.05 and full.min() < 0.8
