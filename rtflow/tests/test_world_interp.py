"""CPU tests of rtlib.interp on exact synthetic paths (no ray tracing).

A station at 10 m and a UE at 1.5 m moving along a street; three paths by the image method: line of sight, the
ground reflection and a wall reflection. Delays, Doppler shifts, directions and interaction points are exact at
every time, so the interpolation can be compared with the truth at every ms.
Run from campus_rt: python -s -m pytest -q tests/test_world_interp.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # run the tests from inside a site folder (.rtsite)
from rtlib.interp import LinkSnap, checks, interpolate, match, scalar_cfr  # noqa: E402

FC = 3.5e9
C = 299792458.0
LAM = C / FC
TX = np.array([0.0, 0.0, 10.0])
FREQS = np.linspace(-9e6, 9e6, 14)
GAMMA = {"ground": -0.5 + 0.1j, "wall": 0.7 * np.exp(0.3j)}


def mirror(p, plane):
    q = p.copy()
    if plane == "ground":
        q[2] = -q[2]
    else:
        q[0] = 2 * 40.0 - q[0]
    return q


def exact(rx, v, t, drop=()):
    """LinkSnap of the three paths at time t (rx, v: UE position at t and velocity)."""
    rows = []
    for name in ("los", "ground", "wall"):
        if name in drop:
            continue
        src = TX if name == "los" else mirror(TX, name)
        dvec = rx - src; dist = np.linalg.norm(dvec)
        tau = dist / C
        fd = -FC * (v @ dvec / dist) / C
        g = 1.0 if name == "los" else GAMMA[name]
        a = np.full((1, 1), g * LAM / (4 * np.pi * dist), complex)
        if name == "los":
            vert, ty, ob, kt = np.zeros((1, 3)), [0], [-1], dvec / dist
        else:
            if name == "ground":
                s = src[2] / (src[2] - rx[2])
            else:
                s = (src[0] - 40.0) / (src[0] - rx[0])
            x = src + s * (rx - src)
            vert, ty, ob = x[None], [1], [3 if name == "ground" else 5]
            kt = (x - TX) / np.linalg.norm(x - TX)
        rows.append((a, tau, kt, -dvec / dist, fd, ty, ob, vert))
    a, tau, kt, kr, fd, ty, ob, vert = map(np.array, zip(*rows))
    return LinkSnap(t, a, tau, kt, kr, fd, ty.astype(np.uint8), ob, vert, None)


def track(v, t0, t1, step_ms=1, drop_at_end=()):
    start = np.array([30.0, -5.0, 1.5])
    times = np.arange(t0, t1 + 1e-9, step_ms * 1e-3)
    truth = [exact(start + v * t, v, t) for t in times]
    s0 = exact(start + v * t0, v, t0); s1 = exact(start + v * t1, v, t1, drop=drop_at_end)
    return s0, s1, times, truth


def nmse_db(H, Ht):
    return 10 * np.log10(np.sum(np.abs(H - Ht) ** 2, 1) / np.sum(np.abs(Ht) ** 2, 1))


def run(v, method, dt=0.1):
    s0, s1, times, truth = track(v, 0.0, dt)
    p = interpolate(s0, s1, times, method, FC)
    H = scalar_cfr(p["a"], p["tau"], FREQS, FC)
    Ht = np.concatenate([scalar_cfr(x.a[None], x.tau[None], FREQS, FC) for x in truth])
    return nmse_db(H, Ht)[1:-1]


def test_hermite_matches_truth_at_walking_and_cycling_speed():
    for v in (np.array([0.0, 1.34, 0.0]), np.array([0.0, 6.0, 0.0])):
        e = run(v, "hermite")
        assert e.max() < -40, (v, e.max())


def test_baselines_are_worse_for_cyclists():
    v = np.array([0.0, 6.0, 0.0])
    eh, el, ec = run(v, "hermite").max(), run(v, "linear").max(), run(v, "crossfade").max()
    assert eh < el and eh < ec, (eh, el, ec)


def test_endpoints_exact_for_every_method():
    v = np.array([0.0, 6.0, 0.0])
    s0, s1, times, truth = track(v, 0.0, 0.1)
    for m in ("hermite", "linear", "crossfade"):
        p = interpolate(s0, s1, np.array([0.0, 0.1]), m, FC)
        H = scalar_cfr(p["a"], p["tau"], FREQS, FC)
        for k, s in enumerate((s0, s1)):
            Ht = scalar_cfr(s.a[None], s.tau[None], FREQS, FC)[0]
            assert np.abs(H[k] - Ht).max() < 1e-9 * np.abs(Ht).max(), m


def test_matching_ignores_order_and_reports_unpaired():
    v = np.array([0.0, 1.34, 0.0])
    s0, s1, _, _ = track(v, 0.0, 0.1, drop_at_end=("wall",))
    perm = np.array([1, 0])                                              # s1 holds los, ground: reverse them
    for f in ("a", "tau", "k_t", "k_r", "fd", "types", "objects", "vertices"):
        setattr(s1, f, getattr(s1, f)[perm])
    i0, i1 = match(s0, s1, fc=FC)
    assert sorted(zip(i0.tolist(), i1.tolist())) == [(0, 1), (1, 0)]
    c = checks(s0, s1, i0, i1, FC)
    assert c["pairs"] == 2 and c["unpaired_share_1"] == 0.0 and 0 < c["unpaired_share_0"] < 1
    assert c["eps_abs_max"] < 0.05


def test_diffuse_pairs_on_keys_only():
    v = np.array([0.0, 1.34, 0.0])
    s0, s1, _, _ = track(v, 0.0, 0.1)
    for s in (s0, s1):
        s.types = np.array([[2], [2], [2]], np.uint8)
    s0.key = np.array([11, 12, 13], np.uint64); s1.key = np.array([13, 12, 12], np.uint64)   # 12 twice: ambiguous
    i0, i1 = match(s0, s1, fc=FC)
    assert list(zip(i0.tolist(), i1.tolist())) == [(2, 0)]


def test_sign_flip_is_an_event():
    """A coefficient that changes sign between snapshots (a diffraction coefficient where a geometrical-optics path
    appears or vanishes) is not paired."""
    v = np.array([0.0, 1.34, 0.0])
    s0, s1, _, _ = track(v, 0.0, 0.1)
    s1.a = s1.a.copy(); s1.a[1] *= -1                                     # the ground reflection flips sign
    i0, i1 = match(s0, s1, fc=FC)
    assert 1 not in i0.tolist() and {0, 2} <= set(i0.tolist())
