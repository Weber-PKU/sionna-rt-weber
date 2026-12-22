"""Test T0 of WORLD_PLAN.md: pack format 2 and Doppler-preserving synthesis (no ray tracing).

Run from campus_rt: python -s -m pytest -q tests/test_world_t0.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

CODE = Path(__file__).resolve().parents[1]          # rtflow/
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # run the tests from inside a site folder (.rtsite)
from rtlib.pathpack import scatter_keys  # noqa: E402
from rtlib.rawpaths import DIFFUSE, SPECULAR, RawPaths  # noqa: E402

EX = ROOT.parent / "rt_projects" / "static_32" / "runs" / "campus_pku" / "static_32" / "raw"


def synthetic(n=3, P=40, d=3, seed=0, max_obj=400):
    """A random diffuse-like RawPaths with large object ids, moving-object Doppler and full interaction points."""
    rng = np.random.default_rng(seed)
    valid = rng.random((n, P)) < 0.8
    a = (rng.normal(size=(n, 2, 1, P)) + 1j * rng.normal(size=(n, 2, 1, P))) * 10 ** rng.uniform(-6, -3, (n, 1, 1, P))
    tau = rng.uniform(1e-7, 2e-6, (n, P))
    kt = rng.normal(size=(n, P, 3)); kt /= np.linalg.norm(kt, axis=-1, keepdims=True)
    kr = rng.normal(size=(n, P, 3)); kr /= np.linalg.norm(kr, axis=-1, keepdims=True)
    fd = rng.uniform(-190, 190, (n, P))
    depth = rng.integers(1, d + 1, (n, P))
    types = np.where(np.arange(d)[None, None] < depth[..., None], SPECULAR, 0).astype(np.uint8)
    types[np.arange(n)[:, None], np.arange(P)[None], depth - 1] = DIFFUSE
    objects = np.where(types > 0, rng.integers(0, max_obj, (n, P, d)), -1).astype(np.int32)
    vertices = np.where((types > 0)[..., None], rng.uniform(-200, 200, (n, P, d, 3)), 0).astype(np.float32)
    valid_b = valid[:, None, None, :]
    return RawPaths(np.where(valid_b, a, 0).astype(np.complex64), np.where(valid, tau, 0).astype(np.float32),
                    kt.astype(np.float32), kr.astype(np.float32), np.where(valid, fd, 0).astype(np.float32),
                    types, valid, {"frequency_hz": 3.5e9}, None, objects, vertices)


def test_pack2_round_trip(tmp_path):
    raw = synthetic()
    raw.save(tmp_path / "p2", pack="compact", pack_version=2)
    back = RawPaths.load(tmp_path / "p2")
    for i in range(raw.num_rx):
        v = np.nonzero(raw.valid[i])[0]
        o = np.argsort(raw.tau[i, v], kind="stable")
        j = v[o]
        m = int(raw.valid[i].sum())
        assert back.valid[i, :m].all() and not back.valid[i, m:].any()
        np.testing.assert_allclose(back.tau[i, :m], raw.tau[i, j], rtol=0, atol=2e-13)
        step = 190 / 32000
        assert np.abs(back.doppler[i, :m] - raw.doppler[i, j]).max() <= step / 2 + 1e-6      # moving-object Doppler kept
        np.testing.assert_array_equal(back.objects[i, :m], raw.objects[i, j])                 # ids above 254 kept
        rel = np.abs(back.a[i][..., :m] - raw.a[i][..., j]) / np.abs(raw.a[i]).max()
        assert rel.max() < 1e-3
        want = scatter_keys(raw.types[i, j], raw.objects[i, j], raw.vertices[i, j])
        np.testing.assert_array_equal(back.scatter_key[i, :m], want)
    assert back.meta["pack"]["format"] == 2


def test_pack2_keys_follow_masking_and_repack(tmp_path):
    raw = synthetic(seed=1)
    raw.save(tmp_path / "a", pack="compact", pack_version=2)
    back = RawPaths.load(tmp_path / "a")
    keep = back.valid & (np.arange(back.num_paths)[None] % 2 == 0)
    sub = back.masked(keep)
    for i in range(sub.num_rx):
        cols = np.nonzero(back.valid.any(0) & keep.any(0))[0]
        assert set(sub.scatter_key[i][sub.valid[i]]) == set(back.scatter_key[i, cols][keep[i, cols]])
    back.save(tmp_path / "b", pack="compact", pack_version=2)                 # re-pack without vertices keeps keys
    again = RawPaths.load(tmp_path / "b")
    np.testing.assert_array_equal(again.scatter_key[again.valid], back.scatter_key[back.valid])
    both = RawPaths.concat([back, again])
    assert both.scatter_key.shape == both.valid.shape


def test_pack1_still_refuses_large_ids(tmp_path):
    raw = synthetic(seed=2, max_obj=400)
    with pytest.raises(AssertionError):
        raw.save(tmp_path / "p1", pack="compact", pack_version=1)


def test_scatter_key_rigid_motion_and_grid():
    rng = np.random.default_rng(3)
    types = np.array([[SPECULAR, DIFFUSE, 0]] * 4, np.uint8)
    objects = np.array([[7, 9, -1]] * 4, np.int32)
    pts = rng.uniform(-50, 50, (4, 3, 3)).astype(np.float64)
    k0 = scatter_keys(types, objects, pts)
    # object 9 moves rigidly: its points move with it; keys in its own frame stay the same
    yaw = 0.3
    R = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
    t = np.array([1.2, -0.4, 0.0])
    moved = pts.copy(); moved[:, 1] = pts[:, 1] @ R.T + t
    k1 = scatter_keys(types, objects, moved, {9: (R, t)})
    np.testing.assert_array_equal(k0, k1)
    # a 2 mm shift of a static point is another scatterer
    shifted = pts.copy(); shifted[:, 0, 0] += 2e-3
    assert (scatter_keys(types, objects, shifted) != k0).all()
    # unused depth slots do not enter the key
    junk = pts.copy(); junk[:, 2] = 123.0
    np.testing.assert_array_equal(scatter_keys(types, objects, junk), k0)


@pytest.mark.skipif(not (EX / "N_pass1.npz").exists(), reason="example run not on this machine")
def test_synth_keeps_object_doppler():
    from rtlib.devices import ISO_V, PANEL_4x8_V
    from rtlib.synth import synthesize
    raw = RawPaths.load(EX / "N_pass1")
    one = raw.masked(np.zeros_like(raw.valid))
    k = int(np.argmax(np.where(raw.valid[0], raw.path_power()[0], -1)))
    keep = np.zeros_like(raw.valid); keep[0, k] = True
    one = raw.masked(keep)
    from rtlib.mobility import select_rx
    one = select_rx(one, [0])
    one.meta["rx_velocities"] = [[0.0, 0.0, 0.0]]
    f_obj = 123.0
    one.doppler[0, 0] = f_obj                                 # as if a moving object were on the path
    lam = 299792458.0 / float(one.meta["frequency_hz"])
    v = np.array([[1.2, -0.5, 0.0]])
    t = np.array([0.0, 0.004])
    H = synthesize(one, PANEL_4x8_V, [0.0, 0.0, 0.0], ISO_V, [0.0], t, ue_orientations=np.zeros((1, 3)),
                   velocities=v, device="cpu").numpy()[0, :, 0]                     # [T, M]
    fd = np.angle(H[1, 0] / H[0, 0]) / (2 * np.pi * t[1])
    want = f_obj + float(v[0] @ one.k_r[0, 0]) / lam
    assert abs(fd - want) < 0.05
    H0 = synthesize(one, PANEL_4x8_V, [0.0, 0.0, 0.0], ISO_V, [0.0], t, ue_orientations=np.zeros((1, 3)),
                    device="cpu").numpy()[0, :, 0]
    assert abs(np.angle(H0[1, 0] / H0[0, 0]) / (2 * np.pi * t[1]) - f_obj) < 0.05


@pytest.mark.skipif(not (EX / "N_pass2.npz").exists(), reason="example run not on this machine")
def test_pack1_files_still_load():
    raw = RawPaths.load(EX / "N_pass2")
    assert raw.meta["pack"]["format"] == 1 and raw.scatter_key is None
    assert np.isfinite(raw.doppler).all()
