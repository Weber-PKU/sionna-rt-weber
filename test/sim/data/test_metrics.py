"""The figures of a still scene: right for users with paths, and without a value, not wrong, for users without."""
import warnings

import numpy as np
import pytest
from test_storage import raw_paths

from sionna.rt.sim.data.curves import Curves
from sionna.rt.sim.data.metrics import panel_metrics, propagation_metrics, v_port

NO_VALUE = ("path_gain_db", "ds_ns", "asd_deg", "zsd_deg", "asa_deg", "zsa_deg", "k_factor_db", "power_share_diffraction", "power_share_diffuse")


def without_paths(raw, user: int):
    raw.valid[user] = False
    raw.a[user] = 0
    return raw


def test_a_user_without_paths_has_no_figures_and_disturbs_nobody():
    whole, cut = propagation_metrics(raw_paths()), None
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cut = propagation_metrics(without_paths(raw_paths(), 1))
    for name, value in cut.items():
        assert np.array_equal(value[[0, 2]], whole[name][[0, 2]], equal_nan=True), name
        assert np.isnan(value[1]) if name in NO_VALUE else value[1] == 0, name


def test_figures_of_known_paths():
    raw = raw_paths(users=1, slots=2)
    raw.valid[:], raw.a[:], raw.types[:] = True, 0, 0
    raw.a[0, 0, 0] = 1e-3, 1e-3                                                 # one direct path, one of equal power by a wall
    raw.types[0, 1, 0], raw.tau[0] = 1, (1e-6, 3e-6)
    got = propagation_metrics(raw)
    assert got["path_gain_db"][0] == pytest.approx(10 * np.log10(2 * 1e-6 / raw.a.shape[2])) and got["k_factor_db"][0] == pytest.approx(0, abs=1e-6)
    assert got["ds_ns"][0] == pytest.approx(1000, rel=1e-5) and got["power_share_diffuse"][0] == 0 and got["n_los"][0] == 1


def test_removing_copies_leaves_a_user_without_paths_alone():
    raw = without_paths(raw_paths(), 1)
    for k in ("a", "tau", "k_t", "k_r", "types", "prims", "objects"):           # user 0: slot 1 becomes a copy of slot 0
        at = (0, slice(None), slice(None)) if k == "a" else (0,)
        getattr(raw, k)[(*at, 1)] = getattr(raw, k)[(*at, 0)]
    raw.valid[0, :2] = True
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, removed = raw.each_once()
    assert removed["per_rx"] == [1, 0, 0] and 0 < removed["max_power_share"] < 1


def test_a_channel_of_zeros_has_no_figures_of_a_panel():
    pytest.importorskip("torch")
    H = np.random.default_rng(0).normal(size=(2, 14, 32)).astype(np.complex64)
    H[1] = 0
    got = panel_metrics(H, "cpu")
    assert got["panel_power_db"][0] == pytest.approx(10 * np.log10((np.abs(H[0]) ** 2).mean()), abs=1e-5) and 1 <= got["spatial_pr"][0] <= 32 and got["et2_loss_db"][0] <= 0
    assert all(np.isnan(v[1]) for v in got.values()), got                       # not 1e30 directions and 0 dB of loss


def test_the_k_factor_needs_a_direct_path_and_another():
    """In metrics.json and in the curves over time alike."""
    def k_factors(powers: list, direct: list):
        n = len(powers)
        raw = raw_paths(users=1, slots=n)
        raw.valid[:], raw.a[:], raw.types[:] = True, 0, 0
        raw.a[0, 0, 0], raw.types[0, :, 0] = np.sqrt(powers), np.where(direct, 0, 1)
        store = {"kn_tick": np.zeros(n, int), "kn_chain": np.arange(n), "kn_a": raw.a[0].transpose(2, 0, 1), "kn_tau": np.ones(n) * 1e-7, "kn_fd": np.zeros(n),
                 "kn_kt": np.tile([1.0, 0, 0], (n, 1)), "kn_kr": np.tile([1.0, 0, 0], (n, 1))}
        curves = Curves(1, 0, 1)
        curves.add(0, {1: store}, {1: np.where(direct, 0, 1)}, 0.0, 0, 0)
        return propagation_metrics(raw)["k_factor_db"][0], curves.values["k_db"][0, 0]
    assert np.isnan(k_factors([1.0], [True])).all() and np.isnan(k_factors([1.0], [False])).all()
    assert k_factors([1.0, 0.1], [True, False]) == pytest.approx((10, 10), abs=1e-5)
    assert np.isnan(k_factors([0.1, 0.2, 0.3], [True] * 3)).all()                # sums that differ in the last bit are no other path


def test_the_vertical_station_of_the_figures():
    a = raw_paths().a
    assert np.array_equal(v_port(a, "VH"), a[:, :, :1]) and not v_port(a[:, :, :1], "H").any() and v_port(a[:, :, :1], "H").shape == a[:, :, :1].shape
    assert np.allclose(np.abs(v_port(a, "cross")[:, :, 0]) ** 2, (np.abs(a) ** 2).mean(2))


def test_a_very_weak_channel_has_the_figures_of_a_strong_one():
    """Users deep inside buildings: amplitudes of 1e-12, whose squares squared leave single precision."""
    from sionna.rt.sim.data.metrics import panel_metrics
    rng = np.random.default_rng(1)
    H = (rng.normal(size=(3, 14, 32)) + 1j * rng.normal(size=(3, 14, 32))).astype(np.complex64)
    H[2] = 0
    strong, weak = panel_metrics(H * 1e-4, "cpu"), panel_metrics(H * np.float32(1e-12), "cpu")
    assert strong["spatial_pr"][:2] == pytest.approx(weak["spatial_pr"][:2], rel=1e-3) and np.isnan(weak["spatial_pr"][2])
