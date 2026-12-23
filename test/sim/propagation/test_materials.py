"""The material library and the physics of sheets."""
import json
import shutil

import numpy as np
import pytest

from sionna.rt.sim.data.rawpaths import RawPaths
from sionna.rt.sim.propagation import materials as m
from sionna.rt.sim.propagation.transmission import check_entries, transmitted_mask

CARRIER = 3.5e9
LIB = m.load_library(3)


def test_entries_give_their_values_at_the_carrier():
    _, eps, sigma, thickness = m.entry_law(LIB, "brick_wall", 3.5)
    assert (eps, thickness) == (pytest.approx(3.91), 1.0) and sigma == pytest.approx(0.0291, abs=1e-3)
    assert m.entry_law(LIB, "window_glass", 3.5)[1] == LIB["fits"]["igu_6_12_6"]["eps_r"]
    with pytest.raises(ValueError, match="outside"):
        m.entry_law(LIB, "tree_wood", 6.0)


def test_every_role_has_one_entry(tmp_path):
    for f in m.LIBRARY.iterdir():
        shutil.copy(f, tmp_path)
    for version in (1, 2):
        assert json.loads(m.write_roles(version, tmp_path).read_text()) == json.loads((m.LIBRARY / f"roles_v{version}.json").read_text())


def test_a_sheet_neither_makes_nor_loses_energy_unless_it_conducts():
    theta = np.linspace(0, 1.4, 50)
    r_te, r_tm, t_te, t_tm = m.slab_coefficients_np(6.5, 0.0, 0.004, CARRIER, theta)
    assert np.abs(r_te) ** 2 + np.abs(t_te) ** 2 == pytest.approx(1) and np.abs(r_tm) ** 2 + np.abs(t_tm) ** 2 == pytest.approx(1)
    lossy = m.slab_coefficients_np(6.5, 0.5, 0.004, CARRIER, theta)
    assert (np.abs(lossy[0]) ** 2 + np.abs(lossy[2]) ** 2 < 1).all()


def test_normal_incidence_against_the_textbook():
    n, k = np.sqrt(6.5), 2 * np.pi * CARRIER / m.C0
    power = 1 / (1 + ((n - 1 / n) / 2 * np.sin(k * n * 0.004)) ** 2)
    assert abs(m.slab_coefficients_np(6.5, 0.0, 0.004, CARRIER, 0.0)[2][0]) ** 2 == pytest.approx(power)


def test_two_half_sheets_are_one_sheet():
    eps, theta = m.complex_permittivity(6.5, 0.03, CARRIER), np.array([0.2, 1.1])
    one, two = m.multilayer_coefficients([(eps, 0.004)], CARRIER, theta), m.multilayer_coefficients([(eps, 0.002)] * 2, CARRIER, theta)
    assert np.allclose(one, two)


def test_live_wood():
    assert m.vegetation_permittivity(3.5, 0.5) == (pytest.approx(15.2, abs=0.1), pytest.approx(0.91, abs=0.01))


def test_only_paths_through_allowed_objects_are_kept():
    """Two users: one with a path through glass (object 3), one through a wall (object 7) and one direct; one with no path at all."""
    types = np.array([[[4, 0], [4, 1], [0, 0]], [[0, 0]] * 3], np.uint8)
    objects = np.array([[[3, -1], [7, 3], [-1, -1]], [[-1, -1]] * 3], np.int32)
    valid = np.array([[True, True, True], [False] * 3])
    a = np.where(valid[:, None, None], 1e-5, 0).astype(np.complex64)
    raw = RawPaths(a, np.zeros((2, 3), np.float32), np.zeros((2, 3, 3), np.float32), np.zeros((2, 3, 3), np.float32), np.zeros((2, 3), np.float32), types, valid, objects=objects)
    keep, stats = transmitted_mask(raw, {3})
    assert keep.tolist() == [[True, False, False], [False] * 3] and stats["paths_dropped_other_objects"] == 1
    assert stats["kept_power_share_of_trace_median"] == pytest.approx((1 / 3 + 0) / 2)


def test_only_thin_sheets_may_transmit():
    check_entries(LIB, ["glass_shelter"])
    for entry in ("brick_wall", "window_glass", "nothing"):
        with pytest.raises(ValueError):
            check_entries(LIB, [entry])
