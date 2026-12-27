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


def test_beyond_its_data_an_entry_keeps_the_nearest_value():
    assert m.known_at(LIB, "tree_wood", 6.0) == 3.6 and m.entry_law(LIB, "tree_wood", 6.0)[1:] == m.entry_law(LIB, "tree_wood", 3.6)[1:]
    assert m.known_at(LIB, "lawn_ground", 28.0) == 10 and m.entry_law(LIB, "lawn_ground", 28.0)[0] is None                       # ITU: 1 to 10 GHz
    assert m.known_at(LIB, "window_glass", 3.6) == 3.6 and m.known_at(LIB, "window_glass", 4.9) == 3.5                          # fitted at 3.5 GHz
    assert m.known_at(LIB, "brick_wall", 28.0) == 28 and m.entry_law(LIB, "brick_wall", 28.0)[0] is not None


def test_the_table_of_the_standard_is_that_of_sionna():
    from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES
    assert m._itu_materials() == ITU_MATERIALS_PROPERTIES


def test_a_table_is_read_between_its_frequencies():
    lib = {"entries": {"x": {"model": {"table": {2: [10, 1], 8: [6, 3]}}, "thickness_m": 0.1}}}
    assert m.entry_law(lib, "x", 4.0)[1:3] == (pytest.approx(8), pytest.approx(2)) and m.entry_law(lib, "x", 28.0)[1:3] == (6, 3) and m.known_at(lib, "x", 28.0) == 8


@pytest.mark.parametrize("fit, layers", [("igu_6_12_6", [["glass", 0.006], ["air", 0.012], ["glass", 0.006]]),
                                         ("lowe_igu_6_12_6", [["glass", 0.006], [{"sheet_ohm": 10.0}, 1e-5], ["air", 0.012], ["glass", 0.006]])])
def test_a_glazing_given_by_its_layers_is_the_sheet_fitted_before(fit, layers):
    lib, theta = {"entries": {"w": {"model": {"layers": layers}}}}, np.radians(np.linspace(0, 85, 18))
    _, *sheet = m.entry_law(lib, "w", 3.5)
    before = LIB["fits"][fit]
    now, then = (m.slab_coefficients_np(*s, CARRIER, theta) for s in (sheet, (before["eps_r"], before["sigma"], before["thickness_m"])))
    assert all(np.abs(a) ** 2 == pytest.approx(np.abs(b) ** 2, abs=0.01) for a, b in zip(now[:2], then[:2]))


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


def test_version_4_is_version_3_at_its_carrier():
    """But for glass: windows are fitted to an average over frequency, and car glass is that of the standard."""
    new, theta = m.load_library(4), np.radians(np.linspace(0, 85, 18))
    for key in LIB["entries"]:
        old, now = (m.entry_law(lib, key, 3.5)[1:] for lib in (LIB, new))
        if key in ("window_glass", "coated_glass", "vehicle_glass", "vehicle_film_glass"):
            through = 4 if key.startswith("vehicle") else 2                                # windows are fitted by what they reflect; car panes let waves in
            for a, b in zip(m.slab_coefficients_np(*old, CARRIER, theta)[:through], m.slab_coefficients_np(*now, CARRIER, theta)[:through]):
                assert np.abs(a) ** 2 == pytest.approx(np.abs(b) ** 2, abs=0.025)
        else:
            assert now == pytest.approx(old, rel=1e-3)
        assert m.scattering_at(new["entries"][key], 3.5) == LIB["entries"][key]["scattering"]


@pytest.mark.parametrize("key, ghz", [("window_glass", 7.0), ("coated_glass", 28.0)])
def test_stored_sheets_are_what_a_fit_gives(key, ghz):
    lib = m.load_library(4)
    assert all(set(lib["fits"][k]) == {"2.6", "3.5", "4.9", "7", "15", "28"} for k in ("window_glass", "coated_glass"))
    stored, lib["fits"] = m.entry_law(lib, key, ghz)[1:], {}
    assert m.entry_law(lib, key, ghz)[1:] == pytest.approx(stored, rel=1e-3)


def test_scattering_is_that_of_the_nearest_band():
    brick = m.load_library(4)["entries"]["brick_wall"]
    assert [(m.scattering_at(brick, f)["S"], m.scattering_at(brick, f)["alpha_r"]) for f in (2.6, 7, 15, 28, 40)] == [(0.3, 4), (0.3, 4), (0.38, 11), (0.38, 11), (0.38, 11)]


@pytest.mark.parametrize("ghz", [2.6, 3.5, 7, 15, 28, 40])
def test_what_a_job_changes_holds_at_every_carrier(ghz):
    """Also where the library has scattering of its own for a band, or a stored sheet for a glazing; and as JSON gives it, with frequencies as text."""
    smooth, single = {"S": 0.0, "pattern": "lambertian"}, [["glass", 0.004]]
    lib = m.load_library(4, overrides={"brick_wall": {"scattering": smooth}, "window_glass": {"model": {"layers": single}}, "lawn_ground": {"model": {"table": {"3.5": [4, 0.01], "28": [3, 1]}}},
                                       "asphalt_road": {"scattering_at": {"28": smooth}}})
    assert m.scattering_at(lib["entries"]["brick_wall"], ghz) == smooth and 3 <= m.entry_law(lib, "lawn_ground", ghz)[1] <= 4
    assert (m.scattering_at(lib["entries"]["asphalt_road"], ghz) == smooth) == (ghz > 10)
    theta, wanted = np.radians([0, 40, 70]), m.itu_law("glass", ghz)
    pane = m.slab_coefficients_np(wanted[0], wanted[2] * ghz ** wanted[3], 0.004, ghz * 1e9, theta)
    if ghz == 3.5:                                                                       # a band with a stored sheet; the one for a thin pane is the pane
        assert all(np.abs(a) ** 2 == pytest.approx(np.abs(b) ** 2, abs=0.03) for a, b in zip(m.slab_coefficients_np(*m.entry_law(lib, "window_glass", ghz)[1:], ghz * 1e9, theta)[:2], pane[:2]))
    assert m.load_library(4)["entries"]["brick_wall"]["scattering_at"]                    # the library itself is as before
