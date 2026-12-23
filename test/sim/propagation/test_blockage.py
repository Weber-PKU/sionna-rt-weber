"""Bodies that shade a path: 3GPP TR 38.901 model B against values worked out by hand."""
import numpy as np
import pytest

from sionna.rt.sim.propagation import blockage

WAVELENGTH = 299792458.0 / 3.5e9
PERSON = np.array([[-0.109, -0.2245, 0, 0.109, 0.2245, 1.687]])
WALL = np.array([[-0.1, -50, -50, 0.1, 50, 50]])


def factor(y, box=PERSON, x=20.0, yaw=0.0, path=((0, 0, 1.3), (40, 0, 1.3))):
    """Of one body at (x, y) on a level path of 40 m along x."""
    points = np.array([path], float)
    return blockage.shading(points, np.array([points.shape[1] - 1]), np.array([[x, y, 0.0]]), np.array([yaw]), box, WAVELENGTH, device="cpu")[0]


def test_a_wide_screen_with_its_edge_on_the_path_takes_half_the_field():
    assert 20 * np.log10(factor(50.0, WALL)) == pytest.approx(-6.02, abs=0.15)


def test_a_person_in_the_way():
    """One metre before the user a person takes about 8 dB, in the middle of a 40 m path, where the wave is wide, under 2 dB."""
    close, middle = 20 * np.log10(factor(0.0, x=39.0)), 20 * np.log10(factor(0.0))
    assert -10 < close < -6 and -2 < middle < -1
    assert abs(20 * np.log10(factor(1.0, x=39.0))) < 1 and factor(20.0) == 1
    assert factor(0.0, x=39.0, yaw=np.pi / 2) > factor(0.0, x=39.0)      # edgewise a person is narrower


def test_the_formula_of_the_clause():
    """(7.6-29, 7.6-30) written out for a screen of 0.449 m x 1.687 m in the middle of the path."""
    f = lambda e, d=20.0: np.arctan(np.pi / 2 * np.sqrt(np.pi / WAVELENGTH * 2 * (np.hypot(d, e) - d))) / np.pi
    assert factor(0.0) == pytest.approx(1 - (f(0.387) + f(1.3)) * 2 * f(0.2245), rel=1e-9)


def test_losses_multiply_and_bodies_beyond_the_ends_do_nothing():
    points, count = np.array([[[0, 0, 1.3], [40, 0, 1.3]]], float), np.array([1])
    two = blockage.shading(points, count, np.array([[10.0, 0, 0], [30.0, 0.2, 0]]), np.zeros(2), np.repeat(PERSON, 2, 0), WAVELENGTH, "cpu")[0]
    assert two == pytest.approx(factor(0.0, x=10.0) * factor(0.2, x=30.0)) and factor(0.0, x=-1.0) == factor(0.0, x=41.0) == 1


def test_a_path_with_a_corner_is_shaded_on_each_leg():
    bent = ((0, 0, 1.3), (20, 20, 1.3), (40, 0, 1.3))
    assert factor(10.0, x=10.0, path=bent) == pytest.approx(factor(10.0, x=30.0, path=bent)) and factor(10.0, x=10.0, path=bent) < 0.8
    assert factor(0.0, x=20.0, path=bent) == 1                      # on the straight line between the ends, which the path avoids


def test_a_path_does_not_pass_through_the_walls_of_a_car():
    """The user sits in the car at (40, 0), which faces north; the same user on a bicycle there is only shaded."""
    car, bicycle = np.array([[-2.3, -0.9, 0, 2.3, 0.9, 1.435]]), np.array([[-0.87, -0.28, 0, 0.87, 0.28, 1.63]])
    inside = lambda box, end: factor(0.0, box, x=40.0, yaw=np.pi / 2, path=((0, 0, 1.3), end))
    assert inside(car, (40.3, 0.3, 1.0)) == 0 and inside(car, (40.3, 0.3, 1.6)) > 0 and inside(car, (41.5, 0.3, 1.0)) > 0
    assert inside(bicycle, (40.1, 0.4, 1.1)) > 0


def test_corners_and_boxes():
    types = np.array([[1, 0, 0], [1, 8, 0], [0, 0, 0]])
    points = np.arange(27.0).reshape(3, 3, 3)
    c, n = blockage.corners(np.zeros(3), np.full((3, 3), 9.0), points, types)
    assert n.tolist() == [2, 3, 1] and c[1, :4].tolist() == [[0, 0, 0], [9, 10, 11], [12, 13, 14], [9, 9, 9]] and c[2, 1].tolist() == [9, 9, 9]
    box = blockage.body_boxes([np.array([[0, 0, 0], [1, 2, 3.0]]), np.array([[-1, 0, 0], [0, 0, 5.0]])], np.array([1, 1]), 2)
    assert box.tolist() == [[0] * 6, [-1, 0, 0, 1, 2, 5]]


def test_shading_runs_on_the_processor_where_there_is_no_graphics_card(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    points = np.array([[[0, 0, 1.3], [40, 0, 1.3]]], float)
    got = blockage.shading(points, np.array([1]), np.array([[20.0, 0, 0]]), np.zeros(1), PERSON, WAVELENGTH)[0]
    assert got == factor(0.0)
