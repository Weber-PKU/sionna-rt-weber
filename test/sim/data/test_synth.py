"""The antenna terms and the sum of the channel synthesis, against Sionna's own antennas and against each other. No scene."""
import numpy as np
import pytest

from sionna.rt.sim.data import synth
from sionna.rt.sim.data.devices import ArraySpec, wavelength

RNG = np.random.default_rng(3)


def directions(n):
    k = RNG.normal(size=(n, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True)
    k[:4] = [[1, 0, 0], [0, 1, 0], [0.6, 0, 0.8], [-1, 0, 0]]
    return k


@pytest.mark.parametrize("pattern", ["iso", "dipole", "hw_dipole", "tr38901"])
@pytest.mark.parametrize("polarization", ["V", "H", "VH", "cross"])
@pytest.mark.parametrize("direction", ["out", "in"])
def test_weights_equal_sionna(pattern, polarization, direction):
    k, turn = directions(400), RNG.uniform(-1.5, 1.5, (400, 3))
    traced, real = ArraySpec(1, 1, pattern="iso", polarization="VH"), ArraySpec(1, 1, pattern=pattern, polarization=polarization)
    want = synth._weights_by_sionna(traced, np.zeros(3), real, turn, k, direction)
    got = synth.port_weights(traced, np.zeros(3), real, turn, k, direction)
    assert got.shape == want.shape and np.abs(got - want).max() < 2e-5 * np.abs(want).max()              # Sionna's patterns are float32


def test_a_pattern_registered_in_sionna_is_used():
    import drjit as dr
    import mitsuba as mi
    from sionna.rt import PolarizedAntennaPattern, register_antenna_pattern
    half = lambda theta, phi: mi.Complex2f(dr.full(mi.Float, 0.5, dr.width(theta)), 0)
    register_antenna_pattern("half", lambda *, polarization, polarization_model="tr38901_2": PolarizedAntennaPattern(
        v_pattern=half, polarization=polarization, polarization_model=polarization_model))
    k = directions(20)
    w = synth.port_weights(ArraySpec(polarization="VH"), np.zeros(3), ArraySpec(pattern="half", polarization="V"), np.zeros(3), k, "out")
    assert np.allclose(w, np.tile([[0.5, 0]], (20, 1, 1)), atol=1e-6)


@pytest.mark.parametrize("array", [ArraySpec(4, 8, 0.5, 0.7, "tr38901", "cross"), ArraySpec(3, 1), ArraySpec(1, 1)])
def test_element_positions_equal_sionna(array):
    import mitsuba as mi
    p = array.to_sionna().rotate(wavelength(3.5e9), mi.Point3f(0.4, -0.2, 0.9))
    assert np.allclose(synth.element_positions(array, [0.4, -0.2, 0.9], 3.5e9), np.array(p).T, atol=2e-7)


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_a_port_that_does_not_span_the_antenna_is_refused(device):
    if device == "cpu":
        pytest.importorskip("torch")
    k, n = directions(50), 50
    with pytest.raises(ValueError, match="not spanned"):
        synth.synthesize_rows(np.zeros(n, int), np.ones((n, 2, 1)), np.zeros(n), np.zeros(n), k, k, 1, frequency_hz=3.5e9,
                              traced_tx=ArraySpec(polarization="V"), traced_tx_orientation=np.zeros(3), traced_rx=ArraySpec(polarization="VH"),
                              bs_array=ArraySpec(polarization="cross"), bs_orientation=np.zeros(3), ue_element=ArraySpec(polarization="V"),
                              ue_orientations=np.zeros((1, 3)), freqs_bb=[0.0], device=device)


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_rows_sum_per_link(device):
    """Two links in one call equal each alone, a link without paths stays zero, and Doppler shifts turn the phase in time."""
    if device == "cpu":
        pytest.importorskip("torch")
    n = 30; k = directions(n); a = RNG.normal(size=(n, 2, 2)) + 1j * RNG.normal(size=(n, 2, 2))
    kw = dict(frequency_hz=3.5e9, traced_tx=ArraySpec(polarization="VH"), traced_tx_orientation=np.zeros(3), traced_rx=ArraySpec(polarization="VH"),
              bs_array=ArraySpec(2, 4, 0.5, 0.5, "tr38901", "cross"), bs_orientation=[0.3, 0.2, 0], ue_element=ArraySpec(polarization="cross"),
              freqs_bb=[-1e6, 0, 1e6], times=(0.0, 1e-3), device=device)
    tau, fd = RNG.uniform(1e-7, 1e-6, n), RNG.normal(size=n) * 50; turn = RNG.uniform(-1, 1, (3, 3)); link = np.r_[np.zeros(12, int), np.full(18, 2)]
    H = np.asarray(synth.synthesize_rows(link, a, tau, fd, k, k, 3, ue_orientations=turn, **kw))
    assert H.shape == (3, 2, 3, 2 * 2 * 8) and not H[1].any()
    one = np.asarray(synth.synthesize_rows(np.zeros(18, int), a[12:], tau[12:], fd[12:], k[12:], k[12:], 1, ue_orientations=turn[2:], **kw))
    assert np.allclose(one[0], H[2], rtol=1e-6)
    later = np.asarray(synth.synthesize_rows(link, a * np.exp(2j * np.pi * fd * 1e-3)[:, None, None], tau, fd, k, k, 3, ue_orientations=turn, **kw))
    assert np.allclose(later[:, 0], H[:, 1], atol=1e-6 * np.abs(H).max())
    with pytest.raises(ValueError, match="sorted by link"):
        synth.synthesize_rows(link[::-1], a, tau, fd, k, k, 3, ue_orientations=turn, **kw)
