"""The GPU form of the channel synthesis (rtlib.synth._weights, synthesize_rows) against Sionna's own antenna patterns, on
random directions. No scene, no GPU needed."""
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
torch = pytest.importorskip("torch")
from rtlib import synth  # noqa: E402
from rtlib.devices import ArraySpec  # noqa: E402

RNG = np.random.default_rng(3)


def directions(n):
    k = RNG.normal(size=(n, 3)); k /= np.linalg.norm(k, axis=1, keepdims=True)
    k[:4] = [[1, 0, 0], [0, 1, 0], [0.6, 0, 0.8], [-1, 0, 0]]
    return k


@pytest.mark.parametrize("pattern", ["iso", "dipole", "hw_dipole", "tr38901"])
@pytest.mark.parametrize("polarization", ["V", "H", "VH", "cross"])
@pytest.mark.parametrize("direction", ["out", "in"])
def test_weights_equal_sionna(pattern, polarization, direction):
    k, ort = directions(400), RNG.uniform(-1.5, 1.5, (400, 3))
    traced, real = ArraySpec(1, 1, pattern="iso", polarization="VH"), ArraySpec(1, 1, pattern=pattern, polarization=polarization)
    ref = synth.port_weights(traced, np.zeros(3), real, ort, k, direction)
    t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    got = synth._weights(torch, traced, t(np.zeros(3)), real, t(ort), t(k), direction).numpy()
    assert got.shape == ref.shape
    assert np.abs(got - ref).max() < 2e-5 * np.abs(ref).max()              # Sionna's patterns are float32


def test_a_port_that_does_not_span_the_antenna_is_refused():
    k = directions(50); t = lambda x: torch.as_tensor(x, dtype=torch.float64)
    with pytest.raises(ValueError, match="not spanned"):
        synth._weights(torch, ArraySpec(polarization="V"), t(np.zeros(3)), ArraySpec(polarization="cross"), t(np.zeros(3)), t(k), "out")


def test_rows_sum_per_link():
    """Two links in one call equal each alone, and a link without paths stays zero."""
    n = 30; k = directions(n); a = RNG.normal(size=(n, 2, 2)) + 1j * RNG.normal(size=(n, 2, 2))
    kw = dict(frequency_hz=3.5e9, traced_tx=ArraySpec(polarization="VH"), traced_tx_orientation=np.zeros(3), traced_rx=ArraySpec(polarization="VH"),
              bs_array=ArraySpec(2, 4, 0.5, 0.5, "tr38901", "cross"), bs_orientation=[0.3, 0.2, 0], ue_element=ArraySpec(polarization="cross"),
              freqs_bb=[-1e6, 0, 1e6], times=(0.0, 1e-3), device="cpu")
    tau, fd = RNG.uniform(1e-7, 1e-6, n), RNG.normal(size=n) * 50; ort = RNG.uniform(-1, 1, (3, 3)); link = np.r_[np.zeros(12, int), np.full(18, 2)]
    H = synth.synthesize_rows(link, a, tau, fd, k, k, 3, ue_orientations=ort, **kw).numpy()
    assert H.shape == (3, 2, 3, 2 * 2 * 8) and not H[1].any()
    one = synth.synthesize_rows(np.zeros(18, int), a[12:], tau[12:], fd[12:], k[12:], k[12:], 1, ue_orientations=ort[2:], **kw).numpy()
    assert np.allclose(one[0], H[2], rtol=1e-6)
