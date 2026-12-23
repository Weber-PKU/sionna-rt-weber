"""Which paths a preview keeps, and shares of power per link. No GPU."""
import numpy as np

from sionna.rt.sim.engine.monitor import share_per_link
from sionna.rt.sim.engine.preview import enough_diffuse, strongest


def paths(power):
    """Coefficients [P, 2, 1] with these powers."""
    return (np.sqrt(np.asarray(power, float))[:, None, None] * np.array([[[1.0], [0.0]]])).astype(np.complex64)


def test_strongest_per_link():
    keep, share = strongest(np.array([0, 0, 1, 0]), paths([1, 4, 9, 5]), 2)
    assert keep.tolist() == [1, 2, 3] and share == {0: 0.9, 1: 1.0} or np.isclose(share[0], 0.9)


def test_diffuse_paths_until_the_rest_is_small_against_the_whole_link():
    link, a = np.zeros(6, int), paths([8, 4, 2, 1, 0.5, 0.25])
    alone, share, counts = enough_diffuse(link, a, [], 0.9, 1, 100)
    assert alone.tolist() == [0, 1, 2, 3] and counts["paths"] == {0: 6}                # leaves out 0.75 of 15.75
    beside, _, _ = enough_diffuse(link, a, [(np.array([0]), paths([100.0]))], 0.9, 1, 100)
    assert beside.tolist() == [0]                                                      # leaves out 7.75 of 115.75
    assert len(enough_diffuse(link, a, [], 0.9, 1, 2)[0]) == 2 and len(enough_diffuse(link, a, [], 0.0, 5, 9)[0]) == 5


def test_share_per_link():
    share = share_per_link(np.array([3, 3, 7]), np.array([1.0, 3.0, 2.0]), np.array([False, True, False]))
    assert share == {3: 0.75, 7: 0.0} and share_per_link(np.zeros(0, int), np.zeros(0), np.zeros(0, bool)) == {}
