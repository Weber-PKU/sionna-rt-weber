"""PathSolver.evaluate_chains (sionna-rt-weber's own addition): chains found by a ray launch, solved again without rays, give
the launched paths, also after the receiver and an object moved; and a blocked chain is not returned. Small scenes that
come with Sionna; needs sionna-rt weber.3 and a GPU (or LLVM: RT_TEST_VARIANT=llvm_ad_mono_polarized). No site folder."""
import os

import numpy as np
import pytest

mi = pytest.importorskip("mitsuba")
mi.set_variant(os.environ.get("RT_TEST_VARIANT", "cuda_ad_mono_polarized"))
rt = pytest.importorskip("sionna.rt")
if not hasattr(rt.PathSolver, "evaluate_chains"):
    pytest.skip("this sionna-rt has no evaluate_chains (weber.3)", allow_module_level=True)

FREQS = np.linspace(-9.5e6, 9.5e6, 14)
KW = dict(max_depth=3, los=True, specular_reflection=True, diffuse_reflection=False, refraction=False, synthetic_array=True,
          samples_per_src=10 ** 6)


def table(paths):
    """{chain (types, objects, triangles): (a, tau)} of the valid paths; coplanar triangles give one path one key."""
    t, o, p = (np.asarray(x.numpy())[:, 0, 0] for x in (paths.interactions, paths.objects, paths.primitives))
    v = np.asarray(paths.valid.numpy())[0, 0]
    re, im = paths.a
    a = (np.asarray(re.numpy()) + 1j * np.asarray(im.numpy())).reshape(-1)
    tau = np.asarray(paths.tau.numpy()).reshape(-1)
    o, p = np.where(t == 0, 0, o), np.where(t == 0, 0, p)
    return {(tuple(t[:, j]), tuple(o[:, j]), tuple(p[:, j])): (a[j], tau[j]) for j in np.nonzero(v)[0]}


def cfr(tab):
    a, tau = np.array([x[0] for x in tab.values()]), np.array([x[1] for x in tab.values()])
    return (a[None] * np.exp(-2j * np.pi * (3.5e9 + FREQS)[:, None] * tau[None])).sum(1)


def solve(solver, scene, chains):
    T, O, P = (np.array([c[k] for c in chains], np.uint32) for k in range(3))
    z = np.zeros(len(chains), np.uint32)
    return table(solver.evaluate_chains(scene, z, z, T, O, P, diffraction=False))


@pytest.fixture(scope="module")
def street():
    scene = rt.load_scene(rt.scene.simple_street_canyon_with_cars, merge_shapes=False)
    scene.frequency = 3.5e9
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter("tx", position=[-30.0, 0.0, 10.0]))
    scene.add(rt.Receiver("rx", position=[10.0, -3.0, 1.5]))
    return scene


def test_chains_give_the_launched_paths_as_the_world_moves(street):
    solver, rx = rt.PathSolver(), street.get("rx")
    car = next(o for n, o in street.objects.items() if "car" in n)
    start = np.array(car.position.numpy()).ravel()
    pool = set()
    for k in range(4):
        rx.position = [10.0 + 0.05 * k, -3.0, 1.5]
        car.position = (start + [0.0, 0.3 * k, 0.0]).tolist()
        launched = table(solver(street, seed=k + 1, diffraction=False, **KW))
        pool |= set(launched)                                         # discovery; the pool keeps the earlier chains
        h, g = cfr(launched), cfr(solve(solver, street, sorted(pool)))
        assert 10 * np.log10(np.sum(np.abs(h - g) ** 2) / np.sum(np.abs(h) ** 2)) < -50
    car.position = start.tolist()


def test_a_blocked_line_of_sight_is_not_returned(street):
    solver, rx = rt.PathSolver(), street.get("rx")
    los = (tuple([0] * 3), tuple([0] * 3), tuple([0] * 3))
    rx.position = [10.0, -3.0, 1.5]
    assert los in solve(solver, street, [los])
    rx.position = [10.0, 60.0, 1.5]                                    # behind the row of houses
    assert not solve(solver, street, [los])


def test_wrong_chains_are_refused(street):
    solver, z = rt.PathSolver(), np.zeros(1, np.uint32)
    with pytest.raises(ValueError, match="contiguous"):
        solver.evaluate_chains(street, z, z, [[0, 1]], [[0, 0]], [[0, 0]])
    with pytest.raises(ValueError, match="wedge_local_edges"):
        solver.evaluate_chains(street, z, z, [[8]], [[0]], [[0]])
