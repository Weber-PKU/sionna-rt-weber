"""PathSolver.evaluate_chains: chains found by a ray launch, solved again without rays, give the launched paths, also after
the receiver and an object moved; a blocked chain is not returned; and the recorded programs give what new ones give."""
import numpy as np
import pytest

from sionna import rt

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


def rows(paths):
    """What evaluate_chains found, one row per path: chain, coefficient, delay, Doppler."""
    at = paths.buffer_rows()
    where = (at["rx"], at["tx"], at["path"])
    a = paths.a[0].numpy()[:, 0, :, 0][where] + 1j * paths.a[1].numpy()[:, 0, :, 0][where]
    return at["chain"], a, paths.tau.numpy()[where], paths.doppler.numpy()[where]


def solved_both_ways(solver, scene, monkeypatch, chains, **more):
    """The chains (types, objects, triangles, edges) from the recorded program and from one that is built for this call."""
    evaluator, z = solver._chain_evaluator, np.zeros(len(chains[0]), np.uint32)
    again = lambda: rows(solver.evaluate_chains(scene, z, z, *chains, **more))
    recorded = again()
    with monkeypatch.context() as m:
        m.setattr(evaluator, "_decided_by", lambda *_: None)
        return recorded, again()


def test_recorded_programs_follow_a_moving_scene(street, monkeypatch):
    """The number of chains, the positions, a car's place and the velocity of the floor (one chain reflects on it) change
    from call to call. A program that was recorded for other values must give what one that is built for these gives, or a
    stale value would go unnoticed."""
    solver, rx, floor = rt.PathSolver(), street.get("rx"), street.get("floor")
    car = next(o for n, o in street.objects.items() if "car" in n)
    start = np.array(car.position.numpy()).ravel()
    rx.position = [10.0, -3.0, 1.5]
    chains = sorted(table(solver(street, seed=1, diffraction=False, **KW)))*20             # the same few over and over
    for k, count in enumerate((len(chains), 5, 5, len(chains), 17, len(chains))):
        rx.position = [10.0 + 0.02 * k, -3.0, 1.5]
        car.position = (start + [0.0, 0.01 * k, 0.0]).tolist()
        floor.velocity = [0.0, 0.0, 3.0 * k]
        some = [np.array([c[i] for c in chains[:count]], np.uint32) for i in range(3)]
        fast, new = solved_both_ways(solver, street, monkeypatch, some, diffraction=False)
        assert all(np.array_equal(x, y) for x, y in zip(fast, new)) and len(new[0]) >= count // 2
        assert (np.abs(new[3]).max() > 10 * k) == (k > 0)                                  # 3 m/s are tens of Hz here
    assert len(solver._chain_evaluator._recordings) == 3                                   # three sizes, recorded once each
    car.position, floor.velocity = start.tolist(), [0.0, 0.0, 0.0]


def test_a_recorded_program_is_used_for_nothing_else(monkeypatch):
    """Everything that decides the result changes between two calls with the same chains. Some of it Dr.Jit cannot see, such as
    the carrier or a number inside someone's antenna pattern, and some plain options it takes for each other."""
    gain = [1.0]

    class Mine(rt.AntennaPattern):
        def __init__(self):
            self.patterns = [lambda theta, phi: (mi.Complex2f(gain[0] * dr.ones(mi.Float, dr.width(theta)), 0), mi.Complex2f(0, 0))]
    import drjit as dr
    import mitsuba as mi
    rt.register_antenna_pattern("mine", Mine)
    scene = rt.load_scene(rt.scene.simple_street_canyon_with_cars, merge_shapes=False)
    array = lambda pattern: rt.PlanarArray(num_rows=1, num_cols=1, pattern=pattern, **({} if pattern == "mine" else {"polarization": "V"}))
    scene.frequency, scene.tx_array, scene.rx_array = 3.5e9, array("iso"), array("iso")
    scene.add(rt.Transmitter("tx", position=[-30.0, 0.0, 10.0]))
    scene.add(rt.Receiver("rx", position=[10.0, -3.0, 1.5]))
    solver, new = rt.PathSolver(), rt.RadioMaterial("new", relative_permittivity=9.0, conductivity=0.0, thickness=0.02)
    paths = solver(scene, seed=1, **{**KW, "max_depth": 2}, diffraction=True)
    T, O, P = (np.asarray(x.numpy())[:, 0, 0].T for x in (paths.interactions, paths.objects, paths.primitives))
    chains = [np.repeat(np.where(T == 0, 0, x), 3, 0) for x in (T, O, P)] + [np.tile([0, 1, 2], len(T))]              # every edge
    materials = [m for m in scene.radio_materials.values() if m.is_used]
    met = [o for o in scene.objects.values() if o.object_id in set(O[T != 0].tolist())]
    options = dict(edge_diffraction=False, diffraction_lit_region=False, strict_objects=True)

    def every(attribute, value):
        for m in materials:
            m.frequency_update_callback = None
            setattr(m, attribute, value)
    changes = {"first": lambda: None, "nothing": lambda: None, "carrier": lambda: setattr(scene, "frequency", 10e9), "carrier back": lambda: setattr(scene, "frequency", 3.5e9),
               "lit region": lambda: options.update(diffraction_lit_region=True), "edges": lambda: options.update(edge_diffraction=True),
               "lit region off": lambda: options.update(diffraction_lit_region=False), "thickness": lambda: every("thickness", 0.013),
               "conductivity": lambda: every("conductivity", 0.5), "scattering": lambda: every("scattering_coefficient", 0.6),
               "material of the objects": lambda: [setattr(o, "radio_material", new) for o in met],
               "another one": lambda: [setattr(o, "radio_material", materials[0]) for o in met],
               "antenna": lambda: setattr(scene, "tx_array", array("tr38901")), "own antenna": lambda: setattr(scene, "tx_array", array("mine")),
               "a number inside it": lambda: gain.__setitem__(0, 2.0), "iso again": lambda: setattr(scene, "tx_array", array("iso")),
               "objects removed": lambda: scene.edit(remove=[o.name for o in scene.objects.values() if "car" in o.name])}
    before = None
    for name, change in changes.items():
        change()
        if name == "objects removed":                                                                   # their numbers are gone
            left = {o.object_id for o in scene.objects.values()}
            keep = [bool(set(o[t != 0].tolist()) <= left) for t, o in zip(chains[0], chains[1])]
            chains = [x[keep] for x in chains]
        recorded, fresh = solved_both_ways(solver, scene, monkeypatch, chains, **options)
        assert all(np.array_equal(x, y) for x, y in zip(recorded, fresh)), name
        same = before is not None and len(before[1]) == len(fresh[1]) and np.allclose(before[1], fresh[1], rtol=1e-3)
        assert before is None or same == (name in ("nothing", "edges")), name          # the others must matter; no edge is free here
        before = fresh


def test_every_material_of_the_package_can_be_recorded(street, recwarn):
    """A scene with an absorber, which has no scattering pattern, is solved as fast as any other. One with a material of
    somebody else is not, and says so."""
    car = next(o for n, o in street.objects.items() if "car" in n)
    before, solver, z = car.radio_material, rt.PathSolver(), np.zeros(1, np.uint32)
    look = lambda: solver.evaluate_chains(street, z, z, [[0]], [[0]], [[0]], diffraction=False)
    car.radio_material = rt.AbsorberRadioMaterial("absorber")
    look()
    assert solver.num_unrecorded == 0 and not [w for w in recwarn if "slower" in str(w.message)]

    class Mine(rt.RadioMaterial):
        pass
    car.radio_material = Mine("mine", relative_permittivity=2.0)
    with pytest.warns(UserWarning, match="ten times slower"):
        look()
    assert solver.num_unrecorded == 1
    car.radio_material = before


def test_another_scene_in_the_process_does_no_harm(street, monkeypatch):
    """A server loads one scene after the other. What is left of the first one, here with changed materials and without its cars, is
    still known to Dr.Jit when the second one is solved."""
    chain, z = [[[0], [1]], [[0], [street.get("floor").object_id]], [[0], [0]]], np.zeros(2, np.uint32)

    def use(scene, solver):
        chain[1][1][0] = scene.get("floor").object_id
        return solved_both_ways(solver, scene, monkeypatch, chain, diffraction=False)

    def first():
        scene, solver = rt.load_scene(rt.scene.simple_street_canyon_with_cars, merge_shapes=False), rt.PathSolver()
        scene.tx_array = scene.rx_array = street.tx_array
        scene.add(rt.Transmitter("tx", position=[-30.0, 0.0, 10.0]))
        scene.add(rt.Receiver("rx", position=[10.0, -3.0, 1.5]))
        use(scene, solver)
        for name, value in (("conductivity", 0.5), ("scattering_coefficient", 0.6)):
            for m in [m for m in scene.radio_materials.values() if m.is_used]:
                m.frequency_update_callback = None
                setattr(m, name, value)
            use(scene, solver)
        scene.edit(remove=[o.name for o in scene.objects.values() if "car" in o.name])
        use(scene, solver)
    first()
    street.get("rx").position = [10.0, -3.0, 1.5]
    recorded, fresh = use(street, rt.PathSolver())
    assert len(fresh[0]) == 2 and all(np.array_equal(x, y) for x, y in zip(recorded, fresh))
