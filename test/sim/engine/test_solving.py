"""What counts as a path when known chains are solved, on scenes of a few plates."""
import numpy as np
import pytest
from small_scenes import GLASS, METAL, World, chain_table, live, make_stage, plate, walls

from sionna.rt.sim.data.rawpaths import DIFFRACTION, DIFFUSE, REFRACTION, SPECULAR
from sionna.rt.sim.data.tracing import TraceConfig
from sionna.rt.sim.engine.chains import ChainPool, edge_between, launched_chains
from sionna.rt.sim.engine.diffuse import active_chains, diffuse_chains_of, extra_columns, solve_diffuse
from sionna.rt.sim.engine.launch import Launcher
from sionna.rt.sim.engine.passes import TracePass
from sionna.rt.sim.engine.solve import solve_chains

pytestmark = pytest.mark.slow
TRACE = dict(max_depth=2, samples_per_src=4_000_000, diffraction=True, seed=5)


def solve(stage, trace, table, t_ms=0, **more):
    return solve_chains(stage, trace, [table], [np.arange(len(table["ue"]))], t_ms, **more)[0]


def test_the_third_pass_goes_only_through_what_may_transmit(tmp_path):
    """One chain says "through the pane" for two users. For the second one a wall stands where the pane would have to be.
    The image method takes any surface for a transmission, so only the pass can tell that this is no path."""
    stage = make_stage({"pane": (plate(tmp_path, "pane", [0, -1, 0], [0, 2, 0], [0, 0, 3]), GLASS),
                        "wall": (plate(tmp_path, "wall", [0, 2, 0], [0, 2, 0], [0, 0, 3]), GLASS)},
                       [-5, 0, 1.5], World([[5, 0, 1.5], [5, 6, 1.5]]))
    pane, wall = live(stage, "pane"), live(stage, "wall")
    table = chain_table([(ue, [(REFRACTION, pane, 0)], -1) for ue in (0, 1)])
    only_pane = TracePass(3, TraceConfig(refraction=True), transmitting=frozenset([pane]))
    assert solve(stage, only_pane, table)["chain"].tolist() == [0]
    both = TracePass(3, TraceConfig(refraction=True), transmitting=frozenset([pane, wall]))
    assert solve(stage, both, table)["chain"].tolist() == [0, 1]


def test_the_third_pass_must_know_what_may_transmit():
    with pytest.raises(ValueError, match="may go through"):
        TracePass(3, TraceConfig(refraction=True))


@pytest.fixture(scope="module")
def corner(tmp_path_factory):
    """A plate, which has free edges, and two walls that meet in a wedge; one user in the shadow of each and one that sees all."""
    folder = tmp_path_factory.mktemp("corner")
    files = {"plate": plate(folder, "plate", [0, 2, 0], [0, 2, 0], [0, 0, 3]), "corner": walls(folder, "corner", [(0, -8), (0, -4), (6, -4)], 6.0)}
    return make_stage({k: (file, METAL) for k, file in files.items()}, [-5, -6, 1.5], World([[3, 8.4, 1.5], [3, -3, 2.0], [-3, 1, 1.5]]))


def test_solving_knows_the_same_diffraction_as_launching(corner):
    """Whatever the settings of diffraction: every launched chain is a path again when it is solved, and the chains of the most
    generous launch give no path that a launch with these settings does not find."""
    counts = {}
    trace = lambda edges, lit: TracePass(1, TraceConfig(**TRACE, edge_diffraction=edges, diffraction_lit_region=lit))
    launch = lambda pass1: launched_chains(corner, Launcher(corner.scene, pass1.trace), pass1, corner.stations[0], corner.users(0), 5)[0]
    every = launch(trace(True, True))
    for settings in ((False, False), (False, True), (True, False), (True, True)):
        chosen = trace(*settings)
        launched = launch(chosen)
        own, other = solve(corner, chosen, launched), solve(corner, chosen, every)
        assert {*own["chain"].tolist(), *own["alias"][:, 0].tolist()} == set(range(len(launched["ue"])))
        lengths = [sorted(zip(table["ue"][x["chain"]].tolist(), (x["tau"] * 3e8).round(3))) for x, table in ((own, launched), (other, every))]
        assert np.allclose(*lengths, atol=2e-3)
        counts[settings] = int((launched["types"][own["chain"]] == DIFFRACTION).any(1).sum())
    assert 0 < counts[False, False] < counts[False, True] < counts[True, True] and counts[True, False] < counts[True, True]


def test_an_edge_is_named_by_its_ends(corner):
    """Also where a path diffracts in a corner, which lies on two edges of the triangle."""
    import mitsuba as mi
    mesh = corner.scene.objects["plate"].mi_mesh
    corners = np.array(mi.traverse(mesh)["vertex_positions"]).reshape(-1, 3)
    faces = np.array(mi.traverse(mesh)["faces"]).reshape(-1, 3)
    for prim, face in enumerate(faces):
        ends = {frozenset(face[[k, (k + 1) % 3]].tolist()) for k in range(3)}
        named = {int(edge_between([live(corner, "plate")], [prim], [corners[min(e)]], [corners[max(e)]])[0]): e for e in ends}
        assert len(named) == 3                                                   # three edges, three numbers


def test_what_a_body_did_is_gone_with_it(tmp_path):
    """A body that leaves is put 1 km below the ground. A chain on it must not be solved there, nor where it stood."""
    file = plate(tmp_path, "body", [-2, -2, 1], [4, 0, 0], [0, 4, 0])
    world = World([[5, 0, 5]], [{"file": file, "entry": "concrete_wall"}], present=lambda t: [t < 10])
    stage = make_stage({}, [-5, 0, 5], world)
    body = live(stage, "body-0")
    mirror = chain_table([(0, [(SPECULAR, body, prim)], -1) for prim in (0, 1)])
    trace = TracePass(1, TraceConfig(**TRACE))
    assert len(solve(stage, trace, mirror, 0)["chain"]) == 1 and len(solve(stage, trace, mirror, 10)["chain"]) == 0

    rough = TracePass(2, TraceConfig(max_depth=1, samples_per_src=20_000, diffuse_reflection=True, specular_reflection=False,
                                     diffraction=False, seed=5))
    users, station = stage.users(0), stage.stations[0]
    launcher, pool = Launcher(stage.scene, rough.trace), ChainPool(1, extra_columns(1))
    pose = stage.pose(0)
    for _, _, paths, _ in launcher.launches(station["position"], np.zeros(3), users.position, tx_ports=rough.ports, rx_velocities=users.velocity):
        pool.add(diffuse_chains_of(paths, stage, pose, users), 0)
    table = pool.table()
    assert len(pool) > 100 and (table["types"] == DIFFUSE).all() and (table["objects"] == body).all()
    count = [len(solve_diffuse(stage, station, rough.ports, table, active_chains(pool, users, t, 0, 100), t, 20_000)["chain"]) for t in (0, 9, 10)]
    assert count[0] == count[1] == len(pool) and count[2] == 0


def test_a_path_has_the_same_name_in_every_process(tmp_path):
    """A checkpoint keeps the hash of what a path does. Another process gives the objects other live ids, as a second scene
    in this one does."""
    pane = plate(tmp_path, "pane", [0, -1, 0], [0, 2, 0], [0, 0, 3]), METAL
    kinds, ids = [], []
    for _ in range(2):
        stage = make_stage({"pane": pane}, [-5, 0, 1.5], World([[-5, 0.5, 1.5]]))
        ids.append(live(stage, "pane"))
        kinds.append(solve(stage, TracePass(1, TraceConfig(**TRACE)), chain_table([(0, [(SPECULAR, ids[-1], prim)], -1) for prim in (0, 1)]))["kind"].tolist())
    assert ids[0] != ids[1] and len(kinds[0]) == 1 and kinds[0] == kinds[1]


def test_solving_never_falls_back_to_the_slow_way(tmp_path):
    """A scene with an absorber, a moving body and glass is solved at ten instants by one recorded program. Without one the result
    is the same and takes ten times longer, which no other test would notice."""
    bodies = [{"file": plate(tmp_path, "shell", [2, -1, 0], [0, 2, 0], [0, 0, 1]), "entry": "vehicle_absorber"},
              {"file": plate(tmp_path, "window", [2, -1, 1], [0, 2, 0], [0, 0, 1]), "entry": "vehicle_glass"}]
    stage = make_stage({"pane": (plate(tmp_path, "pane", [0, -1, 0], [0, 2, 0], [0, 0, 3]), GLASS)}, [-5, 0.5, 1.5],
                       World([[-5, -0.5, 1.5]], bodies))
    table = chain_table([(0, [(SPECULAR, live(stage, "pane"), prim)], -1) for prim in (0, 1)])
    for t in range(10):
        assert len(solve(stage, TracePass(1, TraceConfig(**TRACE)), table, t)["chain"]) == 1
    assert stage.solver.num_unrecorded == 0 and len(stage.solver._chain_evaluator._recordings) == 1
