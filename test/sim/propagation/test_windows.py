"""Moving panes let paths through (needs a GPU): one pane against the slab formula, and a user inside a car."""
import json

import numpy as np
import pytest

from sionna.rt.sim.data.rawpaths import REFRACTION, RawPaths
from sionna.rt.sim.propagation import transmitting_ids
from sionna.rt.sim.propagation.materials import entry_law, load_library, slab_coefficients_np
from sionna.rt.sim.propagation.transmission import transmitted_mask
from sionna.rt.sim.world.agents import AgentObjects
from sionna.rt.sim.world.generated import assets_folder
from sionna.rt.sim.world.mesh import write_ply
from sionna.rt.sim.world.users import MOUNTS

CARRIER, LIB = 3.5e9, load_library(3)
JOB = {"pass3.transmit_entries": ["vehicle_glass"], "library_version": 3}


@pytest.fixture(scope="module")
def rt():
    import drjit as dr
    try:
        import sionna.rt
        dr.eval(sionna.rt.scene_utils.mi.Float(1.0) + 1)
    except Exception as e:                                                   # neither CUDA nor LLVM
        pytest.skip(f"no backend to trace with: {e}")
    return sionna.rt


def trace(rt, scene, tx, rx, velocity=(0, 0, 0), **more):
    """The paths from tx to rx with vertical and horizontal ports at both ends."""
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    for name in [*scene.transmitters, *scene.receivers]:
        scene.remove(name)
    scene.add(rt.Transmitter("tx", position=list(map(float, tx))))
    scene.add(rt.Receiver("rx", position=list(map(float, rx)), velocity=list(map(float, velocity))))
    how = dict(max_depth=3, samples_per_src=1_000_000, synthetic_array=True, los=True, specular_reflection=True, diffuse_reflection=False,
               refraction=True, diffraction=False, seed=1)
    return RawPaths.from_sionna(rt.PathSolver()(scene, **{**how, **more}))


def moving(rt, parts, yaw=0.0, velocity=(0, 0, 0)):
    """(scene, bodies): one body at the origin."""
    scene = rt.load_scene()
    scene.frequency = CARRIER
    bodies = AgentObjects(scene, [{"agent": 0, "part": n, "name": f"agent0__{n}", "entry": e, "ply": str(p)} for n, e, p in parts], LIB, CARRIER)
    bodies.set_poses(np.zeros((1, 3)), np.array([yaw]), np.array([velocity], float), np.array([True]))
    return scene, bodies


@pytest.mark.parametrize("degrees", [0, 30, 55, 75])
def test_a_moving_pane_passes_what_the_slab_formula_says(rt, tmp_path, degrees):
    """An upright pane on the path, turned by `degrees`: the vertical field is TE, the horizontal one TM."""
    write_ply(tmp_path / "pane.ply", np.array([[0, -20, -5], [0, 20, -5], [0, 20, 5], [0, -20, 5.0]]), np.array([[0, 1, 2], [0, 2, 3]]))
    scene, bodies = moving(rt, [("pane", "vehicle_glass", tmp_path / "pane.ply")], np.radians(degrees), (10, 0, 0))
    ids = transmitting_ids(JOB, scene, bodies)
    raw = trace(rt, scene, (-20, 0.3, 0.2), (20, 0.3, 0.2))
    keep, stats = transmitted_mask(raw, ids)
    assert len(ids) == 1 and keep.sum() == 1 and stats["paths_dropped_other_objects"] == 0
    a = raw.a[0, :, :, np.nonzero(keep[0])[0][0]]
    free = 299792458 / CARRIER / (4 * np.pi * 40)
    _, eps, sigma, thickness = entry_law(LIB, "vehicle_glass", 3.5)
    _, _, te, tm = slab_coefficients_np(eps, sigma, thickness, CARRIER, np.radians(degrees))
    assert np.abs(np.diag(a)) / free == pytest.approx([abs(te[0]), abs(tm[0])], rel=2e-3) and np.abs(a[0, 1]) < 1e-3 * free
    assert raw.doppler[keep] == pytest.approx(0, abs=1e-3)                   # a pane that a wave passes straight adds no Doppler shift


def car(asset):
    parts = json.loads((assets_folder() / "assets.json").read_text())["assets"][asset]["parts"]
    return [(p["name"], p["material"], assets_folder() / p["ply"]) for p in parts]


def test_a_user_in_a_car_is_reached_through_its_windows_only(rt):
    scene, bodies = moving(rt, car("car_glass"))
    phone, side = np.array(MOUNTS["car"]), np.array([0.0, -40.0, 2.0])
    closed = trace(rt, scene, phone + side, phone, refraction=False)
    assert not closed.valid.any()
    raw = trace(rt, scene, phone + side, phone)
    keep, _ = transmitted_mask(raw, transmitting_ids(JOB, scene, bodies))
    loss = -10 * np.log10(np.where(keep, raw.path_power(), 0).sum() / (2 * (299792458 / CARRIER / (4 * np.pi * np.linalg.norm(side))) ** 2))
    assert 0 < loss < 4                                                       # one pane of 4 mm takes about 2 dB
    assert not transmitted_mask(raw, transmitting_ids({**JOB, "pass3.transmit_entries": []}, scene, bodies))[0].any()


def test_a_car_that_is_entered_through_glass_is_entered_through_all_its_panes(rt):
    """Straight through the coated windscreen of the saloon, whose side windows alone the job names: over 30 dB weaker, and not dropped."""
    scene, bodies = moving(rt, car("saloon"))
    phone = np.array(json.loads((assets_folder() / "assets.json").read_text())["assets"]["saloon"]["ue_mount_m"])
    ids = transmitting_ids({**JOB, "pass3.transmit_entries": ["vehicle_film_glass"]}, scene, bodies)
    names = {o.name: int(o.object_id) for o in bodies.objs}
    assert ids == {names["agent0__saloon_windows"], names["agent0__saloon_windscreen"]}
    station = phone + [30.0, 0.0, 3.0]
    scene.tx_array = scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    scene.add(rt.Transmitter("s", position=station.tolist()))
    scene.add(rt.Receiver("u", position=phone.tolist()))
    screen = names["agent0__saloon_windscreen"]
    paths = rt.PathSolver().evaluate_chains(scene, [0, 0], [0, 0], [[REFRACTION], [REFRACTION]], [[screen], [screen]], [[0], [1]], strict_objects=False)
    raw = RawPaths.from_sionna(paths)
    keep, _ = transmitted_mask(raw, ids)
    loss = 10 * np.log10(2 * (299792458 / CARRIER / (4 * np.pi * np.linalg.norm(station - phone))) ** 2 / np.where(keep, raw.path_power(), 0).max())
    assert keep.any() and 32 < loss < 36.2                                    # 36 dB square on, less for the field in the plane of a slanted screen


def test_an_entry_that_is_no_sheet_is_refused(rt):
    scene, bodies = moving(rt, car("car_glass"))
    with pytest.raises(ValueError, match="thin_sheet"):
        transmitting_ids({**JOB, "pass3.transmit_entries": ["vehicle_metal"]}, scene, bodies)
