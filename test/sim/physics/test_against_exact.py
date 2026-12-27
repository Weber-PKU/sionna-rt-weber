"""Is this build of the ray tracer right? Simple bodies against exact solutions, and our channels against Sionna's own.

    python -m pytest test/sim/physics            about a minute on a GPU

Run it once on every new installation, driver or card. No site is needed.
"""
import math
from dataclasses import replace

import numpy as np
import pytest
from exact import CARRIER, WAVELENGTH, cylinder, nmse_db, wedge

import mitsuba as mi
import sionna.rt as rt
from sionna.rt.sim.data.antenna import Antenna, angles, rotation
from sionna.rt.sim.data.devices import ISO_VH, ArraySpec, look_at_orientation
from sionna.rt.sim.data.presets import build
from sionna.rt.sim.data.rawpaths import RawPaths
from sionna.rt.sim.data.synth import synthesize
from sionna.rt.sim.data.tracing import GuardConfig, TraceConfig
from sionna.rt.sim.engine.launch import Launcher
from sionna.rt.sim.propagation.materials import itu_law, slab_coefficients_np, vegetation_permittivity

LIVE_WOOD = vegetation_permittivity(CARRIER / 1e9, 0.5)
METAL = (1.0, 1e7)


# ------------------------------------------------------------------------------------------------ small scenes
def prism(folder, corners, half_height: float, material: tuple) -> rt.Scene:
    """A vertical prism over the polygon `corners`, walked round counter-clockwise, made of a half-space of (eps_r, sigma)."""
    n, z = len(corners), half_height
    points = [(*p, -z) for p in corners] + [(*p, z) for p in corners] + [(*np.mean(corners, 0), -z), (*np.mean(corners, 0), z)]
    faces = []
    for i in range(n):
        j = (i + 1) % n
        faces += [(i, j, n + j), (i, n + j, n + i), (2 * n, j, i), (2 * n + 1, n + i, n + j)]
    (folder / "body.ply").write_text(
        f"ply\nformat ascii 1.0\nelement vertex {len(points)}\nproperty float x\nproperty float y\nproperty float z\nelement face {len(faces)}\n"
        "property list uchar int vertex_indices\nend_header\n" + "".join(f"{x} {y} {z}\n" for x, y, z in points) + "".join(f"3 {a} {b} {c}\n" for a, b, c in faces))
    return scene_of(folder, "body", rt.RadioMaterial(name="made_of", thickness=1.0, relative_permittivity=material[0], conductivity=material[1]))


def scene_of(folder, name: str, material) -> rt.Scene:
    (folder / "scene.xml").write_text(f'<scene version="2.1.0"><bsdf type="itu-radio-material" id="mat-x"><string name="type" value="concrete"/></bsdf>'
                                      f'<shape type="ply" id="{name}"><string name="filename" value="{name}.ply"/><ref id="mat-x" name="bsdf"/></shape></scene>')
    scene = rt.load_scene(str(folder / "scene.xml"))
    scene.frequency = CARRIER
    for o in scene.objects.values():
        o.radio_material = material
    scene.tx_array = scene.rx_array = ISO_VH.to_sionna()
    return scene


def fields(scene, station, users, **how) -> tuple[np.ndarray, RawPaths]:
    """Field [user, port] relative to that of the same link in free space, for V then H at both ends; and the paths. Launched
    as every run does it, so that no path is lost."""
    raw = Launcher(scene, TraceConfig(**{"max_depth": 1, "samples_per_src": 50_000_000, **how}), GuardConfig(batch=64)).trace(station, np.zeros(3), np.asarray(users))
    total = (raw.a * np.exp(-2j * np.pi * CARRIER * raw.tau.astype(float))[:, None, None]).sum(-1)
    d = np.linalg.norm(np.asarray(users) - np.asarray(station), axis=1)
    free = WAVELENGTH / (4 * np.pi * d) * np.exp(-2j * np.pi * d / WAVELENGTH)
    return np.stack([total[:, 0, 0] / free, -total[:, 1, 1] / free], 1), raw          # two upright antennas have opposite H


# ------------------------------------------------------------------------------------------------ diffraction
@pytest.mark.parametrize("interior, material, worst_db", [(90, METAL, -38), (120, LIVE_WOOD, -30), (150, LIVE_WOOD, -30), (60, METAL, -35)])
def test_the_field_around_an_edge(tmp_path, interior, material, worst_db):
    """A corner lit from one side: the field all around it, in light and shadow, for both polarisations. Upstream Sionna 2.2.1
    has -19.5 dB at the metal corner and finds no path at all behind edges wider than 90 degrees."""
    radius, distance, n = 10.0, 100.0, 2 - interior / 180
    a, long = math.radians(interior), 60.0
    corners = [(0, 0), (long * math.cos(a), -long * math.sin(a)), (long, 0)]                  # the edge stands at the origin
    source = (n - 1) * math.pi / 2                                                            # grazes one face, the other is dark
    phi = np.radians(np.arange(0.63, math.degrees(n * math.pi), 1.0))
    ring = lambda r, x: np.stack([r * np.cos(x), r * np.sin(x), np.zeros_like(x)], -1)
    got, raw = fields(prism(tmp_path, corners, 20.0, material), ring(distance, np.array(source)), ring(radius, phi))
    d = np.linalg.norm(ring(radius, phi) - ring(distance, np.array(source)), axis=1)
    incident = distance / d * np.exp(-2j * np.pi * (d - distance) / WAVELENGTH)
    dark = phi > source + math.pi
    assert dark.sum() > 10 and raw.valid[dark].any(1).all(), "every point in the shadow has a diffracted path"
    for k, te in enumerate((True, False)):
        want = wedge(phi, source, interior, *material, te, radius, distance)[0]
        assert nmse_db(got[:, k] * incident, want) < worst_db, "V" if te else "H"


def test_a_tree_trunk_of_twelve_sides_scatters_like_a_cylinder(tmp_path):
    """The scattered field around a trunk of 20 cm radius, away from the forward direction: at the typical angle, and the power
    over the sectors behind and beside it."""
    a, radius, sides = 0.2, 5.0, 12
    r = a * math.pi / sides / math.sin(math.pi / sides)
    corners = [(r * math.cos(t), r * math.sin(t)) for t in 2 * math.pi * np.arange(sides) / sides]
    phi = np.radians(np.arange(45.5, 315, 2.0))
    users = np.stack([radius * np.cos(phi), radius * np.sin(phi), np.zeros_like(phi)], -1)
    got, _ = fields(prism(tmp_path, corners, 10.0, LIVE_WOOD), (-200, 0, 0), users, max_depth=2)
    x, y = np.abs(got[:, 0] - 1) ** 2, np.abs(cylinder(phi, a, radius, *LIVE_WOOD)) ** 2
    back = np.abs(np.degrees(phi) - 180) <= 45
    assert abs(np.median(10 * np.log10(x / y))) < 0.4
    assert all(abs(10 * np.log10(x[m].mean() / y[m].mean())) < 0.6 for m in (back, ~back))


# ------------------------------------------------------------------------------------------------ transmission
@pytest.mark.parametrize("material, thickness", [("glass", 0.006), ("glass", 0.03), ("wood", 0.04)])
def test_a_pane_lets_through_what_the_slab_formula_says(tmp_path, material, thickness):
    a, b, c, d = itu_law(material, CARRIER / 1e9)
    eps_r, sigma = a * (CARRIER / 1e9) ** b, c * (CARRIER / 1e9) ** d
    (tmp_path / "pane.ply").write_text("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\nelement face 2\n"
                                       "property list uchar int vertex_indices\nend_header\n0 -90 -90\n0 90 -90\n0 90 90\n0 -90 90\n3 0 1 2\n3 0 2 3\n")
    scene = scene_of(tmp_path, "pane", rt.RadioMaterial(name="made_of", thickness=thickness, relative_permittivity=eps_r, conductivity=sigma))
    angle = np.radians(np.arange(0, 76, 5.0))
    users = np.stack([20 * np.cos(angle), 20 * np.sin(angle), np.zeros_like(angle)], -1)
    for i, u in enumerate(users):                                       # straight through the pane at each angle
        got, _ = fields(scene, -u, [u], samples_per_src=1_000_000, refraction=True, diffraction=False, specular_reflection=False)
        t_te, t_tm = slab_coefficients_np(eps_r, sigma, thickness, CARRIER, angle[i:i + 1])[2:]
        assert np.allclose(got[0], [t_te[0], t_tm[0]], atol=2e-3), math.degrees(angle[i])


# ------------------------------------------------------------------------------------------------ our channels against Sionna's
PANEL = ArraySpec(4, 8, 0.5, 0.5, "tr38901", "cross")
STATION, USER = [-33.0, 11.0, 32.0], [-10.0, 0.0, 1.5]


def trace(scene, tx, rx, station_turn, users, turns, speed=(0.0, 0.0, 0.0), station=STATION, **how):
    """Sionna's paths from a station to users with these antennas."""
    for name in [*scene.transmitters, *scene.receivers]:
        scene.remove(name)
    scene.tx_array, scene.rx_array = tx.to_sionna(), rx.to_sionna()
    scene.add(rt.Transmitter("s", position=station, orientation=[float(x) for x in station_turn]))
    for n, (user, turn) in enumerate(zip(users, turns)):
        scene.add(rt.Receiver(f"u{n}", position=[float(x) for x in user], orientation=[float(x) for x in turn], velocity=list(speed)))
    return rt.PathSolver()(scene, **{"refraction": False, "synthetic_array": True, "seed": 7, "max_num_paths_per_src": 2_000_000, **how})


def canyon():
    scene = rt.load_scene(rt.scene.simple_street_canyon)
    scene.frequency = CARRIER
    return scene


def as_traced(paths, ports=ISO_VH, turn=np.zeros(3)) -> RawPaths:
    return RawPaths.from_sionna(paths, {"frequency_hz": CARRIER, "tx": {"ports": ports.to_dict(), "orientation": np.asarray(turn, float).tolist()}, "rx_ports": ISO_VH.to_dict()})


@pytest.mark.parametrize("user", [ArraySpec(pattern="dipole", polarization="V"), ArraySpec(2, 2, 0.5, 0.5, "iso", "VH"), ArraySpec(3, 2, 0.4, 0.7, "tr38901", "cross")], ids=["dipole", "2x2 VH", "3x2 cross"])
@pytest.mark.parametrize("diffuse", [False, True])
def test_channels_made_of_paths_equal_those_of_sionna(diffuse, user):
    """A street canyon: paths traced between isotropic ports, then given the real antennas, against a trace with those antennas.
    The diffuse pass is traced with the station's own polarisation and orientation."""
    scene = canyon()
    for m in scene.radio_materials.values():
        m.scattering_coefficient = 0.3
    at, turned, speed = look_at_orientation(STATION, USER), np.array([0.3, -0.4, 0.2]), [0.0, 1.4, 0.0]
    f, times = np.linspace(-9e6, 9e6, 14), np.arange(4) * 1e-3
    how = dict(max_depth=2 if diffuse else 3, samples_per_src=200_000 if diffuse else 1_000_000, los=not diffuse, diffuse_reflection=diffuse, diffraction=not diffuse, speed=speed)
    want = trace(scene, PANEL, user, at, [USER], [turned], **how).cfr(frequencies=f.astype(np.float32), sampling_frequency=1e3, num_time_steps=4, normalize_delays=False, out_type="numpy")
    ports, turn = (ArraySpec(pattern="iso", polarization="cross"), at) if diffuse else (ISO_VH, np.zeros(3))
    raw = as_traced(trace(scene, ports, ISO_VH, turn, [USER], [np.zeros(3)], **how), ports, turn)
    got = np.asarray(synthesize(raw, PANEL, at, user, f, times, ue_orientations=[turned], device="numpy"))[0]        # [time, frequency, port]
    want = np.asarray(want)[0, :, 0].transpose(2, 3, 0, 1).reshape(4, 14, -1)                # [user port, station port, time, frequency]
    assert raw.valid.sum() > 10 and nmse_db(got, want) < (-45 if diffuse else -70)            # Sionna sums in single precision: -49 to -71 dB from run to run


def test_an_antenna_made_of_elements_equals_a_receiver_at_every_element():
    """The places and angles of the 3GPP phone: each element traced where it is, with its own lobe, against one trace to the centre.
    What remains is the bend of the waves over the phone."""
    scene, turned, f = canyon(), np.array([0.7, 0.5, -0.3]), np.linspace(-9e6, 9e6, 7)
    low = [0.0, 0.0, 8.0]                                                                     # between the walls, for reflections off them
    at = look_at_orientation(low, USER)
    phone = Antenna.of(build("handheld", {}, CARRIER)["antenna"], WAVELENGTH)
    phone = Antenna(tuple(replace(e, pattern="tr38901") for e in phone.elements))             # Sionna does not have the phone's own lobe
    how = dict(max_depth=3, samples_per_src=1_000_000, los=True, diffuse_reflection=False, diffraction=False, station=low)
    R = rotation(turned)
    places = np.asarray(USER) + phone.positions @ R.T
    turns = angles(R @ rotation(np.radians([e.orientation_deg for e in phone.elements])))
    each = trace(scene, PANEL, ArraySpec(pattern="tr38901", polarization="V"), at, places, turns, **how)
    want = np.asarray(each.cfr(frequencies=f.astype(np.float32), normalize_delays=False, out_type="numpy"))[:, 0, 0, :, 0].transpose(2, 0, 1)
    raw = as_traced(trace(scene, ISO_VH, ISO_VH, np.zeros(3), [USER], [np.zeros(3)], **how))
    got = np.asarray(synthesize(raw, PANEL, at, phone, f, ue_orientations=[turned], device="numpy"))[0, 0].reshape(7, 8, 64)
    print("NMSE of the phone against a receiver at every element:", nmse_db(got, want))
    assert raw.valid.sum() > 5 and nmse_db(got, want) < -25
