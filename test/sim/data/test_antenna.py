"""Antennas made of elements: ports, patterns, presets, and channels against sums written out by hand. No scene."""
import json

import numpy as np
import pytest

from sionna.rt.sim.data import antenna as an
from sionna.rt.sim.data import presets, synth
from sionna.rt.sim.data.antenna import Antenna, Element
from sionna.rt.sim.data.channel import diffuse_kinds, diffuse_mismatch, mismatched, unsolvable
from sionna.rt.sim.data.devices import ISO_VH, ArraySpec, wavelength
from sionna.rt.sim.data.metrics import layer_gain, strongest_layer
from sionna.rt.sim.data.synth import port_weights, synthesize_rows

FC = 3.5e9
LAM = wavelength(FC)
RNG = np.random.default_rng(5)


def unit(n):
    k = RNG.normal(size=(n, 3))
    return k / np.linalg.norm(k, axis=1, keepdims=True)


def paths(n):
    return dict(a=RNG.normal(size=(n, 2, 2)) + 1j * RNG.normal(size=(n, 2, 2)), tau=RNG.uniform(1e-7, 1e-6, n), fd=np.zeros(n), k_t=unit(n), k_r=unit(n))


def channel(p, station, user, station_turn=(0, 0, 0), user_turn=(0, 0, 0), device="numpy", freqs=(-5e6, 0.0, 7e6)):
    H = synthesize_rows(np.zeros(len(p["tau"]), int), p["a"], p["tau"], p["fd"], p["k_t"], p["k_r"], 1, frequency_hz=FC, traced_tx=ISO_VH,
                        traced_tx_orientation=np.zeros(3), traced_rx=ISO_VH, bs_array=station, bs_orientation=np.asarray(station_turn, float),
                        ue_array=user, ue_orientations=np.asarray(user_turn, float).reshape(1, 3), freqs_bb=freqs, device=device)
    n = [Antenna.of(x, LAM).num_ports for x in (user, station)]
    return np.asarray(H)[0, 0].reshape(len(freqs), *n)


@pytest.mark.parametrize("device", ["numpy", "cpu"])
def test_an_array_at_the_user_is_its_elements_one_by_one(device):
    """Port (slant, element) of a 2 x 2 array is a single element whose paths are longer or shorter by its place."""
    p, turn, user = paths(40), np.array([0.4, -0.7, 1.1]), ArraySpec(2, 2, 0.5, 0.5, "tr38901", "VH")
    H = channel(p, ArraySpec(4, 8, 0.5, 0.5, "tr38901", "cross"), user, (0.2, 0.1, 0), turn, device)
    assert H.shape == (3, 8, 64)
    places = Antenna.of(user, LAM).positions @ an.rotation(turn).T
    for m, place in enumerate(places):
        moved = {**p, "a": p["a"] * np.exp(2j * np.pi * p["k_r"] @ place / LAM)[:, None, None]}
        one = channel(moved, ArraySpec(4, 8, 0.5, 0.5, "tr38901", "cross"), user.element(), (0.2, 0.1, 0), turn)
        assert np.allclose(H[:, [m, 4 + m]], one, atol=1e-5 * np.abs(one).max())


def test_a_list_of_the_same_elements_is_the_array():
    p, array = paths(30), ArraySpec(3, 2, 0.6, 0.5, "patch", "cross")
    listed = Antenna.of(json.loads(json.dumps(Antenna.of(array, LAM).to_dict())), LAM)
    assert np.allclose(channel(p, array, array), channel(p, listed, listed), atol=1e-5)
    in_waves = {"elements": [{"position": list(x), "pattern": "patch", "polarization": "cross"} for x in an.array_places(array)], "unit": "wavelength"}
    assert np.allclose(channel(p, array, array), channel(p, Antenna.of(in_waves, LAM), array), atol=1e-5)


def test_elements_that_differ():
    """Each element has its own place, turn, pattern, polarisation, gain and phase; two share a port."""
    p, turn = paths(25), (0.3, 0.2, -0.4)
    elements = [Element((0.01, 0.02, 0.03), (30, 10, 5), "patch", "V", 7, -3.0, 40.0), Element((0.0, -0.05, 0.0), (-90, 0, 90), "handheld", "VH"),
                Element((-0.02, 0.0, 0.01), (10, 80, 0), "hw_dipole", "H", 7, 1.0, -20.0)]
    H = channel(p, ArraySpec(polarization="V"), Antenna(tuple(elements)), user_turn=turn)
    assert H.shape == (3, 3, 1) and Antenna(tuple(elements)).ports.tolist() == [[0, -1], [1, 2], [0, -1]]
    alone = []
    for e in elements:
        R = an.rotation(np.asarray(turn)) @ an.rotation(np.radians(e.orientation_deg))
        moved = {**p, "a": p["a"] * np.exp(2j * np.pi * p["k_r"] @ (an.rotation(np.asarray(turn)) @ e.position) / LAM)[:, None, None] * 10 ** (e.gain_db / 20) * np.exp(1j * np.radians(e.phase_deg))}
        alone.append(channel(moved, ArraySpec(polarization="V"), ArraySpec(pattern=e.pattern, polarization=e.polarization), user_turn=an.angles(R)))
    assert np.allclose(H[:, 0], (alone[0] + alone[2])[:, 0] / np.sqrt(2), atol=1e-5) and np.allclose(H[:, 1:], alone[1], atol=1e-5)


def test_circular_antennas_couple_with_their_own_hand():
    """Two antennas that face each other over free space: R hears R in full and nothing of L; V hears half of either."""
    k = np.array([[1.0, 0, 0]])
    fields = port_weights(ISO_VH, np.zeros(3), ISO_VH, np.zeros(3), k, "out")
    assert np.allclose(fields[0], np.eye(2))
    # free space hands on the field vector: at the user, V is the same vector and H the opposite one, as it looks the other way
    p = dict(a=np.array([[[1, 0], [0, -1]]], complex), tau=np.zeros(1), fd=np.zeros(1), k_t=k, k_r=-k)
    H = lambda t, r: abs(channel(p, ArraySpec(polarization=t), ArraySpec(polarization=r), user_turn=(np.pi, 0, 0), freqs=(0.0,))[0, 0, 0])
    assert H("R", "R") == pytest.approx(1) and H("L", "L") == pytest.approx(1) and H("R", "L") == pytest.approx(0, abs=1e-6) and H("L", "R") == pytest.approx(0, abs=1e-6)
    assert H("R", "V") == pytest.approx(np.sqrt(0.5)) and H("H", "L") == pytest.approx(np.sqrt(0.5))


@pytest.mark.parametrize("pattern", ["iso", "dipole", "hw_dipole", "monopole", "tr38901", "handheld", "patch", "cos1", "cos4", "cos40"])
def test_patterns_radiate_the_power_they_get(pattern):
    x, y, z, w = an._directions(160)
    k = np.stack([x, y, z], -1).reshape(-1, 3)
    for polarization in ("V", "H", "R"):
        g = an.gain(Antenna((Element(pattern=pattern, polarization=polarization),)), k, LAM)[:, 0]
        assert (g * w.ravel()).sum() / 4 / np.pi == pytest.approx(0.657 if pattern == "tr38901" else 1, abs=0.008)
        peak = next((i["peak_dbi"] for i in presets.PATTERN_INFO if i["id"] == pattern), None)
        if peak is not None:
            assert 10 * np.log10(g.max()) == pytest.approx(peak, abs=0.02)


def test_the_phone_pattern_is_that_of_3gpp():
    e = Antenna((Element(pattern="handheld"),))
    at = lambda theta, phi: 10 * np.log10(an.gain(e, [[np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)]], LAM)[0, 0])
    half = np.radians(62.5)
    assert at(np.pi / 2, 0) == pytest.approx(5.3) and at(np.pi / 2, half) == pytest.approx(2.3) and at(np.pi / 2 - half, 0) == pytest.approx(2.3)
    assert at(np.pi / 2, np.pi) == pytest.approx(5.3 - 22.5) and at(np.pi / 2 + half, half) == pytest.approx(-0.7)


def test_gain_of_all_ports_sent_together():
    a = Antenna.of(ArraySpec(1, 4, 0.5, 0.5, "iso", "V"), LAM)
    assert an.gain(a, [[1, 0, 0]], LAM).tolist() == [[pytest.approx(1)] * 4]
    assert an.gain(a, [[1, 0, 0], [0, 1, 0]], LAM, np.full(4, 0.5)) == pytest.approx([4, 0], abs=1e-9)


# ------------------------------------------------------------------------------------------------ ports
def test_ports_of_an_array_count_as_in_sionna():
    a = Antenna.of(ArraySpec(2, 3, polarization="cross"), LAM)
    assert a.num_ports == 12 and a.ports[:, 0].tolist() == list(range(6)) and a.ports[:, 1].tolist() == list(range(6, 12))


def test_what_is_refused():
    for bad, why in (([], "at least one"), ([{"pattern": "cos99"}], "cos"), ([{"polarization": "X"}], "polarization must be"), ([{"colour": 1}], "no field 'colour'"), ([{"position": [1, 2]}], "3 numbers"),
                     ([{"port": 1.5}], "whole number"), ([{"port": 1}, {"port": 1, "polarization": "VH"}], "one feed, or all two"), ([{"gain_db": float("nan")}], "a number"), (["x"], "an object")):
        with pytest.raises(ValueError, match=why):
            Antenna.of({"elements": bad}, LAM)
    with pytest.raises(ValueError, match="unit"):
        Antenna.of({"elements": [{}], "unit": "feet"}, LAM)


@pytest.mark.parametrize("ports", [1, 2, 3, 8])
def test_one_layer_for_any_number_of_ports(ports):
    H = (RNG.normal(size=(6, 5, ports, 16)) + 1j * RNG.normal(size=(6, 5, ports, 16))) * 1e-7
    s = np.linalg.svd(H, compute_uv=False)[..., 0]
    assert np.allclose(np.linalg.norm(strongest_layer(H.astype(np.complex64)), axis=-1), s, rtol=1e-4, atol=0) and np.allclose(layer_gain(H.astype(np.complex64)), (s ** 2).mean(-1), rtol=1e-4, atol=0)


# ------------------------------------------------------------------------------------------------ diffuse paths
STATION = {"name": "A", "orientation": [0.5, 0.1, 0.0], "traced_ports": {"pass2": {"polarization": "cross"}}}


def test_which_elements_stored_diffuse_paths_do_not_hold_for():
    same = [Element((0, y, 0), pattern=p, polarization="cross") for y, p in ((0.1, "patch"), (0.3, "tr38901"))]
    assert mismatched(STATION, Antenna(tuple(same))) == ([], []) and diffuse_mismatch(STATION, ArraySpec(8, 2, polarization="cross"), None) is None
    mixed = Antenna((*same, Element(polarization="V"), Element(orientation_deg=(20, 0, 0), polarization="cross")))
    assert mismatched(STATION, mixed) == ([2], [3]) and "1 of 4 elements" in diffuse_mismatch(STATION, mixed, None)
    assert mismatched(STATION, Antenna(tuple(same)), [0.5 + 2 * np.pi, 0.1, 0]) == ([], []) and mismatched(STATION, Antenna(tuple(same)), [0.6, 0.1, 0])[1] == [0, 1]
    # turned back by its elements, the antenna points as traced
    assert mismatched(STATION, Antenna((Element(orientation_deg=(-30, 0, 0), polarization="cross"),)), an.angles(an.rotation(np.array([0.5, 0.1, 0])) @ an.rotation(np.radians([30, 0, 0])))) == ([], [])


def test_the_parts_that_are_solved_apart():
    antenna = Antenna((Element(polarization="V"), Element(polarization="V", pattern="patch"), Element(polarization="H"), Element(orientation_deg=(90, 0, 0), polarization="V")))
    parts = diffuse_kinds(antenna, [0.2, 0, 0])
    assert [(p, some.kept) for p, _, some in parts] == [("V", (0, 1)), ("H", (2,)), ("V", (3,))] and np.allclose(parts[2][1], [0.2 + np.pi / 2, 0, 0])
    assert all(some.num_ports == 4 for *_, some in parts)
    p, whole = paths(20), None
    whole = channel(p, antenna, ISO_VH)
    assert np.allclose(sum(channel(p, some, ISO_VH) for *_, some in parts), whole, atol=1e-5)
    assert unsolvable(antenna) is None and "circular" in unsolvable(ArraySpec(polarization="RL"))


# ------------------------------------------------------------------------------------------------ presets
@pytest.mark.parametrize("preset", presets.PRESETS, ids=lambda p: p["id"])
def test_every_preset_and_choice_makes_an_antenna(preset):
    for params in [{}, *(q["params"] for q in preset["quick"])]:
        made = presets.build(preset["id"], params, FC)
        json.dumps(made)
        assert presets.as_elements(made["antenna"], FC)["elements"] and all(len(b["center"]) == len(b["size"]) == 3 for b in made["outline"])
    with pytest.raises(ValueError, match="no setting"):
        presets.build(preset["id"], {"nonsense": 1}, FC)


def ports_of(name, **params):
    return Antenna.of(presets.as_elements(presets.build(name, params, FC)["antenna"], FC), LAM)


def test_what_presets_say_of_their_ports():
    assert ports_of("array").num_ports == 8 and ports_of("subarrays").num_ports == 32 and len(ports_of("subarrays").elements) == 128 // 2
    assert ports_of("handheld").num_ports == 8 and ports_of("handheld", places=[1, 7, 3, 5]).num_ports == 4 and ports_of("cpe").num_ports == 8
    assert ports_of("handheld").aperture_m == pytest.approx(2 * np.hypot(0.075, 0.035)) and an.far_field_m(0.1655, LAM) == pytest.approx(0.64, abs=0.01)
    assert an.phase_error_deg(0.3, LAM, an.far_field_m(0.3, LAM)) == pytest.approx(22.5)


def test_phone_antennas_look_outwards_and_send_along_the_rim():
    phone = ports_of("handheld")
    for e, x in zip(phone.elements, phone.positions):
        R = an.rotation(np.radians(e.orientation_deg))
        out = R[:, 0]                                                           # where it looks: TR 38.901 rounds the corners to 25 degrees
        assert out @ x / np.linalg.norm(x) > 0.999 and abs(R[2, 2]) < 1e-9      # its z axis lies in the plane of the phone
    held = ports_of("handheld", grip="one_hand")
    assert [e.gain_db for e in held.elements] == [-0.7, -4.1, -3.3, -7.2, -10.8, -9.1, -0.7, -0.6]
    with pytest.raises(ValueError, match="28 GHz"):
        presets.build("handheld", {"grip": "one_hand"}, 28e9)


def test_a_subarray_looks_where_it_is_tilted():
    a = ports_of("subarrays", num_rows=8, num_cols=1, rows_per_port=8, pattern="iso", polarization="V", tilt_deg=12)
    down = np.radians(np.linspace(-40, 40, 801))
    g = an.gain(a, np.stack([np.cos(down), 0 * down, -np.sin(down)], -1), LAM)[:, 0]
    assert np.degrees(down[g.argmax()]) == pytest.approx(12, abs=0.15) and g.max() == pytest.approx(8, rel=1e-3)


# ------------------------------------------------------------------------------------------------ found in review
def test_every_polarisation_counts_the_same_ports_as_an_array_and_as_a_list():
    for polarization, feeds in an.FEEDS.items():
        array = ArraySpec(2, 3, pattern="patch", polarization=polarization)
        assert array.num_ports == Antenna.of(array, LAM).num_ports == 6 * len(feeds)
        assert channel(paths(5), array, array).shape == (3, array.num_ports, array.num_ports)


@pytest.mark.parametrize("pattern", ["patch", "tr38901", "hw_dipole"])
def test_a_pattern_scales_the_field_and_never_turns_it(pattern):
    """What lets stored diffuse paths, traced for one slant, serve any pattern."""
    w = port_weights(ArraySpec(polarization="cross"), np.zeros(3), ArraySpec(pattern=pattern, polarization="cross"), np.zeros(3), unit(300), "out")
    assert np.abs(w[:, 0, 1]).max() < 1e-12 and np.abs(w[:, 1, 0]).max() < 1e-12


@pytest.mark.parametrize("ports", [1, 2, 3, 8])
@pytest.mark.parametrize("level", [1e-7, 1e-12])
def test_one_layer_of_a_weak_link(ports, level):
    """Single precision once lost up to half of the amplitude of a two-port user at 1e-24, and with nearly separate ports at 1e-14."""
    H = ((RNG.normal(size=(300, 4, ports, 3)) + 1j * RNG.normal(size=(300, 4, ports, 3))) * level).astype(np.complex64)[..., :1 if ports < 3 else 3]
    s = np.linalg.svd(H.astype(complex), compute_uv=False)[..., 0]
    assert np.allclose(np.linalg.norm(strongest_layer(H).astype(complex), axis=-1), s, rtol=1e-5, atol=0) and np.allclose(layer_gain(H), (s ** 2).mean(-1), rtol=1e-5, atol=0)
    if ports == 2:
        apart = (np.array([[1, 0], [3e-9, 1]]) * level).astype(np.complex64)
        assert np.linalg.norm(strongest_layer(apart).astype(complex)) == pytest.approx(level, rel=1e-5)


def test_straight_up_has_the_azimuth_zero_as_in_sionna():
    k = np.array([[0, 5e-6, 1], [0, 2e-5, 1.0]])
    w = port_weights(ISO_VH, np.zeros(3), ISO_VH, [[0, 0.5, 0]] * 2, k, "out")
    near = port_weights(ISO_VH, np.zeros(3), ISO_VH, [[0, 0.5, 0]] * 2, [[0, 0, 1], [0, 1e-3, 1]], "out")
    assert np.allclose(w, near, atol=1e-2)


def test_diffuse_paths_traced_at_another_orientation():
    turned = {**STATION, "traced_orientation": {"pass2": [0, 0, 0]}}
    assert mismatched(turned, ArraySpec(polarization="cross"))[1] == [0] and mismatched(turned, ArraySpec(polarization="cross"), [0, 0, 0]) == ([], [])


def test_small_things():
    assert not an.known("cos4\n")
    with pytest.raises(ValueError, match="panels overlap"):
        presets.build("panels", {"num_cols": 8}, FC)
    with pytest.raises(ValueError, match="at least one"):
        Antenna((Element(),)).only([])
    listed = presets.as_elements({"num_rows": 1, "num_cols": 2, "orientation_deg": [0, 0, 9]}, FC)
    assert listed["orientation_deg"] == [0, 0, 9] and len(listed["elements"]) == 2


def test_one_layer_is_steady_where_the_first_port_hears_nothing():
    """The phase of the layer refers to the first port that hears anything; it once flipped by half a turn from one frequency to the next."""
    rng = np.random.default_rng(1)
    start, step = (rng.normal(size=(4, 16)) + 1j * rng.normal(size=(4, 16)) for _ in range(2))
    H = start + np.linspace(0, 0.3, 60)[:, None, None] * step
    H[:, 0] = 0
    h = strongest_layer(H)
    assert np.linalg.norm(np.diff(h, axis=0), axis=-1).max() < 0.05 * np.linalg.norm(h, axis=-1).min()


def test_the_largest_array_a_job_may_have():
    assert Antenna.of(ArraySpec(64, 64, polarization="cross"), LAM).num_ports == 8192


def test_patterns_registered_in_sionna(monkeypatch):
    dr, mi = pytest.importorskip("drjit"), pytest.importorskip("mitsuba")
    from sionna.rt import PolarizedAntennaPattern, register_antenna_pattern
    three = lambda theta, phi: mi.Complex2f(dr.full(mi.Float, 3, dr.width(theta)), 0)
    make = lambda *, polarization, polarization_model="tr38901_2": PolarizedAntennaPattern(v_pattern=three, polarization=polarization, polarization_model=polarization_model)
    from sionna.rt.antenna_pattern import antenna_pattern_registry as registry
    p = paths(12)
    complex_ = lambda theta, phi: mi.Complex2f(1, mi.Float(mi.TensorXf(np.ones(dr.width(theta), np.float32)).array))
    before = Antenna((Element(pattern="monopole"),))
    try:
        for name in ("cosecant", "monopole"):
            register_antenna_pattern(name, make)
        register_antenna_pattern("turning", lambda *, polarization, polarization_model="tr38901_2": PolarizedAntennaPattern(v_pattern=complex_, polarization=polarization, polarization_model=polarization_model))
        register_antenna_pattern("slanted", lambda *, polarization, polarization_model="tr38901_2": PolarizedAntennaPattern(v_pattern=three, polarization=polarization, polarization_model="tr38901_1"))
        cross, A = ArraySpec(polarization="cross"), synth.NUMPY
        response = lambda name: synth.port_response(A, cross, np.zeros(3), Antenna((Element(pattern=name, polarization="cross"),)), np.zeros(3), p["k_t"], LAM, "out", scales_only=True)
        assert response("cosecant").shape == (12, 2, 2)
        with pytest.raises(ValueError, match="turns the polarisation"):
            response("slanted")
        W = np.array([[[1, 0], [0, 1]], [[6e-11, -7e-11], [3e-11, 9e-11]]])        # a strong direction must not hide a weak one that is turned
        with monkeypatch.context() as m:
            m.setattr(synth, "_weights_by_sionna", lambda *_: W)
            with pytest.raises(ValueError, match="turns the polarisation"):
                response("cosecant")
        for polarization in ("V", "cross", "R", "RL"):
            assert np.allclose(channel(p, ISO_VH, ArraySpec(pattern="cosecant", polarization=polarization)), 3 * channel(p, ISO_VH, ArraySpec(polarization=polarization)), rtol=1e-3, atol=1e-3)
        with pytest.raises(ValueError, match="another name"):
            channel(p, ISO_VH, ArraySpec(pattern="monopole"))
        with pytest.raises(ValueError, match="another name"):
            channel(p, ISO_VH, before)                                          # made when the name was still ours
        # a complex pattern is conjugated at the user, the feeds are not: a circular port is the sum of the linear ones
        linear, circular = (channel(p, ISO_VH, ArraySpec(pattern="turning", polarization=x)) for x in ("VH", "RL"))
        assert np.allclose(circular, np.einsum("fl,ilt->ift", np.array(an.FEEDS["RL"]), linear), rtol=1e-3, atol=1e-3)
    finally:
        for name in ("cosecant", "monopole", "turning", "slanted"):
            if name in registry.list():
                registry.unregister(name)


def test_too_many_elements_are_refused_before_they_are_made(monkeypatch):
    monkeypatch.setattr(an, "array_places", lambda *_: pytest.fail("made"))
    monkeypatch.setattr(presets, "_places", lambda *_: pytest.fail("made"))
    for ask in (lambda: Antenna.of(ArraySpec(10 ** 9, 1), LAM), lambda: presets.build("panels", {"panels_v": 8, "panels_h": 8, "num_rows": 64, "num_cols": 64, "pitch_v": 10, "pitch_h": 10}, FC),
                lambda: Antenna.of({"elements": [None] * 5000}, LAM)):
        with pytest.raises(ValueError, match="4096 elements at most"):
            ask()


def test_one_layer_of_more_ports_than_the_station_has():
    """The smaller of the two squares is taken: 8192 user ports once asked for 14 GiB. A channel of zeros stays zero."""
    H = (RNG.normal(size=(2, 8192, 1)) + 1j * RNG.normal(size=(2, 8192, 1))).astype(np.complex64)
    H[1] = 0
    size = np.linalg.norm(H[..., 0], axis=-1)
    assert np.allclose(np.abs(strongest_layer(H)[:, 0]), size, rtol=1e-5) and layer_gain(H) == pytest.approx((size ** 2).mean(), rel=1e-5)


@pytest.mark.parametrize("rows", [0, -1, 2.0, True])
def test_rows_that_are_none(rows):
    with pytest.raises(ValueError, match="num_rows"):
        Antenna.of(ArraySpec(rows, 10 ** 9), LAM)


@pytest.mark.parametrize("kind", [np.int8, np.int16, np.int64])
def test_whole_numbers_of_numpy(kind):
    array = ArraySpec(kind(16), kind(16), polarization="VH")
    assert array.num_ports == Antenna.of(array, LAM).num_ports == 512 and type(array.num_ports) is int


@pytest.mark.parametrize("polarization", ["V", "H", "VH", "cross"])
def test_isotropic_ports_are_of_unit_length_and_at_right_angles(polarization):
    """Why the weights of traced ports need no equations to be solved."""
    k = np.concatenate([unit(500), [[0, 0, 1], [0, 0, -1], [1e-6, 0, 1], [1, 0, 0]]])
    E = synth._modes(np, "iso", an.SLANTS[polarization], an.rotation(np.array([0.4, -0.9, 0.3])), k)
    assert np.allclose(np.swapaxes(E, 1, 2) @ E, np.eye(E.shape[-1]), atol=1e-9) and np.allclose(np.einsum("nc,ncp->np", k, E), 0, atol=2e-5)
