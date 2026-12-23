#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for paths that go on specularly after a diffuse reflection"""

import numpy as np
import pytest

from sionna import rt
from sionna.rt import InteractionType, ITURadioMaterial
from sionna.rt.path_solvers.specular_suffix import SuffixSampler

D, S = InteractionType.DIFFUSE, InteractionType.SPECULAR
A, B = [3.0, 2.0, 1.0], [2.0, -1.0, 2.5]


@pytest.fixture(scope="module")
def scene():
    """A floor that only scatters, and a wall that is a mirror"""
    scene = rt.load_scene(rt.scene.floor_wall, merge_shapes=False)
    for name, scattering in (("floor", 1.0), ("wall", 0.0)):
        scene.get(name).radio_material = ITURadioMaterial(
            f"{name}-metal", "metal", thickness=0.01,
            scattering_coefficient=scattering)
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    return scene


def power(scene, tx, rx, types, **options):
    """Power and number of the paths with these interactions, over all ports"""
    for name in [*scene.transmitters, *scene.receivers]:
        scene.remove(name)
    scene.add(rt.Transmitter("tx", tx))
    scene.add(rt.Receiver("rx", rx))
    paths = rt.PathSolver()(scene, **{
        "max_depth": len(types), "samples_per_src": 2_000_000, "los": False,
        "diffuse_reflection": True, "refraction": False, **options})
    kinds = paths.interactions.numpy()[:, 0, 0]
    chosen = (kinds == np.array(types)[:, None]).all(0)\
        & paths.valid.numpy()[0, 0]
    a = paths.a[0].numpy() + 1j*paths.a[1].numpy()
    return (np.abs(a[..., chosen])**2).sum(), chosen.sum()


def test_diffuse_then_mirror_is_the_reciprocal_of_mirror_then_diffuse(scene):
    """The channel is the same in both directions. The way back meets the mirror
    first, which a launch finds without any help. A single launch scatters by
    1.5 % here, and a biased estimate of the probabilities showed as 8 %"""
    ratio = []
    for seed in range(8):
        back, _ = power(scene, B, A, [S, D], seed=seed)
        there, count = power(scene, A, B, [D, S], specular_suffixes=True,
                             seed=seed)
        assert count > 1000
        ratio.append(there/back)
    assert np.mean(ratio) == pytest.approx(1., abs=0.02)


def test_without_the_option_only_one_path_per_mirror_is_kept(scene):
    _, count = power(scene, A, B, [D, S])
    assert count <= 2


def test_other_diffuse_paths_do_not_change(scene):
    for types in ([D], [S, D]):
        plain, n = power(scene, B, A, types)
        with_option, m = power(scene, B, A, types, specular_suffixes=True)
        assert n == m > 1000 and with_option == pytest.approx(plain, rel=1e-3)


def quads(folder, corners):
    """A scene of quads {name: (four corners, scattering coefficient)}, all of
    metal"""
    scene = rt.load_scene()
    scene.frequency = 3.5e9
    for name, (points, scattering) in corners.items():
        file = folder/f"{name}.obj"
        file.write_text("".join(f"v {x} {y} {z}\n" for x, y, z in points)
                        + "f 1 2 3\nf 1 3 4\n")
        scene.edit(add=rt.SceneObject(
            fname=str(file), name=name, radio_material=ITURadioMaterial(
                f"{name}-metal", "metal", thickness=0.1,
                scattering_coefficient=scattering)))
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    return scene


def test_a_small_far_mirror_gives_its_whole_power(tmp_path):
    """A mirror of 25 cm, 10 m from a small patch that scatters: one ray in
    13,000 meets it. The receiver 1.5 m from the mirror sees the whole patch in
    it, and so gets what its mirror image would get directly. To count the hits
    of a fixed number of rays gave a third of this power."""
    patch = [(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)], 1.
    mirror = [(8, -.125, 5.875), (8, .125, 5.875), (8, .125, 6.125),
              (8, -.125, 6.125)], 0.
    # Between the patch and the receiver, so that only the mirror joins them
    screen = [(6.5, -1, 5.6), (6.5, 1, 5.6), (6.5, 1, 7.6), (6.5, -1, 7.6)], 0.
    source = [0., 0., 0.3]
    whole, _ = power(quads(tmp_path, {"patch": patch}), source,
                     [9.2, 0., 6.9], [D])
    scene, measured = quads(tmp_path, {"patch": patch, "mirror": mirror,
                                       "screen": screen}), []
    for seed in range(2):
        found, count = power(scene, source, [6.8, 0., 6.9], [D, S], seed=seed,
                             specular_suffixes=True,
                             samples_per_src=200_000_000)
        assert count > 2000
        measured.append(found/whole)
    assert np.mean(measured) == pytest.approx(1., abs=0.06)


def test_only_rays_that_meet_the_same_mirror_count(tmp_path):
    """Beside a mirror stands a second one, turned by 0.9 mrad. It looks like a
    part of the first, but the images of a point in the two lie 14 mm apart, and
    the image method takes them for two. A ray that meets the second has not
    found the path over the first, and to count it would halve the power"""
    patch = [(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)], 1.
    screen = [(6.5, -1, 5.6), (6.5, 1, 5.6), (6.5, 1, 7.6), (6.5, -1, 7.6)], 0.
    first = [(8, 0, 5.5), (8, .5, 5.5), (8, .5, 6.5), (8, 0, 6.5)], 0.
    turned = 8 - 9e-4*.5
    second = [(turned, -.5, 5.5), (8, 0, 5.5), (8, 0, 6.5),
              (turned, -.5, 6.5)], 0.
    alone = quads(tmp_path, {"patch": patch, "screen": screen, "first": first})
    options = dict(tx=[0., 0., 0.3], rx=[6.8, 0., 6.9], types=[D, S],
                   specular_suffixes=True, samples_per_src=50_000_000)
    whole, count = power(alone, **options)
    assert count > 2000
    both = quads(tmp_path, {"patch": patch, "screen": screen, "first": first,
                            "second": second})
    # Half of the patch sees the receiver in the one, half in the other
    found, count = power(both, **options)
    assert 6000 < count < 12000
    assert found == pytest.approx(2.*whole, rel=0.08)


def test_paths_whose_suffix_is_too_rare_are_counted(scene, monkeypatch):
    """The sampler gives up after some number of rays, and says how often"""
    paths = lambda **more: rt.PathSolver()(
        scene, max_depth=2, samples_per_src=200_000, diffuse_reflection=True,
        refraction=False, **more)
    power(scene, A, B, [D])
    assert paths().suffixes is None
    count, given_up = paths(specular_suffixes=True).suffixes
    assert count > 100 and given_up == 0
    monkeypatch.setattr(SuffixSampler, "ROUNDS", (4,))
    monkeypatch.setattr(SuffixSampler, "MOST_RAYS", 32)
    again, given_up = paths(specular_suffixes=True).suffixes
    assert again == count and 0 < given_up < count


def test_no_option_for_paths_through_objects(scene):
    with pytest.raises(ValueError, match="refraction=False"):
        rt.PathSolver()(scene, specular_suffixes=True, refraction=True)


def test_the_deterministic_solver_refuses_the_option(scene):
    with pytest.raises(ValueError, match="deterministic=False"):
        rt.PathSolver(deterministic=True)(scene, specular_suffixes=True,
                                          refraction=False)
