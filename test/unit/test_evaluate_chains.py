#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Tests for PathSolver.evaluate_chains: what it accepts, and what it refuses"""

import drjit as dr
import mitsuba as mi
import numpy as np
import pytest
from scipy.constants import speed_of_light

from sionna import rt
from sionna.rt import InteractionType, ITURadioMaterial

S, D = InteractionType.SPECULAR, InteractionType.DIFFUSE


@pytest.fixture
def scene():
    """A floor and a wall of metal, with the axes of Sionna's own scene"""
    scene = rt.load_scene(rt.scene.floor_wall, merge_shapes=False)
    scene.frequency = 3.5e9
    for name in ("floor", "wall"):
        scene.get(name).radio_material = ITURadioMaterial(
            f"{name}-metal", "metal", thickness=0.01)
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=1, pattern="iso", polarization="V")
    return scene


def place(scene, tx, rx):
    for name in [*scene.transmitters, *scene.receivers]:
        scene.remove(name)
    scene.add(rt.Transmitter("tx", tx))
    scene.add(rt.Receiver("rx", rx))


def lowest(scene, name):
    """A corner of an object, and the middle of its first triangle"""
    mesh = scene.get(name).mi_mesh
    vertices = np.array(mi.traverse(mesh)["vertex_positions"]).reshape(-1, 3)
    faces = np.array(mi.traverse(mesh)["faces"]).reshape(-1, 3)
    return vertices[faces[0]].mean(0)


def test_a_fixed_mirror_must_still_be_one(scene):
    """A path from the source over a point of the floor, z = 0, to a point of
    the wall, x = 0, that scatters. It is one as long as the floor reflects the
    ray there. When the source moves, the points stay, but the ray goes on to
    another point of the wall"""
    ids = [scene.get(name).object_id for name in ("floor", "wall")]
    scene.get("wall").radio_material.scattering_coefficient = 0.5
    chain = dict(types=[[S, D]], shapes=[ids], primitives=[[0, 0]],
                 vertices=[[[0.5, 0., 0.], [0., 0., 1.]]], probs=[[1., 1.]],
                 diffraction=False)

    def solve(moved, **more):
        place(scene, [1.25 + moved, 0., 1.5], [1., 0.5, 1.5])
        return rt.PathSolver().evaluate_chains(scene, [0], [0], **chain,
                                               **more).valid.numpy().sum()
    assert solve(0.) == 1
    assert solve(0.001) == 1
    assert solve(0.1) == 0
    assert solve(0.1, fixed_part_tolerance=0.1) == 1
    assert solve(1., fixed_part_tolerance=0.1) == 0


@pytest.mark.parametrize("loop_mode", ["symbolic", "evaluated"])
def test_one_chain_alone_is_solved_right_every_time(scene, loop_mode):
    """A kernel for a single row read foreign memory in 3 % of its calls. The
    same chain is solved again and again, by a new solver every time, with a
    tolerance that forbids it and with one that allows it"""
    ids = [scene.get(name).object_id for name in ("floor", "wall")]
    scene.get("wall").radio_material.scattering_coefficient = 0.5
    place(scene, [1.35, 0., 1.5], [1., 0.5, 1.5])
    found = []
    for k in range(200 if loop_mode == "symbolic" else 50):
        solver = rt.PathSolver()
        solver.loop_mode = loop_mode
        found.append(solver.evaluate_chains(
            scene, [0], [0], [[S, D]], [ids], [[0, 0]],
            vertices=[[[0.5, 0., 0.], [0., 0., 1.]]], probs=[[1., 1.]],
            diffraction=False, fixed_part_tolerance=[0.001, 0.1][k % 2]
            ).valid.numpy().sum())
    assert found == [0, 1]*(len(found)//2)


def test_the_doppler_shift_has_a_gradient(scene):
    """A mirror that moves toward both ends of a path shortens it twice as fast.
    The gradient with respect to its speed must reach the object"""
    middle = lowest(scene, "floor")
    place(scene, (middle + [0, 0, 1.]).tolist(), (middle + [0, 0, 1.5]).tolist())
    speed = mi.Float(3.)
    dr.enable_grad(speed)
    floor = scene.get("floor")
    # Only the second time, as the first one makes the array that holds it
    floor.velocity = [0., 0., 0.]
    floor.velocity = mi.Vector3f(0., 0., speed)
    solver = rt.PathSolver()
    solver.loop_mode = "evaluated"
    paths = solver.evaluate_chains(scene, [0], [0], [[S]], [[floor.object_id]],
                                   [[0]], diffraction=False)
    shift = 2.*scene.frequency.numpy()[0]/speed_of_light
    assert np.allclose(paths.doppler.numpy().ravel(), 3.*shift, rtol=1e-3)
    dr.backward(dr.sum(paths.doppler.array))
    gradient = dr.grad(speed).numpy()[0]
    # Arrays with gradients that outlive the test crash Dr.Jit at the very end
    floor.velocity = [0., 0., 0.]
    assert gradient == pytest.approx(shift, rel=1e-3)


def test_every_antenna_can_be_named(scene):
    """Rows of a launch without synthetic arrays go back in as they came out"""
    scene.tx_array = scene.rx_array = rt.PlanarArray(
        num_rows=1, num_cols=2, pattern="iso", polarization="V")
    corner = lowest(scene, "floor")
    place(scene, (corner + [0.3, 0.2, 1.]).tolist(),
          (corner + [-0.1, 0.4, 1.5]).tolist())
    solver = rt.PathSolver()
    options = dict(max_depth=1, synthetic_array=False, refraction=False,
                   samples_per_src=10_000)
    launched = solver(scene, **options)
    rows = launched.buffer_rows()
    at = [rows[k] for k in ("rx", "tx", "path")]
    pairs = set(zip(rows["src"].tolist(), rows["tgt"].tolist()))
    assert pairs == {(0, 0), (0, 1), (1, 0), (1, 1)}
    # Tensors have the antennas of the receiver and of the transmitter as well
    index = (at[0], rows["tgt"] % 2, at[1], rows["src"] % 2, at[2])
    chains = [x.numpy()[(slice(None), *index)].T for x in (
        launched.interactions, launched.objects, launched.primitives)]
    chains = [np.where(chains[0] == 0, 0, x) for x in chains]
    again = solver.evaluate_chains(scene, rows["src"], rows["tgt"], *chains,
                                   synthetic_array=False, diffraction=False)
    back = again.buffer_rows()
    assert np.array_equal(back["chain"], np.arange(len(rows["src"])))
    assert np.array_equal(back["src"], rows["src"])
    index = (back["rx"], back["tgt"] % 2, back["tx"], back["src"] % 2,
             back["path"])
    before = launched.tau.numpy()[at[0], rows["tgt"] % 2, at[1],
                                  rows["src"] % 2, at[2]]
    assert np.allclose(again.tau.numpy()[index], before, rtol=1e-6)


def test_no_rows_have_the_same_columns(scene):
    place(scene, [50., 50., -20.], [60., 60., -30.])
    solver = rt.PathSolver()
    options = dict(max_depth=2, los=False, samples_per_src=1000,
                   refraction=False, diffraction=True)
    rows = solver(scene, **options).buffer_rows()
    assert all(len(v) == 0 for v in rows.values())
    assert rows["probs"].shape == (0, 2) and rows["wedge_v0"].shape == (0, 3)
    corner = lowest(scene, "floor")
    place(scene, (corner + [0.3, 0.2, 1.]).tolist(),
          (corner + [-0.1, 0.4, 1.5]).tolist())
    assert set(solver(scene, **options).buffer_rows()) == set(rows)


def test_what_is_not_there_is_refused(scene):
    """A wrong number would make the device read from beyond its arrays"""
    corner = lowest(scene, "floor")
    place(scene, (corner + [0, 0, 1.]).tolist(), (corner + [0, 0, 2.]).tolist())
    solver, floor = rt.PathSolver(), scene.get("floor")
    good = dict(src_indices=[0], tgt_indices=[0], types=[[S]],
                shapes=[[floor.object_id]], primitives=[[0]])
    solve = lambda **change: solver.evaluate_chains(
        scene, **{**good, **change}, diffraction=False)
    assert solve().valid.numpy().sum() == 1
    stale = max(o.object_id for o in scene.objects.values()) + 1
    for change, words in (
            ({"src_indices": [1]}, "`src_indices` must be from 0 to 0"),
            ({"tgt_indices": [-1]}, "`tgt_indices` must be from 0 to 0"),
            ({"shapes": [[stale]]}, "`shapes` names no object"),
            ({"shapes": [[-1]]}, "`shapes` names no object"),
            ({"primitives": [[floor.mi_mesh.face_count()]]}, "`primitives`"),
            ({"types": [[3]]}, "`types` must be of"),
            ({"samples_per_src": 0}, "`samples_per_src`")):
        with pytest.raises(ValueError, match=words):
            solve(**change)
    # What a chain does not use is not looked at
    line = solve(types=[[0]], shapes=[[stale]], primitives=[[99]])
    assert line.valid.numpy().sum() == 1
