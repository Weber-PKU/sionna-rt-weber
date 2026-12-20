#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Paths solver: Compute propagation paths"""

from numbers import Integral

import drjit as dr
import mitsuba as mi

from .sb_candidate_generator import SBCandidateGenerator
from .sb_deterministic import SBDeterministicCandidateGenerator
from .image_method import ImageMethod
from .field_calculator import FieldCalculator
from .paths import Paths
from .paths_buffer import PathsBuffer
from sionna.rt import Scene


class PathSolver:
    # pylint: disable=line-too-long
    r"""
    Class implementing a path solver

    A path solver computes propagation paths between the antennas of
    all transmitters and receivers in a scene.
    For each propagation path :math:`i`, the corresponding channel coefficient
    :math:`a_i` and delay :math:`\tau_i`, the
    angles of departure :math:`(\theta_{\text{T},i}, \varphi_{\text{T},i})`
    and arrival :math:`(\theta_{\text{R},i}, \varphi_{\text{R},i})`, as
    well as the Doppler shifts :math:`f_{\Delta, i}` are computed.
    For more detail, see :eq:`H_final`.
    This path solver currently supports line-of-sight, specular and diffuse
    reflection, refraction, and diffraction. Paths can consist of any of these
    interaction types, in any order. Diffraction is currently limited to
    first-order edge and wedge interactions. Diffraction in the lit region can
    be enabled or disabled via ``diffraction_lit_region``.
    Different propagation phenomena can be individually enabled/disabled.

    This solver assumes that materials are thin enough that their effect on
    transmitted rays (i.e., rays that traverse the materials through double
    refraction) is negligible. Rays are traced without angular deflection, and
    objects like walls should be modeled as single flat surfaces having an
    attached radio material that accounts for their
    :attr:`~sionna.rt.RadioMaterial.thickness`.
    This approach may be inaccurate for very thick objects.
    The figure below illustrates this model, where :math:`E_i` is the
    incident electric field, :math:`E_r` is the reflected field and :math:`E_t` is
    the transmitted field. The Jones matrices, :math:`\mathbf{R}(d)` and
    :math:`\mathbf{T}(d)`, represent the effects of reflection and transmission,
    respectively, and depend on the slab thickness, :math:`d`.

    .. figure:: ../figures/transmission_model.png
        :width: 80%
        :align: center

    If synthetic arrays are used (``synthetic_array`` is `True`), transmitters
    and receivers are modelled as if they had a single antenna located at their
    :attr:`~sionna.rt.RadioDevice.position`. The channel responses for each
    individual antenna of the arrays are then computed "synthetically" by applying
    appropriate phase shifts. This reduces the complexity significantly
    for large arrays. Time evolution of the channel coefficients can be simulated
    using :meth:`~sionna.rt.Paths.cir` and :meth:`~sionna.rt.Paths.cfr` methods of the returned
    :class:`~sionna.rt.Paths` object.

    By default, this solver does not guarantee deterministic results, even
    when the ``seed`` parameter is fixed. Only when setting the
    ``deterministic`` argument to ``True`` are results deterministic.

    Example
    -------
    .. code-block:: python

        import sionna
        from sionna.rt import load_scene, Transmitter, Receiver, PlanarArray, PathSolver
        import mitsuba as mi

        # Load example scene
        scene = load_scene(sionna.rt.scene.munich)

        # Configure antenna array for all transmitters
        scene.tx_array = PlanarArray(num_rows=8,
                                    num_cols=2,
                                    vertical_spacing=0.7,
                                    horizontal_spacing=0.5,
                                    pattern="tr38901",
                                    polarization="VH")

        # Configure antenna array for all receivers
        scene.rx_array = PlanarArray(num_rows=1,
                                    num_cols=1,
                                    vertical_spacing=0.5,
                                    horizontal_spacing=0.5,
                                    pattern="dipole",
                                    polarization="cross")

        # Create transmitter
        tx = Transmitter(name="tx",
                        position=mi.Point3f(8.5,21,27),
                        orientation=mi.Point3f(0,0,0))
        scene.add(tx)

        # Create a receiver
        rx = Receiver(name="rx",
                    position=mi.Point3f(45,90,1.5),
                    orientation=mi.Point3f(0,0,0))
        scene.add(rx)

        # TX points towards RX
        tx.look_at(rx)

        # Compute paths
        solver = PathSolver()
        paths = solver(scene)

        # Open preview showing paths
        scene.preview(paths=paths, resolution=[1000,600], clip_at=15.)

    .. figure:: ../figures/paths_preview.png
        :align: center
    """

    def __init__(self, deterministic: bool = False):
        """
        Instantiates the path solver.

        :param deterministic: Enable deterministic path generation. There should
                              be little to no effect on latency, however memory
                              usage will be increased.
        """

        # Instantiate the Candidate Generator
        if deterministic:
            self._candidate_generator = SBDeterministicCandidateGenerator()
        else:
            self._candidate_generator = SBCandidateGenerator()
        # Instantiate the Image Method solver
        self._image_method = ImageMethod()
        # Instantiate the Field Calculator
        self._field_calculator = FieldCalculator()

    @property
    def loop_mode(self):
        # pylint: disable=line-too-long
        r"""Get/set the Dr.Jit mode used to evaluate the loops that implement
        the solver. Should be one of "evaluated" or "symbolic". Symbolic mode
        (default) is the fastest one but does not support automatic
        differentiation.
        For more details, see the `corresponding Dr.Jit documentation <https://drjit.readthedocs.io/en/latest/cflow.html#sym-eval>`_.

        :type: "evaluated" | "symbolic"
        """
        return self._field_calculator.loop_mode

    @loop_mode.setter
    def loop_mode(self, mode):
        if mode not in ("evaluated", "symbolic"):
            raise ValueError(
                "Invalid loop mode. Must be either 'evaluated'" " or 'symbolic'"
            )
        self._image_method.loop_mode = mode
        self._field_calculator.loop_mode = mode

    def __call__(
        self,
        scene: Scene,
        max_depth: int = 3,
        max_num_paths_per_src: int = 1000000,
        samples_per_src: int = 1000000,
        synthetic_array: bool = True,
        los: bool = True,
        specular_reflection: bool = True,
        diffuse_reflection: bool = False,
        refraction: bool = True,
        diffraction: bool = False,
        edge_diffraction: bool = False,
        diffraction_lit_region: bool = True,
        seed: int = 42,
    ) -> Paths:
        # pylint: disable=line-too-long
        r"""
        Executes the solver

        :param scene: Scene for which to compute paths
        :param max_depth: Maximum depth (``>= 0``). A value of ``0`` disables
            multi-bounce candidate generation (LoS only).
        :param max_num_paths_per_src: Maximum number of paths per source (``>= 1``)
        :param samples_per_src: Number of samples per source (``>= 1``)
        :param synthetic_array: If set to `True` (default), then the antenna arrays are applied synthetically
        :param los: Enable line-of-sight paths
        :param specular_reflection: Enables specular reflection
        :param diffuse_reflection: Enables diffuse reflection
        :param refraction: Enables refraction
        :param diffraction: Enables diffraction
        :param edge_diffraction: Enables diffraction on free floating edges
        :param diffraction_lit_region: Enables diffraction in the lit region
        :param seed: Non-negative seed. A fixed seed does not guarantee
                     deterministic results unless the solver is constructed with
                     ``deterministic=True``.

        :return: Computed paths, as an instance of :class:`~sionna.rt.Paths`
        """

        # Validate public arguments before any allocation or sampling
        if not isinstance(scene, Scene):
            raise TypeError("`scene` must be an instance of Scene")
        if isinstance(max_depth, bool) or not isinstance(max_depth, Integral):
            raise TypeError("`max_depth` must be an integer")
        if max_depth < 0:
            raise ValueError("`max_depth` must be greater than or equal to zero")
        if (isinstance(max_num_paths_per_src, bool)
                or not isinstance(max_num_paths_per_src, Integral)):
            raise TypeError("`max_num_paths_per_src` must be an integer")
        if max_num_paths_per_src < 1:
            raise ValueError(
                "`max_num_paths_per_src` must be greater than or equal to one"
            )
        if (isinstance(samples_per_src, bool)
                or not isinstance(samples_per_src, Integral)):
            raise TypeError("`samples_per_src` must be an integer")
        if samples_per_src < 1:
            raise ValueError("`samples_per_src` must be greater than or equal to one")
        if not isinstance(synthetic_array, bool):
            raise TypeError("`synthetic_array` must be a bool")
        if not isinstance(los, bool):
            raise TypeError("`los` must be a bool")
        if not isinstance(specular_reflection, bool):
            raise TypeError("`specular_reflection` must be a bool")
        if not isinstance(diffuse_reflection, bool):
            raise TypeError("`diffuse_reflection` must be a bool")
        if not isinstance(refraction, bool):
            raise TypeError("`refraction` must be a bool")
        if not isinstance(diffraction, bool):
            raise TypeError("`diffraction` must be a bool")
        if not isinstance(edge_diffraction, bool):
            raise TypeError("`edge_diffraction` must be a bool")
        if not isinstance(diffraction_lit_region, bool):
            raise TypeError("`diffraction_lit_region` must be a bool")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("`seed` must be an integer")
        if seed < 0:
            raise ValueError("`seed` must be greater than or equal to zero")

        # Check that the scene is all set for simulations
        scene.all_set(radio_map=False)

        # Generates sources positions and orientations
        src_positions, src_orientations, rel_ant_positions_tx, tx_velocities = (
            scene.sources(synthetic_array, True)
        )
        tgt_positions, tgt_orientations, rel_ant_positions_rx, rx_velocities = (
            scene.targets(synthetic_array, True)
        )

        # Trace paths and compute channel impulse responses
        src_antenna_patterns = scene.tx_array.antenna_pattern.patterns
        tgt_antenna_patterns = scene.rx_array.antenna_pattern.patterns
        dr.make_opaque(src_positions, tgt_positions, src_orientations, tgt_orientations)

        # Generate candidates
        paths_buffer = self._candidate_generator(
            mi_scene=scene.mi_scene,
            src_positions=src_positions,
            tgt_positions=tgt_positions,
            samples_per_src=samples_per_src,
            max_num_paths_per_src=max_num_paths_per_src,
            max_depth=max_depth,
            los=los,
            specular_reflection=specular_reflection,
            diffuse_reflection=diffuse_reflection,
            refraction=refraction,
            diffraction=diffraction,
            edge_diffraction=edge_diffraction,
            seed=seed,
        )

        paths_buffer.schedule()
        dr.eval()

        # Shrink the paths buffer to fit the number of paths effectively found
        paths_buffer.shrink()

        # Detach the paths geometry to avoid differentiation through the
        # candidate generator
        paths_buffer.detach_geometry()

        # Solve specular chains and suffixes
        paths_buffer = self._image_method(
            scene=scene.mi_scene,
            paths=paths_buffer,
            src_positions=src_positions,
            tgt_positions=tgt_positions,
            diffraction=diffraction,
            diffraction_lit_region=diffraction_lit_region,
        )

        # Compute channel coefficients and delays
        paths_buffer = self._field_calculator(
            wavelength=scene.wavelength,
            paths=paths_buffer,
            samples_per_src=samples_per_src,
            diffraction=diffraction,
            src_positions=src_positions,
            tgt_positions=tgt_positions,
            src_orientations=src_orientations,
            tgt_orientations=tgt_orientations,
            src_antenna_patterns=src_antenna_patterns,
            tgt_antenna_patterns=tgt_antenna_patterns,
        )

        # Discard invalid paths
        paths_buffer.discard_invalid()

        # Build the path object
        paths = Paths(
            scene,
            src_positions,
            tgt_positions,
            tx_velocities,
            rx_velocities,
            synthetic_array,
            paths_buffer,
            rel_ant_positions_tx,
            rel_ant_positions_rx,
        )

        return paths

    def evaluate_chains(
        self,
        scene: Scene,
        src_indices,
        tgt_indices,
        types,
        shapes,
        primitives,
        wedge_local_edges=None,
        vertices=None,
        probs=None,
        *,
        samples_per_src: int = 1,
        synthetic_array: bool = True,
        diffraction: bool = True,
        edge_diffraction: bool = False,
        diffraction_lit_region: bool = True,
        strict_objects: bool = True,
    ) -> Paths:
        # pylint: disable=line-too-long
        r"""
        Evaluates given interaction chains on the current scene (weber.3)

        No ray is launched and no hash table is used: every chain is solved
        deterministically with the image method (images, diffraction point on
        the edge, backtracking with occlusion tests) and the field calculator,
        as the regular solver does for the candidates it finds. A chain names,
        per depth, the interaction type, the object (``object_id`` of this
        process) and the primitive; a diffraction also names the local edge of
        its primitive. Positions, orientations and velocities of the devices
        and objects are read from the scene as it is now, so the same chains
        can be evaluated at successive snapshots of a moving scene.

        Supported interactions: line of sight (all types none), specular
        reflection, refraction, one diffraction per chain, and diffuse
        reflections. A chain with diffuse reflections is a fixed scatterer
        chain: its interaction points up to the last diffuse reflection are
        given (``vertices``, world frame, as they are now), the segments
        between them are tested for occlusion, the specular suffix after the
        last diffuse reflection is solved with the image method, and the field
        uses the sampling probabilities of the launch that found the chain
        (``probs``) and its ``samples_per_src``, so that the chain keeps the
        weight it had in that launch.

        :param scene: Scene, with its transmitters and receivers
        :param src_indices: Source (transmitter) index of every chain, shape [N]
        :param tgt_indices: Target (receiver) index of every chain, shape [N]
        :param types: Interaction types, shape [N, D]; ``D`` is the maximum depth
        :param shapes: Object ids (``SceneObject.object_id``), shape [N, D]
        :param primitives: Primitive indices, shape [N, D]
        :param wedge_local_edges: Local edge (0, 1, 2) of the diffraction
            primitive, shape [N]; required if a chain diffracts
        :param synthetic_array: As in :meth:`__call__`
        :param diffraction: Must be `True` if a chain diffracts
        :param edge_diffraction: Accept diffraction on free edges
        :param diffraction_lit_region: As in :meth:`__call__`
        :param strict_objects: Require every reflection and refraction to hit
            the object it names (a reflection may slide onto a coplanar
            triangle of the same object)
        :param vertices: Interaction points [N, D, 3] (world frame); used for
            the depths up to the last diffuse reflection of diffuse chains
        :param probs: Sampling probabilities [N, D] of the launch that found
            each chain; used for diffuse chains
        :param samples_per_src: ``samples_per_src`` of that launch

        :return: Paths. ``paths.chain_index`` (numpy, per path of the internal
            buffer, aligned with ``paths.buffer_rows()``) gives the input chain
            of every valid path.
        """
        import numpy as np
        from sionna.rt.constants import InteractionType, MIN_SEGMENT_LENGTH
        from sionna.rt.utils import spawn_ray_to
        from sionna.rt.utils.wedges import wedge_geometry

        types = np.asarray(types, np.uint32)
        if types.ndim != 2:
            raise ValueError("`types` must have shape [N, D]")
        n, max_depth = types.shape
        shapes = np.asarray(shapes, np.uint32).reshape(n, max_depth)
        primitives = np.asarray(primitives, np.uint32).reshape(n, max_depth)
        src_indices = np.asarray(src_indices, np.uint32).reshape(n)
        tgt_indices = np.asarray(tgt_indices, np.uint32).reshape(n)
        is_dfs = types == InteractionType.DIFFUSE
        row_dfs = is_dfs.any(1)
        # depth (1-based) of the last diffuse reflection, 0 if none
        last_dfs = np.where(row_dfs, types.shape[1] - np.argmax(is_dfs[:, ::-1], 1), 0)
        if row_dfs.any() and (vertices is None or probs is None):
            raise ValueError("diffuse chains need `vertices` and `probs`")
        is_diff = types == InteractionType.DIFFRACTION
        if (row_dfs & is_diff.any(1)).any():
            raise ValueError("chains with both diffuse reflection and diffraction are not supported")
        if (is_diff.sum(1) > 1).any():
            raise ValueError("at most one diffraction per chain")
        any_diff = bool(is_diff.any())
        if any_diff and not diffraction:
            raise ValueError("chains diffract: set `diffraction=True`")
        if any_diff and wedge_local_edges is None:
            raise ValueError("`wedge_local_edges` is required for diffraction")
        # The interactions of a chain must be contiguous from depth 1
        nz = types != InteractionType.NONE
        depth_n = nz.sum(1)
        if (nz != (np.arange(max_depth)[None, :] < depth_n[:, None])).any():
            raise ValueError("interactions must be contiguous from depth 1")

        scene.all_set(radio_map=False)
        src_positions, src_orientations, rel_ant_positions_tx, tx_velocities = (
            scene.sources(synthetic_array, True)
        )
        tgt_positions, tgt_orientations, rel_ant_positions_rx, rx_velocities = (
            scene.targets(synthetic_array, True)
        )
        src_antenna_patterns = scene.tx_array.antenna_pattern.patterns
        tgt_antenna_patterns = scene.rx_array.antenna_pattern.patterns
        dr.make_opaque(src_positions, tgt_positions, src_orientations, tgt_orientations)

        buf = PathsBuffer(n, max_depth, diffraction)
        if n == 0:
            buf.discard_invalid()
            paths = Paths(scene, src_positions, tgt_positions, tx_velocities,
                          rx_velocities, synthetic_array, buf,
                          rel_ant_positions_tx, rel_ant_positions_rx)
            paths.chain_index = np.zeros(0, np.int64)
            return paths

        # pylint: disable=protected-access
        dsz = buf.depth_dim_size
        buf._src_indices = mi.UInt(src_indices)
        buf._tgt_indices = mi.UInt(tgt_indices)
        buf._interaction_types = mi.TensorXu(mi.UInt(types.ravel()), shape=(n, dsz))
        buf._shapes = mi.TensorXu(mi.UInt(shapes.ravel()), shape=(n, dsz))
        buf._primitives = mi.TensorXu(mi.UInt(primitives.ravel()), shape=(n, dsz))
        pr_np = np.ones((n, dsz), np.float32)
        if probs is not None:
            pr_np = np.where(row_dfs[:, None], np.asarray(probs, np.float32).reshape(n, dsz), 1.0).astype(np.float32)
        buf._probs = mi.TensorXf(mi.Float(pr_np.ravel()), shape=(n, dsz))

        # Reflection planes: the image method reads a point of the plane from
        # the vertex buffer; take a vertex of the named triangle as it is now
        vx = np.zeros((n, dsz), np.float32)
        vy = np.zeros((n, dsz), np.float32)
        vz = np.zeros((n, dsz), np.float32)
        for d in range(max_depth):
            act_np = types[:, d] == InteractionType.SPECULAR
            if not act_np.any():
                continue
            act = mi.Bool(act_np)
            mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(shapes[:, d]))
            prim = mi.UInt(primitives[:, d])
            f = mesh.face_indices(prim, act)
            v = mesh.vertex_position(f.x, act)
            vx[:, d] = np.where(act_np, np.array(v.x), 0)
            vy[:, d] = np.where(act_np, np.array(v.y), 0)
            vz[:, d] = np.where(act_np, np.array(v.z), 0)
        if row_dfs.any():
            # fixed points of diffuse chains, up to (and including) the last diffuse reflection
            vv = np.asarray(vertices, np.float32).reshape(n, max_depth, 3)
            pre = (np.arange(max_depth)[None, :] < last_dfs[:, None])
            vx = np.where(pre, vv[..., 0], vx); vy = np.where(pre, vv[..., 1], vy); vz = np.where(pre, vv[..., 2], vz)
        buf._vertices_x = mi.TensorXf(mi.Float(vx.ravel()), shape=(n, dsz))
        buf._vertices_y = mi.TensorXf(mi.Float(vy.ravel()), shape=(n, dsz))
        buf._vertices_z = mi.TensorXf(mi.Float(vz.ravel()), shape=(n, dsz))

        candidate = np.ones(n, bool)
        if diffraction:
            row_diff = is_diff.any(1)
            dd = np.where(row_diff, is_diff.argmax(1), 0)
            ar = np.arange(n)
            act = mi.Bool(row_diff)
            mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(shapes[ar, dd]))
            le = np.zeros(n, np.uint32) if wedge_local_edges is None else \
                np.asarray(wedge_local_edges, np.int64).reshape(n)
            if (row_diff & ((le < 0) | (le > 2))).any():
                raise ValueError("`wedge_local_edges` must be 0, 1 or 2")
            le = np.where(row_diff, le, 0).astype(np.uint32)
            wedges = wedge_geometry(mesh, mi.UInt(primitives[ar, dd]), mi.UInt(le), act)
            ok = np.array(wedges.length) > 0
            if not edge_diffraction:
                ok &= np.array(wedges.primn) != np.array(wedges.prim0)
            candidate &= ~row_diff | ok
            buf._diffracting_wedges = wedges

        # Line of sight: tested directly, as the candidate generator does
        los = depth_n == 0
        if los.any():
            act = mi.Bool(los)
            o = dr.gather(mi.Point3f, src_positions, mi.UInt(src_indices), act)
            t = dr.gather(mi.Point3f, tgt_positions, mi.UInt(tgt_indices), act)
            valid = act & (dr.norm(t - o) > MIN_SEGMENT_LENGTH)
            rays = spawn_ray_to(o, t)
            valid &= ~scene.mi_scene.ray_test(rays, active=valid)
            buf.valid = dr.select(valid, True, buf.valid)
            buf.set_k_tx(rays.d, valid)
            buf.set_k_rx(-rays.d, valid)
        candidate &= ~los

        if row_dfs.any():
            # Diffuse chains: the segments from the source up to the last
            # diffuse point must be free (the image method checks only the
            # suffix after it); the departure direction is that of the first
            # segment
            k = np.nonzero(row_dfs)[0]
            sp = dr.gather(mi.Point3f, src_positions, mi.UInt(src_indices[k]))
            sp = np.stack([np.array(sp.x), np.array(sp.y), np.array(sp.z)], -1).astype(np.float64)
            vv = np.asarray(vertices, np.float64).reshape(n, max_depth, 3)[k]
            free = np.ones(len(k), bool)
            # Every fixed interaction (up to the last diffuse reflection) must
            # be entered and left on the same side of its surface; segments
            # start from a point pushed off the surface along its normal
            nrm = np.zeros((len(k), max_depth, 3))
            for d in range(max_depth):
                act_np = d < last_dfs[k]
                if not act_np.any():
                    break
                mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(shapes[k, d]))
                nn_ = mesh.face_normal(mi.UInt(primitives[k, d]), mi.Bool(act_np))
                nrm[:, d] = np.stack([np.array(nn_.x), np.array(nn_.y), np.array(nn_.z)], -1)
            tpk = dr.gather(mi.Point3f, tgt_positions, mi.UInt(tgt_indices[k]))
            tpk = np.stack([np.array(tpk.x), np.array(tpk.y), np.array(tpk.z)], -1).astype(np.float64)
            for d in range(max_depth):
                act = d < last_dfs[k]
                if not act.any():
                    break
                before = sp if d == 0 else vv[:, d - 1]
                ends_here = (d + 1 == last_dfs[k]) & (depth_n[k] == last_dfs[k])
                after = np.where(ends_here[:, None], tpk, vv[:, min(d + 1, max_depth - 1)])
                has_after = (d + 1 < last_dfs[k]) | ends_here
                si_ = ((before - vv[:, d]) * nrm[:, d]).sum(1); so_ = ((after - vv[:, d]) * nrm[:, d]).sum(1)
                refr = types[k, d] == InteractionType.REFRACTION
                free &= ~(act & has_after & ~refr & (si_ * so_ <= 0))
            sp_all = np.zeros((n, 3)); sp_all[k] = sp
            nrm_all = np.zeros((n, max_depth, 3)); nrm_all[k] = nrm
            prev = sp
            for d in range(max_depth):
                act = d < last_dfs[k]
                if not act.any():
                    break
                nxt = vv[:, d]
                seg = nxt - prev
                ln = np.linalg.norm(seg, axis=1)
                dirv = seg / np.maximum(ln, 1e-12)[:, None]
                eps = 1e-3
                if d == 0:
                    o = prev + dirv * eps
                else:
                    nd = nrm[:, d - 1] * np.sign(((nxt - prev) * nrm[:, d - 1]).sum(1, keepdims=True) + 1e-30)
                    o = prev + nd * eps
                    seg = nxt - o; ln = np.linalg.norm(seg, axis=1); dirv = seg / np.maximum(ln, 1e-12)[:, None]
                ray = mi.Ray3f(mi.Point3f(*[mi.Float(o[:, i].astype(np.float32)) for i in range(3)]),
                               mi.Vector3f(*[mi.Float(dirv[:, i].astype(np.float32)) for i in range(3)]))
                ray.maxt = mi.Float(np.maximum(ln - 2 * eps, 0).astype(np.float32))
                hit = np.array(scene.mi_scene.ray_test(ray, active=mi.Bool(act & (ln > 2 * eps))))
                free &= ~(act & hit)
                free &= ~(act & (ln <= 2 * eps))
                prev = np.where(act[:, None], nxt, prev)
            # A chain that ends with its diffuse reflection is connected to
            # the target directly, as the candidate generator does: test the
            # last segment here and keep the row out of the image method
            ends = types[k, np.maximum(depth_n[k] - 1, 0)] == InteractionType.DIFFUSE
            if ends.any():
                tp = dr.gather(mi.Point3f, tgt_positions, mi.UInt(tgt_indices[k]))
                tp = np.stack([np.array(tp.x), np.array(tp.y), np.array(tp.z)], -1).astype(np.float64)
                li = np.maximum(last_dfs[k] - 1, 0)
                last = vv[np.arange(len(k)), li]
                nl = nrm[np.arange(len(k)), li]
                nl = nl * np.sign(((tp - last) * nl).sum(1, keepdims=True) + 1e-30)
                eps = 1e-3
                o = last + nl * eps
                seg = tp - o
                ln = np.linalg.norm(seg, axis=1)
                dirv = seg / np.maximum(ln, 1e-12)[:, None]
                ray = mi.Ray3f(mi.Point3f(*[mi.Float(o[:, i].astype(np.float32)) for i in range(3)]),
                               mi.Vector3f(*[mi.Float(dirv[:, i].astype(np.float32)) for i in range(3)]))
                ray.maxt = mi.Float(np.maximum(ln - 2 * eps, 0).astype(np.float32))
                hit = np.array(scene.mi_scene.ray_test(ray, active=mi.Bool(ends & (ln > 2 * eps))))
                ok_end = ends & free & ~hit & (ln > 2 * eps)
                vrow = np.zeros(n, bool); vrow[k[ok_end]] = True
                buf.valid = dr.select(mi.Bool(vrow), True, buf.valid)
                true_dir = (tp - last) / np.maximum(np.linalg.norm(tp - last, axis=1), 1e-12)[:, None]
                krx = np.zeros((n, 3), np.float32); krx[k] = -true_dir
                buf.set_k_rx(mi.Vector3f(*[mi.Float(krx[:, i]) for i in range(3)]), mi.Bool(vrow))
                candidate[k[ends]] = False
            candidate[k] &= free
            k0 = vv[:, 0] - sp
            k0 = k0 / np.maximum(np.linalg.norm(k0, axis=1), 1e-12)[:, None]
            ktx = np.zeros((n, 3), np.float32); ktx[k] = k0
            buf.set_k_tx(mi.Vector3f(*[mi.Float(ktx[:, i]) for i in range(3)]), mi.Bool(row_dfs))

        buf = self._image_method(
            scene=scene.mi_scene,
            paths=buf,
            src_positions=src_positions,
            tgt_positions=tgt_positions,
            diffraction=diffraction,
            diffraction_lit_region=diffraction_lit_region,
            candidates=mi.Bool(candidate),
            strict_objects=strict_objects,
            orient_wedges=diffraction,
        )
        buf.schedule()
        dr.eval()
        if row_dfs.any():
            k = np.nonzero(row_dfs & (depth_n > last_dfs))[0]          # diffuse chains with a specular suffix
            if len(k):
                vx_ = np.array(buf._vertices_x.array).reshape(n, dsz)
                vy_ = np.array(buf._vertices_y.array).reshape(n, dsz)
                vz_ = np.array(buf._vertices_z.array).reshape(n, dsz)
                li = last_dfs[k] - 1
                vd = np.stack([vx_[k, li], vy_[k, li], vz_[k, li]], -1)
                vn = np.stack([vx_[k, li + 1], vy_[k, li + 1], vz_[k, li + 1]], -1)
                vb = np.where((li > 0)[:, None], np.stack([vx_[k, np.maximum(li - 1, 0)], vy_[k, np.maximum(li - 1, 0)],
                                                           vz_[k, np.maximum(li - 1, 0)]], -1), sp_all[k])
                ns = nrm_all[k, li]
                bad = (((vb - vd) * ns).sum(1) * ((vn - vd) * ns).sum(1)) <= 0
                if bad.any():
                    vrow = np.zeros(n, bool); vrow[k[bad]] = True
                    buf.valid = dr.select(mi.Bool(vrow), False, buf.valid)
        keep1 = np.nonzero(np.array(buf.valid))[0]
        buf.discard_invalid()

        buf = self._field_calculator(
            wavelength=scene.wavelength,
            paths=buf,
            samples_per_src=samples_per_src,
            diffraction=diffraction,
            src_positions=src_positions,
            tgt_positions=tgt_positions,
            src_orientations=src_orientations,
            tgt_orientations=tgt_orientations,
            src_antenna_patterns=src_antenna_patterns,
            tgt_antenna_patterns=tgt_antenna_patterns,
        )
        buf.schedule()
        dr.eval()
        keep2 = np.nonzero(np.array(buf.valid))[0] if buf.buffer_size else np.zeros(0, np.int64)
        buf.discard_invalid()

        paths = Paths(scene, src_positions, tgt_positions, tx_velocities,
                      rx_velocities, synthetic_array, buf,
                      rel_ant_positions_tx, rel_ant_positions_rx)
        paths.chain_index = keep1[keep2].astype(np.int64)
        return paths

