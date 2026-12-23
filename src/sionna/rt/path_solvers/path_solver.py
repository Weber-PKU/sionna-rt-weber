#
# SPDX-FileCopyrightText: Copyright (c) 2021-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Paths solver: Compute propagation paths"""

from numbers import Integral

import drjit as dr
import mitsuba as mi

from .chain_evaluator import ChainEvaluator, InteractionChains
from .end_points import EndPoints
from .sb_candidate_generator import SBCandidateGenerator
from .sb_deterministic import SBDeterministicCandidateGenerator
from .image_method import ImageMethod
from .field_calculator import FieldCalculator
from .paths import Paths
from .paths_buffer import PathsBuffer
from .specular_suffix import SuffixSampler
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
        # Instantiate the estimator of how likely specular suffixes are found
        self._suffix_sampler = SuffixSampler()
        # Instantiate the solver of given interaction chains
        self._chain_evaluator = ChainEvaluator(self._image_method,
                                               self._field_calculator)

    @property
    def num_unrecorded(self) -> int:
        r"""How often :meth:`evaluate_chains` was slow because the scene has an
        antenna pattern or a radio material from outside this package. See
        :class:`~sionna.rt.path_solvers.chain_evaluator.ChainEvaluator`."""
        return self._chain_evaluator.num_unrecorded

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
        specular_suffixes: bool = False,
        shift_directions: bool = False,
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
        :param specular_suffixes: Enables all paths that go on specularly after
            their last diffuse reflection. If `False` (default), then of all
            points that scatter toward one mirror only one is kept, so that
            nearly all power of such paths is missing. Requires
            ``deterministic=False`` and ``refraction=False``: how likely such a
            path is found is not known if it may also pass through objects.
            ``paths.suffixes`` tells how many of these paths there are.
        :param shift_directions: If `True`, then the directions in which rays
            leave the sources depend on ``seed``. If `False` (default), they are
            the same for every seed, which then only decides on the interactions
            with the scene. Launches meant to find what others missed need new
            directions. Requires ``deterministic=False``.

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
        if not isinstance(specular_suffixes, bool):
            raise TypeError("`specular_suffixes` must be a bool")
        if not isinstance(shift_directions, bool):
            raise TypeError("`shift_directions` must be a bool")
        if (specular_suffixes or shift_directions) and isinstance(
                self._candidate_generator, SBDeterministicCandidateGenerator):
            raise ValueError("`specular_suffixes` and `shift_directions` require"
                             " a solver with `deterministic=False`")
        if specular_suffixes and refraction:
            raise ValueError("`specular_suffixes` requires `refraction=False`")
        if isinstance(seed, bool) or not isinstance(seed, Integral):
            raise TypeError("`seed` must be an integer")
        if seed < 0:
            raise ValueError("`seed` must be greater than or equal to zero")

        # Check that the scene is all set for simulations
        scene.all_set(radio_map=False)

        # Sources and targets of the paths
        end_points = EndPoints.from_scene(scene, synthetic_array)
        src_positions = end_points.src_positions
        tgt_positions = end_points.tgt_positions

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
            specular_suffixes=specular_suffixes,
            shift_directions=shift_directions,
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

        # Weight the paths with a specular suffix by the chance to find it
        suffixes = None
        if specular_suffixes and diffuse_reflection:
            paths_buffer.discard_invalid()
            suffixes = self._suffix_sampler(scene.mi_scene, paths_buffer,
                                            src_positions, tgt_positions, seed)

        # Compute channel coefficients and delays
        paths_buffer = self._field_calculator(
            wavelength=scene.wavelength,
            paths=paths_buffer,
            samples_per_src=samples_per_src,
            diffraction=diffraction,
            src_positions=src_positions,
            tgt_positions=tgt_positions,
            src_orientations=end_points.src_orientations,
            tgt_orientations=end_points.tgt_orientations,
            src_antenna_patterns=end_points.src_antenna_patterns,
            tgt_antenna_patterns=end_points.tgt_antenna_patterns,
        )

        # Discard invalid paths
        paths_buffer.discard_invalid()

        paths = self._build_paths(scene, end_points, synthetic_array,
                                  paths_buffer)
        paths.suffixes = suffixes
        if paths_buffer.num_candidates is not None:
            paths.num_candidates = paths_buffer.num_candidates.numpy()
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
        fixed_part_tolerance: float = 0.001,
    ) -> Paths:
        # pylint: disable=line-too-long
        r"""
        Solves given interaction chains on the scene as it is now, without rays

        Every chain is solved as the regular solver solves the candidates it
        finds: with the image method (images, diffraction point on the edge,
        backtracking with occlusion tests) and the field calculator. A chain
        names, per depth, the interaction type, the object (``object_id`` of
        this process) and the primitive; a diffraction also names the edge of
        its primitive. Positions, orientations and velocities of the devices
        and objects are read from the scene as it is now, so the same chains
        can be solved at successive instants of a moving scene.

        Supported interactions: line of sight (all types none), specular
        reflection, refraction, one diffraction per chain, and diffuse
        reflections. A chain with diffuse reflections is one of fixed
        scatterers: its interaction points up to the last diffuse reflection are
        given (``vertices``, world frame, as they are now), the segments
        between them are tested for occlusion, the specular suffix after them
        is solved with the image method, and the field uses the sampling
        probabilities of the launch that found the chain (``probs``) and its
        ``samples_per_src``, so that the chain keeps the weight it had in that
        launch.

        The given points do not move with the ends of the path. If a mirror or
        a passage through an object is among them, the chain is a path only
        while the ray from the point before it goes on to the point after it, if
        every point may be wrong by ``fixed_part_tolerance``. As long as the
        source and the scatterers stand still, it always does. Allow for as much
        as a scatterer moves between two launches if its chains are to live that
        long.

        :param scene: Scene, with its transmitters and receivers
        :param src_indices: Source index of every chain, shape [N]: with
            synthetic arrays the number of the transmitter; otherwise that of
            the antenna, counted through all transmitters, the antennas of one
            next to each other. ``src`` of :meth:`Paths.buffer_rows`.
        :param tgt_indices: Target index of every chain, shape [N], counted in
            the same way through the receivers. ``tgt`` of
            :meth:`Paths.buffer_rows`.
        :param types: Interaction types, shape [N, D]; ``D`` is the maximum depth
        :param shapes: Object ids (``SceneObject.object_id``), shape [N, D]
        :param primitives: Primitive indices, shape [N, D]
        :param wedge_local_edges: Local edge (0, 1, 2) of the diffraction
            primitive, shape [N]; required if a chain diffracts
        :param vertices: Interaction points [N, D, 3] (world frame); used for
            the depths up to the last diffuse reflection of diffuse chains
        :param probs: Sampling probabilities [N, D] of the launch that found
            each chain; used for diffuse chains
        :param samples_per_src: ``samples_per_src`` of that launch
        :param synthetic_array: As in :meth:`__call__`
        :param diffraction: Must be `True` if a chain diffracts
        :param edge_diffraction: Accept diffraction on free edges
        :param diffraction_lit_region: As in :meth:`__call__`
        :param strict_objects: Require every reflection and refraction to hit
            the object it names (a reflection may slide onto a coplanar
            triangle of the same object)
        :param fixed_part_tolerance: Distance [m] by which the given points may
            be wrong, besides what a launch leaves. See
            :class:`~sionna.rt.path_solvers.chain_evaluator.InteractionChains`.

        :return: Paths. ``paths.chain_index`` (numpy, one entry per row of
            ``paths.buffer_rows()``) gives the input chain of every valid path.
        """
        chains = InteractionChains(src_indices, tgt_indices, types, shapes,
                                   primitives, wedge_local_edges, vertices,
                                   probs, fixed_part_tolerance)
        if chains.diffracts and not diffraction:
            raise ValueError("chains diffract: set `diffraction=True`")

        scene.all_set(radio_map=False)
        end_points = EndPoints.from_scene(scene, synthetic_array)
        if chains.size == 0:
            paths_buffer = PathsBuffer(0, chains.max_depth, diffraction)
        else:
            paths_buffer = self._chain_evaluator(
                scene=scene,
                chains=chains,
                end_points=end_points,
                samples_per_src=samples_per_src,
                diffraction=diffraction,
                edge_diffraction=edge_diffraction,
                diffraction_lit_region=diffraction_lit_region,
                strict_objects=strict_objects,
            )
            paths_buffer.schedule()
            dr.eval()
        valid = dr.compress(paths_buffer.valid)
        paths = self._build_paths(scene, end_points, synthetic_array,
                                  paths_buffer.gather(valid))
        paths.chain_index = valid.numpy().astype("int64")
        return paths

    @staticmethod
    def _build_paths(scene: Scene, end_points: EndPoints,
                     synthetic_array: bool, paths_buffer: PathsBuffer) -> Paths:
        """Builds the user-facing object from solved paths"""
        return Paths(
            scene,
            end_points.src_positions,
            end_points.tgt_positions,
            end_points.tx_velocities,
            end_points.rx_velocities,
            synthetic_array,
            paths_buffer,
            end_points.rel_ant_positions_tx,
            end_points.rel_ant_positions_rx,
        )
