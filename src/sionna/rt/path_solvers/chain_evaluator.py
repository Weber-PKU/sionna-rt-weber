#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""Solves given interaction chains on the scene as it is now, without rays"""

import warnings
from dataclasses import astuple, dataclass, replace

import drjit as dr
import mitsuba as mi
import numpy as np

from sionna.rt import Scene
from sionna.rt.constants import InteractionType, MIN_SEGMENT_LENGTH
from sionna.rt.utils import spawn_ray_to
from sionna.rt.utils.wedges import wedge_geometry
from .end_points import EndPoints
from .field_calculator import FieldCalculator
from .image_method import ImageMethod
from .paths_buffer import PathsBuffer
from .recordings import (Recordings, constants_of_material,
                         constants_of_pattern)

# Distance [m] by which a segment is pushed off the surface it leaves, and by
# which it stops before the surface it reaches, when it is tested for occlusion
SURFACE_OFFSET = 1e-3


class InteractionChains:
    # pylint: disable=line-too-long
    r"""
    Interaction chains to solve, one per row, checked

    A chain says what a path does and not where: per depth the type of the
    interaction, the object and its primitive, and for a diffraction the edge of
    that primitive. Interactions are contiguous from the first depth on. A chain
    without interactions is a line of sight.

    A chain with a diffuse reflection also holds the points of its interactions
    up to the last diffuse one, as the image method cannot find them. They are
    called the fixed part of the chain below; what follows them is specular.

    The points stay where they are given, also those of a mirror or a passage
    through an object. They are a path only as long as the ray from the point
    before them really goes on to the point after them. The chain is accepted if
    it would do so with every point moved by a small distance e: with the lengths
    a before and b after the mirror, the ray may miss the next point by
    e (1 + b/a). Part of e is the distance by which a launched ray starts above
    its surface, about 1e-4 of the largest coordinate. `fixed_part_tolerance` is
    added to it.

    :param src_indices: Source of every chain, shape [N]
    :param tgt_indices: Target of every chain, shape [N]
    :param types: Interaction types, shape [N, D]
    :param shapes: Object ids, shape [N, D]
    :param primitives: Primitive indices, shape [N, D]
    :param wedge_local_edges: Edge (0, 1, 2) of the diffracting primitive, shape [N]. Required if a chain diffracts.
    :param vertices: Interaction points in the world frame, shape [N, D, 3]. Required if a chain has a diffuse reflection.
    :param probs: Sampling probabilities of the interactions, shape [N, D]. Required if a chain has a diffuse reflection.
    :param fixed_part_tolerance: Distance [m] by which the points of a fixed part may be wrong, besides what a launch leaves.
    """

    def __init__(self, src_indices, tgt_indices, types, shapes, primitives,
                 wedge_local_edges=None, vertices=None, probs=None,
                 fixed_part_tolerance=0.001):

        self.types = np.asarray(types, np.uint32)
        if self.types.ndim != 2 or self.types.shape[1] == 0:
            raise ValueError("`types` must have shape [N, D], D >= 1")
        known = [InteractionType.NONE, InteractionType.SPECULAR,
                 InteractionType.DIFFUSE, InteractionType.REFRACTION,
                 InteractionType.DIFFRACTION]
        if not np.isin(self.types, known).all():
            raise ValueError(f"`types` must be of {known}")
        n, max_depth = self.types.shape

        self.src_indices = np.asarray(src_indices, np.int64).reshape(n)
        self.tgt_indices = np.asarray(tgt_indices, np.int64).reshape(n)
        self.shapes = np.asarray(shapes, np.int64).reshape(n, max_depth)
        self.primitives = np.asarray(primitives, np.int64).reshape(n, max_depth)
        self.fixed_part_tolerance = float(fixed_part_tolerance)

        # Number of interactions
        interacts = self.types != InteractionType.NONE
        self.num_interactions = interacts.sum(1)
        depths = np.arange(1, max_depth + 1)
        if (interacts != (depths <= self.num_interactions[:, None])).any():
            raise ValueError("interactions must be contiguous from depth 1")

        # Depth of the last diffuse reflection, 0 if there is none
        diffuse = self.types == InteractionType.DIFFUSE
        self.fixed_depth = (diffuse*depths).max(1, initial=0)

        # Depth of the diffraction, 0 if there is none
        diffraction = self.types == InteractionType.DIFFRACTION
        if (diffraction.sum(1) > 1).any():
            raise ValueError("at most one diffraction per chain")
        self.diffraction_depth = (diffraction*depths).max(1, initial=0)
        if ((self.fixed_depth > 0) & (self.diffraction_depth > 0)).any():
            raise ValueError("chains with both diffuse reflection and"
                             " diffraction are not supported")

        self.wedge_local_edges = self._check_edges(wedge_local_edges)
        self.vertices, self.probs = self._check_fixed_part(vertices, probs)

    @property
    def size(self) -> int:
        """Number of chains"""
        return self.types.shape[0]

    @property
    def max_depth(self) -> int:
        """Largest number of interactions a chain can hold"""
        return self.types.shape[1]

    @property
    def diffracts(self) -> bool:
        """At least one chain has a diffraction"""
        return bool(self.diffraction_depth.any())

    def check_against(self, num_sources: int, num_targets: int,
                      num_faces: np.ndarray) -> None:
        """
        Raises an error if a chain names something that is not there. The device
        would read whatever lies at that place in its memory.

        :param num_sources: Number of sources
        :param num_targets: Number of targets
        :param num_faces: Number of primitives of every object, indexed by
            object ID. 0 for an ID that no object has.
        """
        for name, indices, end in (
                ("src_indices", self.src_indices, num_sources),
                ("tgt_indices", self.tgt_indices, num_targets)):
            if ((indices < 0) | (indices >= end)).any():
                raise ValueError(f"`{name}` must be from 0 to {end - 1}")
        interacts = self.types != InteractionType.NONE
        shapes, primitives = self.shapes[interacts], self.primitives[interacts]
        inside = (shapes >= 0) & (shapes < len(num_faces))
        faces = np.where(inside, num_faces[np.where(inside, shapes, 0)], 0)
        if (faces == 0).any():
            raise ValueError("`shapes` names no object of the scene:"
                             f" {np.unique(shapes[faces == 0])[:5].tolist()}")
        if ((primitives < 0) | (primitives >= faces)).any():
            raise ValueError("`primitives` names a triangle that its object"
                             " does not have")

    def _check_edges(self, wedge_local_edges) -> np.ndarray:
        """Edges of the diffracting primitives, 0 for the other chains"""
        diffracts = self.diffraction_depth > 0
        if wedge_local_edges is None:
            if diffracts.any():
                raise ValueError("`wedge_local_edges` is required for"
                                 " diffraction")
            return np.zeros(self.size, np.uint32)
        edges = np.asarray(wedge_local_edges, np.int64).reshape(self.size)
        if (diffracts & ((edges < 0) | (edges > 2))).any():
            raise ValueError("`wedge_local_edges` must be 0, 1 or 2")
        return np.where(diffracts, edges, 0).astype(np.uint32)

    def _check_fixed_part(self, vertices, probs):
        """Points and probabilities of the fixed parts: 0 and 1 elsewhere"""
        n, max_depth = self.types.shape
        fixed = np.arange(max_depth) < self.fixed_depth[:, None]
        if not fixed.any():
            return (np.zeros((n, max_depth, 3), np.float32),
                    np.ones((n, max_depth), np.float32))
        if vertices is None or probs is None:
            raise ValueError("diffuse chains need `vertices` and `probs`")
        vertices = np.asarray(vertices, np.float32).reshape(n, max_depth, 3)
        probs = np.asarray(probs, np.float32).reshape(n, max_depth)
        return (np.where(fixed[..., None], vertices, 0.),
                np.where((self.fixed_depth > 0)[:, None], probs, 1.))


@dataclass
class ChainRows:
    """
    Interaction chains on the device: one entry per chain, or for the last five
    fields one per chain and depth, those of a chain next to each other

    See :class:`InteractionChains` for their meaning. Empty rows fill the arrays
    up to a power of two, and to two at least: Dr.Jit 1.5.0 now and then reads
    memory that is not its own in a kernel for a single row that has ray tests
    and calls methods of the shapes (3 % of such calls gave a wrong result). The
    empty rows have neither interactions nor a line of sight. The tolerance is
    one number for all chains.
    """
    fixed_part_tolerance: mi.Float
    src_indices: mi.UInt
    tgt_indices: mi.UInt
    num_interactions: mi.UInt
    is_line_of_sight: mi.Bool
    fixed_depth: mi.UInt
    diffraction_depth: mi.UInt
    wedge_local_edges: mi.UInt
    types: mi.UInt
    shapes: mi.UInt
    primitives: mi.UInt
    probs: mi.Float
    vertices: mi.Point3f

    @classmethod
    def from_chains(cls, chains: InteractionChains) -> "ChainRows":
        """Copies the chains to the device"""
        empty = max(2, 1 << (chains.size - 1).bit_length()) - chains.size

        def filled(x: np.ndarray, dtype=np.uint32) -> np.ndarray:
            rows = [(0, empty)] + [(0, 0)]*(x.ndim - 1)
            return np.pad(x.astype(dtype), rows).ravel()

        vertices = [filled(chains.vertices[..., i], np.float32)
                    for i in range(3)]
        return cls(
            fixed_part_tolerance=dr.opaque(mi.Float,
                                           chains.fixed_part_tolerance),
            src_indices=mi.UInt(filled(chains.src_indices)),
            tgt_indices=mi.UInt(filled(chains.tgt_indices)),
            num_interactions=mi.UInt(filled(chains.num_interactions)),
            is_line_of_sight=mi.Bool(filled(chains.num_interactions == 0, bool)),
            fixed_depth=mi.UInt(filled(chains.fixed_depth)),
            diffraction_depth=mi.UInt(filled(chains.diffraction_depth)),
            wedge_local_edges=mi.UInt(filled(chains.wedge_local_edges)),
            types=mi.UInt(filled(chains.types)),
            shapes=mi.UInt(filled(chains.shapes)),
            primitives=mi.UInt(filled(chains.primitives)),
            probs=mi.Float(filled(chains.probs, np.float32)),
            vertices=mi.Point3f(*map(mi.Float, vertices)))


@dataclass(frozen=True)
class ChainOptions:
    """
    What decides which program solves a set of chains, besides the scene

    The sizes of all arrays belong to it. Dr.Jit would accept others in a
    recorded program, but then guesses the size of every kernel from those of
    its inputs, and a wrong guess goes unnoticed.

    :data num_rows: Number of chains, empty rows included
    :data num_sources: Number of sources
    :data num_targets: Number of targets
    :data max_depth: Largest number of interactions a chain can hold
    :data max_fixed_depth: Length of the longest fixed part, 0 if there is none
    :data line_of_sight: At least one chain has no interaction
    :data samples_per_src: Number of samples per source of the launch that found
        the diffuse chains
    :data diffraction: Whether diffraction is enabled
    :data edge_diffraction: Accept diffraction on free edges
    :data diffraction_lit_region: Accept diffraction into the lit region
    :data strict_objects: Every reflection and refraction must hit the object it
        names
    """
    num_rows: int
    num_sources: int
    num_targets: int
    max_depth: int
    max_fixed_depth: int
    line_of_sight: bool
    samples_per_src: int
    diffraction: bool
    edge_diffraction: bool
    diffraction_lit_region: bool
    strict_objects: bool


def num_faces(scene: Scene) -> np.ndarray:
    """Number of triangles of the objects of a scene, indexed by object ID"""
    faces = {o.object_id: o.mi_mesh.face_count()
             for o in scene.objects.values()}
    table = np.zeros(1 + max(faces, default=0), np.int64)
    table[list(faces)] = list(faces.values())
    return table


def object_velocities(scene: Scene) -> mi.Vector3f:
    """Velocities of the objects of a scene, indexed by object ID"""
    objects = list(scene.objects.values())
    table = np.zeros((3, 1 + max((o.object_id for o in objects), default=0)),
                     np.float32)
    for obj in objects:
        table[:, obj.object_id] = [v[0] for v in obj.velocity]
    return mi.Vector3f(*map(mi.Float, table))


class ChainEvaluator:
    r"""
    Solves interaction chains with the image method and the field calculator

    The candidates of a ray launch are solved by the same two steps, so a chain
    gives the path that the launch which found it gave. What a launch knows
    from its rays is rebuilt here from the chains: the line of sight and the
    fixed parts are tested for occlusion, and the reflecting planes and the
    diffracting wedges are read from the triangles as they are now.

    A moving scene is solved thousands of times by the same program, on other
    numbers. Dr.Jit therefore records its kernels at the first call and only
    runs them after that. Building the program anew takes ten times longer than
    the kernels do. Two kinds of programs are built anew every time: those that
    gradients pass through, which cannot be recorded, and those with an antenna
    pattern or a radio material from outside this package, as nobody can tell
    when such code gives other values than it did before.

    :param image_method: Image method of the path solver
    :param field_calculator: Field calculator of the path solver
    """

    def __init__(self, image_method: ImageMethod,
                 field_calculator: FieldCalculator):
        self._image_method = image_method
        self._field_calculator = field_calculator
        # One per size and kind of chains: a run needs about ten
        self._recordings = Recordings(self._solve)
        self._recorded_scene = None
        self._num_faces = None
        #: How often a program that could have been recorded was not
        self.num_unrecorded = 0

    def __call__(self,
                 scene: Scene,
                 chains: InteractionChains,
                 end_points: EndPoints,
                 samples_per_src: int,
                 diffraction: bool,
                 edge_diffraction: bool,
                 diffraction_lit_region: bool,
                 strict_objects: bool) -> PathsBuffer:
        r"""
        Solves the chains

        :param scene: Scene
        :param chains: Chains to solve
        :param end_points: Sources and targets

        The other parameters are those of :class:`ChainOptions`.

        :return: Buffer with one path per chain, in the order of the chains.
            Those that do not exist are flagged as not valid.
        """
        if scene.mi_scene is not self._recorded_scene:
            # Another scene, or objects were added or removed
            self._recordings.clear()
            self._recorded_scene = scene.mi_scene
            self._num_faces = num_faces(scene)
        chains.check_against(dr.width(end_points.src_positions),
                             dr.width(end_points.tgt_positions),
                             self._num_faces)
        if samples_per_src < 1:
            raise ValueError("`samples_per_src` must be at least 1")
        rows = ChainRows.from_chains(chains)
        options = ChainOptions(
            num_rows=dr.width(rows.src_indices),
            num_sources=dr.width(end_points.src_positions),
            num_targets=dr.width(end_points.tgt_positions),
            max_depth=chains.max_depth,
            max_fixed_depth=int(chains.fixed_depth.max(initial=0)),
            line_of_sight=bool((chains.num_interactions == 0).any()),
            samples_per_src=samples_per_src,
            diffraction=diffraction,
            edge_diffraction=edge_diffraction,
            diffraction_lit_region=diffraction_lit_region,
            strict_objects=strict_objects)
        patterns = (tuple(end_points.src_antenna_patterns),
                    tuple(end_points.tgt_antenna_patterns))
        # The program calls methods of all materials alive in this process, also
        # of those of another scene. Their arrays count as inputs only if there
        # is a pointer to a material among the inputs, whichever it is.
        any_material = dr.zeros(mi.BSDFPtr, 1)
        inputs = (scene.mi_scene, any_material, scene.wavelength, rows,
                  replace(end_points, src_antenna_patterns=None,
                          tgt_antenna_patterns=None))
        decided_by = self._decided_by(scene, options, patterns)
        if decided_by is None:
            # The shapes give the velocities, with their gradients
            arrays = self._solve(*inputs, None, options, patterns)
        else:
            arrays = self._recordings((*inputs, object_velocities(scene)),
                                      (options, patterns), decided_by)
        return PathsBuffer.from_arrays(arrays, chains.max_depth)

    ##################################################
    # Internal methods
    ##################################################

    def _decided_by(self, scene: Scene, options: ChainOptions,
                    patterns: tuple) -> list | None:
        """Everything that decides the result and that Dr.Jit does not find in
        the inputs of a recorded program. `None` if it must not be recorded."""
        if self._field_calculator.loop_mode != "symbolic":
            return None
        held = [[constants_of_pattern(p) for p in patterns[0]],
                [constants_of_pattern(p) for p in patterns[1]],
                [constants_of_material(m)
                 for m in scene.radio_materials.values()]]
        if any(constants is None for part in held for constants in part):
            self.num_unrecorded += 1
            warnings.warn("The scene has an antenna pattern or a radio material"
                          " from outside sionna.rt. Its chains are solved right,"
                          " but about ten times slower than others.")
            return None
        # The materials read the frequency from the scene
        return [astuple(options), float(scene.frequency[0]), held]

    def _solve(self, mi_scene: mi.Scene, any_material: mi.BSDFPtr,
               wavelength: mi.Float, rows: ChainRows, end_points: EndPoints,
               object_velocities: mi.Vector3f | None, options: ChainOptions,
               patterns: tuple) -> dict:
        # pylint: disable=unused-argument
        """Solves the chains and returns the arrays of their paths buffer

        All arrays that may change from call to call must be reachable from the
        parameters. This is why the velocities are given: Dr.Jit does not find
        those that the shapes of the scene hold, and would take them for
        constants."""
        buffer = self._to_buffer(rows, options)
        sources = dr.gather(mi.Point3f, end_points.src_positions,
                            buffer.source_indices)
        targets = dr.gather(mi.Point3f, end_points.tgt_positions,
                            buffer.target_indices)

        candidates = rows.num_interactions > 0
        if options.line_of_sight:
            self._solve_line_of_sight(mi_scene, buffer, sources, targets,
                                      rows.is_line_of_sight)
        if options.diffraction:
            candidates &= self._set_wedges(buffer, rows, options)
        if options.max_fixed_depth:
            candidates &= self._solve_fixed_parts(mi_scene, buffer, rows,
                                                  options, sources, targets)

        buffer = self._image_method(
            scene=mi_scene,
            paths=buffer,
            src_positions=end_points.src_positions,
            tgt_positions=end_points.tgt_positions,
            diffraction=options.diffraction,
            diffraction_lit_region=options.diffraction_lit_region,
            candidates=candidates,
            strict_objects=options.strict_objects,
            orient_wedges=options.diffraction,
        )
        # The geometry is computed here and not merged into the kernel of the
        # field: the compiler then rounds it the same way whatever follows
        buffer.schedule()
        dr.eval()
        if options.max_fixed_depth:
            buffer.valid &= self._stays_outside(buffer, rows, options, sources,
                                                targets)

        buffer = self._field_calculator(
            wavelength=wavelength,
            paths=buffer,
            samples_per_src=options.samples_per_src,
            diffraction=options.diffraction,
            src_positions=end_points.src_positions,
            tgt_positions=end_points.tgt_positions,
            src_orientations=end_points.src_orientations,
            tgt_orientations=end_points.tgt_orientations,
            src_antenna_patterns=patterns[0],
            tgt_antenna_patterns=patterns[1],
            object_velocities=object_velocities,
        )
        return buffer.arrays()

    @staticmethod
    def _to_buffer(rows: ChainRows, options: ChainOptions) -> PathsBuffer:
        # pylint: disable=protected-access
        r"""
        Writes the chains into a paths buffer, as a launch leaves its candidates

        The image method reads a point of every reflecting plane from the
        vertices. A launch leaves the point its ray hit there; here it is a
        vertex of the named triangle.
        """
        max_depth = options.max_depth
        shape = (options.num_rows, max_depth)
        buffer = PathsBuffer(options.num_rows, max_depth, options.diffraction)

        buffer._src_indices = mi.UInt(rows.src_indices)
        buffer._tgt_indices = mi.UInt(rows.tgt_indices)
        buffer._interaction_types = mi.TensorXu(mi.UInt(rows.types), shape)
        buffer._shapes = mi.TensorXu(mi.UInt(rows.shapes), shape)
        buffer._primitives = mi.TensorXu(mi.UInt(rows.primitives), shape)
        buffer._probs = mi.TensorXf(mi.Float(rows.probs), shape)

        entry = dr.arange(mi.UInt, options.num_rows*max_depth)
        after_fixed = entry % max_depth\
            >= dr.gather(mi.UInt, rows.fixed_depth, entry // max_depth)
        reflects = (rows.types == InteractionType.SPECULAR) & after_fixed
        mesh = dr.reinterpret_array(mi.MeshPtr, rows.shapes)
        corners = mesh.face_indices(rows.primitives, reflects)
        point = dr.select(reflects, mesh.vertex_position(corners.x, reflects),
                          rows.vertices)
        buffer._vertices_x = mi.TensorXf(point.x, shape)
        buffer._vertices_y = mi.TensorXf(point.y, shape)
        buffer._vertices_z = mi.TensorXf(point.z, shape)
        return buffer

    @staticmethod
    def _solve_line_of_sight(mi_scene: mi.Scene, buffer: PathsBuffer,
                             sources: mi.Point3f, targets: mi.Point3f,
                             active: mi.Bool) -> None:
        """Tests the chains without interactions, as the candidate generator
        does, and finishes the paths that are free"""
        valid = active & (dr.norm(targets - sources) > MIN_SEGMENT_LENGTH)
        rays = spawn_ray_to(sources, targets)
        valid &= ~mi_scene.ray_test(rays, active=valid)
        buffer.valid |= valid
        buffer.set_k_tx(rays.d, valid)
        buffer.set_k_rx(-rays.d, valid)

    @staticmethod
    def _set_wedges(buffer: PathsBuffer, rows: ChainRows,
                    options: ChainOptions) -> mi.Bool:
        """Reads the diffracting wedges from the scene. Returns `False` for the
        chains whose edge cannot diffract"""
        # pylint: disable=protected-access
        depth = rows.diffraction_depth
        diffracts = depth > 0
        mesh = dr.reinterpret_array(mi.MeshPtr,
                                    buffer.get_shape(depth, diffracts))
        wedges = wedge_geometry(mesh, buffer.get_primitive(depth, diffracts),
                                rows.wedge_local_edges, diffracts)
        # Computed on its own, for the same rounding as above
        dr.eval(wedges.length)
        buffer._diffracting_wedges = wedges
        diffracting = wedges.length > 0
        if not options.edge_diffraction:
            diffracting &= wedges.primn != wedges.prim0
        return ~diffracts | diffracting

    def _solve_fixed_parts(self, mi_scene: mi.Scene, buffer: PathsBuffer,
                           rows: ChainRows, options: ChainOptions,
                           sources: mi.Point3f,
                           targets: mi.Point3f) -> mi.Bool:
        """Tests the segments between the given points for occlusion, and
        finishes the paths that end with their fixed part. Returns `True` for
        the chains that the image method has still to solve"""
        fixed_depth = rows.fixed_depth
        has_fixed_part = fixed_depth > 0
        buffer.set_k_tx(dr.normalize(buffer.get_vertex(
            mi.UInt(1), has_fixed_part) - sources), has_fixed_part)

        free = mi.Bool(True)
        # The last fixed point so far, the one before it, and what happens there
        start, normal, before, kind = sources, None, None, None
        for d in range(1, options.max_fixed_depth + 1):
            fixed = d <= fixed_depth
            point = buffer.get_vertex(mi.UInt(d), fixed)
            free &= ~fixed | self._is_free(mi_scene, start, point, normal,
                                           fixed)
            if before is not None:
                free &= ~fixed | self._goes_on_to(before, start, point, normal,
                                                  kind,
                                                  rows.fixed_part_tolerance)
            face_normal = buffer.get_primitive_props(
                mi.UInt(d), return_normal=True, return_vertices=False,
                active=fixed)
            kind = buffer.get_interaction_type(mi.UInt(d), fixed)
            before = start
            start = dr.select(fixed, point, start)
            normal = face_normal if normal is None\
                else dr.select(fixed, face_normal, normal)

        # A path that ends with its fixed part goes on to the target directly
        ends = has_fixed_part & (fixed_depth == rows.num_interactions)
        valid = ends & free
        valid &= self._is_free(mi_scene, start, targets, normal, valid)
        buffer.valid |= valid
        buffer.set_k_rx(dr.normalize(start - targets), valid)

        return ~has_fixed_part | (free & ~ends)

    @staticmethod
    def _goes_on_to(start: mi.Point3f, point: mi.Point3f, end: mi.Point3f,
                    normal: mi.Vector3f, kind: mi.UInt,
                    tolerance: mi.Float) -> mi.Bool:
        """The ray from ``start`` over the given ``point`` meets ``end``, up to
        the tolerance. ``kind``: interaction at the point, with the surface that
        has this ``normal``. A diffuse reflection scatters to everywhere."""
        ray = dr.normalize(point - start)
        ray = dr.select(kind == InteractionType.SPECULAR,
                        ray - 2.*dr.dot(ray, normal)*normal, ray)
        missed = dr.norm(dr.cross(ray, end - point))
        lever = 1. + dr.norm(end - point)/dr.norm(point - start)
        # A launched ray starts this far above its surface
        above = mi.math.RayEpsilon*(1. + dr.max(dr.abs(point), axis=0))
        return (kind == InteractionType.DIFFUSE)\
            | (missed <= (tolerance + above)*lever)

    @staticmethod
    def _is_free(mi_scene: mi.Scene, start: mi.Point3f, end: mi.Point3f,
                 normal: mi.Vector3f | None, active: mi.Bool) -> mi.Bool:
        """Nothing stands between ``start`` and ``end``. ``normal``: that of the
        surface ``start`` lies on, or `None` if it lies on none"""
        away = dr.normalize(end - start) if normal is None\
            else dr.mulsign(normal, dr.dot(normal, end - start))
        origin = start + SURFACE_OFFSET*away
        length = dr.norm(end - origin)
        ray = mi.Ray3f(origin, (end - origin)/length)
        ray.maxt = length - 2.*SURFACE_OFFSET
        long_enough = ray.maxt > 0.
        return long_enough & ~mi_scene.ray_test(ray, active & long_enough)

    @staticmethod
    def _stays_outside(buffer: PathsBuffer, rows: ChainRows,
                       options: ChainOptions, sources: mi.Point3f,
                       targets: mi.Point3f) -> mi.Bool:
        """Every reflection of a fixed part leaves on the side it came from. The
        image method tests this for the reflections that it solves"""
        outside = mi.Bool(True)
        before = sources
        for d in range(1, options.max_fixed_depth + 1):
            depth = mi.UInt(d)
            fixed = depth <= rows.fixed_depth
            point = buffer.get_vertex(depth, fixed)
            has_next = depth < rows.num_interactions
            after = dr.select(has_next,
                              buffer.get_vertex(depth + 1, fixed & has_next),
                              targets)
            normal = buffer.get_primitive_props(
                depth, return_normal=True, return_vertices=False, active=fixed)
            same_side = dr.dot(before - point, normal)\
                * dr.dot(after - point, normal) > 0
            refraction = buffer.get_interaction_type(depth, fixed)\
                == InteractionType.REFRACTION
            outside &= ~fixed | refraction | same_side
            before = point
        return outside
