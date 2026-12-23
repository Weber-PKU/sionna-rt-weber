#
# SPDX-FileCopyrightText: Copyright (c) 2026 the sionna-rt-weber authors. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
"""How likely a launch finds the specular suffix of a diffuse path"""

from typing import Iterator

import drjit as dr
import mitsuba as mi

from sionna.rt.constants import InteractionType
from sionna.rt.utils import point_plane_reflection
from .image_method import SAME_IMAGE
from .paths_buffer import PathsBuffer


class SuffixSampler:
    r"""
    Weights the paths that go on specularly after their last diffuse reflection

    From a diffuse reflection a ray leaves in one random direction. If this path
    ends there, the direction does not matter, as the point is connected to the
    target directly. But the reflections of a specular suffix are found only if
    the ray happens to meet the same planes in the same order, and to see the
    target from the last one. With probability :math:`p` for that, a launch
    finds the share :math:`p` of the power of such paths. Dividing by :math:`p`
    corrects this on average.

    :math:`1/p` is measured with further rays from every such point: if the
    :math:`r`-th hit is that of ray number :math:`n`, then :math:`n/r` is
    :math:`1/p` on average, however small :math:`p` is. The hits of a fixed
    number of rays would not do: the more seldom a suffix is met, the more of
    its power would be lost. After `MOST_RAYS` rays the search ends with the hits
    there are. The weight of such a path is too small, and so they are counted.

    The rays start as those of a launch do, and meet a plane if the image method
    takes it for the one of the path. They know nothing of materials: where a
    mirror goes on in its own plane as a surface that never reflects, the chance
    comes out too large.
    """

    # Hits to wait for. With r of them the power scatters as if 1 + 1/r times
    # fewer rays had been launched.
    NUM_HITS = 4

    # Rays per path in the first rounds and in all further ones, and in total.
    # Few and large rounds: the last paths are few, and every round costs a
    # launch of the kernel.
    ROUNDS = 64, 4096, 1 << 17
    MOST_RAYS = 1 << 17

    # Rays traced at once
    MAX_RAYS = 1 << 27

    def __init__(self):
        self._sampler = mi.load_dict({"type": "independent"})

    def __call__(self, mi_scene: mi.Scene, paths: PathsBuffer,
                 src_positions: mi.Point3f, tgt_positions: mi.Point3f,
                 seed: int) -> tuple[int, int]:
        """
        Multiplies the probability of the last diffuse reflection of every path
        by that of finding its specular suffix. The field calculator divides
        the power by it.

        :param mi_scene: Mitsuba scene
        :param paths: Valid paths. Updated in-place.
        :param src_positions: Positions of the sources
        :param tgt_positions: Positions of the targets
        :param seed: Seed of the directions

        :return: Number of paths with such a suffix, and how many of them met it
            less than `NUM_HITS` times in `MOST_RAYS` rays
        """
        if paths.buffer_size == 0:
            return 0, 0
        last_diffuse, suffix_prob = self._suffixes(paths)
        length = paths.num_interactions() - last_diffuse
        rows = dr.compress((last_diffuse > 0) & (length > 0))
        num_rows = dr.width(rows)
        if num_rows == 0:
            return 0, 0

        rays, hits = dr.zeros(mi.UInt, num_rows), dr.zeros(mi.UInt, num_rows)
        waiting, sent, rounds = dr.arange(mi.UInt, num_rows), 0, 0
        while dr.width(waiting) > 0 and sent < self.MOST_RAYS:
            num_rays = self.ROUNDS[min(rounds, len(self.ROUNDS) - 1)]
            for part in self._parts(waiting, self.MAX_RAYS // num_rays):
                which = dr.gather(mi.UInt, rows, part)
                some = paths.gather(which)
                seed += 1
                more_rays, more_hits = self._search(
                    mi_scene, some, dr.gather(mi.UInt, last_diffuse, which),
                    dr.gather(mi.UInt, length, which),
                    dr.gather(mi.Point3f, src_positions, some.source_indices),
                    dr.gather(mi.Point3f, tgt_positions, some.target_indices),
                    self.NUM_HITS - dr.gather(mi.UInt, hits, part),
                    num_rays, seed)
                dr.scatter_add(rays, more_rays, part)
                dr.scatter_add(hits, more_hits, part)
                dr.eval(rays, hits)
            waiting = dr.compress(hits < self.NUM_HITS)
            sent, rounds = sent + num_rays, rounds + 1

        found = dr.maximum(mi.Float(hits), 1.)/mi.Float(rays)
        factor = dr.ones(mi.Float, paths.buffer_size)
        dr.scatter(factor, found*dr.gather(mi.Float, suffix_prob, rows), rows)
        has_suffix = factor != 1.
        paths.set_prob(last_diffuse,
                       factor*paths.get_prob(last_diffuse, has_suffix),
                       has_suffix)
        dr.eval(paths.probs)
        return num_rows, dr.width(waiting)

    @staticmethod
    def _parts(x: mi.UInt, size: int) -> Iterator[mi.UInt]:
        """`x` in parts of at most `size` entries"""
        for first in range(0, dr.width(x), size):
            yield dr.gather(mi.UInt, x, first + dr.arange(
                mi.UInt, min(size, dr.width(x) - first)))

    @staticmethod
    def _suffixes(paths: PathsBuffer) -> tuple[mi.UInt, mi.Float]:
        """Depth of the last diffuse reflection (0 if there is none), and the
        probability that the interactions after it were sampled as they were"""
        last_diffuse = dr.zeros(mi.UInt, paths.buffer_size)
        prob = dr.ones(mi.Float, paths.buffer_size)
        for d in range(1, paths.max_depth + 1):
            depth = dr.full(mi.UInt, d, paths.buffer_size)
            kind = paths.get_interaction_type(depth, mi.Bool(True))
            diffuse = kind == InteractionType.DIFFUSE
            last_diffuse = dr.select(diffuse, depth, last_diffuse)
            prob = dr.select(diffuse, 1., prob)
            goes_on = ~diffuse & (kind != InteractionType.NONE)
            prob *= dr.select(goes_on, paths.get_prob(depth, goes_on), 1.)
        dr.eval(last_diffuse, prob)
        return last_diffuse, prob

    def _search(self, mi_scene: mi.Scene, paths: PathsBuffer,
                last_diffuse: mi.UInt, length: mi.UInt,
                sources: mi.Point3f, targets: mi.Point3f, wanted: mi.UInt,
                num_rays: int, seed: int) -> tuple[mi.UInt, mi.UInt]:
        """Sends `num_rays` rays along every path, one after the other, until
        `wanted` of them have met its suffix. Returns the numbers of rays that
        this took and of hits."""
        num_paths = paths.buffer_size
        every = mi.Bool(True)
        point = paths.get_vertex(last_diffuse, every)
        before = dr.select(last_diffuse > 1,
                           paths.get_vertex(last_diffuse - 1, last_diffuse > 1),
                           sources)
        normal = paths.get_primitive_props(last_diffuse, return_normal=True,
                                           return_vertices=False, active=every)
        side = dr.mulsign(normal, dr.dot(normal, before - point))

        # Images of the point in the mirrors of the suffix, one after the other
        images = [point]
        for step in range(1, dr.max(length)[0] + 1):
            plane_normal, plane_point = paths.get_primitive_props(
                last_diffuse + step, return_normal=True, return_vertices=True,
                active=step <= length)[:2]
            images.append(mi.Point3f(point_plane_reflection(
                images[-1], plane_normal, plane_point, every)))
        dr.eval(point, normal, side, images)

        # The rays of a path are next to each other
        self._sampler.seed(seed, num_rays*num_paths)
        path = dr.arange(mi.UInt, num_rays*num_paths) // num_rays
        # As in a launch, the ray leaves the point that was hit
        si = dr.zeros(mi.SurfaceInteraction3f, num_rays*num_paths)
        si.p = dr.gather(mi.Point3f, point, path)
        si.n = mi.Normal3f(dr.gather(mi.Vector3f, normal, path))
        ray = si.spawn_ray(
            mi.Frame3f(dr.gather(mi.Vector3f, side, path)).to_world(
                mi.warp.square_to_uniform_hemisphere(self._sampler.next_2d())))
        target = dr.gather(mi.Point3f, targets, path)
        steps = dr.gather(mi.UInt, length, path)
        active, met = dr.full(mi.Bool, True, num_rays*num_paths), mi.Bool(False)
        for step in range(1, len(images)):
            si = mi_scene.ray_intersect(ray, active)
            # The image method takes this surface for the mirror of the path
            image = dr.gather(mi.Point3f, images[step], path)
            back = dr.gather(mi.Point3f, images[step - 1], path)
            again = point_plane_reflection(image, si.n, si.p, active)
            active &= si.is_valid()\
                & (dr.squared_norm(again - back) < SAME_IMAGE)
            last = active & (steps == step)
            met |= last & ~mi_scene.ray_test(si.spawn_ray_to(target), last)
            active &= steps > step
            ray = si.spawn_ray(ray.d - 2.*dr.dot(ray.d, si.n)*si.n)

        met = dr.select(met, mi.UInt(1), 0)
        so_far = dr.block_prefix_sum(met, num_rays, exclusive=False)
        # Rays after the last wanted hit do not count
        needed = so_far - met < dr.gather(mi.UInt, wanted, path)
        rays = dr.block_sum(dr.select(needed, mi.UInt(1), 0), num_rays)
        hits = dr.block_sum(dr.select(needed, met, 0), num_rays)
        return rays, hits
