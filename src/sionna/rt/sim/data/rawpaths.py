"""RawPaths: the paths of one station to many users, as a trace finds them, free of any array geometry.

A trace between isotropic ports gives for every user n and path p a small matrix a[n, r, t, p] between the user's port r and
the station's port t, the delay, the directions, the Doppler shift and the interactions. Arrays, element patterns,
orientations and frequencies are applied afterwards (synth.py).

    from_sionna(), load()                made from a trace, or read from a file (doc/source/simulation/run_format.md)
    select(), masked()                   some users, some paths
    concat(), concat_paths(), union()    several traces in one: more users, more paths, or each path once
    each_once()                          without the copies that Sionna returns of some paths
    save()                               written, packed if asked
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .copies import first_of_same, kind_of
from .files import read_json, with_extension, write_arrays, write_json

# Sionna's InteractionType (sionna/rt/constants.py)
NONE, SPECULAR, DIFFUSE, REFRACTION, DIFFRACTION = 0, 1, 2, 4, 8
PATH_CLASSES = ("los", "specular", "diffraction", "transmission", "diffuse")
PER_USER = ("rx_positions", "rx_velocities", "rx_orientations")          # lists in meta with one entry per user


def path_class(types) -> np.ndarray:
    """Class of each path from its interaction types [N, d], an index into PATH_CLASSES. A path with several kinds of
    interactions is named by the rarest: diffuse, else diffraction, else transmission, else specular."""
    t = np.asarray(types)
    out = np.where((t == NONE).all(-1), 0, 1).astype(np.int8)
    for k, kind in ((3, REFRACTION), (2, DIFFRACTION), (4, DIFFUSE)):
        out[(t == kind).any(-1)] = k
    return out


def unit_from_angles(theta, phi) -> np.ndarray:
    """The unit vector of a zenith and an azimuth angle, as Sionna builds its directions."""
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], -1).astype(np.float32)


@dataclass
class RawPaths:
    """n users, p paths padded to the longest link, d interactions at most, R and T ports at user and station."""
    a: np.ndarray                          # complex64 [n, R, T, p], without the phase of the delay
    tau: np.ndarray                        # float32 [n, p] s, 0 where invalid
    k_t: np.ndarray                        # float32 [n, p, 3] direction of departure
    k_r: np.ndarray                        # float32 [n, p, 3] from the user towards the incoming wave
    doppler: np.ndarray                    # float32 [n, p] Hz, for the velocities in meta
    types: np.ndarray                      # uint8 [n, p, d] interaction types, 0 none
    valid: np.ndarray                      # bool [n, p]
    meta: dict = field(default_factory=dict)          # station, users, ports, carrier, launch settings, versions
    prims: np.ndarray | None = None        # int64 [n, p, d] triangle of each interaction, -1 none
    objects: np.ndarray | None = None      # int32 [n, p, d] object of each interaction, -1 none
    vertices: np.ndarray | None = None     # float32 [n, p, d, 3] interaction points in m; after a trace only
    vtx_idx: np.ndarray | None = None      # int32 [n, K] the paths whose points were kept, -1 none; after loading
    vtx: np.ndarray | None = None          # float32 [n, K, d, 3] their points

    # -------------------------------------------------------------------------------------------- from a trace
    @classmethod
    def from_sionna(cls, paths, meta: dict | None = None) -> "RawPaths":
        """The paths of a sionna.rt.Paths with one station, traced with synthetic_array=True."""
        if not paths.synthetic_array or paths.a[0].shape[2] != 1:
            raise ValueError("RawPaths holds one station, traced with synthetic_array=True")
        link = lambda x: _array(x)[:, 0]                                                    # [n, 1, p] -> [n, p]
        deep = lambda x: np.moveaxis(_array(x)[:, :, 0], 0, 2)                              # [d, n, 1, p, ...] -> [n, p, d, ...]
        re, im = (_array(x)[:, :, 0] for x in paths.a)                                      # [n, R, 1, T, p] -> [n, R, T, p]
        valid, types = link(paths.valid).astype(bool), deep(paths.interactions).astype(np.uint8)
        none = types == NONE
        return cls(a=np.where(valid[:, None, None, :], re + 1j * im, 0).astype(np.complex64), tau=np.where(valid, link(paths.tau), 0).astype(np.float32),
                   k_t=unit_from_angles(link(paths.theta_t), link(paths.phi_t)), k_r=unit_from_angles(link(paths.theta_r), link(paths.phi_r)),
                   doppler=link(paths.doppler).astype(np.float32), types=types, valid=valid, meta=dict(meta or {}),
                   prims=np.where(none, -1, deep(paths.primitives).astype(np.int64)),
                   objects=np.where(none, -1, deep(paths.objects).astype(np.int64)).astype(np.int32),
                   vertices=np.where(none[..., None], 0, deep(paths.vertices)).astype(np.float32))

    # -------------------------------------------------------------------------------------------- what it holds
    @property
    def num_rx(self) -> int:
        return self.a.shape[0]

    @property
    def num_paths(self) -> int:
        """Slots for paths, of which `valid` tells the used ones."""
        return self.a.shape[-1]

    def path_power(self) -> np.ndarray:
        """[n, p] power summed over the ports of both ends, in double precision: callers divide by sums of it that may be 0,
        and a floor such as 1e-300 is itself 0 in single precision."""
        return (np.abs(self.a) ** 2).sum(axis=(1, 2), dtype=float)

    def has_type(self, kind: int) -> np.ndarray:
        """[n, p] True where a path has an interaction of this type."""
        return (self.types == kind).any(-1)

    def path_vertices(self, user: int, path: int) -> np.ndarray | None:
        """Interaction points [k, 3] of one path, None if they were not kept."""
        count = int((self.types[user, path] != NONE).sum())
        if self.vertices is not None:
            return self.vertices[user, path, :count]
        kept = np.nonzero(self.vtx_idx[user] == path)[0] if self.vtx_idx is not None else []
        return self.vtx[user, kept[0], :count] if len(kept) else None

    # -------------------------------------------------------------------------------------------- parts of it
    def _with(self, change, meta: dict, **other) -> "RawPaths":
        """A copy with every array along the path slots changed by change(array, axis of the slots)."""
        return RawPaths(**{k: None if getattr(self, k) is None else change(getattr(self, k), _SLOTS[k]) for k in _BY_PATH}, meta=meta, **other)

    def select(self, users) -> "RawPaths":
        """The given users (a list, a mask or a slice) with their entries in meta."""
        chosen = np.atleast_1d(np.arange(self.num_rx)[users])
        meta = {**self.meta, **{k: [self.meta[k][i] for i in chosen] for k in PER_USER if k in self.meta}}
        rows = lambda x: None if x is None else x[chosen]
        return self._with(lambda x, axis: x[chosen], meta, vtx_idx=rows(self.vtx_idx), vtx=rows(self.vtx))

    def masked(self, keep: np.ndarray) -> "RawPaths":
        """Only the paths where keep [n, p] is True; slots that no user needs any more are dropped."""
        valid = self.valid & keep
        used = np.nonzero(valid.any(0))[0]
        out = self._with(lambda x, axis: np.take(x, used, axis), dict(self.meta), vtx_idx=self._renumbered(valid, used), vtx=self.vtx)
        out.valid = valid[:, used]
        out.a = np.where(out.valid[:, None, None, :], out.a, 0).astype(self.a.dtype)
        out.tau = np.where(out.valid, out.tau, 0).astype(self.tau.dtype)
        return out

    def _renumbered(self, valid: np.ndarray, used: np.ndarray) -> np.ndarray | None:
        """vtx_idx after the slots `used` moved together; -1 for paths that are gone."""
        if self.vtx_idx is None:
            return None
        place = np.full(self.num_paths + 1, -1)                                             # one more, for the entries -1
        place[used] = np.arange(len(used))
        old = np.where(self.vtx_idx >= 0, self.vtx_idx, self.num_paths)
        there = np.take_along_axis(np.pad(valid, [(0, 0), (0, 1)]), old, 1)
        return np.where(there, place[old], -1).astype(np.int32)

    # -------------------------------------------------------------------------------------------- several in one
    @staticmethod
    def concat(parts: list["RawPaths"]) -> "RawPaths":
        """The users of several traces of one station, one after another. meta is that of the first; meta["batches"] gathers
        the guard records of all."""
        slots, depth = max(p.num_paths for p in parts), max(p.types.shape[-1] for p in parts)
        columns = {k: _stack([getattr(p, k) for p in parts], 0, {_SLOTS[k]: slots, 2 if k in _DEEP else None: depth}, _FILL.get(k, 0)) for k in _BY_PATH}
        kept = max((p.vtx_idx.shape[1] for p in parts if p.vtx_idx is not None), default=0)
        points = {"vtx_idx": _stack([p.vtx_idx for p in parts], 0, {1: kept}, -1), "vtx": _stack([p.vtx for p in parts], 0, {1: kept, 2: depth}, 0)}
        meta = {**{k: v for k, v in parts[0].meta.items() if k != "guard"}, "batches": [p.meta.get("guard") for p in parts]}
        meta.update({k: [x for p in parts for x in p.meta[k]] for k in PER_USER if all(k in p.meta for p in parts)})
        return RawPaths(**columns, **points, meta=meta)

    @staticmethod
    def concat_paths(parts: list["RawPaths"]) -> "RawPaths":
        """The paths of several traces of the same users and ports side by side. meta is that of the first."""
        if any(p.num_rx != parts[0].num_rx or p.a.shape[1:3] != parts[0].a.shape[1:3] for p in parts):
            raise ValueError("the traces differ in users or ports")
        depth, before = max(p.types.shape[-1] for p in parts), np.cumsum([0] + [p.num_paths for p in parts])
        columns = {k: _stack([getattr(p, k) for p in parts], _SLOTS[k], {2 if k in _DEEP else None: depth}, _FILL.get(k, 0)) for k in _BY_PATH}
        shifted = [None if p.vtx_idx is None else np.where(p.vtx_idx >= 0, p.vtx_idx + first, -1).astype(np.int32) for p, first in zip(parts, before)]
        return RawPaths(**columns, vtx_idx=_stack(shifted, 1, {}, -1), vtx=_stack([p.vtx for p in parts], 1, {2: depth}, 0), meta=dict(parts[0].meta))

    @staticmethod
    def union(parts: list["RawPaths"]) -> "RawPaths":
        """The paths that several traces of the same users found (for example with other rays), each once."""
        out = RawPaths.concat_paths(parts).each_once()[0]
        out.meta["union_of"] = len(parts)
        return out

    def each_once(self) -> tuple["RawPaths", dict]:
        """Every path once, the first of its copies (copies.py), and {per_rx: copies removed, max_power_share: the largest share of
        a user's power that they carried}. Sionna itself returns some diffracted paths twice (LESSONS 60)."""
        met = self.objects if self.objects is not None else self.prims
        if met is None:
            raise ValueError("paths can be compared only with the objects or triangles they meet")
        user, slot = np.nonzero(self.valid)
        first = first_of_same(kind_of(user, self.types[user, slot], met[user, slot]), self.tau[user, slot], self.k_t[user, slot],
                              self.k_r[user, slot], self.a[user, :, :, slot])
        copy = np.zeros_like(self.valid)
        copy[user, slot] = first != np.arange(len(first))
        power = np.where(self.valid, self.path_power(), 0)
        share = np.where(copy, power, 0).sum(1) / np.maximum(power.sum(1), 1e-300)
        return self.masked(~copy) if copy.any() else self, {"per_rx": copy.sum(1).tolist(), "max_power_share": float(share.max(initial=0.0))}

    # -------------------------------------------------------------------------------------------- files
    def sparse_vertices(self, top: int | None = None) -> tuple:
        """(vtx_idx, vtx): the points of all paths, or of the `top` strongest of each user."""
        if self.vertices is None:
            return self.vtx_idx, self.vtx
        order = np.argsort(-np.where(self.valid, self.path_power(), -1.0), 1)
        count = self.valid.sum(1) if top is None else np.minimum(self.valid.sum(1), top)
        index = np.full((self.num_rx, int(count.max(initial=0))), -1, np.int32)
        points = np.zeros((*index.shape, *self.vertices.shape[2:]), np.float32)
        for n in range(self.num_rx):
            kept = np.sort(order[n, :count[n]])
            index[n, :len(kept)], points[n, :len(kept)] = kept, self.vertices[n, kept]
        return index, points

    def save(self, stem, vertex_top: int | None = None, pack: str | None = None):
        """Write <stem>.npz (arrays) and <stem>.json (meta).

        vertex_top   keep the points of only so many of the strongest paths per user
        pack         "compact": the packed form for a diffuse pass (pathpack.py); None: the arrays as they are"""
        if pack == "compact":
            from .pathpack import pack as packed
            arrays = packed(self, vertex_top)
            self.meta["pack"] = {"format": 1, "vertex_top": vertex_top}
        else:
            arrays = {k: x for k in _BY_PATH if (x := getattr(self, k)) is not None and k != "vertices"}
            if self.objects is not None:
                if self.objects.max(initial=-1) >= 2 ** 15:
                    raise ValueError("object ids are stored with 16 bits")
                arrays["objects"] = self.objects.astype(np.int16)
            index, points = self.sparse_vertices(vertex_top)
            if index is not None:
                arrays.update(vtx_idx=index, vtx=points)
                self.meta["vertex_top"] = vertex_top
        write_arrays(with_extension(stem, ".npz"), arrays)
        write_json(with_extension(stem, ".json"), self.meta)

    @classmethod
    def load(cls, stem) -> "RawPaths":
        """Read what save() wrote, packed or not."""
        z, meta = np.load(with_extension(stem, ".npz")), read_json(with_extension(stem, ".json"))
        if "pack_version" in z.files:
            from .pathpack import unpack
            return unpack(z, meta)
        arrays = {k: z[k] for k in (*_BY_PATH, "vtx_idx", "vtx") if k in z.files}
        if "objects" in arrays:
            arrays["objects"] = arrays["objects"].astype(np.int32)
        return cls(**arrays, meta=meta)


# The arrays with one entry per path: where their path slots are, which have a depth axis (always 2), and what fills a gap
_BY_PATH = ("a", "tau", "k_t", "k_r", "doppler", "types", "valid", "prims", "objects", "vertices")
_SLOTS = {k: 3 if k == "a" else 1 for k in _BY_PATH}
_DEEP = ("types", "prims", "objects", "vertices")
_FILL = {"prims": -1, "objects": -1}


def _array(x) -> np.ndarray:
    return np.array(x.numpy() if hasattr(x, "numpy") else x)


def _stack(arrays: list, axis: int, sizes: dict, fill) -> np.ndarray | None:
    """Arrays joined along an axis after padding others to the given sizes {axis: size}; None if one of them is missing."""
    if any(x is None for x in arrays):
        return None
    sizes = {k: v for k, v in sizes.items() if k is not None}
    grown = [np.pad(x, [(0, sizes[k] - n if k in sizes else 0) for k, n in enumerate(x.shape)], constant_values=fill) for x in arrays]
    return np.concatenate(grown, axis)
