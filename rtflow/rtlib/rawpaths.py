"""RawPaths: the paths of one transmitter to many receivers, kept free of the array geometry.

A trace with single-element ports gives, for every receiver n and path p, a small coefficient matrix
a[n, r, t, p] between receive port r and transmit port t, the delay, the departure and arrival directions,
the Doppler shift and the interaction types. Arrays, element patterns, polarization, orientation, frequency
grid and time evolution are applied later by rtlib.synth.

Arrays and shapes (n receivers, p paths padded to the longest link, d = max depth):
    a        complex64 [n, R, T, p]   R, T: receive and transmit ports of the trace (e.g. V/H = 2)
    tau      float32   [n, p]         delay in seconds (0 where invalid)
    k_t      float32   [n, p, 3]      departure unit vector, world frame
    k_r      float32   [n, p, 3]      unit vector from the receiver towards the incoming wave
    doppler  float32   [n, p]         Doppler shift in Hz for the velocities in meta
    types    uint8     [n, p, d]      Sionna InteractionType per depth (0 = none)
    valid    bool      [n, p]
    prims    int64     [n, p, d]      primitive (triangle) of each interaction, -1 where none (optional)
    objects  int32     [n, p, d]      scene object of each interaction (Sionna object_id), -1 where none (optional)
    vertices float32   [n, p, d, 3]   interaction points, world frame (optional; in memory after a trace)
    scatter_key uint64 [n, p]         scatterer-chain key of each path (optional; read from pack format 2)
On disk the interaction points are sparse: vtx_idx int32 [n, K] (path slot, -1 = none) and vtx float32 [n, K, d, 3],
all valid paths or only the K strongest per receiver (save(vertex_top=K)); loaded files keep this sparse form.
meta holds the transmitter, receivers, ports, frequency, trace configuration, versions and guard records.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

# Sionna RT InteractionType values (sionna/rt/constants.py)
NONE, SPECULAR, DIFFUSE, REFRACTION, DIFFRACTION = 0, 1, 2, 4, 8


def unit_from_angles(theta, phi) -> np.ndarray:
    """r_hat(theta, phi) as Sionna builds k_tx / k_rx from the stored angles (paths.py, 2.0.1)."""
    st = np.sin(theta)
    return np.stack([st * np.cos(phi), st * np.sin(phi), np.cos(theta)], -1).astype(np.float32)


def _np(x):
    return np.array(x.numpy() if hasattr(x, "numpy") else x)


@dataclass
class RawPaths:
    a: np.ndarray
    tau: np.ndarray
    k_t: np.ndarray
    k_r: np.ndarray
    doppler: np.ndarray
    types: np.ndarray
    valid: np.ndarray
    meta: dict = field(default_factory=dict)
    prims: np.ndarray | None = None
    objects: np.ndarray | None = None
    vertices: np.ndarray | None = None
    vtx_idx: np.ndarray | None = None
    vtx: np.ndarray | None = None
    scatter_key: np.ndarray | None = None

    # ------------------------------------------------------------------ construction
    @classmethod
    def from_sionna(cls, paths, meta: dict | None = None) -> "RawPaths":
        """Convert a sionna.rt.Paths of ONE transmitter traced with synthetic_array=True."""
        assert paths.synthetic_array, "RawPaths needs synthetic_array=True (one position per device)"
        a_re, a_im = paths.a
        a = _np(a_re) + 1j * _np(a_im)                       # [n, R, 1, T, p]
        assert a.ndim == 5 and a.shape[2] == 1, f"expected one transmitter, got a.shape={a.shape}"
        a = a[:, :, 0].astype(np.complex64)                   # [n, R, T, p]

        def per_link(x):                                      # [n, 1, p] -> [n, p]
            x = _np(x)
            if x.ndim == 5:                                   # antenna dims present: identical, take the first
                x = x[:, 0, :, 0]
            assert x.ndim == 3 and x.shape[1] == 1, x.shape
            return x[:, 0]

        tau = per_link(paths.tau).astype(np.float32)
        theta_t, phi_t = per_link(paths.theta_t), per_link(paths.phi_t)
        theta_r, phi_r = per_link(paths.theta_r), per_link(paths.phi_r)
        doppler = per_link(paths.doppler).astype(np.float32)
        valid = _np(paths.valid).astype(bool)
        if valid.ndim == 5:
            valid = valid.any(axis=(1, 3))
        valid = valid[:, 0] if valid.ndim == 3 else valid
        def per_depth(x):                                     # [d, n, 1, p, (3)] or with antenna dims -> [n, p, d, (3)]
            x = _np(x)
            if x.ndim >= 6 and x.shape[2] != 1:               # [d, n, R, 1, T, p, (3)]: take the first ports
                x = x[:, :, 0, :, 0]
            x = x[:, :, 0]                                    # [d, n, p, (3)]
            return np.moveaxis(x, 0, 2)
        types = per_depth(paths.interactions).astype(np.uint8)            # [n, p, d]
        prims = np.where(types == 0, -1, per_depth(paths.primitives).astype(np.int64))
        objects = np.where(types == 0, -1, per_depth(paths.objects).astype(np.int64)).astype(np.int32)
        vertices = np.where((types == 0)[..., None], 0, per_depth(paths.vertices)).astype(np.float32)   # [n, p, d, 3]
        k_t = unit_from_angles(theta_t, phi_t)
        k_r = unit_from_angles(theta_r, phi_r)
        tau = np.where(valid, tau, 0).astype(np.float32)
        a = np.where(valid[:, None, None, :], a, 0).astype(np.complex64)
        return cls(a, tau, k_t, k_r, doppler, types, valid, dict(meta or {}), prims, objects, vertices)

    # ------------------------------------------------------------------ basic properties
    @property
    def num_rx(self) -> int:
        return self.a.shape[0]

    @property
    def num_paths(self) -> int:
        return self.a.shape[-1]

    def path_power(self) -> np.ndarray:
        """Port-summed power |a|_F^2 of every path [n, p]."""
        return (np.abs(self.a) ** 2).sum(axis=(1, 2))

    def has_type(self, t: int) -> np.ndarray:
        """[n, p] True where any interaction of the path is of type t."""
        return (self.types == t).any(-1)

    # ------------------------------------------------------------------ editing
    def masked(self, keep: np.ndarray) -> "RawPaths":
        """Invalidate the paths where keep is False (shape [n, p]) and drop all-empty path slots."""
        valid = self.valid & keep
        cols = valid.any(0)
        vi = None
        if self.vtx_idx is not None:                          # sparse points: renumber the kept slots
            remap = -np.ones(self.num_paths + 1, np.int64)
            remap[np.nonzero(cols)[0]] = np.arange(int(cols.sum()))
            old = np.where(self.vtx_idx >= 0, self.vtx_idx, self.num_paths)
            ok = (self.vtx_idx >= 0) & np.take_along_axis(np.concatenate([valid, np.zeros((len(valid), 1), bool)], 1),
                                                          old, 1)
            vi = np.where(ok, remap[old], -1).astype(np.int32)
        sl = lambda x: None if x is None else x[:, cols]
        return RawPaths(np.where(valid[:, None, None, :], self.a, 0)[..., cols], np.where(valid, self.tau, 0)[:, cols],
                        self.k_t[:, cols], self.k_r[:, cols], self.doppler[:, cols], self.types[:, cols],
                        valid[:, cols], dict(self.meta), sl(self.prims), sl(self.objects), sl(self.vertices),
                        vi, self.vtx, sl(self.scatter_key))

    def prune(self, rel_db: float | None = None, energy: float | None = None) -> "RawPaths":
        """Drop weak paths per receiver: below rel_db (dB, negative) of its strongest path, or outside the
        strongest set that holds `energy` (e.g. 0.999) of its total power. Records the rule in meta."""
        p = np.where(self.valid, self.path_power(), 0.0)
        keep = self.valid.copy()
        if rel_db is not None:
            keep &= p >= p.max(1, keepdims=True) * 10 ** (rel_db / 10)
        if energy is not None:
            order = np.argsort(-p, 1)
            ps = np.take_along_axis(p, order, 1)
            cum = np.cumsum(ps, 1) / np.maximum(ps.sum(1, keepdims=True), 1e-300)
            k = (cum < energy).sum(1) + 1                    # number of paths needed per receiver
            rank = np.empty_like(order)
            np.put_along_axis(rank, order, np.arange(p.shape[1])[None].repeat(p.shape[0], 0), 1)
            keep &= rank < k[:, None]
        out = self.masked(keep)
        out.meta.setdefault("pruning", []).append({"rel_db": rel_db, "energy": energy})
        return out

    @staticmethod
    def concat(parts: list["RawPaths"]) -> "RawPaths":
        """Concatenate along receivers; pads the path axis with invalid slots. meta of the first part,
        per-part guard records gathered under meta['batches']."""
        P = max(x.num_paths for x in parts)
        d = max(x.types.shape[-1] for x in parts)

        def pad(x, axis, n, value=0):
            w = [(0, 0)] * x.ndim
            w[axis] = (0, n - x.shape[axis])
            return np.pad(x, w, constant_values=value)

        a = np.concatenate([pad(x.a, 3, P) for x in parts], 0)
        tau = np.concatenate([pad(x.tau, 1, P) for x in parts], 0)
        k_t = np.concatenate([pad(x.k_t, 1, P) for x in parts], 0)
        k_r = np.concatenate([pad(x.k_r, 1, P) for x in parts], 0)
        dop = np.concatenate([pad(x.doppler, 1, P) for x in parts], 0)
        types = np.concatenate([pad(pad(x.types, 1, P), 2, d) for x in parts], 0)
        valid = np.concatenate([pad(x.valid, 1, P, False) for x in parts], 0)
        prims = None if any(x.prims is None for x in parts) else \
            np.concatenate([pad(pad(x.prims, 1, P, -1), 2, d, -1) for x in parts], 0)
        objects = None if any(x.objects is None for x in parts) else \
            np.concatenate([pad(pad(x.objects, 1, P, -1), 2, d, -1) for x in parts], 0)
        vertices = None if any(x.vertices is None for x in parts) else \
            np.concatenate([pad(pad(x.vertices, 1, P), 2, d) for x in parts], 0)
        vi = vt = None
        if all(x.vtx_idx is not None for x in parts):
            K = max(x.vtx_idx.shape[1] for x in parts)
            vi = np.concatenate([pad(x.vtx_idx, 1, K, -1) for x in parts], 0)
            vt = np.concatenate([pad(pad(x.vtx, 1, K), 2, d) for x in parts], 0)
        keys = None if any(x.scatter_key is None for x in parts) else \
            np.concatenate([pad(x.scatter_key, 1, P) for x in parts], 0)
        meta = dict(parts[0].meta)
        meta["batches"] = [x.meta.get("guard") for x in parts]
        for key in ("rx_positions", "rx_velocities", "rx_orientations"):
            if all(key in x.meta for x in parts):
                meta[key] = sum((list(x.meta[key]) for x in parts), [])
        meta.pop("guard", None)
        return RawPaths(a, tau, k_t, k_r, dop, types, valid, meta, prims, objects, vertices, vi, vt, keys)

    @staticmethod
    def concat_paths(parts: list["RawPaths"]) -> "RawPaths":
        """Concatenate path sets of the SAME receivers along the path axis (e.g. first pass and diffuse pass);
        port dimensions must agree. meta of the first part."""
        n = parts[0].num_rx
        assert all(x.num_rx == n and x.a.shape[1:3] == parts[0].a.shape[1:3] for x in parts), "receivers/ports differ"
        d = max(x.types.shape[-1] for x in parts)
        pad_d = lambda t, v=0: np.pad(t, [(0, 0), (0, 0), (0, d - t.shape[-1])], constant_values=v)
        pad_v = lambda t: np.pad(t, [(0, 0), (0, 0), (0, d - t.shape[2]), (0, 0)])
        prims = None if any(x.prims is None for x in parts) else np.concatenate([pad_d(x.prims, -1) for x in parts], 1)
        objects = None if any(x.objects is None for x in parts) else np.concatenate([pad_d(x.objects, -1) for x in parts], 1)
        vertices = None if any(x.vertices is None for x in parts) else np.concatenate([pad_v(x.vertices) for x in parts], 1)
        vi = vt = None
        if all(x.vtx_idx is not None for x in parts):
            off = np.cumsum([0] + [x.num_paths for x in parts[:-1]])
            vi = np.concatenate([np.where(x.vtx_idx >= 0, x.vtx_idx + o, -1) for x, o in zip(parts, off)], 1).astype(np.int32)
            vt = np.concatenate([pad_v(x.vtx) for x in parts], 1)
        keys = None if any(x.scatter_key is None for x in parts) else np.concatenate([x.scatter_key for x in parts], 1)
        return RawPaths(np.concatenate([x.a for x in parts], 3), np.concatenate([x.tau for x in parts], 1),
                        np.concatenate([x.k_t for x in parts], 1), np.concatenate([x.k_r for x in parts], 1),
                        np.concatenate([x.doppler for x in parts], 1),
                        np.concatenate([pad_d(x.types) for x in parts], 1),
                        np.concatenate([x.valid for x in parts], 1), dict(parts[0].meta), prims, objects, vertices, vi, vt,
                        keys)

    def path_keys(self, tau_res: float = 1e-12, dir_res: float = 1e-4) -> np.ndarray:
        """[n, p, 7 + 2d] integer keys: delay, departure and arrival directions, and the type and triangle of every
        interaction. The same path found twice gets the same key. Distinct paths keep distinct keys, including
        ground-then-wall against wall-then-ground (same delay and directions, other triangle order) and diffuse hits
        on one triangle whose delays coincide (other directions)."""
        assert self.prims is not None, "path keys need the interaction triangles (traces from rtlib >= union support)"
        return np.concatenate([np.round(self.tau / tau_res)[..., None], np.round(self.k_t / dir_res),
                               np.round(self.k_r / dir_res), self.types.astype(np.int64), self.prims],
                              -1).astype(np.int64)

    def _points(self, n, j):
        """Interaction points [d, 3] of path slot j of receiver n, or None if not kept."""
        if self.vertices is not None:
            return self.vertices[n, j]
        if self.vtx_idx is not None:
            w = np.nonzero(self.vtx_idx[n] == j)[0]
            return self.vtx[n, w[0]] if len(w) else None
        return None

    def drop_chain_duplicates(self, tol_tau: float = 1e-11, cos_tol: float = 0.9999) -> tuple["RawPaths", dict]:
        """Keep one path per chain among paths without diffuse interactions.

        Such a path is fixed by its chain (interaction types, objects and triangles, in order): the image method gives
        one solution per chain. Sionna 2.2 nevertheless returns some diffraction chains twice, solved from slightly
        different candidate points (delays equal to 1e-13 s, coefficients to 1e-4), and union()'s quantised key can
        keep both (campus_rt LESSONS 60). Returns the cleaned paths and {per_rx removed counts, max power share}."""
        if self.prims is None or self.objects is None:
            return self, {"per_rx": [0] * self.num_rx, "max_power_share": 0.0}
        keep = self.valid.copy()
        removed, share = [], []
        pw = (np.abs(self.a) ** 2).sum(axis=(1, 2))
        for n in range(self.num_rx):
            seen: dict = {}; r = 0; lost = 0.0
            for j in np.nonzero(self.valid[n])[0]:
                if (self.types[n, j] == DIFFUSE).any():
                    continue
                key = (self.types[n, j].tobytes(), self.objects[n, j].tobytes(), self.prims[n, j].tobytes())
                # Two edges of one triangle share this key (review_code3_Sol), so a row is a copy only if it also
                # has the delay (copies: 1e-13 s; tolerance 1e-11 s = 3 mm) and departure direction (< 0.8 deg) of
                # a kept row. The stored diffraction points of copies differ by up to ~1 cm, so they cannot be used.
                tau, kt = float(self.tau[n, j]), self.k_t[n, j]
                if any(abs(tau - t0) < tol_tau and float(np.dot(kt, k0)) > cos_tol for t0, k0 in seen.get(key, ())):
                    keep[n, j] = False; r += 1; lost += float(pw[n, j])
                else:
                    seen.setdefault(key, []).append((tau, kt))
            removed.append(r); share.append(lost / max(float(pw[n][self.valid[n]].sum()), 1e-300))
        out = self.masked(keep) if sum(removed) else self
        return out, {"per_rx": removed, "max_power_share": float(max(share)) if share else 0.0}

    @staticmethod
    def union(parts: list["RawPaths"]) -> "RawPaths":
        """Paths of the same receivers found by several traces (e.g. different seeds), each geometric path once."""
        allp = RawPaths.concat_paths(parts)
        keys = allp.path_keys()
        keep = np.zeros_like(allp.valid)
        for i in range(allp.num_rx):
            v = np.nonzero(allp.valid[i])[0]
            _, first = np.unique(keys[i, v], axis=0, return_index=True)
            keep[i, v[first]] = True
        out = allp.masked(keep)
        out.meta["union_of"] = len(parts)
        return out

    # ------------------------------------------------------------------ storage
    def sparse_vertices(self, top: int | None = None):
        """(vtx_idx [n, K], vtx [n, K, d, 3]): the points of all valid paths, or of the `top` strongest per receiver."""
        if self.vertices is None:
            return self.vtx_idx, self.vtx
        p = np.where(self.valid, self.path_power(), -1.0)
        order = np.argsort(-p, 1)
        cnt = self.valid.sum(1) if top is None else np.minimum(self.valid.sum(1), top)
        K = int(cnt.max()) if len(cnt) else 0
        vi = -np.ones((self.num_rx, K), np.int32)
        vt = np.zeros((self.num_rx, K) + self.vertices.shape[2:], np.float32)
        for i in range(self.num_rx):
            j = np.sort(order[i, :cnt[i]])
            vi[i, :len(j)] = j
            vt[i, :len(j)] = self.vertices[i, j]
        return vi, vt

    def path_vertices(self, i: int, j: int):
        """Interaction points [k, 3] of path j of receiver i (k = its number of interactions), None if not stored."""
        k = int((self.types[i, j] != 0).sum())
        if self.vertices is not None:
            return self.vertices[i, j, :k]
        if self.vtx_idx is None:
            return None
        hit = np.nonzero(self.vtx_idx[i] == j)[0]
        return None if len(hit) == 0 else self.vtx[i, hit[0], :k]

    def save(self, stem: str | Path, vertex_top: int | None = None, pack: str | None = None,
             energy: float | None = None, keep_prims: bool = False, pack_version: int = 1,
             object_frames: dict | None = None) -> None:
        """Write stem.npz (arrays) and stem.json (meta). Interaction points are written sparse: all valid paths, or
        the `vertex_top` strongest per receiver; object ids as int16.
        pack="compact" writes pack format 1 (rtlib.pathpack: ragged, quantised far below the channel's resolution,
        optionally without the weakest paths beyond `energy`); pack_version=2 writes pack format 2 (Doppler kept,
        16-bit object ids, scatterer keys; object_frames as in rtlib.pathpack.scatter_keys). load() reads all forms."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        if pack == "compact":
            from .pathpack import pack as _pack
            arrays = _pack(self, energy=energy, keep_prims=keep_prims, vertex_top=vertex_top, version=pack_version,
                           object_frames=object_frames)
            self.meta["pack"] = {"format": pack_version, "energy": energy, "keep_prims": keep_prims,
                                 "vertex_top": vertex_top,
                                 "kept_power_share_min": float(arrays["kept_power_share"].min()) if len(arrays["kept_power_share"]) else 1.0}
            np.savez_compressed(stem.with_suffix(".npz"), **arrays)
            stem.with_suffix(".json").write_text(json.dumps(self.meta, indent=1, default=_json_default))
            return
        extra = {} if self.prims is None else {"prims": self.prims}
        if self.objects is not None:
            assert self.objects.max(initial=-1) < 32767, "object ids are stored as int16"
            extra["objects"] = self.objects.astype(np.int16)
        vi, vt = self.sparse_vertices(vertex_top)
        if vi is not None:
            extra.update(vtx_idx=vi, vtx=vt)
            self.meta["vertex_top"] = vertex_top
        np.savez_compressed(stem.with_suffix(".npz"), a=self.a, tau=self.tau, k_t=self.k_t, k_r=self.k_r,
                            doppler=self.doppler, types=self.types, valid=self.valid, **extra)
        stem.with_suffix(".json").write_text(json.dumps(self.meta, indent=1, default=_json_default))

    @classmethod
    def load(cls, stem: str | Path) -> "RawPaths":
        stem = Path(stem)
        z = np.load(stem.with_suffix(".npz"))
        meta = json.loads(stem.with_suffix(".json").read_text())
        if "pack_version" in z.files:
            from .pathpack import unpack
            return unpack(z, meta)
        g = lambda k, dt=None: (z[k] if dt is None else z[k].astype(dt)) if k in z.files else None
        return cls(z["a"], z["tau"], z["k_t"], z["k_r"], z["doppler"], z["types"], z["valid"], meta,
                   g("prims"), g("objects", np.int32), None, g("vtx_idx"), g("vtx"))


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    raise TypeError(type(o))
