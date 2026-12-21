"""Compact storage of RawPaths (pack formats 1 and 2), for the many weak paths of a diffuse pass.

A diffuse pass holds about 1e5 paths per link (one per sampled surface hit that reaches the user), so its padded
float arrays are 25-30 times larger than the first pass. The pack keeps every path that is kept and encodes it
with errors far below what the channel can resolve:
    layout      ragged: the valid paths of each link back to back (offsets), sorted by delay; no padding
    a           per port, log-magnitude (uint16, 0.003 dB steps over 200 dB below the link's strongest path) and
                phase (uint16, 9.6e-5 rad steps)
    tau         uint32 steps of 0.1 ps, delta-coded within each link (the deltas compress well); carrier-phase
                error at most 2 pi f_c 0.05 ps = 1.1e-3 rad
    k_t, k_r    octahedral unit vectors, 2 x int16 each (angular error at most 3.1e-4 rad, median 2.8e-5 rad)
    types       uint8 [N, d] as stored; objects uint8 [N, d] (255 = none)
    prims       dropped unless asked for (they only serve path unions); doppler dropped (recomputed from k_r and the
                stored receiver velocities, as rtlib.synth does)
    points      the sparse interaction points of RawPaths, re-indexed to the sorted order
Optionally, the weakest paths of each link are dropped until a share `1 - energy` of its power is gone (energy=None
keeps all paths). unpack() returns an ordinary padded RawPaths.

Pack format 2 (world runs, campus_rt.rt_run/3) is format 1 with three changes:
    doppler     kept: int16 steps of `doppler_step` Hz (chosen per file so that the largest shift fits); it holds the
                Doppler of every moving object a path touches, which the receiver velocity alone cannot rebuild
    objects     uint16 [N, d] (65535 = none), for worlds with many agent objects
    scatter_key uint64 [N]: a hash of the interaction types, objects and interaction points (1 mm grid, in the
                frame of each interaction's object) of every path. The points of a diffuse path come from rays
                launched at the station, so on static surfaces they do not depend on the receiver: the key names
                the same scatterer chain at every snapshot and receiver (WORLD_PLAN.md section 4)
"""
from __future__ import annotations

import numpy as np

from .rawpaths import RawPaths

PACK_VERSION = 1
PACK_VERSIONS = (1, 2)
MAG_RANGE_DB = 200.0
KEY_GRID_M = 1e-3                                  # interaction points are hashed on a 1 mm grid
TAU_UNIT = 1e-13


def oct_encode(v: np.ndarray) -> np.ndarray:
    """Unit vectors [N, 3] -> int16 [N, 2] (octahedral map)."""
    v = np.asarray(v, np.float64)
    p = v[:, :2] / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-30)
    neg = v[:, 2] < 0
    s = np.where(p >= 0, 1.0, -1.0)
    p[neg] = (1 - np.abs(p[neg][:, ::-1])) * s[neg]
    return np.round(np.clip(p, -1, 1) * 32767).astype(np.int16)


def oct_decode(e: np.ndarray) -> np.ndarray:
    p = np.asarray(e, np.float64) / 32767.0
    z = 1 - np.abs(p).sum(1)
    t = np.clip(-z, 0, None)
    s = np.where(p >= 0, 1.0, -1.0)
    xy = p - t[:, None] * s
    v = np.concatenate([xy, z[:, None]], 1)
    return (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32)


def _keep_mask(raw: RawPaths, energy: float | None) -> np.ndarray:
    if energy is None:
        return raw.valid.copy()
    p = np.where(raw.valid, raw.path_power(), 0.0)
    order = np.argsort(-p, 1)
    ps = np.take_along_axis(p, order, 1)
    cum = np.cumsum(ps, 1) / np.maximum(ps.sum(1, keepdims=True), 1e-300)
    k = (cum < energy).sum(1) + 1
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(p.shape[1])[None].repeat(p.shape[0], 0), 1)
    return raw.valid & (rank < k[:, None])


_FNV_OFFSET = np.uint64(1469598103934665603)
_FNV_PRIME = np.uint64(1099511628211)


def scatter_keys(types: np.ndarray, objects: np.ndarray, vertices: np.ndarray, object_frames: dict | None = None,
                 grid: float = KEY_GRID_M) -> np.ndarray:
    """uint64 [N] keys of N paths from types [N, d], objects [N, d] and interaction points [N, d, 3] (world frame).

    object_frames maps an object id to (R [3, 3], t [3]), the pose of a moving object at this snapshot; its points
    are hashed in the object's own frame, x_local = R^T (x - t). Objects not in the map are static (world frame).
    Interactions of type 0 (none) do not enter the key."""
    types = np.asarray(types); objects = np.asarray(objects).astype(np.int64)
    x = np.asarray(vertices, np.float64).copy()
    for oid, (R, t) in (object_frames or {}).items():
        m = objects == int(oid)
        if m.any():
            x[m] = (x[m] - np.asarray(t, np.float64)) @ np.asarray(R, np.float64)
    q = np.round(x / grid).astype(np.int64)
    h = np.full(len(types), _FNV_OFFSET, np.uint64)
    with np.errstate(over="ignore"):
        for k in range(types.shape[1]):
            act = types[:, k] != 0
            for comp in (types[:, k].astype(np.int64), objects[:, k], q[:, k, 0], q[:, k, 1], q[:, k, 2]):
                hk = (h ^ comp.astype(np.uint64)) * _FNV_PRIME
                h = np.where(act, hk, h)
    return h


def pack(raw: RawPaths, energy: float | None = None, keep_prims: bool = False, vertex_top: int | None = None,
         version: int = 1, object_frames: dict | None = None) -> dict:
    """Arrays of pack format 1 or 2 (see the module docstring); meta goes to the json sidecar as usual.
    Format 2 needs the full interaction points (raw.vertices, as after a trace) for its scatterer keys."""
    assert version in PACK_VERSIONS, version
    keep = _keep_mask(raw, energy)
    n, R, T, P = raw.a.shape
    d = raw.types.shape[-1]
    p_all = np.where(raw.valid, raw.path_power(), 0.0).sum(1)
    p_kept = np.where(keep, raw.path_power(), 0.0).sum(1)
    order_per_link, counts = [], []
    for i in range(n):
        j = np.nonzero(keep[i])[0]
        j = j[np.argsort(raw.tau[i, j], kind="stable")]
        order_per_link.append(j); counts.append(len(j))
    offsets = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    rows = np.repeat(np.arange(n), counts)
    cols = np.concatenate(order_per_link) if counts and sum(counts) else np.zeros(0, np.int64)
    a = raw.a[rows, :, :, cols]                                        # [N, R, T]
    scale = np.array([np.abs(raw.a[i][..., order_per_link[i]]).max() if counts[i] else 1.0 for i in range(n)],
                     np.float64)
    mag = np.abs(a) / np.maximum(scale[rows][:, None, None], 1e-300)
    mag_db = 20 * np.log10(np.maximum(mag, 1e-300))
    q_mag = np.round((np.clip(mag_db, -MAG_RANGE_DB, 0) + MAG_RANGE_DB) / MAG_RANGE_DB * 65534).astype(np.uint16) + 1
    q_mag = np.where(mag > 0, q_mag, 0).astype(np.uint16)              # 0 = exactly zero
    q_ph = np.round(np.mod(np.angle(a), 2 * np.pi) / (2 * np.pi) * 65536).astype(np.int64) % 65536
    q_tau = np.round(raw.tau[rows, cols].astype(np.float64) / TAU_UNIT).astype(np.int64)
    first = offsets[:-1]
    d_tau = q_tau.copy()
    nz = np.ones(len(q_tau), bool); nz[first[np.array(counts) > 0]] = False
    d_tau[1:][nz[1:]] = q_tau[1:][nz[1:]] - q_tau[:-1][nz[1:]]
    assert (d_tau >= 0).all() and (d_tau < 2 ** 32).all()
    out = {"pack_version": np.array(version), "shape": np.array([n, R, T, d]), "offsets": offsets,
           "a_scale": scale.astype(np.float32), "a_mag": q_mag, "a_phase": q_ph.astype(np.uint16),
           "tau_delta": d_tau.astype(np.uint32), "k_t": oct_encode(raw.k_t[rows, cols]),
           "k_r": oct_encode(raw.k_r[rows, cols]), "types": raw.types[rows, cols].astype(np.uint8),
           "kept_power_share": (p_kept / np.maximum(p_all, 1e-300)).astype(np.float32)}
    if raw.objects is not None:
        ob = raw.objects[rows, cols]
        if version == 1:
            assert ob.max(initial=-1) < 255, "pack format 1 stores object ids as uint8 (255 = none): use format 2"
            out["objects"] = np.where(ob < 0, 255, ob).astype(np.uint8)
        else:
            assert ob.max(initial=-1) < 65535, "pack format 2 stores object ids as uint16 (65535 = none)"
            out["objects"] = np.where(ob < 0, 65535, ob).astype(np.uint16)
    if version == 2:
        fd = raw.doppler[rows, cols].astype(np.float64)
        step = max(float(np.abs(fd).max(initial=0.0)) / 32000.0, 1e-4)
        out["doppler"] = np.round(fd / step).astype(np.int16)
        out["doppler_step"] = np.array(step)
        if raw.vertices is not None and raw.objects is not None:
            out["scatter_key"] = scatter_keys(raw.types[rows, cols], raw.objects[rows, cols], raw.vertices[rows, cols],
                                              object_frames)
        else:                                       # re-packing a loaded format-2 file keeps its keys
            assert raw.scatter_key is not None, \
                "pack format 2 needs the interaction points and objects of a fresh trace (or stored keys)"
            out["scatter_key"] = raw.scatter_key[rows, cols].astype(np.uint64)
    if keep_prims and raw.prims is not None:
        out["prims"] = raw.prims[rows, cols].astype(np.int32)
    vi, vt = raw.sparse_vertices(vertex_top)
    if vi is not None:                                                 # re-index the points to the packed order
        pos = -np.ones((n, P), np.int64)
        for i in range(n):
            pos[i, order_per_link[i]] = np.arange(counts[i])
        new = np.where(vi >= 0, pos[np.arange(n)[:, None], np.maximum(vi, 0)], -1)
        out["vtx_idx"] = new.astype(np.int32)
        out["vtx"] = np.where((new >= 0)[..., None, None], vt, 0).astype(np.float32)
    return out


def unpack(z, meta: dict) -> RawPaths:
    """Padded RawPaths from the arrays of pack format 1 or 2 (z: an npz file or dict); format 2 fills scatter_key."""
    v = int(np.asarray(z["pack_version"]))
    fmt = (meta.get("pack") or {}).get("format", v)
    if v not in PACK_VERSIONS or int(fmt) != v:
        raise ValueError(f"pack format {v} (sidecar {fmt}) is not one of {PACK_VERSIONS}")
    n, R, T, d = [int(x) for x in z["shape"]]
    off = np.asarray(z["offsets"])
    counts = np.diff(off)
    P = int(counts.max()) if n and counts.max() > 0 else 1
    rows = np.repeat(np.arange(n), counts)
    cols = np.concatenate([np.arange(c) for c in counts]) if len(counts) else np.zeros(0, np.int64)
    q_mag = np.asarray(z["a_mag"]).astype(np.float64)
    mag = np.where(q_mag > 0, 10 ** (((q_mag - 1) / 65534 * MAG_RANGE_DB - MAG_RANGE_DB) / 20), 0.0)
    ph = np.asarray(z["a_phase"]).astype(np.float64) / 65536 * 2 * np.pi
    scale = np.asarray(z["a_scale"]).astype(np.float64)
    a_flat = (mag * np.exp(1j * ph) * scale[rows][:, None, None]).astype(np.complex64)
    q = np.asarray(z["tau_delta"]).astype(np.int64)
    tau_flat = np.empty(len(q), np.float64)
    for i in range(n):
        s = slice(off[i], off[i + 1])
        tau_flat[s] = np.cumsum(q[s]) * TAU_UNIT
    a = np.zeros((n, R, T, P), np.complex64); a[rows, :, :, cols] = a_flat
    tau = np.zeros((n, P), np.float32); tau[rows, cols] = tau_flat
    k_t = np.zeros((n, P, 3), np.float32); k_t[rows, cols] = oct_decode(z["k_t"])
    k_r = np.zeros((n, P, 3), np.float32); k_r[rows, cols] = oct_decode(z["k_r"])
    types = np.zeros((n, P, d), np.uint8); types[rows, cols] = z["types"]
    valid = np.zeros((n, P), bool); valid[rows, cols] = True
    files = z.files if hasattr(z, "files") else list(z)
    key = None
    if v == 1:                                     # format 1 kept no Doppler: rebuild the receiver term (static scene)
        vel = np.asarray(meta.get("rx_velocities", np.zeros((n, 3))), np.float64).reshape(n, 3)
        lam = 299792458.0 / float(meta.get("frequency_hz", 3.5e9))
        doppler = np.where(valid, np.einsum("npk,nk->np", k_r.astype(np.float64), vel) / lam, 0).astype(np.float32)
    else:
        doppler = np.zeros((n, P), np.float32)
        doppler[rows, cols] = np.asarray(z["doppler"]).astype(np.float64) * float(np.asarray(z["doppler_step"]))
        key = np.zeros((n, P), np.uint64); key[rows, cols] = np.asarray(z["scatter_key"])
    objects = prims = None
    if "objects" in files:
        none = 255 if v == 1 else 65535
        objects = -np.ones((n, P, d), np.int32)
        ob = np.asarray(z["objects"]).astype(np.int32)
        objects[rows, cols] = np.where(ob == none, -1, ob)
    if "prims" in files:
        prims = -np.ones((n, P, d), np.int64); prims[rows, cols] = z["prims"]
    vi = vt = None
    if "vtx_idx" in files:
        vi, vt = np.asarray(z["vtx_idx"]), np.asarray(z["vtx"])
    return RawPaths(a, tau, k_t, k_r, doppler, types, valid, dict(meta), prims, objects, None, vi, vt, key)
