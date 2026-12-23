"""Packed storage of a RawPaths, for the many weak paths of a diffuse pass (doc/source/simulation/run_format.md, "Packed diffuse pass").

One link has about 1e5 diffuse paths, so padded float arrays would be 25 to 30 times larger than those of the first pass. Here
the paths of a link follow one another without padding, sorted by delay, and every value is rounded far below what the
channel can resolve. Every path is kept: dropping the weakest 0.01 % of the power distorted some links by -23 dB, because the
antenna pattern weighs paths by up to 30 dB (LESSONS 39).

    pack()      the arrays of a RawPaths, packed
    unpack()    the RawPaths from them
"""
from __future__ import annotations

import numpy as np

from .codec import decode_coefficients, decode_directions, encode_directions, encode_magnitudes, encode_phases
from .devices import wavelength
from .formats import expect

PACK_VERSION = 1
RANGE_DB = 200.0                       # below the strongest coefficient of a link
DELAY_STEP_S = 1e-13
NO_OBJECT = 65535


def pack(raw, vertex_top: int | None = None) -> dict:
    """The packed arrays. vertex_top: keep the points of only so many of the strongest paths per user."""
    users, R, T, _ = raw.a.shape
    order = [np.nonzero(v)[0] for v in raw.valid]
    order = [slots[np.argsort(raw.tau[i, slots], kind="stable")] for i, slots in enumerate(order)]
    count = np.array([len(slots) for slots in order], np.int64)
    row, slot = np.repeat(np.arange(users), count), np.concatenate([*order, np.zeros(0, np.int64)]).astype(np.int64)
    a = raw.a[row, :, :, slot]                                                              # [N, R, T]
    scale = np.array([np.abs(raw.a[i][..., slots]).max() if len(slots) else 1.0 for i, slots in enumerate(order)], float)
    size = np.abs(a) / np.maximum(scale[row][:, None, None], 1e-300)
    offsets = np.concatenate([[0], np.cumsum(count)]).astype(np.int64)
    out = {"pack_version": np.array(PACK_VERSION), "shape": np.array([users, R, T, raw.types.shape[-1]]), "offsets": offsets, "a_scale": scale.astype(np.float32),
           "a_mag": encode_magnitudes(20 * np.log10(np.maximum(size, 1e-300)), -RANGE_DB, 0.0, size == 0), "a_phase": encode_phases(a),
           "tau_delta": _delay_steps(raw.tau[row, slot], offsets), "k_t": encode_directions(raw.k_t[row, slot]), "k_r": encode_directions(raw.k_r[row, slot]),
           "types": raw.types[row, slot].astype(np.uint8), "kept_power_share": np.ones(users, np.float32)}
    if raw.objects is not None:
        objects = raw.objects[row, slot]
        if objects.max(initial=-1) >= NO_OBJECT:
            raise ValueError(f"packed paths store object ids below {NO_OBJECT}")
        out["objects"] = np.where(objects < 0, NO_OBJECT, objects).astype(np.uint16)
    index, points = raw.sparse_vertices(vertex_top)
    if index is not None:                                                                   # point to the packed order
        place = np.full((users, raw.num_paths), -1, np.int64)
        for i, slots in enumerate(order):
            place[i, slots] = np.arange(len(slots))
        new = np.where(index >= 0, place[np.arange(users)[:, None], np.maximum(index, 0)], -1)
        out.update(vtx_idx=new.astype(np.int32), vtx=np.where((new >= 0)[..., None, None], points, 0).astype(np.float32))
    return out


def _delay_steps(tau, offsets) -> np.ndarray:
    """Delays in steps, as differences within each link; the first of a link stands for itself."""
    step = np.round(np.asarray(tau, float) / DELAY_STEP_S).astype(np.int64)
    out = np.diff(step, prepend=0)
    first = offsets[:-1][np.diff(offsets) > 0]
    out[first] = step[first]
    if len(out) and not (0 <= out.min() and out.max() < 2 ** 32):
        raise ValueError("delays out of the range of packed paths")
    return out.astype(np.uint32)


def unpack(z, meta: dict):
    """The RawPaths of a pack (z: an npz file or a dict of its arrays)."""
    from .rawpaths import RawPaths
    expect(int(np.asarray(z["pack_version"])), PACK_VERSION, "a packed diffuse pass")
    users, R, T, depth = (int(x) for x in z["shape"])
    offsets, stored = np.asarray(z["offsets"]), set(getattr(z, "files", z))
    count = np.diff(offsets)
    row, slot = np.repeat(np.arange(users), count), np.arange(offsets[-1]) - np.repeat(offsets[:-1], count)
    slots = max(int(count.max(initial=0)), 1)

    def padded(values, dtype, fill=0):
        out = np.full((users, slots, *np.shape(values)[1:]), fill, dtype)
        out[row, slot] = values
        return out
    a = decode_coefficients(z["a_mag"], z["a_phase"], -RANGE_DB, 0.0, 20) * np.asarray(z["a_scale"], float)[row][:, None, None]
    total = np.cumsum(np.asarray(z["tau_delta"], np.int64))
    before = np.concatenate([[0], total])[offsets[:-1]]
    k_r, valid = padded(decode_directions(z["k_r"]), np.float32), padded(np.ones(len(row), bool), bool, False)
    speed = np.asarray(meta["rx_velocities"], float).reshape(users, 3)                      # only the user moves in a still scene
    doppler = np.where(valid, np.einsum("npk,nk->np", k_r.astype(float), speed) / wavelength(float(meta["frequency_hz"])), 0).astype(np.float32)
    objects = np.asarray(z["objects"]).astype(np.int32) if "objects" in stored else None
    return RawPaths(
        a=padded(a, np.complex64).transpose(0, 2, 3, 1), tau=padded((total - before[row]) * DELAY_STEP_S, np.float32), k_t=padded(decode_directions(z["k_t"]), np.float32),
        k_r=k_r, doppler=doppler, types=padded(z["types"], np.uint8), valid=valid, meta=dict(meta),
        prims=padded(z["prims"], np.int64, -1) if "prims" in stored else None,
        objects=None if objects is None else padded(np.where(objects == NO_OBJECT, -1, objects), np.int32, -1),
        vtx_idx=np.asarray(z["vtx_idx"]) if "vtx_idx" in stored else None, vtx=np.asarray(z["vtx"]) if "vtx" in stored else None)
