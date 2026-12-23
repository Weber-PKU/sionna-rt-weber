"""The solutions of a moving scene as they are stored (doc/source/simulation/run_format.md, "Blocks").

A solution is one row: a chain (what the path is), a step (when), and the path's coefficient, delay, Doppler shift and
directions. Every step is stored, because paths switch on and off within a millisecond and sparser ones cannot be
interpolated (LESSONS 63). Values are rounded, sorted by chain and step, and written as differences along each chain, which
compress to about a third.

    encode(rows, tau_ref)       arrays of whole numbers for a file
    decode(arrays, tau_ref)     the rows again: chain, iv, kn_chain, kn_tick, kn_a, kn_tau, kn_fd, kn_kt, kn_kr
"""
from __future__ import annotations

import numpy as np

from .codec import TURN, decode_coefficients, decode_directions, encode_directions, encode_magnitudes, encode_phases, narrow

DELAY_STEP_S = 1e-14
DOPPLER_STEP_HZ = 0.01
MAGNITUDE = (-30.0, 2.0)               # powers of ten that the 16 bits span
ALONG_CHAIN = ("kn_lm", "kn_ph", "kn_tau", "kn_fd", "kn_kt", "kn_kr")          # stored as differences along each chain


def encode(rows: dict, tau_ref: float) -> dict:
    """The arrays of one link and pass over a block. rows: tick (the step), chain, a [N, R, T], tau, fd, k_t, k_r."""
    order = np.lexsort((rows["tick"], rows["chain"]))
    tick, chain, a = rows["tick"][order].astype(np.int64), rows["chain"][order].astype(np.int64), rows["a"][order]
    size, first = np.abs(a), _first_of_chain(chain)
    values = {"kn_lm": encode_magnitudes(np.log10(np.maximum(size, 1e-30)), *MAGNITUDE, size == 0), "kn_ph": encode_phases(a),
              "kn_tau": np.round((rows["tau"][order] - tau_ref) / DELAY_STEP_S), "kn_fd": np.round(rows["fd"][order] / DOPPLER_STEP_HZ),
              "kn_kt": encode_directions(rows["k_t"][order]), "kn_kr": encode_directions(rows["k_r"][order])}
    out = {"chain": np.unique(chain), "iv": _intervals(chain, tick), "kn_chain": np.diff(chain, prepend=0), "kn_tick": np.diff(tick, prepend=0)}
    for name in ALONG_CHAIN:
        out[name] = _differences(values[name].astype(np.int64), first)
    out["kn_ph"] = (out["kn_ph"] + TURN // 2) % TURN - TURN // 2                            # the short way round
    return {k: narrow(v) for k, v in out.items()}


def decode(arrays: dict, tau_ref: float) -> dict:
    """The rows encode() was given, rounded. Coefficients, Doppler shifts and directions are single precision, which holds
    their 16 bits."""
    chain, tick = (np.cumsum(np.asarray(arrays[k], np.int64)) for k in ("kn_chain", "kn_tick"))
    first = _first_of_chain(chain)
    values = {name: _sums(np.asarray(arrays[name], np.int64), first) for name in ALONG_CHAIN}
    return {"chain": np.asarray(arrays["chain"], np.int64), "iv": np.asarray(arrays["iv"], np.int64).reshape(-1, 3), "kn_chain": chain, "kn_tick": tick,
            "kn_a": decode_coefficients(values["kn_lm"], values["kn_ph"], *MAGNITUDE, 1).astype(np.complex64), "kn_tau": values["kn_tau"] * DELAY_STEP_S + tau_ref,
            "kn_fd": (values["kn_fd"] * DOPPLER_STEP_HZ).astype(np.float32), "kn_kt": decode_directions(values["kn_kt"]).astype(np.float32),
            "kn_kr": decode_directions(values["kn_kr"]).astype(np.float32)}


def _first_of_chain(chain: np.ndarray) -> np.ndarray:
    return np.r_[True, chain[1:] != chain[:-1]][:len(chain)]


def _intervals(chain: np.ndarray, tick: np.ndarray) -> np.ndarray:
    """[K, 3]: chain, first and last step of every stretch without a gap."""
    begins = np.nonzero(np.r_[True, (np.diff(chain) != 0) | (np.diff(tick) > 1)][:len(chain)])[0]
    ends = np.r_[begins[1:], len(chain)][:len(begins)] - 1
    return np.stack([chain[begins], tick[begins], tick[ends]], 1)


def _differences(v: np.ndarray, first: np.ndarray) -> np.ndarray:
    """Each row minus the one before; the first row of a chain keeps its value."""
    out = np.diff(v, axis=0, prepend=np.zeros_like(v[:1]))
    out[first] = v[first]
    return out


def _sums(d: np.ndarray, first: np.ndarray) -> np.ndarray:
    """What _differences() was given."""
    total, begin = np.cumsum(d, axis=0), np.nonzero(first)[0]
    return total - (total[begin] - d[begin])[np.cumsum(first) - 1]
