"""How numbers are rounded for storage: directions, and coefficients as magnitude and phase. Shared by both stores
(pathpack for still scenes, trackstore for moving ones). The errors lie far below what a channel can resolve."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

TURN = 65536                      # phase steps in a full turn
TOP = 65534                       # magnitude codes 1 to TOP + 1; 0 stands for exactly zero


def encode_directions(v) -> np.ndarray:
    """Unit vectors [N, 3] as int16 [N, 2]: projected on an octahedron and unfolded. Exact to 3e-4 rad."""
    v = np.asarray(v, float)
    x, y, z = (v / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-30)).T
    below = z < 0
    x, y = np.where(below, (1 - np.abs(y)) * _side(x), x), np.where(below, (1 - np.abs(x)) * _side(y), y)
    return np.round(np.stack([x, y], 1) * 32767).astype(np.int16)


def decode_directions(code) -> np.ndarray:
    """The unit vectors [N, 3], float64."""
    x, y = (np.asarray(code, float) / 32767).T
    z = 1 - np.abs(x) - np.abs(y)
    below = z < 0
    v = np.stack([np.where(below, (1 - np.abs(y)) * _side(x), x), np.where(below, (1 - np.abs(x)) * _side(y), y), z], 1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _side(x):
    return np.where(x >= 0, 1.0, -1.0)


def encode_magnitudes(level, low: float, high: float, zero) -> np.ndarray:
    """Logarithmic levels between low and high as uint16; 0 where `zero`."""
    code = np.round((np.clip(level, low, high) - low) / (high - low) * TOP).astype(np.int64) + 1
    return np.where(zero, 0, code).astype(np.uint16)


def encode_phases(a) -> np.ndarray:
    """Phases of complex numbers as uint16."""
    return (np.round(np.angle(a) / (2 * np.pi) * TURN).astype(np.int64) % TURN).astype(np.uint16)


@lru_cache(maxsize=4)
def _tables(low: float, high: float, step: float):
    """Magnitude of every code, and cosine and sine of every phase code: looked up, which is four times faster."""
    code = np.arange(TURN)
    magnitude = np.where(code > 0, 10 ** (((code - 1) / TOP * (high - low) + low) / step), 0.0)
    turn = np.exp(1j * np.where(code >= TURN // 2, code - TURN, code) / TURN * 2 * np.pi)
    return magnitude, turn.real.copy(), turn.imag.copy()


def decode_coefficients(magnitude, phase, low: float, high: float, step: float) -> np.ndarray:
    """Complex numbers from both codes. A level L stands for the magnitude 10 ** (L / step)."""
    size, cos, sin = _tables(low, high, step)
    size, phase = size[np.asarray(magnitude, np.int64)], np.asarray(phase, np.int64) % TURN
    out = np.empty(size.shape, complex)
    out.real, out.imag = size * cos[phase], size * sin[phase]
    return out


def narrow(x) -> np.ndarray:
    """The same whole numbers in the smallest signed type that holds them."""
    x = np.asarray(x)
    if x.dtype.kind not in "iu" or x.size == 0:
        return x
    low, high = int(x.min()), int(x.max())
    return x.astype(next(t for t in (np.int8, np.int16, np.int32, np.int64) if np.iinfo(t).min <= low and high <= np.iinfo(t).max))
