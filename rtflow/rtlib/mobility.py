"""Time evolution of ray-traced channels for moving users (stage 5).

A user moves at constant velocity v during an episode. Its first pass (line of sight, specular reflection,
diffraction) is traced at solve points every `step` metres along the trajectory; between two solves each path is
carried forward by its Doppler shift, and the channels extrapolated from the two neighbouring solves are blended
with a linear cross-fade:
    H(t) = (1 - w) H_i(t) + w H_{i+1}(t),  w = (t - t_i) / (t_{i+1} - t_i),
    H_i(t) = sum_p a_p exp(j 2 pi f_D,p (t - t_i)) exp(-j 2 pi (f_c + f) (tau_p - tau_ref))   (paths of solve i)
The diffuse pass is traced once at the start of the episode and carried by Doppler for the whole episode, so its
scatterers (ray hits) stay the same; one reference delay tau_ref per link and episode keeps the carrier phase
continuous across solves (LESSONS 7). Doppler shifts are recomputed from v and each path's arrival direction.
"""
from __future__ import annotations

import numpy as np

from .devices import ArraySpec
from .rawpaths import RawPaths
from .synth import synthesize


def select_rx(raw: RawPaths, idx) -> RawPaths:
    """The receivers idx (list or slice) of a RawPaths, with their meta entries."""
    idx = np.atleast_1d(np.arange(raw.num_rx)[idx])
    meta = dict(raw.meta)
    for key in ("rx_positions", "rx_velocities", "rx_orientations"):
        if key in meta:
            meta[key] = [meta[key][i] for i in idx]
    sel = lambda x: None if x is None else x[idx]
    return RawPaths(raw.a[idx], raw.tau[idx], raw.k_t[idx], raw.k_r[idx], raw.doppler[idx], raw.types[idx],
                    raw.valid[idx], meta, sel(raw.prims), sel(raw.objects), sel(raw.vertices), sel(raw.vtx_idx),
                    sel(raw.vtx), sel(raw.scatter_key))


def _synth_one(raw: RawPaths, k: int, times, velocity, tau_ref, bs_array, bs_ort, ue_elem, ue_ort, freqs):
    r = select_rx(raw, [k])
    return synthesize(r, bs_array, bs_ort, ue_elem, freqs, times, ue_orientations=np.asarray(ue_ort)[None],
                      tau_ref=[tau_ref], velocities=np.asarray(velocity, float)[None]).cpu().numpy()[0]   # [T, F, M]


def evolve(first: RawPaths, solve_idx, solve_times, times, velocity, tau_ref: float,
           bs_array: ArraySpec, bs_ort, ue_elem: ArraySpec, ue_ort, freqs,
           diffuse: RawPaths | None = None, diffuse_idx: int = 0, diffuse_time: float = 0.0):
    """Channel [T, F, M] of one user at `times` from first-pass solves at receivers solve_idx of `first` (times
    solve_times, increasing) with cross-fades, plus the diffuse pass at receiver diffuse_idx of `diffuse`
    carried by Doppler from diffuse_time."""
    times = np.asarray(times, float)
    st = np.asarray(solve_times, float)
    out = None
    for i, k in enumerate(solve_idx):
        lo = st[i - 1] if i > 0 else -np.inf
        hi = st[i + 1] if i + 1 < len(st) else np.inf
        sel = (times > lo) & (times < hi)
        if not sel.any():
            continue
        t = times[sel]
        Hi = _synth_one(first, k, t - st[i], velocity, tau_ref, bs_array, bs_ort, ue_elem, ue_ort, freqs)
        if out is None:
            out = np.zeros((len(times),) + Hi.shape[1:], np.complex64)
        w = np.ones(len(t))
        left = t < st[i]
        if i > 0:
            w[left] = (t[left] - st[i - 1]) / (st[i] - st[i - 1])          # rising: weight of solve i after i-1
        right = t > st[i]
        if i + 1 < len(st):
            w[right] = (st[i + 1] - t[right]) / (st[i + 1] - st[i])        # falling: before solve i+1
        out[sel] += (w[:, None, None] * Hi).astype(np.complex64)
    if diffuse is not None:
        out += _synth_one(diffuse, diffuse_idx, times - diffuse_time, velocity, tau_ref, bs_array, bs_ort, ue_elem,
                          ue_ort, freqs)
    return out


def at_solves(raw: RawPaths, idx, tau_ref: float, bs_array: ArraySpec, bs_ort, ue_elem: ArraySpec, ue_ort, freqs):
    """Reference channels [len(idx), F, M]: each receiver's own paths (no extrapolation), one reference delay."""
    r = select_rx(raw, idx)
    n = r.num_rx
    return synthesize(r, bs_array, bs_ort, ue_elem, freqs, [0.0], ue_orientations=np.repeat(np.asarray(ue_ort)[None], n, 0),
                      tau_ref=np.full(n, tau_ref)).cpu().numpy()[:, 0]
