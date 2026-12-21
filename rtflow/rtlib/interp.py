"""Path-level interpolation of a link between two snapshots (WORLD_PLAN.md section 4).

The channel itself cannot be interpolated across 100 ms: a pedestrian moves 1.6 wavelengths and the channel
decorrelates within about 27 ms. Each path's delay, coefficient and directions change smoothly while it exists, so
paths are matched between snapshots i and i + 1 and interpolated one by one; the propagation phase follows from the
interpolated delay. One pass at a time (passes differ in their traced ports).

    match()         one-to-one pairs between two snapshots of one link and one pass. Diffuse passes match on the
                    scatterer key (pack format 2). Other passes match within a signature (interaction types,
                    objects, and the plane of every specular reflection derived from the path's own geometry),
                    by delay consistency and nearest interaction points
    interpolate()   instantaneous path sets at given times:
                      "hermite"   matched delays on a cubic Hermite curve with slopes -f_D / f_c from the traced Doppler
                      "linear"    matched delays linear in time
                      "crossfade" no matching: each snapshot carried by its Doppler, linear cross-fade (rtlib.mobility)
                    Matched coefficients (Sionna's a holds no propagation phase) are interpolated in log-magnitude and
                    unwrapped phase, or linearly near zeros; directions on the sphere. Unmatched paths are carried
                    from their own snapshot by their Doppler and faded with a raised cosine across the interval.
    checks()        per-interval diagnostics: Doppler consistency of the pairs, power share of unmatched paths
Output paths are instantaneous: synthesize them with times [0] (rtlib.synth), one row per time instant.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .rawpaths import DIFFUSE, SPECULAR, RawPaths

C = 299792458.0


@dataclass
class LinkSnap:
    """The valid paths of one link and one pass at one snapshot."""
    t: float                       # s
    a: np.ndarray                  # complex [p, R, T]
    tau: np.ndarray                # [p] s
    k_t: np.ndarray                # [p, 3]
    k_r: np.ndarray                # [p, 3]
    fd: np.ndarray                 # [p] Hz, traced Doppler (UE and moving objects)
    types: np.ndarray              # [p, d]
    objects: np.ndarray            # [p, d]
    vertices: np.ndarray | None    # [p, d, 3]
    key: np.ndarray | None         # [p] uint64 scatterer keys (diffuse pass)

    @property
    def n(self) -> int:
        return len(self.tau)

    def power(self) -> np.ndarray:
        return (np.abs(self.a) ** 2).sum(axis=(1, 2))

    @classmethod
    def from_raw(cls, raw: RawPaths, row: int, t: float) -> "LinkSnap":
        v = np.nonzero(raw.valid[row])[0]
        vert = None
        if raw.vertices is not None:
            vert = raw.vertices[row, v].astype(np.float64)
        elif raw.vtx_idx is not None:                           # sparse points on disk: complete only if all kept
            idx = raw.vtx_idx[row]
            pos = {int(j): k for k, j in enumerate(idx) if j >= 0}
            if all(int(j) in pos for j in v):
                vert = np.stack([raw.vtx[row, pos[int(j)]] for j in v]).astype(np.float64) if len(v) else \
                    np.zeros((0, raw.types.shape[-1], 3))
        key = None if raw.scatter_key is None else raw.scatter_key[row, v]
        ob = raw.objects[row, v] if raw.objects is not None else np.full(raw.types[row, v].shape, -1)
        return cls(float(t), raw.a[row][..., v].transpose(2, 0, 1).astype(np.complex128),
                   raw.tau[row, v].astype(np.float64), raw.k_t[row, v].astype(np.float64),
                   raw.k_r[row, v].astype(np.float64), raw.doppler[row, v].astype(np.float64),
                   raw.types[row, v], ob, vert, key)


# ------------------------------------------------------------------------------------------------ matching
def _planes(s: LinkSnap, i: int) -> np.ndarray:
    """[k, 4] (unit normal, offset) of every interaction of path i, from its own geometry (zeros where the
    interaction is not a specular reflection): the normal of a mirror is along k_out - k_in."""
    d = int((s.types[i] != 0).sum())
    out = np.zeros((d, 4))
    if s.vertices is None:
        return out
    x = s.vertices[i, :d]
    for k in range(d):
        if s.types[i, k] != SPECULAR:
            continue
        kin = s.k_t[i] if k == 0 else x[k] - x[k - 1]
        kout = -s.k_r[i] if k == d - 1 else x[k + 1] - x[k]
        kin = kin / np.linalg.norm(kin); kout = kout / np.linalg.norm(kout)
        nrm = kout - kin; nn = np.linalg.norm(nrm)
        if nn > 1e-9:
            nrm = nrm / nn
            out[k, :3] = nrm; out[k, 3] = nrm @ x[k]
    return out


def _step_ok(a0, a1, max_step) -> bool:
    """True when the dominant entry of a path's coefficient turns by at most max_step between the snapshots."""
    k = np.unravel_index(np.argmax(np.abs(a0) * np.abs(a1)), a0.shape)
    if a0[k] == 0 or a1[k] == 0:
        return True
    return abs(np.angle(a1[k] / a0[k])) <= max_step


def signature(s: LinkSnap, i: int) -> tuple:
    """Interaction types and objects: paths of different signatures are never paired."""
    d = int((s.types[i] != 0).sum())
    return (tuple(int(x) for x in s.types[i, :d]), tuple(int(x) for x in s.objects[i, :d]))


def match(s0: LinkSnap, s1: LinkSnap, gate_cycles: float = 2.0, max_move_m: float = 3.0, max_turn_deg: float = 10.0,
          plane_deg: float = 2.0, plane_m: float = 0.1, max_coeff_step: float = np.pi / 4, fc: float = 3.5e9):
    """(i0, i1) index arrays of one-to-one pairs. Diffuse paths (with keys) pair on equal keys; a key seen twice in a
    snapshot is ambiguous and stays unpaired. Other paths pair within their signature (types, objects) when
      - the delay residual eps = f_c [(tau1 - tau0) - dt (tau0' + tau1') / 2] is within gate_cycles,
      - no interaction point moved by more than max_move_m,
      - departure and arrival directions turned by less than max_turn_deg,
      - every specular reflection lies on the same plane (normals within plane_deg, offsets within plane_m),
      - the dominant coefficient entry turns by at most max_coeff_step (rad). A diffraction coefficient changes sign
        where a geometrical-optics path appears or vanishes; such a pair is an event, not a smooth path;
    candidates are taken greedily by |eps| plus the move in metres. Keyed diffuse pairs pass the last test too."""
    dt = s1.t - s0.t
    i0s, i1s = [], []
    diff0 = (s0.types == DIFFUSE).any(1) if s0.n else np.zeros(0, bool)
    diff1 = (s1.types == DIFFUSE).any(1) if s1.n else np.zeros(0, bool)
    keyed = s0.key is not None and s1.key is not None
    if keyed:
        k0, c0 = np.unique(s0.key[diff0], return_counts=True)
        k1, c1 = np.unique(s1.key[diff1], return_counts=True)
        once0 = set(k0[c0 == 1].tolist()); once1 = set(k1[c1 == 1].tolist())
        pos1 = {int(k): j for j, k in enumerate(s1.key) if diff1[j] and int(k) in once1}
        for i, k in enumerate(s0.key):
            if diff0[i] and int(k) in once0 and int(k) in pos1 and _step_ok(s0.a[i], s1.a[pos1[int(k)]], max_coeff_step):
                i0s.append(i); i1s.append(pos1[int(k)])
    groups: dict = {}
    for j in (np.nonzero(~diff1)[0] if keyed else range(s1.n)):
        groups.setdefault(signature(s1, j), []).append(j)
    cos_turn = np.cos(np.radians(max_turn_deg)); cos_plane = np.cos(np.radians(plane_deg))
    pl1 = {}
    cand = []
    for i in (np.nonzero(~diff0)[0] if keyed else range(s0.n)):
        js = groups.get(signature(s0, i), [])
        if not js:
            continue
        pl0 = _planes(s0, i)
        for j in js:
            eps = fc * ((s1.tau[j] - s0.tau[i]) + dt * (s0.fd[i] + s1.fd[j]) / (2 * fc))
            if abs(eps) > gate_cycles or s0.k_t[i] @ s1.k_t[j] < cos_turn or s0.k_r[i] @ s1.k_r[j] < cos_turn:
                continue
            move = 0.0
            if s0.vertices is not None and s1.vertices is not None:
                dd = int((s0.types[i] != 0).sum())
                move = float(np.abs(s1.vertices[j, :dd] - s0.vertices[i, :dd]).max()) if dd else 0.0
                if move > max_move_m:
                    continue
                if j not in pl1:
                    pl1[j] = _planes(s1, j)
                spec = np.abs(pl0[:, :3]).sum(1) > 0
                if spec.any():
                    dots = np.abs((pl0[spec, :3] * pl1[j][spec, :3]).sum(1))
                    offs = np.abs(np.abs(pl0[spec, 3]) - np.abs(pl1[j][spec, 3]))
                    if (dots < cos_plane).any() or (offs > plane_m).any():
                        continue
            if not _step_ok(s0.a[i], s1.a[j], max_coeff_step):
                continue
            cand.append((abs(eps) + move, i, j))
    used0, used1 = set(i0s), set(i1s)
    for _, i, j in sorted(cand):
        if i not in used0 and j not in used1:
            i0s.append(i); i1s.append(j); used0.add(i); used1.add(j)
    return np.array(i0s, int), np.array(i1s, int)


def checks(s0: LinkSnap, s1: LinkSnap, i0, i1, fc: float = 3.5e9) -> dict:
    """Diagnostics of one interval: power share of unpaired paths at each end, power-weighted Doppler consistency."""
    p0, p1 = s0.power(), s1.power()
    un0 = np.setdiff1d(np.arange(s0.n), i0); un1 = np.setdiff1d(np.arange(s1.n), i1)
    dt = s1.t - s0.t
    eps = fc * ((s1.tau[i1] - s0.tau[i0]) + dt * (s0.fd[i0] + s1.fd[i1]) / (2 * fc)) if len(i0) else np.zeros(0)
    w = np.sqrt(p0[i0] * p1[i1]) if len(i0) else np.zeros(0)
    return {"pairs": int(len(i0)), "unpaired_share_0": float(p0[un0].sum() / max(p0.sum(), 1e-300)),
            "unpaired_share_1": float(p1[un1].sum() / max(p1.sum(), 1e-300)),
            "eps_abs_max": float(np.abs(eps).max()) if len(eps) else 0.0,
            "eps_abs_powerweighted": float((np.abs(eps) * w).sum() / max(w.sum(), 1e-300)) if len(eps) else 0.0}


# ------------------------------------------------------------------------------------------------ interpolation
def hermite(t0, t1, y0, y1, d0, d1, t):
    """Cubic Hermite through (t0, y0, slope d0) and (t1, y1, slope d1), at times t [T]; arrays broadcast as [T, p]."""
    h = t1 - t0
    u = ((np.asarray(t, float) - t0) / h)[:, None]
    h00 = 2 * u ** 3 - 3 * u ** 2 + 1; h10 = u ** 3 - 2 * u ** 2 + u
    h01 = -2 * u ** 3 + 3 * u ** 2; h11 = u ** 3 - u ** 2
    return h00 * y0 + h10 * h * d0 + h01 * y1 + h11 * h * d1


def coeff(a0, a1, u, floor_rel: float = 1e-3):
    """Interpolated coefficients [T, p, R, T]: log-magnitude and unwrapped phase where both ends are above
    floor_rel of the pair's largest entry, linear in the complex plane otherwise."""
    u = np.asarray(u, float)[:, None, None, None]
    m0, m1 = np.abs(a0), np.abs(a1)
    ref = np.maximum(np.maximum(m0, m1).max(axis=(1, 2), keepdims=True), 1e-300)
    ok = (m0 > floor_rel * ref) & (m1 > floor_rel * ref)
    lin = (1 - u) * a0 + u * a1
    with np.errstate(divide="ignore", invalid="ignore"):
        dph = np.angle(a1 / np.where(a0 == 0, 1, a0))                 # phase step in (-pi, pi]
        lm = np.exp((1 - u) * np.log(np.maximum(m0, 1e-300)) + u * np.log(np.maximum(m1, 1e-300)))
        polar = lm * np.exp(1j * (np.angle(a0) + u * dph))
    return np.where(ok, polar, lin)


def slerp(v0, v1, u):
    u = np.asarray(u, float)[:, None, None]
    dot = np.clip((v0 * v1).sum(-1, keepdims=True), -1.0, 1.0)
    om = np.arccos(dot)[None]
    so = np.sin(om)
    small = so < 1e-9
    w0 = np.where(small, 1 - u, np.sin((1 - u) * om) / np.where(small, 1, so))
    w1 = np.where(small, u, np.sin(u * om) / np.where(small, 1, so))
    out = w0 * v0 + w1 * v1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def _carry(s: LinkSnap, idx, times, weight, fc):
    """Paths idx of snapshot s carried by their Doppler to `times`, scaled by weight [T]: delays shift by
    -f_D (t - t_s) / f_c, so the carrier phase advances at the traced Doppler."""
    T = len(times)
    tau = s.tau[idx][None] - s.fd[idx][None] * (np.asarray(times)[:, None] - s.t) / fc
    a = s.a[idx][None] * np.asarray(weight, float)[:, None, None, None]
    return a, tau, np.broadcast_to(s.k_t[idx][None], (T, len(idx), 3)), np.broadcast_to(s.k_r[idx][None], (T, len(idx), 3))


def interpolate(s0: LinkSnap, s1: LinkSnap, times, method: str = "hermite", fc: float = 3.5e9, pairs=None):
    """Instantaneous paths at `times` (s, within [t0, t1]): dict a [T, P, R, Tp], tau [T, P], k_t, k_r [T, P, 3]."""
    times = np.asarray(times, float)
    u = (times - s0.t) / (s1.t - s0.t)
    parts = []
    if method == "crossfade":
        parts.append(_carry(s0, np.arange(s0.n), times, 1 - u, fc))
        parts.append(_carry(s1, np.arange(s1.n), times, u, fc))
    else:
        i0, i1 = pairs if pairs is not None else match(s0, s1, fc=fc)
        if len(i0):
            if method == "hermite":
                tau = hermite(s0.t, s1.t, s0.tau[i0], s1.tau[i1], -s0.fd[i0] / fc, -s1.fd[i1] / fc, times)
            elif method == "linear":
                tau = (1 - u)[:, None] * s0.tau[i0] + u[:, None] * s1.tau[i1]
            else:
                raise ValueError(method)
            parts.append((coeff(s0.a[i0], s1.a[i1], u), tau, slerp(s0.k_t[i0], s1.k_t[i1], u),
                          slerp(s0.k_r[i0], s1.k_r[i1], u)))
        fade_out = np.cos(np.pi / 2 * u) ** 2; fade_in = np.sin(np.pi / 2 * u) ** 2
        parts.append(_carry(s0, np.setdiff1d(np.arange(s0.n), i0), times, fade_out, fc))
        parts.append(_carry(s1, np.setdiff1d(np.arange(s1.n), i1), times, fade_in, fc))
    a = np.concatenate([p[0] for p in parts], 1); tau = np.concatenate([p[1] for p in parts], 1)
    kt = np.concatenate([p[2] for p in parts], 1); kr = np.concatenate([p[3] for p in parts], 1)
    return {"a": a, "tau": tau, "k_t": kt, "k_r": kr}


def scalar_cfr(a, tau, freqs, fc: float = 3.5e9, tau_ref: float = 0.0, port=(0, 0)):
    """Single-port channel [T, F] of instantaneous paths (a [T, P, R, Tp], tau [T, P]): sum_p a e^{-j2pi(fc+f)(tau-ref)}."""
    ph = np.exp(-2j * np.pi * (fc + np.asarray(freqs, float))[None, None, :] * (tau - tau_ref)[..., None])
    return (a[:, :, port[0], port[1]][..., None] * ph).sum(1)


def instant_raw(paths: dict, like: RawPaths, ue_orientations=None) -> RawPaths:
    """A RawPaths whose rows are the time instants of `paths`, with the traced ports and frequency of `like`, for
    rtlib.synth.synthesize(..., times=[0]). Doppler is zero: the time evolution is in the delays."""
    a = np.transpose(paths["a"], (0, 2, 3, 1)).astype(np.complex64)
    T, P = paths["tau"].shape
    d = like.types.shape[-1]
    meta = {k: like.meta[k] for k in ("frequency_hz", "tx", "rx_ports") if k in like.meta}
    if ue_orientations is not None:
        meta["rx_orientations"] = np.asarray(ue_orientations, float).reshape(T, 3).tolist()
    return RawPaths(a, paths["tau"].astype(np.float32), paths["k_t"].astype(np.float32),
                    paths["k_r"].astype(np.float32), np.zeros((T, P), np.float32), np.zeros((T, P, d), np.uint8),
                    np.ones((T, P), bool), meta)
