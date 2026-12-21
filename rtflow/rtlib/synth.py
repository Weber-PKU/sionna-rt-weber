"""Offline synthesis of channel frequency responses from RawPaths.

For a path traced with ports t at the transmitter and r at the receiver, Sionna computes
    a[r, t] = u_r^H  T  e_t * lambda / sqrt(4 pi)
where e_t and u_r are the world-frame Jones vectors of the port patterns (antenna_pattern_to_world_implicit)
and T is the path's transfer matrix. When T does not depend on the incident field (line of sight, specular
reflection, refraction, diffraction), a real element with Jones vectors e = sum_t c_t e_t and u = sum_r d_r u_r
gives exactly
    a_real = sum_{r,t} conj(d_r) c_t a[r, t].
The diffuse model scales T by |R_spec e| / |e| (LESSONS.md entry 16), so a diffuse pass must be traced with
the real transmit polarization and orientation; a scalar element gain still factors out. synthesize() checks
that the real element's Jones vectors are spanned by the traced ports and refuses otherwise.

The array is added with Sionna's synthetic-array phases exp(+j 2 pi / lambda (R r_m . k_t)), and the
response is
    H[n, t, f, m] = sum_p a_real[n, p] e^{j phi_m(p)} e^{-j 2 pi (f_c + f_f)(tau_p - tau_ref_n)} e^{j 2 pi f_D,p t}
which equals Paths.cfr(..., normalize_delays=False) when tau_ref = 0, and stays phase-continuous across
successive traces of a moving receiver when tau_ref is kept fixed per link and episode.
"""
from __future__ import annotations

import numpy as np

from .devices import ArraySpec, wavelength
from .rawpaths import RawPaths


def world_jones(pattern_fn, orientations, k, direction: str) -> np.ndarray:
    """Complex world-frame Jones vectors [N, 2] of one antenna pattern seen along directions k [N, 3].

    orientations: (3,) or [N, 3] Sionna (yaw, pitch, roll) of the antenna; direction: "out" at a transmitter,
    "in" at a receiver (Sionna evaluates receive patterns at k_r, the direction towards the incoming wave).
    """
    import mitsuba as mi
    from sionna.rt.antenna_pattern import antenna_pattern_to_world_implicit
    from sionna.rt.utils import rotation_matrix

    k = np.asarray(k, np.float32).reshape(-1, 3)
    o = np.broadcast_to(np.asarray(orientations, np.float32), k.shape)
    R = rotation_matrix(mi.Point3f(o[:, 0].copy(), o[:, 1].copy(), o[:, 2].copy()))
    kw = mi.Vector3f(k[:, 0].copy(), k[:, 1].copy(), k[:, 2].copy())
    v = antenna_pattern_to_world_implicit(pattern_fn, R, kw, direction)
    c = [np.array(v[i], dtype=np.float64) for i in range(4)]      # Re S, Re P, Im S, Im P
    return np.stack([c[0] + 1j * c[2], c[1] + 1j * c[3]], -1)


def port_weights(traced: ArraySpec, traced_orientation, real: ArraySpec, real_orientations, k,
                 direction: str, tol: float = 1e-4) -> np.ndarray:
    """Weights w [N, S_real, T_traced] with  e_real_s = sum_t w[s, t] e_traced_t  for every direction.

    Raises ValueError if a real Jones vector is not spanned by the traced ports (relative residual > tol),
    e.g. a slanted real element on a diffuse pass traced with a single vertical port.
    """
    tp = traced.element().to_sionna().antenna_pattern.patterns
    rp = real.element().to_sionna().antenna_pattern.patterns
    E = np.stack([world_jones(f, traced_orientation, k, direction) for f in tp], -1)        # [N, 2, T]
    W = []
    for f in rp:
        e = world_jones(f, real_orientations, k, direction)                                    # [N, 2]
        w, *_ = _lstsq_batched(E, e)
        res = np.linalg.norm(np.einsum("nij,nj->ni", E, w) - e, axis=-1)
        scale = np.maximum(np.linalg.norm(e, axis=-1), 1e-30)
        bad = res / scale > tol
        if bad.any():
            raise ValueError(f"{bad.sum()} of {len(bad)} real Jones vectors are not spanned by the traced "
                             f"ports {traced.polarization} (max rel. residual {np.max(res / scale):.2e})")
        W.append(w)
    return np.stack(W, 1)                                                                      # [N, S, T]


def _lstsq_batched(E, e):
    """Least squares E w = e for E [N, 2, T], e [N, 2]."""
    EH = np.conj(np.swapaxes(E, 1, 2))
    G = EH @ E
    w = np.linalg.solve(G, (EH @ e[..., None]))[..., 0]
    return w, None


def element_positions(array: ArraySpec, orientation, frequency_hz: float) -> np.ndarray:
    """Element positions [M, 3] relative to the array centre, rotated as Sionna does (AntennaArray.rotate)."""
    import mitsuba as mi
    arr = array.to_sionna()
    o = [float(v) for v in orientation]
    p = arr.rotate(wavelength(frequency_hz), mi.Point3f(*o))
    return np.stack([np.array(p.x), np.array(p.y), np.array(p.z)], -1).astype(np.float64)


def synthesize(raw: RawPaths, bs_array: ArraySpec, bs_orientation, ue_element: ArraySpec,
               freqs_bb, times=(0.0,), ue_orientations=None, tau_ref=None, velocities=None,
               device: str = "cuda") -> "torch.Tensor":
    """Channel frequency responses H [n, T, F, M] (complex64, torch) for every receiver of raw.

    bs_array      the real base-station array (e.g. PANEL_4x8_V); its element pattern and polarization are
                  applied per path, its geometry through synthetic-array phases
    bs_orientation  orientation of the real array (yaw, pitch, roll) [rad]
    ue_element    the real UE antenna (single element; its slants give the receive ports)
    freqs_bb      baseband frequencies [Hz] relative to the carrier (e.g. RBG centres)
    times         time instants [s] for the Doppler evolution
    ue_orientations [n, 3]; defaults to those stored in raw.meta['rx_orientations']
    tau_ref       [n] reference delay per link (default 0: equals Paths.cfr with normalize_delays=False)
    velocities    [n, 3] UE velocities replacing the traced ones in the Doppler (the moving objects' terms stay);
                  default: the traced Doppler
    Output port order: receive slant major, then base-station port as in Sionna (slant, element).
    """
    import torch

    fc = float(raw.meta["frequency_hz"])
    lam = wavelength(fc)
    n, R, T, P = raw.a.shape
    valid = raw.valid
    traced_tx = ArraySpec.from_dict(raw.meta["tx"]["ports"])
    traced_tx_ort = raw.meta["tx"]["orientation"]
    traced_rx = ArraySpec.from_dict(raw.meta["rx_ports"])
    if ue_orientations is None:
        ue_orientations = np.asarray(raw.meta.get("rx_orientations", np.zeros((n, 3))), float)
    ue_orientations = np.asarray(ue_orientations, float).reshape(n, 3)

    # Per-path port weights (only valid paths are evaluated)
    idx = np.nonzero(valid)
    kt = raw.k_t[idx]
    kr = raw.k_r[idx]
    Wt = port_weights(traced_tx, traced_tx_ort, bs_array.element(), bs_orientation, kt, "out")   # [V, S_tx, T]
    Wr = port_weights(traced_rx, np.zeros(3), ue_element, ue_orientations[idx[0]], kr, "in")      # [V, S_rx, R]
    a = raw.a[idx[0], :, :, idx[1]]                                                                # [V, R, T]
    a_real = np.einsum("vqr,vst,vrt->vqs", np.conj(Wr), Wt, a)                                     # [V, S_rx, S_tx]

    # Array phases of the base station (Sionna's synthetic-array convention)
    pos = element_positions(bs_array, bs_orientation, fc)                                          # [M_e, 3]
    phase = 2 * np.pi / lam * (kt.astype(np.float64) @ pos.T)                                      # [V, M_e]

    # Doppler: the traced shifts hold the receiver's term and the terms of every moving object a path touches.
    # New UE velocities replace only the receiver's term, v . k_r / lambda (k_r points towards the incoming wave).
    fd = raw.doppler[idx].astype(np.float64)
    if velocities is not None:
        v_new = np.asarray(velocities, float).reshape(n, 3)
        v_old = np.asarray(raw.meta.get("rx_velocities", np.zeros((n, 3))), float).reshape(n, 3)
        fd = fd + np.einsum("vi,vi->v", (v_new - v_old)[idx[0]], kr.astype(np.float64)) / lam
    tref = np.zeros(n) if tau_ref is None else np.asarray(tau_ref, float).reshape(n)
    dtau = raw.tau[idx].astype(np.float64) - tref[idx[0]]

    # Per-path quantities scattered back to the padded [n, P] layout (invalid paths keep a zero coefficient)
    Q, S = a_real.shape[1], a_real.shape[2]
    Me = pos.shape[0]
    times = np.asarray(times, float)
    freqs_bb = np.asarray(freqs_bb, float)
    G = np.zeros((n, P, Q, S, Me), np.complex128)
    G[idx] = (a_real * np.exp(-2j * np.pi * fc * dtau)[:, None, None])[:, :, :, None] * np.exp(1j * phase)[:, None, None, :]
    G = G.reshape(n, P, Q * S * Me)                     # port order: receive slant, transmit slant, element
    DT = np.zeros((n, P)); DT[idx] = dtau
    FD = np.zeros((n, P)); FD[idx] = fd

    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    out = torch.empty(n, len(times), len(freqs_bb), Q * S * Me, dtype=torch.complex64, device=dev)
    T_, F_, K_ = len(times), len(freqs_bb), Q * S * Me
    per_rx = P * T_ * F_ + T_ * F_ * K_ + P * K_         # elements held per receiver
    nb = max(1, int(5e7 // max(per_rx, 1)))            # receivers per chunk (bounded memory)
    t_ = torch.as_tensor(times, device=dev)
    f_ = torch.as_tensor(freqs_bb, device=dev)
    for lo in range(0, n, nb):
        hi = min(n, lo + nb)
        b = hi - lo
        g = torch.as_tensor(G[lo:hi], device=dev)                                                  # [b, P, K]
        tm = torch.exp(2j * np.pi * torch.as_tensor(FD[lo:hi], device=dev)[..., None] * t_)       # [b, P, T]
        fr = torch.exp(-2j * np.pi * torch.as_tensor(DT[lo:hi], device=dev)[..., None] * f_)      # [b, P, F]
        tf = (tm[..., :, None] * fr[..., None, :]).reshape(b, P, T_ * F_)                        # [b, P, T*F]
        out[lo:hi] = torch.bmm(tf.transpose(1, 2), g).reshape(b, T_, F_, K_).to(torch.complex64)
    return out
