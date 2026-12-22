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
    fc = float(raw.meta["frequency_hz"])
    n = raw.a.shape[0]
    if ue_orientations is None:
        ue_orientations = np.asarray(raw.meta.get("rx_orientations", np.zeros((n, 3))), float)
    idx = np.nonzero(raw.valid)
    # Doppler: the traced shifts hold the receiver's term and the terms of every moving object a path touches.
    # New UE velocities replace only the receiver's term, v . k_r / lambda (k_r points towards the incoming wave).
    fd = raw.doppler[idx].astype(np.float64)
    if velocities is not None:
        v_new = np.asarray(velocities, float).reshape(n, 3)
        v_old = np.asarray(raw.meta.get("rx_velocities", np.zeros((n, 3))), float).reshape(n, 3)
        fd = fd + np.einsum("vi,vi->v", (v_new - v_old)[idx[0]], raw.k_r[idx].astype(np.float64)) / wavelength(fc)
    return synthesize_rows(idx[0], raw.a[idx[0], :, :, idx[1]], raw.tau[idx], fd, raw.k_t[idx], raw.k_r[idx], n, frequency_hz=fc,
                           traced_tx=ArraySpec.from_dict(raw.meta["tx"]["ports"]), traced_tx_orientation=raw.meta["tx"]["orientation"],
                           traced_rx=ArraySpec.from_dict(raw.meta["rx_ports"]), bs_array=bs_array, bs_orientation=bs_orientation,
                           ue_element=ue_element, ue_orientations=ue_orientations, freqs_bb=freqs_bb, times=times, tau_ref=tau_ref,
                           device=device)


def synthesize_rows(link, a, tau, fd, k_t, k_r, n: int, *, frequency_hz: float, traced_tx: ArraySpec, traced_tx_orientation,
                    traced_rx: ArraySpec, bs_array: ArraySpec, bs_orientation, ue_element: ArraySpec, ue_orientations,
                    freqs_bb, times=(0.0,), tau_ref=None, device: str = "cuda") -> "torch.Tensor":
    """synthesize() for paths given one per row: link [V] (0 to n - 1, in ascending order), a [V, R, T], tau, fd [V],
    k_t, k_r [V, 3]. Everything after the first copy runs on `device`."""
    import torch
    dev = torch.device(device if (device == "cpu" or torch.cuda.is_available()) else "cpu")
    f8 = lambda x: torch.as_tensor(np.ascontiguousarray(x), device=dev).to(torch.float64)
    lam = wavelength(frequency_hz)
    link = np.asarray(link, np.int64)
    if len(link) and (np.diff(link) < 0).any():
        raise ValueError("rows must be sorted by link")
    times, freqs_bb = np.asarray(times, float), np.asarray(freqs_bb, float)
    pos = f8(element_positions(bs_array, bs_orientation, frequency_hz))                            # [M_e, 3]
    K = ue_element.num_slants * bs_array.num_slants * len(pos)
    out = torch.zeros(n, len(times), len(freqs_bb), K, dtype=torch.complex64, device=dev)
    if not len(link):
        return out
    li = torch.as_tensor(link, device=dev)
    kt, kr = f8(k_t), f8(k_r)
    ort = f8(np.asarray(ue_orientations, float).reshape(n, 3))
    Wt = _weights(torch, traced_tx, f8(np.asarray(traced_tx_orientation, float)), bs_array.element(),
                  f8(np.asarray(bs_orientation, float)), kt, "out")                                # [V, S_tx, T]
    Wr = _weights(torch, traced_rx, f8(np.zeros(3)), ue_element.element(), ort[li], kr, "in")          # [V, S_rx, R]
    c16 = torch.complex128
    ar = torch.einsum("vqr,vst,vrt->vqs", Wr.conj().to(c16), Wt.to(c16),
                      torch.as_tensor(np.ascontiguousarray(a), device=dev).to(c16))                 # [V, S_rx, S_tx]
    tref = f8(np.zeros(n) if tau_ref is None else np.asarray(tau_ref, float).reshape(n))
    dt = f8(tau) - tref[li]
    turn = lambda cycles: torch.polar(torch.ones_like(cycles), 2 * np.pi * cycles)
    ar = ar * turn(-frequency_hz * dt)[:, None, None]
    # Array phases of the base station (Sionna's synthetic-array convention); port order: receive slant, transmit slant, element
    G = (ar[..., None] * turn(kt @ pos.T / lam)[:, None, None, :]).reshape(len(link), K)
    tf = (turn(f8(fd)[:, None] * f8(times))[..., :, None] * turn(-dt[:, None] * f8(freqs_bb))[..., None, :]).flatten(1)      # [V, T*F]
    ends = np.searchsorted(link, np.arange(n + 1))
    for i in np.nonzero(np.diff(ends))[0]:
        s = slice(int(ends[i]), int(ends[i + 1]))
        out[i] = (tf[s].T @ G[s]).reshape(len(times), len(freqs_bb), K).to(torch.complex64)
    return out


SLANTS = {"V": (0.0,), "H": (np.pi / 2,), "VH": (0.0, np.pi / 2), "cross": (-np.pi / 4, np.pi / 4)}      # as Sionna registers them


def _amplitude(torch, pattern: str, theta, phi):
    """Field amplitude of Sionna's vertically polarized patterns (sionna.rt.antenna_pattern)."""
    if pattern == "iso":
        return torch.ones_like(theta)
    if pattern == "dipole":
        return (np.sqrt(1.5) * torch.sin(theta)).abs()
    if pattern == "hw_dipole":
        st = torch.sin(theta)
        return (np.sqrt(1.643) * torch.cos(np.pi / 2 * torch.cos(theta)) * torch.where(st.abs() < 1e-5, torch.ones_like(st), 1 / st)).abs()
    if pattern == "tr38901":                                                   # TR 38.901 Table 7.3-1
        w = np.radians(65.0)
        av = -torch.clamp(12 * ((theta - np.pi / 2) / w) ** 2, max=30.0)
        ah = -torch.clamp(12 * (phi / w) ** 2, max=30.0)
        return 10 ** ((-torch.clamp(-(av + ah), max=30.0) + 8.0) / 20)
    return None


def _rotation(torch, o):
    """TR 38.901 (7.1-4) for orientations [..., 3] (yaw, pitch, roll)."""
    (sa, ca), (sb, cb), (sc, cc) = ((torch.sin(o[..., i]), torch.cos(o[..., i])) for i in range(3))
    return torch.stack([torch.stack([ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc], -1),
                        torch.stack([sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc], -1),
                        torch.stack([-sb, cb * sc, cb * cc], -1)], -2)


def _fields(torch, spec: ArraySpec, orientation, k):
    """Field vectors [V, 3, S] in the world frame of every slant of an antenna element seen along k [V, 3]."""
    R = _rotation(torch, orientation)
    if R.ndim == 2:
        R = R.expand(len(k), 3, 3)
    q = torch.einsum("vji,vj->vi", R, k)                                         # k in the antenna's frame
    rho = torch.hypot(q[:, 0], q[:, 1])
    theta = torch.atan2(rho, q[:, 2])
    phi = torch.where(rho < 1e-7, torch.zeros_like(rho), torch.atan2(q[:, 1], q[:, 0]))
    amp = _amplitude(torch, spec.pattern, theta, phi)
    if amp is None:
        return None
    ct, st, cp, sp = torch.cos(theta), torch.sin(theta), torch.cos(phi), torch.sin(phi)
    th, ph = torch.stack([ct * cp, ct * sp, -st], -1), torch.stack([-sp, cp, torch.zeros_like(sp)], -1)
    e = torch.stack([(np.cos(z) * th + np.sin(z) * ph) * amp[:, None] for z in SLANTS[spec.polarization]], -1)
    return R @ e


def _weights(torch, traced: ArraySpec, traced_orientation, real: ArraySpec, real_orientation, k, direction: str, tol: float = 1e-4):
    """port_weights() on the device: the weights are the same in every basis, so the fields are compared as vectors in
    space. A pattern this module does not know goes through Sionna."""
    E = _fields(torch, traced, traced_orientation, k)                             # [V, 3, T]
    e = _fields(torch, real, real_orientation, k)                                 # [V, 3, S]
    if E is None or e is None:
        cpu = lambda x: x.cpu().numpy()
        return torch.as_tensor(port_weights(traced, cpu(traced_orientation), real, cpu(real_orientation), cpu(k), direction), device=k.device)
    W = torch.linalg.solve(E.transpose(1, 2) @ E, E.transpose(1, 2) @ e)           # [V, T, S]
    res = torch.linalg.norm(E @ W - e, dim=1) / torch.linalg.norm(e, dim=1).clamp(min=1e-30)
    if bool((res > tol).any()):
        raise ValueError(f"{int((res > tol).sum())} of {res.numel()} real Jones vectors are not spanned by the traced "
                         f"ports {traced.polarization} (max rel. residual {float(res.max()):.2e})")
    return W.transpose(1, 2)
