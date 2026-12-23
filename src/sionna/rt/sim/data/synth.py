"""The channel of a link from its paths, for the antennas, the frequencies and the times one asks for.

A path was traced between isotropic ports, t at the station and r at the user. Sionna gives it the coefficient
    a[r, t] = u_r^H  T  e_t * lambda / sqrt(4 pi)
with the field vectors e_t and u_r of the ports and the path's transfer matrix T. Where T does not depend on the incident
field (line of sight, specular reflection, transmission, diffraction), a real antenna whose field is e = sum_t c_t e_t at the
station and u = sum_r d_r u_r at the user has exactly
    a_real = sum_{r,t} conj(d_r) c_t a[r, t].
Diffuse scattering does depend on it (LESSONS 16), so a diffuse pass is traced with the station's real polarisation and
orientation; the gain of the antenna element still factors out. An antenna that the traced ports cannot make up is refused.

The array enters by the phase of each element, exp(+j 2 pi / lambda (R r_m . k_t)), as in Sionna's synthetic arrays, and
    H[n, t, f, m] = sum_p a_real[n, p] e^{j phi_m(p)} e^{-j 2 pi (f_c + f)(tau_p - tau_ref_n)} e^{j 2 pi f_D,p t}.
With tau_ref = 0 this is Paths.cfr(..., normalize_delays=False). A tau_ref kept fixed per link leaves the phase continuous
from one time to the next.

    synthesize_rows()  the formula, for paths given one per row
    synthesize()       the same for a RawPaths
    port_weights(), element_positions()    its two antenna terms
Everything runs on NumPy (device "numpy") or on torch ("cpu", "cuda"); the two agree to rounding.
"""
from __future__ import annotations

import numpy as np

from .devices import ArraySpec, wavelength
from .rawpaths import RawPaths

SPAN_TOLERANCE = 1e-4                 # what the traced ports may leave of a real antenna's field, relative
SLANTS = {"V": (0.0,), "H": (np.pi / 2,), "VH": (0.0, np.pi / 2), "cross": (-np.pi / 4, np.pi / 4)}      # as in Sionna


# ------------------------------------------------------------------------------------------------ NumPy or torch
class _Arrays:
    """The array library the formula runs on. `xp` offers the functions NumPy and torch share."""

    def __init__(self, device: str):
        self.torch = None
        if device == "numpy":
            self.xp = np
        else:
            import torch
            self.xp = self.torch = torch
            self.device = torch.device(device if device == "cpu" or torch.cuda.is_available() else "cpu")

    def put(self, x, dtype: str):
        x = np.ascontiguousarray(x)
        if self.torch is None:
            return x.astype(dtype)
        return self.torch.as_tensor(x, device=self.device).to(getattr(self.torch, dtype))

    def real(self, x):
        return self.put(x, "float64")

    def zeros(self, shape):
        if self.torch is None:
            return np.zeros(shape, np.complex64)
        return self.torch.zeros(shape, dtype=self.torch.complex64, device=self.device)

    def complex(self, x, dtype: str = "complex128"):
        return x.astype(dtype) if self.torch is None else x.to(getattr(self.torch, dtype))

    def turn(self, cycles):
        """exp(j 2 pi cycles)."""
        x = 2 * np.pi * cycles
        return self.xp.cos(x) + 1j * self.xp.sin(x)


# ------------------------------------------------------------------------------------------------ antennas
def _amplitude(xp, pattern: str, theta, phi):
    """Field amplitude of Sionna's vertically polarised patterns (sionna.rt.antenna_pattern), None for one not known here."""
    if pattern == "iso":
        return xp.ones_like(theta)
    if pattern == "dipole":
        return np.sqrt(1.5) * abs(xp.sin(theta))
    if pattern == "hw_dipole":
        st = xp.sin(theta)
        inverse = xp.where(abs(st) < 1e-5, xp.ones_like(st), 1 / xp.where(abs(st) < 1e-5, xp.ones_like(st), st))
        return np.sqrt(1.643) * abs(xp.cos(np.pi / 2 * xp.cos(theta)) * inverse)
    if pattern == "tr38901":                                                   # TR 38.901 Table 7.3-1
        w = np.radians(65.0)
        down = xp.clip(12 * ((theta - np.pi / 2) / w) ** 2, None, 30.0) + xp.clip(12 * (phi / w) ** 2, None, 30.0)
        return 10 ** ((8.0 - xp.clip(down, None, 30.0)) / 20)
    return None


def _rotation(xp, o):
    """TR 38.901 (7.1-4) for orientations [..., 3] (yaw, pitch, roll)."""
    (sa, ca), (sb, cb), (sc, cc) = ((xp.sin(o[..., i]), xp.cos(o[..., i])) for i in range(3))
    return xp.stack([xp.stack([ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc], -1),
                     xp.stack([sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc], -1),
                     xp.stack([-sb, cb * sc, cb * cc], -1)], -2)


def _fields(xp, antenna: ArraySpec, orientation, k):
    """Field vectors [V, 3, slant] in the world frame of an antenna element seen along the directions k [V, 3]."""
    R = _rotation(xp, orientation)
    if R.ndim == 2:
        R = R[None].repeat(len(k), 0) if xp is np else R.expand(len(k), 3, 3)
    q = xp.einsum("vji,vj->vi", R, k)                                           # k in the antenna's own frame
    rho = xp.hypot(q[:, 0], q[:, 1])
    theta = xp.arctan2(rho, q[:, 2])
    phi = xp.where(rho < 1e-7, xp.zeros_like(rho), xp.arctan2(q[:, 1], q[:, 0]))
    amplitude = _amplitude(xp, antenna.pattern, theta, phi)
    if amplitude is None:
        return None
    ct, st, cp, sp = xp.cos(theta), xp.sin(theta), xp.cos(phi), xp.sin(phi)
    e_theta, e_phi = xp.stack([ct * cp, ct * sp, -st], -1), xp.stack([-sp, cp, xp.zeros_like(sp)], -1)
    return R @ xp.stack([(np.cos(z) * e_theta + np.sin(z) * e_phi) * amplitude[:, None] for z in SLANTS[antenna.polarization]], -1)


def _weights(A: _Arrays, traced: ArraySpec, traced_orientation, real: ArraySpec, real_orientation, k, direction: str):
    """Weights [V, slant of the real antenna, traced port] that make the real antenna's field out of the traced ports'. They
    are the same in every basis, so the fields are compared as vectors in space."""
    xp = A.xp
    E, e = _fields(xp, traced, traced_orientation, k), _fields(xp, real, real_orientation, k)
    if E is None or e is None:                                                  # a pattern registered by the user
        host = lambda x: x if A.torch is None else x.cpu().numpy()
        W = _weights_by_sionna(traced, host(traced_orientation), real, host(real_orientation), host(k), direction)
        return A.put(W, "complex128")
    T = xp.swapaxes(E, 1, 2)
    W = xp.linalg.solve(T @ E, T @ e)                                           # [V, port, slant]
    size = lambda x: xp.sqrt((x ** 2).sum(1))
    _refuse_unspanned(size(E @ W - e) / xp.clip(size(e), 1e-30, None), traced)
    return xp.swapaxes(W, 1, 2)


def _refuse_unspanned(residual, traced: ArraySpec):
    bad = int((residual > SPAN_TOLERANCE).sum())
    if bad:
        raise ValueError(f"{bad} of {residual.size if isinstance(residual, np.ndarray) else residual.numel()} directions: the antenna's "
                         f"field is not spanned by the traced ports {traced.polarization} (residual up to {float(residual.max()):.2e})")


def _weights_by_sionna(traced: ArraySpec, traced_orientation, real: ArraySpec, real_orientation, k, direction: str) -> np.ndarray:
    """_weights() from the patterns registered in Sionna, which may be complex."""
    fields = lambda a, o: np.stack([world_jones(f, o, k, direction) for f in a.element().to_sionna().antenna_pattern.patterns], -1)
    E, e = fields(traced, traced_orientation), fields(real, real_orientation)   # [V, 2, port], [V, 2, slant]
    EH = np.conj(np.swapaxes(E, 1, 2))
    W = np.linalg.solve(EH @ E, EH @ e)
    _refuse_unspanned(np.linalg.norm(E @ W - e, axis=1) / np.maximum(np.linalg.norm(e, axis=1), 1e-30), traced)
    return np.swapaxes(W, 1, 2)


def world_jones(pattern, orientations, k, direction: str) -> np.ndarray:
    """Jones vectors [N, 2] in the world frame of one of Sionna's antenna patterns along the directions k [N, 3].
    orientations: (3,) or [N, 3]; direction: "out" at a station, "in" at a user (evaluated towards the incoming wave)."""
    import mitsuba as mi
    from sionna.rt.antenna_pattern import antenna_pattern_to_world_implicit
    from sionna.rt.utils import rotation_matrix

    k = np.asarray(k, np.float32).reshape(-1, 3)
    o = np.broadcast_to(np.asarray(orientations, np.float32), k.shape)
    R = rotation_matrix(mi.Point3f(o[:, 0].copy(), o[:, 1].copy(), o[:, 2].copy()))
    v = antenna_pattern_to_world_implicit(pattern, R, mi.Vector3f(k[:, 0].copy(), k[:, 1].copy(), k[:, 2].copy()), direction)
    re_s, re_p, im_s, im_p = (np.array(v[i], dtype=np.float64) for i in range(4))
    return np.stack([re_s + 1j * im_s, re_p + 1j * im_p], -1)


def port_weights(traced: ArraySpec, traced_orientation, real: ArraySpec, real_orientations, k, direction: str) -> np.ndarray:
    """Weights w [N, slant, port] with  e_real_slant = sum_port w e_traced_port  along each direction k [N, 3].

    ValueError if the traced ports cannot make up the real antenna, for example a slanted element on a diffuse pass that was
    traced with one vertical port."""
    A = _Arrays("numpy")
    k = np.asarray(k, float).reshape(-1, 3)
    return _weights(A, traced, np.asarray(traced_orientation, float), real, np.asarray(real_orientations, float), k, direction)


def element_positions(array: ArraySpec, orientation, frequency_hz: float) -> np.ndarray:
    """Positions [M, 3] in metres of the array's elements relative to its centre, turned to `orientation`. The elements stand
    in the y-z plane and are numbered column by column from the top left, as in Sionna's PlanarArray."""
    row, col = np.tile(np.arange(array.num_rows), array.num_cols), np.repeat(np.arange(array.num_cols), array.num_rows)
    flat = np.stack([np.zeros(len(row)), array.horizontal_spacing * (col - (array.num_cols - 1) / 2),
                     -array.vertical_spacing * (row - (array.num_rows - 1) / 2)], -1)
    return flat * wavelength(frequency_hz) @ _rotation(np, np.asarray(orientation, float)).T


# ------------------------------------------------------------------------------------------------ channels
def synthesize_rows(link, a, tau, fd, k_t, k_r, n: int, *, frequency_hz: float, traced_tx: ArraySpec, traced_tx_orientation,
                    traced_rx: ArraySpec, bs_array: ArraySpec, bs_orientation, ue_element: ArraySpec, ue_orientations,
                    freqs_bb, times=(0.0,), tau_ref=None, device: str = "cuda"):
    """Channels H [n, time, frequency, port] (complex64) of n links from paths given one per row.

    link              [V] link of each path, 0 to n - 1, in ascending order
    a, tau, fd        [V, R, T] coefficients of the traced ports, [V] delays in s, [V] Doppler shifts in Hz
    k_t, k_r          [V, 3] departure directions, and directions from the user towards the incoming wave
    traced_tx, traced_tx_orientation, traced_rx    the ports of the trace; the user's were upright
    bs_array, bs_orientation, ue_element, ue_orientations [n, 3]    the real antennas
    freqs_bb          frequencies in Hz relative to the carrier; times: s, for the Doppler shifts
    tau_ref           [n] reference delay of each link in s (0 by default)
    device            "numpy" returns an array, "cpu" or "cuda" a torch tensor
    Ports: user slant first, then the station's as in Sionna (slant, then element)."""
    A = _Arrays(device)
    link = np.asarray(link, np.int64)
    if len(link) and (np.diff(link) < 0).any():
        raise ValueError("rows must be sorted by link")
    times, freqs_bb = np.asarray(times, float), np.asarray(freqs_bb, float)
    positions = A.real(element_positions(bs_array, bs_orientation, frequency_hz))                   # [M, 3]
    ports = ue_element.num_slants * bs_array.num_ports
    out = A.zeros((n, len(times), len(freqs_bb), ports))
    if not len(link):
        return out
    row = A.put(link, "int64")
    k_t, k_r = A.real(k_t), A.real(k_r)
    W_t = _weights(A, traced_tx, A.real(traced_tx_orientation), bs_array.element(), A.real(bs_orientation), k_t, "out")
    W_r = _weights(A, traced_rx, A.real(np.zeros(3)), ue_element.element(),
                   A.real(np.asarray(ue_orientations, float).reshape(n, 3))[row], k_r, "in")
    real = A.xp.einsum("vqr,vst,vrt->vqs", A.complex(W_r).conj(), A.complex(W_t), A.put(a, "complex128"))    # [V, user slant, station slant]
    late = A.real(tau) - A.real(np.zeros(n) if tau_ref is None else np.asarray(tau_ref, float).reshape(n))[row]
    real = real * A.turn(-frequency_hz * late)[:, None, None]
    element = A.turn(k_t @ positions.T / wavelength(frequency_hz))                                  # [V, M]
    gain = (real[..., None] * element[:, None, None, :]).reshape(len(link), ports)
    when = A.turn(A.real(fd)[:, None] * A.real(times))
    turn = (when[..., :, None] * A.turn(-late[:, None] * A.real(freqs_bb))[..., None, :]).reshape(len(link), -1)      # [V, time * frequency]
    ends = np.searchsorted(link, np.arange(n + 1))
    for i in np.nonzero(np.diff(ends))[0]:
        s = slice(int(ends[i]), int(ends[i + 1]))
        out[i] = A.complex((turn[s].T @ gain[s]).reshape(len(times), len(freqs_bb), ports), "complex64")
    return out


def synthesize(raw: RawPaths, bs_array: ArraySpec, bs_orientation, ue_element: ArraySpec, freqs_bb, times=(0.0,),
               ue_orientations=None, tau_ref=None, velocities=None, device: str = "cuda"):
    """synthesize_rows() for every user of a RawPaths: H [n, time, frequency, port].

    ue_orientations   [n, 3]; by default those stored in raw.meta["rx_orientations"]
    velocities        [n, 3] m/s, instead of those the paths were traced with. Only the user's own share of the Doppler shift
                      is replaced, v . k_r / lambda; that of moving bodies stays"""
    fc, n = float(raw.meta["frequency_hz"]), raw.num_rx
    stored = lambda key: np.asarray(raw.meta.get(key, np.zeros((n, 3))), float).reshape(n, 3)
    at = np.nonzero(raw.valid)
    fd = raw.doppler[at].astype(np.float64)
    if velocities is not None:
        change = np.asarray(velocities, float).reshape(n, 3) - stored("rx_velocities")
        fd = fd + (change[at[0]] * raw.k_r[at].astype(np.float64)).sum(-1) / wavelength(fc)
    return synthesize_rows(at[0], raw.a[at[0], :, :, at[1]], raw.tau[at], fd, raw.k_t[at], raw.k_r[at], n, frequency_hz=fc,
                           traced_tx=ArraySpec.from_dict(raw.meta["tx"]["ports"]), traced_tx_orientation=raw.meta["tx"]["orientation"],
                           traced_rx=ArraySpec.from_dict(raw.meta["rx_ports"]), bs_array=bs_array, bs_orientation=bs_orientation,
                           ue_element=ue_element, ue_orientations=stored("rx_orientations") if ue_orientations is None else ue_orientations,
                           freqs_bb=freqs_bb, times=times, tau_ref=tau_ref, device=device)
