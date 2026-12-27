"""The channel of a link from its paths, for the antennas, the frequencies and the times one asks for.

A path was traced between isotropic ports, t at the station and r at the user. Sionna gives it the coefficient
    a[r, t] = u_r^H  T  e_t * lambda / sqrt(4 pi)
with the field vectors e_t and u_r of the ports and the path's transfer matrix T. Where T does not depend on the incident
field (line of sight, specular reflection, transmission, diffraction), a real antenna whose field is e = sum_t c_t e_t at the
station and u = sum_r d_r u_r at the user has exactly
    a_real = sum_{r,t} d_r c_t a[r, t].
Diffuse scattering does depend on it (LESSONS 16), so a diffuse pass is traced with the station's real polarisation and
orientation; the gain of the antenna element still factors out. An antenna that the traced ports cannot make up is refused.

Every element of an antenna enters by its phase, exp(+j 2 pi / lambda (R r_m . k)) with k = k_t at the station and k_r at the
user, as in Sionna's synthetic arrays: one direction holds for the whole antenna (antenna.far_field_m() tells from where on). With
w[port, t] = sum over the elements of a port of weight, phase and c_t, or d_r,
    H[n, t, f, q, m] = sum_p w_r[q, r] w_t[m, t] a[p, r, t] e^{-j 2 pi (f_c + f)(tau_p - tau_ref_n)} e^{j 2 pi f_D,p t}.
The feeds and weights of the user are not conjugated: what an antenna receives best is the wave it would send, run backwards. That
couples two right-handed circular ones. A complex pattern registered in Sionna is conjugated at the user, as Sionna does.
With tau_ref = 0 this is Paths.cfr(..., normalize_delays=False). A tau_ref kept fixed per link leaves the phase continuous
from one time to the next.

    synthesize_rows()  the formula, for paths given one per row
    synthesize()       the same for a RawPaths
    port_response()    its antenna term: what every port sends or receives, in terms of the traced ports
    port_weights(), element_positions()    the same for one element, and where the elements are
Everything runs on NumPy (device "numpy") or on torch ("cpu", "cuda"); the two agree to rounding.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .antenna import CIRCULAR, FEEDS, SLANTS, Antenna, amplitude, angles, array_places, check_pattern, rotation
from .devices import ArraySpec, wavelength
from .rawpaths import RawPaths

POLE = 100 * float(np.finfo(np.float32).eps)      # a direction this close to the z axis has the azimuth 0, as in Sionna (EPSILON_FLOAT)
SPAN_TOLERANCE = 1e-4                 # what the traced ports may leave of a real antenna's field, relative


# ------------------------------------------------------------------------------------------------ NumPy or torch
SMALL = 4096                          # numbers in an array that is kept on the card


@lru_cache(maxsize=512)
def _constant(content: bytes, shape: tuple, stored: str, dtype: str, device):
    """A small array on the card, kept there: places, weights and feeds come again with every call, and on a card that is busy with other
    work each copy waits for milliseconds. Nobody writes into what put() returns."""
    import torch
    return torch.as_tensor(np.frombuffer(bytearray(content), stored).reshape(shape), device=device).to(getattr(torch, dtype))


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
        if x.size <= SMALL and self.device.type != "cpu":
            return _constant(x.tobytes(), x.shape, x.dtype.str, dtype, self.device)
        return self.torch.as_tensor(x, device=self.device).to(getattr(self.torch, dtype))

    def real(self, x):
        return self.put(x, "float64")

    def zeros(self, shape, dtype: str = "complex64"):
        if self.torch is None:
            return np.zeros(shape, dtype)
        return self.torch.zeros(shape, dtype=getattr(self.torch, dtype), device=self.device)

    def complex(self, x, dtype: str = "complex128"):
        return x.astype(dtype) if self.torch is None else x.to(getattr(self.torch, dtype))

    def turn(self, cycles):
        """exp(j 2 pi cycles)."""
        x = 2 * np.pi * cycles
        return self.xp.cos(x) + 1j * self.xp.sin(x)


NUMPY = _Arrays("numpy")


# ------------------------------------------------------------------------------------------------ antennas
def _modes(xp, pattern: str, slants, R, k):
    """Field vectors [V, 3, slant] of an element turned by R ([3, 3] or [V, 3, 3]) towards k [V, 3], in the frame in which R and k
    are given. None for a pattern that only Sionna may know."""
    q = k @ R if R.ndim == 2 else xp.einsum("vji,vj->vi", R, k)                 # k in the element's own frame
    rho = xp.hypot(q[:, 0], q[:, 1])
    theta = xp.arctan2(rho, q[:, 2])
    phi = xp.where(rho < POLE, xp.zeros_like(rho), xp.arctan2(q[:, 1], q[:, 0]))
    ct, st, cp, sp = xp.cos(theta), xp.sin(theta), xp.cos(phi), xp.sin(phi)
    e_theta, e_phi = xp.stack([ct * cp, ct * sp, -st], -1), xp.stack([-sp, cp, xp.zeros_like(sp)], -1)
    fields = []
    for slant in slants:
        size = amplitude(xp, pattern, theta, phi, slant)
        if size is None:
            return None
        fields.append((np.cos(slant) * e_theta + np.sin(slant) * e_phi) * size[:, None])
    return R @ xp.stack(fields, -1)


def _feeds(A: _Arrays, polarization: str):
    return A.put(np.array(FEEDS[polarization]), "complex128")                   # [feed, slant]


def _weights(A: _Arrays, traced: ArraySpec, traced_orientation, pattern: str, polarization: str, R, k, direction: str, conjugate: bool = False,
             scales_only: bool = False):
    """Weights [V, feed, traced port] with which the traced ports make up the field of an element turned by R. They are the same
    in every basis, so the fields are compared as vectors in space. For patterns registered in Sionna: conjugate, before the feeds
    combine them, as Sionna does at the user; scales_only refuses one that turns the field of the traced ports."""
    xp = A.xp
    check_pattern(pattern, "pattern")                                           # again: one may have been registered since
    e = _modes(xp, pattern, SLANTS[polarization], R, k)
    if e is None:                                                               # a pattern registered by the user
        host = lambda x: x if A.torch is None else x.cpu().numpy()
        linear = "VH" if polarization in CIRCULAR else polarization
        W = _weights_by_sionna(traced, host(traced_orientation), ArraySpec(pattern=pattern, polarization=linear), angles(host(R)), host(k), direction)
        size, off = np.abs(W).max(-1), np.abs(W - W * np.eye(*W.shape[1:])).max(-1)                     # [V, slant], each direction by itself
        if scales_only and (off > 1e-3 * np.maximum(size, 1e-12)).any():
            raise ValueError(f"the pattern {pattern!r} turns the polarisation, so the diffuse paths, which were traced for one, do not hold for it")
        return A.put(np.array(FEEDS[polarization]) @ (W.conj() if conjugate else W), "complex128")
    E = _modes(xp, traced.pattern, SLANTS[traced.polarization], rotation(traced_orientation, xp), k)          # [V, 3, traced port]
    T = xp.swapaxes(E, 1, 2)
    W = T @ e if traced.pattern == "iso" else xp.linalg.solve(T @ E, T @ e)     # [V, traced port, slant]; isotropic ports are of unit length
    if traced.num_slants == 1 or traced.pattern != "iso":                       # and two of them make up every field across the path
        size = lambda x: xp.sqrt((x ** 2).sum(1))
        _refuse_unspanned(size(E @ W - e) / xp.clip(size(e), 1e-30, None), traced)
    return xp.swapaxes(A.complex(W) @ _feeds(A, polarization).T, 1, 2)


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
    """Weights w [N, slant, port] with  e_real_slant = sum_port w e_traced_port  along each direction k [N, 3], for one element.

    ValueError if the traced ports cannot make up the real antenna, for example a slanted element on a diffuse pass that was
    traced with one vertical port."""
    k = np.asarray(k, float).reshape(-1, 3)
    R = rotation(np.broadcast_to(np.asarray(real_orientations, float), k.shape))
    return _weights(NUMPY, traced, np.asarray(traced_orientation, float), real.pattern, real.polarization, R, k, direction)


def port_response(A: _Arrays, traced: ArraySpec, traced_orientation, antenna: Antenna, orientation, k, wavelength_m: float, direction: str,
                  scales_only: bool = False):
    """What each port of an antenna makes of the traced ports [V, port, traced port], along directions k [V, 3] in the world:
    the sum over its elements, each with its field, weight and phase. orientation: of the antenna, [3] or [V, 3] in rad;
    direction: "out" at a station, "in" at a user, where k points towards the incoming wave."""
    def weights(kind, turned):
        return _weights(A, traced, traced_orientation, kind.pattern, kind.polarization, turned, k, direction, direction == "in", scales_only)
    return _ports(A, antenna, rotation(orientation, A.xp), k, wavelength_m, weights)


def own_fields(A: _Arrays, antenna: Antenna, k, wavelength_m: float):
    """Fields [V, port, theta and phi] of an antenna towards directions k [V, 3] in its own frame."""
    upright = A.real(np.eye(3))
    basis = _modes(A.xp, "iso", SLANTS["VH"], upright, A.real(k))

    def fields(kind, turned):
        e = _modes(A.xp, kind.pattern, SLANTS[kind.polarization], turned, A.real(k))
        if e is None:
            raise ValueError(f"the pattern {kind.pattern!r} is known to Sionna only")
        return A.xp.einsum("fm,vcm,vcb->vfb", _feeds(A, kind.polarization), A.complex(e), A.complex(basis))
    return _ports(A, antenna, upright, A.real(k), wavelength_m, fields)


def _ports(A: _Arrays, antenna: Antenna, R, k, wavelength_m: float, of_kind):
    """[V, port, component]: of_kind(kind, R) [V, feed, component] of every kind of element, summed over the elements of each port."""
    out = None
    for kind in antenna.kinds:
        W = of_kind(kind, R @ A.real(kind.turn))
        places = A.real(antenna.positions[kind.rows]).T                         # [3, element]
        path = k @ (R @ places) if R.ndim == 2 else (k[:, None] @ (R @ places))[:, 0]
        phase = A.turn(path / wavelength_m) * A.put(antenna.weights[kind.rows], "complex128")          # [V, element]
        if out is None:
            out = A.zeros((len(k), antenna.num_ports, W.shape[-1]), "complex128")
        for feed in range(W.shape[1]):
            port = antenna.ports[kind.rows, feed]
            if len(set(port.tolist())) == len(port):
                out[:, A.put(port, "int64")] += phase[:, :, None] * W[:, feed, None]
            else:
                belongs = np.zeros((len(port), antenna.num_ports)); belongs[np.arange(len(port)), port] = 1
                out += (phase @ A.put(belongs, "complex128"))[:, :, None] * W[:, feed, None]
    return out


def element_positions(array, orientation, frequency_hz: float) -> np.ndarray:
    """Positions [M, 3] in metres of the elements of an ArraySpec or Antenna relative to its centre, turned to `orientation`."""
    lam = wavelength(frequency_hz)
    return (array.positions if isinstance(array, Antenna) else array_places(array) * lam) @ rotation(np.asarray(orientation, float)).T


# ------------------------------------------------------------------------------------------------ channels
def synthesize_rows(link, a, tau, fd, k_t, k_r, n: int, *, frequency_hz: float, traced_tx: ArraySpec, traced_tx_orientation,
                    traced_rx: ArraySpec, bs_array, bs_orientation, ue_array, ue_orientations,
                    freqs_bb, times=(0.0,), tau_ref=None, device: str = "cuda", diffuse: bool = False):
    """Channels H [n, time, frequency, port] (complex64) of n links from paths given one per row.

    link              [V] link of each path, 0 to n - 1, in ascending order
    a, tau, fd        [V, R, T] coefficients of the traced ports, [V] delays in s, [V] Doppler shifts in Hz
    k_t, k_r          [V, 3] departure directions, and directions from the user towards the incoming wave
    traced_tx, traced_tx_orientation, traced_rx    the ports of the trace; the user's were upright
    bs_array, bs_orientation, ue_array, ue_orientations [n, 3]    the real antennas, each an ArraySpec or an Antenna
    freqs_bb          frequencies in Hz relative to the carrier; times: s, for the Doppler shifts
    tau_ref           [n] reference delay of each link in s (0 by default)
    device            "numpy" returns an array, "cpu" or "cuda" a torch tensor
    diffuse           the paths are diffuse: they hold for the station's traced polarisation only
    Ports: the user's first, then the station's; within each, slant and then element, as in Sionna."""
    A = _Arrays(device)
    link = np.asarray(link, np.int64)
    if len(link) and (np.diff(link) < 0).any():
        raise ValueError("rows must be sorted by link")
    times, freqs_bb = np.asarray(times, float), np.asarray(freqs_bb, float)
    lam = wavelength(frequency_hz)
    station, user = Antenna.of(bs_array, lam), Antenna.of(ue_array, lam)
    ports = user.num_ports * station.num_ports
    out = A.zeros((n, len(times), len(freqs_bb), ports))
    if not len(link):
        return out
    row = A.put(link, "int64")
    k_t, k_r = A.real(k_t), A.real(k_r)
    B_t = port_response(A, traced_tx, A.real(traced_tx_orientation), station, A.real(bs_orientation), k_t, lam, "out", diffuse)
    B_r = port_response(A, traced_rx, A.real(np.zeros(3)), user, A.real(np.asarray(ue_orientations, float).reshape(n, 3))[row], k_r, lam, "in")
    late = A.real(tau) - A.real(np.zeros(n) if tau_ref is None else np.asarray(tau_ref, float).reshape(n))[row]
    a = A.put(a, "complex128") * A.turn(-frequency_hz * late)[:, None, None]
    gain = ((B_r @ a) @ A.xp.swapaxes(B_t, 1, 2)).reshape(len(link), ports)     # [V, user port * station port]
    when = A.turn(A.real(fd)[:, None] * A.real(times))
    turn = (when[..., :, None] * A.turn(-late[:, None] * A.real(freqs_bb))[..., None, :]).reshape(len(link), -1)      # [V, time * frequency]
    ends = np.searchsorted(link, np.arange(n + 1))
    for i in np.nonzero(np.diff(ends))[0]:
        s = slice(int(ends[i]), int(ends[i + 1]))
        out[i] = A.complex((turn[s].T @ gain[s]).reshape(len(times), len(freqs_bb), ports), "complex64")
    return out


def synthesize(raw: RawPaths, bs_array, bs_orientation, ue_array, freqs_bb, times=(0.0,),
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
                           ue_array=ue_array, ue_orientations=stored("rx_orientations") if ue_orientations is None else ue_orientations,
                           freqs_bb=freqs_bb, times=times, tau_ref=tau_ref, device=device)
