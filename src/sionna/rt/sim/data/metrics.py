"""Figures of a channel.

From the paths of a RawPaths with V and H ports at both ends, as for isotropic antennas, comparable with 3GPP TR 38.901:
    path gain       power received, averaged over the station's two ports and summed over the user's two
    delay spread    power-weighted RMS delay
    angle spreads   circular spread of TR 38.901 Annex A, sqrt(-2 ln |sum P e^{j phi} / sum P|), of azimuth and zenith at the
                    station (ASD, ZSD) and at the user (ASA, ZSA)
    K factor        power of the line of sight over that of all other paths; NaN without either of them
From the channel of the real antennas:
    panel_metrics()     what a scheduler sees of a 4 x 8 panel: power, loss of a codebook report, number of directions
    layer_gain(), strongest_layer()      one layer sent to a user with any number of ports
    snr_db()            signal to noise ratio for a transmit power
"""
from __future__ import annotations

import math

import numpy as np

from .rawpaths import DIFFRACTION, DIFFUSE, REFRACTION, RawPaths


def v_port(a: np.ndarray, polarization: str, axis: int = 2) -> np.ndarray:
    """Path coefficients for a V-polarised isotropic transmitter, the convention of the path gains in metrics.json and in the curves:
    the V port of a pass traced with V, or V and H. A diffuse pass is traced with the station's own ports, and what V would have
    given cannot be told from others (LESSONS 16). Traced with +-45 degrees, its two slants stand in with equal shares, sqrt(mean
    power), which is near and not equal to V. Traced with H alone nothing stands in: the pass counts as zero."""
    a = np.moveaxis(np.asarray(a), axis, -1)
    if polarization == "H":
        return np.moveaxis(np.zeros_like(a[..., :1]), -1, axis)
    v = np.sqrt((np.abs(a) ** 2).mean(-1, keepdims=True)).astype(a.dtype) if polarization == "cross" else a[..., :1]
    return np.moveaxis(v, -1, axis)


def omni_power(raw: RawPaths) -> np.ndarray:
    """[n, p] power of each path for unpolarised isotropic antennas (0 for invalid paths)."""
    return np.where(raw.valid, raw.path_power() / raw.a.shape[2], 0.0)


def _azimuth_zenith(k):
    return np.arctan2(k[..., 1], k[..., 0]), np.arccos(np.clip(k[..., 2], -1, 1))


def _ratio(part, whole) -> np.ndarray:
    """part / whole, NaN where the whole is 0: a user without paths has no share, spread or delay."""
    return np.divide(part, whole, out=np.full(np.shape(whole), np.nan), where=np.asarray(whole) > 0)


def _decibel(x) -> np.ndarray:
    """10 log10(x), NaN where x is 0."""
    return 10 * np.log10(x, out=np.full(np.shape(x), np.nan), where=np.asarray(x) > 0)


def angular_spread(P, angle) -> np.ndarray:
    """Circular spread [n] in degrees of angles [n, p] with powers P [n, p] (TR 38.901 Annex A), NaN without power."""
    mean = _ratio(np.abs((P * np.exp(1j * angle)).sum(1)), P.sum(1))
    return np.degrees(np.sqrt(-2 * np.log(np.clip(mean, 1e-12, 1.0))))


def propagation_metrics(raw: RawPaths) -> dict:
    """The figures of every user, arrays [n], from the paths of one trace. A figure that has no value is NaN: gain, spreads
    and shares of a user without paths, the K factor without a direct path or with nothing else."""
    P = omni_power(raw)
    total, direct = P.sum(1), raw.valid & (raw.types == 0).all(-1)
    of = lambda which: np.where(which, P, 0).sum(1)
    kinds = {name: raw.valid & raw.has_type(kind) for name, kind in (("diffraction", DIFFRACTION), ("diffuse", DIFFUSE), ("refraction", REFRACTION))}
    mean_delay = _ratio((P * raw.tau).sum(1), total)
    delay_spread = np.sqrt(np.maximum(_ratio((P * raw.tau.astype(float) ** 2).sum(1), total) - mean_delay ** 2, 0))
    (azimuth_t, zenith_t), (azimuth_r, zenith_r) = _azimuth_zenith(raw.k_t), _azimuth_zenith(raw.k_r)
    return {
        "path_gain_db": _decibel(total), "n_paths": raw.valid.sum(1), "ds_ns": delay_spread * 1e9,
        "asd_deg": angular_spread(P, azimuth_t), "zsd_deg": angular_spread(P, zenith_t), "asa_deg": angular_spread(P, azimuth_r),
        "zsa_deg": angular_spread(P, zenith_r), "k_factor_db": _decibel(of(direct)) - _decibel(of(raw.valid & ~direct)),
        "has_los": direct.any(1), "power_share_diffraction": _ratio(of(kinds["diffraction"]), total),
        "power_share_diffuse": _ratio(of(kinds["diffuse"]), total), "n_los": direct.sum(1),
        "n_specular_only": (raw.valid & ~direct & ~np.any(list(kinds.values()), 0)).sum(1), **{f"n_with_{k}": x.sum(1) for k, x in kinds.items()}}


def panel_metrics(H, device=None) -> dict:
    """What a scheduler sees of channels H [n, frequency, element] (torch or NumPy) of the 4 x 8 panel at one instant:
        panel_power_db   mean power per element, NaN for a channel of zeros
        et2_loss_db      share of the energy that an enhanced Type II codebook report (csi_fb.py, "et2:2") misses, NaN likewise
        spatial_pr       participation ratio of the spatial covariance: in how many directions the channel effectively lies, 1 to 32,
                         NaN likewise
    device: a tensor's own, else CUDA when there is one, else the CPU."""
    import torch

    from .csi_fb import CsiFeedback
    if device is None:
        device = H.device if isinstance(H, torch.Tensor) else ("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(H).to(device)
    n, F, M = H.shape
    power = (H.abs() ** 2).mean(dim=(1, 2))
    R = CsiFeedback("et2:2", 4, 8, F, H.device)(H.reshape(1, n, F, M)).reshape(n, F, M)
    rho2 = (torch.einsum("nfm,nfm->nf", R.conj(), H).abs() ** 2 /
            ((R.abs() ** 2).sum(-1) * (H.abs() ** 2).sum(-1)).clamp(min=1e-30)).clamp(max=1)
    loss_db = 10 * torch.log10((1 - rho2).mean(1).clamp(min=1e-12))
    level = power.sqrt()[:, None, None]                                                    # weak channels would leave the range of single precision
    even = torch.where(level > 0, H / level.clamp(min=1e-30), torch.zeros_like(H)).to(torch.complex128)
    C = torch.einsum("nfm,nfk->nmk", even, even.conj())
    ev = torch.linalg.eigvalsh(C).real.clamp(min=0)
    ev = ev / ev.sum(-1, keepdim=True).clamp(min=1e-30)
    pr = 1 / (ev ** 2).sum(-1).clamp(min=1e-30)
    there = lambda x: np.where(power.cpu().numpy() > 0, x.cpu().numpy(), np.nan)
    return {"panel_power_db": _decibel(power.double().cpu().numpy()), "et2_loss_db": there(loss_db), "spatial_pr": there(pr)}


def _smaller(H: np.ndarray) -> tuple[np.ndarray, bool]:
    """H H^h, or H^h H where the user has more ports than the station, which has the same largest eigenvalue; and whether it is the
    second. In double precision: single precision cannot hold the square of a weak link's gain."""
    H, turned = H.astype(np.complex128), H.shape[-2] > H.shape[-1]
    adjoint = np.conj(np.swapaxes(H, -1, -2))
    return (adjoint @ H if turned else H @ adjoint), turned


def layer_gain(H: np.ndarray) -> np.ndarray:
    """Gain [...] of one layer sent over every station port and received along the user's strongest direction, per
    frequency, averaged over frequency: the largest eigenvalue of H H^h for H [..., F, user port, station port]."""
    return np.clip(np.linalg.eigvalsh(_smaller(H)[0])[..., -1], 0, None).mean(-1)


LAYER = 2              # raised when strongest_layer gives other numbers for the same channel, so that no file mixes two kinds


def strongest_layer(H: np.ndarray) -> np.ndarray:
    """One layer of a user with any number of ports: h = u^H H [..., N] with u the strongest receive direction. Its first entry that is
    not next to nothing is real; each channel is taken by itself, so the phase may jump where that entry or the direction changes."""
    if H.shape[-2] == 1:
        return H[..., 0, :]
    square, turned = _smaller(H)
    u = np.linalg.eigh(square)[1][..., -1]
    if turned:
        u = np.einsum("...qn,...n->...q", H.astype(np.complex128), u)
        size = np.linalg.norm(u, axis=-1, keepdims=True)
        u = np.where(size > 0, u / np.where(size > 0, size, 1), 0)
    first = np.argmax(np.abs(u) > 1e-6, -1)[..., None]
    u = u * np.exp(-1j * np.angle(np.take_along_axis(u, first, -1)))
    return np.einsum("...q,...qn->...n", u.conj(), H).astype(np.complex64)


def snr_db(panel_power_db, p_tot_dbm=30.0, noise_dbm_hz=-174.0, nf_db=7.0, iot_db=20.0, bw_hz=106 * 12 * 15e3):
    """SNR of the pre-training noise model for a mean per-element power (all power on one stream, MRT gain M)."""
    noise = noise_dbm_hz + nf_db + iot_db + 10 * math.log10(bw_hz)
    return p_tot_dbm + np.asarray(panel_power_db) + 10 * math.log10(32) - noise
