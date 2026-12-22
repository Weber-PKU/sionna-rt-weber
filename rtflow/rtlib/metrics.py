"""Channel metrics for the simulation check.

Propagation (omnidirectional, from RawPaths traced with V/H ports at both ends), comparable with 3GPP TR 38.901:
    path gain     sum over paths of the power received with unpolarised isotropic antennas, i.e. the mean over
                  the two transmit ports of the power summed over the two receive ports
    delay spread  power-weighted RMS delay
    angle spreads circular angular spread of TR 38.901 Annex A: sqrt(-2 ln |sum P e^{j phi} / sum P|), for azimuth
                  and zenith of departure (ASD, ZSD) and arrival (ASA, ZSA)
    K-factor      power of the line-of-sight path over the power of all other paths (LOS links only)
What the scheduler sees (through the real panel, from a synthesised CFR H [F, M] at one instant):
    power, eType II direction-energy loss (rtlib/csi_fb.py, et2:2), participation ratio of the spatial
    covariance over RBGs (effective number of directions)
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

from .rawpaths import DIFFRACTION, DIFFUSE, REFRACTION, SPECULAR, RawPaths

def _eiw_code() -> Path:
    """The eiw_mac experiment code (optional; the stage-4 study tools load its data): $EIW_CODE, else a `code` folder next to the site, else
    ~/eiw_mac_ws/code."""
    import os
    from .paths import site_root
    site = site_root(required=False)
    for c in (os.environ.get("EIW_CODE"), site.parent / "code" if site else None, Path.home() / "eiw_mac_ws/code"):
        if c and (Path(c) / "eiwmac/csi_fb.py").exists():
            return Path(c)
    raise FileNotFoundError("eiwmac/csi_fb.py not found; set EIW_CODE")


def v_port(a: np.ndarray, polarization: str, axis: int = 2) -> np.ndarray:
    """Path coefficients for a V-polarised isotropic transmitter, the convention of every path gain we show: the V port of
    a pass traced with V (or V and H). A diffuse pass traced with +-45 deg ports holds no V port and cannot be mixed into
    one (LESSONS 16); its two slants are then taken with equal shares, sqrt(mean power), which keeps the power."""
    a = np.moveaxis(np.asarray(a), axis, -1)
    v = np.sqrt((np.abs(a) ** 2).mean(-1, keepdims=True)).astype(a.dtype) if polarization == "cross" else a[..., :1]
    return np.moveaxis(v, -1, axis)


def omni_power(raw: RawPaths) -> np.ndarray:
    """[n, p] power of each path for unpolarised isotropic antennas (0 for invalid paths)."""
    T = raw.a.shape[2]
    p = (np.abs(raw.a) ** 2).sum(axis=(1, 2)) / T
    return np.where(raw.valid, p, 0.0)


def _azimuth_zenith(k):
    return np.arctan2(k[..., 1], k[..., 0]), np.arccos(np.clip(k[..., 2], -1, 1))


def angular_spread(P, ang) -> np.ndarray:
    """TR 38.901 Annex A circular angular spread [deg] per receiver; P, ang [n, p]."""
    s = P.sum(1)
    z = np.abs((P * np.exp(1j * ang)).sum(1)) / np.maximum(s, 1e-300)
    return np.degrees(np.sqrt(-2 * np.log(np.clip(z, 1e-12, 1.0))))


def propagation_metrics(raw: RawPaths) -> dict:
    P = omni_power(raw)
    tot = P.sum(1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tau_m = (P * raw.tau).sum(1) / tot
        ds = np.sqrt(np.maximum((P * raw.tau ** 2).sum(1) / tot - tau_m ** 2, 0))
    phi_t, th_t = _azimuth_zenith(raw.k_t)
    phi_r, th_r = _azimuth_zenith(raw.k_r)
    los = raw.valid & (raw.types == 0).all(-1)
    p_los = np.where(los, P, 0).sum(1)
    k_factor = np.where(p_los > 0, 10 * np.log10(np.maximum(p_los, 1e-300) / np.maximum(tot - p_los, 1e-300)), np.nan)
    kinds = {
        "n_los": los.sum(1),
        "n_specular_only": (raw.valid & ~los & ~raw.has_type(DIFFRACTION) & ~raw.has_type(DIFFUSE) &
                            ~raw.has_type(REFRACTION)).sum(1),
        "n_with_diffraction": (raw.valid & raw.has_type(DIFFRACTION)).sum(1),
        "n_with_diffuse": (raw.valid & raw.has_type(DIFFUSE)).sum(1),
        "n_with_refraction": (raw.valid & raw.has_type(REFRACTION)).sum(1),
    }
    out = {
        "path_gain_db": 10 * np.log10(np.maximum(tot, 1e-300)),
        "n_paths": raw.valid.sum(1),
        "ds_ns": ds * 1e9,
        "asd_deg": angular_spread(P, phi_t), "zsd_deg": angular_spread(P, th_t),
        "asa_deg": angular_spread(P, phi_r), "zsa_deg": angular_spread(P, th_r),
        "k_factor_db": k_factor, "has_los": los.any(1),
        "power_share_diffraction": np.where(raw.has_type(DIFFRACTION), P, 0).sum(1) / np.maximum(tot, 1e-300),
        "power_share_diffuse": np.where(raw.has_type(DIFFUSE), P, 0).sum(1) / np.maximum(tot, 1e-300),
    }
    out.update(kinds)
    return {k: np.asarray(v) for k, v in out.items()}


def _csi_fb(spec="et2:2", G=14, device="cuda"):
    from .csi_fb import CsiFeedback                     # rtlib's copy of eiw_mac's eiwmac/csi_fb.py
    return CsiFeedback(spec, 4, 8, G, device)


def panel_metrics(H, device=None) -> dict:
    """H [n, F, M] complex (torch or numpy) for the 4 x 8 panel at one instant. device: a tensor's own device,
    else CUDA when available, else CPU."""
    import torch
    if device is None:
        device = H.device if isinstance(H, torch.Tensor) else ("cuda" if torch.cuda.is_available() else "cpu")
    H = torch.as_tensor(H).to(device)
    n, F, M = H.shape
    power = (H.abs() ** 2).mean(dim=(1, 2))
    fb = _csi_fb("et2:2", F, H.device)
    R = fb(H.reshape(1, n, F, M)).reshape(n, F, M)
    rho2 = (torch.einsum("nfm,nfm->nf", R.conj(), H).abs() ** 2 /
            ((R.abs() ** 2).sum(-1) * (H.abs() ** 2).sum(-1)).clamp(min=1e-30)).clamp(max=1)
    loss_db = 10 * torch.log10((1 - rho2).mean(1).clamp(min=1e-12))
    C = torch.einsum("nfm,nfk->nmk", H, H.conj())
    ev = torch.linalg.eigvalsh(C).real.clamp(min=0)
    ev = ev / ev.sum(-1, keepdim=True).clamp(min=1e-30)
    pr = 1 / (ev ** 2).sum(-1).clamp(min=1e-30)
    return {"panel_power_db": (10 * torch.log10(power.clamp(min=1e-300))).cpu().numpy(),
            "et2_loss_db": loss_db.cpu().numpy(), "spatial_pr": pr.cpu().numpy()}


def compare(H, Href) -> dict:
    """Per receiver complex correlation and power difference (dB) of H against Href (same shape [n, ...])."""
    a = np.asarray(H).reshape(len(H), -1)
    b = np.asarray(Href).reshape(len(Href), -1)
    corr = np.abs((np.conj(b) * a).sum(1)) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-300)
    dp = 10 * np.log10(np.maximum((np.abs(a) ** 2).sum(1), 1e-300) / np.maximum((np.abs(b) ** 2).sum(1), 1e-300))
    return {"corr": corr, "dp_db": dp}


def snr_db(panel_power_db, p_tot_dbm=30.0, noise_dbm_hz=-174.0, nf_db=7.0, iot_db=20.0, bw_hz=106 * 12 * 15e3):
    """SNR of the pre-training noise model for a mean per-element power (all power on one stream, MRT gain M)."""
    noise = noise_dbm_hz + nf_db + iot_db + 10 * math.log10(bw_hz)
    return p_tot_dbm + np.asarray(panel_power_db) + 10 * math.log10(32) - noise
