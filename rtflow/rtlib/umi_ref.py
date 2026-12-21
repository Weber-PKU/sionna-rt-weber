"""3GPP TR 38.901 UMi-Street Canyon reference for the stage-4 realism check.

The formulas and parameters are those of TR 38.901 (V16/V17) as implemented in Sionna's tr38901 UMi model, which
generates the pre-training channels (sionna/phy/channel/tr38901/umi_scenario.py, models/v16_1/UMi_*.json):
    path loss          Table 7.4.1-1 (LOS PL1/PL2 with the breakpoint d'BP, NLOS max(PL_LOS, PL'_NLOS)), SF sigma 4 / 7.82 dB
    LOS probability    Table 7.4.2-1
    LSPs               Table 7.5-6 Part 1 (DS, ASD, ASA, ZSA, K) and Table 7.5-7 (ZSD), log10 normal: mu = a log10(1 + fc) + c
fc in GHz. Delay spread in seconds, angle spreads in degrees (log10 of the value), K in dB (normal).
"""
from __future__ import annotations

import numpy as np

C0 = 299792458.0

# (a, c) of mu = a log10(1 + fc) + c, and (a, c) of sigma = a log10(1 + fc) + c; Table 7.5-6 Part 1, UMi-Street Canyon
LSP = {
    "los": {"ds": ((-0.24, -7.14), (0.0, 0.38)), "asd": ((-0.05, 1.21), (0.0, 0.41)),
            "asa": ((-0.08, 1.73), (0.014, 0.28)), "zsa": ((-0.1, 0.73), (-0.04, 0.34))},
    "nlos": {"ds": ((-0.24, -6.83), (0.16, 0.28)), "asd": ((-0.23, 1.53), (0.11, 0.33)),
             "asa": ((-0.08, 1.81), (0.05, 0.3)), "zsa": ((-0.04, 0.92), (-0.07, 0.41))},
}
K_DB = {"los": (9.0, 5.0)}
SF_DB = {"los": 4.0, "nlos": 7.82}


def pathloss_db(d2d, d3d, fc_hz: float, h_bs: float = 10.0, h_ut: float = 1.5, los: bool = True):
    """Basic path loss [dB] (no shadow fading) for UMi-Street Canyon, as Sionna computes it."""
    d2d, d3d = np.asarray(d2d, float), np.asarray(d3d, float)
    fg = fc_hz / 1e9
    d_bp = 4 * (h_bs - 1.0) * (h_ut - 1.0) * fc_hz / C0
    pl1 = 32.4 + 21.0 * np.log10(d3d) + 20.0 * np.log10(fg)
    pl2 = 32.4 + 40.0 * np.log10(d3d) + 20.0 * np.log10(fg) - 9.5 * np.log10(d_bp ** 2 + (h_bs - h_ut) ** 2)
    pl_los = np.where(d2d < d_bp, pl1, pl2)
    if los:
        return pl_los
    pl3 = 35.3 * np.log10(d3d) + 22.4 + 21.3 * np.log10(fg) - 0.3 * (h_ut - 1.5)
    return np.maximum(pl_los, pl3)


def los_probability(d2d):
    d = np.maximum(np.asarray(d2d, float), 1e-9)
    p = 18.0 / d + np.exp(-d / 36.0) * (1.0 - 18.0 / d)
    return np.where(d < 18.0, 1.0, p)


def lsp_log10(name: str, cond: str, fc_ghz: float, d2d=None, h_bs: float = 10.0, h_ut: float = 1.5):
    """(mu, sigma) of log10 of a large-scale parameter: ds [s], asd, asa, zsa, zsd [deg]."""
    x = np.log10(1.0 + max(fc_ghz, 2.0))                    # Table 7.5-6 note: fc below 2 GHz uses 2 GHz for UMi
    if name == "zsd":                                       # Table 7.5-7, UMi-Street Canyon
        d = np.asarray(d2d, float)
        if cond == "los":
            return np.maximum(-0.21, -14.8 * d / 1000 + 0.01 * abs(h_ut - h_bs) + 0.83), 0.35
        return np.maximum(-0.5, -3.1 * d / 1000 + 0.01 * max(h_ut - h_bs, 0.0) + 0.2), 0.35
    (ma, mc), (sa, sc) = LSP[cond][name]
    return ma * x + mc, sa * x + sc
