"""Curves over time of every link of a tracked run, computed once after the run so that a page need not decode the store.

tools/track_check.py writes them to <run>/check/series.npz, arrays [link, step] (float32) with one value per solving step:
    power_v      path gain: V isotropic transmitter, both receive ports, linear (rtlib.metrics.v_port)
    power_vv     the V-V port alone, linear
    count        number of paths
    los, specular, diffraction, transmission     path gain per class of path (a path with several is named by the last)
    strongest    path gain of the strongest path
    delay_ns     RMS delay spread
    asd_deg, asa_deg, zsd_deg, zsa_deg           angular spreads, TR 38.901 Annex A
    k_db         power of the line of sight over all other paths (NaN without line of sight)
    doppler_hz   largest Doppler shift among the paths within 20 dB of the strongest
    switched     share of the power that appeared or disappeared since the step before (paths switching on or off)
and, every GAIN_MS, gain_db: the channel gain of one layer over the run's own antennas (layer_gain), diffuse preview
included where the run has one. SNR = gain_db + transmit power - noise.
All from the first and third pass except gain_db; about 1 % of the size of the paths.
"""
from __future__ import annotations

import numpy as np

CLASSES = ("los", "specular", "diffraction", "transmission")
CURVES = ("power_v", "power_vv", "count", *CLASSES, "strongest", "delay_ns", "asd_deg", "asa_deg", "zsd_deg", "zsa_deg",
          "k_db", "doppler_hz", "switched")
GAIN_MS = 10


def class_of(types: np.ndarray) -> np.ndarray:
    """Index into CLASSES of each path from its interaction types [N, d]."""
    t = np.asarray(types)
    return np.where((t == 8).any(-1), 2, np.where((t == 4).any(-1), 3, np.where((t == 0).all(-1), 0, 1))).astype(np.int8)


class Curves:
    """Fill with the decoded blocks of a run, in time order per link, then read `values`."""

    def __init__(self, links: int, first: int, steps: int):
        """first: the solving step of the first column."""
        self.first, self.n = first, steps
        self.values = {k: np.full((links, steps), np.nan, np.float32) for k in CURVES}
        self.last = {}                                      # (link, pass) -> (chain, power) at the last step of the block before

    def add(self, row: int, stores: dict, classes: dict, tau_ref: float, k0: int, k1: int):
        """Steps k0 to k1 of the link in row `row`; stores and classes per pass: the decoded store (rtlib.trackstore) and
        class_of() of the station's chain table."""
        m = k1 - k0 + 1; at = slice(k0 - self.first, k1 - self.first + 1); V = self.values
        add = lambda i, w: np.bincount(i, w, m)
        s = {k: np.zeros(m) for k in ("v", "vv", "n", "t", "tt", "on", "off")}
        cls = np.zeros((4, m)); ang = np.zeros((4, m), complex); top = np.zeros(m); rows = []
        for n, st in stores.items():
            if st is None or not len(st["kn_tick"]):
                self._switch(row, n, None, s, m); continue
            i = st["kn_tick"] - k0; a = st["kn_a"]; ch = st["kn_chain"]
            p = (np.abs(a[:, :, 0]) ** 2).sum(1); tau = st["kn_tau"] - tau_ref
            s["v"] += add(i, p); s["vv"] += add(i, np.abs(a[:, 0, 0]) ** 2); s["n"] += add(i, None)
            s["t"] += add(i, p * tau); s["tt"] += add(i, p * tau * tau)
            c = classes[n][ch]
            for q in range(4):
                cls[q] += add(i[c == q], p[c == q])
            for q, d in enumerate((st["kn_kt"], st["kn_kr"])):
                for j, w in enumerate((np.arctan2(d[:, 1], d[:, 0]), np.arccos(np.clip(d[:, 2], -1, 1)))):
                    ang[2 * j + q] += add(i, p * np.cos(w)) + 1j * add(i, p * np.sin(w))
            np.maximum.at(top, i, p)
            rows.append((i, p, np.abs(st["kn_fd"])))
            self._switch(row, n, (i, ch, p), s, m)
        some = s["v"] > 0; tot = np.where(some, s["v"], np.nan)
        dop = np.zeros(m)
        for i, p, f in rows:
            k = p >= 0.01 * top[i]
            np.maximum.at(dop, i[k], f[k])
        before = np.r_[V["power_v"][row, at.start - 1] if at.start else np.nan, s["v"][:-1]]
        with np.errstate(divide="ignore", invalid="ignore"):
            V["power_v"][row, at], V["power_vv"][row, at], V["count"][row, at] = s["v"], s["vv"], s["n"]
            for q, name in enumerate(CLASSES):
                V[name][row, at] = cls[q]
            V["strongest"][row, at] = top
            V["delay_ns"][row, at] = 1e9 * np.sqrt(np.maximum(s["tt"] / tot - (s["t"] / tot) ** 2, 0))
            for q, name in enumerate(("asd_deg", "asa_deg", "zsd_deg", "zsa_deg")):
                V[name][row, at] = np.degrees(np.sqrt(-2 * np.log(np.clip(np.abs(ang[q]) / tot, 1e-12, 1))))
            V["k_db"][row, at] = np.where(cls[0] > 0, 10 * np.log10(cls[0] / np.maximum(s["v"] - cls[0], 1e-300)), np.nan)
            V["doppler_hz"][row, at] = np.where(some, dop, np.nan)
            sw = np.fmax(s["on"] / tot, np.where(before > 0, s["off"] / before, np.nan))
        if at.start == 0:
            sw[0] = np.nan                                   # nothing before the first step to compare with
        V["switched"][row, at] = np.minimum(sw, 1)

    def _switch(self, row, n, got, s, m):
        """Power of the paths that start at a step (on) or were gone since the step before (off)."""
        was_ch, was_p = self.last.get((row, n), (np.zeros(0, np.int64), np.zeros(0)))
        if got is None:
            s["off"][0] += was_p.sum(); self.last.pop((row, n), None); return
        i, ch, p = got                                       # sorted by chain, then step
        same = (np.diff(ch) == 0) & (np.diff(i) == 1)
        on, off = np.r_[True, ~same], np.r_[~same, True]
        on &= ~((i == 0) & np.isin(ch, was_ch))              # it was there at the end of the block before
        s["on"] += np.bincount(i[on], p[on], m)
        e = off & (i < m - 1)
        s["off"] += np.bincount(i[e] + 1, p[e], m)
        s["off"][0] += was_p[~np.isin(was_ch, ch[i == 0])].sum()
        end = i == m - 1
        self.last[(row, n)] = (ch[end], p[end])


def layer_gain(H: np.ndarray) -> np.ndarray:
    """Gain [...] of one layer sent over every station port and received along the user's strongest direction, per
    frequency, averaged over frequency: the largest eigenvalue of H H^h for H [..., F, Q, N] (as the RT viewer's SNR)."""
    p = (np.abs(H) ** 2).sum(-1)
    if H.shape[-2] == 1:
        return p[..., 0].mean(-1)
    a, c = p[..., 0], p[..., 1]
    b = np.abs((H[..., 0, :] * H[..., 1, :].conj()).sum(-1))
    return ((a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + b ** 2)).mean(-1)
