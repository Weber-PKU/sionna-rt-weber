"""Path-track storage (PATH_TRACKING.md): tracked paths kept as chains, on/off intervals and parameter knots.

A tracked link is stored per chain:
    intervals   the ticks (1 ms) at which the chain turns on and off; exact, so switches stay where they happen
    knots       the path parameters at sparse ticks inside each interval, always including both ends:
                coefficient a [R, T] (log-magnitude and phase, 16 bits each), delay (float64 offset from the
                link's reference delay, stored as int32 steps of 0.01 ps), Doppler (int16 steps), departure and
                arrival directions (octahedral, 2 x 16 bits each)
Between knots, delays follow a cubic Hermite curve with slopes -f_D / f_c, coefficients log-magnitude and phase,
directions great circles (the rtlib.interp formulas). Knots are placed every `knot_ms` (uniform) or, adaptively, where
a chain's own interpolation error exceeds a tolerance relative to the link's power.
    build()        intervals and knots of one link from solutions at every tick
    quantise()     the stored precision applied to the knots (returns the knots as they would be read back)
    reconstruct()  instantaneous paths of the link at given ticks
    size_bytes()   bytes of the stored form
"""
from __future__ import annotations

import numpy as np

from .interp import coeff, hermite, slerp

FC = 3.5e9
TAU_STEP = 1e-14          # s
FD_STEP = 0.01            # Hz (int16: +-327 Hz)


def _intervals(ticks):
    ticks = np.asarray(ticks, np.int64)
    if len(ticks) == 0:
        return []
    br = np.nonzero(np.diff(ticks) > 1)[0]
    starts = np.r_[0, br + 1]; ends = np.r_[br, len(ticks) - 1]
    return [(int(ticks[s]), int(ticks[e]), s, e) for s, e in zip(starts, ends)]


def build(tick, chain, a, tau, fd, k_t, k_r, knot_ms: int = 20, keep=None, adaptive_tol: float | None = None,
          link_power=None):
    """Track store of one link from per-tick solutions (rows: tick, chain, parameters), ticks at 1 ms.

    keep: chains to store (default all). adaptive_tol: if set, knots are added greedily where the chain's own
    interpolation error |a_interp e^{-j2pi fc tau_interp} - a e^{-j2pi fc tau}|^2 exceeds adaptive_tol * link_power[t]
    (link_power: dict tick -> total path power of the link), starting from the interval ends; knot_ms then caps the
    spacing from above."""
    order = np.lexsort((tick, chain))
    tick, chain = tick[order], chain[order]
    a, tau, fd, k_t, k_r = a[order], tau[order], fd[order], k_t[order], k_r[order]
    if knot_ms == 1 and keep is None and adaptive_tol is None:          # every solution is kept: nothing to choose
        tick, chain = np.asarray(tick, np.int64), np.asarray(chain, np.int64)
        on = np.r_[True, (np.diff(chain) != 0) | (np.diff(tick) > 1)][:len(chain)]
        i = np.nonzero(on)[0]; j = np.r_[i[1:], len(chain)] - 1
        return {"chain": np.unique(chain), "iv": np.stack([chain[i], tick[i], tick[j]], 1).reshape(-1, 3).astype(np.int64),
                "kn_chain": chain, "kn_tick": tick, "kn_a": a, "kn_tau": tau, "kn_fd": fd, "kn_kt": k_t, "kn_kr": k_r}
    chains, first = np.unique(chain, return_index=True)
    last = np.r_[first[1:], len(chain)]
    st = {"chain": [], "iv": [], "kn_chain": [], "kn_tick": [], "kn_a": [], "kn_tau": [], "kn_fd": [], "kn_kt": [],
          "kn_kr": []}
    keep = None if keep is None else set(int(c) for c in keep)
    for c, f, l in zip(chains, first, last):
        if keep is not None and int(c) not in keep:
            continue
        st["chain"].append(int(c))
        tt = tick[f:l]
        for t_on, t_off, s, e in _intervals(tt):
            st["iv"].append((int(c), t_on, t_off))
            idx = np.arange(f + s, f + e + 1)
            ti = tick[idx]
            if adaptive_tol is None:
                sel = [0] + [i for i in range(1, len(idx) - 1) if (ti[i] - t_on) % knot_ms == 0] + ([len(idx) - 1] if len(idx) > 1 else [])
            else:
                sel = _adaptive(ti, a[idx], tau[idx], fd[idx], adaptive_tol, link_power, knot_ms)
            sel = sorted(set(sel))
            j = idx[sel]
            st["kn_chain"] += [int(c)] * len(j); st["kn_tick"] += tick[j].tolist()
            st["kn_a"].append(a[j]); st["kn_tau"].append(tau[j]); st["kn_fd"].append(fd[j])
            st["kn_kt"].append(k_t[j]); st["kn_kr"].append(k_r[j])
    out = {"chain": np.array(st["chain"], np.int64), "iv": np.array(st["iv"], np.int64).reshape(-1, 3),
           "kn_chain": np.array(st["kn_chain"], np.int64), "kn_tick": np.array(st["kn_tick"], np.int64)}
    for k in ("kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr"):
        out[k] = np.concatenate(st[k]) if st[k] else np.zeros(0)
    return out


def _interp_seg(t0, t1, y0, y1, t):
    """Parameters at ticks t between two knots (dicts with a [R,T], tau, fd, kt, kr)."""
    u = (np.asarray(t, float) - t0) / max(t1 - t0, 1e-12)
    tau = hermite(t0 * 1e-3, t1 * 1e-3, np.array([y0["tau"]]), np.array([y1["tau"]]),
                  np.array([-y0["fd"] / FC]), np.array([-y1["fd"] / FC]), np.asarray(t, float) * 1e-3)[:, 0]
    a = coeff(y0["a"][None], y1["a"][None], u)[:, 0]
    kt = slerp(y0["kt"][None], y1["kt"][None], u)[:, 0]
    kr = slerp(y0["kr"][None], y1["kr"][None], u)[:, 0]
    return a, tau, kt, kr


def _adaptive(ti, a, tau, fd, tol, link_power, cap_ms):
    """Greedy knot selection: split the worst segment until every tick's error is within tol * link power."""
    sel = [0, len(ti) - 1] if len(ti) > 1 else [0]
    if len(ti) <= 2:
        return sel
    ph = lambda aa, tt: aa * np.exp(-2j * np.pi * FC * tt)[:, None, None]
    exact = ph(a, tau)
    lp = np.array([link_power.get(int(t), 1e-300) for t in ti]) if link_power is not None else np.ones(len(ti))
    while True:
        worst, wi = 0.0, None
        ss = sorted(sel)
        for p, q in zip(ss[:-1], ss[1:]):
            if q - p < 2:
                continue
            y0 = {"a": a[p], "tau": tau[p], "fd": fd[p], "kt": np.zeros(3) + [0, 0, 1], "kr": np.zeros(3) + [0, 0, 1]}
            y1 = {"a": a[q], "tau": tau[q], "fd": fd[q], "kt": y0["kt"], "kr": y0["kr"]}
            ai, ti_, _, _ = _interp_seg(ti[p], ti[q], y0, y1, ti[p + 1:q])
            err = (np.abs(ph(ai, ti_) - exact[p + 1:q]) ** 2).sum((1, 2)) / lp[p + 1:q]
            if (ti[q] - ti[p]) > cap_ms:
                err = np.maximum(err, tol * 1.0001)
            m = int(np.argmax(err))
            if err[m] > tol and err[m] > worst:
                worst, wi = err[m], p + 1 + m
        if wi is None:
            return sel
        sel.append(wi)


def quantise(st, tau_ref: float):
    """The store as read back from a file: decode(delta_decode(delta_encode(encode(st))))."""
    return decode(delta_decode(delta_encode(encode(st, tau_ref))))


def _octa_q(v):
    v = np.asarray(v, float)
    v = v / np.maximum(np.abs(v).sum(1, keepdims=True), 1e-30)
    x, y, z = v[:, 0], v[:, 1], v[:, 2]
    neg = z < 0
    xo = np.where(neg, (1 - np.abs(y)) * np.sign(x + 1e-30), x)
    yo = np.where(neg, (1 - np.abs(x)) * np.sign(y + 1e-30), y)
    xo = np.round(xo * 32767) / 32767; yo = np.round(yo * 32767) / 32767
    zo = 1 - np.abs(xo) - np.abs(yo)
    xr = np.where(zo < 0, (1 - np.abs(yo)) * np.sign(xo + 1e-30), xo)
    yr = np.where(zo < 0, (1 - np.abs(xo)) * np.sign(yo + 1e-30), yo)
    out = np.stack([xr, yr, zo], 1)
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def reconstruct(st, ticks):
    """{tick: dict a [P, R, T], tau [P], k_t, k_r [P, 3]} at the given ticks."""
    ticks = np.asarray(ticks, np.int64)
    res = {int(t): {"a": [], "tau": [], "k_t": [], "k_r": []} for t in ticks}
    kc, kt_ = st["kn_chain"], st["kn_tick"]
    order = np.lexsort((kt_, kc))
    kc, kt_ = kc[order], kt_[order]
    A, TAU, FD, KT, KR = (st[k][order] for k in ("kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr"))
    for c, t_on, t_off in st["iv"]:
        lo = np.searchsorted(kc, c); hi = np.searchsorted(kc, c, side="right")
        m = (kt_[lo:hi] >= t_on) & (kt_[lo:hi] <= t_off)
        ki = np.arange(lo, hi)[m]
        tin = ticks[(ticks >= t_on) & (ticks <= t_off)]
        if not len(tin) or not len(ki):
            continue
        kt = kt_[ki]
        seg = np.clip(np.searchsorted(kt, tin, side="right") - 1, 0, max(len(kt) - 2, 0))
        for sgi in np.unique(seg):
            tt = tin[seg == sgi]
            i0 = ki[sgi]; i1 = ki[min(sgi + 1, len(ki) - 1)]
            if i0 == i1:
                a = np.repeat(A[i0][None], len(tt), 0); tau = TAU[i0] - FD[i0] * (tt - kt_[i0]) * 1e-3 / FC
                ktv = np.repeat(KT[i0][None], len(tt), 0); krv = np.repeat(KR[i0][None], len(tt), 0)
            else:
                y0 = {"a": A[i0], "tau": TAU[i0], "fd": FD[i0], "kt": KT[i0], "kr": KR[i0]}
                y1 = {"a": A[i1], "tau": TAU[i1], "fd": FD[i1], "kt": KT[i1], "kr": KR[i1]}
                a, tau, ktv, krv = _interp_seg(kt_[i0], kt_[i1], y0, y1, tt)
            for j, t in enumerate(tt):
                r = res[int(t)]
                r["a"].append(a[j]); r["tau"].append(tau[j]); r["k_t"].append(ktv[j]); r["k_r"].append(krv[j])
    return res


def size_bytes(st, depth: int, ports: int) -> int:
    """Stored size: chain table (types, object ids, primitives, local edge), intervals, quantised knots."""
    chains = len(st["chain"]) * (depth * (1 + 2 + 4) + 1 + 4)
    iv = len(st["iv"]) * (4 + 4 + 4)
    kn = len(st["kn_tick"]) * (4 + 4 + ports * 4 + 4 + 2 + 8)
    return int(chains + iv + kn)


FORMAT = "campus_rt.trackstore/1"


def encode(st, tau_ref: float, meta: dict | None = None) -> dict:
    """Integer arrays of the stored form (what a file holds); decode() inverts it up to the stated precision.

    Coefficients: 16-bit log-magnitude with code 0 reserved for an exact zero, 16-bit phase. Delays: int64 steps of
    TAU_STEP from tau_ref. Doppler: int32 steps of FD_STEP. Directions: octahedral, 2 x int16. Knots sorted by chain,
    then tick."""
    out = {"format": np.array(FORMAT), "tau_ref": np.array(float(tau_ref)),
           "chain": st["chain"].astype(np.int64), "iv": st["iv"].astype(np.int64)}
    if meta:
        out["meta"] = np.array(__import__("json").dumps(meta))
    if len(st["kn_a"]):
        o = np.lexsort((st["kn_tick"], st["kn_chain"]))
        st = {**st, **{k: st[k][o] for k in ("kn_chain", "kn_tick", "kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr")}}
        a = st["kn_a"]; m = np.abs(a); lm = np.log10(np.maximum(m, 1e-30))
        code = np.round((np.clip(lm, -30, 2) + 30) / 32 * 65534).astype(np.int64) + 1
        out["kn_chain"] = st["kn_chain"].astype(np.int64)
        out["kn_tick"] = st["kn_tick"].astype(np.int64)
        out["kn_lm"] = np.where(m > 0, code, 0).astype(np.uint16)
        out["kn_ph"] = (np.round(np.angle(a) / (2 * np.pi) * 65536).astype(np.int64) % 65536).astype(np.uint16)
        out["kn_tau"] = np.round((st["kn_tau"] - tau_ref) / TAU_STEP).astype(np.int64)
        out["kn_fd"] = np.round(st["kn_fd"] / FD_STEP).astype(np.int32)
        for k in ("kn_kt", "kn_kr"):
            v = st[k] / np.maximum(np.abs(st[k]).sum(1, keepdims=True), 1e-30)
            x, y, z = v[:, 0], v[:, 1], v[:, 2]
            neg = z < 0
            xo = np.where(neg, (1 - np.abs(y)) * np.sign(x + 1e-30), x); yo = np.where(neg, (1 - np.abs(x)) * np.sign(y + 1e-30), y)
            out[k] = np.round(np.stack([xo, yo], 1) * 32767).astype(np.int16)
    return out


_LUT = {}


def _luts():
    """Magnitude, cos and sin of every 16-bit code, computed by the same expressions as before the tables (2026-12-20),
    so decode() returns the same values bit for bit, about four times faster."""
    if not _LUT:
        lm = np.arange(65536, dtype=np.int64)
        _LUT["mag"] = np.where(lm > 0, 10 ** ((lm - 1) / 65534 * 32 - 30), 0.0)
        ph = np.where(lm >= 32768, lm - 65536, lm) / 65536 * 2 * np.pi
        e = np.exp(1j * ph)
        _LUT["cos"], _LUT["sin"] = e.real.copy(), e.imag.copy()
    return _LUT


def decode(enc: dict) -> dict:
    """Store dict (as build() returns, quantised) from encode()'s arrays."""
    st = {"chain": np.asarray(enc["chain"], np.int64), "iv": np.asarray(enc["iv"], np.int64).reshape(-1, 3)}
    if "kn_lm" not in enc:
        st.update(kn_chain=np.zeros(0, np.int64), kn_tick=np.zeros(0, np.int64), kn_a=np.zeros(0), kn_tau=np.zeros(0),
                  kn_fd=np.zeros(0), kn_kt=np.zeros((0, 3)), kn_kr=np.zeros((0, 3)))
        return st
    tau_ref = float(enc["tau_ref"])
    L = _luts()
    lm = np.asarray(enc["kn_lm"]).astype(np.int64)
    ph = np.asarray(enc["kn_ph"]).astype(np.int64) % 65536
    mag = L["mag"][lm]
    a = np.empty(lm.shape, np.complex128)
    a.real = mag * L["cos"][ph]; a.imag = mag * L["sin"][ph]
    st["kn_a"] = a
    st["kn_chain"] = np.asarray(enc["kn_chain"], np.int64); st["kn_tick"] = np.asarray(enc["kn_tick"], np.int64)
    st["kn_tau"] = np.asarray(enc["kn_tau"], np.int64) * TAU_STEP + tau_ref
    st["kn_fd"] = np.asarray(enc["kn_fd"], np.int64) * FD_STEP
    for k in ("kn_kt", "kn_kr"):
        q = np.asarray(enc[k], np.float64) / 32767
        xo, yo = q[:, 0], q[:, 1]
        zo = 1 - np.abs(xo) - np.abs(yo)
        xr = np.where(zo < 0, (1 - np.abs(yo)) * np.sign(xo + 1e-30), xo)
        yr = np.where(zo < 0, (1 - np.abs(xo)) * np.sign(yo + 1e-30), yo)
        v = np.stack([xr, yr, zo], 1)
        st[k] = v / np.linalg.norm(v, axis=1, keepdims=True)
    return st


_DELTA = ("kn_chain", "kn_tick", "kn_lm", "kn_ph", "kn_tau", "kn_fd", "kn_kt", "kn_kr")


def delta_encode(enc: dict) -> dict:
    """Knot fields as differences along each chain (the first knot of a chain keeps its value); chain and tick codes
    as differences along the whole list. Wrapping fields (phase) are differenced modulo 2^16."""
    if "kn_lm" not in enc:
        return dict(enc)
    out = dict(enc)
    c = np.asarray(enc["kn_chain"], np.int64)
    first = np.r_[True, c[1:] != c[:-1]]
    for k in ("kn_lm", "kn_ph", "kn_tau", "kn_fd", "kn_kt", "kn_kr"):
        v = np.asarray(enc[k]).astype(np.int64)
        d = np.diff(v, axis=0, prepend=v[:1] * 0)
        d[first] = v[first]
        if k == "kn_ph":
            d = ((d + 32768) % 65536) - 32768                       # signed 16-bit step
        out[k] = d
    out["kn_chain"] = np.diff(c, prepend=0); out["kn_tick"] = np.diff(np.asarray(enc["kn_tick"], np.int64), prepend=0)
    out["delta"] = np.array(1)
    return out


def delta_decode(dl: dict) -> dict:
    if "delta" not in dl:
        return dict(dl)
    out = {k: v for k, v in dl.items() if k != "delta"}
    c = np.cumsum(np.asarray(dl["kn_chain"], np.int64)); out["kn_chain"] = c
    out["kn_tick"] = np.cumsum(np.asarray(dl["kn_tick"], np.int64))
    first = np.r_[True, c[1:] != c[:-1]]
    seg = np.cumsum(first) - 1
    for k in ("kn_lm", "kn_ph", "kn_tau", "kn_fd", "kn_kt", "kn_kr"):
        d = np.asarray(dl[k], np.int64)
        cs = np.cumsum(d, axis=0)
        starts = np.nonzero(first)[0]
        base = cs[starts] - d[starts]
        v = cs - base[seg]
        if k == "kn_ph":
            v = v % 65536
        out[k] = v
    return out


def compressed_bytes(enc: dict) -> int:
    """Size of the arrays in a compressed .npz, integers narrowed to the smallest type that holds them."""
    import io
    b = io.BytesIO()
    np.savez_compressed(b, **{k: _narrow(v) for k, v in enc.items()})
    return len(b.getvalue())


def _narrow(v):
    v = np.asarray(v)
    if v.dtype.kind not in "iu" or v.size == 0:
        return v
    lo, hi = int(v.min()), int(v.max())
    for t in (np.int8, np.int16, np.int32, np.int64):
        if np.iinfo(t).min <= lo and hi <= np.iinfo(t).max:
            return v.astype(t)
    return v
