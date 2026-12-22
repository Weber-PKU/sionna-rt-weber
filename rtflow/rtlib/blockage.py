"""Moving bodies that shade a path instead of cutting it: blockage model B of 3GPP TR 38.901 (clause 7.6.4.2, knife-edge
diffraction at the four edges of a screen), applied to ray-traced paths.

Sionna treats a body as opaque: a path ends the moment the body's edge touches it. Here the paths are solved with the
bodies out of the scene, and every body near a path multiplies its coefficient by

    1 - (F_h1 + F_h2) (F_w1 + F_w2),   F = atan(+-(pi/2) sqrt((pi/lambda) (D1 + D2 - r))) / pi            (7.6-29, 7.6-30)

per straight segment of the path, with that segment's end points in place of transmitter and receiver. The screen stands
upright at the body's centre, square to the segment in the top view. Its size is the body's own: the width its footprint
box shows to the segment, and its height (the clause's typical sizes are 0.3 x 1.7 m for a person, 4.8 x 1.4 m for a car).
Signs: both plus where the segment crosses the screen in that view, else minus for the nearer edge. Losses of several
bodies multiply (their dB values add).

Limits: paths that reflect off a body are not covered (they are solved with the bodies in place and still end abruptly),
nor is the diffuse pass; the phase of the diffracted field is not modelled (the clause gives a loss only).
"""
from __future__ import annotations

import numpy as np

MODES = ("cut", "knife_edge")
NEAR_M = 1e-3                 # a body whose centre lies this close to a segment's end, or beyond it, does not shade it
REACH_M = 8.0                 # a body farther than this from a segment is not looked at: it would take less than 0.05 dB
CHUNK = 16_000_000            # segment-body pairs per step


def body_boxes(local: list, agent: np.ndarray, n: int) -> np.ndarray:
    """Per agent the box of its parts in its own frame, [n, 6]: x0, y0, z0, x1, y1, z1 (+x forward, +z up, origin on the
    ground at the footprint's centre). local: vertices of each part, agent: the agent of each part."""
    box = np.tile([np.inf, np.inf, np.inf, -np.inf, -np.inf, -np.inf], (n, 1))
    for v, a in zip(local, agent):
        box[a, :3] = np.minimum(box[a, :3], v.min(0)); box[a, 3:] = np.maximum(box[a, 3:], v.max(0))
    box[~np.isfinite(box).all(1)] = 0
    return box


def shading_of(agents, dyn_ids: dict, carrier_hz: float) -> dict | None:
    """What rtlib.track.solve_stations needs to shade paths: the bodies' live object ids and boxes (None without bodies)."""
    if agents is None:
        return None
    return {"touch": np.array(sorted(dyn_ids), np.int64), "wavelength": 299792458.0 / carrier_hz,
            "boxes": body_boxes(agents.local, agents.agent, int(agents.agent.max()) + 1)}


def _edges(torch, s, r, e0, e1, k):
    """F_1 + F_2 of a screen whose edges lie e0 and e1 (e0 < e1) from the segment, at distances s and r - s from its ends."""
    def term(e):
        excess = torch.hypot(s, e) + torch.hypot(r - s, e) - r
        return torch.atan(np.pi / 2 * torch.sqrt(k * excess.clamp(min=0))) / np.pi
    f0, f1 = term(e0), term(e1)
    crossed = (e0 <= 0) & (e1 >= 0)
    near0 = e0.abs() < e1.abs()
    return torch.where(crossed, f0 + f1, torch.where(near0, f1 - f0, f0 - f1))


def shading(points: np.ndarray, count: np.ndarray, position: np.ndarray, yaw: np.ndarray, box: np.ndarray, wavelength: float,
            device: str = "cuda") -> np.ndarray:
    """Amplitude factor [P] in [0, about 1.1] of each path. points [P, S + 1, 3]: the path's corners from the station to
    the user, of which the first count + 1 are used (count: its number of segments); position [A, 3], yaw [A] and box
    [A, 6] (body_boxes): the bodies present."""
    import torch
    P = len(points)
    if P == 0 or len(position) == 0:
        return np.ones(P)
    dt = torch.float64
    t = lambda x: torch.as_tensor(np.ascontiguousarray(x), dtype=dt, device=device)
    pts = np.asarray(points, float)
    row, seg = np.nonzero(np.arange(pts.shape[1] - 1)[None] < np.asarray(count)[:, None])
    a, b = t(pts[row, seg]), t(pts[row, seg + 1])
    pos, bx, c, s_ = t(position), t(box), t(np.cos(yaw)), t(np.sin(yaw))
    # screen centre, half sizes: the box's centre turned with the body
    mx, my = (bx[:, 0] + bx[:, 3]) / 2, (bx[:, 1] + bx[:, 4]) / 2
    cx, cy = pos[:, 0] + c * mx - s_ * my, pos[:, 1] + s_ * mx + c * my
    hx, hy = (bx[:, 3] - bx[:, 0]) / 2, (bx[:, 4] - bx[:, 1]) / 2
    z0, z1 = pos[:, 2] + bx[:, 2], pos[:, 2] + bx[:, 5]
    k = np.pi / wavelength
    log = torch.zeros(P, dtype=dt, device=device); row = torch.as_tensor(row, device=device)
    n = max(1, CHUNK // len(position)); f4 = torch.float32
    x0, y0 = float(pos[:, 0].mean()), float(pos[:, 1].mean())                                # near the origin, single precision is enough to choose
    bc = [v.to(f4) for v in (cx - x0, cy - y0, hx + hy)]
    for i in range(0, len(a), n):
        # first the pairs that can matter: the body between the ends of the segment and within REACH_M of it in the top view
        p, q = a[i:i + n, :2], b[i:i + n, :2]
        r = torch.linalg.norm(q - p, dim=1).to(f4)[:, None]; u = ((q - p).to(f4) / r.clamp(min=1e-6))
        ox, oy = bc[0] - (p[:, :1] - x0).to(f4), bc[1] - (p[:, 1:] - y0).to(f4)
        s = ox * u[:, :1] + oy * u[:, 1:]; off = (oy * u[:, :1] - ox * u[:, 1:]).abs()
        m, g = torch.nonzero((s > 0) & (s < r) & (off < bc[2] + REACH_M), as_tuple=True)
        if not len(m):
            continue
        p, q = a[i + m], b[i + m]
        d = q[:, :2] - p[:, :2]; r = torch.linalg.norm(d, dim=1); u = d / r.clamp(min=1e-9)[:, None]
        ox, oy = cx[g] - p[:, 0], cy[g] - p[:, 1]
        s = ox * u[:, 0] + oy * u[:, 1]                                                    # along the segment
        off = oy * u[:, 0] - ox * u[:, 1]                                                  # to its left
        half = hx[g] * (u[:, 1] * c[g] - u[:, 0] * s_[g]).abs() + hy[g] * (u[:, 0] * c[g] + u[:, 1] * s_[g]).abs()
        on = (s > NEAR_M) & (s < r - NEAR_M)
        fw = _edges(torch, s, r, off - half, off + half, k)
        dz = q[:, 2] - p[:, 2]; rs = torch.hypot(r, dz)
        zp = p[:, 2] + dz * s / r.clamp(min=1e-9)                                           # the segment's height at the screen

        def side(z):
            excess = torch.hypot(s, z - p[:, 2]) + torch.hypot(r - s, q[:, 2] - z) - rs
            return z - zp, torch.atan(np.pi / 2 * torch.sqrt(k * excess.clamp(min=0))) / np.pi
        e0, f0 = side(z0[g]); e1, f1 = side(z1[g])
        fh = torch.where((e0 <= 0) & (e1 >= 0), f0 + f1, torch.where(e0.abs() < e1.abs(), f1 - f0, f0 - f1))
        log.index_add_(0, row[i + m], torch.where(on, 1 - fh * fw, torch.ones_like(fw)).clamp(min=1e-6).log())
    return log.exp().cpu().numpy()


def corners(tx: np.ndarray, rx: np.ndarray, points: np.ndarray, types: np.ndarray):
    """(points [P, D + 2, 3], count [P]) for shading(): station, interaction points, user. tx [3]; rx [P, 3]; points
    [P, D, 3]; types [P, D] (0: no interaction)."""
    P, D = types.shape
    n = (types != 0).sum(1)
    out = np.zeros((P, D + 2, 3)); out[:, 0] = tx
    out[:, 1:D + 1] = np.where((types != 0)[..., None], points, 0)
    out[np.arange(P), n + 1] = rx
    return out, n + 1
