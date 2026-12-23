"""Moving bodies that shade a path instead of cutting it: blockage model B of 3GPP TR 38.901 (clause 7.6.4.2, knife-edge
diffraction at the four edges of a screen), applied to ray-traced paths.

To the ray tracer a body is opaque: a path ends the moment the body's edge touches it. Here the paths are solved with the
bodies out of the scene, and every body near a path multiplies its coefficient by

    1 - (F_h1 + F_h2) (F_w1 + F_w2),   F = atan(+-(pi/2) sqrt((pi/lambda) (D1 + D2 - r))) / pi            (7.6-29, 7.6-30)

for each straight segment of the path, whose end points stand for transmitter and receiver. The screen stands upright at the
body's centre, square to the segment as seen from above. It has the body's own size: the width its footprint shows to the
segment, and its height (the clause's typical sizes are 0.3 x 1.7 m for a person, 4.8 x 1.4 m for a car). Signs: both plus
where the segment crosses the screen in that view, else minus for the nearer edge. Losses of several bodies multiply.

A user inside a car is a case of its own. The car is closed, so a path that ends inside it without touching it would have passed
through a wall: its factor is 0. Such a user is reached by the paths of the third pass, which touch the windows.

Limits: a path that reflects off a body is not covered (it is solved with the bodies in place and still ends abruptly), nor
is the diffuse pass. The clause gives a loss only, so the phase of the diffracted field is not modelled.
"""
from __future__ import annotations

import numpy as np

NEAR_M = 1e-3                 # a body whose centre lies this close to a segment's end, or beyond it, does not shade it
REACH_M = 8.0                 # a body farther than this from a segment takes less than 0.05 dB and is not looked at
CHUNK = 16_000_000            # segment-body pairs per step
CABIN_M = 2.5                 # a body longer than this is a vehicle, which people sit in
FLOOR = 1e-6                  # least factor of one body: its logarithm must be finite


# ------------------------------------------------------------------------------------------ what a run needs
def body_boxes(local: list, agent: np.ndarray, n: int) -> np.ndarray:
    """[n, 6]: x0, y0, z0, x1, y1, z1 of each body in its own frame (+x forward, +z up, origin on the ground at the
    footprint's centre). local: the vertices of each part; agent: the body each part belongs to."""
    box = np.tile([np.inf, np.inf, np.inf, -np.inf, -np.inf, -np.inf], (n, 1))
    for v, a in zip(local, agent):
        box[a, :3] = np.minimum(box[a, :3], v.min(0))
        box[a, 3:] = np.maximum(box[a, 3:], v.max(0))
    box[~np.isfinite(box).all(1)] = 0
    return box


def corners(tx: np.ndarray, rx: np.ndarray, points: np.ndarray, types: np.ndarray):
    """(corners [P, D + 2, 3], number of segments [P]) of solved paths: the station tx [3], the interaction points
    [P, D, 3] where types [P, D] is not 0, and the user rx [P, 3]."""
    P, D = types.shape
    n = (types != 0).sum(1)
    out = np.zeros((P, D + 2, 3))
    out[:, 0] = tx
    out[:, 1:D + 1] = np.where((types != 0)[..., None], points, 0)
    out[np.arange(P), n + 1] = rx
    return out, n + 1


# ------------------------------------------------------------------------------------------ the factor
def shading(points: np.ndarray, count: np.ndarray, position: np.ndarray, yaw: np.ndarray, box: np.ndarray, wavelength: float,
            device: str | None = None) -> np.ndarray:
    """Amplitude factor [P] of each path that touches no body, from 0 to about 1.1. points, count: corners(); position [A, 3], yaw [A], box
    [A, 6]: the bodies present. device: by default the graphics card if there is one."""
    import torch
    if len(points) == 0 or len(position) == 0:
        return np.ones(len(points))
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    start, end, path = segments(torch, points, count, device)
    body = _bodies(torch, position, yaw, box, device)
    log = torch.zeros(len(points), dtype=torch.float64, device=device)
    step = max(1, CHUNK // len(position))
    for i in range(0, len(start), step):
        s, b = _pairs_that_matter(torch, start[i:i + step], end[i:i + step], body)
        if len(s):
            f = _screen(torch, start[i + s], end[i + s], {k: v[b] for k, v in body.items()}, np.pi / wavelength)
            log.index_add_(0, path[i + s], f.clamp(min=FLOOR).log())
    return np.where(_ends_in_a_cabin(np.asarray(points, float)[np.arange(len(points)), count], position, yaw, box), 0, log.exp().cpu().numpy())


def _ends_in_a_cabin(end: np.ndarray, position, yaw, box) -> np.ndarray:
    """[P]: does the path end inside a vehicle?"""
    out = np.zeros(len(end), bool)
    for p, turn, b in zip(np.asarray(position, float), np.asarray(yaw, float), np.asarray(box, float)):
        if b[3] - b[0] > CABIN_M:
            d = end - p
            own = np.stack([np.cos(turn) * d[:, 0] + np.sin(turn) * d[:, 1], np.cos(turn) * d[:, 1] - np.sin(turn) * d[:, 0], d[:, 2]], 1)
            out |= ((own > b[:3]) & (own < b[3:])).all(1)
    return out


def segments(torch, points: np.ndarray, count: np.ndarray, device: str):
    """(start [M, 3], end [M, 3], path [M]) of the straight segments of all paths."""
    points = np.asarray(points, float)
    path, seg = np.nonzero(np.arange(points.shape[1] - 1)[None] < np.asarray(count)[:, None])
    return tuple(torch.as_tensor(x, device=device) for x in (points[path, seg], points[path, seg + 1], path))


def _bodies(torch, position, yaw, box, device: str) -> dict:
    """Of each body as it stands: x, y, the centre of its box from above; cos, sin of its yaw; hx, hy, half its length and
    width; z0, z1, its lower and upper edge."""
    position, yaw, box = (np.asarray(v, float) for v in (position, yaw, box))
    c, s = np.cos(yaw), np.sin(yaw)
    mx, my = (box[:, 0] + box[:, 3]) / 2, (box[:, 1] + box[:, 4]) / 2
    out = {"x": position[:, 0] + c * mx - s * my, "y": position[:, 1] + s * mx + c * my, "cos": c, "sin": s,
           "hx": (box[:, 3] - box[:, 0]) / 2, "hy": (box[:, 4] - box[:, 1]) / 2, "z0": position[:, 2] + box[:, 2],
           "z1": position[:, 2] + box[:, 5]}
    return {k: torch.as_tensor(v, device=device) for k, v in out.items()}


def _pairs_that_matter(torch, a, b, body: dict):
    """(segment, body) of the pairs where the body stands between the ends of the segment and within REACH_M of it, from
    above. Single precision is enough to choose, near the origin."""
    x0, y0 = float(body["x"].mean()), float(body["y"].mean())
    near = lambda v, o: (v - o).to(torch.float32)
    ax, ay, bx, by = near(a[:, :1], x0), near(a[:, 1:2], y0), near(b[:, :1], x0), near(b[:, 1:2], y0)
    r = torch.hypot(bx - ax, by - ay)
    ux, uy = (bx - ax) / r.clamp(min=1e-6), (by - ay) / r.clamp(min=1e-6)
    ox, oy = near(body["x"], x0) - ax, near(body["y"], y0) - ay
    along, off = ox * ux + oy * uy, (oy * ux - ox * uy).abs()
    reach = (body["hx"] + body["hy"]).to(torch.float32) + REACH_M
    return torch.nonzero((along > 0) & (along < r) & (off < reach), as_tuple=True)


def _screen(torch, a, b, body: dict, k: float):
    """The factor [M] of one body on one segment, pair by pair. k: pi / wavelength."""
    r = torch.linalg.norm(b[:, :2] - a[:, :2], dim=1)
    ux, uy = ((b[:, i] - a[:, i]) / r.clamp(min=1e-9) for i in (0, 1))
    ox, oy = body["x"] - a[:, 0], body["y"] - a[:, 1]
    s, off = ox * ux + oy * uy, oy * ux - ox * uy                          # along the segment, and to its left
    half = body["hx"] * (uy * body["cos"] - ux * body["sin"]).abs() + body["hy"] * (ux * body["cos"] + uy * body["sin"]).abs()
    width = _two_edges(torch, off - half, off + half, s, r - s, r, k)
    dz = b[:, 2] - a[:, 2]
    z = a[:, 2] + dz * s / r.clamp(min=1e-9)                               # height of the segment at the screen
    height = _two_edges(torch, body["z0"] - z, body["z1"] - z, s, r - s, torch.hypot(r, dz), k, dz * s / r.clamp(min=1e-9), dz * (r - s) / r.clamp(min=1e-9))
    between = (s > NEAR_M) & (s < r - NEAR_M)
    return torch.where(between, 1 - height * width, torch.ones_like(width))


def _two_edges(torch, e0, e1, s0, s1, r, k: float, d0=0.0, d1=0.0):
    """F_1 + F_2 of the edges at e0 < e1 from the segment. s0, s1: distances of the screen from both ends, seen from above;
    d0, d1: how far the segment rises towards the screen, and after it."""
    def edge(e):
        excess = torch.hypot(s0, e + d0) + torch.hypot(s1, e - d1) - r
        return torch.atan(np.pi / 2 * torch.sqrt(k * excess.clamp(min=0))) / np.pi
    f0, f1 = edge(e0), edge(e1)
    crossed = (e0 <= 0) & (e1 >= 0)
    return torch.where(crossed, f0 + f1, torch.where(e0.abs() < e1.abs(), f1 - f0, f0 - f1))
