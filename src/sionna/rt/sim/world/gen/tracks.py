"""Tracks: the motion of one body while it is present, sampled every STEP_MS from its first instant on.

A track is {position [n, 3] m, velocity [n, 3] m/s, yaw [n] rad, yaw_rate [n] rad/s}, always on the ground (z = 0).
"""
from __future__ import annotations

import numpy as np
from scipy.interpolate import CubicHermiteSpline, PchipInterpolator

from ..generated import DT, STEP_MS


def straight(start, direction, speed: float, duration_ms: int) -> dict:
    """Constant velocity from `start` [x, y] along the unit vector `direction`, facing that way."""
    t = np.arange(duration_ms // STEP_MS + 1) * DT
    vx, vy = np.array(direction) * speed
    position = np.column_stack([start[0] + vx * t, start[1] + vy * t, np.zeros_like(t)])
    return dict(position=position, velocity=np.broadcast_to([vx, vy, 0.0], position.shape),
                yaw=np.full_like(t, np.arctan2(direction[1], direction[0])), yaw_rate=np.zeros_like(t))


def through_waypoints(waypoints, active_ms: int) -> dict:
    """waypoints: rows of ms since the body appeared, x, y, speed [m/s], yaw [degrees from +x toward +y]. One row stands
    still. Position follows a cubic with these velocities (choose speeds that fit the distances, or it overshoots), and
    yaw a monotone cubic."""
    points = np.asarray(waypoints, float)
    if len(points) == 1:
        if points[0, 3]:
            raise ValueError("a moving body needs at least two waypoints")
        points = np.vstack([points, points])
        points[-1, 0] = active_ms
    t, _, _, speed, yaw = points.T
    if t[0] != 0 or t[-1] != active_ms or (t % STEP_MS).any() or (speed < 0).any():
        raise ValueError(f"waypoints must span the time the body is present, in steps of {STEP_MS} ms, with speeds of at least 0")
    yaw = np.unwrap(np.deg2rad(yaw))
    heading = np.column_stack([np.cos(yaw), np.sin(yaw)])
    xy = CubicHermiteSpline(t / 1000, points[:, 1:3], heading * speed[:, None])
    turn = PchipInterpolator(t / 1000, yaw)
    at = np.arange(0, active_ms + 1, STEP_MS) / 1000
    return dict(position=np.column_stack([xy(at), np.zeros_like(at)]), velocity=np.column_stack([xy(at, 1), np.zeros_like(at)]),
                yaw=turn(at), yaw_rate=turn(at, 1))


def then_turn(track: dict, angle: float, turn_ms: int, speed: float) -> dict:
    """The track continued at `speed` by a turn through `angle`. The yaw rate starts and ends at zero."""
    u = np.arange(0, turn_ms + 1, STEP_MS) / turn_ms
    yaw = track["yaw"][-1] + angle * u ** 2 * (3 - 2 * u)
    velocity = speed * np.column_stack([np.cos(yaw), np.sin(yaw), np.zeros_like(yaw)])
    moved = np.cumsum(0.5 * DT * (velocity[:-1] + velocity[1:]), axis=0)
    return dict(position=np.vstack([track["position"], track["position"][-1] + moved]),
                velocity=np.vstack([track["velocity"], velocity[1:]]), yaw=np.r_[track["yaw"], yaw[1:]],
                yaw_rate=np.r_[track["yaw_rate"], (angle * 6 * u * (1 - u) * 1000 / turn_ms)[1:]])
