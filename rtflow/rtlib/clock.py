"""Time inside a tracked run. Times are ms of the world, whole or not; paths are solved every `solve_ms`, a whole number of
microseconds that divides the discovery interval. The store counts solving steps: step k is the time k * solve_ms, so in
a run solved every 1 ms (all runs before format /5) step and ms are the same number."""
from __future__ import annotations


def solve_us(time: dict) -> int:
    """The solving interval of a run's `time` record, in microseconds."""
    return int(round(1000 * float(time.get("solve_ms", 1))))


def ms_of(k: int, us: int):
    """The time of step k in ms: an int when whole, else a float."""
    n = int(k) * us
    return n // 1000 if n % 1000 == 0 else n / 1000


def step_of(t_ms, us: int) -> int:
    """The step at time t_ms; ValueError when no solution is stored there."""
    k = int(round(float(t_ms) * 1000 / us))
    if abs(k * us - float(t_ms) * 1000) > 1e-3:
        raise ValueError(f"{t_ms} ms lies between two solutions, which are {us / 1000:g} ms apart")
    return k
