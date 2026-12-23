"""Which paths a preview of a moving run keeps: enough to look at, not all."""
from __future__ import annotations

import numpy as np

COUNTED_SHARES = (0.999, 0.9995, 0.9999)       # the monitor says how many diffuse paths these shares would need


def strongest(link: np.ndarray, a: np.ndarray, count: int) -> tuple[np.ndarray, dict[int, float]]:
    """(rows of the `count` strongest paths of every link, {link: share of its power that they hold})."""
    power = (np.abs(a) ** 2).sum((1, 2))
    keep, share = [np.zeros(0, np.int64)], {}
    for l in np.unique(link):
        rows = _by_power(link, power, l)
        keep.append(rows[:count])
        share[int(l)] = float(power[rows[:count]].sum() / max(power[rows].sum(), 1e-300))
    return np.sort(np.concatenate(keep)), share


def enough_diffuse(link: np.ndarray, a: np.ndarray, others: list, share: float, least: int, most: int):
    """Of every link its strongest diffuse paths, until what is left out is at most 1 - share of the power of the link,
    all passes together, but between `least` and `most` paths. others: (link, a) of the other passes.

    Power is counted per station port: with one port the V port of the other passes, with two the mean of both.
    Returns (rows, {link: share of the diffuse power kept}, {paths, need}: how many paths there are, and how many some
    other shares would need)."""
    ports = a.shape[2]
    power, total = (np.abs(a) ** 2).sum((1, 2)) / ports, {}
    for other, b in others:
        weight = (np.abs(b[:, :, :ports]) ** 2).sum((1, 2)) / ports
        for l in np.unique(other):
            total[int(l)] = total.get(int(l), 0.0) + float(weight[other == l].sum())
    keep, kept_share, need = [], {}, {}
    for l in np.unique(link).tolist():
        rows = _by_power(link, power, l)
        left_out = np.cumsum(power[rows][::-1])[::-1]                 # power of the paths from this one on
        whole = total.get(l, 0.0) + float(left_out[0])

        def needed(wanted: float) -> int:
            enough = np.nonzero(left_out <= (1 - wanted) * whole)[0]
            return int(enough[0]) if len(enough) else len(rows)
        count = min(max(needed(share), least), most, len(rows))
        keep.append(rows[:count])
        kept_share[l] = float(power[rows[:count]].sum() / max(power[rows].sum(), 1e-300))
        need[l] = {str(s): needed(s) for s in COUNTED_SHARES}
    paths = dict(zip(*(x.tolist() for x in np.unique(link, return_counts=True))))
    return np.sort(np.concatenate(keep)), kept_share, {"paths": paths, "need": need}


def _by_power(link: np.ndarray, power: np.ndarray, l: int) -> np.ndarray:
    """The rows of a link, strongest first."""
    rows = np.nonzero(link == l)[0]
    return rows[np.argsort(-power[rows])]
