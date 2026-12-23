"""When two rows are the same path. NumPy only.

One path can be found or solved more than once. A reflection point lies on the common edge of two triangles of a wall, or
has slid from one to the other. An edge is named from either of its faces. Two launches with other rays find the same wall.
The copies then agree but for rounding, and counting them all would count their power more than once.

    kind   = kind_of(user, types, objects)                what each path does, as one number
    first  = first_of_same(kind, tau, k_t, k_r, a)        for each path the first row that holds the same path
    once   = first == np.arange(len(first))               each path once

This is the one definition of "the same path" in the simulator. Triangles do not belong to it, because the copies of a path
often lie on different ones. Paths are compared with tolerances and not on a grid: on a grid, two values that differ by
rounding can fall into two cells.
"""
from __future__ import annotations

import numpy as np

# Measured on the first pass of a still scene (69,594 paths; all pairs of one user with the same types and objects): the 1,567
# pairs of copies differ by at most 2.3e-13 s, by 1.2e-4 in a component of a direction and by 1 % of the field. Then comes a
# gap: the next pair that agrees in the field differs by 1.4e-3 in the direction.
SAME_DELAY_S = 5e-13                      # 0.15 mm
SAME_DELAY = 4e-7                         # of the delay, which is more from 1.25 us on: single precision has steps of up to
                                          # 1.2e-7 of a value, and a delay is the sum of several rounded lengths
SAME_DIRECTION = 3e-4                     # per component of the unit vectors
SAME_FIELD = 0.01                         # of the stronger one: two edges that meet in a corner have other fields


def kind_of(user, types, objects) -> np.ndarray:
    """A hash [P] of what a path does: its user [P], and the type and object [P, D] of every interaction. Objects must have
    their stable ids where hashes are kept beyond this process."""
    user, types, objects = (np.asarray(x, np.int64) for x in (user, types, objects))
    return row_hash(np.column_stack([user, types, objects]))                       # column_stack also takes no path at all


def row_hash(rows: np.ndarray) -> np.ndarray:
    """A 64-bit hash [N] of every row of integers [N, k], the same in every process."""
    mix = np.random.default_rng(85).integers(1, 2 ** 63, rows.shape[1], dtype=np.uint64) | np.uint64(1)
    with np.errstate(over="ignore"):
        key = (rows.astype(np.uint64) * mix).sum(1, dtype=np.uint64)
        return key ^ (key >> np.uint64(29))


def first_of_same(kind, tau, k_t, k_r, a) -> np.ndarray:
    """For every path the first row that holds the same path, which is its own row if there is none before it. Two paths are
    the same if they agree in all of this:

    kind       [P]        equal
    tau        [P]        to SAME_DELAY_S, or to SAME_DELAY of the delay where that is more
    k_t, k_r   [P, 3]     to SAME_DIRECTION in every component
    a          [P, ...]   to SAME_FIELD of the largest entry of the two

    A copy of a copy is a copy as well."""
    kind, tau, k_t, k_r, a = (np.asarray(x) for x in (kind, tau, k_t, k_r, a))
    tau, a = tau.astype(np.float64), a.reshape(len(kind), int(np.prod(a.shape[1:])))
    size, order = np.abs(a).max(1, initial=0), np.lexsort([tau, kind])
    one, other = [], []
    at = np.arange(len(kind) - 1)                                # places in the order that still have a partner `step` further
    for step in range(1, len(kind)):
        i, j = order[at], order[at + step]
        near = (kind[i] == kind[j]) & (tau[j] - tau[i] <= np.maximum(SAME_DELAY_S, SAME_DELAY * tau[j]))
        at, i, j = at[near], i[near], j[near]                    # who has none here has none further on: the delays grow
        if not len(at):
            break
        same = ((np.abs(k_t[i] - k_t[j]).max(1) <= SAME_DIRECTION) & (np.abs(k_r[i] - k_r[j]).max(1) <= SAME_DIRECTION)
                & (np.abs(a[i] - a[j]).max(1, initial=0) <= SAME_FIELD * np.maximum(size[i], size[j])))
        one.append(i[same])
        other.append(j[same])
        at = at[at + step + 1 < len(kind)]
    return _first_of_linked(len(kind), np.concatenate(one or [order[:0]]), np.concatenate(other or [order[:0]]))


def _first_of_linked(n: int, one: np.ndarray, other: np.ndarray) -> np.ndarray:
    """For each of n rows the first row that it is linked to, directly or over others, by the pairs (one, other)."""
    first = np.arange(n)
    while True:
        low, new = np.minimum(first[one], first[other]), first.copy()
        np.minimum.at(new, one, low)
        np.minimum.at(new, other, low)
        if np.array_equal(new, first):
            return first
        first = new
