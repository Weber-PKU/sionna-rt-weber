"""Which chains of a moving run were solved at a time: the rules of the run format, from the chain tables alone.

Rays look for paths every discovery_ms, lookahead_ms ahead of solving, and a chain stays in use for keep_ms after the last
launch that found it. So at the time t the solved chains are those that some launch in [t - keep_ms, D] found, D being the
first launch at or after t + lookahead_ms (or the last of the run).

The diffuse pass has two kinds of chains. On still surfaces, whatever the launch, the same scatterers are hit again: these
follow the rule above, and are first used keep_ms before they were first found. A moving body is hit by other rays at every
launch, so a chain on a body is used only if the launch at or just before t found it.
"""
from __future__ import annotations

import math

import numpy as np

TIMES = ("start_ms", "stop_ms", "block_ms", "preview_ms", "discovery_ms", "lookahead_ms", "keep_ms", "diffuse_discovery_ms")


def timing(info: dict) -> dict:
    """The times and spacings of a run (its run.json) in ms. Early runs left two of them out."""
    t = {"lookahead_ms": info["time"]["discovery_ms"], "diffuse_discovery_ms": 20, **info["time"]}
    return {k: int(t[k]) for k in TIMES}


class FoundIn:
    """Answers, for every chain of a table at once, whether a launch in [lo, hi] found it. Times are mostly asked for in
    order, so a position per chain is kept and moved forward; going back costs one search."""

    def __init__(self, table: dict):
        start = np.asarray(table["found_indptr"], np.int64)
        self.time, self.end = np.asarray(table["found_ticks"], np.int64), start[1:]
        self.chain = np.arange(len(start) - 1, dtype=np.int64)
        self.key = (np.repeat(self.chain, np.diff(start)) << 32) + self.time                    # chain, then time
        if (self.key[1:] < self.key[:-1]).any():
            self.key.sort()                              # a run stores them in order; sorting its 1e8 entries again would take 10 s
        self.at, self.lo = None, None

    def __call__(self, lo: float, hi: float) -> np.ndarray:
        lo, hi = math.ceil(lo), math.floor(hi)
        if self.at is None or lo < self.lo:
            self.at = np.searchsorted(self.key, (self.chain << 32) + lo)
        else:
            self._forward(lo)
        self.lo = lo
        left, found = self.at < self.end, np.zeros(len(self.chain), bool)
        found[left] = self.time[self.at[left]] <= hi
        return found

    def _forward(self, lo: int):
        """Move every chain to its first launch at or after lo."""
        chain = np.nonzero(self.at < self.end)[0]
        while len(chain):
            chain = chain[self.time[self.at[chain]] < lo]
            self.at[chain] += 1
            chain = chain[self.at[chain] < self.end[chain]]


class SolvedSet:
    """The rules for one chain table (trackrun.save_chains) of a run with the given timing()."""

    def __init__(self, table: dict, timing: dict):
        self.table, self.time = table, timing
        self.recent = FoundIn(table)
        self.latest = FoundIn(table) if "dyn" in table else None                # asked for with diffuse chains only

    def at(self, t) -> np.ndarray:
        """Mask of the chains solved at the time t (ms)."""
        w = self.time
        ahead = math.ceil((t + w["lookahead_ms"] - w["start_ms"]) / w["discovery_ms"]) * w["discovery_ms"]
        return self.recent(t - w["keep_ms"], min(w["start_ms"] + ahead, w["stop_ms"]))

    def diffuse_at(self, t) -> np.ndarray:
        """Mask of the diffuse chains solved at the time t (ms)."""
        every = self.time["diffuse_discovery_ms"]
        launch = int(t // every) * every
        return self.at(t) & np.where(self.table["dyn"], self.latest(launch, launch), self.table["first_ms"] <= t + self.time["keep_ms"])
