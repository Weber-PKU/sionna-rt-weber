"""Solve paths of a finished moving run again, from nothing but the run's own folder (needs a GPU and this fork's engine).

A run keeps its scene, its world and the chain of every path, so any time can be solved again: to check the store (check.py),
and to compute the diffuse pass, which is too large to be stored at every step (channel.py).

    Resolver        the paths of given chains at a time
    DiffuseSolver   the diffuse paths of links at a time, for a station antenna of any polarisation
"""
from __future__ import annotations

from functools import cached_property

import numpy as np

from .devices import ArraySpec
from .run import DIFFUSE_PASS, Paths, Ports
from .solved import SolvedSet, timing
from .tracing import TraceConfig


class Resolver:
    """The scene and the moving bodies of a run, rebuilt from its folder, with everything that weakens a path (Stage.modifiers)."""

    def __init__(self, run):
        from sionna.rt.sim.engine.stage import Stage
        self.run, self.stage, self._table = run, Stage.of_run(run.store), {}

    @cached_property
    def transmitting(self) -> frozenset:
        """Live ids of the objects that paths of the third pass may go through, as the run's job named their materials."""
        from sionna.rt.sim.propagation.transmission import objects_of
        return frozenset(objects_of(self.stage.scene, self.stage.bodies, self.run.info["pass3"]["transmit_entries"], self.run.info["library_version"]))

    def table(self, station: str, number: int) -> tuple[dict, SolvedSet]:
        """Chain table of a station and pass with the object ids of this process, and which of its chains are solved when.
        Those of one station are kept."""
        if next(iter(self._table), (station,))[0] != station:
            self._table = {}
        if (station, number) not in self._table:
            stored = self.run.store.chains(station, number)
            live = {**stored, "ue": stored["ue"].astype(np.int64), "objects": self.stage.ids.live(stored["objects"])}
            self._table[station, number] = live, SolvedSet(stored, timing(self.run.info))
        return self._table[station, number]

    def solve(self, station: str, number: int, chains: np.ndarray, t) -> dict:
        """The given chains (rows of the table) of pass 1 or 3 of a station at t ms, solved as the run did: arrays with one row
        per path, chain, a, tau, fd, k_t, k_r."""
        from sionna.rt.sim.engine.passes import TracePass
        from sionna.rt.sim.engine.solve import solve_chains
        settings = {k: v for k, v in self.run.info[f"pass{number}"].items() if k in TraceConfig.__dataclass_fields__}
        trace = TracePass(number, TraceConfig(**settings), transmitting=self.transmitting if number == 3 else frozenset())
        self.stage.stations, table = [self.run.stations[station]], self.table(station, number)[0]
        return solve_chains(self.stage, trace, [table], [chains], t)[0]

    def solve_diffuse(self, station: str, chains: np.ndarray, t, ports: ArraySpec, orientation=None) -> dict:
        """The given diffuse chains of a station at t ms, for isotropic station ports of the given polarisation and orientation (by
        default the station's own). The scatterers are geometry, so any polarisation can be solved; it must be the one that is
        used, because diffuse scattering is not linear in it (LESSONS 16)."""
        from sionna.rt.sim.engine.diffuse import solve_diffuse
        table = self.table(station, DIFFUSE_PASS)[0]
        return solve_diffuse(self.stage, self.run.stations[station], ports, table, chains, t, int(table["samples_per_src"]), orientation=orientation)


class DiffuseSolver:
    """The diffuse paths of a run's links at any solved time, for isotropic station ports of any linear polarisation."""

    def __init__(self, run, keep=None):
        """keep: function (types, objects) -> mask of the paths wanted, or None for all."""
        self.keep, self.resolver, self._wanted, self._chains = keep, Resolver(run), {}, {}

    @staticmethod
    def ports(polarization: str, orientation) -> Ports:
        return Ports(ArraySpec(pattern="iso", polarization=polarization), np.asarray(orientation, float))

    def _chosen(self, station: str, stored: dict) -> np.ndarray:
        """Mask of the wanted chains of a station."""
        if station not in self._wanted:
            mask = self.keep(stored["types"], stored["objects"]) if self.keep else None
            self._wanted = {station: np.ones(len(stored["ue"]), bool) if mask is None else mask}
        return self._wanted[station]

    def paths(self, station: str, links: list, t, polarization: str, orientation) -> dict:
        """link id -> Paths at the time t (ms), for links whose users are present then."""
        if station not in self._chains:                                         # of one station at a time, for all kinds and times
            self._chains = {station: self.resolver.run.store.chains(station, DIFFUSE_PASS)}
        stored, solved = self._chains[station], self.resolver.table(station, DIFFUSE_PASS)[1]
        chains = np.nonzero(solved.diffuse_at(t) & self._chosen(station, stored) & np.isin(stored["ue"], [l["ue"] for l in links]))[0]
        r = self.resolver.solve_diffuse(station, chains, t, self.ports(polarization, orientation).station, orientation)
        c = r["chain"]
        found = Paths(r["a"], r["tau"], r["fd"], r["k_t"], r["k_r"], stored["types"][c], stored["objects"][c], chain=c, number=np.full(len(c), DIFFUSE_PASS))
        return {l["id"]: found.keep(stored["ue"][c] == l["ue"]) for l in links}
