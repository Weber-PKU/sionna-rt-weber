"""Channels of the links of a run: paths are read at the times asked for and given to synth in pieces that fit in memory.

Run.channel() uses this for one link, export.py for whole runs, so both give the same numbers.

    prb_centres(), rbg_centres(), grid()   where in the band the channel is computed
    Antennas            the antennas and the delay reference of a channel
    diffuse_mismatch()  whether the stored diffuse paths of a station hold for an antenna
    Channels            the channels of links at times
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .devices import C0, ArraySpec
from .synth import synthesize_rows

PIECE_BYTES = 2.5e8                    # per-path gains held in one synthesis call


# ------------------------------------------------------------------------------------------------ frequencies
def prb_centres(num_prb: int, scs_hz: float) -> np.ndarray:
    """Centre of every physical resource block, in Hz from the carrier."""
    return (-num_prb * 12 / 2 + 12 * np.arange(num_prb) + 5.5) * scs_hz


def rbg_centres(num_prb: int, scs_hz: float, rbg_size: int) -> np.ndarray:
    """Centre of every group of rbg_size resource blocks (the last may be smaller), in Hz from the carrier."""
    prb = prb_centres(num_prb, scs_hz)
    return np.array([prb[g:g + rbg_size].mean() for g in range(0, num_prb, rbg_size)])


def grid(system: dict, freq) -> np.ndarray:
    """Frequencies in Hz from the carrier: "rbg" or "prb" for the centres of a run's own grid, or the numbers given."""
    if not isinstance(freq, str):
        return np.atleast_1d(np.asarray(freq, float))
    if freq == "rbg":
        return rbg_centres(system["num_prb"], system["scs_hz"], system["rbg_size"])
    if freq == "prb":
        return prb_centres(system["num_prb"], system["scs_hz"])
    raise ValueError(f"freq must be rbg, prb or frequencies in Hz, not {freq!r}")


# ------------------------------------------------------------------------------------------------ antennas
TAU_REFS = ("absolute", "los")          # from where delays count: the station sends at time 0, or the wave on the straight line arrives then


@dataclass
class Antennas:
    """The antennas of a channel. An orientation of None is the station's or the user's own at each time."""
    station: ArraySpec
    user: ArraySpec
    station_orientation: np.ndarray | None = None      # yaw, pitch, roll in rad
    user_orientation: np.ndarray | None = None
    tau_ref: str = "absolute"                          # or "los": delays count from the straight distance

    def __post_init__(self):
        if self.tau_ref not in TAU_REFS:
            raise ValueError(f"tau_ref must be {' or '.join(TAU_REFS)}, not {self.tau_ref!r}")


def diffuse_mismatch(station: dict, antenna: ArraySpec, orientation) -> str | None:
    """Why the stored diffuse paths of a station (its record in stations.json) do not hold for an antenna, None if they do.
    Diffuse scattering is not linear in the polarisation of the incident field (LESSONS 16)."""
    traced = (station["traced_ports"].get("pass2") or {}).get("polarization", "V")
    if antenna.polarization != traced:
        return f"the stored diffuse paths hold for a {traced}-polarised station only, not for {antenna.polarization}"
    if orientation is not None:
        turn = (np.asarray(orientation, float) - np.asarray(station["orientation"], float) + np.pi) % (2 * np.pi) - np.pi
        if np.abs(turn).max() > 1e-6:
            return "the stored diffuse paths hold for the station's own orientation only"
    return None


# ------------------------------------------------------------------------------------------------ channels
@dataclass
class LinkChannel:
    """One link at one time."""
    link: dict
    time: int                          # index into the times asked for
    speed: float                       # of the user, horizontal, m/s
    paths: dict = field(default_factory=dict)          # pass -> Paths
    H: np.ndarray | None = None        # complex64 [frequency, user port, station port]


class Channels:
    """The channels of a run's links for given antennas and frequencies.

    passes        the passes that make the channel (None: every one the run holds)
    full_diffuse  a moving run keeps its strongest diffuse paths only; True solves all of them again at every time (on a GPU)
    keep          function (types, objects) -> mask of the paths to use, or None for all
    device        as in synth
    """

    def __init__(self, run, antennas: Antennas, freqs, passes=None, full_diffuse: bool = False, keep=None, device: str = "numpy"):
        self.run, self.antennas, self.freqs, self.keep, self.device = run, antennas, np.asarray(freqs, float), keep, device
        self.passes = [n for n in run.passes if passes is None or n in passes]
        self.shape = (len(self.freqs), antennas.user.num_slants, antennas.station.num_ports)
        self.carrier_hz = float(run.info["frequency_hz"])
        self.solver = None
        if full_diffuse and run.moving and 2 in self.passes:
            from .resolve import DiffuseSolver
            self.solver = DiffuseSolver(run, ArraySpec(pattern="iso", polarization=antennas.station.polarization), keep)

    def at(self, station: str, links: list, times: list, channels: bool = True) -> list[LinkChannel]:
        """The links of one station at the given times (ms), in order of time; a link whose user is absent is left out.
        channels=False reads the paths only."""
        found, where = [], []
        for i, t in enumerate(times):
            users = self.run.users(t, station)
            here = [l for l in links if l["ue"] in users.ids]
            self.run.prepare(here, t)
            diffuse = self._diffuse(station, here, t)
            for l in here:
                u = users.row(l["ue"])
                paths = {n: self._kept(self.run.read(l["id"], t, n)) for n in self.passes if n != 2}
                if l["id"] in diffuse:
                    paths[2] = diffuse[l["id"]]
                found.append(LinkChannel(l, i, float(np.hypot(*users.velocity[u][:2])), paths))
                where.append((users.position[u], users.orientation[u]))
        if channels and found:
            for c, h in zip(found, self._synthesize(station, found, where)):
                c.H = h
        return found

    def _kept(self, paths):
        mask = self.keep(paths.types, paths.objects) if self.keep else None
        return paths if mask is None else paths.keep(mask)

    def _diffuse(self, station: str, links: list, t) -> dict:
        """link id -> its diffuse paths at the time t."""
        if 2 not in self.passes:
            return {}
        if self.solver is not None:
            return self.solver.paths(station, links, t, self._orientation(station)) if links else {}
        why = diffuse_mismatch(self.run.stations[station], self.antennas.station, self.antennas.station_orientation)
        if why:
            raise ValueError(why)
        return {l["id"]: self._kept(self.run.read(l["id"], t, 2)) for l in links}

    def _orientation(self, station: str) -> np.ndarray:
        own = self.antennas.station_orientation
        return np.asarray(self.run.stations[station]["orientation"], float) if own is None else own

    def _synthesize(self, station: str, found: list, where: list) -> np.ndarray:
        """H [n, frequency, user port, station port] of the found links: the sum over the passes."""
        own, A = self.run.stations[station], self.antennas
        user_orientation = np.array([o if A.user_orientation is None else A.user_orientation for _, o in where])
        tau_ref = np.array([0.0 if A.tau_ref == "absolute" else np.linalg.norm(np.asarray(own["position"]) - p) / C0 for p, _ in where])
        H = np.zeros((len(found), len(self.freqs), self.shape[1] * self.shape[2]), np.complex64)
        for n in sorted({n for c in found for n in c.paths}):
            ports = self.solver.ports(self._orientation(station)) if n == 2 and self.solver is not None else self.run.ports(station, n)
            lists = [c.paths.get(n) for c in found]
            for i, j, row, p in _pieces(lists, max(1, int(PIECE_BYTES // (16 * H.shape[2])))):
                h = synthesize_rows(row, p["a"], p["tau"], np.zeros(len(row)), p["k_t"], p["k_r"], j - i, frequency_hz=self.carrier_hz,
                                    traced_tx=ports.station, traced_tx_orientation=ports.orientation, traced_rx=ports.user,
                                    bs_array=A.station, bs_orientation=self._orientation(station), ue_element=A.user,
                                    ue_orientations=user_orientation[i:j], freqs_bb=self.freqs, tau_ref=tau_ref[i:j], device=self.device)
                H[i:j] += (h if isinstance(h, np.ndarray) else h.cpu().numpy())[:, 0]
        return H.reshape(len(found), *self.shape)


def _pieces(lists: list, most: int):
    """Path tables grouped, and cut where one is long, so that a group holds at most about `most` paths:
    (first table, last + 1, table of each row counted from the first, columns)."""
    count = np.array([0 if p is None else len(p) for p in lists])
    i = 0
    while i < len(lists):
        j = i + 1
        while j < len(lists) and count[i:j + 1].sum() <= most:
            j += 1
        for start in range(0, int(count[i:j].max()), most):
            cut = slice(start, start + most)
            some = [k for k in range(i, j) if count[k] > start]
            columns = {f: np.concatenate([getattr(lists[k], f)[cut] for k in some]) for f in ("a", "tau", "k_t", "k_r")}
            yield i, j, np.repeat(np.array(some) - i, [min(count[k] - start, most) for k in some]), columns
        i = j
