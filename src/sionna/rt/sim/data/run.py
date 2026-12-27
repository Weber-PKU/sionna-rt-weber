"""One way to read a run, of a still scene or of a moving one.

    run = Run.open("runs/my_run")
    run.links                      [{id, station, ue, ...}]
    run.times_ms                   the times at which paths are stored (a still scene: 0)
    run.paths(link=0, t_ms=1200)   every path of a link: coefficients, delay, Doppler shift, directions, types, points
    run.channel(link=0, t_ms=1200) the channel of the run's antennas, or of others, at any frequencies
    run.curves()                   power, spreads, Doppler shift, ... of every link over time (moving scenes, once checked)

A run traces up to three kinds of paths, its passes: 1 line of sight, reflections and diffraction; 2 diffuse scattering;
3 paths through thin objects. Each class below knows how one kind of run stores them (formats.py):

    StillRun      one instant, raw/<station>_pass<n>.npz
    MovingRun     every step of a time window (trackrun.py)
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from functools import cached_property, lru_cache
from pathlib import Path

import numpy as np

from . import clock
from .antenna import Antenna, check_array, three_numbers
from .devices import ISO_VH, ArraySpec, wavelength
from .files import with_extension
from .formats import MOVING, STILL
from .rawpaths import RawPaths
from .trackrun import TrackRun
from .users import Users, users_of_run

PASSES = (1, 2, 3)
DIFFUSE_PASS = 2
NOT_IDENTITY = ("host",)               # of run.json: may be taken out of a copy without making it another run


@dataclass
class Ports:
    """What a pass was traced with: the station's port or ports and their orientation, and the user's (upright)."""
    station: ArraySpec
    orientation: np.ndarray
    user: ArraySpec = ISO_VH


@dataclass
class Paths:
    """The paths of one link at one time, one row per path."""
    a: np.ndarray                      # complex [P, R, T]: from port T of the station to port R of the user, without the
                                       # phase of the delay
    tau: np.ndarray                    # [P] delay in s
    doppler: np.ndarray                # [P] Hz
    k_t: np.ndarray                    # [P, 3] direction of departure
    k_r: np.ndarray                    # [P, 3] from the user towards the incoming wave
    types: np.ndarray                  # [P, d] 0 none, 1 specular, 2 diffuse, 4 transmission, 8 diffraction
    objects: np.ndarray                # [P, d] keys of Run.objects, -1 none
    prims: np.ndarray | None = None    # [P, d] triangle hit, -1 none
    points: np.ndarray | None = None   # [P, d, 3] m; NaN for a path whose points were not kept, None if no path has any
    chain: np.ndarray | None = None    # [P] row of the path in the chain table (moving scenes)
    number: np.ndarray | None = None   # [P] the pass that found it

    def __len__(self):
        return len(self.tau)

    def power(self) -> np.ndarray:
        """[P] power summed over the ports of both ends."""
        return (np.abs(self.a.astype(np.complex128)) ** 2).sum((1, 2))

    def keep(self, which) -> "Paths":
        """The paths chosen by a mask or an index array."""
        return replace(self, **{k: v[which] for k, v in vars(self).items() if v is not None})

    @staticmethod
    def join(parts: list["Paths"]) -> "Paths":
        """The paths of several passes in one table. A column that one of them lacks is left out."""
        depth = max(p.types.shape[1] for p in parts)
        fill = {"types": 0, "objects": -1, "prims": -1, "points": np.nan}

        def column(name):
            values = [getattr(p, name) for p in parts]
            if any(v is None for v in values):
                return None
            if name in fill:
                values = [np.pad(v, [(0, 0), (0, depth - v.shape[1])] + [(0, 0)] * (v.ndim - 2), constant_values=fill[name]) for v in values]
            return np.concatenate(values)
        return Paths(**{name: column(name) for name in Paths.__dataclass_fields__})

    @staticmethod
    def none(ports: int = 2, depth: int = 1) -> "Paths":
        """A link without paths."""
        return Paths(np.zeros((0, 2, ports), np.complex64), np.zeros(0), np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)),
                     np.zeros((0, depth), np.uint8), np.full((0, depth), -1, np.int32), chain=np.zeros(0, np.int64), number=np.zeros(0, np.int64))


class Run:
    """What every run offers. Open one with Run.open(folder)."""

    def __init__(self, folder, info: dict):
        self.folder, self.info, self.name = Path(folder), info, info["name"]
        self.stations = {s["name"]: s for s in self._json("stations.json")}
        self.links = self._json("links.json")
        self.objects = {int(k): v for k, v in self._json("objects.json").items()}
        self._link = {l["id"]: l for l in self.links}
        self.passes = tuple(info["passes"])

    @staticmethod
    def open(folder) -> "Run":
        """The run in `folder`."""
        f = Path(folder) / "run.json"
        if not f.exists():
            raise FileNotFoundError(f"{folder} is not a run: it holds no run.json")
        info = json.loads(f.read_text(encoding="utf-8"))
        kind = READERS.get(info.get("format"))
        if kind is None:
            raise ValueError(f"{folder} has the format {info.get('format')!r}; this version reads {' and '.join(READERS)} only")
        return kind(folder, info)

    @property
    def complete(self) -> bool:
        """The run came to its end."""
        return bool(self.info["complete"])

    @cached_property
    def identity(self) -> dict:
        """What tells this run from every other one, wherever its folder lies and whatever it is called there: name, site, format,
        when and by which code it was made, and a digest of all that run.json, links.json and stations.json say. Whatever is made
        from a run, such as an export, is bound to it by this."""
        content = [{k: v for k, v in self.info.items() if k not in NOT_IDENTITY}, self._json("links.json"), self._json("stations.json")]
        digest = hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()
        return {**{k: self.info.get(k) for k in ("name", "site", "format", "created", "code_version")}, "digest": digest}

    def missing(self) -> list[str]:
        """The files of paths that this run must hold by its own records and does not, relative to its folder."""
        return [f for f in self._needed() if not (self.folder / f).exists()]

    def _needed(self) -> list[str]:
        raise NotImplementedError

    def _json(self, name: str):
        return json.loads((self.folder / name).read_text(encoding="utf-8"))

    def link(self, link: int) -> dict:
        """What the run knows of one link: its station, user, position and the like, as in `links`."""
        if link not in self._link:
            raise KeyError(f"{self.name} has no link {link}")
        return self._link[link]

    def stored_times(self) -> list:
        """Those of times_ms for which every station has its paths on disk; all of them once a run is complete."""
        return self.times_ms.tolist()

    # -------------------------------------------------------------------------------------------- what formats define
    moving: bool
    times_ms: np.ndarray               # the times at which paths are stored
    passes: tuple                      # the passes it holds

    def read(self, link: int, t_ms, number: int) -> Paths:
        """The paths one pass found for a link at one of times_ms."""
        raise NotImplementedError

    def users(self, t_ms, station: str | None = None) -> Users:
        """Where the users are at t_ms. In a still scene a link may give its user another antenna orientation than the
        user's other links do; name the station then."""
        raise NotImplementedError

    def prepare(self, links: list, t_ms):
        """Tell the run that these links (of one station) are read next at t_ms; a format may load them together."""

    def ports(self, station: str, number: int) -> Ports:
        """The ports a pass was traced with. Passes 1 and 3 are traced upright, the diffuse pass at the station's own
        orientation, unless stations.json says otherwise."""
        s = self.stations[station]
        spec = s["traced_ports"].get(f"pass{number}") or s["traced_ports"]["pass1"]
        plain = s["orientation"] if number == DIFFUSE_PASS else np.zeros(3)
        return Ports(ArraySpec.from_dict(spec), np.asarray((s.get("traced_orientation") or {}).get(f"pass{number}", plain), float))

    # -------------------------------------------------------------------------------------------- results
    def paths(self, link: int, t_ms=None, passes: tuple | None = None) -> Paths:
        """Every path of a link at the time t_ms (by default the first stored).

        passes: by default 1 and 3, whose coefficients are between V and H ports at both ends. The diffuse pass (2) was traced
        for the station's own polarisation and orientation; ask for it alone, or with the others if both agree. A
        moving run keeps only its strongest diffuse paths, every preview_ms, without Doppler shift; the nearest are returned."""
        l, t = self.link(link), self.times_ms[0] if t_ms is None else t_ms
        chosen = [n for n in ((1, 3) if passes is None else passes) if n in self.passes]
        ports = [self.ports(l["station"], n) for n in chosen]
        if len({p.station.polarization for p in ports}) > 1:
            raise ValueError(f"passes {chosen} were traced with different ports ({', '.join(sorted({p.station.polarization for p in ports}))}): ask for one at a time")
        if any(np.abs(p.orientation - ports[0].orientation).max() > 1e-6 for p in ports):
            raise ValueError(f"passes {chosen} were traced with the station turned differently, so their coefficients have other axes: ask for one at a time")
        return Paths.join([self.read(link, t, n) for n in chosen]) if chosen else Paths.none()

    def names(self, objects) -> np.ndarray:
        """Names of the objects with the given ids ("" for -1). They mean the same in every run of a scene; ids do not."""
        ids = np.asarray(objects)
        table = np.array([self.objects[k]["name"] if k in self.objects else "" for k in range(max(self.objects, default=0) + 1)] + [""])
        return table[np.where(ids < 0, len(table) - 1, ids)]

    def antennas(self) -> tuple[ArraySpec, ArraySpec]:
        """The station's panel and the user's antenna the run was made for."""
        s = self.info["system"]
        return ArraySpec.from_dict(s["panel"]), ArraySpec.from_dict(s["ue"])

    def channel(self, link: int, t_ms=None, *, bs: ArraySpec | Antenna | dict | None = None, ue: ArraySpec | Antenna | dict | None = None, freq="rbg",
                bs_orientation=None, ue_orientation=None, passes: tuple | None = None, tau_ref: str = "absolute", device: str = "numpy") -> np.ndarray:
        """The channel [frequency, user port, station port] of a link at t_ms, or [time, ...] for a list of times.

        bs, ue            antennas: an ArraySpec, the fields that differ from the run's, such as {"num_rows": 2, "num_cols": 2}, or
                          elements: an Antenna, or a dictionary {"elements": [...], "unit": "m"} (antenna.py, presets.py)
        freq              frequencies in Hz from the carrier, or "rbg" or "prb" for the centres of the run's own grid
        bs_orientation, ue_orientation   yaw, pitch, roll in rad instead of the station's and the user's own; or orientation_deg in bs, ue
        passes            the passes that make the channel, by default all. The stored diffuse paths (2; in a moving run the
                          strongest) hold only for the polarisation and orientation the station was traced with; for others
                          leave them out with passes=(1, 3)
        tau_ref           "absolute" keeps the delay of every path, "los" counts from the straight distance
        device            "numpy", or "cpu" or "cuda" for torch"""
        from .channel import Antennas, Channels, grid
        (panel, element), lam = self.antennas(), wavelength(float(self.info["frequency_hz"]))
        (bs, bs_orientation), (ue, ue_orientation) = _turned(bs, bs_orientation, "bs"), _turned(ue, ue_orientation, "ue")
        antennas = Antennas(_antenna(panel, bs, lam), _antenna(element, ue, lam), _angles(bs_orientation), _angles(ue_orientation), tau_ref)
        times = np.atleast_1d(self.times_ms[0] if t_ms is None else t_ms).tolist()
        make = Channels(self, antennas, grid(self.info["system"], freq), passes, device=device)
        station = self.link(link)["station"]
        H = np.zeros((len(times), *make.shape(station)), np.complex64)
        for c in make.at(station, [self.link(link)], times):
            H[c.time] = c.H
        return H if np.ndim(t_ms) else H[0]

    def figures(self, link: int, t_ms=None, passes: tuple | None = None) -> dict:
        """Path gain, delay and angle spreads, K factor and numbers of paths of a link, for isotropic antennas
        (metrics.propagation_metrics); passes as in paths()."""
        from .metrics import propagation_metrics
        p, row = self.paths(link, t_ms, passes), lambda x: np.asarray(x)[None]
        one = RawPaths(row(p.a.transpose(1, 2, 0)), row(p.tau), row(p.k_t), row(p.k_r), row(p.doppler), row(p.types), np.ones((1, len(p)), bool))
        return {k: v[0].item() for k, v in propagation_metrics(one).items()}

    def curves(self) -> dict:
        """Curves over time of every link [link, step], as curves.py describes them. The check of a moving run writes them."""
        f = self.folder / "check" / "series.npz"
        if not f.exists():
            raise FileNotFoundError(f"{self.name} has no curves yet: check the run first (sim check {self.folder})")
        with np.load(f) as z:
            return dict(z)


def _antenna(own: ArraySpec, ask, lam: float) -> ArraySpec | Antenna:
    if isinstance(ask, Antenna):
        return ask
    if not isinstance(ask, ArraySpec):
        ask = {k: v for k, v in (ask or {}).items() if v is not None}
        if "elements" in ask:
            return Antenna.of(ask, lam)
        ask = ArraySpec.from_dict({**own.to_dict(), **ask})
    check_array(ask)
    return ask


def _turned(ask, orientation, name: str) -> tuple:
    """An antenna as asked for without its orientation_deg, and the orientation in rad."""
    if not isinstance(ask, dict) or ask.get("orientation_deg") is None:
        return ({k: v for k, v in ask.items() if k != "orientation_deg"} if isinstance(ask, dict) else ask), orientation
    if orientation is not None:
        raise ValueError(f"give the orientation once: {name}_orientation, or orientation_deg in {name}")
    return {k: v for k, v in ask.items() if k != "orientation_deg"}, np.radians(three_numbers(ask["orientation_deg"], f"{name}.orientation_deg"))


def _angles(o):
    if o is None:
        return None
    given, o = np.asarray(o, dtype=object).ravel(), np.asarray(o, float).reshape(3)
    if any(isinstance(x, (bool, np.bool_)) for x in given) or not np.isfinite(o).all():
        raise ValueError(f"an orientation needs three angles in rad, not {o.tolist()}")
    return o


# ------------------------------------------------------------------------------------------------ still scenes
class StillRun(Run):
    """One instant. The rows of raw/<station>_pass<n> are the station's links in the order of links.json."""
    moving = False

    def __init__(self, folder, info: dict):
        super().__init__(folder, info)
        self.times_ms = np.zeros(1, int)
        of = {s: [l["id"] for l in self.links if l["station"] == s] for s in self.stations}
        self._row = {k: i for ids in of.values() for i, k in enumerate(ids)}
        self._linked = [s for s, ids in of.items() if ids]
        self.raw = lru_cache(maxsize=2 * len(PASSES))(self._load)

    def stored_times(self) -> list:
        return [0] if all(self._file(s, n).exists() for s in self._linked for n in self.passes) else []

    def _needed(self) -> list[str]:
        return [with_extension(f"raw/{s}_pass{n}", e) for s in self._linked for n in self.passes for e in (".npz", ".json")]

    def _file(self, station: str, number: int) -> Path:
        return self.folder / with_extension(f"raw/{station}_pass{number}", ".npz")

    def _load(self, station: str, number: int) -> RawPaths | None:
        """The paths of a station to all its users. None: it has no such pass, or an unfinished run has not got there. A pass that
        a finished run should hold is an error, because without it every channel would be wrong and look right. self.raw keeps
        those of two stations."""
        file = self._file(station, number)
        if file.exists():
            return RawPaths.load(self.folder / "raw" / f"{station}_pass{number}")
        if self.complete and number in self.passes and station in self._linked:
            raise FileNotFoundError(f"{self.name} is damaged: {file.relative_to(self.folder).as_posix()} is missing")
        return None

    def read(self, link: int, t_ms, number: int) -> Paths:
        if t_ms != 0:
            raise ValueError(f"{self.name} is a still scene: it holds the time 0 only, not {t_ms} ms")
        raw = self.raw(self.link(link)["station"], number)
        return Paths.none() if raw is None else rows_of(raw, self._row[link], number)

    def users(self, t_ms=0, station: str | None = None) -> Users:
        first = {l["ue"]: l for l in reversed(self.links) if station in (None, l["station"])}
        ues = [first[u] for u in sorted(first)]
        return Users([l["ue"] for l in ues], np.array([l["position"] for l in ues], float), np.zeros((len(ues), 3)),
                     np.array([l["ue_orientation"] for l in ues], float))


def rows_of(raw: RawPaths, row: int, number: int) -> Paths:
    """The paths of one user of a RawPaths."""
    at = np.nonzero(raw.valid[row])[0]
    points = None
    if raw.vertices is not None:
        points = raw.vertices[row, at]
    elif raw.vtx_idx is not None:
        points = np.full((raw.num_paths, *raw.vtx.shape[2:]), np.nan, np.float32)
        kept = raw.vtx_idx[row] >= 0
        points[raw.vtx_idx[row, kept]] = raw.vtx[row, kept]
        points = points[at]
    pick = lambda x: None if x is None else x[row, at]
    objects = pick(raw.objects) if raw.objects is not None else np.full((len(at), raw.types.shape[2]), -1, np.int32)
    return Paths(raw.a[row][:, :, at].transpose(2, 0, 1), pick(raw.tau).astype(float), pick(raw.doppler).astype(float), pick(raw.k_t),
                 pick(raw.k_r), pick(raw.types), objects, pick(raw.prims), points, None, np.full(len(at), number))


# ------------------------------------------------------------------------------------------------ moving scenes
class MovingRun(Run):
    """A moving scene with every path of the first and third pass at every step (trackrun). `store` reads its files."""
    moving = True

    def __init__(self, folder, info: dict):
        super().__init__(folder, info)
        self.store = TrackRun(folder)
        t, us = info["time"], self.store.solve_us
        self.times_ms = np.array([clock.ms_of(k, us) for k in range(int(t["start_ms"]) * 1000 // us, int(t["stop_ms"]) * 1000 // us + 1)])

    def blocks(self) -> range:
        """The times in ms at which the blocks of the store begin."""
        t = self.info["time"]
        return range(int(t["start_ms"]), int(t["stop_ms"]) + 1, int(t["block_ms"]))

    def _needed(self) -> list[str]:
        t = self.info["time"]
        previews = range(int(t["start_ms"]), int(t["stop_ms"]) + 1, int(t["preview_ms"]))
        return [f for s in self.stations for f in (*(f"paths/{s}/{b:07d}.npz" for b in self.blocks()), *(f"chains/{s}_pass{n}.npz" for n in self.passes),
                                                   *(f"preview/{s}/{p:07d}.npz" for p in previews))]

    def stored_times(self) -> list:
        have = [{int(f.stem) for f in (self.folder / "paths" / s).glob("*.npz")} for s in self.stations]
        blocks = set.intersection(*have) if have else set()
        return [t for t in self.times_ms.tolist() if self.store.block_start(t) in blocks]

    @cached_property
    def _users(self):
        return users_of_run(self.folder, (self.info.get("world") or {}).get("ue_orientation", "random"))

    def users(self, t_ms, station: str | None = None) -> Users:
        u, linked = self._users(t_ms), self.info.get("ue_ids")
        if linked is None:
            return u
        rows = [i for i, k in enumerate(u.ids) if k in linked]
        return Users([u.ids[i] for i in rows], u.position[rows], u.velocity[rows], u.orientation[rows])

    @cached_property
    def _present(self):
        return lru_cache(maxsize=4)(self.users)

    def prepare(self, links: list, t_ms):
        if links:
            self.store.prepare([l["id"] for l in links], [n for n in self.passes if n != DIFFUSE_PASS], t_ms)

    def read(self, link: int, t_ms, number: int) -> Paths:
        if number == DIFFUSE_PASS:
            return self._preview(link, t_ms)
        p = self.store.paths_at(link, t_ms, passes=(number,))
        if not len(p["chain"]):
            return Paths.none()
        return Paths(p["a"], p["tau"], p["fd"], p["k_t"], p["k_r"], p["types"], p["objects"], p["prims"], None, p["chain"], p["pass"])

    def _preview(self, link: int, t_ms) -> Paths:
        """The strongest diffuse paths at the preview nearest to t_ms. None for a user who is not there at t_ms, even if the user was
        at the preview."""
        station = self.link(link)["station"]
        z = self.store.preview(station, t_ms)
        if "p2_link" not in z or self._present(t_ms).row(self.link(link)["ue"]) is None:
            return Paths.none(self.ports(station, DIFFUSE_PASS).station.num_slants)
        m = np.nonzero(z["p2_link"] == link)[0]
        get = lambda k: z[f"p2_{k}"][m]
        return Paths(get("a"), get("tau"), np.zeros(len(m)), get("k_t"), get("k_r"), get("types"), get("objects"), None, get("points"),
                     get("chain"), np.full(len(m), DIFFUSE_PASS))


READERS = {STILL: StillRun, MOVING: MovingRun}
