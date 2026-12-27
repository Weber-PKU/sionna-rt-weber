"""The export request of a run: what is asked, checked and resolved in one place.

export.py carries a request out; the RT viewer shows its size and problems before it starts. Both call plan(), so the page
and the export never disagree. No Sionna and no GPU here. A still run holds the time 0 and all its diffuse paths.

A request (JSON; every field optional, a missing or null field means the default in brackets):
    links       "all" or link ids ["all"]
    t0_ms, t1_ms, step_ms   window in whole ms, both ends included; the step is a multiple of the run's solving interval
                            [the run's window; the shortest such step of at least 1 ms]
    channels    write the panel channel H [true]
    paths       write the path tables [false]
    freq        "rbg" | "prb": H at RBG or PRB centres ["rbg"]
    diffuse     "none" | "preview" | "full": leave the diffuse pass out, use the strongest paths kept every preview tick,
                or solve all of them again at every tick (GPU and the engine of this repository) ["none"]
    filters     {classes, depths, materials_off}: keep only these mechanisms and interaction counts, drop paths that
                touch these materials; applied to every pass, channels and tables alike [all paths]
    settings    {bs, ue: an antenna each, stations: {name: an antenna of its own}, freq: {num_prb, scs_khz, rbg_size},
                tau_ref: "absolute" | "los"} [as in the run]. An antenna is a regular array, {num_rows, num_cols,
                vertical_spacing, horizontal_spacing, pattern, polarization}, or a list, {elements: [{position,
                orientation_deg, pattern, polarization, port, gain_db, phase_deg}], unit: "m" | "wavelength"} (antenna.py), and
                may be turned as a whole with orientation_deg. A station under `stations` takes nothing from bs
    layout      "links": one H_link<id>.npy [tick, frequency, user port, station port] per link;
                "dataset": one <split>.pt with H [episode, tick, user, RBG, station port], the training data layout of
                eiw_mac: an episode is one station over episode_ms ["links"]
    episode_ms, split   dataset layout only [1000, "test"]
    user_ports  dataset layout only: "combined" to one layer, or "both", which adds a user-port axis before the last
                ["combined"]
    join_sectors  the sectors of a site (stations.json) are written as one station with the name of the site and the ports of its
                sectors one after the other: of sector 1, then 2, then 3. A link then has the id of its link to sector 1, and
                path tables stay apart for each sector [false: every sector is a station]
    station_gain  also write how strongly each chosen user receives every station of the run, whichever links are chosen
                [true for the dataset layout, else false]
"""
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field

import numpy as np

from . import clock
from .antenna import FEEDS, PATTERNS, Antenna, far_field_m, known, three_numbers
from .channel import TAU_REFS, diffuse_kinds, diffuse_mismatch, prb_centres, rbg_centres, unsolvable
from .devices import C0, ArraySpec
from .rawpaths import path_class

INTERFACE = 10                # raised when the request, the export's files or an answer of the command line change shape
CLASSES = ("los", "specular", "diffraction", "diffuse")
DIFFUSE = ("none", "preview", "full")
FIELDS = {"links", "t0_ms", "t1_ms", "step_ms", "channels", "paths", "freq", "diffuse", "filters", "settings", "layout",
          "episode_ms", "split", "user_ports", "station_gain", "join_sectors", "device"}
ARRAY = ("num_rows", "num_cols", "vertical_spacing", "horizontal_spacing", "pattern", "polarization")
ANTENNA = {*ARRAY, "orientation_deg", "elements", "unit"}
SETTINGS = {"bs": ANTENNA, "ue": ANTENNA, "freq": {"num_prb", "scs_khz", "rbg_size"}}
SCS_KHZ = (15, 30, 60, 120)
PORT_ORDER = ("user port and station port alike: slant, then element (an array column by column, top row first; a list in its order, elements "
              "that share a port where the first of them stands)")


class ExportError(ValueError):
    """The request cannot be carried out; the message says why and what would work."""


def classify(types) -> np.ndarray:
    """Class of each path from its interaction types [N, d], an index into CLASSES; transmissions count as specular."""
    return np.array([0, 1, 2, 1, 3], np.int8)[path_class(types)]


def antenna_facts(antenna, lam: float) -> dict:
    """What there is to know of an antenna at a wavelength: ports, elements, size, and from where on paths count as far away."""
    a = Antenna.of(antenna, lam)
    return {"ports": a.num_ports, "elements": len(a.elements), "aperture_m": a.aperture_m, "far_field_m": far_field_m(a.aperture_m, lam),
            "spacing_m": [antenna.vertical_spacing * lam, antenna.horizontal_spacing * lam] if isinstance(antenna, ArraySpec) else None}


def facts(freqs, num_prb: int, scs_hz: float, rbg_size: int, stations: dict, ue, carrier_hz: float) -> dict:
    """The numbers a reader of the channel asks for first: grid, bandwidth, spacing and antennas (stations: name -> antenna).
    station_ports is null where stations differ."""
    lam = C0 / carrier_hz
    full, rest = divmod(num_prb, rbg_size)
    return {"carrier_hz": carrier_hz, "wavelength_m": lam, "bandwidth_hz": num_prb * 12 * scs_hz, "prb_hz": 12 * scs_hz,
            "scs_hz": scs_hz, "num_prb": num_prb, "rbg_size": rbg_size, "rbgs": full + (rest > 0),
            "rbg_hz": rbg_size * 12 * scs_hz, "last_rbg_hz": (rest or rbg_size) * 12 * scs_hz,
            "points": len(freqs), "spacing_hz": float(freqs[1] - freqs[0]) if len(freqs) > 1 else None,
            "first_hz": float(freqs[0]), "last_hz": float(freqs[-1]),
            "station_ports": ports.pop() if len(ports := {a.num_ports for a in stations.values()}) == 1 else None, "user_ports": ue.num_ports,
            "station_antennas": {name: antenna_facts(a, lam) for name, a in stations.items()}, "user_antenna": antenna_facts(ue, lam)}


@dataclass
class Plan:
    links: list                    # link records, by station then id
    ticks: list
    step_ms: float
    channels: bool
    paths: bool
    freq: str
    freqs: np.ndarray
    num_prb: int
    scs_hz: float
    rbg_size: int
    diffuse: str
    moving: bool
    filters: dict | None
    bs_array: ArraySpec | Antenna         # of every station without one of its own
    bs_orientation: np.ndarray | None     # rad; None: the station's own
    ue_array: ArraySpec | Antenna
    ue_orientation: np.ndarray | None     # rad; None: the UE's own at each tick
    tau_ref: str
    layout: str
    episodes: list = field(default_factory=list)      # dataset: [{station, start_ms}]
    users: dict = field(default_factory=dict)         # dataset: station -> link records in user order
    ticks_per_episode: int = 0
    split: str = "test"
    user_ports: str = "combined"
    carrier_hz: float = 3.5e9
    device: str = "cuda"
    station_gain: bool = False
    gain_stations: list = field(default_factory=list)      # with station_gain: the names of all stations of the run
    others: list = field(default_factory=list)             # links that are not exported, but whose gain is wanted
    own_antennas: dict = field(default_factory=dict)       # station -> (antenna, orientation or None) where it is not bs_array
    sites: dict = field(default_factory=dict)              # with join_sectors: site -> the names of its sectors, in their order

    def cell(self, station: str) -> str:
        """The name under which a station is written: its own, or that of the site whose sectors are joined."""
        return next((site for site, sectors in self.sites.items() if station in sectors), station)

    def _joined(self, links: list) -> list:
        out = {}
        for l in links:
            out.setdefault((self.cell(l["station"]), l["ue"]), []).append(l)
        in_order = lambda cell, one: sorted(one, key=lambda l: self.sites[cell].index(l["station"]))
        return [one[0] if cell not in self.sites else {**in_order(cell, one)[0], "station": cell, "sectors": [l["id"] for l in in_order(cell, one)]}
                for (cell, _), one in out.items()] if self.sites else links

    @property
    def written(self) -> list:
        """The links as they are written: `links`, those to the sectors of a joined site as one."""
        return self._joined(self.links)

    def ports_of(self, cell: str) -> int:
        """Station ports of the links of a station, or of a joined site."""
        return sum(self.antenna(s)[0].num_ports for s in self.sites.get(cell, [cell]))

    @property
    def gain_users(self) -> list:
        """The users of the chosen links, by number."""
        return sorted({l["ue"] for l in self.links})

    @property
    def gain_cells(self) -> list:
        """The names of gain_stations as they are written."""
        return list(dict.fromkeys(map(self.cell, self.gain_stations)))

    @property
    def passes(self) -> tuple:
        """The passes that make the channels."""
        return (1, 3) if self.diffuse == "none" else (1, 2, 3)

    @property
    def solves_diffuse(self) -> bool:
        """The diffuse pass is solved again (a still run holds all of it)."""
        return self.moving and self.diffuse == "full"

    @property
    def F(self) -> int:
        return len(self.freqs)

    @property
    def K(self) -> int:
        """Ports of one link's channel, user ports x station ports; the most of any link."""
        return self.ue_array.num_ports * max(self.ports_of(l["station"]) for l in self.written)

    def antenna(self, station: str) -> tuple:
        """(antenna, orientation or None) of a station."""
        return self.own_antennas.get(station, (self.bs_array, self.bs_orientation))

    @property
    def antennas(self) -> dict:
        """The antenna of every station that has a link here, by name."""
        return {l["station"]: self.antenna(l["station"])[0] for l in self.links}

    def shape_of(self, station: str) -> list:
        """Shape of the array of a link of a station, or of a joined site, in the layout "links"."""
        return [len(self.ticks), self.F, self.ue_array.num_ports, self.ports_of(station)]

    @property
    def shape(self) -> list:
        """Shape of one channel array (per link, or of the dataset); null for the station ports where stations differ in them."""
        if self.layout == "dataset":
            n = len(next(iter(self.users.values())))
            q = [self.ue_array.num_ports] if self.user_ports == "both" else []
            return [len(self.episodes), self.ticks_per_episode, n, self.F, *q, self.ports_of(self.written[0]["station"])]
        shapes = {tuple(self.shape_of(l["station"])) for l in self.written}
        return [*shapes.pop()] if len(shapes) == 1 else [*shapes.pop()[:-1], None]

    @property
    def axes(self) -> list:
        if self.layout == "dataset":
            return ["episode", "tick", "user", "RBG", *(["user port"] if self.user_ports == "both" else []), "station port"]
        return ["tick", "frequency", "user port", "station port"]

    def bytes_h(self) -> int:
        if not self.channels:
            return 0
        return 8 * (math.prod(self.shape) if self.layout == "dataset" else sum(math.prod(self.shape_of(l["station"])) for l in self.written))

    def bytes_peak(self) -> int:
        """Of the channels on disk while they are written. A dataset is filled as one file and then written into another."""
        return self.bytes_h() * (2 if self.layout == "dataset" else 1)

    def summary(self) -> dict:
        about = facts(self.freqs, self.num_prb, self.scs_hz, self.rbg_size, self.antennas, self.ue_array, self.carrier_hz)
        if self.sites:                                             # the ports of what is written, where one antenna makes only a part of them
            about["station_ports"] = ports.pop() if len(ports := {self.ports_of(l["station"]) for l in self.written}) == 1 else None
        return {"links": len(self.written), "links_computed": len(self.links) + len(self.others), "station_gain": self.station_gain, "ticks": len(self.ticks), "F": self.F, "K": self.K, "shape": self.shape,
                "axes": self.axes, "bytes_H": self.bytes_h(), "bytes_peak": self.bytes_peak(), "layout": self.layout, "diffuse": self.diffuse,
                "channels": self.channels, "paths": self.paths, "step_ms": self.step_ms,
                "facts": about, "stations": sorted({l["station"] for l in self.written})}

    def keep(self, types, objects, materials: dict) -> np.ndarray | None:
        """Mask of the paths the filters keep (None: all). materials: object id -> material name."""
        f = self.filters
        if f is None:
            return None
        types = np.asarray(types)
        ok = np.isin(classify(types), [CLASSES.index(c) for c in f["classes"]])
        if f["depths"] is not None:
            ok &= np.isin((types != 0).sum(-1), f["depths"])
        if f["materials_off"]:
            off = [k for k, m in materials.items() if m in f["materials_off"]]
            ok &= ~np.isin(np.asarray(objects), off).any(-1)
        return ok


def _known(d, known, where: str):
    if not isinstance(d, dict):
        raise ExportError(f"{where.rstrip('.') or 'the request'} must be an object")
    for k in sorted(set(d) - set(known)):
        near = difflib.get_close_matches(k, sorted(known), 1, 0.7)
        raise ExportError(f"unknown field {where}{k}" + (f"; did you mean {near[0]}?" if near else ""))


def _num(v, name, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not lo <= v <= hi:
        raise ExportError(f"{name} must lie in [{lo}, {hi}], got {v!r}")
    return float(v)


def _int(v, name, lo=None, hi=None):
    if isinstance(v, bool) or not isinstance(v, (int, float)) or isinstance(v, float) and (not math.isfinite(v) or int(v) != v):
        raise ExportError(f"{name} must be an integer, got {v!r}")
    if lo is not None and v < lo:
        raise ExportError(f"{name} must be at least {lo}, got {v!r}")
    if hi is not None and v > hi:
        raise ExportError(f"{name} must be at most {hi}, got {v!r}")
    return int(v)


def _choice(v, name, choices):
    if isinstance(v, (list, dict, set)) or v not in choices:
        raise ExportError(f"{name} must be one of {list(choices)}, got {v!r}")
    return v


def _angles(v, name):
    if v is None:
        return None
    try:
        return np.radians(three_numbers(v, name))
    except ValueError:
        raise ExportError(f"{name} must be three angles in degrees") from None


def _antenna(base: dict, over: dict, what: str, lam: float) -> ArraySpec | Antenna:
    """The antenna that a request asks for in place of the run's array `base`."""
    given = [k for k in ARRAY if over.get(k) is not None]
    if over.get("elements") is not None:
        if given:
            raise ExportError(f"{what} is either a list of elements or an array: leave out {given[0]}")
        try:
            antenna = Antenna.of({"elements": over["elements"], "unit": over.get("unit")}, lam)
        except ValueError as e:
            raise ExportError(f"{what}: {e}") from None
        for n, e in enumerate(antenna.elements):
            _pattern(e.pattern, f"{what}.elements[{n}].pattern")
        return antenna
    if over.get("unit") is not None:
        raise ExportError(f"{what}.unit belongs to a list of elements; the spacings of an array are in wavelengths")
    d = {**base, **{k: over[k] for k in given}}
    _pattern(d["pattern"], f"{what}.pattern")
    _choice(d["polarization"], f"{what}.polarization", FEEDS)
    for k in ("num_rows", "num_cols"):
        d[k] = _int(d.get(k, 1), f"{what}.{k}", 1, 64)
    for k in ("vertical_spacing", "horizontal_spacing"):
        d[k] = _num(d.get(k, 0.5), f"{what}.{k}", 0.01, 10)
    array = ArraySpec.from_dict(d)
    try:
        Antenna.of(array, lam)
    except ValueError as e:
        raise ExportError(f"{what}: {e}") from None
    return array


def check_antenna(antenna: dict, carrier_hz: float, what: str = "antenna") -> dict:
    """An antenna as settings.bs takes it, refused with ExportError as plan() would: for programs that keep antennas. Returned without
    empty fields and with whole numbers as such."""
    _known(antenna, ANTENNA, f"{what}.")
    made = _antenna(ArraySpec().to_dict(), antenna, what, C0 / carrier_hz)
    _angles(antenna.get("orientation_deg"), f"{what}.orientation_deg")
    return {k: getattr(made, k) if k in ARRAY else v for k, v in antenna.items() if v is not None}


def _pattern(v, name: str):
    if not isinstance(v, str) or not known(v):
        raise ExportError(f"{name} must be one of {', '.join(PATTERNS)} with n from 1 to 40, got {v!r}")


def _filters(f, materials) -> dict | None:
    if not f:
        return None
    _known(f, {"classes", "depths", "materials_off"}, "filters.")
    classes = f.get("classes")
    classes = list(CLASSES) if classes is None else [_choice(c, "filters.classes", CLASSES) for c in classes]
    depths = f.get("depths")
    depths = None if depths is None else sorted({_int(d, "filters.depths", 0) for d in depths})
    off = sorted(set(f.get("materials_off") or []))
    bad = [m for m in off if m not in materials]
    if bad:
        raise ExportError(f"filters.materials_off: the run has no material {bad[0]!r}")
    if set(classes) == set(CLASSES) and depths is None and not off:
        return None
    if not classes or depths == []:
        raise ExportError("the path selection is empty: nothing to export")
    return {"classes": [c for c in CLASSES if c in classes], "depths": depths, "materials_off": off}


def material_names(objects: dict) -> dict:
    """object id -> name of its material as the viewer lists it ('brick_wall~override' -> 'brick_wall')."""
    return {int(k): o["material"].split("~")[0] for k, o in objects.items()}


def plan(info: dict, links: list, stations: list, objects: dict, spec: dict) -> Plan:
    """Check a request against a run (its run.json, links, stations, objects) and resolve every default."""
    _known(spec, FIELDS, "")
    moving = "time" in info
    tm = info.get("time") or {"start_ms": 0, "stop_ms": 0}
    lo, hi = int(tm["start_ms"]), int(tm["stop_ms"])
    get = lambda k, d: d if spec.get(k) is None else spec[k]
    t0, t1 = _int(get("t0_ms", lo), "t0_ms"), _int(get("t1_ms", hi), "t1_ms")
    us = clock.solve_us(tm)
    step = get("step_ms", clock.ms_of(math.ceil(1000 / us), us))                    # whole solving steps, 1 ms or the next time after it
    if isinstance(step, bool) or not isinstance(step, (int, float)) or not math.isfinite(step) or step <= 0 or abs(step * 1000 / us - round(step * 1000 / us)) > 1e-6:
        raise ExportError(f"step_ms must be a multiple of the {us / 1000:g} ms between two solutions of this run, got {step!r}")
    n_us = int(round(step * 1000))
    if t0 * 1000 % us:
        raise ExportError(f"no solution is stored at {t0} ms: the run is solved every {us / 1000:g} ms")
    if t0 < lo or t1 > hi or t1 < t0:
        raise ExportError(f"the time range {t0}-{t1} ms must lie inside the run, {lo}-{hi} ms")
    by_id = {l["id"]: l for l in links}
    ask = get("links", "all")
    if ask == "all":
        ask = list(by_id)
    if not isinstance(ask, (list, tuple)) or not ask:
        raise ExportError("choose at least one link")
    bad = [i for i in ask if i not in by_id]
    if bad:
        raise ExportError(f"the run has no link {bad[0]}")
    order = {s["name"]: i for i, s in enumerate(stations)}
    sel = sorted((by_id[i] for i in set(ask)), key=lambda l: (order[l["station"]], l["id"]))

    S = spec.get("settings") or {}
    _known(S, {*SETTINGS, "stations", "tau_ref"}, "settings.")
    for k, known in SETTINGS.items():
        _known(S.get(k) or {}, known, f"settings.{k}.")
    sb, su, sf = S.get("bs") or {}, S.get("ue") or {}, S.get("freq") or {}
    sysd = info.get("system") or {}
    lam = C0 / float(info["frequency_hz"])
    bs, ue = _antenna(sysd["panel"], sb, "bs", lam), _antenna(sysd["ue"], su, "ue", lam)
    own = S.get("stations") or {}
    _known(own, order, "settings.stations.")
    for name, x in own.items():
        _known(x or {}, ANTENNA, f"settings.stations.{name}.")
    own = {name: (_antenna(sysd["panel"], x or {}, f"stations.{name}", lam), _angles((x or {}).get("orientation_deg"), f"stations.{name}.orientation_deg"))
           for name, x in own.items()}
    nprb = _int(sf.get("num_prb") or sysd.get("num_prb", 106), "freq.num_prb", 1, 275)
    scs = float(_choice(sf["scs_khz"], "freq.scs_khz", SCS_KHZ)) * 1e3 if sf.get("scs_khz") else float(sysd.get("scs_hz", 15e3))
    rbg = _int(sf.get("rbg_size") or sysd.get("rbg_size", 8), "freq.rbg_size", 1, 32)
    freq = _choice(get("freq", "rbg"), "freq", ("rbg", "prb"))
    diffuse = _choice(get("diffuse", "none"), "diffuse", DIFFUSE)
    bs_ort = _angles(sb.get("orientation_deg"), "bs.orientation_deg")
    channels, paths = bool(get("channels", True)), bool(get("paths", False))
    if not (channels or paths):
        raise ExportError("choose channels, path tables or both")
    p = Plan(links=sel, ticks=[clock.ms_of(k, 1) for k in range(t0 * 1000, t1 * 1000 + 1, n_us)], step_ms=clock.ms_of(n_us, 1), channels=channels, paths=paths, freq=freq,
             freqs=prb_centres(nprb, scs) if freq == "prb" else rbg_centres(nprb, scs, rbg), num_prb=nprb, scs_hz=scs,
             rbg_size=rbg, diffuse=diffuse, moving=moving, filters=_filters(spec.get("filters"), set(material_names(objects).values())),
             bs_array=bs, bs_orientation=bs_ort, own_antennas=own, ue_array=ue,
             ue_orientation=_angles(su.get("orientation_deg"), "ue.orientation_deg"),
             tau_ref=_choice(S.get("tau_ref") or "absolute", "tau_ref", TAU_REFS),
             layout=_choice(get("layout", "links"), "layout", ("links", "dataset")), carrier_hz=float(info["frequency_hz"]),
             user_ports=_choice(get("user_ports", "combined"), "user_ports", ("combined", "both")),
             device=get("device", "cuda"))
    if get("join_sectors", False):
        p.sites = _sites(p, stations)
    p.station_gain = bool(get("station_gain", p.layout == "dataset"))
    if p.station_gain:
        if not channels:
            raise ExportError("station_gain is the mean power of channels: turn channels on, or leave it out")
        users = set(p.gain_users)
        p.gain_stations = [s["name"] for s in stations]
        p.others = sorted((l for l in links if l["ue"] in users and l["id"] not in {x["id"] for x in sel}), key=lambda l: (order[l["station"]], l["id"]))
    if p.filters and not _can_keep(p.filters, diffuse):
        raise ExportError("the path selection is empty: " + ("filters.classes keeps diffuse paths only, and diffuse is none" if p.filters["classes"] == ["diffuse"] and diffuse == "none"
                          else "no path of these classes has one of these depths (the line of sight has 0 interactions, every other path at least 1)"))
    if p.filters and diffuse != "none" and ("diffuse" not in p.filters["classes"] or p.filters["depths"] == [0]):
        p.diffuse = "none"                           # nothing of the diffuse pass would be kept
    if p.diffuse != "none" and 2 not in info["passes"]:
        raise ExportError("this run has no diffuse pass; choose diffuse: none")
    if p.solves_diffuse:
        _can_solve(p, stations)
    elif p.diffuse != "none" and channels:
        _can_use_stored(p, stations)
    if p.layout == "dataset":
        _episodes(p, _int(get("episode_ms", 1000), "episode_ms", 1), str(get("split", "test")))
    return p


def _sites(p: Plan, stations: list) -> dict:
    """The sites whose sectors are joined: {name: the names of its sectors}."""
    sites = {}
    for s in sorted((s for s in stations if "site" in s), key=lambda s: s["sector"]):
        sites.setdefault(s["site"], []).append(s["name"])
    if not sites:
        raise ExportError("join_sectors: this run has no site with several sectors")
    if twice := [s["name"] for s in stations if s["name"] in sites]:
        raise ExportError(f"join_sectors: {twice[0]} is the name of a site and of a station of this run, so the two could not be told apart")
    linked = {(l["station"], l["ue"]) for l in p.links}
    for site, sectors in sites.items():
        for ue in sorted({ue for s, ue in linked if s in sectors}):
            lacking = [s for s in sectors if (s, ue) not in linked]
            if lacking:
                raise ExportError(f"join_sectors: user {ue} is chosen at some sectors of {site} only; choose its link to {' and '.join(lacking)} as well")
    return sites


def _can_use_stored(p: Plan, stations: list):
    """Refuse antennas for which the stored diffuse paths do not hold, and say what would work."""
    computed = {l["station"] for l in [*p.links, *p.others]}
    for s in sorted((s for s in stations if s["name"] in computed), key=lambda s: s["name"] not in p.antennas):          # the exported first
        why = diffuse_mismatch(s, *p.antenna(s["name"]))
        if not why:
            continue
        try:
            _can_solve(p, stations)
            advice = "full (solved again for this antenna) or none" if p.moving else "none"
        except ExportError:
            advice = "none"
        raise ExportError(("" if s["name"] in p.antennas else "station_gain needs the diffuse paths of every station, and ") + why
                          + (f" (station {s['name']})" if p.own_antennas else "") + f"; choose diffuse: {advice}")


def _can_solve(p: Plan, stations: list):
    """Refuse antennas for which the diffuse paths cannot be solved again, or not written into tables."""
    names = {l["station"] for l in [*p.links, *p.others]}
    for s in stations:
        if s["name"] not in names:
            continue
        antenna, turned = p.antenna(s["name"])
        if why := unsolvable(antenna):
            raise ExportError(f"{why}; choose diffuse: none")
        kinds = diffuse_kinds(Antenna.of(antenna, C0 / p.carrier_hz), np.asarray(s["orientation"], float) if turned is None else turned)
        if p.paths and s["name"] in p.antennas and len(kinds) > 1:
            raise ExportError(f"the elements of station {s['name']} point in {len(kinds)} ways or polarisations, and each has diffuse paths of its own, which one table "
                              "cannot hold: leave out the path tables, or choose diffuse: none")


def _can_keep(filters: dict, diffuse: str) -> bool:
    """Whether any path can pass the filters: the line of sight has no interaction, every other path at least one."""
    depths = filters["depths"]
    fits = lambda c: depths is None or (0 in depths if c == "los" else any(d > 0 for d in depths))
    return any(fits(c) and (c != "diffuse" or diffuse != "none") for c in filters["classes"])


def _episodes(p: Plan, episode_ms: int, split: str):
    if not p.channels or p.freq != "rbg":
        raise ExportError("a training dataset holds channels at RBG centres: turn channels on and choose freq: rbg")
    if not split.replace("_", "").replace("-", "").isalnum():
        raise ExportError(f"split must be a plain name such as train, val or test, got {split!r}")
    users = {}
    for l in p.written:
        users.setdefault(l["station"], []).append(l)
    n = {s: len(v) for s, v in users.items()}
    if len(set(n.values())) != 1:
        raise ExportError("a training dataset needs the same number of users at every station; now "
                          + ", ".join(f"{s}: {k}" for s, k in n.items()))
    if len({p.ports_of(s) for s in users}) > 1:
        raise ExportError(f"a training dataset needs the same number of ports at every station; now {', '.join(f'{s}: {p.ports_of(s)}' for s in users)}")
    if episode_ms * 1000 % round(p.step_ms * 1000):
        raise ExportError(f"an episode of {episode_ms} ms is not a whole number of steps of {p.step_ms:g} ms")
    T = int(round(episode_ms / p.step_ms))
    E = len(p.ticks) // T if T else 0
    if E < 1:
        raise ExportError(f"the time range holds no whole episode of {episode_ms} ms")
    p.users = {s: sorted(v, key=lambda l: l["ue"]) for s, v in users.items()}
    p.ticks_per_episode, p.split = T, split
    p.ticks = p.ticks[:E * T]
    p.episodes = [{"station": s, "start_ms": p.ticks[e * T]} for s in users for e in range(E)]
