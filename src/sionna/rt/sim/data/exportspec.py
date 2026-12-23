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
    settings    {bs: {num_rows, num_cols, vertical_spacing, horizontal_spacing, pattern, polarization, orientation_deg},
                ue: {pattern, polarization, orientation_deg}, freq: {num_prb, scs_khz, rbg_size},
                tau_ref: "absolute" | "los"} [as in the run]
    layout      "links": one H_link<id>.npy [tick, frequency, user port, station port] per link;
                "dataset": one <split>.pt with H [episode, tick, user, RBG, station port], the training data layout of
                eiw_mac: an episode is one station over episode_ms ["links"]
    episode_ms, split   dataset layout only [1000, "test"]
    user_ports  dataset layout only: "combined" to one layer, or "both", which adds a user-port axis before the last
                ["combined"]
    station_gain  also write how strongly each chosen user receives every station of the run, whichever links are chosen
                [true for the dataset layout, else false]
"""
from __future__ import annotations

import difflib
import math
from dataclasses import dataclass, field

import numpy as np

from . import clock
from .channel import TAU_REFS, diffuse_mismatch, prb_centres, rbg_centres
from .devices import C0, ArraySpec
from .fields import PATTERNS, POLARIZATIONS
from .rawpaths import path_class

INTERFACE = 7                 # raised when the request, the export's files or an answer of the command line change shape
CLASSES = ("los", "specular", "diffraction", "diffuse")
DIFFUSE = ("none", "preview", "full")
FIELDS = {"links", "t0_ms", "t1_ms", "step_ms", "channels", "paths", "freq", "diffuse", "filters", "settings", "layout",
          "episode_ms", "split", "user_ports", "station_gain", "device"}
SETTINGS = {"bs": {"num_rows", "num_cols", "vertical_spacing", "horizontal_spacing", "pattern", "polarization", "orientation_deg"},
            "ue": {"pattern", "polarization", "orientation_deg"}, "freq": {"num_prb", "scs_khz", "rbg_size"}}
SCS_KHZ = (15, 30, 60, 120)
PORT_ORDER = "user port: slant; station port: slant, then panel element (column by column, top row first), as in synth.py"


class ExportError(ValueError):
    """The request cannot be carried out; the message says why and what would work."""


def classify(types) -> np.ndarray:
    """Class of each path from its interaction types [N, d], an index into CLASSES; transmissions count as specular."""
    return np.array([0, 1, 2, 1, 3], np.int8)[path_class(types)]


def facts(freqs, num_prb: int, scs_hz: float, rbg_size: int, bs: ArraySpec, ue: ArraySpec, carrier_hz: float) -> dict:
    """The numbers a reader of the channel asks for first: grid, bandwidth, spacing, ports, element spacing."""
    lam = C0 / carrier_hz
    full, rest = divmod(num_prb, rbg_size)
    return {"carrier_hz": carrier_hz, "wavelength_m": lam, "bandwidth_hz": num_prb * 12 * scs_hz, "prb_hz": 12 * scs_hz,
            "scs_hz": scs_hz, "num_prb": num_prb, "rbg_size": rbg_size, "rbgs": full + (rest > 0),
            "rbg_hz": rbg_size * 12 * scs_hz, "last_rbg_hz": (rest or rbg_size) * 12 * scs_hz,
            "points": len(freqs), "spacing_hz": float(freqs[1] - freqs[0]) if len(freqs) > 1 else None,
            "first_hz": float(freqs[0]), "last_hz": float(freqs[-1]),
            "station_ports": bs.num_ports, "user_ports": ue.num_slants,
            "element_spacing_m": [bs.vertical_spacing * lam, bs.horizontal_spacing * lam]}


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
    bs_array: ArraySpec
    bs_orientation: np.ndarray | None     # rad; None: the station's own
    ue_element: ArraySpec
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

    @property
    def gain_users(self) -> list:
        """The users of the chosen links, by number."""
        return sorted({l["ue"] for l in self.links})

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
        """Ports of one link's channel: UE slants x station ports."""
        return self.ue_element.num_slants * self.bs_array.num_ports

    @property
    def shape(self) -> list:
        """Shape of one channel array (per link, or of the dataset)."""
        if self.layout == "dataset":
            n = len(next(iter(self.users.values())))
            q = [self.ue_element.num_slants] if self.user_ports == "both" else []
            return [len(self.episodes), self.ticks_per_episode, n, self.F, *q, self.bs_array.num_ports]
        return [len(self.ticks), self.F, self.ue_element.num_slants, self.bs_array.num_ports]

    @property
    def axes(self) -> list:
        if self.layout == "dataset":
            return ["episode", "tick", "user", "RBG", *(["user port"] if self.user_ports == "both" else []), "station port"]
        return ["tick", "frequency", "user port", "station port"]

    def bytes_h(self) -> int:
        n = 1 if self.layout == "dataset" else len(self.links)
        return 8 * n * math.prod(self.shape) if self.channels else 0

    def bytes_peak(self) -> int:
        """Of the channels on disk while they are written. A dataset is filled as one file and then written into another."""
        return self.bytes_h() * (2 if self.layout == "dataset" else 1)

    def summary(self) -> dict:
        return {"links": len(self.links), "links_computed": len(self.links) + len(self.others), "station_gain": self.station_gain, "ticks": len(self.ticks), "F": self.F, "K": self.K, "shape": self.shape,
                "axes": self.axes, "bytes_H": self.bytes_h(), "bytes_peak": self.bytes_peak(), "layout": self.layout, "diffuse": self.diffuse,
                "channels": self.channels, "paths": self.paths, "step_ms": self.step_ms,
                "facts": facts(self.freqs, self.num_prb, self.scs_hz, self.rbg_size, self.bs_array, self.ue_element,
                               self.carrier_hz),
                "stations": sorted({l["station"] for l in self.links})}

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
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or int(v) != v:
        raise ExportError(f"{name} must be an integer, got {v!r}")
    if lo is not None and v < lo:
        raise ExportError(f"{name} must be at least {lo}, got {v!r}")
    if hi is not None and v > hi:
        raise ExportError(f"{name} must be at most {hi}, got {v!r}")
    return int(v)


def _choice(v, name, choices):
    if v not in choices:
        raise ExportError(f"{name} must be one of {list(choices)}, got {v!r}")
    return v


def _angles(v, name):
    if v is None:
        return None
    if not isinstance(v, (list, tuple)) or len(v) != 3 or not all(isinstance(x, (int, float)) for x in v):
        raise ExportError(f"{name} must be three angles in degrees")
    return np.radians(np.asarray(v, float))


def _array(base: dict, over: dict, keys, what) -> ArraySpec:
    d = {**base, **{k: over[k] for k in keys if over.get(k) is not None}}
    _choice(d["pattern"], f"{what}.pattern", PATTERNS)
    _choice(d["polarization"], f"{what}.polarization", POLARIZATIONS)
    for k in ("num_rows", "num_cols"):
        d[k] = _int(d.get(k, 1), f"{what}.{k}", 1, 64)
    for k in ("vertical_spacing", "horizontal_spacing"):
        d[k] = _num(d.get(k, 0.5), f"{what}.{k}", 0.01, 10)
    return ArraySpec.from_dict(d)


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
    if isinstance(step, bool) or not isinstance(step, (int, float)) or step <= 0 or abs(step * 1000 / us - round(step * 1000 / us)) > 1e-6:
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
    _known(S, {*SETTINGS, "tau_ref"}, "settings.")
    for k, known in SETTINGS.items():
        _known(S.get(k) or {}, known, f"settings.{k}.")
    sb, su, sf = S.get("bs") or {}, S.get("ue") or {}, S.get("freq") or {}
    sysd = info.get("system") or {}
    bs = _array(sysd["panel"], sb, ("num_rows", "num_cols", "vertical_spacing", "horizontal_spacing", "pattern",
                                    "polarization"), "bs")
    ue = _array({**sysd["ue"], "num_rows": 1, "num_cols": 1}, su, ("pattern", "polarization"), "ue")
    nprb = _int(sf.get("num_prb") or sysd.get("num_prb", 106), "freq.num_prb", 1, 275)
    scs = float(_choice(sf["scs_khz"], "freq.scs_khz", SCS_KHZ)) * 1e3 if sf.get("scs_khz") else float(sysd.get("scs_hz", 15e3))
    rbg = _int(sf.get("rbg_size") or sysd.get("rbg_size", 8), "freq.rbg_size", 1, 32)
    freq = _choice(get("freq", "rbg"), "freq", ("rbg", "prb"))
    diffuse = _choice(get("diffuse", "none"), "diffuse", DIFFUSE)
    bs_ort = _angles(sb.get("orientation_deg"), "bs.orientation_deg")
    channels, paths = bool(get("channels", True)), bool(get("paths", False))
    if not (channels or paths):
        raise ExportError("choose channels, path tables or both")
    if diffuse != "none" and 2 not in info["passes"]:
        raise ExportError("this run has no diffuse pass; choose diffuse: none")
    if diffuse != "none" and channels and not (moving and diffuse == "full"):            # stored paths, which hold for one antenna
        chosen = {l["station"] for l in sel}
        why = next(filter(None, (diffuse_mismatch(s, bs, bs_ort) for s in stations if s["name"] in chosen)), None)
        if why:
            raise ExportError(f"{why}; choose diffuse: " + ("full (solved again for this antenna) or none" if moving else "none"))
    p = Plan(links=sel, ticks=[clock.ms_of(k, 1) for k in range(t0 * 1000, t1 * 1000 + 1, n_us)], step_ms=clock.ms_of(n_us, 1), channels=channels, paths=paths, freq=freq,
             freqs=prb_centres(nprb, scs) if freq == "prb" else rbg_centres(nprb, scs, rbg), num_prb=nprb, scs_hz=scs,
             rbg_size=rbg, diffuse=diffuse, moving=moving, filters=_filters(spec.get("filters"), set(material_names(objects).values())),
             bs_array=bs, bs_orientation=bs_ort, ue_element=ue,
             ue_orientation=_angles(su.get("orientation_deg"), "ue.orientation_deg"),
             tau_ref=_choice(S.get("tau_ref") or "absolute", "tau_ref", TAU_REFS),
             layout=_choice(get("layout", "links"), "layout", ("links", "dataset")), carrier_hz=float(info["frequency_hz"]),
             user_ports=_choice(get("user_ports", "combined"), "user_ports", ("combined", "both")),
             device=get("device", "cuda"))
    p.station_gain = bool(get("station_gain", p.layout == "dataset"))
    if p.station_gain:
        if not channels:
            raise ExportError("station_gain is the mean power of channels: turn channels on, or leave it out")
        users = set(p.gain_users)
        p.gain_stations = [s["name"] for s in stations]
        p.others = sorted((l for l in links if l["ue"] in users and l["id"] not in {x["id"] for x in sel}), key=lambda l: (order[l["station"]], l["id"]))
        if diffuse != "none" and not (moving and diffuse == "full"):
            why = next(filter(None, (diffuse_mismatch(s, bs, bs_ort) for s in stations)), None)
            if why:
                raise ExportError(f"station_gain needs the diffuse paths of every station, and {why}")
    if p.filters and not _can_keep(p.filters, diffuse):
        raise ExportError("the path selection is empty: " + ("filters.classes keeps diffuse paths only, and diffuse is none" if p.filters["classes"] == ["diffuse"] and diffuse == "none"
                          else "no path of these classes has one of these depths (the line of sight has 0 interactions, every other path at least 1)"))
    if p.filters and diffuse != "none" and "diffuse" not in p.filters["classes"]:
        p.diffuse = "none"                           # nothing of the diffuse pass would be kept
    if p.layout == "dataset":
        _episodes(p, _int(get("episode_ms", 1000), "episode_ms", 1), str(get("split", "test")))
    return p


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
    for l in p.links:
        users.setdefault(l["station"], []).append(l)
    n = {s: len(v) for s, v in users.items()}
    if len(set(n.values())) != 1:
        raise ExportError("a training dataset needs the same number of users at every station; now "
                          + ", ".join(f"{s}: {k}" for s, k in n.items()))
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
