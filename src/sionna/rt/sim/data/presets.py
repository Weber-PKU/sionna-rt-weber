"""Antennas to start from: regular arrays, panels, subarrays, rings, a phone, a fixed terminal.

    PRESETS              every preset: its label, for whom it is, its settings, ready-made choices
    PATTERN_INFO, POLARIZATION_INFO    the elements there are, in words
    build()              the antenna of a preset, as a request takes it, and the outline of the thing it stands on
    as_elements()        any antenna of a request as a list of elements, to change them one by one

Values follow TR 38.901 V19.6 where it has them (`source`); all others are common choices.
"""
from __future__ import annotations

import math

from .antenna import FEEDS, PATTERNS, Antenna, check_number, check_pattern, known, three_numbers
from .devices import C0, ArraySpec

PATTERN_INFO = [
    {"id": "iso", "label": "Isotropic", "peak_dbi": 0.0, "what": "Radiates alike in all directions."},
    {"id": "dipole", "label": "Short dipole", "peak_dbi": 1.76, "what": "Much shorter than a wave, upright: nothing along its axis."},
    {"id": "hw_dipole", "label": "Half-wave dipole", "peak_dbi": 2.16, "what": "Upright, strongest all around the horizon."},
    {"id": "monopole", "label": "Quarter-wave monopole", "peak_dbi": 5.17, "what": "Upright on a wide metal sheet: nothing below it."},
    {"id": "patch", "label": "Patch", "peak_dbi": 7.01, "what": "A square patch on a wide metal sheet: one broad lobe to the front, nothing behind.", "source": "Balanis, Antenna Theory, 14.2; permittivity 2.2"},
    {"id": "tr38901", "label": "3GPP station element", "peak_dbi": 8.0, "what": "A lobe of 65 degrees.", "source": "TR 38.901 Table 7.3-1"},
    {"id": "handheld", "label": "3GPP phone element", "peak_dbi": 5.3, "what": "A lobe of 125 degrees, 22.5 dB less behind.", "source": "TR 38.901 Table 7.3-2"},
    {"id": "cos<n>", "label": "Cosine lobe", "peak_dbi": None, "what": "Power as cos^n of the angle from the front, nothing behind: the larger n, the narrower.", "n": {"min": 1, "max": 40, "default": 4}},
]
POLARIZATION_INFO = [
    {"id": "V", "label": "Vertical", "feeds": 1}, {"id": "H", "label": "Horizontal", "feeds": 1}, {"id": "VH", "label": "V and H", "feeds": 2},
    {"id": "cross", "label": "±45°", "feeds": 2}, {"id": "R", "label": "Right circular", "feeds": 1}, {"id": "L", "label": "Left circular", "feeds": 1},
    {"id": "RL", "label": "Right and left circular", "feeds": 2},
]


def _p(name, label, kind, default, *, min=None, max=None, unit="", choices=None, words=None):
    return {"name": name, "label": label, "kind": kind, "default": default, "min": min, "max": max, "unit": unit, "choices": choices, "words": words}


_count = lambda name, label, default, most=64: _p(name, label, "integer", default, min=1, max=most)
_space = lambda name, label, default=0.5: _p(name, label, "number", default, min=0.01, max=10, unit="wavelengths")
_element = lambda pattern, polarization: [_p("pattern", "Element", "pattern", pattern, choices=list(PATTERNS)),
                                          _p("polarization", "Polarisation", "choice", polarization, choices=list(FEEDS), words=[x["label"] for x in POLARIZATION_INFO])]
BOTH, STATION, USER = ["station", "user"], ["station"], ["user"]
PRESETS = [
    {"id": "single", "label": "One element", "for": BOTH, "what": "A single point with one or two ports.", "params": _element("iso", "cross"),
     "quick": [{"label": "Isotropic ±45°", "for": USER, "params": {}}, {"label": "Omni small cell", "for": STATION, "params": {"pattern": "hw_dipole", "polarization": "V"}}]},
    {"id": "array", "label": "Array", "for": BOTH, "what": "Rows and columns at even distances.",
     "params": [_count("num_rows", "Rows", 2), _count("num_cols", "Columns", 2), _space("vertical_spacing", "Row spacing"), _space("horizontal_spacing", "Column spacing"), *_element("iso", "VH")],
     "quick": [{"label": "2 × 2 V/H, 8 ports", "for": USER, "params": {}},
               {"label": "4 × 8 ±45°, 64 ports", "for": STATION, "params": {"num_rows": 4, "num_cols": 8, "pattern": "tr38901", "polarization": "cross"}}]},
    {"id": "line", "label": "Line", "for": BOTH, "what": "Elements in a row, side by side or above each other.",
     "params": [_count("count", "Elements", 4), _space("spacing", "Spacing"), _p("axis", "Runs", "choice", "horizontal", choices=["horizontal", "vertical"], words=["sideways", "upwards"]), *_element("iso", "V")], "quick": []},
    {"id": "ring", "label": "Ring", "for": BOTH, "what": "Elements on a circle around the mast.",
     "params": [_count("count", "Elements", 8), _space("spacing", "Spacing between neighbours"), _p("outward", "Elements face outwards", "switch", True), *_element("patch", "V")], "quick": []},
    {"id": "panels", "label": "Several panels", "for": STATION, "what": "Equal panels next to and above each other.", "source": "TR 38.901 Figure 7.3-1",
     "params": [_count("panels_v", "Panels above each other", 1, 8), _count("panels_h", "Panels side by side", 2, 8), _count("num_rows", "Rows of a panel", 4), _count("num_cols", "Columns of a panel", 4),
                _space("vertical_spacing", "Row spacing"), _space("horizontal_spacing", "Column spacing"), _space("pitch_v", "From panel to panel, upwards", 2.5), _space("pitch_h", "From panel to panel, sideways", 2.5),
                *_element("tr38901", "cross")], "quick": []},
    {"id": "subarrays", "label": "Subarrays", "for": STATION, "what": "Elements above each other share a port, so many elements need few ports.", "source": "TR 38.901 (7.3-1)",
     "params": [_count("num_rows", "Rows", 8), _count("num_cols", "Columns", 8), _count("rows_per_port", "Rows that share a port", 4), _space("vertical_spacing", "Row spacing"), _space("horizontal_spacing", "Column spacing"),
                _p("tilt_deg", "Electrical downtilt", "number", 0, min=-60, max=60, unit="degrees"), *_element("tr38901", "cross")],
     "quick": [{"label": "8 × 8 ±45°, 32 ports", "for": STATION, "params": {}}]},
    {"id": "handheld", "label": "Phone", "for": USER, "what": "A phone of 15 × 7 cm lying flat, its length along the x axis, with antennas at its corners and edges that all look outwards.",
     "source": "TR 38.901, 7.3 and Table A.6-1; losses by hands: Table 7.6.14.2-2",
     "params": [_p("places", "Antennas used", "places", [1, 2, 3, 4, 5, 6, 7, 8], min=1, max=8),
                _p("feeds", "Ports of an antenna", "choice", 1, choices=[1, 2], words=["one", "two (3GPP: not meant below 7 GHz)"]),
                _p("grip", "Held", "choice", "none", choices=["none", "one_hand", "two_hands", "head_and_hand"], words=["in no hand", "in one hand", "in both hands", "at the head"])],
     "quick": [{"label": "8 antennas", "for": USER, "params": {}}, {"label": "4 antennas", "for": USER, "params": {"places": [1, 7, 3, 5]}}]},
    {"id": "cpe", "label": "Fixed terminal", "for": USER, "what": "A box of 20 × 20 cm at a window or wall: corners 1 to 4, edges 5 to 8, centre 9. All antennas look to the front.",
     "source": "size and places: TR 38.901, 7.3; element: our choice",
     "params": [_p("places", "Places used", "places", [1, 2, 3, 4], min=1, max=9), *_element("patch", "VH")], "quick": [{"label": "4 places, 8 ports", "for": USER, "params": {}}]},
]
_BY_ID = {p["id"]: p for p in PRESETS}

# TR 38.901 Table A.6-1: x and y in cm and the bearing in degrees of antennas 1 to 8; tilt 0, roll 90 (45 with two ports, Table A.6-2).
PHONE = ((-7.5, -3.5, -155), (0, -3.5, -90), (7.5, -3.5, -25), (7.5, 0, 0), (7.5, 3.5, 25), (0, 3.5, 90), (-7.5, 3.5, 155), (-7.5, 0, 180))
# Table 7.6.14.2-2: loss in dB of antennas 1 to 8 by band in GHz. Below 1 GHz it is given for antennas 4 and 8 only.
GRIPS = {"one_hand": {(1, 8.4): (0.7, 4.1, 3.3, 7.2, 10.8, 9.1, 0.7, 0.6), (14.5, 15.5): (1.0, 2.4, 3.8, 3.6, 3.8, 2.4, 1.0, 1.0), (0, 1): (None, None, None, 13.6, None, None, None, 2.4)},
         "two_hands": {(1, 8.4): (11.0, 1.1, 10.5, 5.6, 1.5, 1.4, 1.3, 6.2), (14.5, 15.5): (3.8, 3.8, 3.8, 2.6, 1.0, 1.0, 1.0, 2.6), (0, 1): (None, None, None, 5.8, None, None, None, 5.6)},
         "head_and_hand": {(1, 8.4): (3.7, 4.6, 4.3, 7.8, 11.7, 10.1, 2.9, 4.2), (14.5, 15.5): (4.0, 3.7, 3.3, 3.3, 3.3, 3.7, 4.0, 4.0), (0, 1): (None, None, None, 15.1, None, None, None, 4.9)}}


def build(preset: str, params: dict | None, carrier_hz: float) -> dict:
    """{"antenna": what a request takes, "outline": boxes [{center, size}] in metres in the antenna's frame}. ValueError: a
    setting is unknown or out of range."""
    if preset not in _BY_ID:
        raise ValueError(f"there is no preset {preset!r}; there are {', '.join(_BY_ID)}")
    p, lam = _checked(_BY_ID[preset], params or {}), C0 / carrier_hz
    made = globals()[f"_{preset}"](p, lam, carrier_hz)
    antenna, outline = made if isinstance(made, tuple) else (made, None)
    whole = _spec(antenna, lam)                                                 # refuses what no request may hold
    return {"antenna": antenna, "outline": outline or [_board(whole, lam)]}


def as_elements(antenna: dict, carrier_hz: float) -> dict:
    """{elements, unit} of an antenna given as rows and columns or as elements; its orientation_deg stays as it is. What an array leaves
    out is that of a single element here, not the run's: complete it first."""
    antenna = {k: v for k, v in antenna.items() if v is not None}
    turn = {"orientation_deg": three_numbers(antenna["orientation_deg"], "orientation_deg")} if antenna.get("orientation_deg") is not None else {}
    return {**_spec({k: v for k, v in antenna.items() if k != "orientation_deg"}, C0 / carrier_hz).to_dict(), **turn}


def _spec(antenna: dict, lam: float) -> Antenna:
    return Antenna.of(antenna if antenna.get("elements") is not None else ArraySpec.from_dict(antenna), lam)


def _checked(preset: dict, given: dict) -> dict:
    known_ = {p["name"]: p for p in preset["params"]}
    if unknown := sorted(set(given) - set(known_)):
        raise ValueError(f"the preset {preset['id']} has no setting {unknown[0]!r}; it has {', '.join(known_)}")
    return {name: _value(p, p["default"] if given.get(name) is None else given[name]) for name, p in known_.items()}


def _value(p: dict, v):
    kind, name, number = p["kind"], p["name"], lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    if kind == "switch" and isinstance(v, bool) or kind == "choice" and v in p["choices"] and not isinstance(v, bool):
        return v
    if kind == "pattern" and isinstance(v, str):
        check_pattern(v, name)
        if known(v):
            return v
    if kind in ("integer", "number") and number(v) and p["min"] <= v <= p["max"] and (kind == "number" or v == int(v)):
        return int(v) if kind == "integer" else float(v)
    if kind == "places" and isinstance(v, (list, tuple)) and v and all(number(x) and x == int(x) and p["min"] <= x <= p["max"] for x in v) and len(set(v)) == len(v):
        return [int(x) for x in v]
    wanted = {"switch": "true or false", "choice": f"one of {p['choices']}", "pattern": f"one of {', '.join(PATTERNS)}",
              "places": f"different numbers from {p['min']} to {p['max']}"}.get(kind) or f"{'a whole number' if kind == 'integer' else 'a number'} from {p['min']} to {p['max']}"
    raise ValueError(f"{name} must be {wanted}, not {v!r}")


def _board(antenna: Antenna, lam: float) -> dict:
    """A board behind the elements, a quarter wave larger on every side."""
    low, high = antenna.positions.min(0), antenna.positions.max(0)
    return {"center": ((low + high) / 2).tolist(), "size": [float(high[0] - low[0]), *(float(x) + lam / 2 for x in (high - low)[1:])]}


# ------------------------------------------------------------------------------------------------ the presets
_radiator = lambda p: {"pattern": p["pattern"], "polarization": p["polarization"]}


def _array(p, lam, carrier_hz):
    return p


def _single(p, lam, carrier_hz):
    return {"num_rows": 1, "num_cols": 1, "vertical_spacing": 0.5, "horizontal_spacing": 0.5, **p}


def _line(p, lam, carrier_hz):
    flat = p["axis"] == "horizontal"
    return {"num_rows": 1 if flat else p["count"], "num_cols": p["count"] if flat else 1, "vertical_spacing": p["spacing"], "horizontal_spacing": p["spacing"], **_radiator(p)}


def _ring(p, lam, carrier_hz):
    n = p["count"]
    radius = p["spacing"] * lam / (2 * math.sin(math.pi / n)) if n > 1 else 0.0
    at = [2 * math.pi * k / n for k in range(n)]
    elements = [{"position": [radius * math.cos(a), radius * math.sin(a), 0.0], "orientation_deg": [math.degrees(a) if p["outward"] else 0.0, 0.0, 0.0], **_radiator(p)} for a in at]
    return {"elements": elements, "unit": "m"}, [{"center": [0, 0, 0], "size": [1.6 * radius, 1.6 * radius, lam / 2]}]


def _places(p, lam) -> list:
    return [[0.0, (c - (p["num_cols"] - 1) / 2) * p["horizontal_spacing"] * lam, ((p["num_rows"] - 1) / 2 - r) * p["vertical_spacing"] * lam]
            for c in range(p["num_cols"]) for r in range(p["num_rows"])]


def _panels(p, lam, carrier_hz):
    elements, outline = [], []
    check_number(p["panels_v"] * p["panels_h"] * p["num_rows"] * p["num_cols"])
    for along, pitch, count, spacing, panels in (("pitch_v", p["pitch_v"], p["num_rows"], p["vertical_spacing"], p["panels_v"]), ("pitch_h", p["pitch_h"], p["num_cols"], p["horizontal_spacing"], p["panels_h"])):
        if panels > 1 and pitch < count * spacing - 1e-9:
            raise ValueError(f"{along} must be at least {count * spacing:g} wavelengths, or the panels overlap")
    size = [0.0, p["num_cols"] * p["horizontal_spacing"] * lam, p["num_rows"] * p["vertical_spacing"] * lam]
    for h in range(p["panels_h"]):
        for v in range(p["panels_v"]):
            y, z = (h - (p["panels_h"] - 1) / 2) * p["pitch_h"] * lam, ((p["panels_v"] - 1) / 2 - v) * p["pitch_v"] * lam
            elements += [{"position": [x, b + y, c + z], **_radiator(p)} for x, b, c in _places(p, lam)]
            outline.append({"center": [0.0, y, z], "size": size})
    return {"elements": elements, "unit": "m"}, outline


def _subarrays(p, lam, carrier_hz):
    per, rows = p["rows_per_port"], p["num_rows"]
    if rows % per:
        raise ValueError(f"rows_per_port must divide the {rows} rows, and {per} does not")
    elements = []
    for k, place in enumerate(_places(p, lam)):
        row, group = k % rows, k // per
        up = ((per - 1) / 2 - row % per) * p["vertical_spacing"]                # above the middle of its subarray, in wavelengths
        elements.append({"position": place, **_radiator(p), "port": group, "phase_deg": 360 * up * math.sin(math.radians(p["tilt_deg"]))})
    return {"elements": elements, "unit": "m"}


def _handheld(p, lam, carrier_hz):
    loss = [0.0] * 8
    if p["grip"] != "none":
        ghz = carrier_hz / 1e9
        loss = next((v for (lo, hi), v in GRIPS[p["grip"]].items() if lo <= ghz <= hi), None)
        if loss is None:
            raise ValueError(f"3GPP gives losses by hands up to 8.4 GHz and from 14.5 to 15.5 GHz, not at {ghz:g} GHz: choose grip none")
        if any(loss[n - 1] is None for n in p["places"]):
            raise ValueError("below 1 GHz 3GPP gives losses by hands for antennas 4 and 8 only")
    two = p["feeds"] == 2
    elements = []
    for n in p["places"]:
        x, y, bearing = PHONE[n - 1]
        elements.append({"position": [x / 100, y / 100, 0.0], "orientation_deg": [bearing, 0, 45 if two else 90], "pattern": "handheld",
                         "polarization": "VH" if two else "V", "gain_db": -loss[n - 1]})
    return {"elements": elements, "unit": "m"}, [{"center": [0, 0, 0], "size": [0.15, 0.07, 0.0]}]


def _cpe(p, lam, carrier_hz):
    grid = [(1, 1), (-1, 1), (1, -1), (-1, -1), (0, 1), (1, 0), (-1, 0), (0, -1), (0, 0)]           # left (+y) or right, top or bottom
    elements = [{"position": [0.0, 0.1 * grid[n - 1][0], 0.1 * grid[n - 1][1]], **_radiator(p)} for n in p["places"]]
    return {"elements": elements, "unit": "m"}, [{"center": [0, 0, 0], "size": [0.0, 0.2, 0.2]}]
