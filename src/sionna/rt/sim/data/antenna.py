"""An antenna as a list of elements: where each one is, which way it points, how it radiates and which port it feeds.

    Antenna            the elements of a station or of a user, in metres, in the antenna's own frame
    Antenna.of()       the same from an ArraySpec, or from the fields of a request
    amplitude()        how the elements of a pattern radiate
    far_field_m()      from which distance on one direction holds for the whole antenna

The frame is Sionna's: the antenna looks along +x, y is to its left, z is up. A regular array (ArraySpec) is one way to fill the
list; presets.py has others. An element has one feed or two, by its polarisation, and every feed belongs to a port. The ports
count the first feeds of all elements, then the second ones, each in the order of the list, which for an array is Sionna's order.
Elements with the same `port` number are wired together: feeds of one kind make one port, each with the weight 1 / sqrt(number),
its own gain and its own phase (TR 38.901, 7.3.1). That keeps the sum of the squared weights, not the radiated power, which also
depends on where the elements are.
"""
from __future__ import annotations

import math
import re
import sys
from dataclasses import asdict, dataclass
from functools import cached_property

import numpy as np

from .devices import ArraySpec

_D = math.sqrt(0.5)
# The slants of the linear modes an element has, in rad from the vertical, as in Sionna; and what each feed excites of them. A wave
# of the feed R turns clockwise as seen from the antenna (right-handed, IEEE), for the time factor exp(+j w t) of all channels here.
SLANTS = {"V": (0.0,), "H": (np.pi / 2,), "VH": (0.0, np.pi / 2), "cross": (-np.pi / 4, np.pi / 4), "R": (0.0, np.pi / 2), "L": (0.0, np.pi / 2), "RL": (0.0, np.pi / 2)}
FEEDS = {"V": ((1,),), "H": ((1,),), "VH": ((1, 0), (0, 1)), "cross": ((1, 0), (0, 1)),
         "R": ((_D, -1j * _D),), "L": ((_D, 1j * _D),), "RL": ((_D, -1j * _D), (_D, 1j * _D))}
CIRCULAR = ("R", "L", "RL")
PATTERNS = ("iso", "dipole", "hw_dipole", "monopole", "tr38901", "handheld", "patch", "cos<n>")      # cos<n>: cos1 to cos40
SIONNA_HAS = ("iso", "dipole", "hw_dipole", "tr38901")           # the same there as here
_COSINE = re.compile(r"cos([1-9]|[1-3]\d|40)\Z")
PATCH_PERMITTIVITY = 2.2
UNITS = ("m", "wavelength")
MOST_ELEMENTS, MOST_PORTS = 4096, 8192              # an array of 64 x 64 with two feeds
SAME = 1e-6                           # two orientations closer than this are the same


# ------------------------------------------------------------------------------------------------ elements
@dataclass(frozen=True)
class Element:
    """One radiator. Position in the antenna's frame; yaw, pitch and roll in degrees turn it against the antenna."""
    position: tuple = (0.0, 0.0, 0.0)
    orientation_deg: tuple = (0.0, 0.0, 0.0)
    pattern: str = "iso"
    polarization: str = "V"
    port: int | None = None           # elements with the same number share their ports; None: ports of its own
    gain_db: float = 0.0              # on top of the pattern, negative for a loss
    phase_deg: float = 0.0

    @property
    def feeds(self) -> int:
        return len(FEEDS[self.polarization])


FIELDS = tuple(Element.__dataclass_fields__)


@dataclass(frozen=True)
class Kind:
    """The elements of an antenna that radiate alike: the same pattern, polarisation and orientation."""
    pattern: str
    polarization: str
    turn: np.ndarray                  # [3, 3] from the element's frame to the antenna's
    rows: np.ndarray                  # which elements


@dataclass(frozen=True)
class Antenna:
    """Elements with positions in metres. `kept` leaves some of them out without changing the ports of the others."""
    elements: tuple
    kept: tuple | None = None

    def __post_init__(self):
        if not self.elements:
            raise ValueError("an antenna needs at least one element")
        check_number(len(self.elements))
        for n, e in enumerate(self.elements):
            check_pattern(e.pattern, f"elements[{n}].pattern")
            if e.polarization not in FEEDS:
                raise ValueError(f"elements[{n}].polarization must be one of {', '.join(FEEDS)}, not {e.polarization!r}")
        if self.num_ports > MOST_PORTS:
            raise ValueError(f"an antenna may have {MOST_PORTS} ports at most, not {self.num_ports}")

    @staticmethod
    def of(antenna, wavelength_m: float) -> "Antenna":
        """An ArraySpec, whose spacings are in wavelengths, or the dictionary of a request {elements, unit}, as an Antenna."""
        if isinstance(antenna, Antenna):
            return antenna
        if isinstance(antenna, ArraySpec):
            check_array(antenna)
            return Antenna(tuple(Element(tuple(p), pattern=antenna.pattern, polarization=antenna.polarization)
                                 for p in (array_places(antenna) * wavelength_m).tolist()))
        unit = "m" if antenna.get("unit") is None else antenna["unit"]
        if unit not in UNITS:
            raise ValueError(f"unit must be {' or '.join(UNITS)}, not {unit!r}")
        if unknown := sorted(set(antenna) - {"elements", "unit"}):
            raise ValueError(f"an antenna made of elements has no field {unknown[0]!r}")
        if not isinstance(antenna["elements"], (list, tuple)):
            raise ValueError("elements must be a list")
        check_number(len(antenna["elements"]))
        return Antenna(tuple(_element(e, n, wavelength_m if unit == "wavelength" else 1.0) for n, e in enumerate(antenna["elements"])))

    def to_dict(self) -> dict:
        """As a request takes it, with every field, in metres."""
        return {"elements": [{**asdict(e), "position": list(e.position), "orientation_deg": list(e.orientation_deg)} for e in self.elements], "unit": "m"}

    # ------------------------------------------------------------------ ports
    @cached_property
    def ports(self) -> np.ndarray:
        """[element, 2]: the port that each feed belongs to, -1 for a feed the element does not have."""
        groups, table, n = {}, np.full((len(self.elements), 2), -1), 0
        for i, e in enumerate(self.elements):
            groups.setdefault(("own", i) if e.port is None else ("shared", e.port), []).append(i)
        for members in groups.values():
            if len({self.elements[i].feeds for i in members}) > 1:
                raise ValueError(f"the elements of port {self.elements[members[0]].port} must all have one feed, or all two")
        for feed in (0, 1):
            for members in groups.values():
                if self.elements[members[0]].feeds > feed:
                    table[members, feed], n = n, n + 1
        return table

    @property
    def num_ports(self) -> int:
        return int(self.ports.max()) + 1

    @cached_property
    def weights(self) -> np.ndarray:
        """[element] complex: gain and phase, and the share of an element in a port that it does not have alone."""
        shared = np.bincount(self.ports[:, 0])[self.ports[:, 0]]
        gain, phase = (np.array([getattr(e, k) for e in self.elements], float) for k in ("gain_db", "phase_deg"))
        return 10 ** (gain / 20) * np.exp(1j * np.radians(phase)) / np.sqrt(shared)

    # ------------------------------------------------------------------ geometry
    @cached_property
    def positions(self) -> np.ndarray:
        """[element, 3] in metres, in the antenna's frame."""
        return np.array([e.position for e in self.elements], float).reshape(-1, 3)

    @cached_property
    def kinds(self) -> list[Kind]:
        """The elements by how they radiate, without those left out."""
        groups = {}
        for i in range(len(self.elements)) if self.kept is None else self.kept:
            e = self.elements[i]
            groups.setdefault((e.pattern, e.polarization, tuple(float(x) for x in e.orientation_deg)), []).append(i)
        return [Kind(pattern, polarization, rotation(np.radians(turn)), np.array(rows)) for (pattern, polarization, turn), rows in groups.items()]

    def only(self, rows) -> "Antenna":
        """The antenna with these elements alone; the other ports stay and are silent."""
        if not len(rows):
            raise ValueError("at least one element must stay")
        return Antenna(self.elements, tuple(int(i) for i in rows))

    @property
    def aperture_m(self) -> float:
        """Twice the distance from the centre, for which paths are traced, to the farthest element."""
        return 2 * float(np.linalg.norm(self.positions, axis=1).max())


def check_number(elements: int):
    """Refuse more elements than an antenna may have, before any of them is made."""
    if elements > MOST_ELEMENTS:
        raise ValueError(f"an antenna may have {MOST_ELEMENTS} elements at most, not {elements}")


def check_array(array: ArraySpec):
    """Refuse rows and columns that are none, or too many, before anything is made of them."""
    for name in ("num_rows", "num_cols"):
        v = getattr(array, name)
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or v < 1:
            raise ValueError(f"{name} must be a whole number from 1 on, not {v!r}")
    check_number(int(array.num_rows) * int(array.num_cols))


def _element(e, n: int, scale: float) -> Element:
    where = f"elements[{n}]"
    if not isinstance(e, dict):
        raise ValueError(f"{where} must be an object")
    if unknown := sorted(set(e) - set(FIELDS)):
        raise ValueError(f"{where} has no field {unknown[0]!r}; it has {', '.join(FIELDS)}")
    e = {k: v for k, v in e.items() if v is not None}
    port = e.get("port")
    if port is not None and (isinstance(port, bool) or not isinstance(port, int)):
        raise ValueError(f"{where}.port must be a whole number")
    for k in ("pattern", "polarization"):
        if not isinstance(e.get(k, ""), str):
            raise ValueError(f"{where}.{k} must be a name")
    return Element(tuple(x * scale for x in _numbers(e.get("position", (0, 0, 0)), 3, f"{where}.position", 1e4)),
                   tuple(_numbers(e.get("orientation_deg", (0, 0, 0)), 3, f"{where}.orientation_deg", 1e4)),
                   e.get("pattern", "iso"), e.get("polarization", "V"), port,
                   _numbers([e.get("gain_db", 0)], 1, f"{where}.gain_db", 200)[0], _numbers([e.get("phase_deg", 0)], 1, f"{where}.phase_deg", 1e6)[0])


def three_numbers(v, what: str) -> list[float]:
    """A position or three angles, checked."""
    return _numbers(v, 3, what, 1e6)


def _numbers(v, n: int, what: str, most: float) -> list[float]:
    v = v.tolist() if isinstance(v, np.ndarray) else v
    good = isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) and not isinstance(x, bool) and abs(x) <= most for x in v)
    if not good:
        raise ValueError(f"{what} must be {'a number' if n == 1 else f'{n} numbers'} of at most {most:g}")
    return [float(x) for x in v]


def array_places(array: ArraySpec) -> np.ndarray:
    """[element, 3] in wavelengths: the elements of a regular array stand in the y-z plane and are numbered column by column from
    the top left, as in Sionna's PlanarArray."""
    check_array(array)
    row, col = np.tile(np.arange(array.num_rows), array.num_cols), np.repeat(np.arange(array.num_cols), array.num_rows)
    return np.stack([np.zeros(len(row)), array.horizontal_spacing * (col - (array.num_cols - 1) / 2),
                     -array.vertical_spacing * (row - (array.num_rows - 1) / 2)], -1)


# ------------------------------------------------------------------------------------------------ orientations
def rotation(o, xp=np):
    """TR 38.901 (7.1-4) for orientations [..., 3] (yaw, pitch, roll) in rad."""
    (sa, ca), (sb, cb), (sc, cc) = ((xp.sin(o[..., i]), xp.cos(o[..., i])) for i in range(3))
    return xp.stack([xp.stack([ca * cb, ca * sb * sc - sa * cc, ca * sb * cc + sa * sc], -1),
                     xp.stack([sa * cb, sa * sb * sc + ca * cc, sa * sb * cc - ca * sc], -1),
                     xp.stack([-sb, cb * sc, cb * cc], -1)], -2)


def angles(R) -> np.ndarray:
    """Yaw, pitch and roll in rad [..., 3] of rotations [..., 3, 3]: the inverse of rotation()."""
    R = np.asarray(R, float)
    flat = np.hypot(R[..., 0, 0], R[..., 1, 0])
    upright = flat < 1e-9                                                       # looks straight up or down: all of the turn is roll
    return np.stack([np.where(upright, 0.0, np.arctan2(R[..., 1, 0], R[..., 0, 0])), np.arctan2(-R[..., 2, 0], flat),
                     np.where(upright, np.arctan2(-R[..., 1, 2], R[..., 1, 1]), np.arctan2(R[..., 2, 1], R[..., 2, 2]))], -1)


def same_turn(a, b) -> bool:
    """Whether two rotations are the same."""
    return bool(np.abs(np.asarray(a) - np.asarray(b)).max() <= SAME)


# ------------------------------------------------------------------------------------------------ patterns
def known(pattern: str) -> bool:
    """Whether amplitude() has the pattern; any other must be registered in Sionna."""
    return pattern in PATTERNS[:-1] or bool(_COSINE.match(pattern))


def check_pattern(pattern: str, what: str):
    """Refuse a cosine out of range, an empty name, and a name that means one thing here and another in Sionna, where users
    register patterns of their own. Any other name not known here must be registered there."""
    if not pattern or re.fullmatch(r"cos\d*", pattern) and not _COSINE.match(pattern):
        raise ValueError(f"{what} must be one of {', '.join(PATTERNS)} with n from 1 to 40, not {pattern!r}")
    sionna = sys.modules.get("sionna.rt.antenna_pattern")                       # nothing is registered as long as it is not loaded
    if sionna and pattern not in SIONNA_HAS and known(pattern) and pattern in sionna.antenna_pattern_registry.list():
        raise ValueError(f"{what}: a pattern was registered in Sionna under the name {pattern!r}, which is one of ours; register it under another name")


def _lobe(xp, theta, phi, width_deg: float, floor_db: float, peak_dbi: float):
    """The lobe of TR 38.901, Tables 7.3-1 and 7.3-2, as a field amplitude."""
    w = np.radians(width_deg)
    down = xp.clip(12 * ((theta - np.pi / 2) / w) ** 2, None, floor_db) + xp.clip(12 * (phi / w) ** 2, None, floor_db)
    return 10 ** ((peak_dbi - xp.clip(down, None, floor_db)) / 20)


def _half_wave(xp, theta):
    st = xp.sin(theta)
    near = abs(st) < 1e-5
    return np.sqrt(1.643) * abs(xp.cos(np.pi / 2 * xp.cos(theta)) * xp.where(near, xp.ones_like(st), 1 / xp.where(near, xp.ones_like(st), st)))


def _patch(xp, across, along):
    """A square patch, half a wave long in its substrate, on a wide metal sheet (Balanis, Antenna Theory, 14.2: two slots).
    across, along: direction cosines along the patch's radiating edges and along its current, which runs with the slant."""
    side = np.pi / (2 * math.sqrt(PATCH_PERMITTIVITY))                          # k L / 2
    return xp.sqrt(xp.clip(1 - across ** 2, 0, None)) * xp.sinc(side * across / np.pi) * xp.cos(side * along)


def _directions(n: int):
    """Directions of a sphere and the solid angle of each, for integrals: x, y, z, weight."""
    z, w = np.polynomial.legendre.leggauss(n)
    phi = (np.arange(2 * n) + 0.5) * np.pi / n
    r = np.sqrt(1 - z ** 2)[:, None]
    return r * np.cos(phi), r * np.sin(phi), np.broadcast_to(z[:, None], (n, 2 * n)), np.broadcast_to(w[:, None] * np.pi / n, (n, 2 * n))


def _patch_gain() -> float:
    """The factor with which the patch radiates all the power it is given."""
    x, y, z, w = _directions(200)
    return math.sqrt(4 * np.pi / float((np.where(x > 0, _patch(np, y, z), 0) ** 2 * w).sum()))


_PATCH_GAIN = _patch_gain()


def amplitude(xp, pattern: str, theta, phi, slant: float = 0.0):
    """Field amplitude of an element towards theta, phi in rad in its own frame; the field itself has the direction of the slant,
    cos(slant) e_theta + sin(slant) e_phi (TR 38.901, polarisation model 2). xp is NumPy or torch. None for a pattern not known here."""
    if pattern == "iso":
        return xp.ones_like(theta)
    if pattern == "dipole":
        return np.sqrt(1.5) * abs(xp.sin(theta))
    if pattern == "hw_dipole":
        return _half_wave(xp, theta)
    if pattern == "monopole":                                                   # a quarter wave on a wide metal sheet, which mirrors it
        return xp.where(theta <= np.pi / 2 + 1e-9, np.sqrt(2) * _half_wave(xp, theta), xp.zeros_like(theta))
    if pattern == "tr38901":                                                    # TR 38.901 Table 7.3-1
        return _lobe(xp, theta, phi, 65.0, 30.0, 8.0)
    if pattern == "handheld":                                                   # TR 38.901 Table 7.3-2 (Release 19)
        return _lobe(xp, theta, phi, 125.0, 22.5, 5.3)
    if pattern == "patch":
        x, y, z = xp.sin(theta) * xp.cos(phi), xp.sin(theta) * xp.sin(phi), xp.cos(theta)
        c, s = math.cos(slant), math.sin(slant)
        return xp.where(x > 0, _PATCH_GAIN * _patch(xp, c * y + s * z, s * y - c * z), xp.zeros_like(theta))
    if m := _COSINE.match(pattern):                                             # power 2 (n + 1) cos^n in front, nothing behind
        n = int(m.group(1))
        return math.sqrt(2 * (n + 1)) * xp.clip(xp.sin(theta) * xp.cos(phi), 0, None) ** (n / 2)
    return None


def gain(antenna: Antenna, k, wavelength_m: float, weights=None) -> np.ndarray:
    """Power gain [N, port] of an antenna towards directions k [N, 3] in its own frame, both polarisations together; with weights
    [port] (complex, of unit length) the gain [N] of all ports sent together. For pictures of patterns; Sionna is not needed."""
    from .synth import NUMPY, own_fields
    F = own_fields(NUMPY, antenna, np.asarray(k, float).reshape(-1, 3), wavelength_m)                   # [N, port, theta and phi]
    if weights is not None:
        F = np.einsum("npc,p->nc", F, np.asarray(weights, complex))
    return (np.abs(F) ** 2).sum(-1)


# ------------------------------------------------------------------------------------------------ how far away is far
def far_field_m(aperture_m: float, wavelength_m: float) -> float:
    """2 D^2 / lambda: from here on one direction holds for all elements, within 22.5 degrees of phase."""
    return 2 * aperture_m ** 2 / wavelength_m


def phase_error_deg(aperture_m: float, wavelength_m: float, distance_m: float) -> float:
    """By how much the phase of the outermost element is off for a wave whose centre is so far away: pi D^2 / (4 lambda d)."""
    return float(np.degrees(np.pi * aperture_m ** 2 / (4 * wavelength_m * distance_m))) if distance_m > 0 else math.inf
