"""Exact and reference solutions for simple bodies, in double precision and without Sionna.

    wedge()     the field around the edge of a wedge: uniform theory of diffraction (Kouyoumjian and Pathak 1974), for lossy
                faces with the reflection coefficients of Luebbers 1984
    cylinder()  the field around an infinite dielectric cylinder: Mie series, electric field along the axis
    slab()      reflection and transmission of a plane slab (sim.propagation.materials)
"""
import math

import numpy as np

CARRIER = 3.5e9
C0 = 299792458.0
WAVELENGTH = C0 / CARRIER
K = 2 * math.pi / WAVELENGTH
EPS0 = 8.8541878128e-12


def nmse_db(x, reference) -> float:
    return float(10 * np.log10((np.abs(np.asarray(x) - reference) ** 2).sum() / (np.abs(reference) ** 2).sum()))


# ------------------------------------------------------------------------------------------------ wedge
def _reflection(eps_r: float, sigma: float, cos_theta, te: bool):
    """Of a half-space, by the cosine of the angle of incidence; te: electric field normal to the plane of incidence."""
    c = np.clip(np.abs(cos_theta), 0, 1)
    eta = eps_r - 1j * sigma / (2 * math.pi * CARRIER * EPS0)
    root = np.sqrt(eta - (1 - c ** 2) + 0j)
    return (c - root) / (c + root) if te else (eta * c - root) / (eta * c + root)


def _transition(x):
    """F(x) = 2j sqrt(x) exp(jx) int_sqrt(x)^inf exp(-j t^2) dt."""
    from scipy.special import fresnel
    s = np.sqrt(np.maximum(x, 0))
    S, C = fresnel(s * math.sqrt(2 / math.pi))
    return 2j * s * np.exp(1j * x) * math.sqrt(math.pi / 2) * ((0.5 - C) - 1j * (0.5 - S))


def _cot_f(beta, sign: int, n: float, kl: float):
    """cot((pi + sign beta) / 2n) F(kL a), one of the four terms of the diffraction coefficient."""
    N = np.round((sign * beta + math.pi) / (2 * math.pi * n))
    a = 2 * np.cos((2 * math.pi * n * N - sign * beta) / 2) ** 2
    return _transition(kl * a) / np.tan((math.pi + sign * beta) / (2 * n))


def wedge(phi, source: float, interior_deg: float, eps_r: float, sigma: float, te: bool, radius: float, distance: float):
    """(total field, diffracted part) at the angles phi around the edge, relative to the incident field at the edge.

    Angles are counted from one face, 0 to n pi with n = 2 - interior / 180. The source stands at the angle `source` and
    `distance` from the edge, the points at `radius`. te: electric field along the edge. The angles must not lie exactly
    on a shadow or reflection boundary."""
    phi, n = np.asarray(phi, float), 2 - interior_deg / 180
    end = n * math.pi

    def from_image(angle):
        d = np.sqrt(radius ** 2 + distance ** 2 - 2 * radius * distance * np.cos(phi - angle))
        return d, distance / d * np.exp(-1j * K * (d - distance))
    lit = ~((phi > source + math.pi) | (phi < source - math.pi))
    field = np.where(lit, from_image(source)[1], 0)
    if source < math.pi:                                                        # reflection at the face phi = 0
        d, e = from_image(-source)
        R = _reflection(eps_r, sigma, (radius * np.sin(phi) + distance * math.sin(source)) / d, te)
        field = field + np.where(phi < math.pi - source, R * e, 0)
    if source > (n - 1) * math.pi:                                              # and at the face phi = n pi
        d, e = from_image(2 * end - source)
        R = _reflection(eps_r, sigma, (radius * np.sin(end - phi) + distance * math.sin(end - source)) / d, te)
        field = field + np.where(phi > 2 * end - math.pi - source, R * e, 0)
    kl = K * radius * distance / (radius + distance)
    R0, Rn = (_reflection(eps_r, sigma, abs(math.sin(x)), te) for x in (source, end - source))
    D = -np.exp(-1j * math.pi / 4) / (2 * n * math.sqrt(2 * math.pi * K)) * (
        _cot_f(phi - source, 1, n, kl) + _cot_f(phi - source, -1, n, kl) + R0 * _cot_f(phi + source, -1, n, kl) + Rn * _cot_f(phi + source, 1, n, kl))
    diffracted = D * math.sqrt(distance / (radius * (radius + distance))) * np.exp(-1j * K * radius)
    return field + diffracted, diffracted


# ------------------------------------------------------------------------------------------------ cylinder
def cylinder(phi, a: float, radius: float, eps_r: float, sigma: float):
    """Scattered field at `radius` around a cylinder of radius a, for a plane wave that travels towards phi = 0."""
    from scipy.special import h2vp, hankel2, jv, jvp
    m = np.sqrt(complex(eps_r, -sigma / (2 * math.pi * CARRIER * EPS0)))
    ka, mka = K * a, m * K * a
    n = np.arange(-(top := int(ka + 4 * ka ** (1 / 3) + 10)), top + 1)
    c = -(m * jv(n, ka) * jvp(n, mka) - jvp(n, ka) * jv(n, mka)) / (m * hankel2(n, ka) * jvp(n, mka) - h2vp(n, ka) * jv(n, mka))
    return ((1j ** -n) * c * hankel2(n, K * radius) * np.exp(1j * n * np.asarray(phi)[:, None])).sum(1)
