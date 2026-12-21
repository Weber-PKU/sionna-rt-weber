"""Radio material library: loading, construction of Sionna materials, binding to a scene, slab physics.

The library (radio_materials/library_v<k>.yaml) holds one entry per physical surface class. Every entry is
built as a sionna.rt.RadioMaterial whose permittivity and conductivity follow the ITU-R P.2040 law
eps_r = a f^b, sigma = c f^d (f in GHz) through a frequency callback, so the same code runs on sionna-rt
2.0.1 and 2.2.0. Effective slabs fitted to multilayer constructions (double glazing, coated glass) are read
from radio_materials/fits_v<k>.json, written by tools/stage1_materials.py.

Slab physics: slab_coefficients() calls Sionna's own itu_coefficients_single_layer_slab (ITU-R P.2040
Eq. 43-44), so plots show what the solver uses; multilayer_coefficients() is a transfer-matrix model for
constructions Sionna cannot represent, checked against the single-slab case.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EPS0 = 8.8541878128e-12
C0 = 299792458.0
from .paths import MATERIALS


# ---------------------------------------------------------------------------------------------- library
def load_library(version: int = 1, root: Path | None = None) -> dict:
    """Library version <version> from rtflow/radio_materials (root: another folder holding radio_materials/)."""
    import yaml
    mdir = MATERIALS if root is None else Path(root) / "radio_materials"
    lib = yaml.safe_load((mdir / f"library_v{version}.yaml").read_text(encoding="utf-8"))
    fits_file = mdir / lib.get("fits_file", f"fits_v{version}.json")
    lib["fits"] = json.loads(fits_file.read_text()) if fits_file.exists() else {}
    return lib


def itu_law(name: str, f_ghz: float) -> list:
    """[a, b, c, d] of an ITU-R P.2040 material for the frequency range containing f_ghz (Sionna's table)."""
    from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES
    for (lo, hi), law in ITU_MATERIALS_PROPERTIES[name].items():
        if lo <= f_ghz <= hi:
            return list(law)
    raise ValueError(f"ITU material {name} has no data at {f_ghz} GHz")


def entry_law(lib: dict, key: str, f_ghz: float):
    """(law [a, b, c, d] or None, eps_r, sigma, thickness) of a library entry at f_ghz."""
    e = lib["entries"][key]
    m = e["model"]
    if "itu" in m:
        law = itu_law(m["itu"], f_ghz)
    elif "law" in m:
        lo, hi = m.get("validity_ghz", [0, math.inf])
        if not lo <= f_ghz <= hi:
            raise ValueError(f"{key}: {f_ghz} GHz outside {lo}-{hi} GHz")
        law = list(m["law"])
    elif "fit" in m:
        fit = lib["fits"].get(m["fit"])
        if fit is None:
            raise ValueError(f"{key}: fit {m['fit']} missing; run tools/stage1_materials.py")
        return None, fit["eps_r"], fit["sigma"], fit["thickness_m"]
    else:
        raise ValueError(f"{key}: unknown model {m}")
    a, b, c, d = law
    return law, a * f_ghz ** b, c * f_ghz ** d, e.get("rt_thickness_m", e["thickness_m"])


def build_material(lib: dict, key: str, f_hz: float, name: str | None = None):
    """sionna.rt.RadioMaterial for a library entry (named after the entry unless `name` is given)."""
    import drjit as dr
    import mitsuba as mi
    import sionna.rt as rt

    e = lib["entries"][key]
    law, eps, sig, d = entry_law(lib, key, f_hz / 1e9)
    sc = e.get("scattering", {})
    pattern = sc.get("pattern", "lambertian")
    kw = {"alpha_r": int(sc["alpha_r"])} if pattern == "directive" and "alpha_r" in sc else {}

    if law is not None:
        a, b, c, dd = law

        def callback(f, a=a, b=b, c=c, dd=dd):
            fg = f / 1e9
            return mi.Float(a) * dr.power(fg, b), mi.Float(c) * dr.power(fg, dd)
    else:
        def callback(f, eps=eps, sig=sig):        # fitted effective slab: constant over the band
            return mi.Float(eps), mi.Float(sig)

    return rt.RadioMaterial(name=name or key, thickness=float(d), relative_permittivity=float(eps), conductivity=float(sig),
                            scattering_coefficient=float(sc.get("S", 0.0)), xpd_coefficient=float(sc.get("K_x", 0.0)),
                            scattering_pattern=pattern, frequency_update_callback=callback, **kw)


# Binding of the v03 export (one PLY per ITU material) to library entries. v04 exports semantic roles instead.
V03_BINDING = {"concrete": "concrete_wall", "brick": "brick_wall", "glass": "window_glass",
               "metal": "architectural_metal", "wood": "tree_wood", "medium_dry_ground": "lawn_ground"}


def bind_materials(scene, lib: dict, binding: dict, scattering: bool = True, suffix: str = "") -> dict:
    """Replace the radio material of every scene object whose current material name is a key of `binding`
    by the library entry it maps to. Returns {object name: library entry}. With scattering=False the
    scattering coefficient is set to 0 (first pass: Sionna still scales specular terms by sqrt(1 - S^2),
    so the first pass must use the same S as the diffuse pass; keep scattering=True for production)."""
    f = float(scene.frequency[0]) if hasattr(scene.frequency, "__len__") else float(scene.frequency)
    built, out = {}, {}
    for name, obj in scene.objects.items():
        cur = obj.radio_material.name
        cur = cur[4:] if cur.startswith("mat-") else cur
        key = binding.get(cur, binding.get(cur.split("~")[0]))      # names may carry a rebinding suffix
        if key is None:
            continue
        if key not in built:
            built[key] = build_material(lib, key, f, name=key + suffix)
            if not scattering:
                built[key].scattering_coefficient = 0.0
        obj.radio_material = built[key]
        out[name] = key
    return out


def vegetation_permittivity(f_ghz: float, mg: float, salinity_ppt: float = 8.5) -> tuple:
    """(eps_r, sigma [S/m]) of moist vegetation tissue: the dual-dispersion model of F. T. Ulaby and M. A. El-Rayes,
    "Microwave dielectric spectrum of vegetation, Part II: Dual-dispersion model", IEEE TGRS GE-25(5), 1987,
    used for trunks in MIMICS (Ulaby et al., Int. J. Remote Sensing 11(7), 1990). mg: gravimetric moisture
    (live sapwood about 0.4-0.6; the model is not meant for dry timber, for which ITU-R P.2040 'wood' applies).
        eps = eps_r + v_fw (4.9 + 75 / (1 + j f/18) - j 18 sigma_i / f) + v_b (2.9 + 55 / (1 + (j f / 0.18)^0.5))
        eps_r = 1.7 - 0.74 mg + 6.16 mg^2, v_fw = mg (0.55 mg - 0.076), v_b = 4.64 mg^2 / (1 + 7.36 mg^2),
        sigma_i = 0.16 S - 0.0013 S^2 (S = salinity in per mille)."""
    si = 0.16 * salinity_ppt - 0.0013 * salinity_ppt ** 2
    v_fw = mg * (0.55 * mg - 0.076)
    v_b = 4.64 * mg ** 2 / (1 + 7.36 * mg ** 2)
    eps = (1.7 - 0.74 * mg + 6.16 * mg ** 2 + v_fw * (4.9 + 75 / (1 + 1j * f_ghz / 18) - 1j * 18 * si / f_ghz)
           + v_b * (2.9 + 55 / (1 + np.sqrt(1j * f_ghz / 0.18))))
    return float(eps.real), float(2 * math.pi * f_ghz * 1e9 * EPS0 * -eps.imag)


# ---------------------------------------------------------------------------------------------- slab physics
def complex_permittivity(eps_r: float, sigma: float, f_hz: float) -> complex:
    return complex(eps_r, -sigma / (2 * math.pi * f_hz * EPS0))


def slab_coefficients(eps_r: float, sigma: float, d: float, f_hz: float, theta) -> tuple:
    """(r_te, r_tm, t_te, t_tm) of a single slab, from Sionna's itu_coefficients_single_layer_slab."""
    import mitsuba as mi
    from sionna.rt.utils.electromagnetics import itu_coefficients_single_layer_slab
    th = np.atleast_1d(np.asarray(theta, float))
    eta = complex_permittivity(eps_r, sigma, f_hz)
    out = itu_coefficients_single_layer_slab(mi.Float(np.cos(th).astype(np.float32)),
                                             mi.Complex2f(eta.real, eta.imag), mi.Float(d), mi.Float(C0 / f_hz))
    return tuple(np.array(x.real) + 1j * np.array(x.imag) for x in out)


def multilayer_coefficients(layers, f_hz: float, theta) -> tuple:
    """(r_te, r_tm, t_te, t_tm) of a stack of layers [(eps_complex, thickness_m), ...] in vacuum.

    Characteristic-matrix (transfer-matrix) method with Sionna's sign conventions: eta = eps_r - j sigma/(w eps0),
    propagation exp(-j k z); checked against slab_coefficients() for a single layer.
    """
    th = np.atleast_1d(np.asarray(theta, float))
    np_err = np.seterr(over="ignore", invalid="ignore")        # good conductors overflow harmlessly
    k0 = 2 * math.pi * f_hz / C0
    s2 = np.sin(th) ** 2
    c0 = np.cos(th)
    res = []
    for pol in ("te", "tm"):
        M = np.tile(np.eye(2, dtype=complex), (len(th), 1, 1))
        for eps, d in layers:
            kz = np.sqrt(eps - s2 + 0j)
            kz = np.where(kz.imag > 0, -kz, kz)              # decaying wave for exp(-j k z)
            y = kz if pol == "te" else eps / kz              # normalised admittance of the layer
            delta = k0 * d * kz
            L = np.empty((len(th), 2, 2), complex)
            L[:, 0, 0] = np.cos(delta)
            L[:, 0, 1] = 1j * np.sin(delta) / y
            L[:, 1, 0] = 1j * y * np.sin(delta)
            L[:, 1, 1] = np.cos(delta)
            M = M @ L
        y0 = c0 if pol == "te" else 1 / c0                   # vacuum on both sides
        B = M[:, 0, 0] + M[:, 0, 1] * y0
        Cc = M[:, 1, 0] + M[:, 1, 1] * y0
        r = (y0 * B - Cc) / (y0 * B + Cc)
        t = 2 * y0 / (y0 * B + Cc)
        res.append((r, t))
    np.seterr(**np_err)
    (r_te, t_te), (r_tm, t_tm) = res
    # The admittance form gives the TM reflection of the tangential field with the opposite reference
    # direction to Sionna's r_tm = (eta cos - a)/(eta cos + a); flip it (checked in tools/stage1_materials.py).
    return r_te, -r_tm, t_te, t_tm


def slab_coefficients_np(eps_r: float, sigma: float, d: float, f_hz: float, theta) -> tuple:
    """Single slab with the transfer-matrix model (fast, numpy); equal to slab_coefficients()."""
    return multilayer_coefficients([(complex_permittivity(eps_r, sigma, f_hz), d)], f_hz, theta)
