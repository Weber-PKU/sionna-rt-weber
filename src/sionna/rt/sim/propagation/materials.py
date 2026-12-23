"""Radio materials: the library, the Sionna materials made from it, and the physics of layered sheets.

The library (library/library_v<k>.yaml) has one entry per kind of surface, with the sources of its values. A scene names
only entries, so a material is changed here and nowhere else. An entry gives permittivity and conductivity in one of three
ways: the name of an ITU-R P.2040 material, a law of the same form (eps_r = a f^b, sigma = c f^d, f in GHz), or the name of
a fitted sheet that reflects like a glazing of several layers (library/fits_v<k>.json).

    load_library, entry_law                         read it
    build_material, bind_materials                  Sionna materials, and giving them to the objects of a scene
    write_roles                                     what the scene exporter needs, as JSON
    vegetation_permittivity                         live wood and leaves
    slab_coefficients, multilayer_coefficients      reflection and transmission of one sheet, and of a stack
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

EPS0 = 8.8541878128e-12
C0 = 299792458.0
LIBRARY = Path(__file__).with_name("library")

# Scenes made for plain Sionna RT name ITU materials; these entries of the library stand for them.
ENTRY_OF_ITU = {"concrete": "concrete_wall", "brick": "brick_wall", "glass": "window_glass", "metal": "architectural_metal",
                "wood": "tree_wood", "medium_dry_ground": "lawn_ground"}


# ---------------------------------------------------------------------------------------------- the library
def load_library(version: int = 1, folder=None) -> dict:
    """The library of a version; "fits" holds its fitted sheets. folder: another place that holds the files."""
    import yaml
    folder = LIBRARY if folder is None else Path(folder)
    lib = yaml.safe_load((folder / f"library_v{version}.yaml").read_text(encoding="utf-8"))
    fits = folder / lib.get("fits_file", f"fits_v{version}.json")
    lib["fits"] = json.loads(fits.read_text()) if fits.exists() else {}
    return lib


def itu_law(name: str, f_ghz: float) -> list:
    """[a, b, c, d] of an ITU-R P.2040 material in the frequency range that holds f_ghz."""
    from sionna.rt.radio_materials.itu import ITU_MATERIALS_PROPERTIES
    for (lo, hi), law in ITU_MATERIALS_PROPERTIES[name].items():
        if lo <= f_ghz <= hi:
            return list(law)
    raise ValueError(f"ITU material {name} has no data at {f_ghz} GHz")


def entry_law(lib: dict, key: str, f_ghz: float):
    """(law [a, b, c, d], or None for a fitted sheet; eps_r; sigma [S/m]; thickness [m]) of an entry at f_ghz."""
    entry = lib["entries"][key]
    model = entry["model"]
    if "fit" in model:
        fit = lib["fits"].get(model["fit"])
        if fit is None:
            raise ValueError(f"{key}: the library has no fit {model['fit']}")
        return None, fit["eps_r"], fit["sigma"], fit["thickness_m"]
    if "itu" in model:
        law = itu_law(model["itu"], f_ghz)
    elif "law" in model:
        lo, hi = model.get("validity_ghz", [0, math.inf])
        if not lo <= f_ghz <= hi:
            raise ValueError(f"{key}: {f_ghz} GHz outside {lo}-{hi} GHz")
        law = list(model["law"])
    else:
        raise ValueError(f"{key}: unknown model {model}")
    a, b, c, d = law
    return law, a * f_ghz ** b, c * f_ghz ** d, entry.get("rt_thickness_m", entry["thickness_m"])


def write_roles(version: int, folder=None) -> Path:
    """Write roles_v<k>.json next to the library: which entry each surface role of a scene takes, and what each level of
    detail leaves out. The exporter runs inside Blender, which has no YAML reader."""
    folder = LIBRARY if folder is None else Path(folder)
    lib = load_library(version, folder)
    entry_of = {}
    for entry, e in lib["entries"].items():
        for role in e["roles"]:
            if role in entry_of:
                raise ValueError(f"role {role} belongs to {entry_of[role]} and to {entry}")
            entry_of[role] = entry
    unknown = {r for level in lib["detail_levels"].values() for r in level["exclude_roles"]} - set(entry_of)
    if unknown:
        raise ValueError(f"detail levels leave out roles that no entry has: {sorted(unknown)}")
    file = folder / f"roles_v{version}.json"
    file.write_text(json.dumps({"library_version": version, "role_to_entry": entry_of,
                                **{k: lib[k] for k in ("detail_levels", "weld_entries", "clutter_entries", "xml_placeholder_itu")}}, indent=1))
    return file


# ---------------------------------------------------------------------------------------------- Sionna materials
def build_material(lib: dict, key: str, carrier_hz: float, name: str | None = None):
    """The Sionna radio material of an entry, named after it unless `name` is given. An entry marked `absorber` swallows
    every ray."""
    import drjit as dr
    import mitsuba as mi
    import sionna.rt as rt
    entry = lib["entries"][key]
    if entry.get("absorber"):
        return rt.AbsorberRadioMaterial(name or key)
    law, eps, sigma, thickness = entry_law(lib, key, carrier_hz / 1e9)

    def at_frequency(f):
        if law is None:                                   # a fitted sheet: constant over the band
            return mi.Float(eps), mi.Float(sigma)
        a, b, c, d = law
        return mi.Float(a) * dr.power(f / 1e9, b), mi.Float(c) * dr.power(f / 1e9, d)

    s = entry.get("scattering", {})
    pattern = s.get("pattern", "lambertian")
    width = {"alpha_r": int(s["alpha_r"])} if pattern == "directive" and "alpha_r" in s else {}
    return rt.RadioMaterial(name=name or key, thickness=float(thickness), relative_permittivity=float(eps), conductivity=float(sigma),
                            scattering_coefficient=float(s.get("S", 0.0)), xpd_coefficient=float(s.get("K_x", 0.0)),
                            scattering_pattern=pattern, frequency_update_callback=at_frequency, **width)


def bind_materials(scene, lib: dict, binding: dict | None = None, scattering: bool = True, suffix: str = "") -> dict:
    """Give the objects of a scene the materials of their entries; returns {object name: entry}. binding: {material name in
    the scene: entry}; by default "placeholder-<entry>", as our exporter writes, and the ITU names. scattering False: no
    surface scatters (then nothing is lost to a diffuse pass that is not traced)."""
    if binding is None:
        binding = {**ENTRY_OF_ITU, **{f"placeholder-{e}": e for e in lib["entries"]}}
    carrier_hz = float(np.array(scene.frequency).ravel()[0])
    built, out = {}, {}
    for name, obj in scene.objects.items():
        present = obj.radio_material.name.removeprefix("mat-")
        key = binding.get(present, binding.get(present.split("~")[0]))      # a material bound before may carry a suffix
        if key is None:
            continue
        if key not in built:
            built[key] = build_material(lib, key, carrier_hz, name=key + suffix)
            if not scattering:
                built[key].scattering_coefficient = 0.0
        obj.radio_material = built[key]
        out[name] = key
    return out


# ---------------------------------------------------------------------------------------------- physics
def vegetation_permittivity(f_ghz: float, mg: float, salinity_ppt: float = 8.5) -> tuple:
    """(eps_r, sigma [S/m]) of moist plant tissue: the dual-dispersion model of F. T. Ulaby and M. A. El-Rayes, "Microwave
    dielectric spectrum of vegetation, Part II", IEEE TGRS GE-25(5), 1987, used for trunks in MIMICS (Ulaby et al., Int. J.
    Remote Sensing 11(7), 1990). mg: gravimetric moisture, 0.4 to 0.6 in live sapwood; not for dry timber (ITU wood).
        eps = eps_r + v_fw (4.9 + 75 / (1 + j f/18) - j 18 sigma_i / f) + v_b (2.9 + 55 / (1 + (j f / 0.18)^0.5))
        eps_r = 1.7 - 0.74 mg + 6.16 mg^2, v_fw = mg (0.55 mg - 0.076), v_b = 4.64 mg^2 / (1 + 7.36 mg^2),
        sigma_i = 0.16 S - 0.0013 S^2 (S: salinity in per mille)."""
    si = 0.16 * salinity_ppt - 0.0013 * salinity_ppt ** 2
    v_fw = mg * (0.55 * mg - 0.076)
    v_b = 4.64 * mg ** 2 / (1 + 7.36 * mg ** 2)
    eps = (1.7 - 0.74 * mg + 6.16 * mg ** 2 + v_fw * (4.9 + 75 / (1 + 1j * f_ghz / 18) - 1j * 18 * si / f_ghz)
           + v_b * (2.9 + 55 / (1 + np.sqrt(1j * f_ghz / 0.18))))
    return float(eps.real), float(2 * math.pi * f_ghz * 1e9 * EPS0 * -eps.imag)


def complex_permittivity(eps_r: float, sigma: float, f_hz: float) -> complex:
    return complex(eps_r, -sigma / (2 * math.pi * f_hz * EPS0))


def slab_coefficients(eps_r: float, sigma: float, d: float, f_hz: float, theta) -> tuple:
    """(r_te, r_tm, t_te, t_tm) of a single sheet at the angles of incidence theta [rad], by the function the solver itself
    uses (ITU-R P.2040 Eq. 43-44)."""
    import mitsuba as mi
    from sionna.rt.utils.electromagnetics import itu_coefficients_single_layer_slab
    cos = np.cos(np.atleast_1d(np.asarray(theta, float))).astype(np.float32)
    eta = complex_permittivity(eps_r, sigma, f_hz)
    out = itu_coefficients_single_layer_slab(mi.Float(cos), mi.Complex2f(eta.real, eta.imag), mi.Float(d), mi.Float(C0 / f_hz))
    return tuple(np.array(x.real) + 1j * np.array(x.imag) for x in out)


def multilayer_coefficients(layers, f_hz: float, theta) -> tuple:
    """(r_te, r_tm, t_te, t_tm) of a stack of layers [(complex permittivity, thickness_m), ...] in air, by the characteristic
    matrix of each layer. Signs as in Sionna: eta = eps_r - j sigma / (w eps0), propagation exp(-j k z)."""
    th = np.atleast_1d(np.asarray(theta, float))
    k0, s2, c0 = 2 * math.pi * f_hz / C0, np.sin(th) ** 2, np.cos(th)
    with np.errstate(over="ignore", invalid="ignore"):        # good conductors overflow harmlessly
        r_te, t_te = _stack(layers, k0, s2, c0, lambda kz, eps: kz)
        r_tm, t_tm = _stack(layers, k0, s2, 1 / c0, lambda kz, eps: eps / kz)
    return r_te, -r_tm, t_te, t_tm                            # Sionna counts the reflected TM field the other way round


def _stack(layers, k0: float, s2: np.ndarray, y0: np.ndarray, admittance) -> tuple:
    """(r, t) of the stack for one polarisation; y0: admittance of the air on both sides."""
    M = np.tile(np.eye(2, dtype=complex), (len(s2), 1, 1))
    for eps, d in layers:
        kz = np.sqrt(eps - s2 + 0j)
        kz = np.where(kz.imag > 0, -kz, kz)                   # the wave that decays
        y, delta = admittance(kz, eps), k0 * d * kz
        M = M @ np.moveaxis(np.array([[np.cos(delta), 1j * np.sin(delta) / y], [1j * y * np.sin(delta), np.cos(delta)]]), -1, 0)
    B = M[:, 0, 0] + M[:, 0, 1] * y0
    C = M[:, 1, 0] + M[:, 1, 1] * y0
    return (y0 * B - C) / (y0 * B + C), 2 * y0 / (y0 * B + C)


def slab_coefficients_np(eps_r: float, sigma: float, d: float, f_hz: float, theta) -> tuple:
    """slab_coefficients() without Mitsuba: a stack of one layer."""
    return multilayer_coefficients([(complex_permittivity(eps_r, sigma, f_hz), d)], f_hz, theta)
