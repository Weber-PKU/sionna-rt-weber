"""Radio materials: the library, the Sionna materials made from it, and the physics of layered sheets.

The library (library/library_v<k>.yaml) has one entry per kind of surface, with the sources of its values. A scene names
only entries, so a material is changed here and nowhere else. An entry gives permittivity and conductivity in one of five
ways:

    itu       the name of an ITU-R P.2040 material
    law       [a, b, c, d] of the same form (eps_r = a f^b, sigma = c f^d, f in GHz), with validity_ghz
    table     {GHz: [eps_r, sigma]}, between two of them a straight line over log f
    layers    a glazing, [[ITU name or {sheet_ohm: resistance}, thickness in m], ...]: the single sheet that reflects most like it at
              the carrier (fitted_sheet)
    fit       the name of such a sheet, fitted beforehand at the library's frequency_ghz (library/fits_v<k>.json)

Beyond the frequencies for which an entry has data, its value at the nearest of them is taken (known_at), and Job.risks() says so.

    load_library, known_at, entry_law               read it
    build_material, bind_materials                  Sionna materials, and giving them to the objects of a scene
    evidence, write_fits                            how the values are known at each band; the sheets that stand for glazings there
    write_roles                                     what the scene exporter needs, as JSON
    vegetation_permittivity                         live wood and leaves
    slab_coefficients, multilayer_coefficients      reflection and transmission of one sheet, and of a stack
"""
from __future__ import annotations

import ast
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

EPS0 = 8.8541878128e-12
C0 = 299792458.0
LIBRARY = Path(__file__).with_name("library")
FIT_REACH = 0.05                       # a sheet fitted at one frequency stands for its glazing so far to either side, as a share of it

# Scenes made for plain Sionna RT name ITU materials; these entries of the library stand for them.
ENTRY_OF_ITU = {"concrete": "concrete_wall", "brick": "brick_wall", "glass": "window_glass", "metal": "architectural_metal",
                "wood": "tree_wood", "medium_dry_ground": "lawn_ground"}


# ---------------------------------------------------------------------------------------------- the library
def load_library(version: int = 1, folder=None, overrides: dict | None = None) -> dict:
    """The library of a version; "fits" holds its fitted sheets. folder: another place that holds the files. overrides: {entry: {property: value}}
    as a job gives them; each replaces the whole of the library's, at every frequency."""
    import yaml
    folder = LIBRARY if folder is None else Path(folder)
    lib = yaml.safe_load((folder / f"library_v{version}.yaml").read_text(encoding="utf-8"))
    fits = folder / lib.get("fits_file", f"fits_v{version}.json")
    lib["fits"] = json.loads(fits.read_text()) if fits.exists() else {}
    for key, values in (overrides or {}).items():
        entry = {**lib["entries"][key], **values}
        if "scattering" in values and "scattering_at" not in values:
            entry.pop("scattering_at", None)
        if "model" in values:
            lib["fits"].pop(key, None)                                  # the sheet that stands for the library's glazing, not for this one
            entry["model"] = {k: _by_frequency(v) if k == "table" else v for k, v in values["model"].items()}
        if "scattering_at" in values:
            entry["scattering_at"] = _by_frequency(values["scattering_at"])
        lib["entries"][key] = entry
    return lib


def _by_frequency(rows: dict) -> dict:
    """{GHz: value} with numbers as keys, which JSON cannot hold."""
    return {float(ghz): value for ghz, value in rows.items()}


def known_at(lib: dict, key: str, f_ghz: float) -> float:
    """The frequency in GHz, nearest to f_ghz, at which an entry has data: f_ghz itself where they reach that far."""
    model = lib["entries"][key]["model"]
    if "itu" in model or "layers" in model:
        names = [model["itu"]] if "itu" in model else [what for what, _ in model["layers"] if isinstance(what, str) and what != "air"]
        ranges = [_itu_ranges(name) for name in names]
        return f_ghz if all(any(lo <= f_ghz <= hi for lo, hi in r) for r in ranges) else min(
            (end for r in ranges for ends in r for end in ends if all(any(lo <= end <= hi for lo, hi in other) for other in ranges)), key=lambda end: abs(math.log(end / f_ghz)))
    if "fit" in model:
        lo, hi = (lib.get("frequency_ghz", 3.5) * x for x in (1 - FIT_REACH, 1 + FIT_REACH))
        return f_ghz if lo <= f_ghz <= hi else lib.get("frequency_ghz", 3.5)
    lo, hi = (min(model["table"]), max(model["table"])) if "table" in model else model.get("validity_ghz") or (0, math.inf)
    return min(max(f_ghz, lo), hi)


@lru_cache(maxsize=1)
def _itu_materials() -> dict:
    """{name: {(from, to) in GHz: (a, b, c, d)}} of ITU-R P.2040, read out of Sionna's file: importing it would load Mitsuba, which a page that
    only looks at a job does without."""
    source = (Path(__file__).parents[2] / "radio_materials/itu.py").read_text(encoding="utf-8")
    table = next(n.value for n in ast.parse(source).body if isinstance(n, ast.Assign) and n.targets[0].id == "ITU_MATERIALS_PROPERTIES")
    return ast.literal_eval(table)


def _itu_ranges(name: str) -> list:
    return list(_itu_materials()[name])


def itu_law(name: str, f_ghz: float) -> list:
    """[a, b, c, d] of an ITU-R P.2040 material in the frequency range that holds f_ghz."""
    for (lo, hi), law in _itu_materials()[name].items():
        if lo <= f_ghz <= hi:
            return list(law)
    raise ValueError(f"ITU material {name} has no data at {f_ghz} GHz")


def entry_law(lib: dict, key: str, f_ghz: float):
    """(law [a, b, c, d], or None for a value that holds at this frequency alone; eps_r; sigma [S/m]; thickness [m]) of an entry at f_ghz, or
    where it has no data for f_ghz, at the nearest frequency for which it has."""
    entry, near = lib["entries"][key], known_at(lib, key, f_ghz)
    model, borrowed, f_ghz = entry["model"], near != f_ghz, near
    if "layers" in model:
        stored = lib.get("fits", {}).get(key, {}).get(f"{f_ghz:g}")                    # the bands are fitted beforehand, which takes seconds
        if stored:
            return None, stored["eps_r"], stored["sigma"], stored["thickness_m"]
        return None, *fitted_sheet(tuple((tuple(what.items()) if isinstance(what, dict) else what, d) for what, d in model["layers"]), f_ghz)
    if "table" in model:
        rows = sorted((float(f), *value) for f, value in model["table"].items())
        eps, sigma = (float(np.interp(math.log(f_ghz), [math.log(r[0]) for r in rows], [r[k] for r in rows])) for k in (1, 2))
        return None, eps, sigma, entry.get("rt_thickness_m", entry["thickness_m"])
    if "fit" in model:
        fit = lib["fits"].get(model["fit"])
        if fit is None:
            raise ValueError(f"{key}: the library has no fit {model['fit']}")
        return None, fit["eps_r"], fit["sigma"], fit["thickness_m"]
    if "itu" in model:
        law = itu_law(model["itu"], f_ghz)
    elif "law" in model:
        law = list(model["law"])
    else:
        raise ValueError(f"{key}: unknown model {model}")
    a, b, c, d = law
    return None if borrowed else law, a * f_ghz ** b, c * f_ghz ** d, entry.get("rt_thickness_m", entry["thickness_m"])


def scattering_at(entry: dict, f_ghz: float) -> dict:
    """The scattering of an entry at f_ghz: that of the nearest band that has its own (scattering_at), `scattering` being that of 3.5 GHz."""
    each = {3.5: entry.get("scattering", {}), **entry.get("scattering_at", {})}
    return each[min(each, key=lambda band: abs(math.log(band / f_ghz)))]


def evidence(version: int, folder=None) -> dict:
    """How the values of a library are known, {} where that is not on record: {"bands": [{id, label, carrier_hz, what}], "entries": {entry:
    {band id: {kind, source, scattering, ...}}}, "sources": {id: {title, year, where, url}}}."""
    file = (LIBRARY if folder is None else Path(folder)) / f"evidence_v{version}.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else {}


def write_fits(version: int, folder=None) -> Path:
    """Fit the glazings of a library at its bands and store the sheets in its fits_file. Takes a minute."""
    folder = LIBRARY if folder is None else Path(folder)
    lib = load_library(version, folder)
    lib["fits"], fits = {}, {}
    for key in (k for k, e in lib["entries"].items() if "layers" in e["model"]):
        for band in evidence(version, folder)["bands"]:
            _, eps, sigma, thickness = entry_law(lib, key, band["carrier_hz"] / 1e9)
            fits.setdefault(key, {})[f"{band['carrier_hz'] / 1e9:g}"] = {"eps_r": eps, "sigma": sigma, "thickness_m": thickness}
    file = folder / lib["fits_file"]
    file.write_text(json.dumps(fits, indent=1), encoding="utf-8", newline="\n")
    return file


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
        if law is None:                                   # a value for this carrier alone
            return mi.Float(eps), mi.Float(sigma)
        a, b, c, d = law
        return mi.Float(a) * dr.power(f / 1e9, b), mi.Float(c) * dr.power(f / 1e9, d)

    s = scattering_at(entry, carrier_hz / 1e9)
    pattern = s.get("pattern", "lambertian")
    width = {"alpha_r": int(s["alpha_r"])} if pattern == "directive" and "alpha_r" in s else {}
    return rt.RadioMaterial(name=name or key, thickness=float(thickness), relative_permittivity=float(eps), conductivity=float(sigma),
                            scattering_coefficient=float(s.get("S", 0.0)), xpd_coefficient=float(s.get("K_x", 0.0)),
                            scattering_pattern=pattern, frequency_update_callback=at_frequency, **width)


def bind_materials(scene, lib: dict, binding: dict | None = None, scattering: bool = True, suffix: str = "",
                   carrier_hz: float | None = None) -> dict:
    """Give the objects of a scene the materials of their entries; returns {object name: entry}. binding: {material name in
    the scene: entry}; by default "placeholder-<entry>", as our exporter writes, and the ITU names. scattering False: no
    surface scatters (then nothing is lost to a diffuse pass that is not traced). carrier_hz: that of the scene unless given."""
    if binding is None:
        binding = {**ENTRY_OF_ITU, **{f"placeholder-{e}": e for e in lib["entries"]}}
    carrier_hz = float(np.array(scene.frequency).ravel()[0]) if carrier_hz is None else carrier_hz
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


@lru_cache(maxsize=256)
def fitted_sheet(layers: tuple, f_ghz: float) -> tuple:
    """(eps_r, sigma [S/m], thickness [m]) of the single sheet that reflects most like a stack of layers at f_ghz: least squares of the
    reflected power of both polarisations over 0 to 85 degrees, weighted by sin(theta) + 0.05, since most reflections in a street are at
    grazing angles. A fit in decibels would be ruled by the angles that reflect nothing. What goes through is not fitted. The stack is
    averaged over 5 % of frequency to either side: no two windows are alike to a tenth of a millimetre, and at 15 GHz and above that moves
    its resonances.
    layers: ((ITU name, "air" or (("sheet_ohm", resistance),), thickness), ...)."""
    from scipy.optimize import minimize
    f_hz, theta = f_ghz * 1e9, np.radians(np.linspace(0, 85, 35))

    def permittivity(what, d, f):
        if what == "air":
            return 1 + 0j
        if isinstance(what, str):
            a, b, c, e = itu_law(what, f_ghz)
            return complex_permittivity(a * (f / 1e9) ** b, c * (f / 1e9) ** e, f)
        return complex_permittivity(1.0, 1 / (dict(what)["sheet_ohm"] * d), f)
    stacks = [multilayer_coefficients([(permittivity(what, d, f), d) for what, d in layers], f, theta) for f in f_hz * np.linspace(0.95, 1.05, 9)]
    weight, wanted = np.sin(theta) + 0.05, [np.mean([np.abs(stack[k]) ** 2 for stack in stacks], 0) for k in (0, 1)]

    def cost(x):
        if not (1.0 <= x[0] <= 20 and -4 <= x[1] <= 4 and 0.0002 <= x[2] <= 0.05):
            return 1e6
        sheet = slab_coefficients_np(x[0], 10 ** x[1], x[2], f_hz, theta)
        return float(sum((weight * (np.abs(r) ** 2 - w) ** 2).sum() for r, w in zip(sheet, wanted)) / (2 * weight).sum())
    starts = sorted(((e, s, d) for e in (1.0, 2.0, 4.0, 6.31, 9.0) for s in (-2.0, 0.0, 2.0) for d in (0.001, 0.004, 0.012, 0.03)), key=cost)
    best = min((minimize(cost, x, method="Nelder-Mead", options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 4000}) for x in starts), key=lambda r: r.fun)
    return float(best.x[0]), float(10 ** best.x[1]), float(best.x[2])


def slab_coefficients_np(eps_r: float, sigma: float, d: float, f_hz: float, theta) -> tuple:
    """slab_coefficients() without Mitsuba: a stack of one layer."""
    return multilayer_coefficients([(complex_permittivity(eps_r, sigma, f_hz), d)], f_hz, theta)
