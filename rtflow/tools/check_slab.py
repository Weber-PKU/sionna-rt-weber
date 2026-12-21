"""Canonical check of transmission: Sionna's refraction through thin sheets against the slab and multilayer models.

Sionna models a refraction as straight-through transmission (no Snell bending) through a sheet whose material carries
a slab thickness d; the coefficient follows ITU-R P.2040 for one homogeneous slab. This tool checks, per material and
for incidence angles 0-80 deg and both polarisations (V = E perpendicular to the plane of incidence = TE; H = TM):
  1. Sionna's transmitted path against the slab model computed independently in numpy (rtlib.materials, transfer
     matrix): the ratio of the refracted path to the free-space path of the same link must equal t_TE / t_TM.
  2. rtlib.materials.slab_coefficients, which calls Sionna's own itu_coefficients_single_layer_slab and served the
     stage-1 material fits, against the numpy model (its arguments changed between 2.0.1 and 2.1.0, PR #68).
  3. Double glazing (6 + 12 air + 6 mm) three ways: two 6 mm sheets 18 mm apart (Sionna multiplies two pane
     transmissions and, with reflections on, may add inter-pane bounces), the effective single slab fitted on
     reflection in stage 1 (fits_v1.json), and the exact multilayer; likewise the low-E coated unit.

Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_slab.py <out_dir>
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results

F = 3.5e9
C0 = 299792458.0
D1 = D2 = 20.0
ANG = np.arange(0.0, 80.1, 5.0)
SHEET = 60.0                     # half-size of each square sheet (m)


def glass_law():
    from rtlib.materials import itu_law
    a, b, c, d = itu_law("glass", F / 1e9)
    return a * (F / 1e9) ** b, c * (F / 1e9) ** d


def itu(name):
    from rtlib.materials import itu_law
    a, b, c, d = itu_law(name, F / 1e9)
    return a * (F / 1e9) ** b, c * (F / 1e9) ** d


def constructions():
    """name -> (sheets [(x offset m, eps_r, sigma, thickness)], exact multilayer [(eps complex, d)] or None)."""
    from rtlib.materials import complex_permittivity, load_library
    fits = load_library(1)["fits"]
    ge, gs = glass_law()
    g = lambda d: (complex_permittivity(ge, gs, F), d)
    film = (complex_permittivity(1.0, 1.0 / (10.0 * 10e-9), F), 10e-9)          # 10 ohm/sq low-E coating
    air = lambda d: (1 + 0j, d)
    be, bs = itu("brick"); ce, cs = itu("concrete"); we, ws = itu("wood")
    f1, f2 = fits["igu_6_12_6"], fits["lowe_igu_6_12_6"]
    return {
        "glass_6mm": ([(0.0, ge, gs, 0.006)], [g(0.006)]),
        "glass_12mm": ([(0.0, ge, gs, 0.012)], [g(0.012)]),
        "brick_240mm": ([(0.0, be, bs, 0.24)], [(complex_permittivity(be, bs, F), 0.24)]),
        "concrete_250mm": ([(0.0, ce, cs, 0.25)], [(complex_permittivity(ce, cs, F), 0.25)]),
        "wood_50mm": ([(0.0, we, ws, 0.05)], [(complex_permittivity(we, ws, F), 0.05)]),
        "igu_two_sheets": ([(0.0, ge, gs, 0.006), (0.018, ge, gs, 0.006)], [g(0.006), air(0.012), g(0.006)]),
        "igu_fit": ([(0.0, f1["eps_r"], f1["sigma"], f1["thickness_m"])], [g(0.006), air(0.012), g(0.006)]),
        "lowe_fit": ([(0.0, f2["eps_r"], f2["sigma"], f2["thickness_m"])], [g(0.006), film, air(0.012), g(0.006)]),
    }


def write_scene(work: Path, sheets):
    work.mkdir(parents=True, exist_ok=True)
    s = SHEET
    xml = ['<scene version="2.1.0"><bsdf type="itu-radio-material" id="mat-ph"><string name="type" value="glass"/>'
           '<float name="thickness" value="0.01"/></bsdf>']
    for i, (x0, *_r) in enumerate(sheets):
        V = [(x0, -s, -s), (x0, s, -s), (x0, s, s), (x0, -s, s)]
        hdr = ("ply\nformat ascii 1.0\nelement vertex 4\nproperty float x\nproperty float y\nproperty float z\n"
               "element face 2\nproperty list uchar int vertex_indices\nend_header\n")
        (work / f"sheet{i}.ply").write_text(hdr + "".join(f"{x} {y} {z}\n" for x, y, z in V) + "3 0 1 2\n3 0 2 3\n")
        xml.append(f'<shape type="ply" id="sheet{i}"><string name="filename" value="sheet{i}.ply"/><ref id="mat-ph" name="bsdf"/></shape>')
    xml.append("</scene>")
    (work / "scene.xml").write_text("".join(xml))


def links():
    th = np.radians(ANG)
    u = np.stack([np.cos(th), np.sin(th), np.zeros_like(th)], -1)       # direction of propagation, plane of incidence xy
    return -D1 * u, D2 * u + np.array([0.009, 0, 0])                    # centred on the sheet(s)


def trace(scene, tx, rx, reflections: bool):
    import sionna.rt as rt
    scene.frequency = F
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    for i in range(len(tx)):
        scene.add(rt.Transmitter(name=f"tx{i}", position=[float(v) for v in tx[i]]))
        scene.add(rt.Receiver(name=f"rx{i}", position=[float(v) for v in rx[i]]))
    p = rt.PathSolver()(scene, max_depth=4 if reflections else 2, samples_per_src=1_000_000,
                        max_num_paths_per_src=100_000, los=True, specular_reflection=reflections,
                        diffuse_reflection=False, refraction=True, diffraction=False, synthetic_array=True, seed=1)
    a_re, a_im = p.a
    n = len(tx)
    a = (np.array(a_re) + 1j * np.array(a_im)).reshape(n, 2, n, 2, -1)
    tau = np.array(p.tau).reshape(n, n, -1)
    valid = np.array(p.valid).reshape(n, n, -1)
    it = np.array(p.interactions).reshape(-1, n, n, tau.shape[-1])
    out = np.zeros((n, 2, 2), complex); tau0 = np.zeros(n); npaths = np.zeros(n, int); types = []
    for i in range(n):                                                  # the link i -> i only
        v = valid[i, i]
        out[i] = np.sum(a[i, :, i, :, v] * np.exp(-2j * np.pi * F * tau[i, i, v])[:, None, None], 0)
        tau0[i] = tau[i, i, v].min() if v.any() else np.nan
        npaths[i] = int(v.sum())
        types.append(sorted({tuple(int(t) for t in it[:, i, i, j] if t) for j in np.nonzero(v)[0]}))
    return out, tau0, npaths, types


def main():
    import importlib.metadata as md
    import sionna.rt as rt
    from rtlib.materials import multilayer_coefficients, slab_coefficients, slab_coefficients_np
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-15))
    tx, rx = links()
    th = np.radians(ANG)
    # free-space reference of the same links
    free, tau_free, _, _ = trace(rt.load_scene(), tx, rx, False)
    res = {"sionna_rt": md.version("sionna-rt"), "angles_deg": ANG.tolist(), "cases": {}}
    lines = [f"# Transmission check · sionna-rt {res['sionna_rt']}", "",
             "Refracted path over the free-space path of the same link, against the slab model in numpy "
             "(TE = V, TM = H). 'exact' is the multilayer construction where it differs from the sheets Sionna traces.", "",
             "| case | paths per link | max abs diff to slab model TE / TM (dB) | max phase diff TE / TM (deg) | to exact multilayer TE / TM at 0, 45, 70 deg (dB) | rtlib.slab_coefficients vs numpy (dB) |",
             "|---|---|---|---|---|---|"]
    for name, (sheets, exact) in constructions().items():
        work = out / "work" / name
        write_scene(work, sheets)
        scene = rt.load_scene(str(work / "scene.xml"), merge_shapes=False)
        for i, (_, e, s, d) in enumerate(sheets):
            scene.get(f"sheet{i}").radio_material = rt.RadioMaterial(name=f"m{i}", thickness=float(d),
                                                                     relative_permittivity=float(e), conductivity=float(s))
        g, tau, npaths, types = trace(scene, tx, rx, reflections=len(sheets) > 1)
        meas_te = g[:, 0, 0] / free[:, 0, 0]
        meas_tm = g[:, 1, 1] / free[:, 1, 1]
        # what Sionna should give: the product of the single-sheet slab coefficients (no inter-sheet bounces)
        mod_te = np.ones(len(th), complex); mod_tm = np.ones(len(th), complex)
        sid = []
        for (_, e, s, d) in sheets:
            _, _, t_te, t_tm = slab_coefficients_np(e, s, d, F, th)
            mod_te *= t_te; mod_tm *= t_tm
            r1 = slab_coefficients(e, s, d, F, np.radians(np.linspace(0, 89, 90)))
            r2 = slab_coefficients_np(e, s, d, F, np.radians(np.linspace(0, 89, 90)))
            sid.append(max(float(np.max(np.abs(db(x) - db(y)))) for x, y in zip(r1, r2)))
        _, _, ex_te, ex_tm = multilayer_coefficients(exact, F, th)
        c = {"sheets": sheets, "paths": npaths.tolist(), "types": [str(t) for t in types],
             "tau_minus_free_ps": ((tau - tau_free) * 1e12).tolist(),
             "sionna_te_db": db(meas_te).tolist(), "sionna_tm_db": db(meas_tm).tolist(),
             "sionna_te_phase_deg": np.degrees(np.angle(meas_te)).tolist(),
             "sionna_tm_phase_deg": np.degrees(np.angle(meas_tm)).tolist(),
             "model_te_db": db(mod_te).tolist(), "model_tm_db": db(mod_tm).tolist(),
             "exact_te_db": db(ex_te).tolist(), "exact_tm_db": db(ex_tm).tolist(),
             "max_abs_db_te": float(np.max(np.abs(db(meas_te) - db(mod_te)))),
             "max_abs_db_tm": float(np.max(np.abs(db(meas_tm) - db(mod_tm)))),
             "max_phase_deg_te": float(np.max(np.abs(np.angle(meas_te / mod_te, deg=True)))),
             "max_phase_deg_tm": float(np.max(np.abs(np.angle(meas_tm / mod_tm, deg=True)))),
             "rtlib_vs_numpy_max_db": max(sid)}
        res["cases"][name] = c
        pick = [0, 9, 14]                                                  # 0, 45, 70 deg
        ex = ", ".join(f"{db(meas_te[k]) - db(ex_te[k]):+.2f}/{db(meas_tm[k]) - db(ex_tm[k]):+.2f}" for k in pick)
        lines.append(f"| {name} | {min(npaths)}-{max(npaths)} | {c['max_abs_db_te']:.3f} / {c['max_abs_db_tm']:.3f} | "
                     f"{c['max_phase_deg_te']:.2f} / {c['max_phase_deg_tm']:.2f} | {ex} | {c['rtlib_vs_numpy_max_db']:.2e} |")
        print(name, "done", flush=True)
    (out / "slab.json").write_text(json.dumps(res, indent=0, default=str))
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    names = list(res["cases"])
    fig, ax = plt.subplots(2, (len(names) + 1) // 2, figsize=(4 * ((len(names) + 1) // 2), 6.5))
    for k, nm in enumerate(names):
        a = ax.flat[k]; c = res["cases"][nm]
        for pol, col in (("te", "C0"), ("tm", "C1")):
            a.plot(ANG, c[f"model_{pol}_db"], color=col, lw=2.5, alpha=0.5, label=f"slab model {pol.upper()}")
            a.plot(ANG, c[f"sionna_{pol}_db"], color=col, lw=1, label=f"Sionna {pol.upper()}")
            a.plot(ANG, c[f"exact_{pol}_db"], color=col, lw=1, ls=":", label=f"exact {pol.upper()}")
        a.set_title(nm, fontsize=9); a.set_xlabel("incidence (deg)"); a.set_ylabel("|t| (dB)")
    ax.flat[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "slab.png", dpi=100); plt.close(fig)


if __name__ == "__main__":
    main()
