"""Stage 1 of the simulation check: the material library at 3.5 GHz.

Writes to <out> (default results/campus_pku/v03/sim_check/stage1):
  materials_table.md     eps_r, sigma, thickness, slab loss and normal / 60 deg reflection of every entry
  multilayer_check.json  transfer-matrix model against Sionna's single slab (must agree)
  fits_v1.json           effective single slabs for the multilayer glazing (also copied to radio_materials/)
  reflection_vs_angle.png, reflection_vs_thickness.png, glazing_fits.png
  penetration.json       what the hollow shells let through, against 38.901 building penetration

Usage (from the site folder, on a machine with Sionna RT and a GPU): python -s $RTFLOW/tools/stage1_materials.py [out]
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
import sionna.rt  # noqa: E402,F401  (sets the mitsuba variant)
from rtlib.materials import (complex_permittivity, entry_law, load_library, multilayer_coefficients,  # noqa: E402
                             slab_coefficients, slab_coefficients_np)

F = 3.5e9
TH = np.radians(np.linspace(0, 89, 90))
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "results/campus_pku/v03/sim_check/stage1"
OUT.mkdir(parents=True, exist_ok=True)
db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def glass(d):
    eps, sig = 6.31, 0.0036 * 3.5 ** 1.3394
    return (complex_permittivity(eps, sig, F), d)


def film(r_sheet, d=10e-9):
    """Thin conductive coating of sheet resistance r_sheet [ohm/sq] as a layer of thickness d."""
    return (complex_permittivity(1.0, 1.0 / (r_sheet * d), F), d)


AIR = lambda d: (1 + 0j, d)
CONSTRUCTIONS = {
    "igu_6_12_6": [glass(0.006), AIR(0.012), glass(0.006)],
    "lowe_igu_6_12_6": [glass(0.006), film(10.0), AIR(0.012), glass(0.006)],
}


def main():
    lib = load_library(1)
    report = {}

    # 1. Multilayer model against Sionna's single slab (sign convention of r_tm included)
    chk = {}
    for name, (eps, sig, d) in {"glass_12mm": (6.31, 0.0193, 0.012), "brick_240": (3.91, 0.0291, 0.24),
                                "concrete_250": (5.24, 0.1231, 0.25), "lossy_fit_like": (6.0, 3.0, 0.01)}.items():
        s = slab_coefficients(eps, sig, d, F, TH)
        m = multilayer_coefficients([(complex_permittivity(eps, sig, F), d)], F, TH)
        chk[name] = {k: float(np.max(np.abs(a - b))) for k, a, b in zip(("r_te", "r_tm", "t_te", "t_tm"), s, m)}
    report["multilayer_vs_sionna_max_abs_diff"] = chk
    (OUT / "multilayer_check.json").write_text(json.dumps(chk, indent=1))
    bad = {n: v for n, v in chk.items() if max(v.values()) > 1e-3}
    if bad:
        print("WARNING: multilayer model disagrees with Sionna:", bad)

    # 2. Effective single slabs for the glazing constructions: least squares on the reflected power |r|^2 of both
    #    polarisations over 0-85 deg, weighted by sin(theta) + 0.05 (street reflections are mostly oblique). A dB
    #    objective is dominated by near-zero values around the Brewster angle, which carry no power.
    from scipy.optimize import minimize
    fits = {}
    th_fit = np.radians(np.linspace(0, 85, 35))
    for name, layers in CONSTRUCTIONS.items():
        r_te, r_tm, t_te, t_tm = multilayer_coefficients(layers, F, th_fit)
        wgt = np.sin(th_fit) + 0.05
        target = (np.abs(r_te) ** 2, np.abs(r_tm) ** 2)

        def cost(x):
            eps, lsig, d = x
            if not (1.0 <= eps <= 20 and -4 <= lsig <= 4 and 0.0002 <= d <= 0.05):
                return 1e6
            s = slab_coefficients_np(eps, 10 ** lsig, d, F, th_fit)
            e = [np.abs(s[i]) ** 2 - target[i] for i in (0, 1)]
            return float(np.sum(wgt * (e[0] ** 2 + e[1] ** 2)) / np.sum(2 * wgt))

        best = None
        for eps0 in (1.0, 2.0, 4.0, 6.31, 9.0):
            for lsig0 in (-2.0, 0.0, 2.0):
                for d0 in (0.001, 0.004, 0.012, 0.03):
                    r = minimize(cost, [eps0, lsig0, d0], method="Nelder-Mead",
                                 options={"xatol": 1e-5, "fatol": 1e-6, "maxiter": 4000})
                    if best is None or r.fun < best.fun:
                        best = r
        eps, lsig, d = best.x
        s = slab_coefficients(eps, 10 ** lsig, d, F, TH)            # Sionna's own slab for the record
        assert np.max(np.abs(s[0] - slab_coefficients_np(eps, 10 ** lsig, d, F, TH)[0])) < 1e-3
        mr = multilayer_coefficients(layers, F, TH)
        fits[name] = {"eps_r": float(eps), "sigma": float(10 ** lsig), "thickness_m": float(d),
                      "rms_power_err": float(math.sqrt(best.fun)),
                      "construction": [[repr(e), dd] for e, dd in layers],
                      "construction_T0_db": float(db(mr[2][0])), "construction_R0_db": float(db(mr[0][0])),
                      "fit_T0_db": float(db(s[2][0])), "fit_R0_db": float(db(s[0][0])),
                      "note": "fit to |r_te| and |r_tm| over 0-85 deg; transmission is not used (refraction off)"}
        print(f"fit {name}: eps {eps:.3f} sigma {10 ** lsig:.4g} d {d * 1000:.2f} mm, rms power error {math.sqrt(best.fun):.3f}, "
              f"R0 {db(mr[0][0]):.2f} -> {db(s[0][0]):.2f} dB, T0 {db(mr[2][0]):.2f} -> {db(s[2][0]):.2f} dB")
    (OUT / "fits_v1.json").write_text(json.dumps(fits, indent=1))
    (CODE / "radio_materials/fits_v1.json").write_text(json.dumps(
        {k: {kk: v[kk] for kk in ("eps_r", "sigma", "thickness_m", "rms_power_err")} for k, v in fits.items()}, indent=1))
    lib = load_library(1)

    # 2b. Coherent-slab fringes of lossy walls: slab at the construction thickness, mean over +-30 mm, half-space
    fr = {}
    for name, eps, sig, d0 in (("brick", 3.91, 0.0291, 0.24), ("concrete", 5.24, 0.1231, 0.25), ("wood", 1.99, 0.018, 0.24),
                               ("asphalt", 4.83, 0.0621, 0.30)):
        fr[name] = {}
        for ang in (0, 30, 60):
            t = np.radians([ang]); ds = np.linspace(d0 - 0.03, d0 + 0.03, 121)
            mean = [np.mean([abs(slab_coefficients_np(eps, sig, d, F, t)[i][0]) ** 2 for d in ds]) for i in (0, 1)]
            hs = slab_coefficients_np(eps, sig, 1.0, F, t); co = slab_coefficients_np(eps, sig, d0, F, t)
            fr[name][ang] = {p: {"construction_db": float(db(co[i][0])), "fringe_mean_db": float(10 * np.log10(mean[i])),
                                 "half_space_1m_db": float(db(hs[i][0]))} for i, p in ((0, "TE"), (1, "TM"))}
    (OUT / "wall_fringes.json").write_text(json.dumps(fr, indent=1))
    report["wall_fringes"] = fr

    # 3. Table of all entries
    rows = ["| Entry | Model | eps_r | sigma (S/m) | d (m) | Slab loss at 0 deg (dB) | |R| TE 0 / 60 deg (dB) | |R| TM 60 deg (dB) | S |",
            "|---|---|---|---|---|---|---|---|---|"]
    table = {}
    for key, e in lib["entries"].items():
        law, eps, sig, d = entry_law(lib, key, F / 1e9)
        r_te, r_tm, t_te, t_tm = slab_coefficients(eps, sig, d, F, np.radians([0.0, 60.0]))
        table[key] = {"eps_r": eps, "sigma": sig, "d": d, "T0_db": float(db(t_te[0])),
                      "R0_db": float(db(r_te[0])), "R60_te_db": float(db(r_te[1])), "R60_tm_db": float(db(r_tm[1]))}
        model = next(iter(e["model"].items()))
        rows.append(f"| {key} | {model[0]}: {model[1]} | {eps:.2f} | {sig:.4g} | {d:.4g} | {db(t_te[0]):.1f} | "
                    f"{db(r_te[0]):.1f} / {db(r_te[1]):.1f} | {db(r_tm[1]):.1f} | {e.get('scattering', {}).get('S', 0)} |")
    (OUT / "materials_table.md").write_text("\n".join(rows) + "\n")
    report["table"] = table

    # 4. Penetration through the hollow shells vs 3GPP TR 38.901 building penetration (Table 7.4.3-2)
    def T(key, th=0.0):
        _, eps, sig, d = entry_law(lib, key, F / 1e9)
        return float(db(slab_coefficients(eps, sig, d, F, np.radians([th]))[2][0]))
    f = 3.5
    l_glass, l_irr, l_conc = 2 + 0.2 * f, 23 + 0.3 * f, 5 + 4 * f
    o2i_low = 5 - 10 * math.log10(0.3 * 10 ** (-l_glass / 10) + 0.7 * 10 ** (-l_conc / 10))
    o2i_high = 5 - 10 * math.log10(0.7 * 10 ** (-l_irr / 10) + 0.3 * 10 ** (-l_conc / 10))
    pen = {"hollow_shell_two_brick_walls_db": 2 * T("brick_wall"), "hollow_shell_two_windows_db": 2 * T("window_glass"),
           "hollow_shell_two_concrete_walls_db": 2 * T("concrete_wall"),
           "tr38901_o2i_low_loss_db_one_side": o2i_low, "tr38901_o2i_high_loss_db_one_side": o2i_high,
           "tr38901_indoor_loss_db_per_m": 0.5,
           "note": "Through a building and out again: twice the O2I loss plus 0.5 dB/m inside (TR 38.901 7.4.3), "
                   "e.g. 2 x 11 + 0.5 x 20 = 32 dB for a 20 m deep low-loss building; the hollow shell gives the "
                   "two-slab values above and no interior loss."}
    (OUT / "penetration.json").write_text(json.dumps(pen, indent=1))
    report["penetration"] = pen

    # 5. Figures
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = list(lib["entries"])
    fig, axs = plt.subplots(2, 5, figsize=(22, 8.5), sharex=True)
    for ax, key in zip(axs.ravel(), keys):
        _, eps, sig, d = entry_law(lib, key, F / 1e9)
        r_te, r_tm, t_te, t_tm = slab_coefficients(eps, sig, d, F, TH)
        deg = np.degrees(TH)
        ax.plot(deg, db(r_te), "C0", label="|R| TE"); ax.plot(deg, db(r_tm), "C1", label="|R| TM")
        ax.plot(deg, db(t_te), "C0--", label="|T| TE"); ax.plot(deg, db(t_tm), "C1--", label="|T| TM")
        ax.set_ylim(-40, 1); ax.grid(alpha=.3)
        ax.set_title(f"{key}\neps {eps:.2f}, sigma {sig:.3g} S/m, d {d * 1000:.1f} mm", fontsize=10)
    axs[0, 0].legend(fontsize=8); [a.set_xlabel("incidence angle (deg)") for a in axs[1]]
    [a.set_ylabel("dB") for a in axs[:, 0]]
    fig.suptitle("Reflection and transmission of the library v1 slabs at 3.5 GHz (Sionna's ITU-R P.2040 slab model)")
    fig.tight_layout(); fig.savefig(OUT / "reflection_vs_angle.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(17, 4.6))
    for ax, (name, eps, sig, ds, nom) in zip(axs, [("brick", 3.91, 0.0291, np.linspace(0.10, 0.50, 401), 0.24),
                                                    ("concrete", 5.24, 0.1231, np.linspace(0.10, 0.40, 301), 0.25),
                                                    ("glass pane", 6.31, 0.0193, np.linspace(0.002, 0.030, 281), 0.006)]):
        for th, ls in ((0, "-"), (60, "--")):
            rr = [slab_coefficients_np(eps, sig, d, F, np.radians([th])) for d in ds]
            ax.plot(ds * 1000, [db(r[0][0]) for r in rr], "C0" + ls, label=f"TE {th} deg")
            ax.plot(ds * 1000, [db(r[1][0]) for r in rr], "C1" + ls, label=f"TM {th} deg")
        ax.axvline(nom * 1000, color="k", lw=.8); ax.set_title(f"{name}: |R| against thickness (line: library value)")
        ax.set_xlabel("thickness (mm)"); ax.set_ylabel("|R| (dB)"); ax.set_ylim(-35, 0); ax.grid(alpha=.3)
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "reflection_vs_thickness.png", dpi=110); plt.close(fig)

    fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
    for ax, (name, layers) in zip(axs, CONSTRUCTIONS.items()):
        m = multilayer_coefficients(layers, F, TH)
        ft = fits[name]
        s = slab_coefficients(ft["eps_r"], ft["sigma"], ft["thickness_m"], F, TH)
        deg = np.degrees(TH)
        for i, (lab, c) in enumerate((("TE", "C0"), ("TM", "C1"))):
            ax.plot(deg, db(m[i]), c, lw=2, label=f"|R| {lab} construction")
            ax.plot(deg, db(s[i]), c + "--", label=f"|R| {lab} fitted slab")
        ax.plot(deg, db(m[2]), "C2", lw=1, label="|T| TE construction"); ax.plot(deg, db(s[2]), "C2--", lw=1, label="|T| TE slab")
        ax.set_title(f"{name}: eps {ft['eps_r']:.2f}, sigma {ft['sigma']:.3g}, d {ft['thickness_m'] * 1000:.1f} mm, "
                     f"rms power error {ft['rms_power_err']:.3f}", fontsize=10)
        ax.set_ylim(-45, 1); ax.grid(alpha=.3); ax.set_xlabel("incidence angle (deg)"); ax.set_ylabel("dB")
    axs[0].legend(fontsize=8); fig.tight_layout(); fig.savefig(OUT / "glazing_fits.png", dpi=110); plt.close(fig)

    (OUT / "stage1_report.json").write_text(json.dumps(report, indent=1, default=float))
    print(json.dumps({"multilayer_check": chk, "penetration": pen}, indent=1, default=float))
    print(open(OUT / "materials_table.md").read())


if __name__ == "__main__":
    main()
