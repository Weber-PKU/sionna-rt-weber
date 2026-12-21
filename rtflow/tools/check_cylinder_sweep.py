"""Trunk facets against the exact cylinder: a sweep over the number of sides, the radius and the wood moisture.

tools/check_cylinder.py compared 6-, 12-, 24- and 48-sided prisms of one radius (0.2 m) with the exact Mie series and
looked at the back and side sectors only. This sweep asks which faceting reproduces a round trunk under geometric
optics plus UTD, and whether the answer depends on the facet width in wavelengths (facet = 2 pi a / N for the
perimeter-matched prism) rather than on N itself. It adds the forward sector's scattered field (total minus incident),
where the field behind the trunk is formed by diffraction at wedges wider than 90 degrees (the subject of PR #90).

Per run (one radius, material, number of sides), on a ring of radius 5 m in 0.5 deg steps (0 deg = forward):
  median_db_side      median over 45-315 deg of the per-angle difference of scattered power to the exact field
  glint_share         share of 45-315 deg more than 6 dB above the exact field
  sector errors       back 135-225, sides, forward 0-45 / 315-360 (scattered field), linear sector means, Sionna - exact
  fwd_median_db       median per-angle difference of the forward scattered field
  seconds             trace time
Criteria used to choose a faceting (proposed in the verification plan): |median_db_side| <= 1 dB, every sector mean
within 1 dB, glint share <= 2 %.

Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_cylinder_sweep.py <out_dir> [--sides 6,8,12,16,24,32,48]
                              [--radii 0.1,0.2,0.3] [--materials moist,dry] [--samples 1e8]
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
sys.path.insert(0, str(CODE / "tools"))
import check_cylinder as cc  # noqa: E402  (the prism mesh, the Mie series and the Sionna ring)

LAM = cc.C0 / cc.F


def metrics(phi_deg, sc_sionna, sc_exact):
    s = 20 * np.log10(np.maximum(np.abs(sc_sionna), 1e-9)); e = 20 * np.log10(np.maximum(np.abs(sc_exact), 1e-9))
    side = (phi_deg > 45) & (phi_deg < 315)
    back = (phi_deg >= 135) & (phi_deg <= 225)
    lat = ((phi_deg > 45) & (phi_deg < 135)) | ((phi_deg > 225) & (phi_deg < 315))
    fwd = (phi_deg <= 45) | (phi_deg >= 315)
    m = lambda x, msk: 10 * np.log10(np.mean(np.abs(x[msk]) ** 2))
    return {"median_db_side": float(np.median(s[side] - e[side])),
            "glint_share": float(np.mean(s[side] > e[side] + 6)),
            "back_err_db": m(sc_sionna, back) - m(sc_exact, back),
            "lat_err_db": m(sc_sionna, lat) - m(sc_exact, lat),
            "fwd_err_db": m(sc_sionna, fwd) - m(sc_exact, fwd),
            "fwd_median_db": float(np.median(s[fwd] - e[fwd])),
            "exact_back_db": m(sc_exact, back), "exact_fwd_db": m(sc_exact, fwd)}


def main():
    import importlib.metadata as md
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sides", default="6,8,12,16,24,32,48")
    ap.add_argument("--radii", default="0.1,0.2,0.3")
    ap.add_argument("--materials", default="moist,dry")
    ap.add_argument("--samples", type=float, default=1e8)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    phi = np.radians(np.arange(0, 360, 0.5))
    phi_deg = np.degrees(phi)
    inc_ring = np.exp(-1j * 2 * math.pi * cc.F / cc.C0 * cc.RHO * np.cos(phi))
    rows, store = [], {}
    for a in [float(x) for x in args.radii.split(",")]:
        cc.A = a                                                       # prism_ply reads the module's radius
        for mname in args.materials.split(","):
            er, sg = cc.MATERIALS[mname]
            exact = cc.mie_tmz_scattered(er, sg, a, cc.RHO, phi)
            store[f"{a}|{mname}|exact"] = (20 * np.log10(np.abs(exact))).tolist()
            for n in [int(x) for x in args.sides.split(",")]:
                t0 = time.time()
                g = cc.sionna_ring(n, er, sg, out / "work" / f"a{a}_{mname}_{n}", phi, samples=int(args.samples))
                secs = time.time() - t0
                # g is relative to the free-space field of the same link; the incident plane wave at the ring is
                # exp(-jk rho cos phi) relative to the origin, equal to the link's up to the common 200 m path
                sc = g - 1.0
                r = {"radius_m": a, "material": mname, "sides": n, "facet_m": 2 * math.pi * a / n,
                     "facet_lambda": 2 * math.pi * a / n / LAM, "interior_angle_deg": 180.0 * (n - 2) / n,
                     "seconds": secs, **metrics(phi_deg, sc, exact)}
                r["passes"] = bool(abs(r["median_db_side"]) <= 1 and max(abs(r["back_err_db"]), abs(r["lat_err_db"]),
                                                                          abs(r["fwd_err_db"])) <= 1 and r["glint_share"] <= 0.02)
                rows.append(r)
                store[f"{a}|{mname}|{n}"] = (20 * np.log10(np.maximum(np.abs(sc), 1e-9))).tolist()
                print(f"a {a} {mname} N {n}: median {r['median_db_side']:+.2f} dB, glints {r['glint_share']:.3f}, "
                      f"fwd {r['fwd_err_db']:+.2f} dB, {secs:.0f} s", flush=True)
    ver = md.version("sionna-rt")
    (out / "sweep.json").write_text(json.dumps({"sionna_rt": ver, "args": vars(args), "rows": rows,
                                                "phi_deg": phi_deg.tolist(), "scattered_db": store}))
    lines = [f"# Trunk facets against the exact cylinder · sionna-rt {ver}", "",
             "Scattered field on a 5 m ring, TM_z (E along the trunk). Errors are Sionna minus exact. Criteria: "
             "|median| <= 1 dB, sector means within 1 dB, glints (> 6 dB above exact) <= 2 % of 45-315 deg.", "",
             "| radius (m) | wood | sides | facet (λ) | median 45-315° (dB) | glints | back / sides / forward sector error (dB) | forward median (dB) | passes |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['radius_m']:g} | {r['material']} | {r['sides']} | {r['facet_lambda']:.2f} | {r['median_db_side']:+.2f} | "
                     f"{r['glint_share']:.3f} | {r['back_err_db']:+.2f} / {r['lat_err_db']:+.2f} / {r['fwd_err_db']:+.2f} | "
                     f"{r['fwd_median_db']:+.2f} | {'yes' if r['passes'] else 'no'} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.8))
    for mname, ls in (("moist", "-"), ("dry", "--")):
        for a in sorted({r["radius_m"] for r in rows}):
            rr = [r for r in rows if r["material"] == mname and r["radius_m"] == a]
            if not rr:
                continue
            x = [r["facet_lambda"] for r in rr]
            ax[0].plot(x, [r["median_db_side"] for r in rr], ls, marker="o", label=f"{mname}, a {a:g} m")
            ax[1].plot(x, [100 * r["glint_share"] for r in rr], ls, marker="o")
            ax[2].plot(x, [r["fwd_err_db"] for r in rr], ls, marker="o")
    for k, t in enumerate(("median error 45-315° (dB)", "glints (% of angles)", "forward sector error (dB)")):
        ax[k].set_xscale("log"); ax[k].set_xlabel("facet width (wavelengths)"); ax[k].set_title(t, fontsize=9)
        ax[k].axvline(1.0, color="k", lw=0.5, ls=":")
    ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / "facets.png", dpi=110); plt.close(fig)


if __name__ == "__main__":
    main()
