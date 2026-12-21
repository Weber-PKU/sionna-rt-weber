"""Canonical check of trunk scattering: Sionna's polygonal trunks against the exact solution for a dielectric cylinder.

A long vertical cylinder (radius a, height 20 m, centred at the origin, no ground) is lit by a vertically polarised
isotropic source 200 m away in the horizontal plane (a plane wave at the cylinder). Receivers on a ring of radius rho
in the same plane record the total field, normalised to the incident field without the cylinder. Sionna models the
cylinder as an N-sided prism (line of sight, specular reflection, edge diffraction with the lit region, as in the
stage-3 first pass). The reference is the exact 2D Mie series for an infinite dielectric cylinder with E along the
axis (TM_z), which a 20 m cylinder approximates at rho = 5 m (its first Fresnel zone is 0.7 m long).

Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_cylinder.py <out_dir>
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
EPS0 = 8.8541878128e-12
A, H, RHO, DTX = 0.2, 20.0, 5.0, 200.0
MATERIALS = {"moist": (15.2, 0.91), "dry": (1.99, 0.018)}       # B4 trunk_moist, ITU wood at 3.5 GHz
TABLE = int(__import__("os").environ.get("CHECK_TABLE", 100_000_000))   # de-duplication table slots


def mie_tmz_scattered(eps_r, sigma, a, rho, phi, nmax=None):
    """Scattered E_z outside an infinite dielectric cylinder for a unit plane wave exp(-jkx) (e^{jwt}, E along z).
    Only the scattered series is summed: its coefficients a_n vanish beyond n ~ ka, while the incident series would
    need n ~ k rho terms; the incident wave is added in closed form."""
    from scipy.special import hankel2, jv, jvp, h2vp
    k = 2 * math.pi * F / C0
    m = np.sqrt(complex(eps_r, -sigma / (2 * math.pi * F * EPS0)))
    ka, mka = k * a, m * k * a
    nmax = nmax or int(ka + 4 * ka ** (1 / 3) + 10)
    n = np.arange(-nmax, nmax + 1)
    an = -(m * jv(n, ka) * jvp(n, mka) - jvp(n, ka) * jv(n, mka)) / (m * hankel2(n, ka) * jvp(n, mka) - h2vp(n, ka) * jv(n, mka))
    terms = (1j ** (-n))[None] * (an * hankel2(n, k * rho))[None] * np.exp(1j * n[None] * phi[:, None])
    return terms.sum(1)


def prism_ply(path: Path, n_sides: int):
    """N-sided vertical prism with circumradius chosen so that its perimeter equals the circle's."""
    r = A * math.pi / n_sides / math.sin(math.pi / n_sides)
    ang = 2 * math.pi * np.arange(n_sides) / n_sides
    bot = [(r * math.cos(t), r * math.sin(t), -H / 2) for t in ang]
    top = [(r * math.cos(t), r * math.sin(t), H / 2) for t in ang]
    V = bot + top + [(0, 0, -H / 2), (0, 0, H / 2)]
    Fc = []
    for i in range(n_sides):
        j = (i + 1) % n_sides
        Fc += [(i, j, n_sides + j), (i, n_sides + j, n_sides + i)]
        Fc += [(2 * n_sides, j, i), (2 * n_sides + 1, n_sides + i, n_sides + j)]
    hdr = (f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
           f"element face {len(Fc)}\nproperty list uchar int vertex_indices\nend_header\n")
    path.write_text(hdr + "".join(f"{x} {y} {z}\n" for x, y, z in V) + "".join(f"3 {a} {b} {c}\n" for a, b, c in Fc))


def sionna_ring(n_sides: int, eps_r: float, sigma: float, work: Path, phi, samples=int(1e8), max_depth=2, S=0.0):
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = TABLE        # hash tables as in production (rtlib.solver, LESSONS 5)
    work.mkdir(parents=True, exist_ok=True)
    prism_ply(work / "trunk.ply", n_sides)
    (work / "scene.xml").write_text(
        '<scene version="2.1.0"><bsdf type="itu-radio-material" id="mat-trunk"><string name="type" value="wood"/>'
        '<float name="thickness" value="1.0"/></bsdf><shape type="ply" id="trunk"><string name="filename" value="trunk.ply"/>'
        '<ref id="mat-trunk" name="bsdf"/></shape></scene>')
    scene = rt.load_scene(str(work / "scene.xml"))
    scene.frequency = F
    mat = rt.RadioMaterial(name="trunk_mat", thickness=1.0, relative_permittivity=eps_r, conductivity=sigma,
                           scattering_coefficient=S, scattering_pattern="lambertian")
    for o in scene.objects.values():
        o.radio_material = mat
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter(name="tx", position=[-DTX, 0.0, 0.0]))
    for i, p in enumerate(phi):
        scene.add(rt.Receiver(name=f"rx{i}", position=[RHO * math.cos(p), RHO * math.sin(p), 0.0]))
    paths = rt.PathSolver()(scene, max_depth=max_depth, samples_per_src=samples, max_num_paths_per_src=1_000_000,
                            los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
                            diffraction=True, edge_diffraction=False, diffraction_lit_region=True, synthetic_array=True,
                            seed=1)
    def field_of(p, keep_diffuse_only=False):
        a_re, a_im = p.a
        a = (np.array(a_re) + 1j * np.array(a_im))[:, 0, 0, 0, :]      # [rx, paths]
        tau = np.array(p.tau)[:, 0, :]
        valid = np.array(p.valid)[:, 0, :]
        if keep_diffuse_only:
            it = np.array(p.interactions)                                # [depth, rx, tx, paths]
            valid = valid & (it[:, :, 0, :] == 2).any(0)                 # InteractionType.DIFFUSE
        return np.where(valid, a * np.exp(-2j * np.pi * F * tau), 0).sum(1)
    field = field_of(paths)
    if S > 0:                                                            # the diffuse pass, as in the stage-3 pipeline
        p2 = rt.PathSolver()(scene, max_depth=max_depth, samples_per_src=4_000_000, max_num_paths_per_src=4_000_000,
                             los=False, specular_reflection=True, diffuse_reflection=True, refraction=False,
                             diffraction=False, synthetic_array=True, seed=1)
        field = field + field_of(p2, keep_diffuse_only=True)
    d_inc = np.sqrt((RHO * np.cos(phi) + DTX) ** 2 + (RHO * np.sin(phi)) ** 2)
    lam = C0 / F
    inc = lam / (4 * np.pi * d_inc) * np.exp(-2j * np.pi * d_inc / lam)   # free-space LOS coefficient of the same link
    return field / inc


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    phi = np.radians(np.arange(0, 360, 0.5))                             # 0 deg: forward (behind the cylinder)
    res = {"radius_m": A, "height_m": H, "rho_m": RHO, "tx_distance_m": DTX, "phi_deg": np.degrees(phi).tolist(), "runs": {}}
    for mname, (er, sg) in MATERIALS.items():
        sc = mie_tmz_scattered(er, sg, A, RHO, phi)
        inc_ring = np.exp(-1j * 2 * math.pi * F / C0 * RHO * np.cos(phi))
        res["runs"][f"{mname}|mie"] = {"total_db": (20 * np.log10(np.abs(inc_ring + sc))).tolist(),
                                       "scattered_db": (20 * np.log10(np.abs(sc))).tolist()}
        cfgs = [(6, 0.0), (12, 0.0), (24, 0.0), (48, 0.0)] + ([(12, 0.7), (24, 0.7), (24, 0.9)] if mname == "moist" else [])
        for n, S in cfgs:
            key = f"{n}" if S == 0 else f"{n}_S{S}"
            g = sionna_ring(n, er, sg, out / f"work_{mname}_{key}", phi, S=S)
            # Sionna's field relative to the free-space field of the same link; the incident plane wave relative to the
            # origin is exp(-jk rho cos phi), and that of the link is the same up to the 200 m path, so both are comparable
            sc = g - 1.0
            res["runs"][f"{mname}|{key}"] = {"total_db": (20 * np.log10(np.maximum(np.abs(g), 1e-6))).tolist(),
                                             "scattered_db": (20 * np.log10(np.maximum(np.abs(sc), 1e-6))).tolist()}
            print(mname, key, "done", flush=True)
    (out / "cylinder.json").write_text(json.dumps(res, indent=0))
    summarise(out, res)


def summarise(out, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    phi = np.array(res["phi_deg"])
    lines = ["# Trunk scattering: Sionna prisms against the exact cylinder (TM_z, rho 5 m, radius 0.2 m)", "",
             "Scattered power relative to the incident wave, in dB, averaged (linear) over the angular sectors.", "",
             "| Run | back 135-225° | sides 45-135° and 225-315° | forward 0-45° and 315-360° (total field) | median of the per-angle difference to the exact field, 45-315° (dB) | share of angles more than 6 dB above the exact field |",
             "|---|---|---|---|---|---|"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for c, mname in enumerate(("moist", "dry")):
        for key in ("mie", "6", "12", "24", "48", "12_S0.7", "24_S0.7", "24_S0.9"):
            r = res["runs"].get(f"{mname}|{key}")
            if r is None:
                continue
            s = np.array(r["scattered_db"]); t = np.array(r["total_db"])
            ax[c].plot(phi, s, lw=2.5 if key == "mie" else 1, label="exact cylinder" if key == "mie" else f"{key}")
            lin = 10 ** (s / 10)
            back = (phi >= 135) & (phi <= 225); side = ((phi > 45) & (phi < 135)) | ((phi > 225) & (phi < 315))
            fwd = (phi <= 45) | (phi >= 315)
            m = lambda x: 10 * np.log10(np.mean(x))
            ex = np.array(res["runs"][f"{mname}|mie"]["scattered_db"])
            out_side = (phi > 45) & (phi < 315)
            glint = float(np.mean(s[out_side] > ex[out_side] + 6))
            med = float(np.median(s[out_side] - ex[out_side]))
            lines.append(f"| {mname}, {'exact' if key == 'mie' else key.replace('_', ' sides, ') + ('' if '_' in key else ' sides')} | {m(lin[back]):.1f} | {m(lin[side]):.1f} | "
                         f"{m(10 ** (t[fwd] / 10)):.1f} | {med:+.1f} | {glint:.3f} |")
        ax[c].set_title(f"{mname} trunk: scattered field at 5 m", fontsize=10)
        ax[c].set_xlabel("angle from the forward direction (deg)"); ax[c].set_ylabel("dB relative to the incident wave")
        ax[c].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "cylinder.png", dpi=120); plt.close(fig)
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
