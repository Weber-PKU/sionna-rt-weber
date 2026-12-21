"""Canonical check of edge diffraction over wedge angles, materials, polarisations and reciprocity.

Extends tools/check_wedge.py (one right-angle metal corner, V polarisation) to the cases that matter for the
campus scene and for the two upstream fixes carried by the custom Sionna build (sionna-rt 2.2.1+weber.1):
  * PR #90 (issue #89): diffracted paths behind wedges whose interior angle exceeds 90 deg were lost. Prism trunks
    (6 sides: 120 deg, 12: 150 deg, 24: 165 deg) and obtuse building corners are such wedges.
  * PR #97 (issues #84, #85): the wedge diffraction matrix was not assembled in the Kouyoumjian-Pathak form, which
    broke the reflection-boundary cancellation and, through an R_n = -I override for wide exterior angles,
    TX/RX reciprocity.
  * PR #68 (merged in 2.1.0; absent from 2.0.1): dielectric wedges evaluated their Fresnel coefficients with wrong
    arguments.

Geometry. A long closed triangular prism (height 2 h) whose edge lies on the z axis. Exterior angles phi are measured
counter-clockwise from face 0 (the +x half-plane) and span [0, n pi], n = 2 - alpha / pi for an interior angle alpha.
A source at distance s' and angle phi' in the plane z = 0 lights the edge; receivers on a ring of radius rho sweep the
exterior. Two source placements per wedge: 'a' grazes face 0 (phi' = (n - 1) pi / 2), so that only face 0 is lit and
a shadow region exists behind face n; 'b' is its mirror image (phi' = n pi - phi'_a). By symmetry the field of 'b'
at phi equals that of 'a' at n pi - phi, which tests that Sionna treats both faces of a wedge alike.

Reference. 2D UTD in float64: the Kouyoumjian-Pathak coefficient for a perfectly conducting wedge (soft for E along
the edge, i.e. V; hard for E in the plane, i.e. H), extended to lossy wedges with the heuristic of Luebbers (IEEE TAP
1984), in which the two reflection-boundary terms are weighted by the Fresnel coefficients R_0 and R_n of the faces.
The reflection coefficients are those of Sionna's own slab model (ITU-R P.2040, thickness 1 m as in the material
library), computed independently in numpy (rtlib.materials.slab_coefficients_np). Two variants differ only in the
angle at which R_n is evaluated: Luebbers' choice (grazing angle n pi - phi of the diffracted ray on face n) and the
choice Sionna's code makes (the incident ray's angle to face n, |ki . n_n|). For a perfect conductor both are -1 / +1,
so the metal cases test the exact KP coefficient; for dielectrics the reference tests the implementation of the
heuristic, not the physics.

Reciprocity. With --reverse, sources are placed on the ring (2 deg steps) and one receiver at the original source;
the coefficients must equal the forward ones (transposed ports) for every path class.

Usage (from the site folder, GPU):
  python -s $RTFLOW/tools/check_wedge_sweep.py <out_dir> [--alphas 60,90,120,150,165] [--materials metal,brick,concrete,wood,live_wood]
                                       [--samples 1e8] [--reverse]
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

F = 3.5e9
C0 = 299792458.0
K = 2 * math.pi * F / C0
LAM = C0 / F
H, L, RHO, DTX = 20.0, 60.0, 10.0, 100.0        # half-height and face length of the prism, ring radius, source distance
THICKNESS = 1.0                                 # slab thickness of every material (half-space equivalent, library v1)


# ------------------------------------------------------------------------------------------------ materials
def material_params(name: str) -> tuple[float, float]:
    """(eps_r, sigma) at F: ITU-R P.2040 entries as tabulated by Sionna, live wood from Ulaby-El-Rayes (mg 0.5)."""
    from rtlib.materials import itu_law, vegetation_permittivity
    if name == "live_wood":
        return vegetation_permittivity(F / 1e9, 0.5)
    a, b, c, d = itu_law(name, F / 1e9)
    return a * (F / 1e9) ** b, c * (F / 1e9) ** d


def fresnel(eps_r: float, sigma: float, cos_theta) -> tuple[np.ndarray, np.ndarray]:
    """(R_TE, R_TM) of the slab for incidence angles with cos(theta) = cos_theta (Sionna's sign conventions)."""
    from rtlib.materials import complex_permittivity, slab_coefficients_np
    c = np.clip(np.abs(np.asarray(cos_theta, float)), 0.0, 1.0)
    r_te, r_tm, _, _ = slab_coefficients_np(eps_r, sigma, THICKNESS, F, np.arccos(c))
    r_te, r_tm = np.asarray(r_te), np.asarray(r_tm)
    bad = ~(np.isfinite(r_te) & np.isfinite(r_tm))
    if bad.any():                                    # opaque slab (metal): the half-space Fresnel coefficients
        eta = complex_permittivity(eps_r, sigma, F)
        root = np.sqrt(eta - (1 - c ** 2) + 0j)
        r_te = np.where(bad, (c - root) / (c + root), r_te)
        r_tm = np.where(bad, (eta * c - root) / (eta * c + root), r_tm)
    return r_te, r_tm


# ------------------------------------------------------------------------------------------------ reference
def f_transition(x):
    """Kouyoumjian-Pathak transition function F(x) = 2j sqrt(x) e^{jx} int_sqrt(x)^inf e^{-jt^2} dt (float64)."""
    from scipy.special import fresnel as fr
    x = np.asarray(x, float)
    s = np.sqrt(np.maximum(x, 0))
    S, C = fr(s * math.sqrt(2 / math.pi))
    integral = math.sqrt(math.pi / 2) * ((0.5 - C) - 1j * (0.5 - S))
    return 2j * s * np.exp(1j * x) * integral


def cot_f(beta, sign, n, kl):
    """cot((pi + sign beta)/(2n)) F(kL a^sign(beta)) with its finite limit at the shadow and reflection boundaries."""
    beta = np.asarray(beta, float)
    N = np.round((sign * beta + math.pi) / (2 * math.pi * n))
    a = 2 * np.cos((2 * math.pi * n * N - sign * beta) / 2) ** 2
    psi = (math.pi + sign * beta) / (2 * n)
    out = np.empty(beta.shape, complex)
    pole = np.abs(np.sin(psi)) < 1e-9
    out[~pole] = (np.cos(psi[~pole]) / np.sin(psi[~pole])) * f_transition(kl * a[~pole])
    eps_sign = np.sign(np.cos(psi[pole]) * (sign * beta[pole] - (2 * math.pi * n * N[pole] - math.pi)) + 1e-30)
    out[pole] = n * math.sqrt(2 * math.pi * kl) * np.exp(1j * math.pi / 4) * eps_sign
    return out


def boundaries(phi_p: float, n: float) -> dict:
    """Shadow and reflection boundaries inside the exterior [0, n pi] for a source at phi_p."""
    b = {}
    if phi_p < math.pi and phi_p + math.pi < n * math.pi:
        b["isb"] = phi_p + math.pi
    if phi_p > math.pi:
        b["isb"] = phi_p - math.pi
    if phi_p < math.pi:
        b["rsb0"] = math.pi - phi_p
    if phi_p > (n - 1) * math.pi:
        b["rsbn"] = (2 * n - 1) * math.pi - phi_p
    return {k: v for k, v in b.items() if 0 < v < n * math.pi}


def reference(phi, phi_p: float, n: float, eps_r: float, sigma: float, pol: str, variant: str = "sionna"):
    """Total field on the ring relative to the incident field at the edge; also its GO and diffracted parts.
    pol 'V' (E along the edge, soft) or 'H' (E in the plane, hard); variant 'sionna' or 'luebbers' (angle of R_n)."""
    phi = np.asarray(phi, float)
    s, sp = RHO, DTX
    is_te = pol == "V"
    pick = lambda rr: rr[0] if is_te else rr[1]

    def spherical(phi_src):
        d = np.sqrt(s ** 2 + sp ** 2 - 2 * s * sp * np.cos(phi - phi_src))
        return d, (sp / d) * np.exp(-1j * K * (d - sp))

    _, e_inc = spherical(phi_p)
    lit = np.ones_like(phi, bool)
    if phi_p < math.pi:
        lit &= ~(phi > phi_p + math.pi)
    if phi_p > math.pi:
        lit &= ~(phi < phi_p - math.pi)
    e_go = np.where(lit, e_inc, 0)
    if phi_p < math.pi:                                         # face 0 lit
        d, e = spherical(-phi_p)
        cos_th = (s * np.sin(phi) + sp * math.sin(phi_p)) / d   # sin of the grazing angle = cos of incidence
        R = pick(fresnel(eps_r, sigma, cos_th))
        e_go = e_go + np.where(phi < math.pi - phi_p, R * e, 0)
    if phi_p > (n - 1) * math.pi:                               # face n lit
        d, e = spherical(2 * n * math.pi - phi_p)
        cos_th = (s * np.sin(n * math.pi - phi) + sp * math.sin(n * math.pi - phi_p)) / d
        R = pick(fresnel(eps_r, sigma, cos_th))
        e_go = e_go + np.where(phi > (2 * n - 1) * math.pi - phi_p, R * e, 0)
    # diffraction: Kouyoumjian-Pathak with Luebbers' reflection-coefficient weights
    bm, bp = phi - phi_p, phi + phi_p
    kl = K * s * sp / (s + sp)
    R0 = pick(fresnel(eps_r, sigma, np.full_like(phi, abs(math.sin(phi_p)))))
    if variant == "luebbers":
        Rn = pick(fresnel(eps_r, sigma, np.abs(np.sin(n * math.pi - phi))))
    else:
        Rn = pick(fresnel(eps_r, sigma, np.full_like(phi, abs(math.sin(n * math.pi - phi_p)))))
    D = (-np.exp(-1j * math.pi / 4) / (2 * n * math.sqrt(2 * math.pi * K))) * (
        cot_f(bm, +1, n, kl) + cot_f(bm, -1, n, kl) + R0 * cot_f(bp, -1, n, kl) + Rn * cot_f(bp, +1, n, kl))
    e_d = D * math.sqrt(sp / (s * (s + sp))) * np.exp(-1j * K * s)
    return e_go + e_d, e_go, e_d


# ------------------------------------------------------------------------------------------------ Sionna
def xy(phi):
    return np.stack([np.cos(phi), np.sin(phi)], -1)


def write_scene(work: Path, alpha_deg: float):
    """Closed triangular prism O, A, B (edge at O on the z axis): face 0 along +x, face n at angle n pi."""
    work.mkdir(parents=True, exist_ok=True)
    al = math.radians(alpha_deg)
    O, A, B = (0.0, 0.0), (L, 0.0), (L * math.cos(al), -L * math.sin(al))     # solid between angle -alpha and 0
    V = [(x, y, z) for z in (-H, H) for (x, y) in (O, A, B)]                  # 0 1 2 bottom, 3 4 5 top
    Fc = [(0, 1, 2), (3, 4, 5),                                               # bottom, top
          (0, 1, 4), (0, 4, 3),                                               # face 0 (O-A)
          (2, 0, 3), (2, 3, 5),                                               # face n (O-B)
          (1, 2, 5), (1, 5, 4)]                                               # closing face (A-B)
    P = np.array(V); cen = P.mean(0)
    for i, (a, b, c) in enumerate(Fc):                                        # orient every normal outwards
        nrm = np.cross(P[b] - P[a], P[c] - P[a])
        if np.dot(nrm, (P[a] + P[b] + P[c]) / 3 - cen) < 0:
            Fc[i] = (a, c, b)
    hdr =(f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
           f"element face {len(Fc)}\nproperty list uchar int vertex_indices\nend_header\n")
    (work / "wedge.ply").write_text(hdr + "".join(f"{x} {y} {z}\n" for x, y, z in V)
                                    + "".join(f"3 {a} {b} {c}\n" for a, b, c in Fc))
    (work / "scene.xml").write_text(
        '<scene version="2.1.0"><bsdf type="itu-radio-material" id="mat-wedge"><string name="type" value="metal"/>'
        '<float name="thickness" value="1.0"/></bsdf><shape type="ply" id="wedge"><string name="filename" value="wedge.ply"/>'
        '<ref id="mat-wedge" name="bsdf"/></shape></scene>')


def load(work: Path, eps_r: float, sigma: float):
    import sionna.rt as rt
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000                  # hash tables as in production (LESSONS 5)
    scene = rt.load_scene(str(work / "scene.xml"))
    scene.frequency = F
    mat = rt.RadioMaterial(name="wedge_mat", thickness=THICKNESS, relative_permittivity=eps_r, conductivity=sigma)
    for o in scene.objects.values():
        o.radio_material = mat
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="VH")
    return scene


def trace(scene, tx_xy, rx_xy, samples: int, chunk: int = 16):
    """Returns per (rx, tx) pair: field per port pair [rx, tx, 2, 2] (rx port, tx port) for all paths, for diffracted
    paths only, for LOS only, and the number of valid diffracted paths. Ports: 0 = V, 1 = H.
    Many sources are traced in chunks with small candidate buffers and hash tables (each source owns its own)."""
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    if len(tx_xy) > 1:
        SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 1_000_000
        parts = [_trace(scene, tx_xy[i:i + chunk], rx_xy, samples, 100_000) for i in range(0, len(tx_xy), chunk)]
        SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000
        return {k: np.concatenate([p[k] for p in parts], 1) for k in parts[0]}
    return _trace(scene, tx_xy, rx_xy, samples, 1_000_000)


def _trace(scene, tx_xy, rx_xy, samples: int, max_paths: int):
    import sionna.rt as rt
    for name in list(scene.transmitters):
        scene.remove(name)
    for name in list(scene.receivers):
        scene.remove(name)
    for i, p in enumerate(tx_xy):
        scene.add(rt.Transmitter(name=f"tx{i}", position=[float(p[0]), float(p[1]), 0.0]))
    for i, p in enumerate(rx_xy):
        scene.add(rt.Receiver(name=f"rx{i}", position=[float(p[0]), float(p[1]), 0.0]))
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=int(samples), max_num_paths_per_src=int(max_paths),
                            los=True, specular_reflection=True, diffuse_reflection=False, refraction=False,
                            diffraction=True, edge_diffraction=False, diffraction_lit_region=True,
                            synthetic_array=True, seed=1)
    a_re, a_im = paths.a
    a = np.array(a_re) + 1j * np.array(a_im)                     # [rx, rx_port, tx, tx_port, p]
    if a.size == 0:                                              # no path at all for these sources and receivers
        z = np.zeros((len(rx_xy), len(tx_xy), 2, 2), complex)
        return {"total": z, "diff": z.copy(), "los": z.copy(), "n_diff": np.zeros((len(rx_xy), len(tx_xy)), int)}
    a = a.reshape(len(rx_xy), 2, len(tx_xy), 2, -1).transpose(0, 2, 1, 3, 4)   # [rx, tx, rxp, txp, p]
    tau = np.array(paths.tau).reshape(len(rx_xy), len(tx_xy), -1)
    valid = np.array(paths.valid).reshape(len(rx_xy), len(tx_xy), -1)
    it = np.array(paths.interactions).reshape(-1, len(rx_xy), len(tx_xy), tau.shape[-1])   # [depth, rx, tx, p]
    is_diff = (it == 8).any(0)
    is_los = (it == 0).all(0)
    ph = np.exp(-2j * np.pi * F * tau)[:, :, None, None, :]
    w = lambda m: np.where((valid & m)[:, :, None, None, :], a * ph, 0).sum(-1)
    return {"total": w(np.ones_like(valid)), "diff": w(is_diff), "los": w(is_los),
            "n_diff": (valid & is_diff).sum(-1)}


def normalise(los, e_inc_ref, lit):
    """Complex constant c with Sionna's LOS = c * reference incident field (per port); checks its magnitude."""
    c = np.median((los[lit] / e_inc_ref[lit]).real) + 1j * np.median((los[lit] / e_inc_ref[lit]).imag)
    expected = LAM / (4 * math.pi * DTX)
    return c, float(abs(c) / expected)


# ------------------------------------------------------------------------------------------------ one case
def db(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-12))


def run_case(out: Path, alpha: float, mat: str, placement: str, samples: int) -> dict:
    n = 2 - alpha / 180.0
    phi_pa = (n - 1) * math.pi / 2
    phi_p = phi_pa if placement == "a" else n * math.pi - phi_pa
    eps_r, sigma = material_params(mat)
    bnd = boundaries(phi_p, n)
    coarse = np.arange(0.125, math.degrees(n * math.pi), 0.25)
    fine = {k: np.arange(math.degrees(v) - 1.0, math.degrees(v) + 1.0, 0.002) + 0.001 for k, v in bnd.items()}
    phi_deg = np.concatenate([coarse] + list(fine.values()))
    phi = np.radians(phi_deg)
    work = out / "work" / f"a{alpha:g}"
    if not (work / "scene.xml").exists():
        write_scene(work, alpha)
    scene = load(work, eps_r, sigma)
    t0 = time.time()
    tr = trace(scene, DTX * xy(np.array([phi_p])), RHO * xy(phi), samples)
    secs = time.time() - t0
    res = {"alpha_deg": alpha, "n": n, "material": mat, "eps_r": eps_r, "sigma": sigma, "placement": placement,
           "phi_p_deg": math.degrees(phi_p), "boundaries_deg": {k: math.degrees(v) for k, v in bnd.items()},
           "seconds": secs, "samples": samples}
    nc = len(coarse)
    for pi_, pol in enumerate(("V", "H")):
        ref, go, dref = reference(phi, phi_p, n, eps_r, sigma, pol, "sionna")
        ref_l, _, _ = reference(phi, phi_p, n, eps_r, sigma, pol, "luebbers")
        # incident-only reference for the normalisation (lit region, away from boundaries)
        d_inc = np.sqrt(RHO ** 2 + DTX ** 2 - 2 * RHO * DTX * np.cos(phi - phi_p))
        inc = (DTX / d_inc) * np.exp(-1j * K * (d_inc - DTX))
        los = tr["los"][:, 0, pi_, pi_]
        lit = np.abs(los) > 0
        c, mag = normalise(los, inc, lit)
        g = tr["total"][:, 0, pi_, pi_] / c
        gd = tr["diff"][:, 0, pi_, pi_] / c
        xpol = np.abs(tr["total"][:, 0, 1 - pi_, pi_]) / np.maximum(np.abs(tr["total"][:, 0, pi_, pi_]), 1e-30)
        shadow = (np.abs(go) == 0)[:nc]
        r = {"norm_phase_deg": float(np.degrees(np.angle(c))), "norm_mag_over_expected": mag,
             "xpol_max_db": float(db(xpol.max())),
             "nmse_db": float(10 * np.log10(np.sum(np.abs(g[:nc] - ref[:nc]) ** 2) / np.sum(np.abs(ref[:nc]) ** 2))),
             "nmse_db_luebbers": float(10 * np.log10(np.sum(np.abs(g[:nc] - ref_l[:nc]) ** 2) / np.sum(np.abs(ref_l[:nc]) ** 2))),
             "abs_diff_db_p50": float(np.median(np.abs(db(g[:nc]) - db(ref[:nc])))),
             "abs_diff_db_p95": float(np.percentile(np.abs(db(g[:nc]) - db(ref[:nc])), 95)),
             "diffracted_nmse_db": float(10 * np.log10(np.sum(np.abs(gd[:nc] - dref[:nc]) ** 2) / np.sum(np.abs(dref[:nc]) ** 2))),
             "shadow_points": int(shadow.sum()),
             "shadow_points_with_diffraction": int((tr["n_diff"][:nc, 0][shadow] > 0).sum()),
             "shadow_abs_diff_db_p50": float(np.median(np.abs(db(g[:nc][shadow]) - db(ref[:nc][shadow])))) if shadow.any() else None}
        off = nc
        for k, v in fine.items():
            sl = slice(off, off + len(v)); off += len(v)
            r[f"{k}_max_step_db_reference"] = float(np.abs(np.diff(db(ref[sl]))).max())
            r[f"{k}_max_step_db_sionna"] = float(np.abs(np.diff(db(g[sl]))).max())
            r[f"{k}_abs_diff_db_max"] = float(np.abs(db(g[sl]) - db(ref[sl])).max())
        res[pol] = r
        res[f"{pol}_curves"] = {"phi_deg": coarse.tolist(), "reference_db": db(ref[:nc]).tolist(),
                                "sionna_db": db(g[:nc]).tolist(), "sionna": [g[:nc].real.tolist(), g[:nc].imag.tolist()]}
    return res


def reverse_case(out: Path, alpha: float, mat: str, samples: int) -> dict:
    """Reciprocity: forward (source far, receivers on the ring) against reverse (sources on the ring)."""
    n = 2 - alpha / 180.0
    phi_p = (n - 1) * math.pi / 2
    eps_r, sigma = material_params(mat)
    ring = np.radians(np.arange(1.0, math.degrees(n * math.pi) - 0.5, 2.0))
    work = out / "work" / f"a{alpha:g}"
    if not (work / "scene.xml").exists():
        write_scene(work, alpha)
    scene = load(work, eps_r, sigma)
    far = DTX * xy(np.array([phi_p]))
    fw = trace(scene, far, RHO * xy(ring), samples)                            # [ring, 1, rxp, txp]
    rv = trace(scene, RHO * xy(ring), far, samples)                            # [1, ring, rxp, txp]
    res = {"alpha_deg": alpha, "material": mat, "phi_p_deg": math.degrees(phi_p), "ring_deg": np.degrees(ring).tolist()}
    for part in ("total", "diff"):
        f = fw[part][:, 0]                                                     # [ring, rxp, txp]
        r = np.swapaxes(rv[part][0], 1, 2)                                     # reverse, ports transposed
        for pi_, pol in enumerate(("V", "H")):
            ff, rr = f[:, pi_, pi_], r[:, pi_, pi_]
            ok = np.abs(ff) > 1e-12
            ratio = np.abs(db(rr[ok]) - db(ff[ok]))
            res[f"{part}_{pol}_max_abs_db"] = float(ratio.max()) if ok.any() else None
            res[f"{part}_{pol}_p95_abs_db"] = float(np.percentile(ratio, 95)) if ok.any() else None
            res[f"{part}_{pol}_max_rel_err"] = float((np.abs(rr[ok] - ff[ok]) / np.abs(ff[ok])).max()) if ok.any() else None
            # NMSE over the ring: insensitive to the interference nulls that dominate per-angle dB differences
            den = np.sum(np.abs(ff) ** 2)
            res[f"{part}_{pol}_nmse_db"] = float(10 * np.log10(np.sum(np.abs(rr - ff) ** 2) / den)) if den > 0 else None
            # ring points where one direction finds a field and the other none (e.g. a lost shadow path)
            res[f"{part}_{pol}_one_sided_points"] = int(np.sum((np.abs(ff) > 0) != (np.abs(rr) > 0)))
    return res


def summarise(out: Path, cases: list, rev: list):
    import importlib.metadata as md
    ver = md.version("sionna-rt")
    lines = [f"# Wedge sweep · sionna-rt {ver}", "",
             "Total field on a 10 m ring around the edge of a long prism, relative to the incident field at the edge, against "
             "the float64 UTD reference (Kouyoumjian-Pathak; Luebbers' weights for lossy wedges, R_n at the angle Sionna uses). "
             "Placement a: source grazing face 0 (shadow behind face n); b: its mirror image. ISB / RSB: steps across the "
             "boundaries (0.002 deg grid), Sionna against the reference.", "",
             "| alpha | material | place | pol | NMSE (dB) | NMSE, Luebbers R_n (dB) | p95 abs diff (dB) | diffracted NMSE (dB) | shadow pts with diffraction | boundary steps Sionna / ref (dB) | max diff near boundaries (dB) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for c in cases:
        for pol in ("V", "H"):
            r = c[pol]
            steps = ", ".join(f"{k} {r[f'{k}_max_step_db_sionna']:.2f}/{r[f'{k}_max_step_db_reference']:.2f}" for k in c["boundaries_deg"])
            near = max((r[f"{k}_abs_diff_db_max"] for k in c["boundaries_deg"]), default=float("nan"))
            sh = f"{r['shadow_points_with_diffraction']}/{r['shadow_points']}" if r["shadow_points"] else "-"
            lines.append(f"| {c['alpha_deg']:g} | {c['material']} | {c['placement']} | {pol} | {r['nmse_db']:.1f} | "
                         f"{r['nmse_db_luebbers']:.1f} | {r['abs_diff_db_p95']:.2f} | {r['diffracted_nmse_db']:.1f} | {sh} | {steps} | {near:.2f} |")
    # mirror symmetry
    lines += ["", "## Mirror symmetry (placement b at phi against a at n pi - phi; max abs dB difference)", "",
              "| alpha | material | V | H |", "|---|---|---|---|"]
    by = {(c["alpha_deg"], c["material"], c["placement"]): c for c in cases}
    for (al, m, p), c in by.items():
        if p != "a" or (al, m, "b") not in by:
            continue
        b = by[(al, m, "b")]
        vals = []
        for pol in ("V", "H"):
            ga = np.array(c[f"{pol}_curves"]["sionna_db"]); gb = np.array(b[f"{pol}_curves"]["sionna_db"])
            vals.append(float(np.max(np.abs(ga - gb[::-1]))))
        lines.append(f"| {al:g} | {m} | {vals[0]:.2f} | {vals[1]:.2f} |")
    if rev:
        lines += ["", "## Reciprocity (reverse against forward, 2 deg steps)", "",
                  "Each cell: NMSE of the reverse against the forward field over the ring (dB); p95 of the per-angle "
                  "magnitude difference (dB).", "",
                  "| alpha | material | total V | total H | diffracted V | diffracted H |", "|---|---|---|---|---|---|"]
        for r in rev:
            f = lambda k: (f"{r[k + '_nmse_db']:.1f} / {r[k + '_p95_abs_db']:.2f}" if r.get(k + "_nmse_db") is not None
                           and r[k + "_p95_abs_db"] is not None else "-") + (f" ({r[k + '_one_sided_points']} one-sided)"
                                                                               if r.get(k + "_one_sided_points") else "")
            lines.append(f"| {r['alpha_deg']:g} | {r['material']} | {f('total_V')} | {f('total_H')} | {f('diff_V')} | {f('diff_H')} |")
    (out / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    for c in cases:
        fig, ax = plt.subplots(1, 2, figsize=(12, 3.6))
        for k, pol in enumerate(("V", "H")):
            cv = c[f"{pol}_curves"]
            ax[k].plot(cv["phi_deg"], cv["reference_db"], lw=2.5, label="UTD reference (float64)")
            ax[k].plot(cv["phi_deg"], cv["sionna_db"], lw=1, label=f"Sionna RT {ver}")
            for b, v in c["boundaries_deg"].items():
                ax[k].axvline(v, color="k", lw=0.5, ls=":")
            ax[k].set_title(f"alpha {c['alpha_deg']:g}, {c['material']}, {c['placement']}, {pol}", fontsize=9)
            ax[k].set_xlabel("receiver angle from face 0 (deg)"); ax[k].set_ylabel("dB rel. incident at edge")
            ax[k].legend(fontsize=7)
        fig.tight_layout(); fig.savefig(out / f"wedge_a{c['alpha_deg']:g}_{c['material']}_{c['placement']}.png", dpi=100)
        plt.close(fig)


def main():
    import importlib.metadata as md
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--alphas", default="60,90,120,150,165")
    ap.add_argument("--materials", default="metal,brick,concrete,wood,live_wood")
    ap.add_argument("--placements", default="a,b")
    ap.add_argument("--samples", type=float, default=1e8)
    ap.add_argument("--reverse", action="store_true")
    ap.add_argument("--reverse-samples", type=float, default=2e6)
    ap.add_argument("--reverse-only", action="store_true", help="only the reciprocity runs (implies --reverse)")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    cases, rev = [], []
    for alpha in [float(x) for x in args.alphas.split(",")]:
        for mat in args.materials.split(","):
            for pl in ([] if args.reverse_only else args.placements.split(",")):
                c = run_case(out, alpha, mat, pl, int(args.samples))
                cases.append(c)
                print(f"alpha {alpha:g} {mat} {pl}: V NMSE {c['V']['nmse_db']:.1f} dB, H NMSE {c['H']['nmse_db']:.1f} dB, "
                      f"{c['seconds']:.0f} s", flush=True)
            if args.reverse or args.reverse_only:
                rev.append(reverse_case(out, alpha, mat, int(args.reverse_samples)))
    meta = {"sionna_rt": md.version("sionna-rt"), "mitsuba": md.version("mitsuba"), "drjit": md.version("drjit"),
            "args": vars(args), "geometry": {"H": H, "L": L, "rho": RHO, "s_prime": DTX, "f_hz": F, "thickness": THICKNESS}}
    (out / "sweep.json").write_text(json.dumps({"meta": meta, "cases": cases, "reverse": rev}))
    summarise(out, cases, rev)


if __name__ == "__main__":
    main()
