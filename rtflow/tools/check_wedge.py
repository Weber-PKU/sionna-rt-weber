"""Canonical check of edge diffraction: one building corner, Sionna against an independent UTD reference.

A metal cube (40 m, centred so that one vertical edge lies on the z axis) has a right-angle corner (exterior wedge
angle 270 deg, n = 1.5). A vertically polarised isotropic source 100 m away in the horizontal plane through the
corner's mid-height lights both faces; receivers on a ring of radius 10 m around the edge sweep the 270 deg outside
the cube in 0.25 deg steps, crossing the incident shadow boundary and the reflection boundary. Two criteria:
  1. The total field (line of sight + reflection + diffraction) must be continuous across both boundaries: UTD is
     built so that the diffracted field cancels the jumps of the geometric-optics field.
  2. It must match a reference computed here in float64 with the Kouyoumjian-Pathak coefficient for a perfectly
     conducting wedge (soft/hard by polarisation; E along the edge is the soft case), including the exact limit of
     cot * F at the boundaries.
The source distance (100 m) and ring radius (10 m) are both large against the wavelength (8.6 cm) and small against
the 20 m half-height of the edge, so the 2D UTD formulas apply.
Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_wedge.py <out_dir>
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
K = 2 * math.pi * F / C0
SIDE, RHO, DTX = 40.0, 10.0, 100.0
PHI_TX = math.radians(220.0)          # source direction, measured from face 0 (the +x face) into the outside
N_W = 1.5                             # exterior angle 270 deg = n pi


def f_transition(x):
    """Kouyoumjian-Pathak transition function F(x) = 2j sqrt(x) e^{jx} int_sqrt(x)^inf e^{-jt^2} dt (float64)."""
    from scipy.special import fresnel
    x = np.asarray(x, float)
    s = np.sqrt(np.maximum(x, 0))
    S, C = fresnel(s * math.sqrt(2 / math.pi))
    integral = math.sqrt(math.pi / 2) * ((0.5 - C) - 1j * (0.5 - S))     # int_s^inf e^{-jt^2} dt
    return 2j * s * np.exp(1j * x) * integral


def cot_f(beta, sign, n, kl):
    """cot((pi + sign beta)/(2n)) F(kL a(beta)) with its finite limit at the boundaries."""
    N = np.round((sign * beta + math.pi) / (2 * math.pi * n))            # N+ / N- of Kouyoumjian-Pathak
    a = 2 * np.cos((2 * math.pi * n * N - sign * beta) / 2) ** 2
    psi = (math.pi + sign * beta) / (2 * n)
    out = np.empty(np.shape(beta), complex)
    eps = 1e-9
    pole = np.abs(np.sin(psi)) < eps
    out[~pole] = (np.cos(psi[~pole]) / np.sin(psi[~pole])) * f_transition(kl * a[~pole])
    eps_sign = np.sign(np.cos(psi[pole]) * (sign * beta[pole] - (2 * math.pi * n * N[pole] - math.pi)) + 1e-30)
    out[pole] = n * math.sqrt(2 * math.pi * kl) * np.exp(1j * math.pi / 4) * eps_sign
    return out


def utd_reference(phi):
    """Total E_z on the ring (relative to the incident field at the edge) for a PEC right-angle wedge."""
    phi_p = PHI_TX
    s_p, s = DTX, RHO
    L = s * s_p / (s + s_p)
    # geometric optics: incident visible if the receiver is not in the wedge's shadow; reflected from face 0 or n
    d_inc = np.sqrt(s ** 2 + s_p ** 2 - 2 * s * s_p * np.cos(phi - phi_p))
    e_inc = (s_p / d_inc) * np.exp(-1j * K * (d_inc - s_p))             # spherical wave, relative to its value at the edge
    # the incident shadow boundary continues the source-edge line: phi' - pi for a source at phi' > pi
    lit_inc = (phi > phi_p - math.pi) if phi_p > math.pi else (phi < phi_p + math.pi)
    # reflection from face n (at phi = n pi) exists for phi > 2 n pi - pi - phi_p ... only from the face seen by both
    phi_img_n = 2 * N_W * math.pi - phi_p
    phi_img_0 = -phi_p
    def refl(phi_img, valid):
        d = np.sqrt(s ** 2 + s_p ** 2 - 2 * s * s_p * np.cos(phi - phi_img))
        return np.where(valid, -(s_p / d) * np.exp(-1j * K * (d - s_p)), 0)   # soft (E along the edge): R = -1
    rsb_0 = math.pi - phi_p                                               # face 0 reflection exists for phi < pi - phi'
    rsb_n = (2 * N_W - 1) * math.pi - phi_p                               # face n reflection exists for phi > (2n-1)pi - phi'
    e_ref = refl(phi_img_0, phi < rsb_0) + refl(phi_img_n, phi > rsb_n)
    e_go = np.where(lit_inc, e_inc, 0) + e_ref
    # diffraction (soft)
    bm, bp = phi - phi_p, phi + phi_p
    kl = K * L
    D = (-np.exp(-1j * math.pi / 4) / (2 * N_W * math.sqrt(2 * math.pi * K))) * (
        cot_f(bm, +1, N_W, kl) + cot_f(bm, -1, N_W, kl) - (cot_f(bp, +1, N_W, kl) + cot_f(bp, -1, N_W, kl)))
    e_d = D * math.sqrt(s_p / (s * (s + s_p))) * np.exp(-1j * K * s)
    return e_go + e_d


def sionna_ring(phi, work: Path, material: str = "metal", samples=int(1e8)):
    import mitsuba as mi
    import sionna.rt as rt
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    SBCandidateGenerator.MIN_SPEC_COUNT_SIZE = 100_000_000
    work.mkdir(parents=True, exist_ok=True)
    h = SIDE / 2
    # cube occupying x in [-SIDE, 0], y in [-SIDE, 0]: the edge on the z axis, faces x = 0 (y < 0) and y = 0 (x < 0)
    V = [(x, y, z) for z in (-h, h) for x, y in ((0, 0), (-SIDE, 0), (-SIDE, -SIDE), (0, -SIDE))]
    Fc = [(0, 1, 5), (0, 5, 4), (1, 2, 6), (1, 6, 5), (2, 3, 7), (2, 7, 6), (3, 0, 4), (3, 4, 7), (0, 3, 2), (0, 2, 1),
          (4, 5, 6), (4, 6, 7)]
    hdr = (f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
           f"element face {len(Fc)}\nproperty list uchar int vertex_indices\nend_header\n")
    (work / "cube.ply").write_text(hdr + "".join(f"{x} {y} {z}\n" for x, y, z in V) + "".join(f"3 {a} {b} {c}\n" for a, b, c in Fc))
    (work / "scene.xml").write_text(
        f'<scene version="2.1.0"><bsdf type="itu-radio-material" id="mat-cube"><string name="type" value="{material}"/>'
        '<float name="thickness" value="1.0"/></bsdf><shape type="ply" id="cube"><string name="filename" value="cube.ply"/>'
        '<ref id="mat-cube" name="bsdf"/></shape></scene>')
    scene = rt.load_scene(str(work / "scene.xml"))
    scene.frequency = F
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    # angles measured from face 0: the outside of the corner is phi in [0, 1.5 pi]; face 0 is the +x half-plane... we
    # place face 0 along -y (x = 0, y < 0) and face n along -x (y = 0, x < 0); phi = 0 points along -y
    def xy(a):
        return (math.sin(a), -math.cos(a))           # phi measured from -y towards +x, then +y, then -x (= 1.5 pi)
    tx = xy(PHI_TX)
    scene.add(rt.Transmitter(name="tx", position=[DTX * tx[0], DTX * tx[1], 0.0]))
    for i, a in enumerate(phi):
        p = xy(a)
        scene.add(rt.Receiver(name=f"rx{i}", position=[RHO * p[0], RHO * p[1], 0.0]))
    paths = rt.PathSolver()(scene, max_depth=1, samples_per_src=samples, max_num_paths_per_src=1_000_000, los=True,
                            specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True,
                            edge_diffraction=False, diffraction_lit_region=True, synthetic_array=True, seed=1)
    a_re, a_im = paths.a
    a = (np.array(a_re) + 1j * np.array(a_im))[:, 0, 0, 0, :]
    tau = np.array(paths.tau)[:, 0, :]
    valid = np.array(paths.valid)[:, 0, :]
    lam = C0 / F
    field = np.where(valid, a * np.exp(-2j * np.pi * F * tau), 0).sum(1)
    # relative to the incident field at the edge: E_inc(edge) = lam/(4 pi DTX) e^{-jk DTX}
    return field / (lam / (4 * np.pi * DTX) * np.exp(-2j * np.pi * DTX / lam))


def main():
    import importlib.metadata as md
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    isb = math.degrees(PHI_TX - math.pi if PHI_TX > math.pi else PHI_TX + math.pi)
    rsb = math.degrees((2 * N_W - 1) * math.pi - PHI_TX)
    coarse = np.arange(0.125, 270, 0.25)                                 # 4.4 cm steps: interference fringes are aliased
    fine = {b: np.arange(b - 1.0, b + 1.0, 0.002) + 0.001 for b in (isb, rsb)}   # 0.35 mm steps across each boundary
    phi_deg = np.concatenate([coarse] + list(fine.values()))
    phi = np.radians(phi_deg)
    ref = utd_reference(phi)
    g = sionna_ring(phi, out / "work")
    db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-9))
    nc = len(coarse)
    res = {"sionna_rt": md.version("sionna-rt"), "phi_deg": coarse.tolist(), "reference_db": db(ref[:nc]).tolist(),
           "sionna_db": db(g[:nc]).tolist(), "isb_deg": isb, "rsb_deg": rsb,
           "coarse_diff_db_median": float(np.median(db(g[:nc]) - db(ref[:nc]))),
           "coarse_abs_diff_db_p50": float(np.median(np.abs(db(g[:nc]) - db(ref[:nc])))),
           "coarse_abs_diff_db_p95": float(np.percentile(np.abs(db(g[:nc]) - db(ref[:nc])), 95)),
           "coarse_complex_nmse_db": float(10 * np.log10(np.sum(np.abs(g[:nc] - ref[:nc]) ** 2) / np.sum(np.abs(ref[:nc]) ** 2)))}
    off = nc
    for name, b in (("isb", isb), ("rsb", rsb)):
        sl = slice(off, off + len(fine[b])); off += len(fine[b])
        rr, gg = ref[sl], g[sl]
        res[f"{name}_max_step_db_reference"] = float(np.abs(np.diff(db(rr))).max())
        res[f"{name}_max_step_db_sionna"] = float(np.abs(np.diff(db(gg))).max())
        res[f"{name}_max_complex_step_sionna"] = float((np.abs(np.diff(gg)) / np.abs(gg[:-1])).max())
        res[f"{name}_max_complex_step_reference"] = float((np.abs(np.diff(rr)) / np.abs(rr[:-1])).max())
        res[f"{name}_abs_diff_db_max"] = float(np.abs(db(gg) - db(rr)).max())
        res[f"{name}_window_db"] = {"phi_deg": fine[b].tolist(), "reference": db(rr).tolist(), "sionna": db(gg).tolist()}
    phi = np.radians(coarse); ref = ref[:nc]; g = g[:nc]
    (out / "wedge.json").write_text(json.dumps(res, indent=0))
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.plot(np.degrees(phi), db(ref), lw=2.5, label="UTD reference (float64)")
    ax.plot(np.degrees(phi), db(g), lw=1, label=f"Sionna RT {res['sionna_rt']}")
    for b, lab in ((isb, "shadow boundary"), (rsb, "reflection boundary")):
        ax.axvline(b, color="k", lw=0.5, ls=":"); ax.text(b, ax.get_ylim()[1] - 3, lab, fontsize=7)
    ax.set_xlabel("receiver angle from face 0 (deg)"); ax.set_ylabel("total field / incident at the edge (dB)")
    ax.legend(fontsize=7); fig.tight_layout(); fig.savefig(out / "wedge.png", dpi=120); plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if not isinstance(v, (list, dict))}, indent=1))


if __name__ == "__main__":
    main()
