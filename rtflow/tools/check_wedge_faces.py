"""Which face labelling of a diffracting wedge is right when the source lights both faces (LESSONS 60).

Sionna returns some diffraction paths twice, once per face labelling (which face is the 0-face), with different
coefficients. The Kouyoumjian-Pathak coefficient of a perfectly conducting wedge does not depend on the labelling, so
the float64 reference of tools/check_wedge.py decides. Fixture: the metal right-angle corner of check_wedge.py
(exterior angle 270 deg), with the source at phi' = 135 deg, where it lights both faces (control: 220 deg, one face).
Receivers on a 10 m ring around the edge. For each receiver, the edge diffraction is solved with
PathSolver.evaluate_chains (sionna-rt 2.2.1+weber.3) once per labelling, and compared with the reference diffracted
field; the launched paths (regular solver) are counted and compared too.
Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_wedge_faces.py <out_dir>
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
sys.path.insert(0, str(CODE / "tools"))
import check_wedge as cw  # noqa: E402


def reference_diffraction(phi, phi_p):
    """Soft (E along the edge) diffracted field on the ring, relative to the incident field at the edge."""
    s_p, s = cw.DTX, cw.RHO
    L = s * s_p / (s + s_p); kl = cw.K * L
    bm, bp = phi - phi_p, phi + phi_p
    n = cw.N_W
    D = (-np.exp(-1j * math.pi / 4) / (2 * n * math.sqrt(2 * math.pi * cw.K))) * (
        cw.cot_f(bm, +1, n, kl) + cw.cot_f(bm, -1, n, kl) - (cw.cot_f(bp, +1, n, kl) + cw.cot_f(bp, -1, n, kl)))
    return D * math.sqrt(s_p / (s * (s + s_p))) * np.exp(-1j * cw.K * s)


def build(work: Path, phi_p: float, phi, material: str = "metal"):
    import sionna.rt as rt
    work.mkdir(parents=True, exist_ok=True)
    h = cw.SIDE / 2
    V = [(x, y, z) for z in (-h, h) for x, y in ((0, 0), (-cw.SIDE, 0), (-cw.SIDE, -cw.SIDE), (0, -cw.SIDE))]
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
    scene.frequency = cw.F
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")

    def xy(a):
        return (math.sin(a), -math.cos(a))
    tx = xy(phi_p)
    scene.add(rt.Transmitter(name="tx", position=[cw.DTX * tx[0], cw.DTX * tx[1], 0.0]))
    for i, a in enumerate(phi):
        p = xy(a)
        scene.add(rt.Receiver(name=f"rx{i}", position=[cw.RHO * p[0], cw.RHO * p[1], 0.0]))
    return scene


def edge_faces(scene):
    """(prim, local edge) of the two triangles holding the vertical edge on the z axis."""
    from rtlib.track import local_edges
    obj = next(iter(scene.objects.values()))
    live = int(obj.object_id)
    out = []
    for prim in range(12):
        l, d = local_edges([live], [prim], [[0.0, 0.0, 0.0]])
        if d[0] < 1e-6:
            out.append((prim, int(l[0])))
    return live, out


def field(paths, n_rx):
    a_re, a_im = paths.a
    a = (np.array(a_re) + 1j * np.array(a_im))[:, 0, 0, 0, :]
    tau = np.array(paths.tau)[:, 0, :]
    valid = np.array(paths.valid)[:, 0, :]
    lam = cw.C0 / cw.F
    f = np.where(valid, a * np.exp(-2j * np.pi * cw.F * tau), 0).sum(1)
    return f / (lam / (4 * np.pi * cw.DTX) * np.exp(-2j * np.pi * cw.DTX / lam))


def run_case(out: Path, phi_p_deg: float, material: str = "metal") -> dict:
    import sionna.rt as rt
    from rtlib.rawpaths import DIFFRACTION, RawPaths
    phi_deg = np.arange(1.0, 270.0, 1.0)
    phi = np.radians(phi_deg); phi_p = math.radians(phi_p_deg)
    scene = build(out / f"work_{material}_{int(phi_p_deg)}", phi_p, phi, material)
    live, faces = edge_faces(scene)
    n = len(phi)
    solver = rt.PathSolver()
    res = {"phi_p_deg": phi_p_deg, "material": material, "faces": faces}
    fields = []
    ref = reference_diffraction(phi, phi_p)
    db = lambda x: 20 * np.log10(np.maximum(np.abs(x), 1e-12))
    for prim, le in faces:
        paths = solver.evaluate_chains(scene, np.zeros(n, np.uint32), np.arange(n, dtype=np.uint32),
                                       np.full((n, 1), DIFFRACTION, np.uint32), np.full((n, 1), live, np.uint32),
                                       np.full((n, 1), prim, np.uint32), np.full(n, le), diffraction=True,
                                       diffraction_lit_region=True)
        g = field(paths, n); fields.append(g)
        ok = np.abs(g) > 0
        res[f"prim{prim}"] = {"valid_receivers": int(ok.sum()),
                              "nmse_db": float(10 * np.log10(np.sum(np.abs(g[ok] - ref[ok]) ** 2) / np.sum(np.abs(ref[ok]) ** 2))),
                              "abs_diff_db_p50": float(np.median(np.abs(db(g[ok]) - db(ref[ok])))),
                              "abs_diff_db_max": float(np.abs(db(g[ok]) - db(ref[ok])).max()),
                              "db": db(g).tolist()}
    if len(fields) == 2:
        a_, b_ = fields
        res["labelling_nmse_db"] = float(10 * np.log10(np.sum(np.abs(a_ - b_) ** 2) / np.sum(np.abs(a_) ** 2)))
        res["labelling_ratio_db_max"] = float(np.abs(db(a_) - db(b_)).max())
    # the regular solver: how many diffraction paths per receiver, and their summed field
    p = solver(scene=scene, max_depth=1, samples_per_src=int(1e8), max_num_paths_per_src=1_000_000, los=False,
               specular_reflection=False, diffuse_reflection=False, refraction=False, diffraction=True,
               edge_diffraction=False, diffraction_lit_region=True, synthetic_array=True, seed=1)
    raw = RawPaths.from_sionna(p)
    nd = (raw.valid & (raw.types == DIFFRACTION).any(-1)).sum(1)
    g = field(p, n); ok = np.abs(g) > 0
    res["launch"] = {"diffraction_paths_per_rx": {str(k): int((nd == k).sum()) for k in np.unique(nd)},
                     "nmse_db": float(10 * np.log10(np.sum(np.abs(g[ok] - ref[ok]) ** 2) / np.sum(np.abs(ref[ok]) ** 2))),
                     "db": db(g).tolist()}
    res["reference_db"] = db(ref).tolist(); res["phi_deg"] = phi_deg.tolist()
    return res


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    import sionna.rt as rt
    res = {"sionna_rt": rt.__version__, "cases": [run_case(out, a, m) for m in ("metal", "concrete", "brick", "glass")
                                                  for a in (135.0, 220.0)]}
    (out / "wedge_faces.json").write_text(json.dumps(res, indent=0))
    for c in res["cases"]:
        print(c["material"], c["phi_p_deg"], c.get("labelling_nmse_db"), c.get("labelling_ratio_db_max"), {k: {kk: vv for kk, vv in v.items() if kk != "db"} for k, v in c.items()
                                if isinstance(v, dict)}, flush=True)


if __name__ == "__main__":
    main()
