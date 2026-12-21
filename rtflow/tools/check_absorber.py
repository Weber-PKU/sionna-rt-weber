"""Canonical check of absorbing inner shells (sionna-rt >= 2.2: AbsorberRadioMaterial) for hollow buildings.

A hollow building (single-sheet brick walls of 0.24 m and a roof, welded so that corners and eaves are wedges) stands on
a concrete ground. An absorbing box is inset by DELTA inside it. A source outside lights the building; receivers on a
ring around it and in a line behind it record the paths (rtlib.solver.GuardedTracer, as in production). Four traces
with the same rays:
  R1  no absorber, refraction off     (the production first pass)
  R2  absorber,    refraction off     must equal R1: same path keys and coefficients, no interaction on the absorber
  R3  no absorber, refraction on      positive control: rays cross the hollow shell
  R4  absorber,    refraction on      no refracted path may reach a receiver; the other paths must be those of R1
On sionna-rt versions without AbsorberRadioMaterial only R1 and R3 run.

Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_absorber.py <out_dir> [--delta 0.05] [--samples 1e7]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results

F = 3.5e9
BX, BY, BZ = 20.0, 20.0, 10.0
TX = (-40.0, 7.0, 8.0)


def box(lo, hi, floor: bool):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    V = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0), (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    quads = [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7)] + ([(0, 3, 2, 1)] if floor else [])
    Fc = []
    P = np.array(V); cen = P.mean(0)
    for a, b, c, d in quads:
        for t in ((a, b, c), (a, c, d)):
            nrm = np.cross(P[t[1]] - P[t[0]], P[t[2]] - P[t[0]])
            Fc.append(t if np.dot(nrm, P[list(t)].mean(0) - cen) > 0 else (t[0], t[2], t[1]))
    return V, Fc


def ply(path: Path, V, Fc):
    hdr = (f"ply\nformat ascii 1.0\nelement vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
           f"element face {len(Fc)}\nproperty list uchar int vertex_indices\nend_header\n")
    path.write_text(hdr + "".join(f"{x} {y} {z}\n" for x, y, z in V) + "".join(f"3 {a} {b} {c}\n" for a, b, c in Fc))


def write_scene(work: Path, delta: float, absorber: bool):
    work.mkdir(parents=True, exist_ok=True)
    ply(work / "shell.ply", *box((0, 0, 0), (BX, BY, BZ), floor=False))
    g = 200.0
    ply(work / "ground.ply", [(-g, -g, 0), (g, -g, 0), (g, g, 0), (-g, g, 0)], [(0, 1, 2), (0, 2, 3)])
    shapes = ['<shape type="ply" id="shell"><string name="filename" value="shell.ply"/><ref id="ph" name="bsdf"/></shape>',
              '<shape type="ply" id="ground"><string name="filename" value="ground.ply"/><ref id="ph" name="bsdf"/></shape>']
    if absorber:
        ply(work / "absorber.ply", *box((delta, delta, delta), (BX - delta, BY - delta, BZ - delta), floor=True))
        shapes.append('<shape type="ply" id="absorber"><string name="filename" value="absorber.ply"/><ref id="ph" name="bsdf"/></shape>')
    (work / "scene.xml").write_text('<scene version="2.1.0"><bsdf type="itu-radio-material" id="ph"><string name="type" '
                                    'value="concrete"/><float name="thickness" value="1.0"/></bsdf>' + "".join(shapes) + "</scene>")


def load(work: Path):
    import sionna.rt as rt
    from rtlib.materials import itu_law
    f = F / 1e9
    law = lambda n: (lambda a, b, c, d: (a * f ** b, c * f ** d))(*itu_law(n, f))
    scene = rt.load_scene(str(work / "scene.xml"), merge_shapes=False)
    scene.frequency = F
    be, bs = law("brick"); ce, cs = law("concrete")
    mats = {"shell": rt.RadioMaterial(name="brick_024", thickness=0.24, relative_permittivity=be, conductivity=bs),
            "ground": rt.RadioMaterial(name="concrete_1m", thickness=1.0, relative_permittivity=ce, conductivity=cs)}
    for name, o in scene.objects.items():
        if name == "absorber":
            Ab = getattr(rt, "AbsorberRadioMaterial", None)
            if Ab is None:
                from sionna.rt.radio_materials import AbsorberRadioMaterial as Ab
            o.radio_material = Ab(name="absorber_mat")
        else:
            o.radio_material = mats[name]
    return scene


def receivers():
    a = np.radians(np.arange(0, 360, 5.0))
    ring = np.stack([10 + 35 * np.cos(a), 10 + 35 * np.sin(a), np.full_like(a, 1.5)], -1)
    behind = np.stack([np.linspace(24, 60, 13), np.full(13, 10.0), np.full(13, 1.5)], -1)
    return np.concatenate([ring, behind])


def trace(scene, refraction: bool, samples: float):
    from rtlib.devices import ISO_VH
    from rtlib.solver import GuardedTracer, TraceConfig
    cfg = TraceConfig(max_depth=3, samples_per_src=int(samples), max_num_paths_per_src=1_000_000, los=True,
                      specular_reflection=True, diffuse_reflection=False, refraction=refraction, diffraction=True,
                      edge_diffraction=False, diffraction_lit_region=True, seed=1)
    return GuardedTracer(scene, cfg).trace(np.array(TX), np.zeros(3), receivers(), tx_ports=ISO_VH, rx_ports=ISO_VH)


def compare(ref, other):
    """Share of ref's power whose path key is in other, and the largest relative coefficient change on matched paths."""
    kr, ko = ref.path_keys(), other.path_keys()
    found, worst, extra = [], 0.0, []
    for i in range(ref.num_rx):
        vr = np.nonzero(ref.valid[i])[0]; vo = np.nonzero(other.valid[i])[0]
        mo = {tuple(kk): j for kk, j in zip(ko[i, vo].tolist(), vo)}
        mr = {tuple(kk) for kk in kr[i, vr].tolist()}
        pr = (np.abs(ref.a[i]) ** 2).sum((0, 1))
        po = (np.abs(other.a[i]) ** 2).sum((0, 1))
        tot = pr[vr].sum()
        hit = 0.0
        for kk, j in zip(kr[i, vr].tolist(), vr):
            jo = mo.get(tuple(kk))
            if jo is None:
                continue
            hit += pr[j]
            worst = max(worst, float(np.abs(other.a[i, :, :, jo] - ref.a[i, :, :, j]).max() / np.abs(ref.a[i, :, :, j]).max()))
        found.append(hit / tot if tot > 0 else 1.0)
        ex = sum(po[j] for kk, j in zip(ko[i, vo].tolist(), vo) if tuple(kk) not in mr)
        extra.append(ex / po[vo].sum() if len(vo) and po[vo].sum() > 0 else 0.0)
    return {"power_share_found_min": float(np.min(found)), "power_share_found_median": float(np.median(found)),
            "extra_power_share_max": float(np.max(extra)), "max_rel_coeff_change_matched": worst}


def refr_share(raw):
    from rtlib.rawpaths import REFRACTION
    m = raw.has_type(REFRACTION) & raw.valid
    p = raw.path_power()
    tot = np.where(raw.valid, p, 0).sum(1)
    sh = (np.where(m, p, 0).sum(1) / np.maximum(tot, 1e-300))[tot > 0]
    return {"paths_with_refraction": int(m.sum()), "receivers_with_refraction": int(m.any(1).sum()),
            "receivers_without_paths": int((tot == 0).sum()),
            "refracted_power_share_max": float(sh.max()) if len(sh) else 0.0,
            "refracted_power_share_median": float(np.median(sh)) if len(sh) else 0.0}


def main():
    import importlib.metadata as md
    import sionna.rt as rt
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--delta", type=float, default=0.05); ap.add_argument("--samples", type=float, default=1e7)
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    has_abs = hasattr(rt, "AbsorberRadioMaterial")
    if not has_abs:
        try:
            from sionna.rt.radio_materials import AbsorberRadioMaterial  # noqa: F401
            has_abs = True
        except ImportError:
            pass
    res = {"sionna_rt": md.version("sionna-rt"), "delta_m": args.delta, "samples": args.samples, "absorber_available": has_abs}
    runs = {}
    write_scene(out / "work_plain", args.delta, False)
    sc = load(out / "work_plain")
    runs["R1"] = trace(sc, False, args.samples)
    runs["R3"] = trace(sc, True, args.samples)
    if has_abs:
        write_scene(out / "work_abs", args.delta, True)
        sa = load(out / "work_abs")
        abs_id = int(sa.objects["absorber"].object_id)
        runs["R2"] = trace(sa, False, args.samples)
        runs["R4"] = trace(sa, True, args.samples)
        res["absorber_object_id"] = abs_id
        for k in ("R2", "R4"):
            r = runs[k]
            res[f"{k}_interactions_on_absorber"] = int(((r.objects == abs_id) & (r.types != 0) & r.valid[..., None]).sum())
        res["R2_vs_R1"] = compare(runs["R1"], runs["R2"])
        r4_nr = runs["R4"].masked(~runs["R4"].has_type(4))
        res["R4_nonrefracted_vs_R1"] = compare(runs["R1"], r4_nr)
        res["R1_found_in_R4_nonrefracted"] = res["R4_nonrefracted_vs_R1"]["power_share_found_median"]
    for k, r in runs.items():
        res[f"{k}_paths_median"] = float(np.median(r.valid.sum(1)))
        res[f"{k}_refraction"] = refr_share(r)
        res[f"{k}_seconds"] = float(sum(b.get("seconds", 0) for b in r.meta.get("batches", [])) if isinstance(r.meta.get("batches"), list) else 0)
    r3_nr = runs["R3"].masked(~runs["R3"].has_type(4))
    res["R3_nonrefracted_vs_R1"] = compare(runs["R1"], r3_nr)
    (out / "absorber.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
