"""T1 check (WORLD_PLAN.md): Sionna's Doppler of paths that touch a moving object, against the delay change.

A metal plate (4 m x 1.5 m, 5 cm thick) moves in an otherwise empty scene. For each case the paths are traced with
the plate (and the UE) at their positions at t - dt, t and t + dt; the central difference of each path's delay gives
f = -f_c (tau(t + dt) - tau(t - dt)) / (2 dt), compared with Sionna's Doppler at t for the same path (matched by its
interaction types, objects and triangles). Cases:
  plate_reflection     standing UE, plate moving towards it (specular reflection)
  plate_and_ue         the same with the UE walking
  edge_diffraction     UE in the shadow of the plate's vertical edge (diffraction on the moving edge)
  diffuse              plate with scattering coefficient 0.5: diffuse paths have no stable hit points under motion,
                       so their Doppler is compared with (k_out - k_in) . v / lambda at the stored hit point
Usage (from the site folder, CUDA): python -s $RTFLOW/tools/check_t1_doppler.py [out.json]
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
FC = 3.5e9
C = 299792458.0
LAM = C / FC


def box_ply(path: Path, sx: float, sy: float, sz: float):
    """A closed box centred at the origin, written as an ASCII PLY with shared vertices (welded edges)."""
    v = np.array([[x, y, z] for x in (-sx / 2, sx / 2) for y in (-sy / 2, sy / 2) for z in (-sz / 2, sz / 2)])
    f = [(0, 2, 3), (0, 3, 1), (4, 5, 7), (4, 7, 6), (0, 1, 5), (0, 5, 4), (2, 6, 7), (2, 7, 3), (0, 4, 6), (0, 6, 2),
         (1, 3, 7), (1, 7, 5)]
    lines = ["ply", "format ascii 1.0", f"element vertex {len(v)}", "property float x", "property float y",
             "property float z", f"element face {len(f)}", "property list uchar int vertex_indices", "end_header"]
    lines += [f"{a:.6f} {b:.6f} {c:.6f}" for a, b, c in v] + [f"3 {a} {b} {c}" for a, b, c in f]
    path.write_text("\n".join(lines) + "\n")


def trace(scene, tx, rx, rx_vel, cfg):
    import sionna.rt as rt
    from rtlib.rawpaths import RawPaths
    for n in list(scene.transmitters):
        scene.remove(n)
    for n in list(scene.receivers):
        scene.remove(n)
    scene.tx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.rx_array = rt.PlanarArray(num_rows=1, num_cols=1, pattern="iso", polarization="V")
    scene.add(rt.Transmitter("tx", position=[float(x) for x in tx]))
    scene.add(rt.Receiver("rx", position=[float(x) for x in rx], velocity=[float(x) for x in rx_vel]))
    p = rt.PathSolver()(scene, synthetic_array=True, **cfg)
    return RawPaths.from_sionna(p, {"frequency_hz": FC})


def keyset(r, plate_id):
    """{key: [(tau, doppler, path index, interaction points)]} of the valid paths that touch the plate. The key
    (types, objects, triangles) can be shared by paths on different edges of one triangle; such paths are told apart
    by their interaction points (match_points)."""
    out = {}
    for j in np.nonzero(r.valid[0])[0]:
        ob = r.objects[0, j]
        if plate_id not in ob:
            continue
        key = (tuple(r.types[0, j]), tuple(ob), tuple(r.prims[0, j]))
        d = int((r.types[0, j] != 0).sum())
        out.setdefault(key, []).append((float(r.tau[0, j]), float(r.doppler[0, j]), j, r.vertices[0, j, :d].astype(float)))
    return out


def match_points(cands, pts, tol=0.5):
    """The candidate whose interaction points are nearest to pts (None if none within tol metres)."""
    best = min(cands, key=lambda c: float(np.abs(c[3] - pts).max()), default=None)
    return best if best is not None and float(np.abs(best[3] - pts).max()) < tol else None


def run_case(name, plate_pos, plate_vel, tx, rx, rx_vel, cfg, scattering=0.0, dt=0.01, size=(0.05, 4.0, 1.5)):
    import mitsuba as mi
    import sionna.rt as rt
    tmp = Path(tempfile.mkdtemp())
    box_ply(tmp / "plate.ply", *size)                                # thin along x: faces point along +-x
    scene = rt.load_scene()
    scene.frequency = FC
    mat = rt.ITURadioMaterial(f"plate-metal-{name}", "metal", thickness=0.05, scattering_coefficient=scattering)
    plate = rt.SceneObject(fname=str(tmp / "plate.ply"), name="plate", radio_material=mat)
    scene.edit(add=[plate])
    plate = scene.objects["plate"]
    pid = int(plate.object_id)
    plate_pos, plate_vel = np.asarray(plate_pos, float), np.asarray(plate_vel, float)
    rx, rx_vel = np.asarray(rx, float), np.asarray(rx_vel, float)
    res = {}
    for k, s in (("m", -1), ("0", 0), ("p", 1)):
        plate.position = mi.Point3f(*[float(x) for x in plate_pos + s * dt * plate_vel])
        plate.velocity = mi.Vector3f(*[float(x) for x in plate_vel])
        res[k] = trace(scene, tx, rx + s * dt * rx_vel, rx_vel, cfg)
    km, k0, kp = (keyset(res[k], pid) for k in ("m", "0", "p"))
    rows = []
    r0 = res["0"]
    for key, entries in k0.items():
        for tau, fd, j, pts0 in entries:
            row = {"types": [int(x) for x in key[0] if x], "doppler_sionna_hz": fd}
            cm, cp = match_points(km.get(key, []), pts0), match_points(kp.get(key, []), pts0)
            if cm is not None and cp is not None and 2 not in key[0]:     # diffuse hits are resampled under motion
                row["doppler_fd_hz"] = -FC * (cp[0] - cm[0]) / (2 * dt)
            if scattering > 0 and 2 in key[0]:                            # analytic check at the diffuse hit point
                d = int((r0.types[0, j] != 0).sum())
                pts = [np.asarray(tx, float)] + [r0.vertices[0, j, i].astype(float) for i in range(d)] + [rx]
                f = 0.0
                for i in range(d):
                    if r0.types[0, j, i] == 2 and r0.objects[0, j, i] == pid:
                        kin = pts[i + 1] - pts[i]; kin /= np.linalg.norm(kin)
                        kout = pts[i + 2] - pts[i + 1]; kout /= np.linalg.norm(kout)
                        f += float((kout - kin) @ plate_vel) / LAM
                f += float(rx_vel @ ((pts[-2] - pts[-1]) / np.linalg.norm(pts[-2] - pts[-1]))) / LAM
                row["doppler_analytic_hz"] = f
            rows.append(row)
    return rows


def summarise(rows, ref):
    e = [abs(r["doppler_sionna_hz"] - r[ref]) for r in rows if ref in r]
    return {"paths": len(rows), "compared": len(e), "max_abs_err_hz": float(max(e)) if e else None,
            "median_abs_err_hz": float(np.median(e)) if e else None,
            "max_abs_doppler_hz": float(max(abs(r["doppler_sionna_hz"]) for r in rows)) if rows else None}


def main():
    spec = dict(max_depth=2, samples_per_src=4_000_000, max_num_paths_per_src=1_000_000, los=True,
                specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True,
                edge_diffraction=True, diffraction_lit_region=True, seed=3)
    tx = [0.0, 0.0, 10.0]
    out = {}
    # plate (4 m wide, 1.5 m tall, centre 4.3 m high) at x = 20 facing the station and the UE, moving towards them
    # along -x at 5.6 m/s (20 km/h); the specular point lies near (20, 0.7, 4.3)
    out["plate_reflection"] = run_case("refl", [20.0, 0.0, 4.3], [-5.6, 0.0, 0.0], tx, [10.0, 1.0, 1.5],
                                       [0.0, 0.0, 0.0], spec)
    out["plate_and_ue"] = run_case("both", [20.0, 0.0, 4.3], [-5.6, 0.0, 0.0], tx, [10.0, 1.0, 1.5],
                                   [0.0, 1.34, 0.0], spec)
    # a 6 m tall plate blocks the line of sight; the UE behind it sees the station only around the vertical edge at
    # y = +2 m, which moves with the plate along +y and along -x
    out["edge_diffraction"] = run_case("edge", [20.0, 0.0, 3.0], [-3.0, 4.0, 0.0], tx, [26.0, 2.2, 1.5],
                                       [0.0, 0.0, 0.0], spec, size=(0.05, 4.0, 6.0))
    out["diffuse"] = run_case("diff", [20.0, 0.0, 4.3], [-5.6, 0.0, 0.0], tx, [10.0, 1.0, 1.5], [0.0, 0.0, 0.0],
                              {**spec, "diffuse_reflection": True, "diffraction": False, "edge_diffraction": False,
                               "max_depth": 1, "samples_per_src": 2_000_000}, scattering=0.5)
    summary = {k: summarise(v, "doppler_analytic_hz" if k == "diffuse" else "doppler_fd_hz") for k, v in out.items()}
    print(json.dumps(summary, indent=1))
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(json.dumps({"summary": summary, "paths": out}, indent=1))


if __name__ == "__main__":
    main()
