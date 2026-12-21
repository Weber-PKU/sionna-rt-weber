"""Validation of the third (transmission) pass on the shelter fixture (tools/make_fixture_shelter.py).

Traces, all from the fixture's base station to its 11 probes, with V/H ports at both ends (rtlib.solver):
  P1_plain   first pass on v04 without the shelter (refraction off)
  P1_shelter first pass on v04 with the shelter (refraction off)
  P3         third pass on v04 with the shelter: refraction on, kept = paths whose every refraction is on the shelter
  P3_deep    the same with a deeper trace, P3_rays with other rays (convergence)
Checks:
  1. Physics. The direct path through the panel on its straight line (back panel or roof) equals the free-space line
     of sight of P1_plain times the slab transmission of 10 mm glass at its incidence angle (ITU-R P.2040, numpy).
     The port-summed power ratio (Frobenius) does not depend on the polarisation basis; per port, V is TM and H is
     TE where the plane of incidence is vertical (roof; back panel on its axis). Same delay.
  2. Disjoint passes. No path of P3 (kept) has the key of a P1_shelter path.
  3. Refraction on changes nothing else. The paths of the refraction-on trace without refraction have the
     coefficients of P1_shelter (same rays), and P1_shelter's power is found among them.
  4. Linearity. The panel channel synthesised offline from the unfiltered refraction-on trace equals Sionna's own
     CFR of the 4 x 8 panel with the same solver settings (stage 0 criterion: relative error < 2e-3).
  5. What the shelter does to the channel: panel power and correlation of P1_shelter + P3 against P1_plain.
  6. Convergence of P3 in depth and rays; cost (candidates, seconds) of the refraction-on trace.

Usage (from the site folder, GPU, sionna-rt with refraction support): python -s $RTFLOW/tools/check_pass3.py <out_dir>
       [--depth 4] [--rays 1.28e8] [--deep 6] [--rays2 2.56e8]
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
_prb = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_prb[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])


def cfg(depth, rays, refraction, seed=1):
    from rtlib.solver import TraceConfig
    return TraceConfig(max_depth=depth, samples_per_src=int(rays), max_num_paths_per_src=1_000_000, los=True,
                       specular_reflection=True, diffuse_reflection=False, refraction=refraction, diffraction=True,
                       edge_diffraction=False, diffraction_lit_region=True, seed=seed)


def trace(scene, c, bs, pos):
    from rtlib.devices import ISO_VH
    from rtlib.solver import GuardedTracer
    t0 = time.time()
    r = GuardedTracer(scene, c).trace(np.array(bs["position"]), np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH)
    r.meta["seconds_total"] = time.time() - t0
    return r


def keyset(r, i):
    k = r.path_keys()
    return {tuple(x) for x in k[i, r.valid[i]].tolist()}


def match(ref, other):
    """(share of ref's power found in other, largest relative change of matched coefficients)."""
    kr, ko = ref.path_keys(), other.path_keys()
    shares, worst = [], 0.0
    for i in range(ref.num_rx):
        vo = np.nonzero(other.valid[i])[0]
        mo = {tuple(x): j for x, j in zip(ko[i, vo].tolist(), vo)}
        pr = (np.abs(ref.a[i]) ** 2).sum((0, 1))
        tot = hit = 0.0
        for x, j in zip(kr[i].tolist(), range(ref.num_paths)):
            if not ref.valid[i, j]:
                continue
            tot += pr[j]
            jo = mo.get(tuple(x))
            if jo is not None:
                hit += pr[j]
                worst = max(worst, float(np.abs(other.a[i, :, :, jo] - ref.a[i, :, :, j]).max()
                                     / np.abs(ref.a[i, :, :, j]).max()))
        shares.append(hit / tot if tot > 0 else 1.0)
    return shares, worst


def direct_cfr(scene, c, bs, pos, ue_ort):
    """Sionna's own CFR with the real 4 x 8 panel and an iso V UE: [n, F, 32]."""
    import sionna.rt as rt
    from rtlib.devices import ISO_V, PANEL_4x8_V
    out = []
    for i in range(len(pos)):
        for nm in list(scene.transmitters) + list(scene.receivers):
            scene.remove(nm)
        scene.tx_array = PANEL_4x8_V.to_sionna(); scene.rx_array = ISO_V.to_sionna()
        scene.add(rt.Transmitter(name="bs", position=list(map(float, bs["position"])),
                                 orientation=list(map(float, bs["orientation"]))))
        scene.add(rt.Receiver(name="u", position=list(map(float, pos[i])), orientation=list(map(float, ue_ort[i]))))
        p = rt.PathSolver()(scene=scene, **c.solver_kwargs())
        h = p.cfr(frequencies=FREQS.astype(np.float32), sampling_frequency=1.0, num_time_steps=1,
                  normalize_delays=False, out_type="numpy")
        out.append(np.transpose(np.asarray(h)[:, 0, 0], (0, 2, 3, 1))[:, 0])     # [1, F, 32]
    for nm in list(scene.transmitters) + list(scene.receivers):
        scene.remove(nm)
    return np.concatenate(out)


def main():
    import importlib.metadata as md
    from rtlib.devices import ISO_V, PANEL_4x8_V
    from rtlib.materials import slab_coefficients_np
    from rtlib.rawpaths import REFRACTION
    from rtlib.scene import load_campus
    from rtlib.synth import synthesize
    from rtlib.transmission import object_ids, transmitted_mask
    ap = argparse.ArgumentParser()
    ap.add_argument("out"); ap.add_argument("--depth", type=int, default=4); ap.add_argument("--rays", type=float, default=1.28e8)
    ap.add_argument("--deep", type=int, default=6); ap.add_argument("--rays2", type=float, default=2.56e8)
    ap.add_argument("--skip-linearity", action="store_true")
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    fx = json.loads((ROOT / "channels/campus_pku/probes_shelter_v1.json").read_text())
    bs = fx["base_stations"][0]; probes = fx["probes"]
    pos = np.array([p["position"] for p in probes])
    ue_ort = np.array([np.random.default_rng(1000 + p["id"]).uniform(-np.pi / 2, np.pi / 2, 3) for p in probes])
    res = {"sionna_rt": md.version("sionna-rt"), "args": vars(args), "fixture": fx["fixture"],
           "probe_points": [p["point"] for p in probes]}
    plain, _ = load_campus("v04", "simple", True)
    shel, obj_entry = load_campus("v04", "simple", True, rt_dir="rt_shelter")
    from rtlib.materials import load_library
    allowed = object_ids(shel, obj_entry, ["glass_shelter"], load_library(1))
    res["allowed_object_ids"] = sorted(allowed)
    T = {}
    T["P1_plain"] = trace(plain, cfg(args.depth, args.rays, False), bs, pos)
    T["P1_shelter"] = trace(shel, cfg(args.depth, args.rays, False), bs, pos)
    T["R_on"] = trace(shel, cfg(args.depth, args.rays, True), bs, pos)
    keep, st = transmitted_mask(T["R_on"], allowed)
    P3 = T["R_on"].masked(keep)
    res["transmission_stats"] = st
    T["R_deep"] = trace(shel, cfg(args.deep, args.rays, True), bs, pos)
    P3d = T["R_deep"].masked(transmitted_mask(T["R_deep"], allowed)[0])
    T["R_rays"] = trace(shel, cfg(args.depth, args.rays2, True, seed=2), bs, pos)
    P3r = T["R_rays"].masked(transmitted_mask(T["R_rays"], allowed)[0])
    res["cost"] = {k: {"seconds": r.meta["seconds_total"], "paths_median": float(np.median(r.valid.sum(1))),
                       "stored_max": int(max(b["stored"] for b in r.meta["batches"])) if r.meta.get("batches") else None,
                       "batches": len(r.meta.get("batches", []))} for k, r in T.items()}

    # 1. physics of the direct path through the back panel
    fxu = np.array(fx["fixture"]["u_bs_to_probe"])
    rows = []
    shelter_id = next(iter(allowed))
    for i, p in enumerate(probes):
        if p["point"] == "control_beside":
            continue
        one = (P3.types[i] != 0).sum(-1) == 1
        direct = P3.valid[i] & one & (P3.types[i, :, 0] == REFRACTION) & (P3.objects[i, :, 0] == shelter_id)
        los = T["P1_plain"].valid[i] & ((T["P1_plain"].types[i] != 0).sum(-1) == 0)
        if direct.sum() != 1 or los.sum() != 1:
            rows.append({"probe": p["id"], "point": p["point"], "direct_paths": int(direct.sum()), "los_paths": int(los.sum())})
            continue
        j3, j1 = int(np.nonzero(direct)[0][0]), int(np.nonzero(los)[0][0])
        d = pos[i] - np.array(bs["position"]); d /= np.linalg.norm(d)
        # the panel the straight line crosses (back, left, right or roof): incidence relative to its normal
        panel, cos_th = None, None
        for name, q in zip(("back", "left", "right", "roof"), fx["fixture"]["quads"]):
            q = np.array(q); nrm = np.cross(q[1] - q[0], q[3] - q[0]); nrm /= np.linalg.norm(nrm)
            den = float(np.dot(nrm, d))
            if abs(den) < 1e-9:
                continue
            s = float(np.dot(nrm, q[0] - np.array(bs["position"]))) / den
            x = np.array(bs["position"]) + s * d
            e1, e2 = q[1] - q[0], q[3] - q[0]
            u1, u2 = np.dot(x - q[0], e1) / np.dot(e1, e1), np.dot(x - q[0], e2) / np.dot(e2, e2)
            if 0 < s < np.linalg.norm(pos[i] - np.array(bs["position"])) and 0 <= u1 <= 1 and 0 <= u2 <= 1:
                panel, cos_th = name, abs(den)
        th = math.acos(min(1.0, cos_th))
        _, _, t_te, t_tm = slab_coefficients_np(6.31, 0.0036 * 3.5 ** 1.3394, 0.010, F, np.array([th]))
        ratio = P3.a[i, :, :, j3] / T["P1_plain"].a[i, :, :, j1]                 # [rx port, tx port]
        a3, a1 = P3.a[i, :, :, j3], T["P1_plain"].a[i, :, :, j1]
        fro = float(np.sum(np.abs(a3) ** 2) / np.sum(np.abs(a1) ** 2))
        rows.append({"probe": p["id"], "point": p["point"], "panel": panel, "incidence_deg": math.degrees(th),
                     "VV_db": float(20 * np.log10(abs(ratio[0, 0]))), "TM_db": float(20 * np.log10(abs(t_tm[0]))),
                     "VV_phase_err_deg": float(np.degrees(np.angle(ratio[0, 0] / t_tm[0]))),
                     "HH_db": float(20 * np.log10(abs(ratio[1, 1]))), "TE_db": float(20 * np.log10(abs(t_te[0]))),
                     "HH_phase_err_deg": float(np.degrees(np.angle(ratio[1, 1] / t_te[0]))),
                     "frobenius_ratio_db": float(10 * np.log10(fro)),
                     "expected_frobenius_db": float(10 * np.log10((abs(t_te[0]) ** 2 + abs(t_tm[0]) ** 2) / 2)),
                     "delay_diff_ps": float((P3.tau[i, j3] - T["P1_plain"].tau[i, j1]) * 1e12)})
    res["direct_path"] = rows

    # 2. disjoint passes
    res["common_keys_P1_P3"] = int(sum(len(keyset(T["P1_shelter"], i) & keyset(P3, i)) for i in range(len(probes))))
    # 3. refraction on changes nothing else
    nr = T["R_on"].masked(~T["R_on"].has_type(REFRACTION))
    sh, worst = match(T["P1_shelter"], nr)
    res["nonrefracted_vs_P1"] = {"P1_power_found_min": float(min(sh)), "P1_power_found_median": float(np.median(sh)),
                                 "max_rel_coeff_change": worst}
    # 5. channel through the panel
    o = np.array(bs["orientation"])
    syn = lambda r: synthesize(r, PANEL_4x8_V, o, ISO_V, FREQS, [0.0], ue_orientations=ue_ort).cpu().numpy()[:, 0]
    H0, H1, H3 = syn(T["P1_plain"]), syn(T["P1_shelter"]), syn(P3) if P3.num_paths else 0
    Hs = H1 + H3
    pw = lambda H: np.sum(np.abs(H) ** 2, axis=(1, 2))
    corr = lambda A, B: np.abs(np.sum(np.conj(A) * B, axis=(1, 2))) / np.sqrt(pw(A) * pw(B))
    res["panel"] = [{"probe": p["id"], "point": p["point"],
                     "dP_shelter_vs_plain_db": float(10 * np.log10(pw(Hs)[i] / pw(H0)[i])),
                     "dP_without_pass3_db": float(10 * np.log10(pw(H1)[i] / pw(H0)[i])),
                     "corr_shelter_vs_plain": float(corr(Hs, H0)[i]),
                     "pass3_power_share": float(pw(H3)[i] / pw(Hs)[i]) if P3.num_paths else 0.0}
                    for i, p in enumerate(probes)]
    # 6. convergence of the kept transmission paths
    Hd = syn(P3d) if P3d.num_paths else 0 * H1
    Hr = syn(P3r) if P3r.num_paths else 0 * H1
    res["convergence"] = {"deep_vs_base_dP3_db": (10 * np.log10(np.maximum(pw(Hd), 1e-30) / np.maximum(pw(H3), 1e-30))).tolist(),
                          "rays_vs_base_dP3_db": (10 * np.log10(np.maximum(pw(Hr), 1e-30) / np.maximum(pw(H3), 1e-30))).tolist(),
                          "deep_total_corr": corr(H1 + Hd, Hs).tolist(), "rays_total_corr": corr(H1 + Hr, Hs).tolist(),
                          "paths_kept": [int(P3.valid.sum()), int(P3d.valid.sum()), int(P3r.valid.sum())]}
    # 4. linearity: offline synthesis of the unfiltered refraction-on trace against Sionna's own panel CFR
    if not args.skip_linearity:
        sel = [i for i, p in enumerate(probes) if p["point"] != "inside_shelter"][:4]
        c3 = cfg(args.depth, args.rays, True)
        Href = direct_cfr(shel, c3, bs, pos[sel], ue_ort[sel])
        from rtlib.devices import ISO_VH
        from rtlib.solver import GuardConfig, GuardedTracer
        r1 = GuardedTracer(shel, c3, GuardConfig(batch=1)).trace(np.array(bs["position"]), np.zeros(3), pos[sel],
                                                                tx_ports=ISO_VH, rx_ports=ISO_VH)   # as in stage 0
        Hon = synthesize(r1, PANEL_4x8_V, o, ISO_V, FREQS, [0.0], ue_orientations=ue_ort[sel]).cpu().numpy()[:, 0]
        err = np.linalg.norm((Hon - Href).reshape(len(sel), -1), axis=1) / np.linalg.norm(Href.reshape(len(sel), -1), axis=1)
        res["linearity_rel_err"] = err.tolist()
    (out / "pass3.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: v for k, v in res.items() if k not in ("fixture",)}, indent=1, default=float))


if __name__ == "__main__":
    main()
