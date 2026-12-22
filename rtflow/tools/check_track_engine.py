"""Engine check of PathSolver.evaluate_chains (sionna-rt 2.2.1+weber.3) on Sionna's example scenes.

For each case: launch with the regular solver, take every launched path's chain (types, objects, primitives, and the
local edge of a diffraction from the exported wedge), solve the chains with evaluate_chains on the same scene and
compare (V0); then move the receivers and the transmitter's view by small steps, solve the old chains again and
compare with a fresh launch there (every path the launch finds whose chain is in the pool must be solved identically;
the solved set may hold more paths: chains the launch missed). Also checks that the default solver is unchanged by the
build (same launch twice with the same seed).
Usage: python -s $RTFLOW/tools/check_track_engine.py [--variant llvm_ad_mono_polarized] [--out file.json]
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


def chains_from_paths(paths, raw):
    """Chains of every launched path, keyed by (rx, slot)."""
    from rtlib.rawpaths import DIFFRACTION
    from rtlib.track import local_edges
    rows = paths.buffer_rows()
    rx, slot = rows["rx"], rows["path"]
    types = raw.types[rx, slot]; objs = raw.objects[rx, slot].astype(np.int64); prims = raw.prims[rx, slot]
    le = -np.ones(len(rx), np.int64)
    wv = (rows["wedge_v0"], rows["wedge_v1"]) if "wedge_v0" in rows else (None, None)
    if "wedge_prim0" in rows:
        dif = (types == DIFFRACTION).any(1)
        if dif.any():
            k = np.nonzero(dif)[0]
            dd = (types[k] == DIFFRACTION).argmax(1)
            mid = 0.5 * (rows["wedge_v0"][k] + rows["wedge_v1"][k])
            l, dist = local_edges(objs[k, dd], rows["wedge_prim0"][k], mid)
            assert (rows["wedge_prim0"][k] == prims[k, dd]).all(), "diffraction primitive is not the wedge 0-face"
            assert dist.max() < 1e-3, f"wedge edge not found on its 0-face ({dist.max()})"
            le[k] = l
    return rx, slot, types, objs, prims, le, wv


def compare(raw_l, rx_l, slot_l, ev, wv, sel=None):
    """Launched paths (rx_l, slot_l) against the solutions with the same solved key (rtlib.track.solved_keys: receiver,
    types, objects, hit triangles, undirected diffraction edge); a launched duplicate is compared with the single
    solution kept. wv: the launched paths' wedge endpoints (v0, v1), sel: which of them rx_l/slot_l are."""
    from rtlib.track import solved_keys
    if wv[0] is not None and sel is not None:
        wv = (wv[0][sel], wv[1][sel])
    a_l = raw_l.a[rx_l, :, :, slot_l]; pw = (np.abs(a_l) ** 2).sum((1, 2))
    pos = {k.tobytes(): j for j, k in enumerate(ev["out_key"])}
    kl = solved_keys(rx_l, raw_l.types[rx_l, slot_l], raw_l.objects[rx_l, slot_l], raw_l.prims[rx_l, slot_l], *wv)
    hit = np.array([k in pos for k in kl], bool)
    j = np.array([pos[k] for k, h in zip(kl, hit) if h], np.int64)
    da = (np.abs(ev["a"][j] - a_l[hit]) ** 2).sum((1, 2)) / np.maximum(pw[hit], 1e-300)
    tot = (np.abs(ev["a"]) ** 2).sum(); j_u = np.unique(j)
    return {"launched": int(len(hit)), "recalled": int(hit.sum()),
            "missed_power_share": float(pw[~hit].sum() / max(pw.sum(), 1e-300)),
            "a_rel_err_max": float(da.max()) if hit.any() else None,
            "a_rel_err_pw": float((da * pw[hit]).sum() / max(pw[hit].sum(), 1e-300)) if hit.any() else None,
            "tau_err_max_s": float(np.abs(ev["tau"][j] - raw_l.tau[rx_l, slot_l][hit]).max()) if hit.any() else None,
            "fd_err_max_hz": float(np.abs(ev["fd"][j] - raw_l.doppler[rx_l, slot_l][hit]).max()) if hit.any() else None,
            "solved": int(len(ev["chain"])),
            "extra_power_share": float((tot - (np.abs(ev["a"][j_u]) ** 2).sum()) / max(tot, 1e-300))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default=None); ap.add_argument("--out", default=None)
    ap.add_argument("--samples", type=int, default=2_000_000)
    a = ap.parse_args()
    import mitsuba as mi
    if a.variant:
        mi.set_variant(a.variant)
    import sionna.rt as rt
    from rtlib.devices import ISO_VH
    from rtlib.rawpaths import RawPaths
    from rtlib.track import set_devices
    res = {"sionna_rt": rt.__version__, "variant": mi.variant(), "cases": {}}
    cases = {
        "street_canyon": (rt.scene.simple_street_canyon, [-30.0, 0.0, 20.0],
                          [[35.0, 5.0, 1.5], [10.0, -8.0, 1.5], [-5.0, 12.0, 1.5], [25.0, -2.0, 1.5]]),
        "wedge": (rt.scene.simple_wedge, [-10.0, 5.0, 0.5], [[5.0, -5.0, 0.5], [8.0, 2.0, 0.5], [-3.0, -9.0, 0.5]]),
        "box": (rt.scene.box, [-2.0, 0.5, 1.0], [[2.0, -1.0, 1.0], [1.0, 2.0, 2.5]]),
    }
    for name, (sfile, tx, rxs) in cases.items():
        scene = rt.load_scene(sfile, merge_shapes=True)
        scene.frequency = 3.5e9
        vel = np.zeros((len(rxs), 3)); vel[:, 0] = 1.3
        set_devices(scene, "tx", tx, np.zeros(3), np.array(rxs), vel, ISO_VH)
        solver = rt.PathSolver()
        kw = dict(max_depth=4, samples_per_src=a.samples, max_num_paths_per_src=2_000_000, synthetic_array=True,
                  los=True, specular_reflection=True, diffuse_reflection=False, refraction=True, diffraction=True,
                  edge_diffraction=False, diffraction_lit_region=True, seed=3)
        p1 = solver(scene=scene, **kw); r1 = RawPaths.from_sionna(p1)
        p1b = solver(scene=scene, **kw); r1b = RawPaths.from_sionna(p1b)
        same = {"valid_paths": [int(r1.valid.sum()), int(r1b.valid.sum())],
                "power": [float((np.abs(r1.a) ** 2).sum()), float((np.abs(r1b.a) ** 2).sum())]}
        rx, slot, types, objs, prims, le, wv = chains_from_paths(p1, r1)
        n = len(rx)
        pool = {"types": types, "objects": objs, "prims": prims, "le": le}
        from rtlib.track import evaluate
        ev = evaluate(solver, scene, pool, np.arange(n), rx)
        ev_ns = evaluate(solver, scene, pool, np.arange(n), rx, strict_objects=False)
        case = {"v0_not_strict": compare(r1, rx, slot, ev_ns, wv), "repeat_launch": same, "pool": n, "v0": compare(r1, rx, slot, ev, wv),
                "types_in_pool": {str(int(t)): int((types == t).any(1).sum()) for t in (1, 4, 8)}, "moves": {}}
        for step in (0.01, 0.1, 0.5, 2.0):
            moved = np.array(rxs) + np.array([step, 0.4 * step, 0.0])
            set_devices(scene, "tx", tx, np.zeros(3), moved, vel, ISO_VH)
            p2 = solver(scene=scene, **kw); r2 = RawPaths.from_sionna(p2)
            rx2, slot2, t2, o2, pr2, le2, wv2 = chains_from_paths(p2, r2)
            key = lambda r, t, o, p, l: [bytes(np.concatenate([[r], t.astype(np.int64), o, p.astype(np.int64), [l]]).tobytes())
                                         for r, t, o, p, l in zip(r, t, o, p, l)]
            pool_keys = {k: i for i, k in enumerate(key(rx, types, objs, prims, le))}
            k2 = key(rx2, t2, o2, pr2, le2)
            inpool = np.array([k in pool_keys for k in k2])
            ev2 = evaluate(solver, scene, pool, np.arange(n), rx)
            c = compare(r2, rx2[inpool], slot2[inpool], ev2, wv2, inpool)
            pw2 = (np.abs(r2.a[rx2, :, :, slot2]) ** 2).sum((1, 2))
            c["launch_power_share_not_in_pool"] = float(pw2[~inpool].sum() / max(pw2.sum(), 1e-300))
            case["moves"][str(step)] = c
        res["cases"][name] = case
        print(name, json.dumps(case), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
