"""Check of the weber.3 canonical wedge-face labelling in the candidate generator (review_code3 Sol and Neon).

Launches each case twice with the same seed: upstream labelling (canonical_faces forced off) and the build's default
(on). Paths are compared by solved identity (rtlib.track.solved_keys: undirected diffraction edge). Canonical
labelling may only remove the second labelling of a both-lit edge; it must not lose a path (missing power ~0) and
must give the same field for the paths both find.
Usage: python -s $RTFLOW/tools/check_canonical_faces.py [--out file.json]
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


def launch(rt, scene, canonical, kw):
    import sionna.rt.path_solvers.sb_candidate_generator as g
    from sionna.rt.utils import wedges as W
    orig = W.sample_wedge_diffraction_point
    if not canonical:
        g.sample_wedge_diffraction_point = lambda *a, **k: orig(*a, **{**k, "canonical_faces": False})
    try:
        p = rt.PathSolver()(scene=scene, **kw)
    finally:
        g.sample_wedge_diffraction_point = orig
    from rtlib.rawpaths import RawPaths
    from rtlib.track import solved_keys
    raw = RawPaths.from_sionna(p); rows = p.buffer_rows()
    rx, slot = rows["rx"], rows["path"]
    keys = solved_keys(rx, raw.types[rx, slot], raw.objects[rx, slot], raw.prims[rx, slot],
                       rows.get("wedge_v0"), rows.get("wedge_v1"))
    out = {}
    for i, k in enumerate(keys):
        out.setdefault(k, []).append(raw.a[rx[i], :, :, slot[i]])
    dif = (raw.types[rx, slot] == 8).any(1)
    return out, int(dif.sum())


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=None); ap.add_argument("--samples", type=int, default=4_000_000)
    a = ap.parse_args()
    import sionna.rt as rt
    from rtlib.devices import ISO_VH
    from rtlib.track import set_devices
    rng = np.random.default_rng(0)
    cases = {"street_canyon": (rt.scene.simple_street_canyon, [-30.0, 0.0, 20.0], np.c_[rng.uniform(-40, 40, 24), rng.uniform(-30, 30, 24), np.full(24, 1.5)]),
             "street_canyon_low_tx": (rt.scene.simple_street_canyon, [-22.0, 3.0, 4.0], np.c_[rng.uniform(-40, 40, 24), rng.uniform(-30, 30, 24), np.full(24, 1.5)]),
             "wedge": (rt.scene.simple_wedge, [-10.0, 5.0, 0.5], np.c_[rng.uniform(-12, 12, 16), rng.uniform(-12, 12, 16), np.full(16, 0.5)])}
    res = {"sionna_rt": rt.__version__, "cases": {}}
    for name, (sf, tx, rxs) in cases.items():
        scene = rt.load_scene(sf, merge_shapes=True); scene.frequency = 3.5e9
        set_devices(scene, "tx", tx, np.zeros(3), rxs, np.zeros_like(rxs), ISO_VH)
        kw = dict(max_depth=3, samples_per_src=a.samples, max_num_paths_per_src=4_000_000, synthetic_array=True, los=True,
                  specular_reflection=True, diffuse_reflection=False, refraction=False, diffraction=True,
                  edge_diffraction=False, diffraction_lit_region=True, seed=7)
        off, ndo = launch(rt, scene, False, kw); on, ndn = launch(rt, scene, True, kw)
        pw = lambda d: {k: float(sum((np.abs(x) ** 2).sum() for x in v[:1])) for k, v in d.items()}
        po, pn = pw(off), pw(on)
        tot = sum(po.values())
        miss = [k for k in po if k not in pn]; new = [k for k in pn if k not in po]
        common = [k for k in po if k in pn]
        err = [float((np.abs(on[k][0] - off[k][0]) ** 2).sum() / max((np.abs(off[k][0]) ** 2).sum(), 1e-300)) for k in common]
        c = {"diff_rows_off": ndo, "diff_rows_on": ndn, "paths_off": len(po), "paths_on": len(pn),
             "copies_off": int(sum(len(v) - 1 for v in off.values())), "copies_on": int(sum(len(v) - 1 for v in on.values())),
             "missing_in_on": len(miss), "missing_power_share": float(sum(po[k] for k in miss) / max(tot, 1e-300)),
             "new_in_on": len(new), "new_power_share": float(sum(pn[k] for k in new) / max(tot, 1e-300)),
             "common_rel_err_max": max(err) if err else None}
        res["cases"][name] = c; print(name, json.dumps(c), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
