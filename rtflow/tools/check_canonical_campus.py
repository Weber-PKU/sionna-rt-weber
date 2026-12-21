"""Canonical wedge-face labelling on a campus snapshot (review_code3): launch the same snapshot twice with the run's
first-pass settings and the same seed, upstream labelling (canonical_faces off) and the build's default (on), and
compare per link: paths by physical identity (check_diff_dups.identity key: undirected edge by mesh vertex ids),
power of paths only one launch finds, field error of common paths, and the panel-channel NMSE between the launches.
Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_canonical_campus.py <run_dir> <tick> <station> <out.json>
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results


def keyed(raw, row):
    """{identity: (slot of first copy, number of copies)} of one receiver's valid paths."""
    import drjit as dr
    import mitsuba as mi
    from rtlib.rawpaths import DIFFRACTION
    from rtlib.track import local_edges, raw_points
    v = np.nonzero(raw.valid[row])[0]
    ty, ob, pr = raw.types[row, v], raw.objects[row, v].astype(np.int64), raw.prims[row, v].astype(np.int64)
    pts = raw_points(raw, row)[v]
    isd = (ty == DIFFRACTION).any(1); dd = np.argmax(ty == DIFFRACTION, 1); k = np.nonzero(isd)[0]
    edge = {}
    if len(k):
        le, _ = local_edges(ob[k, dd[k]], pr[k, dd[k]], pts[k, dd[k]])
        mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(ob[k, dd[k]].astype(np.uint32)))
        vi = mesh.edge_indices(mi.UInt(pr[k, dd[k]].astype(np.uint32)), mi.UInt(le.astype(np.uint32)), mi.Bool(np.ones(len(k), bool)))
        vx, vy = np.array(vi.x), np.array(vi.y)
        for j, kk in enumerate(k):
            edge[int(kk)] = (int(min(vx[j], vy[j])), int(max(vx[j], vy[j])))
    out = {}
    for i in range(len(v)):
        p = pr[i].copy(); e = (0, 0)
        if isd[i]:
            p[dd[i]] = -2; e = edge[i]
        key = (tuple(ty[i]), tuple(ob[i]), tuple(p), e)
        s, n = out.get(key, (int(v[i]), 0)); out[key] = (s, n + 1)
    return out


def main():
    run_dir, tick, st, outp = Path(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
    import sionna.rt.path_solvers.sb_candidate_generator as g
    from sionna.rt.utils import wedges as W
    from rtlib.devices import ISO_VH
    from rtlib.interp import LinkSnap
    from rtlib.scene import load_campus
    from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig
    from rtlib.world import load_world
    from track_analyse import Synth, instant, nmse_db
    R = json.loads((run_dir / "run.json").read_text()); sc = R["scene"]
    scene, _ = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), R.get("library_version", 1),
                           rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(R["world"]["spec"])
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    links = [l for l in json.loads((run_dir / "links.json").read_text()) if l["station"] == st]
    uid, pos, vel, ort = world.ue_state(tick)
    order = np.argsort(uid); uid = [uid[i] for i in order]; pos, vel, ort = pos[order], vel[order], ort[order]
    orig = W.sample_wedge_diffraction_point
    raws = {}
    for mode in ("off", "on"):
        if mode == "off":
            g.sample_wedge_diffraction_point = lambda *a, **k: orig(*a, **{**k, "canonical_faces": False})
        tracer = GuardedTracer(scene, TraceConfig(**R["pass1"]), GuardConfig(**{**R.get("guard", {}), "batch": 8}))
        raws[mode] = tracer.trace(stations[st]["position"], np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH,
                                  rx_velocities=vel, tx_name=st)
        g.sample_wedge_diffraction_point = orig
    syn = Synth(run_dir, stations[st], raws["on"], "cuda")
    res = {"run": str(run_dir), "tick": tick, "station": st, "links": {}}
    for l in links:
        row = uid.index(l["ue"])
        ko, kn = keyed(raws["off"], row), keyed(raws["on"], row)
        pw = lambda raw, s: float((np.abs(raw.a[row, :, :, s]) ** 2).sum())
        tot = sum(pw(raws["off"], s) for s, _ in ko.values())
        miss = [k for k in ko if k not in kn]; new = [k for k in kn if k not in ko]
        err = [float((np.abs(raws["on"].a[row, :, :, kn[k][0]] - raws["off"].a[row, :, :, ko[k][0]]) ** 2).sum())
               / max(pw(raws["off"], ko[k][0]), 1e-300) for k in ko if k in kn]
        H = {m: syn.panel(instant(LinkSnap.from_raw(raws[m], row, 0.0)), [ort[row]], l["tau_ref_s"])[0] for m in raws}
        r = {"paths_off": len(ko), "paths_on": len(kn),
             "copies_off": int(sum(n - 1 for _, n in ko.values())), "copies_on": int(sum(n - 1 for _, n in kn.values())),
             "missing_in_on": len(miss), "missing_power_share": sum(pw(raws["off"], ko[k][0]) for k in miss) / max(tot, 1e-300),
             "missing_types": sorted({str(k[0]) for k in miss})[:6],
             "new_in_on": len(new), "new_power_share": sum(pw(raws["on"], kn[k][0]) for k in new) / max(tot, 1e-300),
             "common_rel_err_max": max(err) if err else None, "common_rel_err_p99": float(np.quantile(err, 0.99)) if err else None,
             "panel_on_vs_off_nmse_db": nmse_db(H["on"], H["off"])}
        res["links"][str(l["id"])] = r; print(l["id"], json.dumps(r), flush=True)
    Path(outp).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
