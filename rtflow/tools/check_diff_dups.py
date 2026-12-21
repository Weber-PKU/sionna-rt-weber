"""Check for diffraction paths counted twice (one copy per face labelling, LESSONS 60) in a fresh launch.

Traces one snapshot of a world run again with the run's first-pass settings (rtlib.solver.GuardedTracer) under the
installed sionna-rt, groups the launched paths by their physical identity (types, objects, triangles, and for a
diffraction the undirected edge instead of the triangle), and reports per link the groups holding more than one path
and the panel-channel NMSE between keeping every copy and keeping one. With a tracked solution of the same snapshot
(tools/track_eval.py output), it also gives the panel NMSE between the launch and the tracked channel.
Usage (from the site folder, GPU): python -s $RTFLOW/tools/check_diff_dups.py <run_dir> <tick> <out.json> [--track <stem>]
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
sys.path.insert(0, str(CODE / "tools"))


def identity_groups(raw, row, live_scene_ids=True):
    """Groups (lists of path slots) of one receiver's valid paths with the same physical identity."""
    import drjit as dr
    import mitsuba as mi
    from rtlib.rawpaths import DIFFRACTION
    from rtlib.track import local_edges, raw_points
    v = np.nonzero(raw.valid[row])[0]
    ty, ob, pr = raw.types[row, v], raw.objects[row, v].astype(np.int64), raw.prims[row, v].astype(np.int64)
    pts = raw_points(raw, row)[v]
    isd = (ty == DIFFRACTION).any(1); dd = np.argmax(ty == DIFFRACTION, 1)
    k = np.nonzero(isd)[0]
    edge = {}
    if len(k):
        le, _ = local_edges(ob[k, dd[k]], pr[k, dd[k]], pts[k, dd[k]])
        mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(ob[k, dd[k]].astype(np.uint32)))
        vi = mesh.edge_indices(mi.UInt(pr[k, dd[k]].astype(np.uint32)), mi.UInt(le.astype(np.uint32)),
                               mi.Bool(np.ones(len(k), bool)))
        vx, vy = np.array(vi.x), np.array(vi.y)
        for j, kk in enumerate(k):
            edge[int(kk)] = (int(min(vx[j], vy[j])), int(max(vx[j], vy[j])))
    grp = {}
    for i in range(len(v)):
        p = pr[i].copy(); e = (0, 0)
        if isd[i]:
            p[dd[i]] = -2; e = edge[i]
        grp.setdefault((tuple(ty[i]), tuple(ob[i]), tuple(p), e), []).append(int(v[i]))
    return [g for g in grp.values() if len(g) > 1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("tick", type=int); ap.add_argument("out"); ap.add_argument("--track", default="")
    a = ap.parse_args()
    import importlib.metadata as md
    from rtlib.devices import ISO_VH
    from rtlib.interp import LinkSnap
    from rtlib.mobility import select_rx
    from rtlib.scene import load_campus
    from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig
    from rtlib.world import load_world
    from track_analyse import Synth, Track, instant, nmse_db
    run_dir = Path(a.run)
    R = json.loads((run_dir / "run.json").read_text()); sc = R["scene"]
    scene, _ = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), R.get("library_version", 1),
                           rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(R["world"]["spec"])
    if world.agent_parts():
        raise SystemExit("agents are not posed by this check")
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    links = json.loads((run_dir / "links.json").read_text())
    uid, pos, vel, ort = world.ue_state(a.tick)
    order = np.argsort(uid); uid = [uid[i] for i in order]; pos, vel, ort = pos[order], vel[order], ort[order]
    tr = Track(Path(a.track)) if a.track else None
    out = {"sionna_rt": md.version("sionna-rt"), "tick": a.tick, "links": {}}
    for st in sorted({l["station"] for l in links}):
        tracer = GuardedTracer(scene, TraceConfig(**R["pass1"]), GuardConfig(**{**R.get("guard", {}), "batch": 8}))
        raw = tracer.trace(stations[st]["position"], np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH, rx_velocities=vel,
                           tx_name=st)
        like = raw
        syn = Synth(run_dir, stations[st], like, "cuda")
        for l in [l for l in links if l["station"] == st]:
            row = uid.index(l["ue"])
            groups = identity_groups(raw, row)
            v = np.nonzero(raw.valid[row])[0]
            s_all = LinkSnap.from_raw(raw, row, 0.0)
            H_all = syn.panel(instant(s_all), [ort[row]], l["tau_ref_s"])[0]
            drop = {j for g in groups for j in g[1:]}
            keep = np.array([i for i, j in enumerate(v) if j not in drop], np.int64)
            s_one = LinkSnap(0.0, s_all.a[keep], s_all.tau[keep], s_all.k_t[keep], s_all.k_r[keep], s_all.fd[keep],
                             s_all.types[keep], s_all.objects[keep], None, None)
            H_one = syn.panel(instant(s_one), [ort[row]], l["tau_ref_s"])[0]
            same = sum(1 for g_ in groups if all((raw.prims[row, j] == raw.prims[row, g_[0]]).all() for j in g_[1:]))
            dt = max((float(np.abs(raw.tau[row, g_].max() - raw.tau[row, g_].min())) for g_ in groups), default=0.0)
            r = {"paths": int(len(v)), "duplicate_groups": len(groups), "groups_same_triangles": same,
                 "group_delay_spread_max_s": dt,
                 "copies_vs_one_nmse_db": nmse_db(H_all, H_one) if len(groups) else None}
            if tr is not None:
                H_tr = syn.panel(instant(tr.snap(a.tick, tr.rows(a.tick, st, l["ue"]))), [ort[row]], l["tau_ref_s"])[0]
                r["launch_vs_tracked_nmse_db"] = nmse_db(H_all, H_tr)
            out["links"][str(l["id"])] = r
            print(l["id"], r, flush=True)
    g = [x["duplicate_groups"] for x in out["links"].values()]
    out["summary"] = {"links": len(g), "links_with_duplicates": int(sum(1 for x in g if x)), "duplicate_groups": int(sum(g))}
    if tr is not None:
        e = [x["launch_vs_tracked_nmse_db"] for x in out["links"].values()]
        out["summary"].update(launch_vs_tracked_nmse_db_median=float(np.median(e)), launch_vs_tracked_nmse_db_max=float(max(e)))
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(json.dumps(out["summary"]), flush=True)


if __name__ == "__main__":
    main()
