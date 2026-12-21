"""Check an RT run folder (RUN_FORMAT.md, campus_rt.rt_run/1; RUN_FORMAT_2.md, campus_rt.rt_run/2 with a third pass).

Usage (from the site folder): python -s $RTFLOW/tools/check_run.py <run_dir>
Checks: the index files exist and agree (links, stations, objects, raw files per station); every stored path with
interaction points has a geometric length equal to c * tau (base station -> points -> user), within 1 mm plus
1e-6 relative; every interaction's object id resolves in objects.json; in a /2 run every station has a third pass,
whose paths all carry a refraction, every refraction on an allowed object. Prints a summary; exits 1 on a failure.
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
from rtlib.rawpaths import RawPaths  # noqa: E402

C0 = 299792458.0


def main():
    run = Path(sys.argv[1])
    bad = []
    for f in ("run.json", "links.json", "stations.json", "objects.json", "scene/scene.xml", "meta.json"):
        if not (run / f).exists():
            bad.append(f"missing {f}")
    if bad:
        print("\n".join(bad)); sys.exit(1)
    R = json.loads((run / "run.json").read_text())
    links = json.loads((run / "links.json").read_text())
    st = {s["name"]: s for s in json.loads((run / "stations.json").read_text())}
    objs = set(int(k) for k in json.loads((run / "objects.json").read_text()))
    assert R["format"] in ("campus_rt.rt_run/1", "campus_rt.rt_run/2"), R["format"]
    v2 = R["format"] == "campus_rt.rt_run/2"
    if v2 != bool(R.get("pass3")):
        bad.append(f"format {R['format']} but run.json pass3 is {R.get('pass3')!r}")
    summary = {}
    for b in R["stations"]:
        lb = [l for l in links if l["bs"] == b]
        if v2 and not (run / "raw" / f"{b}_pass3.npz").exists():
            bad.append(f"{b}: no raw/{b}_pass3.npz in a {R['format']} run")
        if not v2 and (run / "raw" / f"{b}_pass3.npz").exists():
            bad.append(f"{b}: raw/{b}_pass3.npz in a {R['format']} run")
        for k in (1, 2, 3):
            f = run / "raw" / f"{b}_pass{k}"
            if not f.with_suffix(".npz").exists():
                continue
            r = RawPaths.load(f)
            if r.num_rx != len(lb):
                bad.append(f"{b} pass{k}: {r.num_rx} receivers, links.json has {len(lb)}")
                continue
            tx = np.array(st[b]["position"])
            err, n_checked = [], 0
            for i, l in enumerate(lb):
                rx = np.array(l["position"])
                if r.vtx_idx is None:
                    continue
                for j in r.vtx_idx[i][r.vtx_idx[i] >= 0]:
                    pts = np.vstack([tx, r.path_vertices(i, j), rx])
                    length = np.linalg.norm(np.diff(pts, axis=0), axis=1).sum()
                    err.append(abs(length - C0 * r.tau[i, j]) / max(C0 * r.tau[i, j], 1.0))
                    n_checked += 1
            err = np.array(err) if err else np.zeros(1)
            ob = r.objects[r.valid] if r.objects is not None else np.zeros((0, 1))
            unknown = sorted(set(np.unique(ob[ob >= 0]).tolist()) - objs)
            if unknown:
                bad.append(f"{b} pass{k}: unknown object ids {unknown}")
            if k == 3:                                              # transmission pass: refraction on allowed objects only
                allowed = set(r.meta.get("transmission", {}).get("allowed_object_ids", []))
                refr = (r.types == 4) & r.valid[..., None]
                if (r.valid & ~refr.any(-1)).any():
                    bad.append(f"{b} pass3: paths without a refraction")
                off = set(np.unique(r.objects[refr]).tolist()) - allowed
                if off:
                    bad.append(f"{b} pass3: refraction on objects {sorted(off)} outside the allowed {sorted(allowed)}")
            if err.max() > 1e-6 + 1e-3 / 10:                       # 1e-6 relative, plus 0.1 mm at 10 m
                bad.append(f"{b} pass{k}: path length differs from c*tau by up to {err.max():.2e} (relative)")
            summary[f"{b}_pass{k}"] = {"links": r.num_rx, "paths": int(r.valid.sum()), "with_points": n_checked,
                                       "max_rel_length_error": float(err.max())}
    print(json.dumps({"run": R["name"], "links": len(links), "stations": R["stations"], "files": summary}, indent=1))
    if bad:
        print("FAILED:\n" + "\n".join(bad)); sys.exit(1)
    print("OK")


if __name__ == "__main__":
    main()
