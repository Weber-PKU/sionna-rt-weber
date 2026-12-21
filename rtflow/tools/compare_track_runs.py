"""Compare tracked runs of one world window that differ only in discovery (e.g. rays per launch).

For each link and sampled tick, the first-pass paths of every run are matched by physical identity (types, stable
objects, delay on a 3 mm grid); the union of all runs is the reference. Reports per run the power share of the union
that the run lacks (median, p95, max over link-ticks, share of link-ticks above 1 %), and its stage times.
Usage (from the site folder): python -s $RTFLOW/tools/compare_track_runs.py <out.json> <run_dir> [<run_dir> ...] [--every 10]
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


def main():
    args = sys.argv[1:]
    every = 10
    if "--every" in args:
        i = args.index("--every"); every = int(args[i + 1]); del args[i:i + 2]
    out, runs = Path(args[0]), [Path(a) for a in args[1:]]
    from rtlib.trackrun import TrackRun
    R = [TrackRun(r) for r in runs]
    t0, t1 = R[0].run["time"]["start_ms"], R[0].run["time"]["stop_ms"]
    miss = [[] for _ in R]
    for l in R[0].links:
        for t in range(t0, t1 + 1, every):
            sets = []
            for r in R:
                p = r.paths_at(l["id"], t, passes=(1,))
                tab = r.chains(l["station"], 1)
                key = {}
                # physical identity: types, objects and the delay on a 3 mm grid. Triangle numbers are not used: two
                # coplanar triangles name one reflection, and two runs may keep different names for it
                for i, c in enumerate(p["chain"]):
                    k = (tab["types"][c].tobytes(), tab["objects"][c].tobytes(), int(round(float(p["tau"][i]) * 1e11)))
                    key[k] = key.get(k, 0.0) + float((np.abs(p["a"][i]) ** 2).sum())
                sets.append(key)
            union = {}
            for s in sets:
                for k, v in s.items():
                    union[k] = max(union.get(k, 0.0), v)
            tot = sum(union.values())
            if tot <= 0:
                continue
            for j, s in enumerate(sets):
                miss[j].append(sum(v for k, v in union.items() if k not in s) / tot)
    res = {"every_ms": every, "runs": {}}
    for r, m in zip(R, miss):
        m = np.array(m)
        res["runs"][r.dir.name] = {"rays": r.run["pass1"]["samples_per_src"], "link_ticks": int(len(m)),
                                    "missing_share_median": float(np.median(m)), "missing_share_p95": float(np.percentile(m, 95)),
                                    "missing_share_max": float(m.max()), "share_over_1pct": float((m > 0.01).mean()),
                                    "seconds": r.run.get("seconds"), "seconds_total": r.run.get("seconds_total_last_session")}
    out.write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
