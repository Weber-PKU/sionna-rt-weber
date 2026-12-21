"""T1 check (WORLD_PLAN.md): are traces repeatable, and independent of how receivers are batched and ordered?

The same receivers are traced several ways with the PROD passes: twice as a reference, with the receivers in reverse
order, and one receiver per call (guard batch 1), each with Sionna's default and with its deterministic candidate
generator. Per variant and pass, against the first reference: the share of each link's power in paths found by only
one of the two traces (first pass: key of delay, directions, types and triangles; diffuse pass: scatterer key of
types, objects and hit points), and the time.
Usage (from the site folder, CUDA): python -s $RTFLOW/tools/check_t1_repeat.py <job.json> <n_receivers> [out.json] [repeat|cost]
  job: a stage-4 PROD job (scene, library, passes); the first n receivers of its station are used.
  cost: the default generator with 1, 2, 4 and 8 receivers per call, the last two also with hash tables and a
  candidate buffer large enough to hold them (needs a free 48 GB card); paths compared with one receiver per call.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results


def only_share(ra, rb, i, ka, kb):
    """Share of the power of link i (in a and in b) carried by paths whose key the other trace lacks."""
    va, vb = np.nonzero(ra.valid[i])[0], np.nonzero(rb.valid[i])[0]
    sa = {k for k in map(lambda x: x.tobytes(), ka[i, va])}; sb = {k for k in map(lambda x: x.tobytes(), kb[i, vb])}
    pa, pb = ra.path_power()[i], rb.path_power()[i]
    oa = sum(pa[j] for j in va if ka[i, j].tobytes() not in sb) / max(pa[va].sum(), 1e-300)
    ob = sum(pb[j] for j in vb if kb[i, j].tobytes() not in sa) / max(pb[vb].sum(), 1e-300)
    return max(oa, ob)


def main():
    job = json.loads(Path(sys.argv[1]).read_text()); n = int(sys.argv[2])
    from rtlib.devices import ISO_V, ISO_VH
    from rtlib.pathpack import scatter_keys
    from rtlib.rawpaths import DIFFUSE
    from rtlib.scene import load_campus
    from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig
    sc = job["scene"]
    scene, _ = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), job["library_version"],
                           rt_dir=sc.get("rt_dir", "rt"))
    d = json.loads((ROOT / job["probes"]).read_text())
    b = [x for x in d["base_stations"] if x["name"] == job["bs"][0]][0]
    pr = sorted([p for p in d["probes"] if p["bs"] == b["name"]], key=lambda p: p["id"])[:n]
    pos = np.array([p["position"] for p in pr]); o = np.asarray(b["orientation"], float)

    def run(det, batch, reverse, big=False):
        order = np.arange(n)[::-1] if reverse else np.arange(n)
        g = GuardConfig(**{**job.get("guard", {}), "batch": batch,
                           **({"table_size": 2_000_000_000, "max_table_size": 2_000_000_000} if big else {})})
        p1 = {**job["pass1"], **({"max_num_paths_per_src": 1_200_000 * batch} if big else {})}
        t0 = time.time()
        r1 = GuardedTracer(scene, TraceConfig(**p1), g, det).trace(b["position"], np.zeros(3), pos[order],
                                                                  tx_ports=ISO_VH, rx_ports=ISO_VH)
        t1 = time.time()
        r2 = GuardedTracer(scene, TraceConfig(**job["pass2"]), g, det).trace(b["position"], o, pos[order],
                                                                            tx_ports=ISO_V, rx_ports=ISO_VH)
        r2 = r2.masked(r2.has_type(DIFFUSE))
        t2 = time.time()
        back = np.argsort(order)                                         # rows back in receiver order
        from rtlib.mobility import select_rx
        r1, r2 = select_rx(r1, back), select_rx(r2, back)
        k2 = np.zeros(r2.valid.shape + (1,), np.uint64)
        for i in range(n):
            v = r2.valid[i]
            k2[i, v, 0] = scatter_keys(r2.types[i, v], r2.objects[i, v], r2.vertices[i, v])
        calls = r1.meta.get("batches") or []
        return {"r1": r1, "r2": r2, "k1": r1.path_keys(), "k2": k2, "s1": t1 - t0, "s2": t2 - t1,
                "calls1": len(calls), "rx_per_call1": [int(c["rx"][1] - c["rx"][0]) for c in calls if c]}

    mode = sys.argv[4] if len(sys.argv) > 4 else "repeat"
    if mode == "cost":
        variants = [("default", False, 1, False, False), ("b2", False, 2, False, False), ("b4", False, 4, False, False),
                    ("b8", False, 8, False, False), ("b4_big", False, 4, False, True), ("b8_big", False, 8, False, True)]
    else:
        variants = [("default", False, 8, False, False), ("default_repeat", False, 8, False, False),
                    ("default_reversed", False, 8, True, False), ("default_batch1", False, 1, False, False),
                    ("det", True, 8, False, False), ("det_repeat", True, 8, False, False),
                    ("det_reversed", True, 8, True, False), ("det_batch1", True, 1, False, False)]
    res, out = {}, {}
    for name, det, batch, rev, big in variants:
        try:
            res[name] = run(det, batch, rev, big)
        except Exception as e:  # noqa: BLE001
            out[name] = {"error": repr(e)[:300]}; print(name, "failed:", repr(e)[:300], flush=True); continue
        ref = res["det"] if det and "det" in res else res["default"]
        row = {"pass1_s": round(res[name]["s1"], 1), "pass2_s": round(res[name]["s2"], 1),
               "paths1_median": int(np.median(res[name]["r1"].valid.sum(1))),
               "paths2_median": int(np.median(res[name]["r2"].valid.sum(1))),
               "pass1_calls": res[name]["calls1"], "pass1_rx_per_call": res[name]["rx_per_call1"][:12]}
        if res[name] is not ref:
            s1 = [only_share(ref["r1"], res[name]["r1"], i, ref["k1"], res[name]["k1"]) for i in range(n)]
            s2 = [only_share(ref["r2"], res[name]["r2"], i, ref["k2"], res[name]["k2"]) for i in range(n)]
            row.update({"pass1_only_share_max": float(max(s1)), "pass1_only_share_median": float(np.median(s1)),
                        "pass2_only_share_max": float(max(s2)), "pass2_only_share_median": float(np.median(s2))})
        if name == "det" and "default" in res:
            s1 = [only_share(res["default"]["r1"], res[name]["r1"], i, res["default"]["k1"], res[name]["k1"]) for i in range(n)]
            s2 = [only_share(res["default"]["r2"], res[name]["r2"], i, res["default"]["k2"], res[name]["k2"]) for i in range(n)]
            row.update({"vs_default_pass1_only_share_max": float(max(s1)), "vs_default_pass2_only_share_max": float(max(s2))})
        out[name] = row
        print(name, row, flush=True)
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
