"""Round trip of the rt_run/4 per-ms store (rtlib.trackrun): BlockWriter -> TrackRun.paths_at, on synthetic paths.
CPU only. Usage (from the site folder): python -s $RTFLOW/tests/test_trackrun.py"""
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rtlib.trackrun import FORMAT, BlockWriter, TrackRun, save_chains  # noqa: E402


def main():
    rng = np.random.default_rng(0)
    d = Path(tempfile.mkdtemp())
    links = [{"id": 0, "station": "S", "ue": 3, "tau_ref_s": 1.1e-7}, {"id": 1, "station": "S", "ue": 5, "tau_ref_s": 3.0e-7}]
    (d / "links.json").write_text(json.dumps(links)); (d / "stations.json").write_text("[]"); (d / "objects.json").write_text("{}")
    (d / "run.json").write_text(json.dumps({"format": FORMAT, "time": {"start_ms": 1000, "stop_ms": 1199, "block_ms": 100,
                                                                         "preview_ms": 100}}))
    n_ch = 40
    pool = {"ue": np.array([3] * 20 + [5] * 20), "types": rng.integers(0, 9, (n_ch, 6)).astype(np.uint8),
            "objects": rng.integers(-1, 50, (n_ch, 6)), "prims": rng.integers(-1, 900, (n_ch, 6)), "le": -np.ones(n_ch, int),
            "found_indptr": np.arange(n_ch + 1), "found_ticks": np.full(n_ch, 1000)}
    save_chains(d / "chains" / "S_pass1.npz", pool, np.arange(60))
    truth = {}
    for b0 in (1000, 1100):
        w = BlockWriter("S", b0, b0 + 99)
        for t in range(b0, b0 + 100):
            on = np.array([c for c in range(n_ch) if (t // (7 + c % 5)) % 3 != 0])      # chains switching on and off
            a = (rng.normal(size=(len(on), 2, 2)) + 1j * rng.normal(size=(len(on), 2, 2))) * 1e-5
            if t == 1050 and len(on):
                a[0] = 0                                                                 # an exact zero
            tau = np.array([links[0 if c < 20 else 1]["tau_ref_s"] for c in on]) + 1e-8 * on + 1e-12 * (t - 1000)
            fd = rng.normal(size=len(on)) * 100
            kt = rng.normal(size=(len(on), 3)); kt /= np.linalg.norm(kt, axis=1, keepdims=True)
            kr = rng.normal(size=(len(on), 3)); kr /= np.linalg.norm(kr, axis=1, keepdims=True)
            sol = {"chain": on, "a": a, "tau": tau, "fd": fd, "k_t": kt, "k_r": kr}
            w.add(1, np.where(on < 20, 0, 1), t, sol)
            truth[t] = sol
        w.write(d / "paths" / "S" / f"{b0:07d}.npz", {0: links[0]["tau_ref_s"], 1: links[1]["tau_ref_s"]})
    r = TrackRun(d)
    worst = {"a": 0.0, "tau": 0.0, "fd": 0.0, "dir": 0.0}
    for t in (1000, 1001, 1050, 1099, 1100, 1157, 1199):
        for l in (0, 1):
            p = r.paths_at(l, t, passes=(1,))
            tr = truth[t]; m = (tr["chain"] < 20) if l == 0 else (tr["chain"] >= 20)
            assert np.array_equal(np.sort(p["chain"]), np.sort(tr["chain"][m])), (t, l)
            o = np.argsort(p["chain"]); q = np.argsort(tr["chain"][m])
            ea = np.abs(p["a"][o] - tr["a"][m][q]) / np.maximum(np.abs(tr["a"][m][q]), 1e-30)
            ea = np.where(np.abs(tr["a"][m][q]) == 0, np.abs(p["a"][o]), ea)
            worst["a"] = max(worst["a"], float(ea.max()))
            worst["tau"] = max(worst["tau"], float(np.abs(p["tau"][o] - tr["tau"][m][q]).max()))
            worst["fd"] = max(worst["fd"], float(np.abs(p["fd"][o] - tr["fd"][m][q]).max()))
            worst["dir"] = max(worst["dir"], float(np.arccos(np.clip((p["k_t"][o] * tr["k_t"][m][q]).sum(1), -1, 1)).max()))
            assert np.array_equal(p["types"], r.chains("S", 1)["types"][p["chain"]])
    print(worst)
    assert worst["a"] < 2e-3 and worst["tau"] < 1e-14 and worst["fd"] < 0.01 and worst["dir"] < 1e-3, worst
    bad = dict(np.load(d / "paths" / "S" / "0001000.npz")); bad["format"] = np.array("other")
    np.savez_compressed(d / "paths" / "S" / "0001000.npz", **bad)
    try:
        TrackRun(d).paths_at(0, 1000, passes=(1,)); raise SystemExit("format not checked")
    except ValueError:
        pass
    print("ok")


if __name__ == "__main__":
    main()
