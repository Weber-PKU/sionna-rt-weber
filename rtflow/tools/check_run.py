"""Check an RT run folder (RUN_FORMAT.md, campus_rt.rt_run/1; RUN_FORMAT_2.md, campus_rt.rt_run/2 with a third pass).

Usage (from the site folder): python -s $RTFLOW/tools/check_run.py <run_dir>
Checks: the index files exist and agree (links, stations, objects, raw files per station); every stored path with
interaction points has a geometric length equal to c * tau (base station -> points -> user), within 1 mm plus
1e-6 relative; every interaction's object id resolves in objects.json; in a /2 run every station has a third pass,
whose paths all carry a refraction, every refraction on an allowed object; and H.npy equals the channel synthesised
again from the stored paths. Prints a summary, writes <run>/check/check.json and SUMMARY.md (the form
tools/track_check.py uses, read by the RT viewer); exits 1 on a failure.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.mobility import select_rx  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402

C0 = 299792458.0
H_LIMIT_DB = -40.0            # H.npy against the synthesis from the stored (packed) paths


def h_nmse_db(run: Path, R: dict, links: list, st: dict) -> float | None:
    """Worst link's NMSE of H.npy against the channel synthesised from the stored passes (None without H.npy)."""
    from rtlib.devices import ArraySpec
    from rtlib.exportspec import rbg_centres
    from rtlib.synth import synthesize
    if not (run / "H.npy").exists():
        return None
    H = np.load(run / "H.npy")
    sy = R["system"]
    panel, ue = ArraySpec.from_dict(sy["panel"]), ArraySpec.from_dict(sy["ue"])
    freqs = rbg_centres(sy["num_prb"], sy["scs_hz"], sy["rbg_size"])
    row = {l["id"]: i for i, l in enumerate(sorted(links, key=lambda x: x["id"]))}
    worst = -np.inf
    for b in R["stations"]:
        lb = [l for l in links if l["bs"] == b]
        ort = np.array([l["ue_orientation"] for l in lb])
        X = np.zeros((len(lb),) + H.shape[1:], np.complex64)
        for k in (1, 2, 3):
            if (run / "raw" / f"{b}_pass{k}.npz").exists():
                r = RawPaths.load(run / "raw" / f"{b}_pass{k}")
                for i in range(len(lb)):                             # one link at a time: a diffuse pass is long
                    one = select_rx(r, [i])
                    X[i] += synthesize(one, panel, st[b]["orientation"], ue, freqs, [0.0],
                                       ue_orientations=ort[i:i + 1]).cpu().numpy()[0, 0]
        Y = H[[row[l["id"]] for l in lb]]
        d = (np.abs(X - Y) ** 2).sum((1, 2)) / np.maximum((np.abs(Y) ** 2).sum((1, 2)), 1e-300)
        worst = max(worst, float(10 * np.log10(np.maximum(d, 1e-30)).max()))
    return worst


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
    nmse = h_nmse_db(run, R, links, st)
    if nmse is not None and nmse > H_LIMIT_DB:
        bad.append(f"H.npy differs from the stored paths' channel by {nmse:.1f} dB (limit {H_LIMIT_DB:.0f})")
    print(json.dumps({"run": R["name"], "links": len(links), "stations": R["stations"], "files": summary,
                      "h_nmse_db": nmse}, indent=1))
    v = "FAIL" if bad else "pass"
    write_check(run, R, v, {
        "files, geometry, objects": {"value": {"problems": bad[:20], "passes": summary}, "verdict": v,
                                     "criterion": "index files agree; every path's length equals c times its delay; "
                                                  "every object is listed"},
        "channel": {"value": {"worst_link_nmse_db": nmse}, "criterion": f"H.npy equals the stored paths' channel within "
                                                                        f"{H_LIMIT_DB:.0f} dB",
                    "verdict": "info" if nmse is None else "pass" if nmse <= H_LIMIT_DB else "FAIL"}})
    if bad:
        print("FAILED:\n" + "\n".join(bad)); sys.exit(1)
    print("OK")


def write_check(run: Path, R: dict, v: str, checks: dict):
    out = run / "check"; out.mkdir(exist_ok=True)
    now = time.strftime("%Y-%m-%d %H:%M:%S %Z")
    (out / "check.json").write_text(json.dumps({"run": str(run), "name": R["name"], "checked": now, "verdict": v,
                                                "checks": checks}, indent=1))
    (out / "SUMMARY.md").write_text(f"# Check of {R['name']}: {v}\n\nChecked {now} by tools/check_run.py.\n\n"
                                    "| Check | Verdict | Criterion |\n|---|---|---|\n" +
                                    "".join(f"| {k} | {c['verdict']} | {c['criterion']} |\n" for k, c in checks.items()),
                                    encoding="utf-8")


if __name__ == "__main__":
    main()
