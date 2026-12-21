"""T0 check: a one-snapshot world without agents (tools/world_run.py) against the existing runner (stage3_run.py)
on the same build, links and settings.

Per link: first-pass paths found by both (key: delay, directions, interaction types and triangles), the power share
of the paths only one run found, and the 4 x 8 panel channel at the 14 RBG centres (passes 1 + 2) from each run's
raw files: correlation and power difference. The diffuse pass is a Monte Carlo estimate whose repeat runs differ by
up to 2.3 % (LESSONS 18), so passes 1 and 1 + 2 are reported apart.
Usage (from the site folder): python -s $RTFLOW/tools/check_world_t0.py <stage3 run> <world run> [out.json]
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
from rtlib.devices import ISO_V, PANEL_4x8_V  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

_PRB = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])


def panel(raws, o, ort):
    H = None
    for r in raws:
        h = synthesize(r, PANEL_4x8_V, o, ISO_V, FREQS, [0.0], ue_orientations=ort, device="cpu").numpy()[:, 0]
        H = h if H is None else H + h
    return H.reshape(len(H), -1)


def main():
    a, b = Path(sys.argv[1]), Path(sys.argv[2])
    st = json.loads((b / "stations.json").read_text())[0]
    name, o = st["name"], np.asarray(st["orientation"], float)
    snap = sorted((b / "snapshots").iterdir())[0]
    ra = [RawPaths.load(a / "raw" / f"{name}_pass{k}") for k in (1, 2)]
    rb = [RawPaths.load(snap / "raw" / f"{name}_pass{k}") for k in (1, 2)]
    pa = np.asarray(ra[0].meta["rx_positions"]); pb = np.asarray(rb[0].meta["rx_positions"])
    assert np.allclose(pa, pb), "the two runs traced different positions"
    links = json.loads((a / "links.json").read_text())
    ort = np.array([l["ue_orientation"] for l in links])
    ort_b = np.array([u["orientation"] for u in json.loads((snap / "state.json").read_text())["ues"]])
    assert np.allclose(ort, ort_b), "the two runs used different UE orientations"
    ka, kb = ra[0].path_keys(), rb[0].path_keys()
    rows = []
    H1a, H1b = panel(ra[:1], o, ort), panel(rb[:1], o, ort)
    Ha, Hb = panel(ra, o, ort), panel(rb, o, ort)
    for i in range(len(pa)):
        va, vb = np.nonzero(ra[0].valid[i])[0], np.nonzero(rb[0].valid[i])[0]
        sa = {tuple(x) for x in ka[i, va]}; sb = {tuple(x) for x in kb[i, vb]}
        pw_a = ra[0].path_power()[i]; pw_b = rb[0].path_power()[i]
        only_a = sum(pw_a[j] for j in va if tuple(ka[i, j]) not in sb) / pw_a[va].sum()
        only_b = sum(pw_b[j] for j in vb if tuple(kb[i, j]) not in sa) / pw_b[vb].sum()
        corr = lambda x, y: float(np.abs(np.vdot(x, y)) / np.linalg.norm(x) / np.linalg.norm(y))
        db = lambda x, y: float(10 * np.log10(np.sum(np.abs(y) ** 2) / np.sum(np.abs(x) ** 2)))
        rows.append({"link": i, "paths_a": len(va), "paths_b": len(vb), "common": len(sa & sb),
                     "only_a_power_share": float(only_a), "only_b_power_share": float(only_b),
                     "pass1_corr": corr(H1a[i], H1b[i]), "pass1_db": db(H1a[i], H1b[i]),
                     "total_corr": corr(Ha[i], Hb[i]), "total_db": db(Ha[i], Hb[i]),
                     "diffuse_paths_a": int(ra[1].valid[i].sum()), "diffuse_paths_b": int(rb[1].valid[i].sum())})
    keys = ["only_a_power_share", "only_b_power_share", "pass1_corr", "pass1_db", "total_corr", "total_db"]
    summary = {k: {"min": float(np.min([r[k] for r in rows])), "median": float(np.median([r[k] for r in rows])),
                   "max": float(np.max([r[k] for r in rows]))} for k in keys}
    summary["paths_identical_links"] = int(sum(r["common"] == r["paths_a"] == r["paths_b"] for r in rows))
    summary["links"] = len(rows)
    print(json.dumps(summary, indent=1))
    if len(sys.argv) > 3:
        Path(sys.argv[3]).write_text(json.dumps({"summary": summary, "links": rows}, indent=1))


if __name__ == "__main__":
    main()
