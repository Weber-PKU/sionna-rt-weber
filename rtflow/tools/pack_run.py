"""Convert the diffuse passes of an RT run to pack format 1 (rtlib.pathpack), after checking the channel.

Usage (from the site folder, CUDA): python -s $RTFLOW/tools/pack_run.py <run_dir> [--dry-run]
For each raw/<bs>_pass2 not yet packed: pack every path (no pruning: LESSONS 39), reload, and compare the 4 x 8 panel
channel at 106 PRB centres (t = 0) with the stored one for every link. The file is replaced only if the worst
diffuse-channel NMSE is below -40 dB; the result goes to raw/pack_check.json.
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
sys.path.insert(0, str(CODE / "tools"))
from rtlib.rawpaths import RawPaths  # noqa: E402
from study_pack import PRB, channel, links_of, nmse_db  # noqa: E402

LIMIT_DB = -40.0


def main():
    run = Path(sys.argv[1]); dry = "--dry-run" in sys.argv
    ue_bs = links_of(run)
    report = {}
    for b, (ue, o) in ue_bs.items():
        f = run / "raw" / f"{b}_pass2"
        if not f.with_suffix(".npz").exists():
            continue
        z = np.load(f.with_suffix(".npz"))
        if "pack_version" in z.files:
            report[b] = {"status": "already packed"}
            continue
        z.close()
        r = RawPaths.load(f)
        vtop = r.meta.get("vertex_top")
        tmp = f.parent / f"{b}_pass2_packtmp"                       # no dot: with_suffix must not hit the original
        assert tmp.with_suffix(".npz") != f.with_suffix(".npz")
        r.save(tmp, vertex_top=vtop, pack="compact")
        q = RawPaths.load(tmp)
        worst = -np.inf
        for k0 in range(0, r.num_rx, 5):
            k1 = min(r.num_rx, k0 + 5)
            Ha, Hb = channel(r, k0, k1, ue, o, PRB, [0.0]), channel(q, k0, k1, ue, o, PRB, [0.0])
            worst = max(worst, float(nmse_db(Hb[:, 0], Ha[:, 0], Ha[:, 0]).max()))
        size_old, size_new = f.with_suffix(".npz").stat().st_size, tmp.with_suffix(".npz").stat().st_size
        ok = worst < LIMIT_DB
        report[b] = {"worst_diffuse_nmse_db": worst, "mb_before": size_old / 1e6, "mb_after": size_new / 1e6,
                     "replaced": bool(ok and not dry)}
        if ok and not dry:
            tmp.with_suffix(".npz").replace(f.with_suffix(".npz"))
            tmp.with_suffix(".json").replace(f.with_suffix(".json"))
        else:
            tmp.with_suffix(".npz").unlink(); tmp.with_suffix(".json").unlink()
        print(b, report[b], flush=True)
    (run / "raw" / "pack_check.json").write_text(json.dumps(report, indent=1))
    if any(v.get("replaced") is False and "worst_diffuse_nmse_db" in v and not dry for v in report.values()):
        sys.exit(1)


if __name__ == "__main__":
    main()
