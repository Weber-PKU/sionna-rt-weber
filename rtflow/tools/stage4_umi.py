"""Stage-4 reference: what the scheduler sees in the pre-training UMi channels.

Reads the UMi episodes of the pre-training dataset (code/data/mix/train.pt: TR 38.901 UMi by Sionna, 4 x 8 single-
polarised V panel with the 38.901 element, omni V UE with random orientation, 106 PRBs in 14 RBGs, path loss and
shadow fading kept) and computes, per user and snapshot, the same quantities as the RT side:
    panel_power_db   mean |h|^2 over antennas and RBGs
    snr_flat_db      pre-training noise model (30 dBm, -174 dBm/Hz + 7 dB NF + 20 dB flat IoT, MRT gain, no cap)
    et2_loss_db      eType II direction-energy loss (code/eiwmac/csi_fb.py, et2:2), as rtlib.metrics.panel_metrics
    spatial_pr       participation ratio of the spatial covariance over RBGs
and per pair of users of one snapshot the squared cosine of their channel vectors, averaged over RBGs.
Usage (from the site folder, CUDA): python -s $RTFLOW/tools/stage4_umi.py <out_dir> [ttis=0,500]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
from rtlib.metrics import _eiw_code, panel_metrics, snr_db  # noqa: E402


def pair_cos2(H):
    """H [K, G, M] -> squared cosine of every user pair, mean over RBGs [K (K - 1) / 2]."""
    Hn = H / np.maximum(np.linalg.norm(H, axis=-1, keepdims=True), 1e-30)
    C = np.abs(np.einsum("kgm,lgm->klg", Hn.conj(), Hn)) ** 2
    i, j = np.triu_indices(H.shape[0], 1)
    return C[i, j].mean(-1)


def main():
    out = Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
    ttis = [int(t) for t in (sys.argv[2] if len(sys.argv) > 2 else "0,500").split(",")]
    f = _eiw_code() / "data/mix/train.pt"
    d = torch.load(f, mmap=True)
    scen = d["scenarios"]; sc = d["scenario"]; sp = d["speed_kmh"]
    ep = (sc == scen.index("umi")).nonzero().squeeze(-1).tolist()
    rows, pairs = [], []
    for e in ep:
        for t in ttis:
            H = d["H"][e, t].numpy()                                    # [K, G, M]
            pm = panel_metrics(H)
            for k in range(H.shape[0]):
                rows.append({"episode": e, "tti": t, "user": k, "speed_kmh": float(sp[e]),
                             "panel_power_db": float(pm["panel_power_db"][k]),
                             "snr_flat_db": float(snr_db(pm["panel_power_db"][k])),
                             "et2_loss_db": float(pm["et2_loss_db"][k]), "spatial_pr": float(pm["spatial_pr"][k])})
            pairs += pair_cos2(H).tolist()
    P = {k: np.array([r[k] for r in rows]) for k in ("panel_power_db", "snr_flat_db", "et2_loss_db", "spatial_pr")}
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (5, 10, 25, 50, 75, 90, 95)}
    summ = {"source": str(f), "episodes": len(ep), "ttis": ttis, "user_snapshots": len(rows),
            "pairs": len(pairs), "dist": {k: q(v) for k, v in P.items()},
            "snr_above_30db": float((P["snr_flat_db"] > 30).mean()), "pair_cos2": q(np.array(pairs)),
            "single_direction_share_pr_below_1_5": float((P["spatial_pr"] < 1.5).mean())}
    (out / "umi_ref.json").write_text(json.dumps(summ, indent=1))
    np.savez_compressed(out / "umi_ref_rows.npz", pair_cos2=np.array(pairs, np.float32),
                        **{k: v.astype(np.float32) for k, v in P.items()})
    print(json.dumps({k: summ[k] for k in ("episodes", "user_snapshots", "pairs", "snr_above_30db",
                                           "single_direction_share_pr_below_1_5")}, indent=1))
    for k, v in summ["dist"].items():
        print(k, {a: round(b, 2) for a, b in v.items()})
    print("pair_cos2", {a: round(b, 3) for a, b in summ["pair_cos2"].items()})


if __name__ == "__main__":
    main()
