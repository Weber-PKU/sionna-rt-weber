"""T2/T6 analysis (WORLD_PLAN.md section 8): interpolate a world run from coarse snapshots and compare with its dense
snapshots, or measure sampling flicker.

interp mode: for every link and every anchor step (ms), the snapshots on the anchor grid are interpolated
(rtlib.interp: hermite, linear, crossfade) to the dense snapshots between them (every eval_ms, plus each midpoint;
anchors excluded) and compared with the traced channel there, through the 4 x 8 panel at the 14 RBG centres, all
passes summed. Per step and method: NMSE per instant (median, p95, max), the power error at the midpoints, the
error of the temporal correlation at lags of 5, 10 and 50 ms, and the interval checks (power share of unpaired
paths, Doppler consistency).
flicker mode: for a run with snapshots at 0, 1, 10 and 130 ms (UEs at 1 m/s), per pass and link the power share of
paths left unpaired between 0 ms and each later snapshot, and the panel-channel correlation.
Usage (from the site folder, on a server with the run): python -s $RTFLOW/tools/t2_interp.py interp <run_dir> <out.json>
    [--steps 25,50,100,200] [--eval-ms 5] [--device cuda]
  or: python -s $RTFLOW/tools/t2_interp.py flicker <run_dir> <out.json>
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
from rtlib.devices import ISO_V, PANEL_4x8_V  # noqa: E402
from rtlib.interp import LinkSnap, checks, instant_raw, interpolate, match  # noqa: E402
from rtlib.mobility import select_rx  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

FC = 3.5e9
_PRB = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])
METHODS = ("hermite", "linear", "crossfade")


class Run:
    def __init__(self, path: Path, device: str):
        self.p, self.dev = Path(path), device
        self.links = json.loads((self.p / "links.json").read_text())
        self.stations = {s["name"]: s for s in json.loads((self.p / "stations.json").read_text())}
        self.ticks = sorted(int(d.name) for d in (self.p / "snapshots").iterdir() if (d / "DONE.json").exists())
        self._raw, self._state = {}, {}

    def snap_dir(self, tick):
        return self.p / "snapshots" / f"{tick:07d}"

    def raws(self, tick, station):
        """{pass: RawPaths} of one station at one snapshot (cached for the last few ticks)."""
        k = (tick, station)
        if k not in self._raw:
            if len(self._raw) > 24:
                self._raw.pop(next(iter(self._raw)))
            out = {}
            for n in (1, 2, 3):
                stem = self.snap_dir(tick) / "raw" / f"{station}_pass{n}"
                if stem.with_suffix(".npz").exists():
                    out[n] = RawPaths.load(stem)
            self._raw[k] = out
        return self._raw[k]

    def state(self, tick):
        if tick not in self._state:
            self._state[tick] = json.loads((self.snap_dir(tick) / "state.json").read_text())
        return self._state[tick]

    def ue_orientation(self, tick, ue):
        return [u["orientation"] for u in self.state(tick)["ues"] if u["id"] == ue][0]

    def row(self, raw, ue):
        ids = raw.meta["ue_ids"]
        return ids.index(ue) if ue in ids else None

    def panel(self, raw, row_raw, ort, tau_ref):
        """4 x 8 panel channel [n, 14, 32] of RawPaths rows (station orientation self.bs_ort)."""
        return synthesize(row_raw, PANEL_4x8_V, self.bs_ort, ISO_V, FREQS, [0.0],
                          ue_orientations=np.asarray(ort, float).reshape(-1, 3),
                          tau_ref=np.full(row_raw.num_rx, tau_ref), device=self.dev).cpu().numpy()[:, 0]

    def truth(self, tick, link):
        raws = self.raws(tick, link["station"]); H = 0
        for n, r in raws.items():
            i = self.row(r, link["ue"])
            if i is None:
                return None
            H = H + self.panel(r, select_rx(r, [i]), self.ue_orientation(tick, link["ue"]), link["tau_ref_s"])[0]
        return H.reshape(-1)

    def snaps(self, tick, link):
        out = {}
        for n, r in self.raws(tick, link["station"]).items():
            i = self.row(r, link["ue"])
            if i is not None:
                out[n] = LinkSnap.from_raw(r, i, tick * 1e-3)
        return out


def corr_lag(H, lag):
    """Mean normalised correlation of a channel series H [T, M] with itself `lag` samples later."""
    if len(H) <= lag:
        return None
    a, b = H[:-lag], H[lag:]
    return float(np.mean(np.abs((np.conj(a) * b).sum(1)) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))))


def interp_mode(run: Run, steps, eval_ms, methods):
    out = {}
    for link in run.links:
        if link["tau_ref_s"] is None:
            continue
        run.bs_ort = np.asarray(run.stations[link["station"]]["orientation"], float)
        tk = run.ticks
        res_link = {}
        truth_cache = {}

        def T(t):
            if t not in truth_cache:
                truth_cache[t] = run.truth(t, link)
            return truth_cache[t]
        for step in steps:
            anchors = [t for t in tk if t % step == 0]
            rows = {m: {"nmse_db": [], "mid_power_err_db": [], "series_t": [], "series_i": [], "checks": []}
                    for m in methods}
            for a, b in zip(anchors[:-1], anchors[1:]):
                inner = sorted({t for t in tk if a < t < b and ((t - a) % eval_ms == 0 or t == (a + b) // 2)})
                if not inner:
                    continue
                s0, s1 = run.snaps(a, link), run.snaps(b, link)
                if set(s0) != set(s1):
                    continue
                Ht = [T(t) for t in inner]
                pairs = {n: match(s0[n], s1[n], fc=FC) for n in s0}
                for m in methods:
                    Hi = []
                    for t in inner:
                        H = 0
                        for n in s0:
                            p = interpolate(s0[n], s1[n], np.array([t * 1e-3]), m, FC, pairs=pairs[n] if m != "crossfade" else None)
                            r = run.raws(a, link["station"])[n]
                            H = H + run.panel(r, instant_raw(p, r), run.ue_orientation(t, link["ue"]), link["tau_ref_s"])[0]
                        Hi.append(H.reshape(-1))
                    for t, h, ht in zip(inner, Hi, Ht):
                        e = float(10 * np.log10(np.sum(np.abs(h - ht) ** 2) / np.sum(np.abs(ht) ** 2)))
                        rows[m]["nmse_db"].append(e)
                        if t == (a + b) // 2:
                            rows[m]["mid_power_err_db"].append(float(10 * np.log10(np.sum(np.abs(h) ** 2) / np.sum(np.abs(ht) ** 2))))
                        if (t - a) % eval_ms == 0:
                            rows[m]["series_t"].append(ht); rows[m]["series_i"].append(h)
                    if m == methods[0]:
                        rows[m]["checks"].append({str(n): checks(s0[n], s1[n], *pairs[n], FC) for n in s0})
            summ = {}
            for m, r in rows.items():
                e = np.array(r["nmse_db"])
                if not len(e):
                    continue
                st, si = np.array(r["series_t"]), np.array(r["series_i"])
                lag_err = {}
                for lag_ms in (5, 10, 50):
                    L = lag_ms // eval_ms
                    ct, ci = corr_lag(st, L), corr_lag(si, L)
                    lag_err[str(lag_ms)] = None if ct is None else {"truth": ct, "interp": ci}
                summ[m] = {"n": int(len(e)), "nmse_median_db": float(np.median(e)), "nmse_p95_db": float(np.percentile(e, 95)),
                           "nmse_max_db": float(e.max()),
                           "mid_power_err_abs_p95_db": float(np.percentile(np.abs(r["mid_power_err_db"]), 95)) if r["mid_power_err_db"] else None,
                           "corr": lag_err}
                if r["checks"]:
                    for n in r["checks"][0]:
                        c = [x[n] for x in r["checks"]]
                        summ[m][f"pass{n}_unpaired_share_max"] = float(max(max(x["unpaired_share_0"], x["unpaired_share_1"]) for x in c))
                        summ[m][f"pass{n}_unpaired_share_median"] = float(np.median([max(x["unpaired_share_0"], x["unpaired_share_1"]) for x in c]))
                        summ[m][f"pass{n}_eps_powerweighted_max"] = float(max(x["eps_abs_powerweighted"] for x in c))
            res_link[str(step)] = summ
            print(link["id"], step, {m: (round(v["nmse_median_db"], 1), round(v["nmse_p95_db"], 1)) for m, v in summ.items()}, flush=True)
        out[str(link["id"])] = res_link
    return out


def flicker_mode(run: Run):
    out = {}
    t0 = run.ticks[0]
    for link in run.links:
        run.bs_ort = np.asarray(run.stations[link["station"]]["orientation"], float)
        s0 = run.snaps(t0, link); H0 = run.truth(t0, link)
        row = {}
        for t in run.ticks[1:]:
            s1 = run.snaps(t, link); H1 = run.truth(t, link)
            r = {"corr": float(np.abs(np.vdot(H0, H1)) / np.linalg.norm(H0) / np.linalg.norm(H1))}
            for n in s0:
                c = checks(s0[n], s1[n], *match(s0[n], s1[n], fc=FC), FC)
                r[f"pass{n}"] = c
            row[str(t)] = r
        out[str(link["id"])] = row
    summ = {}
    for t in [str(x) for x in run.ticks[1:]]:
        s = {"corr_min": min(out[l][t]["corr"] for l in out)}
        for n in ("pass1", "pass2"):
            v = [max(out[l][t][n]["unpaired_share_0"], out[l][t][n]["unpaired_share_1"]) for l in out if n in out[l][t]]
            if v:
                s[f"{n}_unpaired_share_median"] = float(np.median(v)); s[f"{n}_unpaired_share_p95"] = float(np.percentile(v, 95))
        summ[t] = s
        print("dt", t, "ms", s, flush=True)
    return {"summary": summ, "links": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["interp", "flicker"]); ap.add_argument("run"); ap.add_argument("out")
    ap.add_argument("--steps", default="25,50,100,200"); ap.add_argument("--eval-ms", type=int, default=5)
    ap.add_argument("--methods", default=",".join(METHODS)); ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    run = Run(Path(a.run), a.device)
    if a.mode == "flicker":
        res = flicker_mode(run)
    else:
        res = interp_mode(run, [int(x) for x in a.steps.split(",")], a.eval_ms, a.methods.split(","))
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
