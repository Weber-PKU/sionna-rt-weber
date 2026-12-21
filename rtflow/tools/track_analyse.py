"""Analysis of path tracking (PATH_TRACKING.md, batch WT1T): continuity and the bounds of snapshot spacing.

Inputs: a WT1 world run (launched paths at every snapshot) and its tools/track_eval.py output (the chains of all
snapshots, solved at every evaluation tick). The reference channel at a tick is the solution of every chain found
anywhere in the run (the rich pool), through the 4 x 8 panel at the 14 RBG centres; first pass (plus the third pass
where traced); the diffuse pass is left out (not tracked).

interp mode, per link and anchor spacing ds (ms), between anchors a and b, at the evaluation ticks inside:
  untracked      launched paths at the anchors, paired by rtlib.interp.match (the WT1A method), Hermite
  local          chains launched at a or b, solved at both; paired by identity, Hermite
  w1             chains launched at a - ds, a, b, b + ds
  episode        chains launched at any anchor of the run
  rich           all chains (bound: interpolation error alone)
  episode_lin    as episode, delays linear
  d<D>           chains launched at any multiple of D ms (discovery spacing D > ds), anchors every ds
Per configuration: NMSE per instant (median, p95, max), the power share of reference paths missing from the pool
(pool miss), and of paths valid at only one anchor (events).
flicker mode (snapshots 0, 1, 10, 130 ms): per link, panel correlation between 0 ms and each later snapshot, launched
against tracked (rich pool), and the power share of paths valid at only one of the two.
Usage (from the site folder, server with CUDA): python -s $RTFLOW/tools/track_analyse.py interp|flicker <run_dir> <track_stem>
    <out.json> [--steps 10,20,50,100,200] [--disc 100,200,500] [--device cuda]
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
from rtlib.devices import ISO_V, PANEL_4x8_V  # noqa: E402
from rtlib.interp import LinkSnap, _step_ok, instant_raw, interpolate, match  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402

FC = 3.5e9
_PRB = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
FREQS = np.array([np.mean(_PRB[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])
GID = 10_000_000                     # global chain id = group * GID + chain


class Track:
    def __init__(self, stem: Path):
        z = np.load(Path(stem).with_suffix(".npz"))
        self.groups = [str(g) for g in z["groups"]]
        self.station = [g.split("_pass")[0] for g in self.groups]
        self.pas = [int(g.split("_pass")[1]) for g in self.groups]
        self.pool_ue = [z[f"pool{g}_ue"] for g in range(len(self.groups))]
        t, g, c = z["sol_tick"].astype(np.int64), z["sol_group"].astype(np.int64), z["sol_chain"].astype(np.int64)
        order = np.lexsort((c, g, t))
        self.t, self.g, self.c = t[order], g[order], c[order]
        self.gid = self.g * GID + self.c
        self.ue = np.zeros(len(self.t), np.int64)
        for gi in range(len(self.groups)):
            m = self.g == gi
            self.ue[m] = self.pool_ue[gi][self.c[m]]
        self.a = z["sol_a"][order].astype(np.complex128)
        self.tau = z["sol_tau"][order].astype(np.float64); self.fd = z["sol_fd"][order].astype(np.float64)
        self.k_t = z["sol_k_t"][order].astype(np.float64); self.k_r = z["sol_k_r"][order].astype(np.float64)
        self.ticks = np.unique(self.t)
        self.lo = np.searchsorted(self.t, self.ticks); self.hi = np.searchsorted(self.t, self.ticks, side="right")
        self.row_of_tick = {int(k): (int(l), int(h)) for k, l, h in zip(self.ticks, self.lo, self.hi)}
        uo = z["ue_orientation"]
        self.ort = {(int(r[0]), int(r[1])): r[2:5] for r in uo}
        # chains found at each snapshot tick
        self.found: dict[int, list] = {}
        for gi in range(len(self.groups)):
            ip, ft = z[f"pool{gi}_found_indptr"], z[f"pool{gi}_found_ticks"]
            cid = np.repeat(np.arange(len(ip) - 1), np.diff(ip))
            for tk in np.unique(ft):
                self.found.setdefault(int(tk), []).append(gi * GID + cid[ft == tk])
        self.found = {k: np.concatenate(v) for k, v in self.found.items()}
        self.snap_ticks = sorted(self.found)
        # aliases: a solved path kept under chain k was also produced by chain d (same solved path); it counts as in
        # a pool if any of its chains is
        al = z["alias"] if "alias" in z.files else np.zeros((0, 4), np.int64)
        self.alias = {}
        for tk, g, d, k in al:
            self.alias.setdefault((int(tk), int(g) * GID + int(k)), []).append(int(g) * GID + int(d))

    def rows(self, tick, station, ue, pool=None):
        lo, hi = self.row_of_tick[int(tick)]
        r = np.arange(lo, hi)
        st_ok = np.array([self.station[g] == station for g in range(len(self.groups))])
        r = r[st_ok[self.g[r]] & (self.ue[r] == ue)]
        if pool is not None:
            r = r[self.in_pool(tick, r, pool)]
        return r

    def in_pool(self, tick, r, pool):
        inn = np.isin(self.gid[r], pool)
        if self.alias:
            for i in np.nonzero(~inn)[0]:
                al = self.alias.get((int(tick), int(self.gid[r[i]])))
                if al is not None and np.isin(al, pool).any():
                    inn[i] = True
        return inn

    def pair(self, ta, r0, tb, r1):
        """One-to-one pairs (i0, i1) of solved paths at two ticks that share a chain (kept or alias)."""
        def chains(t, g):
            return [g] + self.alias.get((int(t), int(g)), [])
        where1 = {}
        for j, g in enumerate(self.gid[r1]):
            for c in chains(tb, g):
                where1.setdefault(c, j)
        i0, i1, used = [], [], set()
        for i, g in enumerate(self.gid[r0]):
            for c in chains(ta, g):
                j = where1.get(c)
                if j is not None and j not in used:
                    i0.append(i); i1.append(j); used.add(j)
                    break
        return np.array(i0, np.int64), np.array(i1, np.int64)

    def snap(self, tick, rows) -> LinkSnap:
        p = len(rows)
        return LinkSnap(tick * 1e-3, self.a[rows], self.tau[rows], self.k_t[rows], self.k_r[rows], self.fd[rows],
                        np.zeros((p, 1), np.uint8), np.zeros((p, 1), np.int64), None, None)

    def pool_of(self, ticks) -> np.ndarray:
        v = [self.found[t] for t in ticks if t in self.found]
        return np.unique(np.concatenate(v)) if v else np.zeros(0, np.int64)


class Synth:
    def __init__(self, run_dir: Path, station: dict, like: RawPaths, device: str):
        self.bs_ort = np.asarray(station["orientation"], float)
        self.like, self.dev = like, device

    def panel(self, paths: dict, ort, tau_ref) -> np.ndarray:
        """Panel channels [T, 14 * 32] of instantaneous paths (dict a [T, P, R, Tp], tau [T, P], k_t, k_r)."""
        T = paths["tau"].shape[0]
        if paths["tau"].shape[1] == 0:
            return np.zeros((T, 14 * 32), np.complex128)
        raw = instant_raw(paths, self.like)
        H = synthesize(raw, PANEL_4x8_V, self.bs_ort, ISO_V, FREQS, [0.0],
                       ue_orientations=np.asarray(ort, float).reshape(T, 3), tau_ref=np.full(T, tau_ref),
                       device=self.dev).cpu().numpy()[:, 0]
        return H.reshape(T, -1)


def instant(s: LinkSnap) -> dict:
    return {"a": s.a[None], "tau": s.tau[None], "k_t": s.k_t[None], "k_r": s.k_r[None]}


def nmse_db(h, ht):
    return float(10 * np.log10(np.sum(np.abs(h - ht) ** 2) / max(np.sum(np.abs(ht) ** 2), 1e-300)))


def power(s: LinkSnap):
    return (np.abs(s.a) ** 2).sum(axis=(1, 2))


def interp_mode(run_dir: Path, tr: Track, steps, discs, device, inner_ms=5, only=(), like_pass=1):
    links = [l for l in json.loads((run_dir / "links.json").read_text()) if l["tau_ref_s"] is not None]
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    ev = sorted(int(t) for t in tr.ticks)
    # dense window: the longest stretch of evaluation ticks at the finest spacing
    gaps = np.diff(ev); fine = int(gaps.min())
    best, cur = (ev[0], ev[0]), ev[0]
    for i in range(1, len(ev)):
        if ev[i] - ev[i - 1] != fine:
            cur = ev[i]
        if ev[i] - cur > best[1] - best[0]:
            best = (cur, ev[i])
    w0, w1 = best
    evset = set(ev)
    out = {"window_ms": [w0, w1], "eval_step_ms": fine, "links": {}}
    for link in links:
        st, ue = link["station"], link["ue"]
        snap0 = min(int(d.name) for d in (run_dir / "snapshots").iterdir() if (d / "DONE.json").exists())
        like = RawPaths.load(run_dir / "snapshots" / f"{snap0:07d}" / "raw" / f"{st}_pass{like_pass}")
        syn = Synth(run_dir, stations[st], like, device)
        ref_cache = {}

        def ref(t):
            if t not in ref_cache:
                s = tr.snap(t, tr.rows(t, st, ue))
                ref_cache[t] = (syn.panel(instant(s), [tr.ort[(t, ue)]], link["tau_ref_s"])[0], s)
            return ref_cache[t]
        res = {}
        launched = Run2(run_dir)
        for ds in steps:
            anchors = [t for t in range(w0, w1 + 1, ds) if t in evset]
            all_anchor_pool = tr.pool_of([t for t in tr.snap_ticks if t % ds == 0])
            configs = {"untracked": None, "local": "local", "w1": "w1", "episode": all_anchor_pool,
                       "rich": None, "episode_lin": all_anchor_pool, "episode_gate": all_anchor_pool,
                       "rich_gate": None}
            for D in discs:
                if D > ds and D % ds == 0:
                    configs[f"d{D}"] = tr.pool_of([t for t in tr.snap_ticks if t % D == 0])
            if only:
                configs = {k: v for k, v in configs.items() if k in only}
            rows_cfg = {k: {"nmse": [], "miss": [], "event": [], "pool": []} for k in configs}
            for a, b in zip(anchors[:-1], anchors[1:]):
                inner = [t for t in range(a + 1, b) if t in evset and ((t - a) % inner_ms == 0 or t == (a + b) // 2)]
                if not inner:
                    continue
                H_ref = np.stack([ref(t)[0] for t in inner])
                ort = [tr.ort[(t, ue)] for t in inner]
                times = np.array(inner) * 1e-3
                for name, spec in configs.items():
                    if name == "untracked":
                        sn0, sn1 = launched.snaps(a, st, ue), launched.snaps(b, st, ue)
                        if sn0 is None or sn1 is None:
                            continue
                        H = 0
                        for n in sn0:
                            p = interpolate(sn0[n], sn1[n], times, "hermite", FC, pairs=match(sn0[n], sn1[n], fc=FC))
                            H = H + syn.panel(p, ort, link["tau_ref_s"])
                        rows_cfg[name]["nmse"] += [nmse_db(h, ht) for h, ht in zip(H, H_ref)]
                        continue
                    if name in ("rich", "rich_gate"):
                        pool = None
                    elif isinstance(spec, str) and spec == "local":
                        pool = tr.pool_of([a, b])
                    elif isinstance(spec, str) and spec == "w1":
                        pool = tr.pool_of([a - ds, a, b, b + ds])
                    else:
                        pool = spec
                    r0, r1 = tr.rows(a, st, ue, pool), tr.rows(b, st, ue, pool)
                    s0, s1 = tr.snap(a, r0), tr.snap(b, r1)
                    i0, i1 = tr.pair(a, r0, b, r1)
                    if name in ("episode_gate", "rich_gate") and len(i0):
                        ok = np.array([_step_ok(s0.a[i], s1.a[j], np.pi / 4) for i, j in zip(i0, i1)], bool)
                        i0, i1 = i0[ok], i1[ok]
                    p = interpolate(s0, s1, times, "linear" if name == "episode_lin" else "hermite", FC, pairs=(i0, i1))
                    H = syn.panel(p, ort, link["tau_ref_s"])
                    rows_cfg[name]["nmse"] += [nmse_db(h, ht) for h, ht in zip(H, H_ref)]
                    p0, p1 = power(s0), power(s1)
                    un0 = np.setdiff1d(np.arange(s0.n), i0); un1 = np.setdiff1d(np.arange(s1.n), i1)
                    rows_cfg[name]["event"].append(max(p0[un0].sum() / max(p0.sum(), 1e-300),
                                                       p1[un1].sum() / max(p1.sum(), 1e-300)))
                    rows_cfg[name]["pool"].append(len(r0))
                    if pool is not None:
                        for t in inner:
                            sr = ref(t)[1]
                            rr = tr.rows(t, st, ue)
                            inn = tr.in_pool(t, rr, pool)
                            pw = power(sr)
                            rows_cfg[name]["miss"].append(float(pw[~inn].sum() / max(pw.sum(), 1e-300)))
            summ = {}
            for name, r in rows_cfg.items():
                e = np.array(r["nmse"])
                if not len(e):
                    continue
                summ[name] = {"n": int(len(e)), "nmse_median_db": float(np.median(e)),
                              "nmse_p95_db": float(np.percentile(e, 95)), "nmse_max_db": float(e.max())}
                if r["miss"]:
                    summ[name].update(pool_miss_median=float(np.median(r["miss"])),
                                      pool_miss_p95=float(np.percentile(r["miss"], 95)))
                if r["event"]:
                    summ[name].update(event_share_median=float(np.median(r["event"])),
                                      event_share_p95=float(np.percentile(r["event"], 95)),
                                      paths_median=float(np.median(r["pool"])))
            res[str(ds)] = summ
            print(link["id"], ds, {k: (round(v["nmse_median_db"], 1), round(v["nmse_p95_db"], 1)) for k, v in summ.items()},
                  flush=True)
        out["links"][str(link["id"])] = res
    return out


class Run2:
    """Launched first (and third) pass paths of a world run, per link (t2_interp's reading, without pass 2)."""

    def __init__(self, p: Path):
        self.p = p
        self._c = {}

    def snaps(self, tick, station, ue):
        out = {}
        for n in (1, 3):
            stem = self.p / "snapshots" / f"{tick:07d}" / "raw" / f"{station}_pass{n}"
            if not stem.with_suffix(".npz").exists():
                continue
            k = (tick, station, n)
            if k not in self._c:
                if len(self._c) > 16:
                    self._c.pop(next(iter(self._c)))
                self._c[k] = RawPaths.load(stem)
            r = self._c[k]
            ids = r.meta["ue_ids"]
            if ue not in ids:
                return None
            out[n] = LinkSnap.from_raw(r, ids.index(ue), tick * 1e-3)
        return out or None


def flicker_mode(run_dir: Path, tr: Track, device):
    links = [l for l in json.loads((run_dir / "links.json").read_text()) if l["tau_ref_s"] is not None]
    stations = {s["name"]: s for s in json.loads((run_dir / "stations.json").read_text())}
    launched = Run2(run_dir)
    t0 = tr.snap_ticks[0]
    out = {}
    for link in links:
        st, ue = link["station"], link["ue"]
        like = RawPaths.load(run_dir / "snapshots" / f"{t0:07d}" / "raw" / f"{st}_pass1")
        syn = Synth(run_dir, stations[st], like, device)

        def H_tr(t):
            return syn.panel(instant(tr.snap(t, tr.rows(t, st, ue))), [tr.ort[(t, ue)]], link["tau_ref_s"])[0]

        def H_la(t):
            sn = launched.snaps(t, st, ue)
            return syn.panel(instant(sn[1]), [tr.ort[(t, ue)]], link["tau_ref_s"])[0]
        h0t, h0l = H_tr(t0), H_la(t0)
        r0 = tr.rows(t0, st, ue)
        row = {}
        for t in tr.snap_ticks[1:]:
            h1t, h1l = H_tr(t), H_la(t)
            r1 = tr.rows(t, st, ue)
            s0, s1 = tr.snap(t0, r0), tr.snap(t, r1)
            i0, i1 = tr.pair(t0, r0, t, r1)
            p0, p1 = power(s0), power(s1)
            un = max(p0[np.setdiff1d(np.arange(s0.n), i0)].sum() / p0.sum(), p1[np.setdiff1d(np.arange(s1.n), i1)].sum() / p1.sum())
            c = lambda x, y: float(np.abs(np.vdot(x, y)) / np.linalg.norm(x) / np.linalg.norm(y))
            row[str(t)] = {"corr_launched": c(h0l, h1l), "corr_tracked": c(h0t, h1t), "tracked_unpaired_share": float(un),
                           "launched_vs_tracked_nmse_db_t0": nmse_db(h0l, h0t)}
        out[str(link["id"])] = row
    summ = {}
    for t in [str(x) for x in tr.snap_ticks[1:]]:
        v = [out[l][t] for l in out]
        summ[t] = {"corr_launched_min": min(x["corr_launched"] for x in v), "corr_tracked_min": min(x["corr_tracked"] for x in v),
                   "corr_launched_median": float(np.median([x["corr_launched"] for x in v])),
                   "corr_tracked_median": float(np.median([x["corr_tracked"] for x in v])),
                   "tracked_unpaired_share_max": max(x["tracked_unpaired_share"] for x in v)}
        print("dt", t, summ[t], flush=True)
    return {"summary": summ, "links": out}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["interp", "flicker"]); ap.add_argument("run"); ap.add_argument("track")
    ap.add_argument("out"); ap.add_argument("--steps", default="10,20,50,100,200")
    ap.add_argument("--disc", default="100,200,500"); ap.add_argument("--device", default="cuda")
    ap.add_argument("--inner-ms", type=int, default=5, help="evaluate interpolation at every N ms inside intervals")
    ap.add_argument("--like-pass", type=int, default=1, help="pass whose traced ports the solutions carry (2: diffuse)")
    ap.add_argument("--configs", default="", help="comma list of configurations to run (default all)")
    a = ap.parse_args()
    tr = Track(Path(a.track))
    if a.mode == "flicker":
        res = flicker_mode(Path(a.run), tr, a.device)
    else:
        res = interp_mode(Path(a.run), tr, [int(x) for x in a.steps.split(",")], [int(x) for x in a.disc.split(",")],
                          a.device, a.inner_ms, [c for c in a.configs.split(",") if c], a.like_pass)
    Path(a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
