"""Export channels and paths of a tracked run (campus_rt.rt_run/4). The only export of tracked runs: the RT viewer's
Export view runs this file, here or on a server.

The run stores every first- and third-pass path at 1 ms and, for the diffuse pass, the fixed scatterer set
(RUN_FORMAT_4.md). This tool takes the stored paths, re-solves the diffuse pass when asked ("full": GPU, sionna-rt
2.2.1+weber.3), keeps the paths the filters keep, and synthesises the channel of the requested antennas with
rtlib.synth. Everything it needs is in the run folder and in rtflow; no site folder is used.

Usage: python -s $RTFLOW/tools/track_export.py <run_dir> <request.json> <out_dir> [--test]
The request is described and checked in rtlib/exportspec.py. Writes into out_dir (docs/EXPORT_FORMAT.md):
    export.json                      what was asked, what it was resolved to, status, files, timing, warnings
    H_link<id>.npy                   layout "links": complex64 [tick, frequency, user port, station port]
    <split>.pt, <split>_meta.json    layout "dataset": H complex64 [episode, tick, user, RBG, station port]
    paths_link<id>_<tick>.npz        path tables, in parts named by their first tick
    progress.json, state.json        while running
    export.lock                      held while a process writes the folder (rtlib/exportlock.py); a second one refuses
An export that was stopped, or whose computer went down, goes on where it was: run the same command again. It loses at
most the last CHECKPOINT_S seconds of work, and gives the same files as an export that was never interrupted.
--test does a small piece of the export, writes only out_dir/test.json (what the whole would take in time and on disk,
and one channel to look at) and leaves nothing else.
"""
from __future__ import annotations

import io
import json
import os
import socket
import sys
import time

T_START = time.time()                                # the imports below are part of what an export takes
from pathlib import Path  # noqa: E402

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
BUSY = 3                                             # exit code: another process is writing this folder
LOCK = None
if __name__ == "__main__" and "--test" not in sys.argv and len(sys.argv) > 3:
    # before the slow imports, so that a folder is never seen as abandoned while its export starts
    import importlib.util
    _spec = importlib.util.spec_from_file_location("exportlock", CODE / "rtlib" / "exportlock.py")
    exportlock = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(exportlock)
    Path(sys.argv[3]).mkdir(parents=True, exist_ok=True)
    LOCK = exportlock.acquire(sys.argv[3])
    if LOCK is None:
        print(f"another process is writing {sys.argv[3]}: {exportlock.holder(sys.argv[3])}")
        sys.exit(BUSY)

import numpy as np  # noqa: E402

sys.path.insert(0, str(CODE))
sys.path.insert(0, str(CODE / "tools"))
from rtlib import exportspec as xs  # noqa: E402
from rtlib.devices import C0, ISO_VH, ArraySpec  # noqa: E402
from rtlib.paths import code_version  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402
from rtlib.trackrun import TrackRun  # noqa: E402
from track_common import Solving, diffuse_active, run_world, window  # noqa: E402

FIELDS = ("chain", "a", "tau", "fd", "k_t", "k_r", "types", "objects")
GAIN_BYTES = 2.5e8            # per-path gains held in one synthesis call
PART_BYTES = 2.5e8            # path tables held in memory before a part is written
CHECKPOINT_S = float(os.environ.get("EXPORT_CHECKPOINT_S", 20))
BATCH = 16                    # ticks per synthesis call (1 with the full diffuse pass)


def write_json(path: Path, obj):
    """Whole or not at all: a reader, or a crash, never meets half a file."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    for k in range(20):                                              # Windows: a reader may hold the old file open
        try:
            return os.replace(tmp, path)
        except PermissionError:
            time.sleep(0.05 * (k + 1))
    os.replace(tmp, path)


# ----------------------------------------------------------------------------------------------- channels of path lists
def raw_of(rows: list, T: int, meta: dict) -> RawPaths:
    """A padded RawPaths [n, 2, T, P] from per-link path lists (dicts with a [p, 2, T], tau, fd, k_t, k_r)."""
    n = len(rows); P = max([len(r["tau"]) for r in rows] + [1])
    a = np.zeros((n, 2, T, P), np.complex64); tau = np.zeros((n, P)); fd = np.zeros((n, P))
    kt = np.zeros((n, P, 3), np.float32); kr = np.zeros((n, P, 3), np.float32); valid = np.zeros((n, P), bool)
    kt[..., 2] = 1; kr[..., 2] = 1
    for i, r in enumerate(rows):
        p = len(r["tau"])
        if p:
            a[i, :, :, :p] = np.moveaxis(np.asarray(r["a"]), 0, -1)
            tau[i, :p] = r["tau"]; fd[i, :p] = r["fd"]; kt[i, :p] = r["k_t"]; kr[i, :p] = r["k_r"]; valid[i, :p] = True
    return RawPaths(a, tau, kt, kr, fd, np.zeros((n, P, 1), np.uint8), valid, meta)


def cut(rows: dict, m) -> dict:
    return rows if m is None else {k: v[m] for k, v in rows.items()}


class Synth:
    """The channel of path lists for the requested antennas: rtlib.synth in pieces of bounded memory."""

    def __init__(self, plan: xs.Plan, frequency_hz: float):
        self.p, self.fc = plan, frequency_hz

    def __call__(self, rows: list, ports: ArraySpec, traced_ort, bs_ort, ue_ort, tau_ref) -> np.ndarray:
        """H [n, F, K] of n path lists (one per link and tick)."""
        p, K = self.p, self.p.K
        out = np.zeros((len(rows), p.F, K), np.complex64)
        meta = {"frequency_hz": self.fc, "tx": {"ports": ports.to_dict(), "orientation": np.asarray(traced_ort).tolist()},
                "rx_ports": ISO_VH.to_dict()}
        pmax = max(1, int(GAIN_BYTES // (16 * K)))                        # paths per piece
        order = np.argsort([len(r["tau"]) for r in rows], kind="stable")   # similar lengths share a call: less padding
        i = 0
        while i < len(order):
            j, width = i, 0
            while j < len(order):
                w = max(width, len(rows[order[j]]["tau"]))
                if j > i and w * (j - i + 1) > pmax:
                    break
                width, j = w, j + 1
            idx = order[i:j]
            i = j
            if width == 0:
                continue
            for s in range(0, width, pmax):                                # one long list is summed in pieces
                part = [rows[k] if width <= pmax else {f: v[s:s + pmax] for f, v in rows[k].items()} for k in idx]
                h = synthesize(raw_of(part, ports.num_slants, meta), p.bs_array, bs_ort, p.ue_element, p.freqs,
                               times=(0.0,), ue_orientations=ue_ort[idx], tau_ref=tau_ref[idx], device=p.device)
                out[idx] += h[:, 0].cpu().numpy()
        return out


def strongest_layer(h: np.ndarray) -> np.ndarray:
    """One layer of a two-port user: h = u^H H per RBG and tick, u the strongest receive direction (first entry real),
    as eiw_mac's scripts/v38/gen38.py. h [..., 2, N] -> [..., N]."""
    a, c = (np.abs(h[..., 0, :]) ** 2).sum(-1), (np.abs(h[..., 1, :]) ** 2).sum(-1)
    b = (h[..., 0, :] * h[..., 1, :].conj()).sum(-1)
    lam = (a + c) / 2 + np.sqrt(((a - c) / 2) ** 2 + np.abs(b) ** 2)
    u = np.stack([b, (lam - a).astype(b.dtype)], -1)
    n = np.linalg.norm(u, axis=-1, keepdims=True)
    small = n[..., 0] <= 1e-12 * np.maximum(a + c, 1e-38)
    axis = np.stack([a >= c, a < c], -1).astype(b.dtype)
    u = np.where(small[..., None], axis, u / np.maximum(n, 1e-38))
    u = u * np.exp(-1j * np.angle(u[..., :1]))
    return np.einsum("...q,...qn->...n", u.conj(), h).astype(np.complex64)


# ----------------------------------------------------------------------------------------------- the files
def open_array(path: Path, shape, resume: bool):
    if resume:
        m = np.lib.format.open_memmap(path, mode="r+")
        if m.shape != tuple(shape) or m.dtype != np.complex64:
            raise RuntimeError(f"{path.name} does not belong to this export")
        return m
    return np.lib.format.open_memmap(path, mode="w+", dtype=np.complex64, shape=tuple(shape))


class Links:
    """Layout "links": one H_link<id>.npy per link, written tick by tick (memory-mapped, so size is no limit)."""

    def __init__(self, plan, out: Path, resume=False, state=None):
        self.files = {str(l["id"]): f"H_link{l['id']}.npy" for l in plan.links}
        self.H = {l["id"]: open_array(out / self.files[str(l["id"])], plan.shape, resume) for l in plan.links}
        self.shape = tuple(plan.shape[1:])

    def put(self, link: dict, ti: int, h: np.ndarray, v: float):
        self.H[link["id"]][ti] = h.reshape(self.shape)

    def flush(self) -> dict:
        for m in self.H.values():
            m.flush()
        return {}

    def close(self, rec: dict):
        self.flush(); self.H.clear()
        rec["files"]["H"] = self.files


class Dataset:
    """Layout "dataset": the split file and metadata that eiw_mac's eiwmac/data.py reads."""

    def __init__(self, plan, out: Path, resume=False, state=None):
        self.p, self.out = plan, out
        self.tmp = out / f"{plan.split}.H.tmp.npy"
        self.H = open_array(self.tmp, plan.shape, resume)
        E = len(plan.ticks) // plan.ticks_per_episode
        self.first = {s: i * E for i, s in enumerate(plan.users)}
        self.user = {l["id"]: k for v in plan.users.values() for k, l in enumerate(v)}
        self.speed = np.asarray(state["speed"]) if resume else np.zeros((len(plan.episodes), plan.shape[2]))

    def put(self, link: dict, ti: int, h: np.ndarray, v: float):
        e, t = divmod(ti, self.p.ticks_per_episode)
        x = h.reshape(h.shape[0], -1, self.p.bs_array.num_ports)
        if self.p.user_ports == "combined":
            x = x[:, 0] if x.shape[1] == 1 else strongest_layer(x)
        e, k = self.first[link["station"]] + e, self.user[link["id"]]
        self.H[e, t, k] = x
        self.speed[e, k] += v

    def flush(self) -> dict:
        self.H.flush()
        return {"speed": self.speed.tolist()}

    def close(self, rec: dict):
        import torch
        p = self.p
        self.H.flush()
        kmh = self.speed / p.ticks_per_episode * 3.6
        site = rec["run"]["site"]
        torch.save({"H": torch.from_numpy(self.H), "speed_kmh": torch.tensor(kmh.mean(1), dtype=torch.float32),
                    "user_speed_kmh": torch.tensor(kmh, dtype=torch.float32),
                    "scenario": torch.zeros(len(p.episodes), dtype=torch.int64), "scenarios": [site]},
                   self.out / f"{p.split}.pt")
        del self.H
        self.tmp.unlink()
        two = p.ue_element.num_slants > 1
        meta = {"scenario": site, "carrier_frequency": rec["run"]["frequency_hz"], "subcarrier_spacing": p.scs_hz,
                "num_prb": p.num_prb, "rbg_size": p.rbg_size, "num_users": p.shape[2], "bs_rows": p.bs_array.num_rows,
                "bs_cols": p.bs_array.num_cols, "num_tti": p.shape[1], "tti_s": p.step_ms * 1e-3, "num_episodes": p.shape[0],
                "axes": p.axes, "bs_array": p.bs_array.to_dict(), "ut_array": p.ue_element.to_dict(),
                "ut_combining": "strongest receive direction per RBG and tick, one layer"
                                if two and p.user_ports == "combined" else None,
                "source": "ray tracing", "run": rec["run"]["name"], "episodes": p.episodes,
                "ue_ids": {s: [l["ue"] for l in v] for s, v in p.users.items()},
                "power_scale": "none: H holds the physical path gain. No transmit power, noise or other-cell interference "
                               "is folded in (v39 files do fold them in)"}
        (self.out / f"{p.split}_meta.json").write_text(json.dumps([meta], indent=1))
        rec["files"]["H"] = {"dataset": f"{p.split}.pt", "meta": f"{p.split}_meta.json"}


class Tables:
    """Path tables: per link, arrays p<pass>_<field> with one row per path and tick, in parts of bounded size."""

    def __init__(self, out: Path, files=None):
        self.out, self.rows, self.bytes, self.files = out, {}, 0, files or {}

    def add(self, link: int, tick: int, n: int, r: dict):
        if len(r["tau"]):
            d = {"tick": np.full(len(r["tau"]), tick, np.int32), **{k: r[k] for k in FIELDS}}
            self.rows.setdefault(link, {}).setdefault(n, []).append(d)
            self.bytes += sum(v.nbytes for v in d.values())

    @staticmethod
    def arrays(passes: dict) -> dict:
        return {f"p{n}_{k}": np.concatenate([d[k] for d in ds]) for n, ds in passes.items() for k in ds[0]}

    def flush(self):
        for link, passes in self.rows.items():
            f = f"paths_link{link}_{min(d['tick'][0] for ds in passes.values() for d in ds):07d}.npz"
            np.savez_compressed(self.out / f, **self.arrays(passes))
            if f not in self.files.setdefault(str(link), []):
                self.files[str(link)].append(f)
        self.rows, self.bytes = {}, 0


# ----------------------------------------------------------------------------------------------- paths and channels of ticks
class Exporter:
    """Reads (and, for the full diffuse pass, solves) the paths of links at ticks and turns them into channels."""

    def __init__(self, R: TrackRun, plan: xs.Plan):
        self.R, self.p, self.w = R, plan, window(R.run)
        self.stations = {s["name"]: s for s in R.stations}
        self.mats = xs.material_names(R.objects)
        self.passes = [n for n in (1, 3) if R.run["pass_status"].get(f"pass{n}") == "tracked"]
        self.G = Solving(R) if plan.diffuse == "full" else None
        self.world = self.G.world if self.G is not None else run_world(R)
        self.synth = Synth(plan, R.run["frequency_hz"])
        self.ports2 = ArraySpec(1, 1, pattern="iso", polarization=plan.bs_array.polarization)
        self.by_station = {}
        for l in plan.links:
            self.by_station.setdefault(l["station"], []).append(l)
        self.batch = 1 if plan.diffuse == "full" else BATCH
        self.absent = 0

    def open(self, name: str):
        """Prepare a station: its antennas, the ports and orientations its passes were traced with, its scatterers."""
        st, p = self.stations[name], self.p
        real = np.asarray(st["orientation"], float)
        self.st, self.bs_ort = st, real if p.bs_orientation is None else p.bs_orientation
        traced = st.get("traced_orientation") or {}
        self.ports = {n: ArraySpec.from_dict(st["traced_ports"].get(f"pass{n}") or st["traced_ports"]["pass1"]) for n in (1, 2, 3)}
        self.ort = {n: np.asarray(traced.get(f"pass{n}", real if n == 2 else np.zeros(3)), float) for n in (1, 2, 3)}
        self.tab2 = None
        if p.diffuse == "full":                                      # solved for the antenna that is asked for
            tab = self.R.chains(name, 2)
            if "found_ticks" not in tab:
                raise xs.ExportError("this run keeps no discovery ticks of its scatterers (runs before 2026-12-20), so the "
                                     "full diffuse pass cannot be rebuilt; choose diffuse: preview or none")
            self.tab2, self.keep2 = tab, p.keep(tab["types"], tab["objects"], self.mats)
            self.ports[2], self.ort[2] = self.ports2, self.bs_ort

    def rows(self, links: list, t: int):
        """The users present among `links` at tick t: [(link, row in the world, {pass: paths})], and the world's arrays."""
        uid, pos, vel, ort = self.G.ue_rows(t) if self.G is not None else self.world.ue_state(t)
        row = {int(u): k for k, u in enumerate(uid)}
        here = [l for l in links if l["ue"] in row]
        self.absent += len(links) - len(here)
        diffuse = self._diffuse(t, here, [int(u) for u in uid], pos, vel)
        out = []
        for l, d in zip(here, diffuse):
            r = {n: self._stored(l["id"], t, n) for n in self.passes}
            if d is not None:
                r[2] = d
            out.append((l, row[l["ue"]], r))
        return out, pos, vel, ort

    def channels(self, links: list, ticks: list, tables: Tables | None = None, first: int = 0):
        """[(link, tick index, H [F, K] or None, speed)] of `links` at `ticks` (indices from `first` on)."""
        p, where, lists, ue_ort, tref = self.p, [], {}, [], []
        for ti, t in enumerate(ticks, first):
            found, pos, vel, ort = self.rows(links, t)
            for l, u, r in found:
                where.append((l, ti, float(np.hypot(vel[u][0], vel[u][1]))))
                ue_ort.append(ort[u] if p.ue_orientation is None else p.ue_orientation)
                tref.append(0.0 if p.tau_ref == "absolute" else
                            float(np.linalg.norm(np.asarray(self.st["position"]) - pos[u]) / C0))
                for n, x in r.items():
                    lists.setdefault(n, []).append(x)
                    if tables is not None:
                        tables.add(l["id"], t, n, x)
        if not where or not p.channels:
            return [(l, ti, None, v) for l, ti, v in where]
        H = 0
        for n, x in sorted(lists.items(), key=lambda kv: (kv[0] == 2, kv[0])):
            H = H + self.synth(x, self.ports[n], self.ort[n], self.bs_ort, np.asarray(ue_ort), np.asarray(tref))
        return [(l, ti, h, v) for (l, ti, v), h in zip(where, H)]

    def _stored(self, link: int, tick: int, n: int) -> dict:
        r = self.R.paths_at(link, tick, passes=(n,))
        if not len(r["chain"]):
            return no_paths(2)
        return cut({k: r[k] for k in FIELDS}, self.p.keep(r["types"], r["objects"], self.mats))

    def _diffuse(self, t, links, uid, pos, vel) -> list:
        """The diffuse paths of each link at tick t (None per link when the pass is left out)."""
        p, tab2 = self.p, self.tab2
        if p.diffuse == "none":
            return [None] * len(links)
        if p.diffuse == "preview":
            pv, out = self.R.preview(self.st["name"], t), []
            for l in links:
                if "p2_link" not in pv:
                    out.append(no_paths(self.ports[2].num_slants)); continue
                m = pv["p2_link"] == l["id"]
                r = {k: pv[f"p2_{k}"][m] for k in FIELDS if k != "fd"} | {"fd": np.zeros(int(m.sum()))}
                out.append(cut(r, p.keep(r["types"], r["objects"], self.mats)))
            return out
        T = self.ports2.num_slants
        ps = self.G.pose(t)
        act = diffuse_active(tab2, t, self.w) & np.isin(tab2["ue"], [l["ue"] for l in links]) & np.isin(tab2["ue"], uid)
        sel = np.nonzero(act if self.keep2 is None else act & self.keep2)[0]
        r = self.G.solve_diffuse(self.st, tab2, sel, t, ps, uid, pos, vel, self.ports2, self.bs_ort) if len(sel) else None
        if r is None or not len(r["chain"]):
            return [no_paths(T) for _ in links]
        r = {k: r[k] for k in FIELDS if k in r} | {"types": tab2["types"][r["chain"]], "objects": tab2["objects"][r["chain"]]}
        ue = tab2["ue"][r["chain"]]
        return [cut(r, ue == l["ue"]) for l in links]


def no_paths(T: int) -> dict:
    return {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, T), np.complex64), "tau": np.zeros(0), "fd": np.zeros(0),
            "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "types": np.zeros((0, 1), np.uint8),
            "objects": np.zeros((0, 1), np.int32)}


# ----------------------------------------------------------------------------------------------- the whole export
def export(R, plan, out: Path, rec: dict, save):
    """Everything in order, station by station and tick by tick, with a checkpoint every CHECKPOINT_S seconds: the files
    are flushed, then state.json says how far they are complete. What was done after a checkpoint is done again, with the
    same result, so an interrupted export ends with the files of an uninterrupted one."""
    f_state = out / "state.json"
    state = json.loads(f_state.read_text()) if f_state.exists() else None
    if state:
        rec["sessions"] = state["sessions"] + 1
        rec["resumed_at"] = state["done"]
    save()
    ex = Exporter(R, plan)
    sink = (Dataset if plan.layout == "dataset" else Links)(plan, out, bool(state), state) if plan.channels else None
    tables = Tables(out, state["tables"] if state else None) if plan.paths else None
    ex.absent = state["absent"] if state else 0
    before = state["seconds"] if state else 0.0
    total, done = len(plan.ticks) * len(plan.links), state["done"] if state else 0
    load_s, t_loop, done0 = time.time() - T_START, time.time(), done
    t_ck = t_prog = time.time()

    def checkpoint(si, i0):
        if tables is not None:
            tables.flush()
        write_json(f_state, {"station": si, "tick": i0, "done": done, "absent": ex.absent, "sessions": rec.get("sessions", 1),
                             "seconds": before + time.time() - T_START, "tables": tables.files if tables else {},
                             **(sink.flush() if sink else {})})

    for si, (name, ls) in enumerate(ex.by_station.items()):          # one station at a time: one block of the store open
        if state and si < state["station"]:
            continue
        i0 = state["tick"] if state and si == state["station"] else 0
        if i0 >= len(plan.ticks):
            continue
        ex.open(name)
        while i0 < len(plan.ticks):
            ticks = plan.ticks[i0:i0 + ex.batch]
            for l, ti, h, v in ex.channels(ls, ticks, tables, i0):
                if sink is not None:
                    sink.put(l, ti, h, v)
            i0 += len(ticks)
            done += len(ls) * len(ticks)
            now = time.time()
            if now - t_ck > CHECKPOINT_S or tables is not None and tables.bytes > PART_BYTES or i0 >= len(plan.ticks):
                checkpoint(si, i0)
                t_ck = time.time()
            if now - t_prog > 1.0 or done == total:
                t_prog = now
                write_json(out / "progress.json", {"done": done, "total": total, "elapsed_s": round(before + now - T_START, 1),
                                                   "left_s": round((now - t_loop) / max(done - done0, 1) * (total - done), 1)})
    if ex.absent:
        rec["warnings"].append(f"{ex.absent} of {total} link ticks have no user in the world; their channel is zero")
    if sink is not None:
        sink.close(rec)
    if tables is not None:
        rec["files"]["paths"] = tables.files
    n = max(done - done0, 1)
    rec["timing"] = {"load_s": round(load_s, 2), "link_tick_s": (time.time() - t_loop) / n, "link_ticks": n}
    rec["seconds"] = round(before + time.time() - T_START, 1)
    f_state.unlink(missing_ok=True); (out / "progress.json").unlink(missing_ok=True)


def trial(R, plan, out: Path):
    """What the whole export would take, from a small piece of it: up to 2 stations (the others are taken to cost
    the same), 2 of their links (all of them with the full diffuse pass, whose cost they share), one batch of ticks in the
    middle of the range. The first time through
    reads the blocks and compiles the kernels; the second is timed."""
    ex = Exporter(R, plan)
    mid = max(0, len(plan.ticks) // 2 - ex.batch // 2)
    ticks = plan.ticks[mid:mid + ex.batch]
    load = time.time() - T_START
    per, decode, size, n_size, sample = {}, [], 0, 0, None
    for name, ls in sorted(ex.by_station.items(), key=lambda kv: -len(kv[1]))[:2]:
        t0 = time.time()
        ex.open(name)
        load += time.time() - t0
        some = ls if plan.diffuse == "full" else [ls[k] for k in sorted({0, len(ls) - 1})]
        t0 = time.time()
        for l in some:
            for n in ex.passes:
                R.link_store(l["id"], n, ticks[0])
        decode.append((time.time() - t0) / len(some))                # per link and block of the store
        t0 = time.time()
        got = ex.channels(some, ticks)
        first, tables = time.time() - t0, Tables(out) if plan.paths else None
        t0 = time.time()
        got = ex.channels(some, ticks, tables)
        again = time.time() - t0
        load += max(0.0, first - again)                              # libraries and kernels, mostly at the first station
        per[name] = again / (len(some) * len(ticks))
        if tables is not None and tables.rows:
            t0 = time.time()
            for passes in tables.rows.values():
                buf = io.BytesIO(); np.savez_compressed(buf, **tables.arrays(passes)); size += buf.tell()
            n_size += len(some) * len(ticks)
            per[name] += (time.time() - t0) / (len(some) * len(ticks))
        if sample is None:
            sample = next(({"link": l["id"], "tick": plan.ticks[mid + ti], "db": np.round(
                20 * np.log10(np.maximum(np.abs(h), 1e-15)), 1).tolist()} for l, ti, h, _ in got if h is not None), None)
    write_json(out / "test.json", {"load_s": load, "link_tick_s": per, "decode_s": float(np.mean(decode)),
                                   "path_bytes": size / n_size if n_size else None, "sample": sample})


def main():
    args = [a for a in sys.argv[1:] if a != "--test"]
    run_dir, out = Path(args[0]), Path(args[2])
    spec = json.loads(Path(args[1]).read_text())
    out.mkdir(parents=True, exist_ok=True)
    R = TrackRun(run_dir)
    info = R.run
    if "--test" in sys.argv:
        try:
            return trial(R, xs.plan(info, R.links, R.stations, R.objects, spec), out)
        except xs.ExportError as e:
            sys.exit(f"cannot export: {e}")
    f_rec = out / "export.json"
    old = json.loads(f_rec.read_text()) if f_rec.exists() else {}
    if old.get("request", spec) != spec:
        sys.exit(f"{out} holds another export; give a new folder")
    if old.get("status") == "done":
        return print("already exported")
    stamp = lambda: time.strftime("%Y-%m-%d %H:%M:%S %z")
    rec = {"format": xs.FORMAT, "status": "running", "created": old.get("created") or stamp(), "request": spec,
           "run": {"name": info["name"], "path": str(run_dir), "site": info.get("site"), "format": info["format"],
                   "code_version": info.get("code_version"), "frequency_hz": info["frequency_hz"]},
           "host": socket.gethostname(), "rtflow": code_version(), "warnings": []}
    save = lambda: write_json(f_rec, rec)
    try:
        plan = xs.plan(info, R.links, R.stations, R.objects, spec)
        s = plan.summary()
        rec.update(channels=plan.channels, paths=plan.paths, layout=plan.layout, shape=plan.shape, axes=plan.axes,
                   diffuse=plan.diffuse, filters=plan.filters,
                   ticks={"start_ms": plan.ticks[0], "stop_ms": plan.ticks[-1], "step_ms": plan.step_ms, "count": len(plan.ticks)},
                   links=[{k: l[k] for k in ("id", "station", "ue")} for l in plan.links],
                   grid={"at": plan.freq, **{k: s["facts"][k] for k in ("carrier_hz", "bandwidth_hz", "num_prb", "scs_hz", "rbg_size",
                                                                        "spacing_hz")}, "freqs_hz": plan.freqs.tolist()},
                   antennas={"station": plan.bs_array.to_dict(), "ue": plan.ue_element.to_dict(), "tau_ref": plan.tau_ref,
                             "station_orientation_rad": None if plan.bs_orientation is None else plan.bs_orientation.tolist(),
                             "ue_orientation_rad": None if plan.ue_orientation is None else plan.ue_orientation.tolist(),
                             "port_order": xs.PORT_ORDER}, files={})
        export(R, plan, out, rec, save)
        import importlib.metadata as md
        rec.update(status="done", finished=stamp(), sionna_rt=md.version("sionna-rt"),
                   bytes=sum(f.stat().st_size for f in out.iterdir() if f.name != "export.lock"))
        save()
    except BaseException as e:                              # reported to whoever started it
        rec.update(status="error", error=str(e) if isinstance(e, xs.ExportError) else f"{type(e).__name__}: {e}",
                   finished=stamp())
        save()
        if isinstance(e, xs.ExportError):
            sys.exit(f"cannot export: {e}")
        raise


if __name__ == "__main__":
    main()
