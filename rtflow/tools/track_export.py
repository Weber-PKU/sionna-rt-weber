"""Export channels and paths of a tracked run (campus_rt.rt_run/4). The only export of tracked runs: the RT viewer's
Export panel runs this file, here or on a server.

The run stores every first- and third-pass path at 1 ms and, for the diffuse pass, the fixed scatterer set
(RUN_FORMAT_4.md). This tool takes the stored paths, re-solves the diffuse pass when asked ("full": GPU, sionna-rt
2.2.1+weber.3), keeps the paths the filters keep, and synthesises the channel of the requested antennas with
rtlib.synth. Everything it needs is in the run folder and in rtflow; no site folder is used.

Usage: python -s $RTFLOW/tools/track_export.py <run_dir> <request.json> <out_dir>
The request is described and checked in rtlib/exportspec.py. Writes into out_dir (docs/EXPORT_FORMAT.md):
    export.json                      what was asked, what it was resolved to, status, files, warnings
    H_link<id>.npy                   layout "links": complex64 [tick, frequency, port]
    <split>.pt, <split>_meta.json    layout "dataset": H complex64 [episode, tick, user, RBG, port]
    paths_link<id>_<tick>.npz        path tables, in parts named by their first tick
    progress.json                    while running
"""
from __future__ import annotations

import json
import socket
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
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


class Links:
    """Layout "links": one H_link<id>.npy per link, written tick by tick (memory-mapped, so size is no limit)."""

    def __init__(self, plan, out: Path):
        self.files = {}
        self.H = {}
        for l in plan.links:
            f = f"H_link{l['id']}.npy"
            self.H[l["id"]] = np.lib.format.open_memmap(out / f, mode="w+", dtype=np.complex64, shape=tuple(plan.shape))
            self.files[str(l["id"])] = f

    def put(self, link: dict, ti: int, h: np.ndarray):
        self.H[link["id"]][ti] = h

    def close(self, rec: dict):
        for m in self.H.values():
            m.flush()
        self.H.clear()
        rec["files"]["H"] = self.files
        rec["axes"] = ["tick", "frequency", "port"]


class Dataset:
    """Layout "dataset": the split file and metadata that eiw_mac's eiwmac/data.py reads."""

    def __init__(self, plan, out: Path):
        self.p, self.out = plan, out
        self.tmp = out / f"{plan.split}.H.tmp.npy"
        self.H = np.lib.format.open_memmap(self.tmp, mode="w+", dtype=np.complex64, shape=tuple(plan.shape))
        E = len(plan.ticks) // plan.ticks_per_episode
        self.first = {s: i * E for i, s in enumerate(plan.users)}
        self.user = {l["id"]: k for v in plan.users.values() for k, l in enumerate(v)}
        self.speed = np.zeros((len(plan.episodes), plan.shape[2]))

    def put(self, link: dict, ti: int, h: np.ndarray):
        e, t = divmod(ti, self.p.ticks_per_episode)
        N = self.p.bs_array.num_ports
        x = h.reshape(h.shape[0], -1, N)
        self.H[self.first[link["station"]] + e, t, self.user[link["id"]]] = x[:, 0] if x.shape[1] == 1 else strongest_layer(x)

    def add_speed(self, link: dict, ti: int, v: float):
        self.speed[self.first[link["station"]] + ti // self.p.ticks_per_episode, self.user[link["id"]]] += v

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
        E, T, K, G, N = p.shape
        meta = {"scenario": site, "carrier_frequency": rec["run"]["frequency_hz"], "subcarrier_spacing": p.scs_hz,
                "num_prb": p.num_prb, "rbg_size": p.rbg_size, "num_users": K, "bs_rows": p.bs_array.num_rows,
                "bs_cols": p.bs_array.num_cols, "num_tti": T, "tti_s": p.step_ms * 1e-3, "num_episodes": E,
                "bs_array": p.bs_array.to_dict(), "ut_array": p.ue_element.to_dict(),
                "ut_combining": "strongest receive direction per RBG and tick, one layer" if p.ue_element.num_slants > 1 else None,
                "source": "ray tracing", "run": rec["run"]["name"], "episodes": p.episodes,
                "ue_ids": {s: [l["ue"] for l in v] for s, v in p.users.items()},
                "power_scale": "none: H holds the physical path gain. No transmit power, noise or other-cell interference "
                               "is folded in (v39 files do fold them in)"}
        (self.out / f"{p.split}_meta.json").write_text(json.dumps([meta], indent=1))
        rec["files"]["H"] = {"dataset": f"{p.split}.pt", "meta": f"{p.split}_meta.json"}
        rec["axes"] = ["episode", "tick", "user", "rbg", "station port"]


class Tables:
    """Path tables: per link, arrays p<pass>_<field> with one row per path and tick, in parts of bounded size."""

    def __init__(self, out: Path):
        self.out, self.rows, self.bytes, self.files = out, {}, 0, {}

    def add(self, link: int, tick: int, n: int, r: dict):
        if len(r["tau"]):
            d = {"tick": np.full(len(r["tau"]), tick, np.int32), **{k: r[k] for k in FIELDS}}
            self.rows.setdefault(link, {}).setdefault(n, []).append(d)
            self.bytes += sum(v.nbytes for v in d.values())

    def flush(self, force=False):
        if not force and self.bytes < PART_BYTES:
            return
        for link, passes in self.rows.items():
            first = min(d["tick"][0] for ds in passes.values() for d in ds)
            f = f"paths_link{link}_{first:07d}.npz"
            np.savez_compressed(self.out / f, **{f"p{n}_{k}": np.concatenate([d[k] for d in ds])
                                                 for n, ds in passes.items() for k in ds[0]})
            self.files.setdefault(str(link), []).append(f)
        self.rows, self.bytes = {}, 0


def stored_rows(R: TrackRun, link: int, tick: int, n: int, plan, mats) -> dict:
    r = R.paths_at(link, tick, passes=(n,))
    if not len(r["chain"]):
        return {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, 2), np.complex64), "tau": np.zeros(0),
                "fd": np.zeros(0), "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "types": np.zeros((0, 1), np.uint8),
                "objects": np.zeros((0, 1), np.int32)}
    return cut({k: r[k] for k in FIELDS}, plan.keep(r["types"], r["objects"], mats))


def main():
    run_dir, out = Path(sys.argv[1]), Path(sys.argv[3])
    spec = json.loads(Path(sys.argv[2]).read_text())
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    R = TrackRun(run_dir)
    info = R.run
    stamp = lambda: time.strftime("%Y-%m-%d %H:%M:%S %z")
    rec = {"format": xs.FORMAT, "status": "running", "created": stamp(), "request": spec,
           "run": {"name": info["name"], "path": str(run_dir), "site": info.get("site"), "format": info["format"],
                   "code_version": info.get("code_version"), "frequency_hz": info["frequency_hz"]},
           "host": socket.gethostname(), "rtflow": code_version(), "warnings": []}
    save = lambda: (out / "export.json").write_text(json.dumps(rec, indent=1))
    prog = out / "progress.json"
    try:
        plan = xs.plan(info, R.links, R.stations, R.objects, spec)
        rec.update(channels=plan.channels, paths=plan.paths, layout=plan.layout, shape=plan.shape, diffuse=plan.diffuse,
                   filters=plan.filters, ticks={"start_ms": plan.ticks[0], "stop_ms": plan.ticks[-1],
                                                "step_ms": plan.step_ms, "count": len(plan.ticks)},
                   links=[{k: l[k] for k in ("id", "station", "ue")} for l in plan.links],
                   grid={"at": plan.freq, "num_prb": plan.num_prb, "scs_hz": plan.scs_hz, "rbg_size": plan.rbg_size,
                         "freqs_hz": plan.freqs.tolist()},
                   antennas={"station": plan.bs_array.to_dict(), "ue": plan.ue_element.to_dict(), "tau_ref": plan.tau_ref,
                             "station_orientation_rad": None if plan.bs_orientation is None else plan.bs_orientation.tolist(),
                             "ue_orientation_rad": None if plan.ue_orientation is None else plan.ue_orientation.tolist(),
                             "port_order": xs.PORT_ORDER}, files={})
        save()
        run(R, plan, out, rec, prog, t_start)
        import importlib.metadata as md
        rec.update(status="done", finished=stamp(), seconds=round(time.time() - t_start, 1),
                   sionna_rt=md.version("sionna-rt"),
                   bytes=sum(f.stat().st_size for f in out.iterdir() if f.name != "progress.json"))
        save()
        prog.unlink(missing_ok=True)
    except BaseException as e:                              # reported to whoever started it
        rec.update(status="error", error=str(e) if isinstance(e, xs.ExportError) else f"{type(e).__name__}: {e}",
                   finished=stamp())
        save()
        if isinstance(e, xs.ExportError):
            sys.exit(f"cannot export: {e}")
        raise


def run(R: TrackRun, plan: xs.Plan, out: Path, rec: dict, prog: Path, t_start: float):
    info = R.run
    w = window(info)
    stations = {s["name"]: s for s in R.stations}
    mats = xs.material_names(R.objects)
    passes = [n for n in (1, 3) if info["pass_status"].get(f"pass{n}") == "tracked"]
    G = Solving(R) if plan.diffuse == "full" else None
    world = G.world if G is not None else run_world(R)
    synth = Synth(plan, info["frequency_hz"])
    sink = (Dataset if plan.layout == "dataset" else Links)(plan, out) if plan.channels else None
    tables = Tables(out) if plan.paths else None
    total, done, last, absent = len(plan.ticks) * len(plan.links), 0, 0.0, 0
    cross_ports = ArraySpec(1, 1, pattern="iso", polarization=plan.bs_array.polarization)

    by_st = {}
    for l in plan.links:
        by_st.setdefault(l["station"], []).append(l)
    for name, ls in by_st.items():                                  # one station at a time: one block of the store open
        st = stations[name]
        real = np.asarray(st["orientation"], float)
        bs_ort = real if plan.bs_orientation is None else plan.bs_orientation
        traced = st.get("traced_orientation") or {}
        ports = {n: ArraySpec.from_dict(st["traced_ports"].get(f"pass{n}") or st["traced_ports"]["pass1"]) for n in (1, 2, 3)}
        ort = {n: np.asarray(traced.get(f"pass{n}", real if n == 2 else np.zeros(3)), float) for n in (1, 2, 3)}
        tab2 = R.chains(name, 2) if plan.diffuse == "full" else None
        if tab2 is not None and "found_ticks" not in tab2:
            raise xs.ExportError("this run keeps no discovery ticks of its scatterers (runs before 2026-12-20), so the full "
                                 "diffuse pass cannot be rebuilt; choose diffuse: preview or none")
        if plan.diffuse == "full":                                   # solved for the antenna that is asked for
            ports[2], ort[2] = cross_ports, bs_ort
        batch = 1 if plan.diffuse == "full" else 16                  # ticks per synthesis call
        for i0 in range(0, len(plan.ticks), batch):
            ticks = plan.ticks[i0:i0 + batch]
            where, rows, ue_ort, tref = [], {n: [] for n in (*passes, 2)}, [], []
            for ti, t in enumerate(ticks, i0):
                if G is not None:
                    uid, pos, vel, uo = G.ue_rows(t)
                else:
                    uid, pos, vel, uo = world.ue_state(t)
                row = {int(u): k for k, u in enumerate(uid)}
                here = [l for l in ls if l["ue"] in row]
                absent += len(ls) - len(here)
                diff = diffuse_rows(R, G, plan, st, tab2, w, t, here, uid, pos, vel, mats, cross_ports, bs_ort)
                for k, l in enumerate(here):
                    u = row[l["ue"]]
                    where.append((l, ti))
                    ue_ort.append(uo[u] if plan.ue_orientation is None else plan.ue_orientation)
                    tref.append(0.0 if plan.tau_ref == "absolute" else
                                float(np.linalg.norm(np.asarray(st["position"]) - pos[u]) / C0))
                    for n in passes:
                        rows[n].append(stored_rows(R, l["id"], t, n, plan, mats))
                    rows[2].append(diff[k])
                    if tables is not None:
                        for n in (*passes, 2):
                            if rows[n][-1] is not None:
                                tables.add(l["id"], t, n, rows[n][-1])
                    if isinstance(sink, Dataset):
                        sink.add_speed(l, ti, float(np.hypot(vel[u][0], vel[u][1])))
            if sink is not None and where:
                H = 0
                for n, rr in rows.items():
                    if rr[0] is not None:
                        H = H + synth(rr, ports[n], ort[n], bs_ort, np.asarray(ue_ort), np.asarray(tref))
                for (l, ti), h in zip(where, H):
                    sink.put(l, ti, h)
            if tables is not None:
                tables.flush()
            done += len(ls) * len(ticks)
            if time.time() - last > 1.0:
                last = time.time()
                prog.write_text(json.dumps({"done": done, "total": total, "elapsed_s": round(last - t_start, 1)}))
    if absent:
        rec["warnings"].append(f"{absent} of {total} link ticks have no user in the world; their channel is zero")
    if sink is not None:
        sink.close(rec)
    if tables is not None:
        tables.flush(force=True)
        rec["files"]["paths"] = tables.files


def diffuse_rows(R, G, plan, st, tab2, w, t, links, uid, pos, vel, mats, tx_ports, bs_ort) -> list:
    """The diffuse paths of each link at tick t (None per link when the pass is left out)."""
    if plan.diffuse == "none":
        return [None] * len(links)
    if plan.diffuse == "preview":
        pv = R.preview(st["name"], t)
        out = []
        for l in links:
            m = pv["p2_link"] == l["id"] if "p2_link" in pv else np.zeros(0, bool)
            r = {k: pv[f"p2_{k}"][m] for k in ("chain", "a", "tau", "k_t", "k_r", "types", "objects")} if "p2_link" in pv \
                else empty_diffuse(1)
            r.setdefault("fd", np.zeros(len(r["tau"])))
            out.append(cut(r, plan.keep(r["types"], r["objects"], mats)))
        return out
    ps = G.pose(t)
    uid = [int(u) for u in uid]
    act = diffuse_active(tab2, t, w) & np.isin(tab2["ue"], [l["ue"] for l in links]) & np.isin(tab2["ue"], uid)
    if "_keep" not in tab2:                                           # the filters, once per station
        tab2["_keep"] = plan.keep(tab2["types"], tab2["objects"], mats)
    keep = tab2["_keep"]
    sel = np.nonzero(act if keep is None else act & keep)[0]
    if not len(sel):
        return [empty_diffuse(tx_ports.num_slants) for _ in links]
    r = G.solve_diffuse(st, tab2, sel, t, ps, uid, pos, vel, tx_ports, bs_ort)
    r = {k: r[k] for k in ("chain", "a", "tau", "fd", "k_t", "k_r")}
    if not len(r["chain"]):
        return [empty_diffuse(tx_ports.num_slants) for _ in links]
    r["types"], r["objects"] = tab2["types"][r["chain"]], tab2["objects"][r["chain"]]
    ue = tab2["ue"][r["chain"]]
    return [cut(r, ue == l["ue"]) for l in links]


def empty_diffuse(T: int) -> dict:
    return {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, T), np.complex64), "tau": np.zeros(0), "fd": np.zeros(0),
            "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "types": np.zeros((0, 1), np.uint8),
            "objects": np.zeros((0, 1), np.int32)}


if __name__ == "__main__":
    main()
