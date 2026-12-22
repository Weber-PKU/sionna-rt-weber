"""Tracked world runs (formats campus_rt.rt_run/4 and /5, RUN_FORMAT_4.md): writing and reading.

A run stores, per station and pass, the chain table (what each path is) and, for the first and third passes, every
solution of every chain in blocks, `solve_ms` apart (rtlib.clock); for the diffuse pass, the fixed scatterer set
(re-solved on export) and a coarse preview. The solutions are rtlib.trackstore knots at every step, quantised and
delta-coded (LESSONS 63). /5 is /4 with a solving interval that may be a fraction of a ms.

    BlockWriter     collects one station's solutions of one block and writes paths/<bs>/<start>.npz
    save_chains()   chains/<bs>_pass<n>.npz from a Pool (stable object ids)
    TrackRun        reader: index files, chain tables, paths of a link at a time, the diffuse preview
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from . import clock
from . import trackstore as ts

FORMAT = "campus_rt.rt_run/5"
FORMATS = ("campus_rt.rt_run/4", FORMAT)
BLOCK_FORMAT = "campus_rt.rt_run/5:paths_block/1"
BLOCK_FORMATS = ("campus_rt.rt_run/4:paths_block/1", BLOCK_FORMAT)
CHAINS_FORMAT = "campus_rt.rt_run/4:chains/1"             # unchanged in /5
PREVIEW_FORMAT = "campus_rt.rt_run/4:preview/1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BlockWriter:
    """Solutions of one station over one block (start to stop, ms), for several passes and links."""

    def __init__(self, station: str, start: int, stop):
        self.station, self.start, self.stop = station, start, stop
        self.rows = {}                         # (pass, link) -> list of dicts of arrays

    def add(self, n: int, link: np.ndarray, tick: int, sol: dict):
        """sol: chain, a, tau, fd, k_t, k_r per solved path; link: link id of each; tick: the solving step (clock)."""
        for l in np.unique(link):
            m = link == l
            self.rows.setdefault((n, int(l)), []).append(
                {"tick": np.full(int(m.sum()), tick, np.int64), "chain": sol["chain"][m], "a": sol["a"][m],
                 "tau": sol["tau"][m], "fd": sol["fd"][m], "k_t": sol["k_t"][m], "k_r": sol["k_r"][m]})

    def write(self, path: Path, tau_ref: dict) -> dict:
        """Encode and save; returns per (pass, link) the number of rows and chains."""
        arrays = {"format": np.array(BLOCK_FORMAT), "station": np.array(self.station),
                  "start_ms": np.array(self.start), "stop_ms": np.array(self.stop)}
        info = {}
        for (n, l), parts in sorted(self.rows.items()):
            c = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
            pair = c["chain"].astype(np.int64) * (1 << 32) + c["tick"]
            if len(np.unique(pair)) != len(pair):
                raise ValueError(f"block {self.station} {self.start}: pass {n} link {l} has a chain twice at one step")
            st = ts.build(c["tick"], c["chain"], c["a"], c["tau"], c["fd"], c["k_t"], c["k_r"], knot_ms=1)
            enc = ts.delta_encode(ts.encode(st, tau_ref[l]))
            for k, v in enc.items():
                if k in ("format", "tau_ref", "meta"):
                    continue
                arrays[f"p{n}_l{l}_{k}"] = ts._narrow(v)
            info[f"p{n}_l{l}"] = {"rows": int(len(pair)), "chains": int(len(st["chain"]))}
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **arrays)
        tmp.replace(path)
        return info


def save_chains(path: Path, arrays: dict, stable_of_live: np.ndarray, extra: dict | None = None):
    """Chain table of one station and pass: ue, types, objects (stable ids), prims, le, first/last found tick and the
    number of discoveries that found it, and the discovery ticks themselves (found_indptr, found_ticks); plus `extra` arrays (diffuse: vloc, probs, dyn)."""
    ob = np.asarray(arrays["objects"], np.int64)
    st = np.where(ob >= 0, stable_of_live[np.clip(ob, 0, len(stable_of_live) - 1)], -1)
    ip, ft = arrays["found_indptr"], arrays["found_ticks"]
    n = len(arrays["ue"])
    out = {"format": np.array(CHAINS_FORMAT), "ue": arrays["ue"].astype(np.int32),
           "types": arrays["types"].astype(np.uint8), "objects": st.astype(np.int32),
           "prims": arrays["prims"].astype(np.int32), "le": np.asarray(arrays["le"]).astype(np.int64),
           "first_ms": np.asarray(ft, np.int64)[np.asarray(ip[:-1], np.int64)] if n else np.zeros(0, np.int64),
           "last_ms": np.asarray(ft, np.int64)[np.asarray(ip[1:], np.int64) - 1] if n else np.zeros(0, np.int64),
           "found_count": np.diff(ip).astype(np.int32),
           # every discovery that found each chain (CSR): with it a reader rebuilds the set solved at any tick
           "found_indptr": np.asarray(ip, np.int64), "found_ticks": np.asarray(ft, np.int32)}
    if extra:
        out.update(extra)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **out)
    tmp.replace(path)


class TrackRun:
    """Reader of a tracked run folder. Times are ms (rtlib.clock)."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.run = json.loads((self.dir / "run.json").read_text())
        if self.run.get("format") not in FORMATS:
            raise ValueError(f"{self.dir}: format {self.run.get('format')}, this reader reads {' and '.join(FORMATS)}")
        self.links = json.loads((self.dir / "links.json").read_text())
        self.stations = json.loads((self.dir / "stations.json").read_text())
        self.objects = json.loads((self.dir / "objects.json").read_text())
        self.block_ms = int(self.run["time"]["block_ms"])
        self.solve_us = clock.solve_us(self.run["time"])
        self._link = {l["id"]: l for l in self.links}
        per = {}
        for l in self.links:
            per[l["station"]] = per.get(l["station"], 0) + 1
        third = self.run.get("pass_status", {}).get("pass3") == "tracked"
        self._keep = max(per.values(), default=8) * (2 if third else 1)      # decoded stores kept: one block of a station's links
        self._cache = {}

    def chains(self, station: str, n: int) -> dict:
        key = ("chains", station, n)
        if key not in self._cache:
            z = np.load(self.dir / "chains" / f"{station}_pass{n}.npz")
            if str(z["format"]) != CHAINS_FORMAT:
                raise ValueError(f"chain table format {z['format']}")
            self._cache[key] = {k: z[k] for k in z.files}
        return self._cache[key]

    def block_start(self, t_ms) -> int:
        s0 = int(self.run["time"]["start_ms"])
        return s0 + int((t_ms - s0) // self.block_ms) * self.block_ms

    def block(self, station: str, tick) -> dict:
        start = self.block_start(tick)
        key = ("block", station, start)
        if key not in self._cache:
            z = np.load(self.dir / "paths" / station / f"{start:07d}.npz")     # lazy: arrays are read when asked for
            if str(z["format"]) not in BLOCK_FORMATS:
                raise ValueError(f"block format {z['format']}")
            for k in [k for k in list(self._cache) if k[0] == "block"]:              # keep one block file open
                self._cache.pop(k).close()
            self._cache[key] = z
        return self._cache[key]

    def link_store(self, link_id: int, n: int, tick) -> dict | None:
        """Decoded store (rtlib.trackstore form, kn_tick in solving steps) of a link and pass for the block holding the time
        `tick` (ms). Those of one station are kept, so reading on in time decodes each block once."""
        key = ("store", link_id, n, self.block_start(tick))
        if key in self._cache:
            return self._cache[key]
        st = self.decode(link_id, n, tick)
        stores = [k for k in list(self._cache) if k[0] == "store"]
        for k in stores[:max(0, len(stores) - self._keep + 1)]:
            self._cache.pop(k, None)
        self._cache[key] = st
        return st

    def prepare(self, links: list, passes, tick, threads: int = 4):
        """Decode the blocks that hold the time `tick` of several links of one station at once (link_store then finds them)."""
        todo = [(l, n) for l in links for n in passes if ("store", l, n, self.block_start(tick)) not in self._cache
                and (self.dir / "chains" / f"{self._link[l]['station']}_pass{n}.npz").exists()]
        if len(todo) > 1:
            self.block(self._link[links[0]]["station"], tick)                  # opened once, before the threads read it
            with ThreadPoolExecutor(threads) as pool:
                list(pool.map(lambda x: self.link_store(*x, tick), todo))

    def decode(self, link_id: int, n: int, tick) -> dict | None:
        """link_store without the cache, for a reader that goes through a run once: a block of a link takes 100 to 300 MB."""
        l = self._link[link_id]
        b = self.block(l["station"], tick)
        pre = f"p{n}_l{link_id}_"
        enc = {k[len(pre):]: b[k] for k in b.files if k.startswith(pre)}        # only this link's arrays
        if not enc:
            return None
        enc["tau_ref"] = np.array(l["tau_ref_s"])
        enc["delta"] = np.array(1)
        st = ts.decode(ts.delta_decode(enc))                                   # the stored values have 16 bits: single precision holds them
        return {k: v.astype(np.complex64 if v.dtype.kind == "c" else np.float32) if k in ("kn_a", "kn_fd", "kn_kt", "kn_kr") else v for k, v in st.items()}

    def paths_at(self, link_id: int, tick, passes=(1, 3)) -> dict:
        """Paths of a link at the time `tick` (ms) from the store: pass, chain, a [P, R, T], tau, fd, k_t, k_r, types,
        objects (stable ids), prims. ValueError between two solutions."""
        l, step = self._link[link_id], clock.step_of(tick, self.solve_us)
        out = {k: [] for k in ("pass", "chain", "a", "tau", "fd", "k_t", "k_r", "types", "objects", "prims")}
        for n in passes:
            if not (self.dir / "chains" / f"{l['station']}_pass{n}.npz").exists():
                continue
            st = self.link_store(link_id, n, tick)
            if st is None:
                continue
            if "_order" not in st:                                 # rows by step (chains ascending within one), once per block
                st["_order"] = np.argsort(st["kn_tick"], kind="stable")
                st["_ticks"] = st["kn_tick"][st["_order"]]
            i, j = np.searchsorted(st["_ticks"], [step, step + 1])
            m = st["_order"][i:j]
            ch = st["kn_chain"][m]
            tab = self.chains(l["station"], n)
            out["pass"].append(np.full(len(ch), n)); out["chain"].append(ch)
            for k, f in (("a", "kn_a"), ("tau", "kn_tau"), ("fd", "kn_fd"), ("k_t", "kn_kt"), ("k_r", "kn_kr")):
                out[k].append(st[f][m])
            for k in ("types", "objects", "prims"):
                out[k].append(tab[k][ch])
        return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}

    def preview(self, station: str, tick) -> dict:
        """Preview (strongest paths with points) at the preview tick nearest to `tick`, all passes of a station."""
        p = int(self.run["time"]["preview_ms"]); s0 = self.run["time"]["start_ms"]
        t = s0 + int(round((tick - s0) / p)) * p
        t = min(max(t, s0), self.run["time"]["stop_ms"] // p * p)
        if self._cache.get("preview", (None,))[0] != (station, t):
            z = np.load(self.dir / "preview" / station / f"{t:07d}.npz")
            if str(z["format"]) != PREVIEW_FORMAT:
                raise ValueError(f"preview format {z['format']}")
            self._cache["preview"] = ((station, t), {k: z[k] for k in z.files})
        return {"tick": t, **self._cache["preview"][1]}
