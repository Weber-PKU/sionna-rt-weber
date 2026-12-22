"""Tracked world runs (format campus_rt.rt_run/4, RUN_FORMAT_4.md): writing and reading.

A run stores, per station and pass, the chain table (what each path is) and, for the first and third passes, every
1 ms solution of every chain in blocks; for the diffuse pass, the fixed scatterer set (re-solved on export) and a
coarse preview. Per-ms values are rtlib.trackstore knots at every tick, quantised and delta-coded (LESSONS 63).

    BlockWriter     collects one station's per-ms solutions of one block and writes paths/<bs>/<start>.npz
    save_chains()   chains/<bs>_pass<n>.npz from a Pool (stable object ids)
    TrackRun        reader: index files, chain tables, paths of a link at a tick, the diffuse preview
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from . import trackstore as ts

FORMAT = "campus_rt.rt_run/4"
BLOCK_FORMAT = "campus_rt.rt_run/4:paths_block/1"
PREVIEW_FORMAT = "campus_rt.rt_run/4:preview/1"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class BlockWriter:
    """Per-ms solutions of one station over one block of ticks, for several passes and links."""

    def __init__(self, station: str, start: int, stop: int):
        self.station, self.start, self.stop = station, start, stop
        self.rows = {}                         # (pass, link) -> list of dicts of arrays

    def add(self, n: int, link: np.ndarray, tick: int, sol: dict):
        """sol: chain, a, tau, fd, k_t, k_r per solved path; link: link id of each."""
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
                raise ValueError(f"block {self.station} {self.start}: pass {n} link {l} has a chain twice at one tick")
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
    out = {"format": np.array(FORMAT + ":chains/1"), "ue": arrays["ue"].astype(np.int32),
           "types": arrays["types"].astype(np.uint8), "objects": st.astype(np.int32),
           "prims": arrays["prims"].astype(np.int32), "le": np.asarray(arrays["le"]).astype(np.int64),
           "first_ms": np.array([ft[ip[j]] for j in range(n)], np.int64),
           "last_ms": np.array([ft[ip[j + 1] - 1] for j in range(n)], np.int64),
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
    """Reader of a campus_rt.rt_run/4 run folder."""

    def __init__(self, run_dir):
        self.dir = Path(run_dir)
        self.run = json.loads((self.dir / "run.json").read_text())
        if self.run.get("format") != FORMAT:
            raise ValueError(f"{self.dir}: format {self.run.get('format')}, this reader reads {FORMAT}")
        self.links = json.loads((self.dir / "links.json").read_text())
        self.stations = json.loads((self.dir / "stations.json").read_text())
        self.objects = json.loads((self.dir / "objects.json").read_text())
        self.block_ms = int(self.run["time"]["block_ms"])
        self._link = {l["id"]: l for l in self.links}
        self._cache = {}

    def chains(self, station: str, n: int) -> dict:
        key = ("chains", station, n)
        if key not in self._cache:
            z = np.load(self.dir / "chains" / f"{station}_pass{n}.npz")
            if str(z["format"]) != FORMAT + ":chains/1":
                raise ValueError(f"chain table format {z['format']}")
            self._cache[key] = {k: z[k] for k in z.files}
        return self._cache[key]

    def block(self, station: str, tick: int) -> dict:
        start = self.run["time"]["start_ms"] + (tick - self.run["time"]["start_ms"]) // self.block_ms * self.block_ms
        key = ("block", station, start)
        if key not in self._cache:
            z = np.load(self.dir / "paths" / station / f"{start:07d}.npz")     # lazy: arrays are read when asked for
            if str(z["format"]) != BLOCK_FORMAT:
                raise ValueError(f"block format {z['format']}")
            for k in [k for k in self._cache if k[0] == "block"]:                # keep one block file open
                self._cache.pop(k).close()
            self._cache[key] = z
        return self._cache[key]

    def link_store(self, link_id: int, n: int, tick: int) -> dict | None:
        """Decoded store (rtlib.trackstore form) of a link and pass for the block holding `tick`; the last few decoded
        (link, pass, block) are kept, so reading tick after tick decodes each block once."""
        l = self._link[link_id]
        start = self.run["time"]["start_ms"] + (tick - self.run["time"]["start_ms"]) // self.block_ms * self.block_ms
        key = ("store", link_id, n, start)
        if key in self._cache:
            return self._cache[key]
        st = self._link_store(link_id, n, tick)
        stores = [k for k in self._cache if k[0] == "store"]
        for k in stores[:max(0, len(stores) - 7)]:                            # keep at most 8 decoded stores
            del self._cache[k]
        self._cache[key] = st
        return st

    def _link_store(self, link_id: int, n: int, tick: int) -> dict | None:
        l = self._link[link_id]
        b = self.block(l["station"], tick)
        pre = f"p{n}_l{link_id}_"
        enc = {k[len(pre):]: b[k] for k in b.files if k.startswith(pre)}        # only this link's arrays
        if not enc:
            return None
        enc["tau_ref"] = np.array(l["tau_ref_s"])
        enc["delta"] = np.array(1)
        return ts.decode(ts.delta_decode(enc))

    def paths_at(self, link_id: int, tick: int, passes=(1, 3)) -> dict:
        """Paths of a link at a tick from the per-ms store: pass, chain, a [P, R, T], tau, fd, k_t, k_r, types,
        objects (stable ids), prims."""
        l = self._link[link_id]
        out = {k: [] for k in ("pass", "chain", "a", "tau", "fd", "k_t", "k_r", "types", "objects", "prims")}
        for n in passes:
            if not (self.dir / "chains" / f"{l['station']}_pass{n}.npz").exists():
                continue
            st = self.link_store(link_id, n, tick)
            if st is None:
                continue
            if "_order" not in st:                                 # rows by tick (chains ascending within one), once per block
                st["_order"] = np.argsort(st["kn_tick"], kind="stable")
                st["_ticks"] = st["kn_tick"][st["_order"]]
            i, j = np.searchsorted(st["_ticks"], [tick, tick + 1])
            m = st["_order"][i:j]
            ch = st["kn_chain"][m]
            tab = self.chains(l["station"], n)
            out["pass"].append(np.full(len(ch), n)); out["chain"].append(ch)
            for k, f in (("a", "kn_a"), ("tau", "kn_tau"), ("fd", "kn_fd"), ("k_t", "kn_kt"), ("k_r", "kn_kr")):
                out[k].append(st[f][m])
            for k in ("types", "objects", "prims"):
                out[k].append(tab[k][ch])
        return {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in out.items()}

    def preview(self, station: str, tick: int) -> dict:
        """Preview (strongest paths with points) at the preview tick nearest to `tick`, all passes of a station."""
        p = int(self.run["time"]["preview_ms"]); s0 = self.run["time"]["start_ms"]
        t = s0 + int(round((tick - s0) / p)) * p
        t = min(max(t, s0), self.run["time"]["stop_ms"] // p * p)
        z = np.load(self.dir / "preview" / station / f"{t:07d}.npz")
        if str(z["format"]) != PREVIEW_FORMAT:
            raise ValueError(f"preview format {z['format']}")
        return {"tick": t, **{k: z[k] for k in z.files}}
