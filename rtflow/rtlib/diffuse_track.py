"""Diffuse-pass tracking on a fixed scatterer set (LESSONS 62): discovery from launches, and re-solving.

Every launch of a station with the same seed and number of rays hits the same scatterers on static surfaces, so the
diffuse chains found at several ticks are pooled without reweighting: one random realisation per episode. A chain is
the receiver (UE id), the interaction types, objects and triangles, the fixed points up to the last diffuse reflection
(points on agents in the agent's own frame) and the launch's sampling probabilities. Solving it again
(sionna-rt 2.2.1+weber.3, PathSolver.evaluate_chains) tests occlusion of every fixed segment and places the specular
suffix by the image method. Chains that touch an agent are used only at the launch nearest in time (another launch
hits the moving agent with other rays).

    launch_chains()   diffuse chains of one launch (Paths of the station to all UEs present)
    DiffusePool       the chains of one station, with their points, probabilities and the ticks each was found at
    solve()           solve a selection of the pool on the current scene (devices already set)
Used by tools/track_diffuse.py (tests) and tools/track_run.py (production, RUN_FORMAT_4.md).
"""
from __future__ import annotations

import hashlib

import numpy as np

from .rawpaths import DIFFUSE, NONE, RawPaths
from .track import Pool


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def launch_chains(paths, uid: list, dyn_ids: dict, pose=None) -> dict | None:
    """Diffuse chains of one launch: dict ue, types, objects (live ids, -1 none), prims, vloc [K, D, 3] (fixed points
    in object frames for agents, world frame otherwise, zero beyond the last diffuse point), probs, dyn [K], and the
    launched a, tau, fd (for the comparison with solved chains). None when no diffuse path is valid."""
    rows = paths.buffer_rows()
    if len(rows["rx"]) == 0 or "probs" not in rows:
        return None
    raw = RawPaths.from_sionna(paths)
    rx, slot = rows["rx"], rows["path"]
    ty = raw.types[rx, slot]
    keep = (ty == DIFFUSE).any(1)
    if not keep.any():
        return None
    rx, slot, ty, pr_s = rx[keep], slot[keep], ty[keep], rows["probs"][keep]
    ob = raw.objects[rx, slot].astype(np.int64); pm = raw.prims[rx, slot].astype(np.int64)
    vt = raw.vertices[rx, slot].astype(np.float64)
    D = ty.shape[1]
    vloc = vt.copy()
    if dyn_ids and pose is not None:
        for d in range(D):
            for oid, ag in dyn_ids.items():
                m = ob[:, d] == oid
                if m.any():
                    vloc[m, d] = (vt[m, d] - np.asarray(pose.position[ag])) @ rot_z(float(pose.yaw[ag]))
    # identity: the fixed points (up to the last diffuse reflection, 0.1 mm grid) and the types, objects and
    # triangles (suffix triangles keep reflections off two facets of one mesh apart; a suffix sliding over coplanar
    # triangles gives several chains that solve to one path, merged by solve()'s de-duplication)
    last = D - np.argmax((ty == DIFFUSE)[:, ::-1], 1)
    fixed = np.arange(D)[None, :] < last[:, None]
    vloc = np.where(fixed[..., None], vloc, 0.0)
    dyn = np.isin(ob, list(dyn_ids)).any(1) if dyn_ids else np.zeros(len(rx), bool)
    return {"ue": np.array([uid[i] for i in rx], np.int64), "types": ty.astype(np.uint8),
            "objects": np.where(ty == NONE, -1, ob), "prims": np.where(ty == NONE, -1, pm), "vloc": vloc,
            "probs": np.asarray(pr_s), "dyn": dyn, "a": raw.a[rx, :, :, slot],
            "tau": raw.tau[rx, slot].astype(np.float64), "fd": raw.doppler[rx, slot].astype(np.float64)}


class DiffusePool:
    """Diffuse chains of one station over all UEs, de-duplicated, with the ticks each was found at."""

    def __init__(self, depth: int):
        self.pool = Pool(depth)
        self.vloc, self.probs, self.dyn = [], [], []
        self._arr = None

    def __len__(self):
        return len(self.pool)

    def add(self, ch: dict, tick: int) -> np.ndarray:
        q = np.round(ch["vloc"] * 1e4).astype(np.int64).reshape(len(ch["ue"]), -1)
        key = np.concatenate([q, ch["dyn"][:, None].astype(np.int64)], 1)
        # stable across processes (a resumed run keeps its pool): 64-bit BLAKE2b of the key
        hq = np.array([int.from_bytes(hashlib.blake2b(r.tobytes(), digest_size=8).digest(), 'little', signed=True)
                       for r in key], np.int64)
        n0 = len(self.pool)
        idx = self.pool.add(ch["ue"], {"types": ch["types"], "objects": ch["objects"], "prims": ch["prims"], "le": hq},
                            tick)
        for k, j in enumerate(idx):
            if j >= n0 and j >= len(self.vloc):
                self.vloc.append(ch["vloc"][k].astype(np.float32)); self.probs.append(np.asarray(ch["probs"][k]))
                self.dyn.append(bool(ch["dyn"][k]))
        self._arr = None
        return idx

    @classmethod
    def from_arrays(cls, a: dict) -> "DiffusePool":
        d = cls(int(a["types"].shape[1]))
        d.pool = Pool.from_arrays(a)
        d.vloc = list(a["vloc"]); d.probs = list(a["probs"]); d.dyn = [bool(x) for x in a["dyn"]]
        return d

    def arrays(self) -> dict:
        if self._arr is None:
            a = self.pool.arrays()
            n = len(self.pool)
            a["vloc"] = np.stack(self.vloc) if n else np.zeros((0, self.pool.depth, 3), np.float32)
            a["probs"] = np.stack(self.probs) if n else np.zeros((0,), np.float32)
            a["dyn"] = np.array(self.dyn, bool)
            ip, ft = a["found_indptr"], a["found_ticks"]
            a["first_ms"] = np.array([ft[ip[j]] for j in range(n)], np.int64)
            a["last_ms"] = np.array([ft[ip[j + 1] - 1] for j in range(n)], np.int64)
            self._arr = a
        return self._arr


def solve(solver, scene, pa: dict, sel: np.ndarray, rx_index: np.ndarray, samples_per_src: int, *, dyn_ids: dict,
          pose=None, points: bool = False) -> dict:
    """Solve pool chains `sel` (receiver rows rx_index) on the current scene. Returns chain, a, tau, fd, k_t, k_r
    (and points) per solved path, one per distinct path (lowest chain index kept)."""
    sel = np.asarray(sel, np.int64)
    empty = {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, 1), np.complex64), "tau": np.zeros(0),
             "fd": np.zeros(0), "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "duplicates": 0}
    if len(sel) == 0:
        return empty
    vw = pa["vloc"][sel].astype(np.float64).copy()
    if dyn_ids and pose is not None:
        obs = pa["objects"][sel]
        dyn = np.fromiter(dyn_ids.keys(), np.int64, len(dyn_ids))
        for d in range(vw.shape[1]):
            o = obs[:, d].astype(np.int64)
            for oid in np.intersect1d(np.unique(o), dyn):            # only the agent objects these chains touch
                m = o == oid
                ag = dyn_ids[int(oid)]
                vw[m, d] = vw[m, d] @ rot_z(float(pose.yaw[ag])).T + np.asarray(pose.position[ag])
    types = pa["types"][sel].astype(np.uint32)
    objs = np.where(pa["objects"][sel] < 0, 0, pa["objects"][sel]).astype(np.uint32)
    prims = np.where(pa["prims"][sel] < 0, 0, pa["prims"][sel]).astype(np.uint32)
    paths = solver.evaluate_chains(scene, np.zeros(len(sel), np.uint32), np.asarray(rx_index, np.uint32), types, objs,
                                   prims, None, vw, pa["probs"][sel], samples_per_src=samples_per_src,
                                   diffraction=False, strict_objects=True)
    rows = paths.buffer_rows()
    if len(rows["rx"]) == 0:
        return empty
    raw = RawPaths.from_sionna(paths)
    rx, slot = rows["rx"], rows["path"]; chn = sel[rows["chain"]]
    # one solution per solved path (receiver, types, objects, points on a 1 mm grid; not triangles, so coplanar-slide
    # copies of one history merge): keep the lowest chain
    vkey = np.round(raw.vertices[rx, slot] * 1e3).astype(np.int64).reshape(len(rx), -1)
    K = np.concatenate([rx[:, None].astype(np.int64), raw.types[rx, slot].astype(np.int64),
                        raw.objects[rx, slot].astype(np.int64), vkey], axis=1)
    order = np.argsort(chn, kind="stable")
    _, first = np.unique(K[order], axis=0, return_index=True)          # first of each key in chain order
    kept = np.sort(order[first])
    out = {"chain": chn[kept], "a": raw.a[rx[kept], :, :, slot[kept]].astype(np.complex64),
           "tau": raw.tau[rx[kept], slot[kept]].astype(np.float64),
           "fd": raw.doppler[rx[kept], slot[kept]].astype(np.float64),
           "k_t": raw.k_t[rx[kept], slot[kept]], "k_r": raw.k_r[rx[kept], slot[kept]],
           "duplicates": int(len(rx) - len(kept))}
    if points:
        out["points"] = raw.vertices[rx[kept], slot[kept]].astype(np.float32)
    return out
