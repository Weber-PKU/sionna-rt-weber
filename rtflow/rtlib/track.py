"""Path tracking across snapshots (PATH_TRACKING.md): chains, pools and their deterministic evaluation.

A chain is the identity of a path: per depth the interaction type, the object and the primitive, plus the local edge
(0, 1, 2) of the primitive for a diffraction. Ray launching finds chains; sionna-rt 2.2.1+weber.3
(PathSolver.evaluate_chains) solves a given list of chains on the scene as it is now, with the image method and the
field calculator and without rays, so a chain is valid or not at a snapshot by geometry alone.

    LiveIds          stored object ids of a run (objects.json) -> object ids of this process, and back to names
    chains_of_raw()  the chains of every valid path of one RawPaths (one station, one pass), with checks that the
                     stored interaction points lie on the named triangles (proves the id mapping)
    Pool             per (station, pass): chains of all links, de-duplicated, with the ticks each was found at
    evaluate()       solve a pool at the current scene state; returns per-chain values for the valid chains
"""
from __future__ import annotations

import numpy as np

from .rawpaths import DIFFRACTION, NONE, SPECULAR, RawPaths

C = 299792458.0


def raw_points(raw: RawPaths, row: int) -> np.ndarray | None:
    """Interaction points [p, d, 3] of all path slots of one receiver (zeros where unknown), or None."""
    if raw.vertices is not None:
        return raw.vertices[row].astype(np.float64)
    if raw.vtx_idx is None:
        return None
    out = np.zeros((raw.num_paths, raw.types.shape[-1], 3))
    idx = raw.vtx_idx[row]
    ok = idx >= 0
    out[idx[ok]] = raw.vtx[row, ok]
    return out


class LiveIds:
    """Map the object ids stored in a run (keys of objects.json) to this process's SceneObject ids."""

    def __init__(self, scene, objects_json: dict):
        self.name_of_stored = {int(k): v["name"] for k, v in objects_json.items()}
        self.live_of_name = {n: int(o.object_id) for n, o in scene.objects.items()}
        self.name_of_live = {v: k for k, v in self.live_of_name.items()}
        missing = sorted(set(self.name_of_stored.values()) - set(self.live_of_name))
        if missing:
            raise KeyError(f"objects of the run missing from the scene: {missing[:5]}")
        lut_size = max(self.name_of_stored) + 1
        self.lut = -np.ones(lut_size, np.int64)
        for s, n in self.name_of_stored.items():
            self.lut[s] = self.live_of_name[n]

    def live(self, stored: np.ndarray) -> np.ndarray:
        s = np.asarray(stored, np.int64)
        ok = (s >= 0) & (s < len(self.lut))
        out = np.where(ok, self.lut[np.clip(s, 0, len(self.lut) - 1)], -1)
        if ((s >= 0) & (out < 0)).any():
            raise KeyError("a stored object id has no entry in objects.json")
        return out


def _mesh_ops(shapes, prims, active):
    import drjit as dr
    import mitsuba as mi
    mesh = dr.reinterpret_array(mi.MeshPtr, mi.UInt(np.asarray(shapes, np.uint32)))
    return mesh, mi.UInt(np.asarray(prims, np.uint32)), mi.Bool(np.asarray(active, bool))


def local_edges(shapes, prims, points):
    """(local edge [M], distance [M] in m) of the edge of triangle prims[m] of object shapes[m] (live ids) nearest
    to points[m]: a diffraction point lies on its edge, so this recovers the wedge from a stored path."""
    import mitsuba as mi
    m = len(prims)
    if m == 0:
        return np.zeros(0, np.int64), np.zeros(0)
    mesh, prim, act = _mesh_ops(shapes, prims, np.ones(m, bool))
    p = np.asarray(points, np.float64)
    best = np.full(m, np.inf); le = np.zeros(m, np.int64)
    for l in range(3):
        vi = mesh.edge_indices(prim, mi.UInt(l), act)
        a = mesh.vertex_position(vi.x, act); b = mesh.vertex_position(vi.y, act)
        a = np.stack([np.array(a.x), np.array(a.y), np.array(a.z)], -1).astype(np.float64)
        b = np.stack([np.array(b.x), np.array(b.y), np.array(b.z)], -1).astype(np.float64)
        ab = b - a
        u = np.clip(((p - a) * ab).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-30), 0, 1)
        d = np.linalg.norm(a + u[:, None] * ab - p, axis=-1)
        better = d < best
        best = np.where(better, d, best); le = np.where(better, l, le)
    return le, best


def plane_distance(shapes, prims, points):
    """|n . (x - v0)| [M]: distance of each point from the plane of its named triangle (live ids)."""
    m = len(prims)
    if m == 0:
        return np.zeros(0)
    mesh, prim, act = _mesh_ops(shapes, prims, np.ones(m, bool))
    f = mesh.face_indices(prim, act)
    v0 = mesh.vertex_position(f.x, act); n = mesh.face_normal(prim, act)
    v0 = np.stack([np.array(v0.x), np.array(v0.y), np.array(v0.z)], -1).astype(np.float64)
    n = np.stack([np.array(n.x), np.array(n.y), np.array(n.z)], -1).astype(np.float64)
    return np.abs(((np.asarray(points, np.float64) - v0) * n).sum(-1))


def chains_of_raw(raw: RawPaths, ids: LiveIds):
    """Chains of the valid paths of one RawPaths (one station, one pass), in the scene state of its snapshot.

    Returns dict: row [K] (receiver row), slot [K] (path slot), types [K, d] uint8, objects [K, d] live ids (-1 none),
    prims [K, d] (-1 none), le [K] (local edge, -1 without diffraction), and the check arrays
    plane_dist (specular points from their triangle planes) and edge_dist (diffraction points from their edges)."""
    rows, slots = np.nonzero(raw.valid)
    d = raw.types.shape[-1]
    types = raw.types[rows, slots].astype(np.uint8)
    objs = ids.live(raw.objects[rows, slots]) if raw.objects is not None else None
    prims = raw.prims[rows, slots].astype(np.int64)
    if objs is None:
        raise ValueError("the run stores no object ids")
    objs = np.where(types == NONE, -1, objs); prims = np.where(types == NONE, -1, prims)
    pts = np.zeros((len(rows), d, 3))
    for r in np.unique(rows):
        pr = raw_points(raw, r)
        if pr is None:
            raise ValueError("the run stores no interaction points")
        sel = rows == r
        pts[sel] = pr[slots[sel]]
    spec = types == SPECULAR
    pd = plane_distance(objs[spec], prims[spec], pts[spec])
    diff = types == DIFFRACTION
    le = -np.ones(len(rows), np.int64)
    ed = np.zeros(0)
    if diff.any():
        k, j = np.nonzero(diff)
        l, ed = local_edges(objs[k, j], prims[k, j], pts[k, j])
        le[k] = l
    return {"row": rows, "slot": slots, "types": types, "objects": objs, "prims": prims, "le": le,
            "plane_dist": pd, "edge_dist": ed}


def chain_keys(ue, types, objects, prims, le) -> list[bytes]:
    a = np.concatenate([np.asarray(ue, np.int64)[:, None], np.asarray(types, np.int64),
                        np.asarray(objects, np.int64), np.asarray(prims, np.int64),
                        np.asarray(le, np.int64)[:, None]], 1)
    return [r.tobytes() for r in a]


class Pool:
    """Chains of one (station, pass) over all links, each with the ticks it was found at."""

    def __init__(self, depth: int):
        self.depth = depth
        self.index: dict[bytes, int] = {}
        self.ue, self.types, self.objects, self.prims, self.le, self.found = [], [], [], [], [], []

    def __len__(self):
        return len(self.ue)

    def add(self, ue, ch: dict, tick: int) -> np.ndarray:
        """Add the chains of chains_of_raw (receiver rows already mapped to UE ids `ue` [K]); returns pool indices."""
        keys = chain_keys(ue, ch["types"], ch["objects"], ch["prims"], ch["le"])
        out = np.empty(len(keys), np.int64)
        for k, key in enumerate(keys):
            j = self.index.get(key)
            if j is None:
                j = len(self.ue); self.index[key] = j
                self.ue.append(int(ue[k])); self.types.append(ch["types"][k]); self.objects.append(ch["objects"][k])
                self.prims.append(ch["prims"][k]); self.le.append(int(ch["le"][k])); self.found.append([])
            if not self.found[j] or self.found[j][-1] != tick:
                self.found[j].append(int(tick))
            out[k] = j
        return out

    @classmethod
    def from_arrays(cls, a: dict) -> "Pool":
        """A pool rebuilt from arrays() (resume of a run)."""
        p = cls(int(a["types"].shape[1]))
        n = len(a["ue"]); ip, ft = a["found_indptr"], a["found_ticks"]
        p.ue = [int(x) for x in a["ue"]]; p.types = list(a["types"]); p.objects = list(a["objects"])
        p.prims = list(a["prims"]); p.le = [int(x) for x in a["le"]]
        p.found = [[int(t) for t in ft[ip[j]:ip[j + 1]]] for j in range(n)]
        keys = chain_keys(a["ue"], a["types"], a["objects"], a["prims"], a["le"])
        p.index = {k: j for j, k in enumerate(keys)}
        return p

    def arrays(self) -> dict:
        n = len(self)
        indptr = np.zeros(n + 1, np.int64)
        indptr[1:] = np.cumsum([len(f) for f in self.found])
        return {"ue": np.array(self.ue, np.int64),
                "types": np.array(self.types, np.uint8).reshape(n, self.depth),
                "objects": np.array(self.objects, np.int64).reshape(n, self.depth),
                "prims": np.array(self.prims, np.int64).reshape(n, self.depth),
                "le": np.array(self.le, np.int64),
                "found_indptr": indptr,
                "found_ticks": np.array([t for f in self.found for t in f], np.int64)}


def set_devices(scene, tx_name, tx_position, tx_orientation, rx_positions, rx_velocities, ports):
    """One transmitter and the given receivers, all with single-element `ports` (as rtlib.solver traces pass 1)."""
    import sionna.rt as rt
    for name in list(scene.transmitters):
        scene.remove(name)
    for name in list(scene.receivers):
        scene.remove(name)
    scene.tx_array = ports.to_sionna()
    scene.rx_array = ports.to_sionna()
    scene.add(rt.Transmitter(name=tx_name, position=[float(v) for v in tx_position],
                             orientation=[float(v) for v in tx_orientation]))
    for i, (p, v) in enumerate(zip(rx_positions, rx_velocities)):
        scene.add(rt.Receiver(name=f"rx{i}", position=[float(x) for x in p], orientation=[0.0, 0.0, 0.0],
                              velocity=[float(x) for x in v]))


def evaluate(solver, scene, pool_arrays: dict, chain_sel: np.ndarray, rx_index: np.ndarray, *,
             diffraction: bool = True, strict_objects: bool = True, points: bool = False) -> dict:
    """Solve the chains chain_sel of a pool on the current scene (devices already set; rx_index[k] is the receiver
    of chain chain_sel[k]). Duplicates (two chains giving the same solved path, e.g. on coplanar triangles of one
    object) keep the lowest chain index. Returns per valid chain: chain, a [K, R, T], tau, fd, k_t, k_r, out_prims."""
    pa = pool_arrays
    sel = np.asarray(chain_sel, np.int64)
    types = pa["types"][sel].astype(np.uint32)
    objs = np.where(pa["objects"][sel] < 0, 0, pa["objects"][sel]).astype(np.uint32)
    prims = np.where(pa["prims"][sel] < 0, 0, pa["prims"][sel]).astype(np.uint32)
    le = pa["le"][sel]
    paths = solver.evaluate_chains(scene, np.zeros(len(sel), np.uint32), np.asarray(rx_index, np.uint32), types,
                                   objs, prims, np.where(le < 0, 0, le), diffraction=diffraction,
                                   strict_objects=strict_objects)
    rows = paths.buffer_rows()
    if len(rows["rx"]) == 0:
        R = 2
        return {"chain": np.zeros(0, np.int64), "a": np.zeros((0, R, R), np.complex64), "tau": np.zeros(0),
                "fd": np.zeros(0), "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "out_key": [], "duplicates": 0,
                "alias": np.zeros((0, 2), np.int64)}
    raw = RawPaths.from_sionna(paths)
    rx, slot, ch = rows["rx"], rows["path"], sel[rows["chain"]]
    # Solved identity: see solved_keys (review_code_Sol)
    ty = raw.types[rx, slot]; ob = raw.objects[rx, slot]; pr = raw.prims[rx, slot]
    out_key = solved_keys(rx, ty, ob, pr, rows.get("wedge_v0"), rows.get("wedge_v1"))
    order = np.argsort(ch, kind="stable")
    seen, keep, alias = {}, [], []
    for i in order:
        if out_key[i] in seen:
            alias.append((int(ch[i]), int(ch[seen[out_key[i]]])))      # (dropped chain, kept chain)
            continue
        seen[out_key[i]] = i; keep.append(i)
    keep = np.array(keep, np.int64)
    rx, slot, ch = rx[keep], slot[keep], ch[keep]
    return {"chain": ch, "a": raw.a[rx, :, :, slot].astype(np.complex64), "tau": raw.tau[rx, slot].astype(np.float64),
            "fd": raw.doppler[rx, slot].astype(np.float64), "k_t": raw.k_t[rx, slot], "k_r": raw.k_r[rx, slot],
            "out_key": [out_key[i] for i in keep], "duplicates": int(len(rows["rx"]) - len(keep)),
            "alias": np.array(alias, np.int64).reshape(-1, 2),
            **({"points": raw.vertices[rx, slot].astype(np.float32)} if points and raw.vertices is not None else {})}


def solved_keys(rx, types, objects, prims, wedge_v0=None, wedge_v1=None) -> list[bytes]:
    """Identity of solved or launched paths: receiver, types, objects, hit triangles; at a diffraction the undirected
    edge (endpoints on a 1 mm grid; 0.1 mm split float32 copies at campus coordinates, review_code3_Neon) replaces the triangle, so the two face orders of one edge are one path and two
    edges of one triangle are two (review_code_Sol). evaluate() builds out_key with it."""
    ty = np.asarray(types, np.int64); ob = np.asarray(objects, np.int64); pr = np.asarray(prims, np.int64)
    rx = np.asarray(rx, np.int64)
    edge = np.zeros((len(rx), 6), np.int64)
    if wedge_v0 is not None:
        dif = (ty == DIFFRACTION).any(1)
        pr = np.where(ty == DIFFRACTION, -2, pr)
        e0 = np.round(np.asarray(wedge_v0) * 1e3).astype(np.int64); e1 = np.round(np.asarray(wedge_v1) * 1e3).astype(np.int64)
        first = ((e0[:, 0] < e1[:, 0]) | ((e0[:, 0] == e1[:, 0]) & ((e0[:, 1] < e1[:, 1]) |
                 ((e0[:, 1] == e1[:, 1]) & (e0[:, 2] <= e1[:, 2])))))
        lo = np.where(first[:, None], e0, e1); hi = np.where(first[:, None], e1, e0)
        edge = np.where(dif[:, None], np.concatenate([lo, hi], 1), 0)
    return [bytes(np.concatenate([[rx[i]], ty[i], ob[i], pr[i], edge[i]]).tobytes()) for i in range(len(rx))]