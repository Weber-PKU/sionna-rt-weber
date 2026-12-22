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
    """Chains of one (station, pass) over all links, each with the ticks it was found at. The columns are plain arrays that
    grow by doubling, so reading them for a solve (live()) copies nothing; which discovery found which chain is kept as a
    log and sorted by chain only when it is asked for (arrays())."""
    COLUMNS = {"ue": np.int64, "types": np.uint8, "objects": np.int64, "prims": np.int64, "le": np.int64, "last_ms": np.int64}

    def __init__(self, depth: int):
        self.depth, self.n = depth, 0
        self.index: dict[bytes, int] = {}
        self.col = {k: np.zeros((1024, depth) if k in ("types", "objects", "prims") else 1024, d) for k, d in self.COLUMNS.items()}
        self.log_chain, self.log_tick = [], []

    def __len__(self):
        return self.n

    def _room(self, m: int):
        have = len(self.col["ue"])
        if m > have:
            size = max(m, 2 * have)
            self.col = {k: np.concatenate([v, np.zeros((size - have, *v.shape[1:]), v.dtype)]) for k, v in self.col.items()}

    def add(self, ue, ch: dict, tick: int) -> np.ndarray:
        """Add the chains of chains_of_raw (receiver rows already mapped to UE ids `ue` [K]); returns pool indices."""
        ue = np.asarray(ue, np.int64); get = self.index.get
        keys = chain_keys(ue, ch["types"], ch["objects"], ch["prims"], ch["le"])
        out = np.fromiter((get(k, -1) for k in keys), np.int64, len(keys))
        fresh = []
        for k in np.nonzero(out < 0)[0]:
            j = get(keys[k])                                  # the same chain may come twice in one launch
            if j is None:
                j = self.index[keys[k]] = self.n + len(fresh); fresh.append(k)
            out[k] = j
        if fresh:
            i, j = self.n, self.n + len(fresh)
            self._room(j)
            for c, v in (("ue", ue), ("types", ch["types"]), ("objects", ch["objects"]), ("prims", ch["prims"]), ("le", ch["le"])):
                self.col[c][i:j] = np.asarray(v)[fresh]
            self.col["last_ms"][i:j] = np.iinfo(np.int64).min
            self.n = j
        hit = np.unique(out)
        hit = hit[self.col["last_ms"][hit] != tick]
        self.col["last_ms"][hit] = tick
        self.log_chain.append(hit); self.log_tick.append(np.full(len(hit), tick, np.int64))
        return out

    def live(self) -> dict:
        """The columns a solve needs, as views: ue, types, objects, prims, le, and last_ms, the last discovery of each chain."""
        return {k: v[:self.n] for k, v in self.col.items()}

    @classmethod
    def from_arrays(cls, a: dict) -> "Pool":
        """A pool rebuilt from arrays() (resume of a run)."""
        p = cls(int(a["types"].shape[1])); n = len(a["ue"]); ip = np.asarray(a["found_indptr"], np.int64)
        p._room(n); p.n = n
        for k in ("ue", "types", "objects", "prims", "le"):
            p.col[k][:n] = a[k]
        ft = np.asarray(a["found_ticks"], np.int64)
        if n:
            p.col["last_ms"][:n] = ft[ip[1:] - 1]
        p.log_chain, p.log_tick = [np.repeat(np.arange(n), np.diff(ip))], [ft]
        c = p.live()
        p.index = {k: j for j, k in enumerate(chain_keys(c["ue"], c["types"], c["objects"], c["prims"], c["le"]))}
        return p

    def arrays(self) -> dict:
        """Everything, copied: the columns and the discoveries per chain (found_indptr, found_ticks, in time order)."""
        ch = np.concatenate(self.log_chain) if self.log_chain else np.zeros(0, np.int64)
        tk = np.concatenate(self.log_tick) if self.log_tick else np.zeros(0, np.int64)
        o = np.argsort(ch, kind="stable")
        out = {k: v.copy() for k, v in self.live().items() if k != "last_ms"}
        return {**out, "found_indptr": np.r_[0, np.cumsum(np.bincount(ch, minlength=self.n))].astype(np.int64), "found_ticks": tk[o]}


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


def set_stations(scene, stations: list, rx_positions, rx_velocities, ports):
    """As set_devices, with every station (dicts with name and position; upright) as a transmitter, in order."""
    set_devices(scene, stations[0]["name"], stations[0]["position"], np.zeros(3), rx_positions, rx_velocities, ports)
    import sionna.rt as rt
    for b in stations[1:]:
        scene.add(rt.Transmitter(name=b["name"], position=[float(v) for v in b["position"]], orientation=[0.0, 0.0, 0.0]))


def evaluate(solver, scene, pool_arrays: dict, chain_sel: np.ndarray, rx_index: np.ndarray, *,
             diffraction: bool = True, strict_objects: bool = True, points: bool = False) -> dict:
    """Solve the chains chain_sel of a pool on the current scene (devices already set; rx_index[k] is the receiver
    of chain chain_sel[k]). Duplicates (two chains giving the same solved path, e.g. on coplanar triangles of one
    object) keep the lowest chain index. Returns per valid chain: chain, a [K, R, T], tau, fd, k_t, k_r, out_key."""
    return evaluate_stations(solver, scene, [(pool_arrays, chain_sel, rx_index)], diffraction=diffraction,
                             strict_objects=strict_objects, points=points)[0]


def evaluate_stations(solver, scene, parts: list, *, diffraction: bool = True, strict_objects: bool = True,
                      points: bool = False) -> list[dict]:
    """evaluate() for several stations in one call of the engine (set_stations): parts holds (pool arrays, chain_sel,
    rx_index) per transmitter of the scene, in order. The engine's fixed cost per call is as large as solving one
    station's chains, so one call for four stations takes little longer than one for one."""
    sel = [np.asarray(c, np.int64) for _, c, _ in parts]
    tx = np.repeat(np.arange(len(parts)), [len(x) for x in sel])
    pick = lambda k: np.concatenate([p[k][x] for (p, _, _), x in zip(parts, sel)])
    types, le = pick("types").astype(np.uint32), pick("le")
    objs, prims = pick("objects"), pick("prims")
    paths = solver.evaluate_chains(scene, tx.astype(np.uint32), np.concatenate([np.asarray(r, np.uint32) for _, _, r in parts]), types,
                                   np.where(objs < 0, 0, objs).astype(np.uint32), np.where(prims < 0, 0, prims).astype(np.uint32),
                                   np.where(le < 0, 0, le), diffraction=diffraction, strict_objects=strict_objects)
    rows = paths.buffer_rows()
    if len(rows["rx"]) == 0:
        return [{"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, 2), np.complex64), "tau": np.zeros(0),
                 "fd": np.zeros(0), "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "out_key": np.zeros((0, 1), np.int64),
                 "duplicates": 0, "alias": np.zeros((0, 2), np.int64),
                 **({"points": np.zeros((0, types.shape[1], 3), np.float32)} if points else {})} for _ in parts]
    x = _solved_columns(paths, rows, points)
    ch = np.concatenate(sel)[rows["chain"]]
    K = solved_rows(rows["rx"], x["types"], x["objects"], x["prims"], rows.get("wedge_v0"), rows.get("wedge_v1"))
    return [_distinct(np.nonzero(rows["tx"] == i)[0], ch, K, x) for i in range(len(parts))]


def solve_stations(solver, scene, stations: list, tabs: list, sels: list, uid: list, pos, vel, *, pose, shade: dict | None = None,
                   diffraction: bool = True, strict_objects: bool = True, points: bool = False) -> list[dict]:
    """The chains sels[i] of tabs[i] (pool columns, live object ids) of every station at one instant; one evaluate() result
    per station. uid, pos, vel: the users there. pose(bare) puts the moving bodies in place, or out of the scene; it is
    left in place. shade: None (a body cuts every path it touches), or what rtlib.blockage needs, {touch: live object ids of
    the bodies, boxes, wavelength}: the chains that touch no body are then solved without the bodies and weakened by them."""
    from .devices import ISO_VH
    row_of = {int(u): k for k, u in enumerate(uid)}
    user = lambda tab, c: np.array([row_of[u] for u in tab["ue"][c].tolist()], np.int64)

    def run(chosen, pts):
        parts = [(tab, c, user(tab, c)) for tab, c in zip(tabs, chosen)]
        if not sum(len(c) for c in chosen):
            none = {"chain": np.zeros(0, np.int64), "a": np.zeros((0, 2, 2), np.complex64), "tau": np.zeros(0), "fd": np.zeros(0),
                    "k_t": np.zeros((0, 3)), "k_r": np.zeros((0, 3)), "alias": np.zeros((0, 2), np.int64)}
            return [{**none, **({"points": np.zeros((0, tab["types"].shape[1], 3), np.float32)} if pts else {})} for tab in tabs]
        set_stations(scene, stations, pos, vel, ISO_VH)
        return evaluate_stations(solver, scene, parts, diffraction=diffraction, strict_objects=strict_objects, points=pts)
    if shade is None:
        pose(False)
        return run(sels, points)
    from . import blockage
    on = [np.isin(tab["objects"][c], shade["touch"]).any(1) for tab, c in zip(tabs, sels)]
    ps = pose(True); here = np.nonzero(ps.present)[0]
    free = run([c[~m] for c, m in zip(sels, on)], True)
    for b, tab, r in zip(stations, tabs, free):
        if len(r["chain"]):
            pts, n = blockage.corners(np.asarray(b["position"], float), pos[user(tab, r["chain"])], r["points"], tab["types"][r["chain"]])
            f = blockage.shading(pts, n, ps.position[here], ps.yaw[here], shade["boxes"][here], shade["wavelength"])
            r["a"] = (r["a"] * f[:, None, None]).astype(np.complex64)
    pose(False)
    out = []
    for x, y in zip(free, run([c[m] for c, m in zip(sels, on)], True)):
        o = np.argsort(np.concatenate([x["chain"], y["chain"]]), kind="stable")
        out.append({**{k: np.concatenate([x[k], y[k]])[o] for k in ("chain", "a", "tau", "fd", "k_t", "k_r", "points")},
                    "alias": np.concatenate([x["alias"], y["alias"]])})
    return out


def _solved_columns(paths, rows, points: bool) -> dict:
    """The solver's tensors as one row per path, in the precision RawPaths keeps."""
    from .rawpaths import unit_from_angles
    rx, tx, p = rows["rx"], rows["tx"], rows["path"]
    link = lambda v: np.array(v)[rx, tx, p]                                                       # [rx, tx, path]
    deep = lambda v: np.moveaxis(np.array(v)[:, rx, tx, p], 0, 1)                                 # [depth, rx, tx, path, ...]
    re, im = (np.array(v)[rx, :, tx, :, p] for v in paths.a)                                       # [rx, R, tx, T, path]
    types = deep(paths.interactions).astype(np.uint8)
    out = {"a": (re + 1j * im).astype(np.complex64), "tau": link(paths.tau).astype(np.float32).astype(np.float64),
           "fd": link(paths.doppler).astype(np.float32).astype(np.float64),
           "k_t": unit_from_angles(link(paths.theta_t), link(paths.phi_t)), "k_r": unit_from_angles(link(paths.theta_r), link(paths.phi_r)),
           "types": types, "objects": np.where(types == NONE, -1, deep(paths.objects).astype(np.int64)),
           "prims": np.where(types == NONE, -1, deep(paths.primitives).astype(np.int64))}
    if points:
        out["points"] = np.where((types == NONE)[..., None], 0, deep(paths.vertices)).astype(np.float32)
    return out


def _distinct(i: np.ndarray, ch: np.ndarray, K: np.ndarray, x: dict) -> dict:
    """One solution per solved path (solved_rows) among the rows i, that of the lowest chain."""
    order = i[np.argsort(ch[i], kind="stable")]
    first, of = first_of_equal(K[order])
    again = np.nonzero(first[of] != np.arange(len(order)))[0]
    keep = order[np.sort(first)]
    return {"chain": ch[keep], **{k: x[k][keep] for k in ("a", "tau", "fd", "k_t", "k_r")}, "out_key": K[keep],
            "duplicates": int(len(again)), "alias": np.stack([ch[order[again]], ch[order[first[of[again]]]]], 1).astype(np.int64),   # (dropped, kept)
            **({"points": x["points"][keep]} if "points" in x else {})}


def first_of_equal(K: np.ndarray):
    """(index of the first row of each distinct row of K, distinct row of each row). Rows are compared by a 64-bit hash,
    then checked against the row they are said to equal; on a collision the exact comparison decides."""
    mult = np.random.default_rng(85).integers(1, 2 ** 63, K.shape[1], dtype=np.uint64) | np.uint64(1)
    with np.errstate(over="ignore"):
        h = (K.astype(np.uint64) * mult).sum(1, dtype=np.uint64)
        h ^= h >> np.uint64(29)
    _, first, of = np.unique(h, return_index=True, return_inverse=True)
    if not np.array_equal(K[first[of]], K):
        _, first, of = np.unique(K, axis=0, return_index=True, return_inverse=True)
    return first, of.reshape(-1)


def solved_keys(*a, **kw) -> list[bytes]:
    """solved_rows as one bytes object per path, for use in sets and dicts."""
    return [r.tobytes() for r in solved_rows(*a, **kw)]


def solved_rows(rx, types, objects, prims, wedge_v0=None, wedge_v1=None) -> np.ndarray:
    """Identity [N, k] of solved or launched paths: receiver, types, objects, hit triangles; at a diffraction the undirected
    edge (endpoints on a 1 mm grid; 0.1 mm split float32 copies at campus coordinates, review_code3_Neon) replaces the triangle, so the two face orders of one edge are one path and two
    edges of one triangle are two (review_code_Sol). evaluate() compares paths with it."""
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
    return np.concatenate([rx[:, None], ty, ob, pr, edge], 1)