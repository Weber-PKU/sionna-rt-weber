"""Small runs with random paths, written in the real formats, for the tests of the data layer. No scene and no GPU."""
import json
import shutil
from pathlib import Path

import numpy as np

from sionna.rt.sim.data.devices import ISO_VH, ArraySpec
from sionna.rt.sim.data.formats import MOVING, PREVIEW, STILL
from sionna.rt.sim.data.rawpaths import RawPaths
from sionna.rt.sim.data.trackrun import BlockWriter, save_chains

CROSS = ArraySpec(pattern="iso", polarization="cross")
PANEL = ArraySpec(2, 4, 0.5, 0.5, "tr38901", "cross")
SYSTEM = {"panel": PANEL.to_dict(), "ue": CROSS.to_dict(), "num_prb": 20, "scs_hz": 30e3, "rbg_size": 4}
CARRIER = 3.5e9


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def random_paths(rng, shape: tuple, delay=1e-6):
    """Coefficients, delays, Doppler shifts and directions of paths, in arrays that begin with `shape`."""
    a = (rng.normal(size=(*shape, 2, 2)) + 1j * rng.normal(size=(*shape, 2, 2))) * 1e-5
    return a, delay + rng.uniform(0, 1e-6, shape), rng.normal(size=shape) * 50, unit(rng.normal(size=(*shape, 3))), unit(rng.normal(size=(*shape, 3)))


def _write(folder: Path, **files):
    folder.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        (folder / f"{name}.json").write_text(json.dumps(content))


def _station(name: str, position) -> dict:
    return {"name": name, "position": position, "orientation": [0.3, 0.1, 0.0], "azimuth_deg": 17.0, "downtilt_deg": 6.0, "panel": PANEL.to_dict(),
            "traced_ports": {"pass1": ISO_VH.to_dict(), "pass2": CROSS.to_dict()}}


def _objects() -> dict:
    return {str(k): {"name": f"wall{k}", "material": "brick_wall" if k % 2 else "window_glass"} for k in range(6)}


def still_run(folder: Path, seed: int = 0, users: int = 3, paths: int = 12) -> dict:
    """A still run with stations A and B. Returns {(station, pass): RawPaths} as written."""
    rng = np.random.default_rng(seed)
    links = [{"id": 10 * u + s, "ue": u, "station": "AB"[s], "position": [5.0 * u, 3.0, 1.5], "ue_orientation": rng.uniform(-1, 1, 3).tolist()}
             for u in range(users) for s in range(2)]
    _write(folder, run={"format": STILL, "passes": [1, 2], "name": folder.name, "site": "x", "frequency_hz": CARRIER, "system": SYSTEM,
                        "pass1": {"max_depth": 3}, "pass2": {"max_depth": 3}, "stations": ["A", "B"], "links": len(links), "complete": True},
           job={"name": folder.name, "site": "x"},
           links=links, stations=[_station("A", [0, 0, 10]), _station("B", [40, 0, 10])], objects=_objects())
    out = {}
    for s in "AB":
        for number in (1, 2):
            a, tau, fd, k_t, k_r = random_paths(rng, (users, paths))
            types = rng.integers(0, 2, (users, paths, 3)).astype(np.uint8)
            types[:, :, 0] = 2 if number == 2 else types[:, :, 0]
            valid = rng.random((users, paths)) < 0.8
            objects = np.where(types == 0, -1, rng.integers(0, 6, types.shape))
            real = [0.3, 0.1, 0.0]
            meta = {"frequency_hz": CARRIER, "rx_ports": ISO_VH.to_dict(), "rx_positions": [[5.0 * u, 3.0, 1.5] for u in range(users)],
                    "rx_orientations": [[0.0, 0.0, 0.0]] * users, "rx_velocities": [[0.0, 0.0, 0.0]] * users,
                    "tx": {"name": s, "orientation": real if number == 2 else [0.0, 0.0, 0.0], "ports": (CROSS if number == 2 else ISO_VH).to_dict()}}
            raw = RawPaths(np.where(valid[:, None, None], a.transpose(0, 2, 3, 1), 0).astype(np.complex64), np.where(valid, tau, 0).astype(np.float32),
                           k_t.astype(np.float32), k_r.astype(np.float32), np.zeros_like(fd, np.float32), types, valid, meta, None,
                           objects.astype(np.int32), rng.normal(size=(*types.shape, 3)).astype(np.float32))
            raw.save(folder / "raw" / f"{s}_pass{number}", vertex_top=5 if number == 2 else None, pack="compact" if number == 2 else None)
            out[s, number] = raw
    return out


def moving_run(folder: Path, seed: int = 0, solve_ms: float = 1, start_ms: int = 100, stop_ms: int = 119, chains: int = 12) -> dict:
    """A moving run: stations A and B, users 0 and 1 of a world of three, blocks of 10 ms, previews every 10 ms.
    Returns {(station, time in ms): (chain, a, tau, fd, k_t, k_r)} as written."""
    rng, us = np.random.default_rng(seed), int(1000 * solve_ms)
    links = [{"id": 2 * u + s, "station": "AB"[s], "ue": u, "tau_ref_s": 1e-6} for u in range(2) for s in range(2)]
    time = {"start_ms": start_ms, "stop_ms": stop_ms, "solve_ms": solve_ms, "block_ms": 10, "preview_ms": 10, "discovery_ms": 10,
            "lookahead_ms": 20, "keep_ms": 50, "diffuse_discovery_ms": 10}
    _write(folder, run={"format": MOVING, "passes": [1, 2], "name": folder.name, "site": "x", "frequency_hz": CARRIER, "system": SYSTEM, "time": time, "complete": True,
                        "stations": ["A", "B"], "ue_ids": [0, 1], "world": {"kind": "generated", "ue_orientation": "random", "spec": {"kind": "generated"}}},
           job={"name": folder.name, "site": "x"},
           links=links, stations=[_station("A", [0, 0, 10]), _station("B", [40, 0, 10])], objects=_objects())
    small_world(folder / "world")
    truth = {}
    for s in "AB":
        ue = np.arange(chains) % 2
        types = rng.integers(0, 2, (chains, 3)).astype(np.uint8)
        table = {"ue": ue, "types": types, "objects": np.where(types == 0, -1, rng.integers(0, 6, types.shape)), "prims": -np.ones((chains, 3)),
                 "le": -np.ones(chains), "found_indptr": np.arange(chains + 1), "found_ticks": np.full(chains, start_ms)}
        save_chains(folder / "chains" / f"{s}_pass1.npz", table, np.arange(6))
        shutil.copy(folder / "chains" / f"{s}_pass1.npz", folder / "chains" / f"{s}_pass2.npz")
        link = 2 * ue + "AB".index(s)
        for block in range(start_ms, stop_ms + 1, 10):
            w = BlockWriter(s, block, block + 10 - solve_ms)
            for k in range(block * 1000 // us, min((block + 10) * 1000 // us, stop_ms * 1000 // us + 1)):
                on = np.nonzero((k // (3 + np.arange(chains))) % 3 > 0)[0]                      # chains that come and go
                a, tau, fd, k_t, k_r = random_paths(rng, (len(on),))
                truth[s, k * us / 1000] = (on, a, tau, fd, k_t, k_r)
                w.add(1, link[on], k, {"chain": on, "a": a, "tau": tau, "fd": fd, "k_t": k_t, "k_r": k_r})
            w.write(folder / "paths" / s / f"{block:07d}.npz", {l["id"]: l["tau_ref_s"] for l in links})
        for t in range(start_ms, stop_ms + 1, 10):
            _preview(folder / "preview" / s / f"{t:07d}.npz", rng, t, link)
    return truth


def _preview(path: Path, rng, t: int, link):
    a, tau, _, k_t, k_r = random_paths(rng, (len(link),))
    n = len(link)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, format=np.array(PREVIEW), tick=np.array(t), p2_link=link, p2_chain=np.arange(n), p2_a=a.astype(np.complex64), p2_tau=tau,
             p2_k_t=k_t, p2_k_r=k_r, p2_points=rng.normal(size=(n, 3, 3)), p2_types=np.full((n, 3), [2, 0, 0]), p2_objects=np.full((n, 3), [1, -1, -1]))


def small_world(folder: Path):
    """Three bodies walking straight at constant speed for 200 ms, each carrying a user; the last leaves after 105 ms."""
    t = np.arange(0, 201, 10)
    speed, start = np.array([[1.0, 0.5, 0], [0, -2.0, 0], [1, 1, 0]]), np.array([[5.0, 0, 0], [10, 5, 0], [0, 0, 0]])
    yaw = np.arctan2(speed[:, 1], speed[:, 0])
    present = np.ones((len(t), 3), bool)
    present[11:, 2] = False
    _write(folder, agents={"agents": [{"id": k, "asset_id": "adult", "ue_mount_m": [0.3, 0, 1.3]} for k in range(3)],
                           "ues": [{"id": k, "agent_id": k, "ue_seed": k} for k in range(3)], "duration_ms": 200})
    np.savez(folder / "traj.npz", time_ms=t, position=start + speed * t[:, None, None] / 1000, velocity=np.tile(speed, (len(t), 1, 1)),
             yaw=np.tile(yaw, (len(t), 1)), yaw_rate=np.zeros((len(t), 3)), present=present)
