"""Export channels (and paths) of a tracked run (campus_rt.rt_run/4) with the full diffuse pass re-solved.

The run stores every first/third-pass path at 1 ms and, for the diffuse pass, the fixed scatterer set (RUN_FORMAT_4.md).
This script re-solves the diffuse pass from that set at each exported tick (GPU, sionna-rt 2.2.1+weber.3) and
synthesises the channel of every pass with rtlib.synth (the synthesis the RT viewer reproduces; its tests compare
the two). It runs wherever weber.3 is installed: on a server, or locally (env sionna_weber3). The RT viewer's Run panel
starts it for "full" diffuse exports; TRACK_PIPELINE.md gives the server commands.

Usage (from the site folder): python -s $RTFLOW/tools/track_export.py <run_dir> <spec.json> <out_dir>
spec (JSON, the viewer's export spec): links ("all" or ids), t0_ms, t1_ms, step_ms, freq ("rbg" | "prb"),
  diffuse ("full" | "preview" | "none"), paths (bool), settings {bs: {num_rows, num_cols, vertical_spacing,
  horizontal_spacing, pattern, polarization, orientation_deg}, ue: {pattern, polarization, orientation_deg},
  freq: {num_prb, scs_khz, rbg_size}, tau_ref: "absolute" | "los"} (null or missing: as in the run), device.
Writes into out_dir: H_link<id>.npy complex64 [T, F, K] (K: UE slant, station slant, element), paths_link<id>.npz
(first/third pass: tick, pass, chain, a [N, 2, 2], tau, fd, k_t, k_r; diffuse: d_tick, d_chain, d_a [M, 2, 1], d_tau,
d_fd, d_k_t, d_k_r), progress.json while running, export.json at the end (format campus_rt.track_export/1).
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
sys.path.insert(0, str(CODE / "tools"))
from rtlib.devices import ArraySpec  # noqa: E402
from rtlib.rawpaths import RawPaths  # noqa: E402
from rtlib.synth import synthesize  # noqa: E402
from rtlib.trackrun import TrackRun  # noqa: E402
from track_common import Solving, diffuse_active, window  # noqa: E402

C0 = 299792458.0


def prb_centres(num_prb, scs):
    return np.array([(-num_prb * 12 / 2 + 12 * p + 5.5) * scs for p in range(num_prb)])


def rbg_centres(num_prb, scs, rbg):
    prb = prb_centres(num_prb, scs)
    return np.array([np.mean(prb[g * rbg:min((g + 1) * rbg, num_prb)]) for g in range(math.ceil(num_prb / rbg))])


def raw_of(rows: list, R: int, T: int, meta: dict) -> RawPaths:
    """A padded RawPaths [n, R, T, P] from per-link path lists (dicts with a [p, R, T], tau, fd, k_t, k_r)."""
    n = len(rows); P = max([len(r["tau"]) for r in rows] + [1])
    a = np.zeros((n, R, T, P), np.complex64); tau = np.zeros((n, P)); fd = np.zeros((n, P))
    kt = np.zeros((n, P, 3), np.float32); kr = np.zeros((n, P, 3), np.float32); valid = np.zeros((n, P), bool)
    kt[..., 2] = 1; kr[..., 2] = 1
    for i, r in enumerate(rows):
        p = len(r["tau"])
        if not p:
            continue
        a[i, :, :, :p] = np.moveaxis(np.asarray(r["a"]), 0, -1)
        tau[i, :p] = r["tau"]; fd[i, :p] = r["fd"]; kt[i, :p] = r["k_t"]; kr[i, :p] = r["k_r"]; valid[i, :p] = True
    return RawPaths(a, tau, kt, kr, fd, np.zeros((n, P, 1), np.uint8), valid, meta)


def main():
    run_dir, spec_path, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    spec = json.loads(spec_path.read_text())
    out.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    R = TrackRun(run_dir)
    info = R.run; w = window(info)
    sysd = info.get("system", {})
    S = spec.get("settings") or {}
    sb, su, sf = S.get("bs") or {}, S.get("ue") or {}, S.get("freq") or {}
    panel = dict(sysd.get("panel"))
    for k in ("num_rows", "num_cols", "vertical_spacing", "horizontal_spacing", "pattern", "polarization"):
        if sb.get(k) is not None:
            panel[k] = sb[k]
    bs_array = ArraySpec.from_dict(panel)
    ue = dict(sysd.get("ue"))
    for k in ("pattern", "polarization"):
        if su.get(k) is not None:
            ue[k] = su[k]
    ue_elem = ArraySpec(1, 1, pattern=ue["pattern"], polarization=ue["polarization"])
    nprb = int(sf.get("num_prb") or sysd.get("num_prb", 106))
    scs = float(sf["scs_khz"] * 1e3) if sf.get("scs_khz") else float(sysd.get("scs_hz", 15e3))
    rbg = int(sf.get("rbg_size") or sysd.get("rbg_size", 8))
    freqs = prb_centres(nprb, scs) if spec.get("freq", "rbg") == "prb" else rbg_centres(nprb, scs, rbg)
    tau_mode = S.get("tau_ref") or "absolute"
    diffuse = spec.get("diffuse", "full")
    if diffuse not in ("full", "preview", "none"):
        sys.exit("diffuse must be full, preview or none")
    t0 = max(int(spec.get("t0_ms", w["start_ms"])), w["start_ms"]); t1 = min(int(spec.get("t1_ms", w["stop_ms"])), w["stop_ms"])
    ticks = list(range(t0, t1 + 1, max(1, int(spec.get("step_ms", 1)))))
    links = R.links if spec.get("links", "all") in ("all", None) else [R._link[int(i)] for i in spec["links"]]
    stations = {s["name"]: s for s in R.stations}
    passes = [n for n in (1, 3) if info["pass_status"].get(f"pass{n}") == "tracked"]
    device = spec.get("device", "cuda")

    G = None
    if diffuse == "full":                      # re-solving needs the scene, the agents and a solver
        G = Solving(R)
        world = G.world
    else:                                      # UE positions and orientations come from the world only
        from rtlib.world import load_world
        world = load_world(info["world"]["spec"])
    H = {l["id"]: None for l in links}
    paths = {l["id"]: {"p": [], "d": []} for l in links}
    total = len(ticks) * len(links); done = 0
    prog = out / "progress.json"

    def note(status, err=None):
        prog.write_text(json.dumps({"status": status, "done": done, "total": total, "error": err,
                                    "elapsed_s": round(time.time() - t_start, 1)}))

    note("running")
    by_st = {}
    for l in links:
        by_st.setdefault(l["station"], []).append(l)
    try:
        for st_name, ls in by_st.items():                     # station-major: one block of the store at a time
            st = stations[st_name]
            ort_real = np.asarray(st["orientation"], float)
            bs_ort = np.radians(np.asarray(sb["orientation_deg"], float)) if sb.get("orientation_deg") is not None else ort_real
            tro = st.get("traced_orientation") or {}
            traced_ort = {n: np.asarray(tro.get(f"pass{n}", ort_real if n == 2 else [0.0, 0.0, 0.0]), float) for n in (1, 2, 3)}
            ports = st["traced_ports"]
            tab2 = R.chains(st_name, 2) if diffuse == "full" else None
            if tab2 is not None and "found_ticks" not in tab2:
                raise SystemExit("this run's chain tables lack found_ticks (runs before 2026-12-20 12:00 PST): "
                                 "the solved diffuse set cannot be rebuilt; use diffuse preview or none")
            for ti, t in enumerate(ticks):
                if G is not None:
                    uid, pos, vel, ort = G.ue_rows(t)
                else:
                    u_, pos, vel, ort = world.ue_state(t)
                    uid = [int(x) for x in u_]
                row_of = {u: k for k, u in enumerate(uid)}
                ue_ort = np.stack([np.radians(np.asarray(su["orientation_deg"], float)) if su.get("orientation_deg") is not None
                                   else ort[row_of[l["ue"]]] for l in ls])
                tau_ref = np.array([0.0 if tau_mode == "absolute" else
                                    float(np.linalg.norm(np.asarray(st["position"]) - pos[row_of[l["ue"]]]) / C0) for l in ls])
                per_pass = {}
                for n in passes:
                    rows = []
                    for l in ls:
                        r = R.paths_at(l["id"], t, passes=(n,))
                        rows.append({k: r[k] for k in ("a", "tau", "fd", "k_t", "k_r")})
                        if spec.get("paths") and len(r["chain"]):
                            paths[l["id"]]["p"].append({"tick": np.full(len(r["chain"]), t), "pass": np.full(len(r["chain"]), n),
                                                         **{k: r[k] for k in ("chain", "a", "tau", "fd", "k_t", "k_r")}})
                    per_pass[n] = rows
                if diffuse != "none":
                    rows = [dict(a=np.zeros((0, 2, 1), np.complex64), tau=np.zeros(0), fd=np.zeros(0), k_t=np.zeros((0, 3)),
                                 k_r=np.zeros((0, 3)), chain=np.zeros(0, np.int64)) for _ in ls]
                    if diffuse == "full":
                        ps = G.pose(t)
                        act = diffuse_active(tab2, t, w) & np.isin(tab2["ue"], [l["ue"] for l in ls]) & np.isin(tab2["ue"], uid)
                        sel = np.nonzero(act)[0]
                        r = G.solve_diffuse(st, tab2, sel, t, ps, uid, pos, vel) if len(sel) else None
                        if r is not None and len(r["chain"]):
                            ue_of = tab2["ue"][r["chain"]]
                            for i, l in enumerate(ls):
                                m = ue_of == l["ue"]
                                rows[i] = {k: r[k][m] for k in ("a", "tau", "fd", "k_t", "k_r", "chain")}
                    else:
                        pv = R.preview(st_name, t)
                        if "p2_link" in pv:
                            for i, l in enumerate(ls):
                                m = pv["p2_link"] == l["id"]
                                rows[i] = {"a": pv["p2_a"][m], "tau": pv["p2_tau"][m], "fd": np.zeros(int(m.sum())),
                                           "k_t": pv["p2_k_t"][m], "k_r": pv["p2_k_r"][m], "chain": pv["p2_chain"][m]}
                    per_pass[2] = rows
                    if spec.get("paths"):
                        for i, l in enumerate(ls):
                            r = rows[i]
                            paths[l["id"]]["d"].append({"tick": np.full(len(r["tau"]), t), **{k: r[k] for k in ("chain", "a", "tau", "fd", "k_t", "k_r")}})
                Hst = None
                for n, rows in per_pass.items():
                    tx = ArraySpec.from_dict(ports.get(f"pass{n}") or ports["pass1"])
                    Rn = 2; Tn = tx.num_slants
                    meta = {"frequency_hz": info["frequency_hz"], "tx": {"ports": tx.to_dict(), "orientation": traced_ort[n].tolist()},
                            "rx_ports": ArraySpec(1, 1, 0.5, 0.5, "iso", "VH").to_dict()}
                    raw = raw_of(rows, Rn, Tn, meta)
                    h = synthesize(raw, bs_array, bs_ort, ue_elem, freqs, times=(0.0,), ue_orientations=ue_ort,
                                   tau_ref=tau_ref, device=device)[:, 0].cpu().numpy()          # [n, F, K]
                    Hst = h if Hst is None else Hst + h
                for i, l in enumerate(ls):
                    if H[l["id"]] is None:
                        H[l["id"]] = np.zeros((len(ticks),) + Hst.shape[1:], np.complex64)
                    H[l["id"]][ti] = Hst[i]
                done += len(ls)
                if ti % 10 == 0:
                    note("running")
        files = {}
        for l in links:
            np.save(out / f"H_link{l['id']}.npy", H[l["id"]])
            files[str(l["id"])] = {"H": f"H_link{l['id']}.npy"}
            if spec.get("paths"):
                p, d = paths[l["id"]]["p"], paths[l["id"]]["d"]
                arr = {}
                if p:
                    arr.update({k: np.concatenate([x[k] for x in p]) for k in p[0]})
                if d:
                    arr.update({f"d_{k}": np.concatenate([x[k] for x in d]) for k in d[0]})
                np.savez_compressed(out / f"paths_link{l['id']}.npz", **arr)
                files[str(l["id"])]["paths"] = f"paths_link{l['id']}.npz"
        import importlib.metadata as md
        meta = {"format": "campus_rt.track_export/1", "run": str(run_dir), "run_name": info["name"],
                "links": [l["id"] for l in links], "ticks_ms": ticks, "freq": spec.get("freq", "rbg"),
                "freqs_hz": freqs.tolist(), "diffuse": diffuse, "settings_asked": S,
                "resolved": {"bs_array": bs_array.to_dict(), "ue_element": ue_elem.to_dict(), "tau_ref": tau_mode,
                             "num_prb": nprb, "scs_hz": scs, "rbg_size": rbg},
                "F": int(len(freqs)), "K": int(next(iter(H.values())).shape[-1]) if H else None,
                "port_order": "UE slant major, then base-station slant, then panel element (row major), as rtlib.synth",
                "files": files, "sionna_rt": md.version("sionna-rt"), "seconds": round(time.time() - t_start, 1),
                "finished": time.strftime("%Y-%m-%d %H:%M:%S %Z")}
        (out / "export.json").write_text(json.dumps(meta, indent=1))
        note("done")
    except Exception as e:                                   # reported to whoever started it
        note("error", f"{type(e).__name__}: {e}")
        raise


if __name__ == "__main__":
    main()
