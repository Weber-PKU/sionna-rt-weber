"""Trace one world (format campus_rt.rt_run/3, RUN_FORMAT_3.md): every station to every UE present, at each snapshot.

Job file (JSON):
  name, note, site, scene {version, detail, clutter, rt_dir}, library_version,
  sionna_rt (optional: the exact sionna-rt version the job must run under),
  world (rtlib.world.load_world spec), snapshots (integer ms ticks, or {start, stop, step}),
  stations (names; default every station of stations_file), stations_file (default channels/campus_pku/links_v1.json),
  pass1, pass2 (TraceConfig fields; the diffuse pass is traced at the station's real orientation with a V port and
  stored in pack format 2), pass3 (optional: TraceConfig fields with refraction on, plus transmit_entries; recorded as
  not applicable when the scene binds no object to those entries), guard (GuardConfig fields),
  deterministic (bool: Sionna's deterministic candidate generator), vertex_top {pass2: K} (default 2000).
A snapshot folder holding DONE.json is complete and skipped, so an interrupted run resumes where it stopped.
Usage (from the site folder): python -s $RTFLOW/tools/world_run.py <job.json> <run_dir>
"""
from __future__ import annotations

import hashlib
import json
import math
import platform
import shutil
import sys
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import code_version, site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
sys.path.insert(0, str(CODE / "tools"))
C = 299792458.0
FORMAT = "campus_rt.rt_run/3"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def strict(o):
    """JSON-safe copy: NaN becomes null, numpy values become Python values."""
    if isinstance(o, dict):
        return {str(k): strict(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [strict(v) for v in o]
    if isinstance(o, np.ndarray):
        return strict(o.tolist())
    if isinstance(o, (np.floating, float)):
        return None if math.isnan(float(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2]); out.mkdir(parents=True, exist_ok=True)
    import importlib.metadata as md
    have = md.version("sionna-rt")
    if job.get("sionna_rt") and have != job["sionna_rt"]:
        sys.exit(f"job {job['name']} needs sionna-rt {job['sionna_rt']}; this env has {have}")
    from stage3_run import GpuPeak
    mon = GpuPeak(); mon.start()
    t_start = time.time()

    from rtlib.devices import ISO_V, ISO_VH, PANEL_4x8_V
    from rtlib.materials import load_library
    from rtlib.rawpaths import DIFFUSE
    from rtlib.scene import load_campus, scene_xml
    from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig
    from rtlib.world import load_world, snapshot_ticks

    sc = job["scene"]
    lib_v = job.get("library_version", 1)
    scene, obj_entry = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), lib_v,
                                   rt_dir=sc.get("rt_dir", "rt"))
    world = load_world(job["world"])
    ticks = snapshot_ticks(job["snapshots"])
    st_all = json.loads((ROOT / job.get("stations_file", "channels/campus_pku/links_v1.json")).read_text())["base_stations"]
    stations = [b for b in st_all if b["name"] in (job.get("stations") or [b["name"] for b in st_all])]
    guard = GuardConfig(**job.get("guard", {}))
    det = bool(job.get("deterministic", False))
    tr1 = GuardedTracer(scene, TraceConfig(**job["pass1"]), guard, det) if job.get("pass1") else None
    tr2 = GuardedTracer(scene, TraceConfig(**job["pass2"]), guard, det) if job.get("pass2") else None
    tr3, allowed, status3 = None, None, "not_requested"
    if job.get("pass3"):
        from rtlib.transmission import object_ids
        p3 = dict(job["pass3"]); entries = p3.pop("transmit_entries")
        assert p3.get("refraction"), "the third pass traces with refraction on"
        try:
            allowed = object_ids(scene, obj_entry, entries, load_library(lib_v))
            tr3, status3 = GuardedTracer(scene, TraceConfig(**p3), guard, det), "ran"
        except ValueError as e:                      # no object of this scene may transmit: nothing to trace
            status3 = f"not_applicable: {e}"
    vtop2 = (job.get("vertex_top") or {}).get("pass2", 2000)
    agents = None
    if world.agent_parts():
        from rtlib.agents import AgentObjects
        agents = AgentObjects(scene, world.agent_parts(), load_library(lib_v), 3.5e9)

    # Sionna numbers scene objects anew at every scene load (the same scene got other ids in another process), so
    # runs store stable ids: the rank of the object's name. Resumed and parallel sessions then agree.
    names = sorted(scene.objects)
    stable = {int(scene.objects[n].object_id): k for k, n in enumerate(names)}
    lut = -np.ones(max(stable) + 1, np.int64)
    for s_id, k in stable.items():
        lut[s_id] = k

    def remap(r):
        if r.objects is not None:
            r.objects = np.where(r.objects >= 0, lut[np.clip(r.objects, 0, len(lut) - 1)], -1).astype(np.int32)
        return r

    # ---------------------------------------------------------------- index files (written once)
    ue_ids = world.ue_ids()
    ids0, pos0, _, _ = world.ue_state(ticks[0])
    p0 = dict(zip(ids0, pos0))
    links = []
    for b in stations:
        bpos = np.asarray(b["position"], float)
        for u in ue_ids:
            ref = p0.get(u)
            links.append({"id": len(links), "station": b["name"], "ue": u,
                          "tau_ref_s": None if ref is None else float(np.linalg.norm(bpos - ref) / C)})
    link_of = {(l["station"], l["ue"]): l["id"] for l in links}
    if not (out / "run.json").exists():
        src = scene_xml(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), rt_dir=sc.get("rt_dir", "rt"))
        (out / "scene").mkdir(exist_ok=True)
        shutil.copy(src, out / "scene" / "scene.xml")
        for f in src.parent.glob("*.ply"):
            shutil.copy(f, out / "scene" / f.name)
        (out / "world.json").write_text(json.dumps(strict(world.describe()), indent=1))
        (out / "links.json").write_text(json.dumps(links, indent=0))
        (out / "stations.json").write_text(json.dumps([
            {"name": b["name"], "position": b["position"], "orientation": b["orientation"],
             "azimuth_deg": math.degrees(b["orientation"][0]), "downtilt_deg": math.degrees(b["orientation"][1]),
             "panel": PANEL_4x8_V.to_dict(),
             "traced_ports": {"pass1": ISO_VH.to_dict(), "pass2": ISO_V.to_dict(),
                              **({"pass3": ISO_VH.to_dict()} if tr3 else {})}} for b in stations], indent=1))
        objs = {}
        for n, obj in scene.objects.items():
            m = obj.radio_material
            objs[str(stable[int(obj.object_id)])] = strict({"name": n, "entry": obj_entry.get(n), "material": m.name,
                                                            "dynamic": False, "agent": None, "part": None})
        if agents is not None:
            objs.update({str(stable[int(k)]): v for k, v in agents.object_table().items()})
            (out / "scene" / "agents").mkdir(exist_ok=True)
            for f in sorted({p["ply"] for p in world.agent_parts()}):
                shutil.copy(f, out / "scene" / "agents" / Path(f).name)
            (out / "world").mkdir(exist_ok=True)
            from worldgen import WORLDS
            for f in ("agents.json", "traj.npz"):
                shutil.copy(WORLDS / job["world"]["id"] / "data" / f, out / "world" / f)
        (out / "objects.json").write_text(json.dumps(objs, indent=1))
    run = {"format": FORMAT, "name": job["name"], "note": job.get("note", ""), "site": job.get("site", "campus_pku"),
           "scene": sc, "library_version": lib_v, "frequency_hz": 3.5e9,
           "world": {"kind": world.kind, "ue_orientation": job["world"].get("ue_orientation", "random"), "spec": job["world"]},
           "time": {"tick_s": 1e-3, "snapshots": ticks},
           "pass1": job.get("pass1"), "pass2": job.get("pass2"), "pass3": job.get("pass3"),
           "pass_status": {"pass1": "ran" if tr1 else "not_requested", "pass2": "ran" if tr2 else "not_requested",
                           "pass3": status3},
           "pack_format": {"pass2": 2}, "object_ids": "stable: rank of the object name", "vertex_top": {"pass1": None, "pass2": vtop2}, "deterministic": det,
           "guard": job.get("guard", {}),
           "system": {"panel": PANEL_4x8_V.to_dict(), "ue": ISO_V.to_dict(), "num_prb": 106, "scs_hz": 15e3, "rbg_size": 8},
           "stations": [b["name"] for b in stations], "ues": len(ue_ids), "links": len(links),
           "sionna_rt": have, "host": platform.node(),
           "code_version": code_version()}
    (out / "run.json").write_text(json.dumps(strict({**run, "complete": False}), indent=1))

    # ---------------------------------------------------------------- snapshots
    timing = []
    for tick in ticks:
        d = out / "snapshots" / f"{tick:07d}"
        if (d / "DONE.json").exists():
            continue
        if d.exists():
            shutil.rmtree(d)                                  # an interrupted snapshot is traced again from scratch
        (d / "raw").mkdir(parents=True)
        ids, pos, vel, ort = world.ue_state(tick)
        order = np.argsort(ids); ids = [ids[i] for i in order]; pos, vel, ort = pos[order], vel[order], ort[order]
        frames, agent_rows = {}, []
        if agents is not None:
            ps = world.pose(tick)
            agents.set_poses(ps.position, ps.yaw, ps.velocity, ps.present)
            frames = {stable[k]: v for k, v in agents.frames(ps.position, ps.yaw, ps.present).items()}
            agent_rows = [{"id": a, "present": bool(ps.present[a]), "position": ps.position[a], "yaw": ps.yaw[a],
                           "velocity": ps.velocity[a], "yaw_rate": ps.yaw_rate[a]} for a in range(len(ps.present))]
        (d / "state.json").write_text(json.dumps(strict({"tick": tick, "ues": [
            {"id": u, "position": pos[k], "velocity": vel[k], "orientation": ort[k]} for k, u in enumerate(ids)],
            "agents": agent_rows}), indent=0))
        tb = {"tick": tick}
        for b in stations:
            name, bpos, o = b["name"], b["position"], np.asarray(b["orientation"], float)
            lid = [link_of[(name, u)] for u in ids]
            # UE ports are traced upright (V/H); the antenna orientation is applied offline by rtlib.synth, which is
            # exact in every pass because the receive side is linear (LESSONS 16 concerns the transmit side only)
            extra = {"tick": tick, "link_ids": lid, "ue_ids": ids, "ue_orientations": ort.tolist()}
            if tr1:
                t0 = time.time()
                r1 = tr1.trace(bpos, np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH, rx_velocities=vel,
                               tx_name=name, meta=extra)
                remap(r1).save(d / "raw" / f"{name}_pass1")       # every path with prims, objects and points
                tb[f"{name}_pass1_s"] = round(time.time() - t0, 3)
            if tr2:
                t0 = time.time()
                r2 = tr2.trace(bpos, o, pos, tx_ports=ISO_V, rx_ports=ISO_VH, rx_velocities=vel,
                               tx_name=name, meta=extra)
                if tr1:
                    r2 = r2.masked(r2.has_type(DIFFUSE))          # pure specular chains belong to the first pass
                remap(r2).save(d / "raw" / f"{name}_pass2", vertex_top=vtop2, pack="compact", pack_version=2,
                        object_frames=frames)
                tb[f"{name}_pass2_s"] = round(time.time() - t0, 3)
            if tr3:
                from rtlib.transmission import transmitted_mask
                t0 = time.time()
                r3 = tr3.trace(bpos, np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH, rx_velocities=vel,
                               tx_name=name, meta=extra)
                keep, st = transmitted_mask(r3, allowed)
                r3 = r3.masked(keep); r3.meta["transmission"] = st
                remap(r3).save(d / "raw" / f"{name}_pass3")
                tb[f"{name}_pass3_s"] = round(time.time() - t0, 3)
        files = sorted(p for p in d.rglob("*") if p.is_file())
        (d / "DONE.json").write_text(json.dumps({"tick": tick, "timing": tb, "files": {
            str(p.relative_to(d)).replace("\\", "/"): sha256(p) for p in files}}, indent=1))
        timing.append(tb)
        print(f"tick {tick}: " + ", ".join(f"{k} {v}" for k, v in tb.items() if k != "tick"), flush=True)

    mon.stop = True
    done = all((out / "snapshots" / f"{t:07d}" / "DONE.json").exists() for t in ticks)
    (out / "run.json").write_text(json.dumps(strict({**run, "complete": done, "seconds_last_session": time.time() - t_start,
                                                     "gpu_peak_mib": mon.peak_mib,
                                                     "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}), indent=1))
    print(f"done in {time.time() - t_start:.1f}s, GPU peak {mon.peak_mib} MiB, complete={done}", flush=True)


if __name__ == "__main__":
    main()
