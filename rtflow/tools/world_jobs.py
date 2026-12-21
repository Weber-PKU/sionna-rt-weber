"""Job files of the world test round (WORLD_PLAN.md section 8) for tools/world_run.py.

Usage (from the site folder): python -s $RTFLOW/tools/world_jobs.py WT1
Writes jobs/world/<batch>/<name>.json and jobs/world/<batch>/queue.txt (one command per line, run from the site folder, e.g. ~/campus_rt
on a server with CUDA_VISIBLE_DEVICES set by the scheduler and the sionna_weber env active; outputs under
~/campus_rt_runs/world/<batch>/<name>).

Batch WT1:
  cost_N16           T1: receivers per call (1, 2, 4, 8; 4 and 8 also with large tables), 16 probes of station N
  flicker_N, _S      T2: 16 probes of a station moved at 1 m/s, snapshots at 0, 1, 10 and 130 ms (1 mm, 1 cm, 13 cm)
  ped_<walk>         T2: a UE at 1.34 m/s on each stage-5 walk for 2 s, references every 5 ms
  cyc_<walk>         T2: the same line at 6 m/s, references every 1 ms
  agents_<world>     T6 data: the scripted worlds of worldgen on a 100 ms grid plus 1 ms around the event
  shelter            T3: the glass-shelter world with all three passes, every 5 ms
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results
sys.path.insert(0, str(CODE / "tools"))

SCENE = {"version": "v04", "detail": "simple", "clutter": True, "rt_dir": "rt_t12"}
PASS1 = {"max_depth": 6, "samples_per_src": 256_000_000, "max_num_paths_per_src": 1_000_000, "los": True,
         "specular_reflection": True, "diffuse_reflection": False, "refraction": False, "diffraction": True,
         "edge_diffraction": False, "diffraction_lit_region": True, "seed": 7}
PASS2 = {"max_depth": 3, "samples_per_src": 4_000_000, "max_num_paths_per_src": 2_000_000, "los": False,
         "specular_reflection": True, "diffuse_reflection": True, "refraction": False, "diffraction": False,
         "edge_diffraction": False, "diffraction_lit_region": True, "seed": 7}
PASS3 = {"max_depth": 5, "samples_per_src": 256_000_000, "max_num_paths_per_src": 1_000_000, "los": True,
         "specular_reflection": True, "diffuse_reflection": False, "refraction": True, "diffraction": True,
         "edge_diffraction": False, "diffraction_lit_region": True, "seed": 7, "transmit_entries": ["glass_shelter"]}
BASE = {"site": "campus_pku", "scene": SCENE, "library_version": 3, "sionna_rt": "2.2.1+weber.2", "pass1": PASS1,
        "pass2": PASS2, "guard": {"batch": 1}, "deterministic": False, "vertex_top": {"pass2": 2000}}
EVENT_WINDOWS = {"person_crossing": (800, 1200), "standing_car": (1600, 2400), "cyclist_pass": (1600, 2400),
                 "car_pass": (1600, 2400)}


def clear_points(pts, rt_dir="rt_t12"):
    """True where a point keeps the stage-5 clearance from every surface (tools/make_trajectories.py)."""
    from make_trajectories import clear
    from rtlib.scene import load_campus
    scene, _ = load_campus("v04", "simple", True, 3, rt_dir=rt_dir)
    return clear(scene, np.asarray(pts, float))


def walk_tracks():
    """Pedestrian and cyclist tracks along the six stage-5 walks; corner walks centred on the loss of sight."""
    d = json.loads((ROOT / "channels/campus_pku/trajectories_v1.json").read_text())
    out = []
    for w in d["walks"]:
        s0, u = np.asarray(w["start"], float), np.asarray(w["direction"], float)
        for tag, v, step in (("ped", 1.34, 5), ("cyc", 6.0, 1)):
            back = w["los_steps"] * d["step_m"] - v * 1.0 if w["kind"] == "corner" else 0.0
            start = s0 + u * back
            out.append({"name": f"{tag}_{w['traj']}_{w['kind']}", "bs": w["bs"], "start": start,
                        "end": start + u * v * 2.0, "speed": v, "step": step})
    return out


def analysis(name):
    """WT1A: tools/t2_interp.py over the WT1 runs (flicker; interpolation at anchor steps of 25-200 ms, every 5 ms)."""
    src = ROOT / "jobs" / "world" / "WT1"
    runs = sorted(f.stem for f in src.glob("*.json"))
    cmds = []
    for r in runs:
        d = f"~/campus_rt_runs/world/WT1/{r}"; o = f"~/campus_rt_runs/world/WT1A/{r}"
        if r.startswith("flicker"):
            cmds.append(f"python -s $RTFLOW/tools/t2_interp.py flicker {d} {o}.json > {o}.log 2>&1")
        elif r.startswith(("ped", "cyc")):
            cmds.append(f"python -s $RTFLOW/tools/t2_interp.py interp {d} {o}.json --steps 25,50,100,200 --eval-ms 5 > {o}.log 2>&1")
        elif r.startswith("agents") or r == "shelter":
            steps = "100,200" if r.startswith("agents") else "25,50,100,200"
            cmds.append(f"python -s $RTFLOW/tools/t2_interp.py interp {d} {o}.json --steps {steps} --eval-ms 5 > {o}.log 2>&1")
    out = ROOT / "jobs" / "world" / name
    out.mkdir(parents=True, exist_ok=True)
    (out / "queue.txt").write_bytes(("\n".join(cmds) + "\n").encode())
    print(f"{len(cmds)} commands in {out / 'queue.txt'}")


def batch(name):
    jobs, cmds = [], []
    if name == "WT1A":
        return analysis(name)
    if name != "WT1":
        raise SystemExit(f"unknown batch {name}")
    links = json.loads((ROOT / "channels/campus_pku/links_v1.json").read_text())
    for st in ("N", "S"):
        pr = sorted([p for p in links["probes"] if p["bs"] == st], key=lambda p: p["id"])[:16]
        tracks = [{"ue": k, "start": p["position"], "end": [p["position"][0] + 1.0, p["position"][1], p["position"][2]],
                   "speed": 1.0, "ue_seed": p["ue_seed"] if "ue_seed" in p else p["id"]} for k, p in enumerate(pr)]
        jobs.append({**BASE, "name": f"flicker_{st}", "note": "T2: 16 probes moved by 1 mm, 1 cm and 13 cm",
                     "world": {"kind": "tracks", "tracks": tracks, "ue_orientation": "random"},
                     "snapshots": [0, 1, 10, 130], "stations": [st]})
    tr = walk_tracks()
    ok = clear_points(np.concatenate([np.linspace(t["start"], t["end"], 50) for t in tr]))
    for k, t in enumerate(tr):
        if not ok[k * 50:(k + 1) * 50].all():
            raise SystemExit(f"track {t['name']} passes closer than the clearance to a surface")
        jobs.append({**BASE, "name": t["name"], "note": f"T2: UE at {t['speed']} m/s for 2 s, references every {t['step']} ms",
                     "world": {"kind": "tracks", "ue_orientation": "heading",
                               "tracks": [{"ue": 0, "start": t["start"].tolist(), "end": t["end"].tolist(),
                                           "speed": t["speed"]}]},
                     "snapshots": {"start": 0, "stop": 2000, "step": t["step"]}, "stations": [t["bs"]]})
    for w, (a, b) in EVENT_WINDOWS.items():
        import yaml
        y = yaml.safe_load((ROOT / f"channels/campus_pku/worlds/{w}.yaml").read_text())
        ticks = sorted(set(range(0, int(y["duration_ms"]) + 1, 100)) | set(range(a, b + 1)))
        jobs.append({**BASE, "name": f"agents_{w}", "note": f"T6 data: {w}, 100 ms grid and 1 ms from {a} to {b} ms",
                     "world": {"kind": "generated", "id": w, "ue_orientation": "random"},
                     "snapshots": ticks, "stations": [y["station"]]})
    jobs.append({**BASE, "name": "shelter", "note": "T3: glass-shelter world with all three passes, every 5 ms",
                 "scene": {**SCENE, "rt_dir": "rt_shelter"}, "pass3": PASS3,
                 "world": {"kind": "generated", "id": "shelter", "ue_orientation": "random"},
                 "snapshots": {"start": 0, "stop": 400, "step": 5}, "stations": ["S"]})
    out = ROOT / "jobs" / "world" / name
    out.mkdir(parents=True, exist_ok=True)
    for j in jobs:
        (out / f"{j['name']}.json").write_text(json.dumps(j, indent=1))
        cmds.append(f"python -s $RTFLOW/tools/world_run.py jobs/world/{name}/{j['name']}.json ~/campus_rt_runs/world/{name}/{j['name']}"
                    f" > ~/campus_rt_runs/world/{name}/{j['name']}.log 2>&1")
    cmds.insert(0, f"python -s $RTFLOW/tools/check_t1_repeat.py jobs/world/t0/t0_ref_stage3.json 16 "
                   f"~/campus_rt_runs/world/{name}/cost_N16.json cost > ~/campus_rt_runs/world/{name}/cost_N16.log 2>&1")
    (out / "queue.txt").write_bytes(("\n".join(cmds) + "\n").encode())        # LF: the queue runs under bash
    print(f"{len(cmds)} commands in {out / 'queue.txt'}")


if __name__ == "__main__":
    batch(sys.argv[1])
