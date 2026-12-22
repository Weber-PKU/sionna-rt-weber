"""Run one stage-3 job: trace every probe from its serving base station with one configuration, synthesise the
4 x 8 panel channel and compute the metrics.

Job file (JSON):
  name, scene {version, detail, clutter, rt_dir (export variant, default rt)}, library_version, material_overrides {entry: {field: value}},
  sionna_rt (optional: the exact sionna-rt version the job must run under; the run stops otherwise),
  pass1 (TraceConfig fields, or null), pass2 (TraceConfig fields of the diffuse pass, or null),
  pass3 (optional: TraceConfig fields with refraction on, plus transmit_entries, the library entries whose objects may
  transmit; keeps the paths whose every refraction is on such an object, rtlib/transmission.py),
  diffraction_sampling_probability (optional, Sionna's class constant, default 0.2),
  guard (GuardConfig fields, optional), probes (path, relative to the site folder), bs (list of names, optional),
  max_probes_per_bs (optional), part [k, n] (optional: every n-th probe of each station, from the k-th),
  traj (optional list: only the probes of these stage-5 walks).
  system (optional): {panel, ue} as rtlib.devices.ArraySpec fields (default: the 4 x 8 single-polarised panel and one V
  antenna). The diffuse pass is traced with the panel's polarization, because it holds for that one only (LESSONS 16).
  A probe may carry ue_seed (stage-4 links: one UE orientation per user point for all its stations).
Writes to <out>: meta.json, metrics.json (per probe), H.npy (complex64 [n, 14, ports], total channel at t = 0),
  raw/<bs>_pass<k>.npz/.json (RawPaths with interaction points: all paths of the first pass, the
  vertex_top["pass2"] strongest diffuse paths per link, default 2000; the diffuse pass in pack format 1 unless
  "pack": {"pass2": null}); raw/<bs>_pass3 when the job has a third pass.
  With "run_format": 1 the folder is also a self-contained RT run (RUN_FORMAT.md): run.json, links.json,
  stations.json, objects.json and scene/ (the radio mesh that was traced).
Usage (from the site folder): python -s $RTFLOW/tools/stage3_run.py <job.json> <out_dir>
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import code_version, site_root  # noqa: E402
ROOT = site_root()                 # the site (.rtsite): scene, channels, jobs, runs, results


class GpuPeak(threading.Thread):
    """Samples this process's GPU memory with nvidia-smi once a second."""

    def __init__(self):
        super().__init__(daemon=True)
        self.peak_mib, self.stop = 0, False

    def run(self):
        pid = str(os.getpid())
        while not self.stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                     capture_output=True, text=True, timeout=10).stdout
                for line in out.splitlines():
                    p, m = [x.strip() for x in line.split(",")]
                    if p == pid:
                        self.peak_mib = max(self.peak_mib, int(m))
            except Exception:  # noqa: BLE001
                pass
            time.sleep(1)


def main():
    job = json.loads(Path(sys.argv[1]).read_text())
    need = job.get("sionna_rt")
    if need:
        from importlib.metadata import version as installed
        if installed("sionna-rt") != need:
            sys.exit(f"job {job['name']} needs sionna-rt {need}; this env has {installed('sionna-rt')}")
    out = Path(sys.argv[2]); (out / "raw").mkdir(parents=True, exist_ok=True)
    mon = GpuPeak(); mon.start()
    t_start = time.time()

    import yaml  # noqa: F401
    from sionna.rt.path_solvers.sb_candidate_generator import SBCandidateGenerator
    from rtlib.devices import ISO_VH
    from rtlib.materials import bind_materials, load_library
    from rtlib.metrics import omni_power, panel_metrics, propagation_metrics
    from rtlib.rawpaths import DIFFUSE, RawPaths
    from rtlib.scene import load_campus
    from rtlib.solver import GuardConfig, GuardedTracer, TraceConfig
    from rtlib.synth import synthesize

    if "diffraction_sampling_probability" in job:
        SBCandidateGenerator.DIFFRACTION_SAMPLING_PROBABILITY = float(job["diffraction_sampling_probability"])
    panel, ue_ant, diff_ports = antennas(job)
    sc = job["scene"]
    scene, obj_entry = load_campus(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True),
                                   job.get("library_version", 1), rt_dir=sc.get("rt_dir", "rt"))
    if job.get("material_overrides"):
        lib = load_library(job.get("library_version", 1))
        for e, fields in job["material_overrides"].items():
            lib["entries"][e] = {**lib["entries"][e], **fields}
        bind_materials(scene, lib, {e: e for e in lib["entries"]}, suffix="~override")   # new names: Sionna needs unique names
    def _f(x):
        try:
            return float(x[0]) if hasattr(x, "__len__") else float(x)
        except Exception:  # noqa: BLE001
            return str(x)
    bound_materials = {}
    for oname, obj in scene.objects.items():
        m = obj.radio_material
        sp = m.scattering_pattern
        bound_materials[oname] = {"material": m.name, "eps_r": _f(m.relative_permittivity), "sigma": _f(m.conductivity),
                                  "thickness_m": _f(m.thickness), "S": _f(m.scattering_coefficient),
                                  "K_x": _f(m.xpd_coefficient), "pattern": type(sp).__name__,
                                  "alpha_r": _f(getattr(sp, "alpha_r", float("nan")))}
    probes = json.loads((ROOT / job["probes"]).read_text())
    bs_info = {b["name"]: b for b in probes["base_stations"]}
    names = job.get("bs") or list(bs_info)
    guard = GuardConfig(**job.get("guard", {}))
    _prb = [(-106 * 12 / 2 + 12 * p + 5.5) * 15e3 for p in range(106)]
    freqs = np.array([np.mean(_prb[g * 8:min((g + 1) * 8, 106)]) for g in range(14)])

    rows, Hs, meta_bs, links = [], [], {}, []
    for name in names:
        b = bs_info[name]
        pr = [p for p in probes["probes"] if p["bs"] == name][:job.get("max_probes_per_bs")]
        if job.get("part"):                                         # [k, n]: every n-th probe of the station from k
            pr = pr[job["part"][0]::job["part"][1]]
        if job.get("traj") is not None:                             # stage 5: the positions of these walks only
            pr = [p for p in pr if p.get("traj") in job["traj"]]
        if not pr:
            continue
        pr = sorted(pr, key=lambda p: p["id"])                      # raw rows follow links.json (sorted by id)
        pos =np.array([p["position"] for p in pr])
        vtop = job.get("vertex_top", {})
        ue_ort = np.array([np.random.default_rng(1000 + p.get("ue_seed", p["id"])).uniform(-np.pi / 2, np.pi / 2, 3)
                           for p in pr])                            # one orientation per user (ue_seed), else per probe
        o = np.array(b["orientation"])
        parts, H, tb = [], None, {}
        if job.get("pass1"):
            t0 = time.time()
            p1 = dict(job["pass1"]); seeds = p1.pop("seeds", None) or [p1["seed"]]
            runs = [GuardedTracer(scene, TraceConfig(**{**p1, "seed": sd}), guard).trace(
                b["position"], np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH, tx_name=name) for sd in seeds]
            r1 = runs[0] if len(runs) == 1 else RawPaths.union(runs)
            if len(runs) > 1:
                r1.meta["batches"] = [x for r in runs for x in r.meta["batches"]]
            r1.save(out / "raw" / f"{name}_pass1", vertex_top=vtop.get("pass1"))
            H = synthesize(r1, panel, o, ue_ant, freqs, [0.0], ue_orientations=ue_ort).cpu().numpy()[:, 0]
            parts.append(r1); tb["pass1_s"] = time.time() - t0; tb["pass1_batches"] = r1.meta["batches"]
        if job.get("pass2"):
            t0 = time.time()
            r2 = GuardedTracer(scene, TraceConfig(**job["pass2"]), guard).trace(
                b["position"], o, pos, tx_ports=diff_ports, rx_ports=ISO_VH, tx_name=name)
            if job.get("pass1"):                                   # first pass already holds the pure specular chains
                r2 = r2.masked(r2.has_type(DIFFUSE))
            r2.save(out / "raw" / f"{name}_pass2", vertex_top=vtop.get("pass2", 2000),
                    pack=job.get("pack", {}).get("pass2", "compact"))       # pack format 1, every path kept
            H2 = synthesize(r2, panel, o, ue_ant, freqs, [0.0], ue_orientations=ue_ort).cpu().numpy()[:, 0]
            H = H2 if H is None else H + H2
            parts.append(r2); tb["pass2_s"] = time.time() - t0; tb["pass2_batches"] = r2.meta["batches"]
        if job.get("pass3"):                                       # transmission through thin outdoor objects
            from rtlib.transmission import object_ids, transmitted_mask
            t0 = time.time()
            p3 = dict(job["pass3"]); entries = p3.pop("transmit_entries")
            assert p3.get("refraction"), "the third pass traces with refraction on"
            lib3 = load_library(job.get("library_version", 1))
            for e, fields in (job.get("material_overrides") or {}).items():
                lib3["entries"][e] = {**lib3["entries"][e], **fields}
            allowed = object_ids(scene, obj_entry, entries, lib3)
            r3 = GuardedTracer(scene, TraceConfig(**p3), guard).trace(
                b["position"], np.zeros(3), pos, tx_ports=ISO_VH, rx_ports=ISO_VH, tx_name=name)
            keep, st3 = transmitted_mask(r3, allowed)
            batches3 = r3.meta["batches"]
            r3 = r3.masked(keep)
            r3.meta["transmission"] = {**st3, "transmit_entries": list(entries)}
            r3.save(out / "raw" / f"{name}_pass3", vertex_top=vtop.get("pass3"))
            if r3.num_paths:
                H3 = synthesize(r3, panel, o, ue_ant, freqs, [0.0], ue_orientations=ue_ort).cpu().numpy()[:, 0]
                H = H3 if H is None else H + H3
                parts.append(r3)
            tb["pass3_s"] = time.time() - t0; tb["pass3_batches"] = batches3; tb["pass3_transmission"] = st3
        # propagation metrics with a V-polarised isotropic transmitter (port 0) and both receive ports
        pv = [RawPaths(x.a[:, :, :1], x.tau, x.k_t, x.k_r, x.doppler, x.types, x.valid, x.meta, x.prims) for x in parts]
        merged = pv[0] if len(pv) == 1 else RawPaths.concat_paths(pv)
        m = propagation_metrics(merged)
        # panel metrics of the first user and station polarization; the codebook loss is defined for the 4 x 8 panel
        M = panel.num_rows * panel.num_cols
        pm = (panel_metrics(H[:, :, :M]) if (panel.num_rows, panel.num_cols) == (4, 8) else
              {"panel_power_db": 10 * np.log10(np.maximum((np.abs(H[:, :, :M]) ** 2).mean((1, 2)), 1e-300))})
        for i, p in enumerate(pr):
            row = {"id": p["id"], "bs": name, "road": p["road"], "los_geom": p["los"], "d2d_m": p["d2d_m"]}
            row.update({k: p[k] for k in ("point", "class", "d3d_m") if k in p})
            row.update({k: (None if np.isnan(float(v[i])) else float(v[i])) if np.ndim(v) else v for k, v in m.items()})
            row.update({k: float(v[i]) for k, v in pm.items()})
            rows.append(row)
        Hs.append(H.astype(np.complex64)); meta_bs[name] = tb
        for p, u in zip(pr, ue_ort):
            links.append({**p, "ue_orientation": [float(x) for x in u]})
        print(f"{name}: {len(pr)} probes, " + ", ".join(f"{k} {v:.1f}" for k, v in tb.items() if k.endswith("_s")),
              flush=True)

    order = np.argsort([r["id"] for r in rows])
    np.save(out / "H.npy", np.concatenate(Hs)[order])
    (out / "metrics.json").write_text(json.dumps([rows[i] for i in order], indent=0))
    mon.stop = True
    code = code_version()
    import importlib.metadata as md
    (out / "meta.json").write_text(json.dumps({
        "job": job, "code_version": code, "sionna_rt": md.version("sionna-rt"), "host": platform.node(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"), "seconds": time.time() - t_start,
        "gpu_peak_mib": mon.peak_mib, "materials": bound_materials, "per_bs": meta_bs}, indent=1, default=str))
    if job.get("run_format"):
        write_run_files(out, job, scene, bound_materials, links, [bs_info[n] for n in names if n in meta_bs], code,
                        md.version("sionna-rt"), time.time() - t_start, mon.peak_mib)
    print(f"done in {time.time() - t_start:.1f}s, GPU peak {mon.peak_mib} MiB", flush=True)


def antennas(job):
    """(panel, UE antenna, isotropic ports of the diffuse pass) of a job."""
    from rtlib.devices import ISO_V, PANEL_4x8_V, ArraySpec
    sy = job.get("system") or {}
    panel = ArraySpec.from_dict({**PANEL_4x8_V.to_dict(), **sy.get("panel", {})})
    ue = ArraySpec.from_dict({**ISO_V.to_dict(), **sy.get("ue", {})})
    return panel, ue, ArraySpec(1, 1, pattern="iso", polarization=panel.polarization)


def write_run_files(out: Path, job, scene, bound_materials, links, stations, code, sionna_rt, seconds, gpu_peak):
    """The index files of a self-contained RT run (RUN_FORMAT.md, format campus_rt.rt_run/1; with a third pass
    campus_rt.rt_run/2, RUN_FORMAT_2.md)."""
    import math
    import shutil
    from rtlib.devices import ISO_VH
    from rtlib.scene import scene_xml
    panel, ue_ant, diff_ports = antennas(job)
    sc = job["scene"]
    src = scene_xml(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), rt_dir=sc.get("rt_dir", "rt"))
    (out / "scene").mkdir(exist_ok=True)
    shutil.copy(src, out / "scene" / "scene.xml")
    for f in src.parent.glob("*.ply"):
        shutil.copy(f, out / "scene" / f.name)
    (out / "links.json").write_text(json.dumps(sorted(links, key=lambda x: x["id"]), indent=0))
    (out / "stations.json").write_text(json.dumps([
        {"name": b["name"], "position": b["position"], "orientation": b["orientation"],
         "azimuth_deg": math.degrees(b["orientation"][0]), "downtilt_deg": math.degrees(b["orientation"][1]),
         "panel": panel.to_dict(), "traced_ports": {"pass1": ISO_VH.to_dict(), "pass2": diff_ports.to_dict(),
                                                         **({"pass3": ISO_VH.to_dict()} if job.get("pass3") else {})}}
        for b in stations], indent=1))
    (out / "objects.json").write_text(json.dumps(
        {str(obj.object_id): {"name": n, **{k: None if isinstance(v, float) and math.isnan(v) else v     # strict JSON
                                            for k, v in bound_materials[n].items()}}
         for n, obj in scene.objects.items()}, indent=1))
    (out / "run.json").write_text(json.dumps({
        "format": "campus_rt.rt_run/2" if job.get("pass3") else "campus_rt.rt_run/1", "name": job["name"], "note": job.get("note", ""), "site": job.get("site", "campus_pku"),
        "scene": sc, "library_version": job.get("library_version", 1), "material_overrides": job.get("material_overrides"),
        "frequency_hz": 3.5e9, "pass1": job.get("pass1"), "pass2": job.get("pass2"),
        **({"pass3": job["pass3"]} if job.get("pass3") else {}), "vertex_top": job.get("vertex_top", {}),
        "complete": True,
        "system": {"panel": panel.to_dict(), "ue": ue_ant.to_dict(), "num_prb": 106, "scs_hz": 15e3, "rbg_size": 8},
        "links": len(links), "stations": [b["name"] for b in stations], "code_version": code, "sionna_rt": sionna_rt,
        "host": platform.node(), "seconds": seconds, "gpu_peak_mib": gpu_peak,
        "created": time.strftime("%Y-%m-%d %H:%M:%S %Z")}, indent=1, default=str))


if __name__ == "__main__":
    main()
