"""The job file of a run: its production settings, what it may hold, and what is wrong with it, in one place.

tools/job.py writes and checks jobs, tools/stage3_run.py (still scenes) and tools/track_run.py (moving scenes) refuse a job
that does not pass, and scripts/pipeline.sh checks before it starts. No Sionna and no GPU here.

A job is a JSON object. Both kinds:
    name, note, site            site: default the current site
    scene                       {version, detail, clutter, rt_dir} [the site's own, .rtsite]
    library_version, sionna_rt  material library, and the exact engine version the run must have
    system                      {carrier_hz, num_prb, scs_hz, rbg_size, panel, ue} [SYSTEM below; panel and ue: rtlib.devices]
    pass1, pass2, pass3         trace settings (rtlib.solver.TraceConfig); pass3 also names its transmit_entries
    guard                       buffer guard (rtlib.solver.GuardConfig)
    server_alias                the ssh name of the server, kept in PROVENANCE.json for the viewer's "For the server"
Static jobs also: probes (users: a links or probes file of the site), bs, part, max_probes_per_bs, traj, vertex_top, pack,
    material_overrides, diffraction_sampling_probability, run_format.
Tracked jobs also: world, window, stations, stations_file, ues, and the spacings in TRACKED.
A job with a "world" is tracked, any other is static.
"""
from __future__ import annotations

import difflib
import json
from pathlib import Path

SIONNA_RT = "2.2.1+weber.3"
LIBRARY = 3
SYSTEM = {"carrier_hz": 3.5e9, "num_prb": 106, "scs_hz": 15e3, "rbg_size": 8}
PASS1 = {"max_depth": 6, "samples_per_src": 256_000_000, "max_num_paths_per_src": 1_000_000, "los": True,
         "specular_reflection": True, "diffuse_reflection": False, "refraction": False, "diffraction": True,
         "edge_diffraction": False, "diffraction_lit_region": True, "seed": 7}
PASS2 = {"max_depth": 3, "samples_per_src": 4_000_000, "max_num_paths_per_src": 2_000_000, "los": False,
         "specular_reflection": True, "diffuse_reflection": True, "refraction": False, "diffraction": False,
         "edge_diffraction": False, "diffraction_lit_region": True, "seed": 7}
STATIC = {"run_format": 1, "vertex_top": {"pass1": None, "pass2": 2000}}
# Moving scenes: what tools/track_run.py uses for a field the job leaves out (docs/PARAMETERS.md gives the reasons)
TRACKED = {"discovery_ms": 10, "solve_ms": 1, "blockage": "cut", "diffuse_discovery_ms": 20, "lookahead_ms": 200, "keep_ms": 1000, "block_ms": 500,
           "preview_ms": 100, "vary_seed": True, "launch_max": 1, "launch_new_share": 0.03, "preview_diffuse_share": 0.999, "preview_diffuse_max": 5000,
           "preview_diffuse_min": 100, "preview_top": 500, "diffuse_batch": 4, "miss_alarm": 0.01}

# How often rays look for new paths decides how many are missed (LESSONS 58, 70). good: the range to stay in; risky: a value
# beyond this one is accepted but named by advice(). solve_ms has no such range: it is the time step of the CSI, exact at
# every step, so it is simply the finest step the run will be used at (LESSONS 69).
INTERVALS = {"discovery_ms": {"good": [5, 10], "risky": 20, "what": "rays look for new paths",
                              "risk": "paths that are strong for a moment are missed or found late"}}

COMMON_FIELDS = {"name", "note", "site", "scene", "library_version", "sionna_rt", "system", "pass1", "pass2", "pass3",
                 "guard", "server_alias"}
STATIC_FIELDS = {"probes", "bs", "part", "max_probes_per_bs", "traj", "vertex_top", "pack", "material_overrides",
                 "diffraction_sampling_probability", "run_format"}
TRACKED_FIELDS = {"world", "window", "stations", "stations_file", "ues"} | set(TRACKED)
NESTED = {"scene": {"version", "detail", "clutter", "rt_dir"},
          "system": {"panel", "ue"} | set(SYSTEM),
          "window": {"start_ms", "stop_ms"}, "vertex_top": {"pass1", "pass2", "pass3"},
          "world": {"kind", "id", "ue_orientation"}}
SCS_HZ = (15e3, 30e3, 60e3, 120e3)


def is_tracked(job: dict) -> bool:
    return "world" in job


def system(job: dict) -> dict:
    """Carrier and frequency grid of a job: {carrier_hz, num_prb, scs_hz, rbg_size}."""
    s = {**SYSTEM, **{k: v for k, v in (job.get("system") or {}).items() if k in SYSTEM}}
    return {"carrier_hz": float(s["carrier_hz"]), "num_prb": int(s["num_prb"]), "scs_hz": float(s["scs_hz"]),
            "rbg_size": int(s["rbg_size"])}


def new_static(name: str, probes: str, scene: dict, **more) -> dict:
    return {"name": name, "note": "", "scene": scene, "library_version": LIBRARY, "sionna_rt": SIONNA_RT, "system": dict(SYSTEM),
            "probes": probes, "pass1": dict(PASS1), "pass2": dict(PASS2), "guard": {"batch": 8}, **STATIC, **more}


def new_tracked(name: str, world: str, start_ms: int, stop_ms: int, scene: dict, **more) -> dict:
    return {"name": name, "note": "", "scene": scene, "library_version": LIBRARY, "sionna_rt": SIONNA_RT, "system": dict(SYSTEM),
            "world": {"kind": "generated", "id": world, "ue_orientation": "random"},
            "window": {"start_ms": start_ms, "stop_ms": stop_ms}, "pass1": dict(PASS1), "pass2": dict(PASS2),
            "guard": {"batch": 8}, **TRACKED, **more}


def fit(job: dict) -> dict:
    """The job with the spacings that must be multiples of discovery_ms (diffuse launches, previews, blocks, look-ahead) moved
    up to the next one that is, from the value they have; anything else is left alone."""
    if not is_tracked(job):
        return job
    c = {**TRACKED, **{k: job[k] for k in TRACKED if k in job}}
    d = c["discovery_ms"]
    if isinstance(d, bool) or not isinstance(d, int) or d < 1:
        return job
    up = lambda v, m: -(-int(v) // m) * m
    diffuse = up(c["diffuse_discovery_ms"], d)
    return {**job, "diffuse_discovery_ms": diffuse, "preview_ms": up(c["preview_ms"], diffuse), "block_ms": up(c["block_ms"], d), "lookahead_ms": up(c["lookahead_ms"], d)}


def _unknown(have, known, where: str) -> list[str]:
    out = []
    for k in sorted(set(have) - set(known)):
        near = difflib.get_close_matches(k, sorted(known), 1, 0.7)
        out.append(f"unknown field {where}{k}" + (f"; did you mean {near[0]}?" if near else ""))
    return out


def problems(job: dict, root: Path | None = None) -> list[str]:
    """What is wrong with a job (an empty list: nothing). root: the site folder, to check that its files exist."""
    from dataclasses import fields

    from .devices import ArraySpec
    from .solver import GuardConfig, TraceConfig
    if not isinstance(job, dict):
        return ["a job is a JSON object"]
    tracked = is_tracked(job)
    bad = _unknown(job, COMMON_FIELDS | (TRACKED_FIELDS if tracked else STATIC_FIELDS), "")
    trace, array = {f.name for f in fields(TraceConfig)}, {f.name for f in fields(ArraySpec)}
    for k, known in {**NESTED, "guard": {f.name for f in fields(GuardConfig)}, "pass1": trace | {"seeds"}, "pass2": trace,
                     "pass3": trace | {"transmit_entries"}}.items():
        v = job.get(k)
        if v is None:
            continue
        if not isinstance(v, dict):
            bad.append(f"{k} must be an object")
        elif not (k == "world" and v.get("kind") != "generated"):              # test worlds describe themselves
            bad += _unknown(v, known, k + ".")
    sy = job.get("system") if isinstance(job.get("system"), dict) else {}
    for k in ("panel", "ue"):
        if isinstance(sy.get(k), dict):
            bad += _unknown(sy[k], array, f"system.{k}.")
    if not isinstance(job.get("name"), str) or not job["name"].replace("_", "").replace("-", "").isalnum():
        bad.append("name must be a plain name of letters, digits, - and _ (it names the project folder)")
    if not job.get("pass1") and not job.get("pass2"):
        bad.append("give pass1, pass2 or both")
    try:
        g = system(job)
        if not 0.1e9 <= g["carrier_hz"] <= 100e9:
            bad.append(f"system.carrier_hz {g['carrier_hz']:g} is not a carrier in Hz")
        if not 1 <= g["num_prb"] <= 275 or g["scs_hz"] not in SCS_HZ or not 1 <= g["rbg_size"] <= 32:
            bad.append("system needs num_prb 1-275, scs_hz 15e3, 30e3, 60e3 or 120e3, and rbg_size 1-32")
    except (TypeError, ValueError):
        bad.append("system: carrier_hz, num_prb, scs_hz and rbg_size must be numbers")
    if tracked:
        w = job.get("window") or {}
        c = {**TRACKED, **{k: job[k] for k in TRACKED if k in job}}
        try:
            if not (w["start_ms"] >= 0 and w["stop_ms"] > w["start_ms"]):
                bad.append("window needs 0 <= start_ms < stop_ms")
            elif w["start_ms"] % c["preview_ms"]:
                bad.append(f"window.start_ms must be a multiple of preview_ms ({c['preview_ms']})")
            for a, b in (("diffuse_discovery_ms", "discovery_ms"), ("preview_ms", "diffuse_discovery_ms"), ("block_ms", "discovery_ms"),
                         ("lookahead_ms", "discovery_ms")):
                if c[a] % c[b]:
                    bad.append(f"{a} ({c[a]}) must be a multiple of {b} ({c[b]})")
            us = 1000 * c["solve_ms"]
            if not us >= 50 or abs(us - round(us)) > 1e-6 or c["discovery_ms"] * 1000 % round(us):
                bad.append(f"solve_ms ({c['solve_ms']:g}) must divide discovery_ms ({c['discovery_ms']}): 0.125, 0.25, 0.5, 1, 2 ... ms, at least 0.05")
        except (KeyError, TypeError, ZeroDivisionError):
            bad.append("window needs start_ms and stop_ms, and the spacings must be positive whole numbers")
        if c["blockage"] not in ("cut", "knife_edge"):
            bad.append(f"blockage must be cut or knife_edge, not {c['blockage']!r}")
        if isinstance(c["launch_max"], bool) or not isinstance(c["launch_max"], int) or not 1 <= c["launch_max"] <= 16:
            bad.append("launch_max (ray launches per station and discovery, at most) must be a whole number from 1 to 16")
        elif c["launch_max"] > 1 and not (c["vary_seed"] and isinstance(c["launch_new_share"], (int, float)) and 0 <= c["launch_new_share"] < 1):
            bad.append("launch_max above 1 needs vary_seed true and launch_new_share, a power share from 0 to 1")
    elif not job.get("probes"):
        bad.append("probes is missing: the file with the users (tools/make_links.py or tools/make_probes.py)")
    return bad + (_files(job, Path(root), tracked) if root is not None else [])


def advice(job: dict) -> list[str]:
    """Settings of a job that may run but give a result to be careful with (empty: nothing to say)."""
    if not is_tracked(job):
        return []
    c = {**TRACKED, **{k: job[k] for k in TRACKED if k in job}}
    out = []
    for k, a in INTERVALS.items():
        if c[k] > a["risky"]:
            out.append(f"{k} {c[k]:g}: {a['what']} only every {c[k]:g} ms; beyond {a['risky']:g} ms {a['risk']}. "
                       f"Recommended: {a['good'][0]:g} to {a['good'][1]:g} ms")
    if not c["vary_seed"]:
        out.append("vary_seed false: every launch sends the same rays, so what one misses all miss (LESSONS 65)")
    if (job.get("pass1") or {}).get("samples_per_src", 256e6) < 256e6:
        out.append(f"pass1.samples_per_src {job['pass1']['samples_per_src']:g}: fewer rays than 2.56e8 miss much more and save little (LESSONS 65)")
    return out


def _files(job: dict, root: Path, tracked: bool) -> list[str]:
    from .scene import scene_xml
    site = job.get("site") or json.loads((root / ".rtsite").read_text(encoding="utf-8"))["site"]
    need, sc = [], job.get("scene")
    if not isinstance(sc, dict) or not sc.get("version"):
        return ["scene.version is missing"]
    need.append(("the scene", scene_xml(sc["version"], sc.get("detail", "simple"), sc.get("clutter", True), site=site, root=root,
                                        rt_dir=sc.get("rt_dir", "rt"))))
    if tracked and (job["world"] or {}).get("kind") == "generated":
        need.append(("the world", root / f"channels/{site}/worlds/{job['world'].get('id')}/data/traj.npz"))
    if not tracked and job.get("probes"):
        need.append(("the users (probes)", root / job["probes"]))
    if tracked and job.get("stations_file"):
        need.append(("the stations", root / job["stations_file"]))
    bad = [f"{what} does not exist: {p}" for what, p in need if not p.exists()]
    assets = root / f"modeling/{site}/agents/v01/assets.json"
    agents = ({p.get("material") for a in json.loads(assets.read_text(encoding="utf-8"))["assets"].values() for p in a["parts"]} - {None}
              if tracked and assets.exists() else set())
    return bad + (_band(job, need[0][1], agents) if need[0][1].exists() else [])


def _band(job: dict, xml: Path, more: set) -> list[str]:
    """Materials of the scene (and of the agents, `more`) that the library does not cover at the job's carrier."""
    import re

    from .materials import load_library
    try:
        lib, f = load_library(job.get("library_version", 1)), system(job)["carrier_hz"] / 1e9
    except (OSError, TypeError, ValueError) as e:
        return [f"library_version {job.get('library_version')}: {e}"]
    used = set(re.findall(r"placeholder-(\w+)", xml.read_text(encoding="utf-8", errors="replace"))) | more
    out = []
    for k in sorted(used & set(lib["entries"])):
        lo, hi = lib["entries"][k]["model"].get("validity_ghz") or (0, float("inf"))
        if not lo <= f <= hi:
            out.append(f"material {k} is given for {lo}-{hi} GHz only, not for the carrier {f:g} GHz: add its values to the library")
    return out + [f"the library has no entry {k}, which the scene uses" for k in sorted(used - set(lib["entries"]))]


def load(path, root: Path | None = None) -> dict:
    """Read a job and stop (SystemExit) with every problem named, before anything is computed."""
    try:
        job = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        raise SystemExit(f"cannot read the job {path}: {e}") from None
    bad = problems(job, root)
    if bad:
        raise SystemExit(f"the job {path} cannot run:\n" + "\n".join("  - " + b for b in bad))
    return job
