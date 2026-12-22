"""What a job will take before it runs: hours on one GPU, disk, and which of its settings are risky. No GPU here.

The times are counts of what the runner does (ray launches, solutions, previews) times what each took on the machine named
in MEASURED; another card, or one that is shared, is slower or faster by the same factor for all of them. The sizes are those
of the pilot run. Scenes, crowds and user positions differ, so take the result as good to about a third.
"""
from __future__ import annotations

from . import jobspec

# seconds and bytes per unit; LESSONS 72. launch1: 2.56e8 rays to 8 users; launch2: per 4 users; solve: per solution of one
# station; link: added per link of it; preview: per station; finer: closer solutions code smaller, as (step in ms) to this power
MEASURED = {"on": "one RTX 4090 (48 GB)", "launch1_s": 4.5, "launch1_rays": 256e6, "launch2_s": 0.45, "solve_s": 0.015, "link_s": 0.0065,
            "preview_s": 3.0, "shade": 1.8, "start_s": 60, "check": 1.1, "static_pass_s": 7.0,
            "path_bytes": 4440, "finer": 0.43, "chain_bytes_per_link_s": 6.2e5, "preview_bytes": 1.3e6, "raw_bytes_per_link": 1.6e6}


def estimate(job: dict, users: int, stations: int, m: dict = MEASURED) -> dict:
    """{seconds, bytes, parts: {what: seconds}, on} of a job that passed jobspec.problems()."""
    rays = lambda p: (job.get(p) or {}).get("samples_per_src", 0) / m["launch1_rays"]
    batch8 = -(-users // int((job.get("guard") or {}).get("batch", 8)))
    if not jobspec.is_tracked(job):
        links = users * stations
        parts = {"finding paths": 2 * m["start_s"] + stations * m["static_pass_s"] * (max(rays("pass1"), 0.2) * max(batch8, 1) + (2 if job.get("pass2") else 0))}
        return {"seconds": sum(parts.values()), "bytes": links * m["raw_bytes_per_link"], "parts": parts, "on": m["on"]}
    c = {**jobspec.TRACKED, **{k: job[k] for k in jobspec.TRACKED if k in job}}
    ms = job["window"]["stop_ms"] - job["window"]["start_ms"]
    launches = (ms // c["discovery_ms"] + 1) * stations
    if c["launch_max"] > 1:                                       # L70: 1.3 per discovery once a run is a second old, 2.2 before
        launches *= min(c["launch_max"], 1.3 + 0.9 * min(ms, 1000) / ms)
    solutions = (ms / c["solve_ms"] + 1) * stations
    previews = (ms // c["preview_ms"] + 1) * stations
    shade = m["shade"] if c["blockage"] == "knife_edge" else 1.0
    parts = {"finding paths": launches * m["launch1_s"] * (0.35 + 0.65 * rays("pass1")) * batch8,
             "solving them": solutions * (m["solve_s"] + m["link_s"] * users) * shade}
    if job.get("pass2"):
        parts["diffuse paths"] = (ms // c["diffuse_discovery_ms"] + 1) * stations * m["launch2_s"] * -(-users // c["diffuse_batch"]) + previews * m["preview_s"] * users / 8
    parts["starting and checking"] = m["start_s"] + (m["check"] - 1) * sum(parts.values())
    size = solutions * users * m["path_bytes"] * min(1.0, c["solve_ms"]) ** m["finer"] + ms / 1000 * users * stations * m["chain_bytes_per_link_s"] + previews * m["preview_bytes"] * users / 8
    return {"seconds": sum(parts.values()), "bytes": size, "parts": parts, "on": m["on"]}
