"""What a job will take before it runs: hours on one GPU, and disk. No GPU here.

A run is a number of launches, solutions and previews; each takes about as long as it took on the machine named in MEASURED.
Another card, or a shared one, is slower or faster by the same factor for all of them. Scenes, crowds and user positions
differ, so take the result as good to about a third.
"""
from __future__ import annotations

import math

# Seconds and bytes per unit, the only place where they stand. Runs behind them, all on the campus with trunks and 100 moving
# bodies, alone on the card, 2026-12-23: 0.2 s with 4 users and 3 stations, 0.4 s with 8 users and 4 stations, 1.2 s with
# 4 users, 3 stations and launch_max 4; and for bytes and chains also 8 s with 8 users and 4 stations.
MEASURED = {
    "on": "one RTX 4090 (48 GB)",
    "launch_s": {1: {4: 0.93, 8: 1.29}, 3: {4: 0.56, 8: 0.78}},      # by pass and users in the launch, 2.56e8 rays
    "launch_rays": 256e6, "launch_fixed": 0.35,      # share of a launch that does not depend on the number of rays
    # A launch of the first pass by (specular reflection, diffraction) on: ratios, from a card shared with other work, 8 users, 2026-12-22
    "ways": {(True, True): 1.0, (True, False): 0.58, (False, True): 0.33, (False, False): 0.09},
    "repeats": 1.35, "repeats_first": 0.15,          # launches per discovery with launch_max > 1, and how many more in the first second
    # A launch from a user: its cost in launches of a station to 8 users, on a shared card; and how many of the launches allowed are made
    "user_launch": 0.35, "user_launches": 0.75, "user_launch_ms": 100, "user_paths": 1.4,       # user_paths: times as many paths and chains
    "diffuse_launch_s": 0.49, "suffixes": 2.0,       # per diffuse_batch users; times suffixes with pass2.specular_suffixes
    "still_launch_s": 1.6, "still_diffuse_s": 1.0,   # per station and 8 users, synthesis and storage included
    "solve_s": 0.008, "chain_s": 1.07e-6, "shade": 1.8,              # per instant; per chain in use; times shade with knife_edge
    "chains": {1: (2600, 40), 3: (75, 0)},           # in use per link and pass: at least, and more for every launch still counted
    "preview_link_s": 0.142, "preview_chains": 3440,                 # diffuse paths of a link, with so many chains in use; grows with them
    "start_s": 15, "more": 1.05,                     # loading, compiling and the fixed part of the check; its other part and the disk
    "path_bytes": 4030, "finer": 0.43,               # per link and solution at 1 ms; closer solutions code smaller, as step ** finer
    "block_bytes": 2.05e5, "copies_bytes": 2.5e6,    # per link and block, which lists its chains; the scene and the world in the run
    "chain_bytes": 1.2e5, "scatterer_bytes": (1.4e6, 3.1e5),         # per link and second; of pass 2 per link, and per link and second
    "preview_bytes": 4.5e4, "diffuse_preview_bytes": 1.45e5,         # per link and preview
    "still_bytes": 1.6e6,                            # per link
    # room that is needed only while it runs
    "held_bytes": 29, "pool_bytes": 3.1e7,           # on the disk: per chain in use and instant of a block, kept twice; per link and second
    "card_bytes": {4: 3.9e9, 8: 8.5e9}, "third_card_bytes": 2.8e9,      # on the card: by users in the launch; for pass 3
    "chain_card_bytes": 4.2e4, "still_diffuse_card_bytes": 6e9,         # per chain in use beyond preview_chains; for pass 2 of a still scene
}


def estimate(job, users: int | None = None, stations: int | None = None, measured: dict = MEASURED, cards: int = 1,
             groups: list[int] | None = None) -> dict:
    """{seconds, bytes, temporary_bytes, gpu_bytes, parts: {what: seconds}, on, users, stations} of a Job without mistakes. bytes: what the run
    keeps; temporary_bytes: what it needs on the disk besides until it is finished; gpu_bytes: memory of each card. users and stations: how
    many, instead of what the job's files say. cards: that share the work, all of it but loading and checking. groups: rooms(), where it is known. If users are in buildings also
    buildings: how many hold users, and times: how many times as long it takes as with the same users outside."""
    if users is None or stations is None:
        found_users, found_stations = count(job)
        users, stations = users or found_users, stations or found_stations
    groups = rooms(job, users) if groups is None else groups
    work = _moving if job.moving else _still
    parts, size = work(job, users, stations, measured, groups)
    indoors = {} if len(groups) == 1 else {"buildings": len(groups) - (groups[0] > 0), "times": round(sum(parts.values()) / sum(work(job, users, stations, measured, [users])[0].values()), 1)}
    groups = [n for n in groups if n]
    parts["starting and checking"] = measured["start_s"] + (measured["more"] - 1) * sum(parts.values())
    share = 1 / cards if job.moving else math.ceil(stations / cards) / stations                       # a still scene is shared station by station
    parts = {what: s * (share if what != "starting and checking" else 1) for what, s in parts.items()}
    temporary, card = _room(job, users, stations, measured)
    return {"seconds": sum(parts.values()), "bytes": size, "temporary_bytes": temporary, "gpu_bytes": card, "parts": parts, "on": measured["on"].replace("one", str(cards)) if cards > 1 else measured["on"], "users": users, "stations": stations, **indoors}


def rooms(job, users: int) -> list[int]:
    """How many users are launched to together: those outside first, then those of each building, which is out of the scene for them alone. [users] if
    the job opens no building."""
    if job["buildings"] is None:
        return [users]
    if not job.moving:
        inside = [l.get("building") for l in {l["ue"]: l for l in job.links()}.values()]
    elif job["world.kind"] == "generated":
        import json
        inside = _inside(json.loads((job.root / f"channels/{job.site()}/worlds/{job.fields['world'].get('id')}/data/agents.json").read_text(encoding="utf-8")), job)
    else:
        return [users]
    return _groups(inside, users)


def rooms_of_run(run, job, users: int) -> list[int]:
    """rooms() of a run, from what lies in its folder: it may be looked at where the site is not."""
    from .files import read_json
    if job["buildings"] is None or not job.moving and not (links := read_json(run / "links.json")):
        return [users]
    if not job.moving:
        return _groups([l.get("building") for l in {l["ue"]: l for l in links}.values()], users)
    world = read_json(run / "world/agents.json")
    return _groups(_inside(world, job), users) if world else [users]


def _inside(world: dict, job) -> list:
    """The building of each user of a world (agents.json), None for one outside."""
    return [world["agents"][u["agent_id"]].get("building") for u in world["ues"] if not job["ues"] or u["id"] in job["ues"]]


def _groups(inside: list, users: int) -> list[int]:
    held = [inside.count(name) for name in dict.fromkeys(inside) if name is not None]
    return [max(users - sum(held), 0), *held] if held else [users]


def count(job) -> tuple[int, int]:
    """Users per station and stations of a job."""
    stations = max(len(job.stations()), 1)
    if not job.moving:
        return max(-(-len(job.links()) // stations), 1), stations
    if job["ues"]:
        return len(job["ues"]), stations
    world = job.fields["world"]
    if job["world.kind"] != "generated":
        return max(len(world.get("tracks") or world.get("ids") or []), 1), stations
    import json
    agents = job.root / f"channels/{job.site()}/worlds/{world.get('id')}/data/agents.json"
    return max(len(json.loads(agents.read_text(encoding="utf-8"))["ues"]), 1), stations


def _sharing(job) -> int:
    """The stations that need no launches of their own for main paths, because another one stands at the same point, as the sectors of a site do."""
    try:
        points = [tuple(map(float, s["position"])) for s in job.stations()]
    except (OSError, RuntimeError, ValueError):                                         # a run is judged where its site is not: the sectors are in the job
        return sum((s.get("sectors") or 1) - 1 for s in job["stations"] or [] if isinstance(s, dict))
    return len(points) - len(set(points))


def _launch_s(job, number: int, users: int, m: dict) -> float:
    """One round of launches of the first or third pass, from one station to all users."""
    trace = job.trace(number)
    if trace is None:
        return 0.0
    batch, known = job.guard().batch, sorted(m["launch_s"][number].items())
    one = lambda n: _between(n, known) if n else 0.0
    rays = m["launch_fixed"] + (1 - m["launch_fixed"]) * trace.samples_per_src / m["launch_rays"]
    rays *= m["ways"][trace.specular_reflection, trace.diffraction] if number == 1 else 1.0
    return rays * (users // batch * one(batch) + one(users % batch))


def _between(x: float, known: list) -> float:
    """The value at x of a line through known points [(x, y), ...], flat before the first, going on after the last."""
    if x <= known[0][0]:
        return known[0][1]
    (x0, y0), (x1, y1) = next((p, q) for p, q in zip(known, known[1:]) if x <= q[0]) if x <= known[-1][0] else known[-2:]
    return y0 + (y1 - y0) * (x - x0) / (x1 - x0)


def _more_paths(job, m: dict) -> float:
    """How many times as many paths of the first pass there are with the launches from the users' end."""
    return m["user_paths"] if job["user_launches"] and job.trace(1) else 1.0


def _user_launches_s(job, times: int, users: int, m: dict) -> float:
    """The launches from the users' end, which each of them makes so many times over."""
    if not job["user_launches"] or not job.trace(1):
        return 0.0
    each = max(1.0, m["user_launches"] * job["user_launches"])
    return times * users * each * m["user_launch"] * m["launch_s"][1][8] * m["ways"][job.trace(1).specular_reflection, job.trace(1).diffraction]


def _still(job, users: int, stations: int, m: dict, groups: list[int]) -> tuple[dict, float]:
    batches, together = sum(math.ceil(n / 8) for n in groups), math.ceil(users / 8)
    rays = lambda n: 0.0 if job.trace(n) is None else m["launch_fixed"] + (1 - m["launch_fixed"]) * job.trace(n).samples_per_src / m["launch_rays"]
    parts = {"finding paths": stations * m["still_launch_s"] * (batches * rays(1) + together * rays(3)),
             "paths from the users' end": _user_launches_s(job, 1, users if job["points"] is not None else users * stations, m)}         # those of a file have a station each
    if job.trace(2):
        parts["diffuse paths"] = stations * batches * m["still_diffuse_s"]
    return parts, users * stations * m["still_bytes"]


def _repeats(job, ms: int, m: dict) -> float:
    """Launches per discovery and station, on average over a run of this length."""
    if job["launch_max"] == 1:
        return 1.0
    return min(job["launch_max"], m["repeats"] + m["repeats_first"] * min(ms, 1000) / ms)


def _chains(job, number: int, ms: int, m: dict) -> float:
    """Chains of a link that are solved at an instant, on average over a run of this length. A chain is in use from lookahead_ms before a
    launch finds it to keep_ms after the last launch that did, so their number grows during the first keep_ms and then stays."""
    ahead, keep = min(job["lookahead_ms"], ms), min(job["keep_ms"], ms)
    reach = (ms / 2 + ahead - ahead ** 2 / (2 * ms)) - (ms - keep) ** 2 / (2 * ms)       # mean of min(t + ahead, ms) - max(t - keep, 0)
    always, each = m["chains"][number]
    if number == 1:
        always, each = always * _more_paths(job, m), each * _more_paths(job, m)
    return always + each * (reach / job["discovery_ms"] + 1) * _repeats(job, ms, m)


def step_seconds(job, users: int, stations: int, m: dict = MEASURED, groups: list[int] | None = None) -> dict[str, float]:
    """What a step of each kind takes on one card (the kinds of engine/moving.py and still.py), for a run that has not measured it yet.
    groups: rooms(), by default as the job says."""
    if not job.moving:
        return {"station": 1.0}                                          # there is no other kind to compare it with
    ms, links = job["window.stop_ms"] - job["window.start_ms"], users * stations
    shade = m["shade"] if job["blockage"] == "knife_edge" else 1.0
    groups = [n for n in (rooms(job, users) if groups is None else groups) if n]
    calls = {1: len(groups), 3: 1}                                        # the third pass goes through glass, so it is launched and solved for all at once
    solve = shade * sum(calls[n] * m["solve_s"] + m["chain_s"] * links * _chains(job, n, ms, m) for n in (1, 3) if job.trace(n))
    diffuse = m["diffuse_launch_s"] * (m["suffixes"] if job.trace(2) and job["pass2.specular_suffixes"] else 1.0) * sum(math.ceil(n / job["diffuse_batch"]) for n in groups)
    look = links * m["preview_link_s"] * _chains(job, 1, ms, m) / m["preview_chains"] if job.trace(2) else 0.0
    return {"launch": _repeats(job, ms, m) * (sum(_launch_s(job, 1, n, m) for n in groups) + _launch_s(job, 3, users, m)), "launch diffuse": diffuse,
            "launch from users": _user_launches_s(job, ms // m["user_launch_ms"] + 1, users, m) / (ms // job["discovery_ms"] + 1),      # most of them have nothing to do
            "solve": solve, "preview": solve + look, "check": solve, "store": 0.0}


def _moving(job, users: int, stations: int, m: dict, groups: list[int]) -> tuple[dict, float]:
    ms, links = job["window.stop_ms"] - job["window.start_ms"], users * stations
    instants, previews, step = ms / job["solve_ms"] + 1, (ms // job["preview_ms"] + 1) * links, step_seconds(job, users, stations, m, groups)
    parts = {"finding paths": (ms // job["discovery_ms"] + 1) * max(stations - _sharing(job), 1) * step["launch"], "paths from the users' end": (ms // job["discovery_ms"] + 1) * step["launch from users"],
             "solving them": instants * step["solve"]}
    size = m["copies_bytes"] + links * (instants * m["path_bytes"] * _more_paths(job, m) * min(1.0, job["solve_ms"]) ** m["finer"] + math.ceil(ms / job["block_ms"]) * m["block_bytes"]
                                         + ms / 1000 * m["chain_bytes"]) + previews * m["preview_bytes"]
    if job.trace(2):
        parts["diffuse paths"] = ((ms // job["diffuse_discovery_ms"] + 1) * stations * step["launch diffuse"]
                                  + (ms // job["preview_ms"] + 1) * (step["preview"] - step["solve"]))
        size += links * (m["scatterer_bytes"][0] + ms / 1000 * m["scatterer_bytes"][1]) + previews * m["diffuse_preview_bytes"]
    return parts, size


def _room(job, users: int, stations: int, m: dict) -> tuple[float, float]:
    """(bytes on the disk, bytes on the card) that a run needs while it runs. The checkpoint holds the block at hand, twice while a new one
    is written, and what the launches found."""
    card = _between(min(users, job.guard().batch), sorted(m["card_bytes"].items())) + (m["third_card_bytes"] if job.trace(3) else 0)
    if not job.moving:
        return 0.0, card + (m["still_diffuse_card_bytes"] if job.trace(2) else 0)
    ms, links = job["window.stop_ms"] - job["window.start_ms"], users * stations
    chains = sum(_chains(job, n, ms, m) for n in (1, 3) if job.trace(n))
    block = links * chains * min(job["block_ms"], ms) / job["solve_ms"] * m["held_bytes"]
    return 2 * block + links * ms / 1000 * m["pool_bytes"], card + links * max(chains - m["preview_chains"], 0) * m["chain_card_bytes"]
