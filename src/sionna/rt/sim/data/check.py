"""The acceptance check of a finished run.

    record = check_run("runs/my_run")          every check with its value, criterion and verdict
    write_curves("runs/my_run")                only the curves over time of a moving run

Written into <run>/check/: check.json, SUMMARY.md (the same for people) and, for a moving run, series.npz (curves.py).

A still run:
  files, geometry, objects   the index files agree; every path's length equals c times its delay; every object is listed
  channel                    H.npy equals the channel of the stored paths
  figures                    metrics.json belongs to these links and paths
A moving run:
  complete     run.json says complete, and every block, chain table and preview of the window exists
  integrity    size and SHA-256 of every block equal what run.json recorded
  decode       every block decodes: times inside the block, chains inside the table and of the right user, all values finite
  continuity   changes of a link's power from one step to the next (for information: paths that switch make some large)
  monitor      paths found too late to be stored are rare
  resolve      (GPU) stored paths solved again equal the store, and what is solved but not stored carries no power
  diffuse      (GPU) the previews equal the diffuse pass solved again from its scatterers
"""
from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from .channel import Antennas, Channels, diffuse_mismatch, grid
from .compare import nmse_db
from .curves import GAIN_MS, Curves
from .devices import C0
from .files import now, read_json, sha256, write_arrays, write_json
from .metrics import layer_gain
from .rawpaths import REFRACTION, path_class
from .run import PASSES, Paths, Run

LIMITS = {"channel_nmse_db": -40.0,            # H.npy was made before the paths were packed
          "length_relative": 1e-6 + 1e-4,      # rounding, and 0.1 mm at 1 m or more
          "resolve_nmse_db": -45.0, "resolve_unstored_share": 1e-4, "diffuse_nmse_db": -45.0,
          "store_gap_alarm_share": 0.05}       # a crowd has 2 %, all of them real (LESSONS 80); more than twice that tells a regression
BLOCK_GB = 4                                   # memory that decoding a busy block takes, with room to spare


def check_run(folder, gpu: bool = True, samples: int = 16, diffuse_samples: int = 4, out=None) -> dict:
    """Check a run and write the result (into out, by default <run>/check). gpu=False leaves out the checks that solve paths
    again; samples and diffuse_samples say at how many links and times, and at how many previews, they do."""
    begin, run = time.time(), Run.open(folder)
    out = Path(out or run.folder / "check")
    out.mkdir(exist_ok=True)
    checks = _check_moving(run, out, gpu, samples, diffuse_samples) if run.moving else _check_still(run)
    passed = all(c["verdict"] != "FAIL" for c in checks.values())
    record = {"name": run.name, "checked": now(), "limits": LIMITS, "checks": checks, "sizes_bytes": _sizes(run.folder),
              "seconds": run.info.get("seconds"), "seconds_total": run.info.get("seconds_total"), "check_seconds": round(time.time() - begin, 1),
              "verdict": "pass" if passed else "FAIL"}
    write_json(out / "check.json", record)
    (out / "SUMMARY.md").write_text(summary(record, run), encoding="utf-8", newline="\n")
    return record


def _result(ok: bool | None, criterion: str, value) -> dict:
    """One check. ok None: for information only."""
    return {"value": value, "criterion": criterion, "verdict": "info" if ok is None else "pass" if ok else "FAIL"}


def _sizes(folder: Path) -> dict:
    size = lambda d: sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
    return {d.name: size(d) for d in sorted(folder.iterdir()) if d.is_dir() and d.name != "check"}


# ------------------------------------------------------------------------------------------------ still runs
def _check_still(run: Run) -> dict:
    problems, passes, count = _still_files(run), {}, {l["id"]: 0 for l in run.links}
    whole = not problems
    for station in run.stations:
        for number in run.passes:
            wrong, passes[f"{station}_pass{number}"], found = _still_pass(run, station, number)
            problems += [f"{station} pass {number}: {w}" for w in wrong]
            for link, n in found.items():
                count[link] += n
    out = {"files, geometry, objects": _result(not problems, "index files agree; every path's length equals c times its delay; every object is listed",
                                               {"problems": problems[:20], "passes": passes})}
    if whole:
        worst = _stored_channel(run)
        out["channel"] = _result(worst is not None and worst <= LIMITS["channel_nmse_db"],
                                 f"H.npy equals the channel of the stored paths within {LIMITS['channel_nmse_db']:.0f} dB", {"worst_link_nmse_db": worst})
        wrong = _wrong_figures(run, count)
        out["figures"] = _result(not wrong, "metrics.json has one entry per link, with the number of paths that are stored", {"problems": wrong[:20]})
    return out


def _still_files(run: Run) -> list[str]:
    """What is missing by the run's own records."""
    bad = [] if run.complete else ["the run is not finished"]
    bad += [f"missing {f}" for f in ("scene/scene.xml", "meta.json", "H.npy", "metrics.json") if not (run.folder / f).exists()] + [f"missing {f}" for f in run.missing()]
    return bad + [f"pass {n} of station {s} is unexpected" for s in run.stations for n in PASSES if n not in run.passes and (run.folder / f"raw/{s}_pass{n}.npz").exists()]


def _still_pass(run: Run, station: str, number: int) -> tuple[list[str], dict, dict]:
    """What is wrong with one pass of a station, its size and largest error of length, and the number of paths of every link."""
    links = [l for l in run.links if l["station"] == station]
    if not links or not (run.folder / f"raw/{station}_pass{number}.npz").exists():
        return [], {}, {}                                      # a missing file is reported with the others
    raw = run.raw(station, number)
    if raw.num_rx != len(links):
        return [f"{raw.num_rx} users, links.json has {len(links)}"], {}, {}
    bad, worst, checked, paths = [], 0.0, 0, {}
    for l in links:
        p = run.read(l["id"], 0, number)
        with_points = p.keep(~np.isnan(p.points[:, 0, 0])) if p.points is not None and len(p) else p.keep(slice(0))
        error = _length_error(with_points, run.stations[station]["position"], l["position"])
        worst, checked, paths[l["id"]] = max(worst, error), checked + len(with_points), len(p)
    if worst > LIMITS["length_relative"]:
        bad.append(f"path length differs from c times the delay by up to {worst:.2e} (relative)")
    objects = raw.objects[raw.valid] if raw.objects is not None else np.zeros((0, 1), int)
    unknown = sorted(set(np.unique(objects[objects >= 0]).tolist()) - set(run.objects))
    if unknown:
        bad.append(f"unknown object ids {unknown}")
    if number == 3:
        bad += _transmissions(raw)
    return bad, {"links": raw.num_rx, "paths": sum(paths.values()), "with_points": checked, "max_rel_length_error": worst}, paths


def _length_error(p: Paths, station, user) -> float:
    """Largest relative difference between the length of a path through its points and c times its delay."""
    if not len(p):
        return 0.0
    count = (p.types != 0).sum(1)
    corner = np.concatenate([np.broadcast_to(np.asarray(station, float), (len(p), 1, 3)), p.points.astype(float),
                             np.broadcast_to(np.asarray(user, float), (len(p), 1, 3))], 1)
    after = np.arange(corner.shape[1])[None] > count[:, None]                       # beyond its last interaction a path is at the user
    corner[after] = np.asarray(user, float)
    length = np.linalg.norm(np.diff(corner, axis=1), axis=2).sum(1)
    return float((np.abs(length - C0 * p.tau) / np.maximum(C0 * p.tau, 1.0)).max())


def _transmissions(raw) -> list[str]:
    """The third pass holds transmitted paths only, through the objects that may transmit."""
    allowed = set((raw.meta.get("transmission") or {}).get("allowed_object_ids", []))
    through = (raw.types == REFRACTION) & raw.valid[..., None]
    other = sorted(set(np.unique(raw.objects[through]).tolist()) - allowed)
    return (["paths without a transmission"] if (raw.valid & ~through.any(-1)).any() else []) + ([f"transmission through objects {other}"] if other else [])


def _stored_channel(run: Run) -> float | None:
    """NMSE (dB) of the worst link of H.npy, rows by increasing link id, against the channel of the stored paths. None if the file
    holds other links or values that are no numbers."""
    H = np.load(run.folder / "H.npy")
    row = {k: i for i, k in enumerate(sorted(l["id"] for l in run.links))}
    if len(H) != len(row) or not np.isfinite(H).all():
        return None
    return max(nmse_db(run.channel(l["id"], device=_device()).reshape(H.shape[1:]), H[row[l["id"]]]) for l in run.links)


def _wrong_figures(run: Run, count: dict) -> list[str]:
    """What is wrong with metrics.json: its links, and the numbers of paths it was computed from. count: those that are stored."""
    stored = {m["id"]: m for m in read_json(run.folder / "metrics.json")}
    if set(stored) != set(count):
        return ["metrics.json holds other links than links.json"]
    return [f"link {k}: made from {stored[k]['n_paths']:g} paths, {n} are stored" for k, n in count.items() if stored[k]["n_paths"] != n]


def _device() -> str:
    """torch on the GPU or CPU if it is installed: a diffuse pass is long."""
    try:
        import torch
    except ImportError:
        return "numpy"
    return "cuda" if torch.cuda.is_available() else "cpu"


# ------------------------------------------------------------------------------------------------ moving runs
def _check_moving(run: Run, out: Path, gpu: bool, samples: int, diffuse_samples: int) -> dict:
    curves, errors = decode_all(run)
    save_curves(run, curves, out)
    checks = {"complete": _complete(run), "integrity": _integrity(run), "decode": _result(not errors, "no error", {
        "errors": errors[:20], "n_errors": len(errors), "rows": int(np.nansum(curves["count"]))}),
        "continuity": _continuity(run, curves), "monitor": _monitor(run)}
    if gpu:
        from .resolve import Resolver
        again = Resolver(run)
        checks["resolve"] = _solve_again(run, again, curves["power_vv"], samples)
        checks["diffuse"] = _solve_diffuse_again(run, again, diffuse_samples)
    return checks


def _complete(run: Run) -> dict:
    missing = run.missing()
    return _result(bool(run.info.get("complete")) and not missing, "complete flag set, no file missing", {
        "complete_flag": bool(run.info.get("complete")), "missing_files": missing[:20], "n_missing": len(missing), "sessions": run.info.get("sessions"),
        "seconds_total": run.info.get("seconds_total")})


def _integrity(run: Run) -> dict:
    recorded, expected = run.info.get("blocks", {}), len(run.blocks()) * len(run.stations)
    changed = []
    for name, r in recorded.items():
        f = run.folder / "paths" / f"{name}.npz"
        if not f.exists() or f.stat().st_size != r["bytes"] or sha256(f) != r["sha256"]:
            changed.append(name)
    return _result(not changed and len(recorded) == expected, "every block recorded, SHA-256 and size equal",
                   {"blocks_recorded": len(recorded), "blocks_expected": expected, "mismatched": changed[:20]})


def decode_all(run: Run) -> tuple[dict, list[str]]:
    """Decode every block, one process per station if there are several: (curves of every link (curves.py), what is wrong)."""
    steps, links = len(run.times_ms), {l["id"]: k for k, l in enumerate(run.links)}
    out, errors = Curves(len(links), 0, steps).values, []
    workers = min(len(run.stations), (os.cpu_count() or 2) // 2, int(_free_gb() / BLOCK_GB))
    with ProcessPoolExecutor(workers) if workers > 1 else nullcontext() as pool:
        for rows, values, bad in (pool.map if pool else map)(_decode_station, [str(run.folder)] * len(run.stations), run.stations):
            errors += bad
            for name, x in values.items():
                out[name][[links[k] for k in rows]] = x
    return out, errors


def _decode_station(folder: str, station: str) -> tuple[list, dict, list[str]]:
    """Every block of one station: (its link ids, their curves, what is wrong)."""
    run, errors = Run.open(folder), []
    us, last = run.store.solve_us, run.times_ms[-1]
    links = [l for l in run.links if l["station"] == station]
    tables = {n: run.store.chains(station, n) for n in run.passes if n != 2}
    classes = {n: path_class(t["types"]) for n, t in tables.items()}
    curves = Curves(len(links), int(run.times_ms[0] * 1000) // us, len(run.times_ms))
    for block in run.blocks():
        first, stop = block * 1000 // us, min((block + int(run.info["time"]["block_ms"])) * 1000 // us - 1, int(last * 1000) // us)
        for row, l in enumerate(links):
            good = {}
            for n, table in tables.items():
                where = f"{station}/{block} link {l['id']} pass {n}: "
                try:
                    good[n] = run.store.decode(l["id"], n, block)
                    wrong = _wrong_with(good[n], table, l["ue"], first, stop)
                except Exception as e:  # noqa: BLE001 (whatever it is, it is reported)
                    wrong = [f"{type(e).__name__}: {e}"]
                if wrong:
                    good.pop(n, None)
                    errors += [where + w for w in wrong]
            curves.add(row, good, classes, l["tau_ref_s"] or 0.0, first, stop)
    return [l["id"] for l in links], curves.values, errors


def _wrong_with(store: dict | None, table: dict, ue: int, first: int, stop: int) -> list[str]:
    if store is None or not len(store["kn_tick"]):
        return []
    step, chain = store["kn_tick"], store["kn_chain"]
    bad = [f"non-finite {k}" for k in ("kn_a", "kn_tau", "kn_fd", "kn_kt", "kn_kr") if not np.isfinite(store[k]).all()]
    if step.min() < first or step.max() > stop:
        bad.append("steps outside the block")
    if chain.max() >= len(table["ue"]):
        bad.append("chain beyond the table")
    elif (table["ue"][chain] != ue).any():
        bad.append("chains of another user")
    return bad


def _free_gb() -> float:
    """Memory that can be had without swapping."""
    if Path("/proc/meminfo").exists():
        with open("/proc/meminfo") as f:
            return next(int(x.split()[1]) for x in f if x.startswith("MemAvailable")) / 2 ** 20
    import ctypes
    status = (ctypes.c_ulonglong * 8)(64)                                  # MEMORYSTATUSEX: length (and load), total, free, ...
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
    return status[2] / 2 ** 30


def _continuity(run: Run, curves: dict) -> dict:
    power, there = curves["power_vv"].astype(float), curves["count"] > 0
    both = there[:, 1:] & there[:, :-1]
    step = np.where(both, np.abs(np.diff(10 * np.log10(np.maximum(power, 1e-30)), axis=1)), 0.0)
    value = {"steps": int(both.sum()), **{f"steps_over_{k}db": int((step > k).sum()) for k in (1, 3, 10)}, "step_ms": run.store.solve_us / 1000,
             "link_ticks_without_paths": int((~there).sum())}
    if both.any():
        link, at = np.unravel_index(np.argmax(step), step.shape)
        value.update(p999_db=float(np.quantile(step[both], 0.999)), worst_db=float(step.max()), worst_at={"link": run.links[link]["id"], "tick": run.times_ms[at + 1]})
    return _result(None, "information (real blockage switches give large steps; inspect the worst)", value)


def _monitor(run: Run) -> dict:
    """The run's own log: what later launches found that was missing at a time already solved."""
    rows = [json.loads(x) for x in (run.folder / "monitor.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    gaps, solved = ([r for r in rows if r.get("check") == name] for name in ("store_gap", "launch_vs_solved"))
    keys = [tuple(r.get(k) for k in ("tick", "station", "pass", "check", "launch")) for r in rows]
    alarms, looked = sum(len(r["alarm"]) for r in gaps), len(gaps) * max(1, len(run.links) // max(1, len(run.stations)))
    share, twice = alarms / max(looked, 1), len(keys) - len(set(keys))
    limit = LIMITS["store_gap_alarm_share"]
    worst = lambda rs, k: max((r[k] for r in rs), default=None)
    middle = lambda rs, k: float(np.median([r[k] for r in rs])) if rs else None
    return _result(not twice and share <= limit, f"no duplicate lines; store_gap alarms on at most {limit:.0%} of link checks", {
        "lines": len(rows), "duplicate_lines": twice, "store_gap_checks": len(gaps), "store_gap_alarms": alarms, "store_gap_alarm_share_of_link_checks": share,
        "store_gap_worst": worst(gaps, "share_max"), "store_gap_median_of_medians": middle(gaps, "share_median"),
        "launch_vs_solved_worst": worst(solved, "missed_share_max"), "launch_vs_solved_median_of_max": middle(solved, "missed_share_max")})


# ------------------------------------------------------------------------------------------------ curves
def write_curves(folder):
    """Write check/series.npz of a moving run anew, for example for one checked before it held all the curves."""
    run = Run.open(folder)
    if not run.moving:
        raise ValueError(f"{run.name} is a still scene: it has no curves over time")
    curves, errors = decode_all(run)
    if errors:
        raise ValueError(f"not every block decodes, series.npz left as it was: {errors[0]}")
    (run.folder / "check").mkdir(exist_ok=True)
    save_curves(run, curves, run.folder / "check")


def save_curves(run: Run, curves: dict, out: Path):
    t = run.info["time"]
    series = {**curves, "count": np.nan_to_num(curves["count"]).astype(np.int32), "link": np.array([l["id"] for l in run.links]), "t0": int(t["start_ms"]),
              "step_ms": run.store.solve_us / 1000}
    try:
        series.update(_gains(run))
    except Exception as e:  # noqa: BLE001 (the other curves stand without it)
        print(f"no channel gain in series.npz: {type(e).__name__}: {e}", flush=True)
    write_arrays(out / "series.npz", series)


def _gains(run: Run) -> dict:
    """gain_db [link, one value every GAIN_MS] of the run's own antennas; with the stored diffuse paths where they fit them."""
    panel, user = run.antennas()
    stored = 2 in run.passes and not any(diffuse_mismatch(s, panel, None) for s in run.stations.values())
    channels = Channels(run, Antennas(panel, user.element()), grid(run.info["system"], "rbg"), None if stored else (1, 3), device=_device())
    every = max(1, round(GAIN_MS * 1000 / run.store.solve_us))
    times, row = run.times_ms[::every].tolist(), {l["id"]: k for k, l in enumerate(run.links)}
    out = np.full((len(run.links), len(times)), np.nan, np.float32)
    for station in run.stations:
        links = [l for l in run.links if l["station"] == station]
        for i in range(0, len(times), 16):
            for c in channels.at(station, links, times[i:i + 16]):
                gain = layer_gain(c.H)
                out[row[c.link["id"]], i + c.time] = 10 * np.log10(gain) if gain > 0 else np.nan
    return {"gain_db": out, "gain_step_ms": times[1] - times[0] if len(times) > 1 else every * run.store.solve_us / 1000, "gain_diffuse": np.array("preview" if stored else "none")}


# ------------------------------------------------------------------------------------------------ solving again
def _solve_again(run: Run, again, power: np.ndarray, samples: int) -> dict:
    """Sampled links and times, solved from the chain tables and the run's own scene and world."""
    choose, rows = np.random.default_rng(20261220), []
    for k in np.linspace(0, power.shape[1] - 1, samples).round().astype(int):
        there = [l for l, p in zip(run.links, power[:, k]) if p > 0]
        if not there:
            continue
        link, t = there[choose.integers(len(there))], run.times_ms[k].item()
        for number in (n for n in run.passes if n != 2 and link["ue"] in run.users(t).ids):
            table, solved = again.table(link["station"], number)
            chains = np.nonzero(solved.at(t) & (table["ue"] == link["ue"]))[0]
            if len(chains):
                r = again.solve(link["station"], number, chains, t)
                rows.append({"link": link["id"], "tick": t, "pass": number, **_against_store(run.read(link["id"], t, number), r)})
    worst = lambda k: max((r[k] for r in rows if r[k] is not None), default=None)
    fine = bool(rows) and (worst("nmse_db") is None or worst("nmse_db") <= LIMITS["resolve_nmse_db"]) and worst("unstored_share") <= LIMITS["resolve_unstored_share"]
    return _result(fine, f"NMSE of the store against a fresh solve <= {LIMITS['resolve_nmse_db']} dB; power of solved-but-unstored chains <= "
                   f"{LIMITS['resolve_unstored_share']:.0e} of the link", {"samples": rows, "worst_nmse_db": worst("nmse_db"), "worst_unstored_share": worst("unstored_share")})


def _against_store(stored: Paths, solved: dict) -> dict:
    _, i, j = np.intersect1d(stored.chain, solved["chain"], return_indices=True)
    power = (np.abs(solved["a"].astype(np.complex128)) ** 2).sum((1, 2))
    new = np.setdiff1d(np.arange(len(power)), j)
    error = float((np.abs(stored.a[i] - solved["a"][j]) ** 2).sum()) / stored.power().sum() if len(stored) else None
    return {"stored": len(stored), "resolved": len(power), "stored_not_resolved": len(stored) - len(i), "resolved_not_stored": len(new),
            "nmse_db": None if error is None else 10 * np.log10(max(error, 1e-30)), "unstored_share": float(power[new].sum() / max(power.sum(), 1e-300))}


def _solve_diffuse_again(run: Run, again, samples: int) -> dict:
    """Sampled previews against the diffuse pass solved from its scatterers."""
    if 2 not in run.passes:
        return _result(None, "no diffuse pass", None)
    t, rows, stations = run.info["time"], [], list(run.stations)
    first, last, every = int(t["start_ms"]), int(t["stop_ms"]), int(t["preview_ms"])
    for k, p in enumerate(np.linspace(first // every, last // every, samples).round().astype(int)):
        station, when = stations[k % len(stations)], int(p) * every
        preview = run.store.preview(station, when)
        if "p2_chain" not in preview:
            continue
        table, solved = again.table(station, 2)
        chains = np.nonzero(solved.diffuse_at(when) & np.isin(table["ue"], run.users(when).ids))[0]
        r = again.solve_diffuse(station, chains, when, run.ports(station, 2).station)
        _, i, j = np.intersect1d(preview["p2_chain"], r["chain"], return_indices=True)
        rows.append({"station": station, "tick": when, "solved": len(r["chain"]), "preview": len(preview["p2_chain"]),
                     "preview_not_resolved": len(preview["p2_chain"]) - len(i), "nmse_db": nmse_db(preview["p2_a"][i], r["a"][j])})
    worst = max((r["nmse_db"] for r in rows), default=None)
    return _result(bool(rows) and worst <= LIMITS["diffuse_nmse_db"] and not any(r["preview_not_resolved"] for r in rows),
                   f"preview paths equal a fresh solve from the scatterers (NMSE <= {LIMITS['diffuse_nmse_db']} dB, none missing)",
                   {"samples": rows, "worst_nmse_db": worst})


# ------------------------------------------------------------------------------------------------ for people
def summary(record: dict, run: Run) -> str:
    """The check as a page: verdict, one line per check, sizes and times."""
    info, t = run.info, run.info.get("time")
    what = f"{t['start_ms']}–{t['stop_ms']} ms, " if t else "one instant, "
    host = f", host {info['host']}" if info.get("host") else ""
    lines = [f"# Check of {record['name']}", "", f"Verdict: **{record['verdict']}** (checked {record['checked']}). Run: {what}{len(run.stations)} stations, "
             f"{len(run.links)} links, sionna-rt {info.get('sionna_rt')}, code {info.get('code_version')}{host}.", "",
             "| Check | Verdict | Criterion | Value |", "|---|---|---|---|"]
    for name, c in record["checks"].items():
        value = {k: len(v) if k in ("samples", "passes") else v for k, v in c["value"].items()} if isinstance(c["value"], dict) else c["value"]
        lines.append(f"| {name} | {c['verdict']} | {c['criterion']} | `{json.dumps(value, default=float)[:300]}` |")
    sizes = record["sizes_bytes"]
    lines += ["", "Sizes: " + ", ".join(f"{k} {v / 2 ** 20:.0f} MB" for k, v in sizes.items()) + f"; total {sum(sizes.values()) / 2 ** 30:.2f} GB."]
    if isinstance(record["seconds"], dict):
        lines += ["", f"Time: {record['seconds_total'] or 0:.0f} s over {info.get('sessions')} session(s); per stage: "
                  + ", ".join(f"{k} {v:.0f} s" for k, v in record["seconds"].items()) + "."]
    return "\n".join(lines) + "\n"
