"""Finished: is the run whole, did it pass its check, does it open, and what did every link get?"""
from __future__ import annotations

import numpy as np

from ..data.check import LIMITS
from ..data.files import read_json, sha256
from ..data.project import project_problems
from ..data.run import Run
from ..engine.progress import duration
from .computer import gb
from .report import SOUND, Report

TIMES = 200                             # at which it is looked who is there and has paths
FEW = 0.1                               # links without any path that a scene may well have
FETCH = "Fetch the project again from where it was made. If this is where it was made, tell the person: the run has to be made again."


def judge_finished(state) -> Report:
    """The report on a complete run, or the project that holds it (state: during.State)."""
    report = Report("project" if state.is_project else "run", state.name, SOUND)
    try:
        run = Run.open(state.run)
    except (ValueError, OSError, KeyError) as e:
        report.wrong("run", f"it does not open: {e}", FETCH)
        return report
    report.next = "Look at it in the RT viewer, or read it in Python: Run.open(...)."
    report.headline = _headline(state)
    for look in (_files, _check, _opens, _links):
        try:
            look(report, state, run)
        except Exception as e:  # noqa: BLE001 (a damaged file can fail anywhere, and is what the doctor is there to find)
            report.wrong("reading", f"a record of the run cannot be read: {type(e).__name__}: {e}", FETCH)
    return report


def _headline(state) -> str:
    info, size = state.info, sum(f.stat().st_size for f in state.folder.rglob("*") if f.is_file())
    seconds = info.get("seconds_total", info.get("seconds"))
    took = f" after {duration(seconds)}" if isinstance(seconds, (int, float)) else ""
    made = info.get("created")
    return f"finished{f' {made}' if made else ''}{took}, {gb(size)}"


def _files(report: Report, state, run: Run):
    """Every file against its record. Exports are not the run: one that is unfinished is only worth a look."""
    if state.is_project:
        problems = project_problems(state.folder)
        count = len(read_json(state.folder / "PROVENANCE.json", {}).get("run_files", {}))
    else:
        blocks = run.info.get("blocks") or {}
        problems = [f"missing {f}" for f in run.missing()]
        problems += [f"changed: paths/{name}.npz" for name, r in blocks.items() if (f := run.folder / "paths" / f"{name}.npz").exists() and sha256(f) != r["sha256"]]
        count = len(blocks)
    problems = [p for p in problems if "its check" not in p and "never checked" not in p]                            # said by the next point
    for p in (p for p in problems if p.startswith("exports/")):
        report.look("export", p, "The run itself is not touched by this. Write the export again, or remove it in the viewer.")
    broken = [p for p in problems if not p.startswith("exports/")]
    for p in broken:
        report.wrong("files", p, FETCH)
    if not broken:
        report.ok("files", f"complete; {count} files have the size and SHA-256 of their record")


def _check(report: Report, state, run: Run):
    """What the acceptance check found (data/check.py)."""
    record = read_json(state.run / "check" / "check.json")
    if record is None:
        return report.look("check", "it was never checked", f"Check it: sim check {state.run}" + (f", then sim pack {state.folder}" if state.is_project else ""))
    failed = {name: c for name, c in record["checks"].items() if c["verdict"] == "FAIL"}
    for name, c in failed.items():
        report.wrong("check", f"{name} failed; it asks: {c['criterion']}", f"Do not use the results. Report it with the file {state.run / 'check' / 'SUMMARY.md'}.")
    if not failed:
        report.ok("check", f"passed on {record['checked']}: {', '.join(record['checks'])}")
    late = ((record["checks"].get("monitor") or {}).get("value") or {}).get("store_gap_alarm_share_of_link_checks")
    if late is not None:
        report.ok("late", f"{late:.1%} of the looks found a path that should have been found before; up to {LIMITS['store_gap_alarm_share']:.0%} is usual")


def _opens(report: Report, state, run: Run):
    """Whether the channel of a link can be computed from what is stored."""
    try:
        t = run.times_ms[len(run.times_ms) // 2]
        H = run.channel(run.links[0]["id"], t_ms=t) if run.moving else run.channel(run.links[0]["id"])
        fine = np.isfinite(H).all()
    except Exception as e:  # noqa: BLE001 (whatever it is, it is reported)
        return report.wrong("reading", f"the channel of a link cannot be computed: {type(e).__name__}: {e}", FETCH)
    if not fine:
        return report.wrong("reading", "the channel of a link holds values that are no numbers", "Do not use the results, and report it.")
    report.ok("reading", "it opens, and the channel of a link can be computed")


# ------------------------------------------------------------------------------------------------ the links
def _links(report: Report, state, run: Run):
    """What every link got, and whether that fits the picture."""
    rows = report.links = links_of(run)
    if rows is None:
        return report.ok("links", f"{len(run.links)}; their figures come with the check")
    name = lambda l: f"{l['id']} ({l['station']}, user {l['user']})"
    some = lambda ls: ", ".join(map(name, ls[:5])) + (f" and {len(ls) - 5} more" if len(ls) > 5 else "")
    empty = [l for l in rows if not l["has_paths"]]
    blind = [l for l in rows if l.get("sees_station") and not l["line_of_sight"]]
    if blind:
        report.look("links", f"no direct path, though the users file says the station is in sight: {some(blind)}", "Tell the person: the scene and the users file do not fit together.")
    if len(empty) > FEW * len(rows):
        report.look("links", f"{len(empty)} of {len(rows)} links have no path at any time: {some(empty)}",
                    "Tell the person. Users out of reach are normal. Users inside a building are not, nor is a station in a wrong place; and into a car paths come only with a third pass.")
    elif empty:
        report.ok("links", f"{len(rows)}; without any path: {some(empty)}. Such a user is out of reach, or inside something")
    elif not blind:
        whole = sum(l["has_paths"] == 1 for l in rows)
        report.ok("links", f"{len(rows)}, " + ("all with paths at every time" if whole == len(rows) else f"{whole} with paths at every time, the others at times"))


def links_of(run: Run) -> list[dict] | None:
    """[{id, station, user, has_paths and line_of_sight (shares of the time that the user is there), gain_db and its range, paths}]. None if a
    moving run has no curves over time, which its check writes."""
    return _over_time(run) if run.moving else _at_once(run)


def _at_once(run: Run) -> list[dict]:
    figures = {m["id"]: m for m in read_json(run.folder / "metrics.json", [])}
    return [{"id": l["id"], "station": l["station"], "user": l["ue"], "has_paths": float(m["n_paths"] > 0), "line_of_sight": float(m.get("has_los") or 0),
             "gain_db": m.get("path_gain_db"), "paths": m["n_paths"], "sees_station": l.get("los")} for l in run.links if (m := figures.get(l["id"]))]


def _over_time(run: Run) -> list[dict] | None:
    if not (run.folder / "check" / "series.npz").exists():
        return None
    c, at = run.curves(), np.unique(np.linspace(0, len(run.times_ms) - 1, TIMES).round().astype(int))
    there = {u: np.zeros(len(at), bool) for u in {l["ue"] for l in run.links}}
    for k, i in enumerate(at):
        for u in run.users(run.times_ms[i]).ids:
            if u in there:
                there[u][k] = True
    out = []
    for row, l in enumerate(run.links):
        here = at[there[l["ue"]]]
        power, paths = c["power_v"][row, here], c["count"][row, here]
        gain = 10 * np.log10(power[power > 0]) if (power > 0).any() else np.array([np.nan])
        low, middle, high = (float(x) if np.isfinite(x) else None for x in np.percentile(gain, (5, 50, 95)))
        out.append({"id": l["id"], "station": l["station"], "user": l["ue"], "has_paths": float((paths > 0).mean()) if len(here) else 0.0,
                    "line_of_sight": float((c["los"][row, here] > 0).mean()) if len(here) else 0.0,
                    "gain_db": middle, "gain_db_low": low, "gain_db_high": high, "paths": float(paths.mean()) if len(here) else 0.0})
    return out
