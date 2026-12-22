"""Write or check the job file of a run (rtlib/jobspec.py: the production settings and every field).

Usage, from the site folder:
  python -s $RTFLOW/tools/job.py static  <name> --users channels/<site>/links_v1.json [--every n] [--note "..."]
  python -s $RTFLOW/tools/job.py tracked <name> --world <id> --window <start_ms> <stop_ms> [--ues 0 3 5] [--note "..."]
  python -s $RTFLOW/tools/job.py check   <job.json> [...]
  python -s $RTFLOW/tools/job.py describe <job.json | ->      as JSON: what is wrong, what is risky, hours and disk
  python -s $RTFLOW/tools/job.py save    <job.json | ->      check a finished job and put it in its place
  python -s $RTFLOW/tools/job.py options                      as JSON: what this site offers and the production settings
A new job goes to jobs/static/<name>.json or jobs/track/<name>.json with every production setting written out, so the file
says what will run; edit it there. --server names the ssh alias of the machine that will run it. `check` prints one line
per problem and exits 1 if there is any (what is only risky is named too, and passes); scripts/pipeline.sh runs it first.
The RT viewer's New simulation page is made of options, describe and save.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib import jobspec  # noqa: E402
from rtlib.paths import site_id, site_root, site_scene  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="what", required=True)
    for kind in ("static", "tracked"):
        p = sub.add_parser(kind)
        p.add_argument("name"); p.add_argument("--note", default=""); p.add_argument("--server")
        if kind == "static":
            p.add_argument("--users", required=True, help="links or probes file, relative to the site folder")
            p.add_argument("--every", type=int, help="take every n-th user of each station")
        else:
            p.add_argument("--world", required=True)
            p.add_argument("--window", type=int, nargs=2, required=True, metavar=("START_MS", "STOP_MS"))
            p.add_argument("--ues", type=int, nargs="*")
            p.add_argument("--solve", type=float, help="ms between two solutions of every path [1]")
            p.add_argument("--discovery", type=int, help="ms between two ray launches [10]")
            p.add_argument("--blockage", choices=["cut", "knife_edge"], help="moving bodies cut a path, or shade it [cut]")
    sub.add_parser("check").add_argument("jobs", nargs="+")
    for k in ("describe", "save"):
        p = sub.add_parser(k); p.add_argument("job")
        p.add_argument("--fit", action="store_true", help="first move the spacings that depend on discovery_ms to fitting values")
    sub.add_parser("options")
    a = ap.parse_args()
    root = site_root()
    if a.what == "check":
        n = 0
        for f in a.jobs:
            job = {}
            try:
                job = json.loads(Path(f).read_text(encoding="utf-8"))
                bad = jobspec.problems(job, root)
            except (OSError, ValueError) as e:
                bad = [str(e)]
            n += len(bad)
            print(f"{f}: " + ("OK" if not bad else f"{len(bad)} problem(s)"))
            for b in bad:
                print("  - " + b)
            for b in jobspec.advice(job) if not bad else []:
                print("  careful: " + b)
        sys.exit(1 if n else 0)
    if a.what == "options":
        return print(json.dumps(options(root)))
    if a.what in ("describe", "save"):
        try:
            job = json.loads(sys.stdin.read() if a.job == "-" else Path(a.job).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            sys.exit(f"cannot read the job: {e}")
        job = jobspec.fit(job) if a.fit and isinstance(job, dict) else job
        bad = jobspec.problems(job, root)
        if a.what == "describe":
            return print(json.dumps({"job": job, "problems": bad, "advice": [] if bad else jobspec.advice(job), "estimate": None if bad else cost(job, root)}))
        return save(job, root)
    more = {"note": a.note, **({"solve_ms": a.solve} if getattr(a, "solve", None) else {}),
            **({"discovery_ms": a.discovery} if getattr(a, "discovery", None) else {}), **({"blockage": a.blockage} if getattr(a, "blockage", None) else {}), **({"server_alias": a.server} if a.server else {})}
    if a.what == "static":
        job = jobspec.new_static(a.name, a.users, site_scene(), **more, **({"part": [0, a.every]} if a.every else {}))
    else:
        job = jobspec.new_tracked(a.name, a.world, *a.window, site_scene(), **more, **({"ues": a.ues} if a.ues else {}))
    save(jobspec.fit(job), root)


def place(job: dict, root: Path) -> Path:
    return root / ("jobs/track" if jobspec.is_tracked(job) else "jobs/static") / f"{job['name']}.json"


def save(job: dict, root: Path):
    bad = jobspec.problems(job, root)
    if bad:
        sys.exit("not written:\n" + "\n".join("  - " + b for b in bad))
    out = place(job, root)
    if out.exists():
        sys.exit(f"{out} exists; choose another name or edit it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(job, indent=1), encoding="utf-8", newline="\n")
    print(f"wrote {out}")
    for b in jobspec.advice(job):
        print("careful: " + b)
    e = cost(job, root)
    print(f"about {e['seconds'] / 3600:.1f} h on {e['on']}, {e['bytes'] / 2 ** 30:.1f} GB\n"
          f"run it on a server: scripts/pipeline.sh {out.relative_to(root).as_posix()} <projects_root> <gpu>")


def cost(job: dict, root: Path) -> dict:
    """rtlib.estimate for the users and stations the job really has."""
    from rtlib.estimate import estimate
    base = root / f"channels/{site_id()}"
    if jobspec.is_tracked(job):
        users = len(job["ues"]) if job.get("ues") else len(world(base / "worlds" / str(job["world"].get("id")))["users"] or [0])
        names = job.get("stations") or stations(root, job)
    else:
        d = json.loads((root / job["probes"]).read_text(encoding="utf-8"))
        names = [job["bs"]] if isinstance(job.get("bs"), str) else job.get("bs") or [b["name"] for b in d["base_stations"]]
        rows = d.get("links") if isinstance(d.get("links"), list) else d.get("probes") or []
        users = -(-len(rows) // max(len(d["base_stations"]), 1) // int((job.get("part") or [0, 1])[1]))
        users = min(users, job.get("max_probes_per_bs") or users)
    return estimate(job, max(users, 1), max(len(names), 1))


def stations(root: Path, job: dict | None = None) -> list[str]:
    f = root / ((job or {}).get("stations_file") or f"channels/{site_id()}/links_v1.json")
    if f.exists():
        return [b["name"] for b in json.loads(f.read_text(encoding="utf-8"))["base_stations"]]
    from rtlib.layout import base_stations, load_layout
    return [b["name"] for b in base_stations(load_layout(version=None))]


def world(d: Path) -> dict | None:
    """{id, duration_ms, users, bodies: {class: count}} of a generated world, or None."""
    f = d / "data" / "agents.json"
    if not f.exists():
        return None
    m = json.loads(f.read_text(encoding="utf-8")); n: dict = {}
    for x in m["agents"]:
        n[x.get("class", x["asset_id"])] = n.get(x.get("class", x["asset_id"]), 0) + 1
    return {"id": d.name, "duration_ms": m.get("duration_ms"), "users": [u["id"] for u in m["ues"]], "bodies": n}


def options(root: Path) -> dict:
    """What a new simulation can choose from at this site, and the production settings."""
    base = root / f"channels/{site_id()}"
    users = []
    for f in sorted(base.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        if isinstance(d, dict) and d.get("base_stations") and any(isinstance(d.get(k), list) for k in ("links", "probes")):
            users.append({"file": f.relative_to(root).as_posix(), "users": len(next(d[k] for k in ("links", "probes") if isinstance(d.get(k), list))),
                          "stations": [b["name"] for b in d["base_stations"]]})
    sc = site_scene()
    return {"site": site_id(), "root": str(root), "scene": sc, "stations": stations(root), "users_files": users,
            "worlds": [w for d in sorted((base / "worlds").glob("*")) if d.is_dir() and (w := world(d))],
            "tracked": jobspec.new_tracked("", "", 0, 1000, sc), "static": jobspec.new_static("", "", sc), "intervals": jobspec.INTERVALS,
            "names": sorted({f.stem for k in ("static", "track") for f in (root / "jobs" / k).glob("*.json")})}


if __name__ == "__main__":
    main()
