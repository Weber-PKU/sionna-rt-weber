"""Write or check the job file of a run (rtlib/jobspec.py: the production settings and every field).

Usage, from the site folder:
  python -s $RTFLOW/tools/job.py static  <name> --users channels/<site>/links_v1.json [--every n] [--note "..."]
  python -s $RTFLOW/tools/job.py tracked <name> --world <id> --window <start_ms> <stop_ms> [--ues 0 3 5] [--note "..."]
  python -s $RTFLOW/tools/job.py check   <job.json> [...]
A new job goes to jobs/static/<name>.json or jobs/track/<name>.json with every production setting written out, so the file
says what will run; edit it there. --server names the ssh alias of the machine that will run it. `check` prints one line
per problem and exits 1 if there is any; scripts/pipeline.sh runs it first.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib import jobspec  # noqa: E402
from rtlib.paths import site_root, site_scene  # noqa: E402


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
    sub.add_parser("check").add_argument("jobs", nargs="+")
    a = ap.parse_args()
    root = site_root()
    if a.what == "check":
        n = 0
        for f in a.jobs:
            try:
                bad = jobspec.problems(json.loads(Path(f).read_text(encoding="utf-8")), root)
            except (OSError, ValueError) as e:
                bad = [str(e)]
            n += len(bad)
            print(f"{f}: " + ("OK" if not bad else f"{len(bad)} problem(s)"))
            for b in bad:
                print("  - " + b)
        sys.exit(1 if n else 0)
    more = {"note": a.note, **({"server_alias": a.server} if a.server else {})}
    if a.what == "static":
        job = jobspec.new_static(a.name, a.users, site_scene(), **more, **({"part": [0, a.every]} if a.every else {}))
        out = root / "jobs/static" / f"{a.name}.json"
    else:
        job = jobspec.new_tracked(a.name, a.world, *a.window, site_scene(), **more, **({"ues": a.ues} if a.ues else {}))
        out = root / "jobs/track" / f"{a.name}.json"
    bad = jobspec.problems(job, root)
    if bad:
        sys.exit("not written:\n" + "\n".join("  - " + b for b in bad))
    if out.exists():
        sys.exit(f"{out} exists; choose another name or edit it")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(job, indent=1), encoding="utf-8")
    print(f"wrote {out}\nrun it on a server: scripts/pipeline.sh {out.relative_to(root).as_posix()} <projects_root> <gpu>")


if __name__ == "__main__":
    main()
