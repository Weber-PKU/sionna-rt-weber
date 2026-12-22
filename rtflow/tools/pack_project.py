"""Make a run, tracked or static, a standard self-contained RT viewer project (docs/PROJECT.md), or bring an earlier
project up to the current standard.

Usage: python -s <rtflow>/tools/pack_project.py <project_dir> [<job.json>] [--run <run_dir>]
    <job.json>        the job that made the run; without it the project's own job.json is used
    --run <run_dir>   copy this finished run into the project first (otherwise it already is at runs/<site>/<name>/)

Packing again is safe: the run, its job, code/ (the tools that made it) and exports/ are kept; the manifest, the reader
(rtlib/), docs/, README.md, CHECK.md and PROVENANCE.json are written anew. tools/check_project.py checks the result.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import code_version, site_id  # noqa: E402

HOME = "https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main"
LAYOUT = 1                                            # version of docs/PROJECT.md
KINDS = {"campus_rt.rt_run/1": "static", "campus_rt.rt_run/2": "static", "campus_rt.rt_run/4": "tracked", "campus_rt.rt_run/5": "tracked"}
FORMAT_DOCS = {"campus_rt.rt_run/1": ["RUN_FORMAT.md"], "campus_rt.rt_run/2": ["RUN_FORMAT_2.md", "RUN_FORMAT.md"],
               "campus_rt.rt_run/4": ["RUN_FORMAT_4.md"], "campus_rt.rt_run/5": ["RUN_FORMAT_4.md"]}
TOOLS = {"static": ["stage3_run.py", "check_run.py", "job.py", "pack_project.py"],
         "tracked": ["track_run.py", "track_check.py", "track_common.py", "track_export.py", "job.py", "pack_project.py"]}
DOCS = {"static": ["PROJECT.md", "EXPORT_FORMAT.md", "STATIC_PIPELINE.md"], "tracked": ["PROJECT.md", "EXPORT_FORMAT.md", "TRACK_PIPELINE.md"]}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def travelling(text: str, packed: list) -> str:
    """A document as it goes into a project: links to files that do not come along point to the repository."""
    def link(m):
        path, anchor = m[1], m[2] or ""
        if path in packed or path.startswith(("http", "#")):
            return m[0]
        parts = ["rtflow", "docs"]
        for p in path.split("/"):
            parts.pop() if p == ".." else parts.append(p)
        return f"]({HOME}/{'/'.join(parts)}{anchor})"
    return re.sub(r"\]\(([^)#\s]+)(#[^)]*)?\)", link, text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("project", type=Path); ap.add_argument("job", type=Path, nargs="?"); ap.add_argument("--run", type=Path)
    a = ap.parse_args()
    proj = a.project
    job_path = a.job or proj / "job.json"
    job = read(job_path) or sys.exit(f"no job file at {job_path}")
    name = job["name"]
    found = [f.parent.parent.name for f in proj.glob(f"runs/*/{name}/run.json")]         # the project's own run says its site
    site = job.get("site") or (found[0] if len(found) == 1 else None) or site_id()
    run_dir = proj / "runs" / site / name
    if a.run and not run_dir.exists():
        shutil.copytree(a.run, run_dir)
    info = read(run_dir / "run.json") or sys.exit(f"no run at {run_dir}")
    kind = KINDS.get(info["format"]) or sys.exit(f"{run_dir}: {info['format']} is neither a static nor a tracked run")
    if not info.get("complete", kind == "static"):
        sys.exit(f"{run_dir} is not complete")
    old = read(proj / "PROVENANCE.json")

    if job_path.resolve() != (proj / "job.json").resolve():
        shutil.copy(job_path, proj / "job.json")
    # the reader: this rtflow's, which reads every earlier run of the format
    shutil.rmtree(proj / "rtlib", ignore_errors=True)
    shutil.copytree(CODE / "rtlib", proj / "rtlib", ignore=shutil.ignore_patterns("__pycache__"))
    # the tools that made the run: copied once, when the run is first packed
    if not (proj / "code").exists():
        (proj / "code").mkdir()
        for f in TOOLS[kind]:
            shutil.copy(CODE / "tools" / f, proj / "code" / f)
        (proj / "code" / "CODE_VERSION").write_text((info.get("code_version") or code_version() or "unknown") + "\n")
    (proj / "code" / "job.json").unlink(missing_ok=True)                   # earlier layout: a second copy of job.json
    shutil.rmtree(proj / "code" / "__pycache__", ignore_errors=True)
    shutil.rmtree(proj / "docs", ignore_errors=True); (proj / "docs").mkdir()
    docs = FORMAT_DOCS[info["format"]] + DOCS[kind]
    for f in docs:
        (proj / "docs" / f).write_text(travelling((CODE / "docs" / f).read_text(encoding="utf-8"), docs), encoding="utf-8", newline="\n")
    (proj / "exports").mkdir(exist_ok=True)
    check = read(run_dir / "check" / "check.json")
    (proj / "CHECK.md").unlink(missing_ok=True)
    if (run_dir / "check" / "SUMMARY.md").exists():
        shutil.copy(run_dir / "check" / "SUMMARY.md", proj / "CHECK.md")

    note = job.get("note", "")
    (proj / ".rtviewer").write_text(json.dumps(
        {"rtviewer": 1, "layout": LAYOUT, "kind": kind, "name": name, "description": note,
         "maintainer": "rtflow (sionna-rt-weber)", "runs": ["runs"],
         "formats": {info["format"]: "docs/" + FORMAT_DOCS[info["format"]][0]}, "library": {"rtlib": "."},
         "default_run": f"{site}/{name}"}, indent=1, ensure_ascii=False), encoding="utf-8")

    links = read(run_dir / "links.json")
    files = {f.relative_to(proj).as_posix(): [f.stat().st_size, sha256(f)]
             for f in sorted(run_dir.rglob("*")) if f.is_file()}
    T = info.get("time") or {}
    server = old.get("server") or {"alias": job.get("server_alias"), "project_dir": str(proj.resolve()),
                                   "run_dir": str(run_dir.resolve()), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    now = time.strftime("%Y-%m-%d %H:%M:%S %z")
    prov = {"layout": LAYOUT, "kind": kind, "project": name, "site": site, "packed": old.get("packed", now),
            "made_with": {k: info.get(k) for k in ("sionna_rt", "code_version", "site_version", "host", "created",
                                                   "gpu_peak_mib", "sessions")} |
                         {"seconds": info.get("seconds_total", info.get("seconds"))},
            "scene": {**(info.get("scene") or {}), "library_version": info.get("library_version")},
            "system": info.get("system"), "stations": info["stations"], "links": len(links),
            **({"window_ms": [T["start_ms"], T["stop_ms"]], "ue_ids": info.get("ue_ids")} if kind == "tracked" else {}),
            "check": {"verdict": check.get("verdict"), "checked": check.get("checked")} if check else None,
            "reader": {"rtflow": code_version(), "date": now}, "server": server, "job": job,
            "run_files": files}
    (proj / "PROVENANCE.json").write_text(json.dumps(prov, indent=1, ensure_ascii=False), encoding="utf-8")
    (proj / "README.md").write_text(readme(name, kind, note, info, prov, len(links)), encoding="utf-8")
    print(f"packed {proj} ({kind}, {len(files)} run files, {sum(v[0] for v in files.values()) / 2 ** 20:.0f} MiB)")


def readme(name, kind, note, info, prov, n_links) -> str:
    T = info.get("time") or {}
    what = (f"{(T['stop_ms'] - T['start_ms']) / 1000:g} s of a moving world, every path stored every {T.get('solve_ms', 1):g} ms"
            if kind == "tracked" else "users at fixed positions, one snapshot")
    export = (f"- **Export:** the Export view: tick links{', choose a time range' if kind == 'tracked' else ''}; results go to `exports/` "
              "(docs/EXPORT_FORMAT.md).\n")
    p, sc = info["system"]["panel"], prov["scene"]
    return f"""# {name}

A **{kind}** ray-tracing project: {what}. {n_links} links from stations {', '.join(info['stations'])}.

{note}

- **Open:** in the RT viewer, Project +, give this folder.
{export}- **Check:** {(prov['check'] or {}).get('verdict') or 'not checked'} (CHECK.md).
- **Scene:** {info.get('site')} {sc.get('version')}/{sc.get('rt_dir', 'rt')}/{sc.get('detail', 'simple')}, material library v{sc.get('library_version')}.
- **Antennas as run:** {p['num_rows']} x {p['num_cols']} {p['pattern']}, {p['polarization']}; user {info['system']['ue']['polarization']}.
- **Made with:** sionna-rt {info.get('sionna_rt')}, rtflow {info.get('code_version')}, on {info.get('host')}.

The folder layout is described in docs/PROJECT.md, the run's files in docs/{FORMAT_DOCS[info['format']][0]}.
"""


if __name__ == "__main__":
    main()
