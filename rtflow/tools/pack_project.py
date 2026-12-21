"""Make a finished tracked run a self-contained RT viewer project (TRACK_PIPELINE.md, step "pack").

The project folder already holds the run at runs/<site>/<name>/ (track_run.py writes it there). This adds:
    .rtviewer            manifest (rt_viewer/PROJECT_FORMAT.md): runs folder, formats, the project's own rtlib
    rtlib/               the rtlib the run was written with (the viewer imports it; a later rtflow may differ)
    code/                job file, track_run.py, track_check.py, pack_project.py, CODE_VERSION: what made the run
    docs/                RUN_FORMAT_4.md, TRACK_PIPELINE.md
    PROVENANCE.json      engine version, host, code version, job, timings, check verdict, sizes
    README.md            what the project is and how to open, check and export it
    CHECK.md             copy of runs/<site>/<name>/check/SUMMARY.md
Usage (from the site folder): python -s <rtflow>/tools/pack_project.py <project_dir> <job.json>
"""
from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE))
from rtlib.paths import code_version  # noqa: E402


def main():
    proj, job_path = Path(sys.argv[1]), Path(sys.argv[2])
    job = json.loads(job_path.read_text())
    site = job.get("site", "campus_pku")
    run_dir = proj / "runs" / site / job["name"]
    info = json.loads((run_dir / "run.json").read_text())
    if not info.get("complete"):
        sys.exit(f"{run_dir} is not complete")
    shutil.rmtree(proj / "rtlib", ignore_errors=True)
    shutil.copytree(CODE / "rtlib", proj / "rtlib", ignore=shutil.ignore_patterns("__pycache__"))
    (proj / "code").mkdir(exist_ok=True)
    for f in ("tools/track_run.py", "tools/track_check.py", "tools/pack_project.py", "tools/track_export.py",
              "tools/track_common.py"):
        shutil.copy(CODE / f, proj / "code" / Path(f).name)
    (proj / "code" / "CODE_VERSION").write_text((info.get("code_version") or code_version() or "unknown") + "\n")
    shutil.copy(job_path, proj / "code" / "job.json")
    (proj / "docs").mkdir(exist_ok=True)
    for f in ("RUN_FORMAT_4.md", "TRACK_PIPELINE.md"):
        shutil.copy(CODE / "docs" / f, proj / "docs" / f)
    chk = run_dir / "check" / "check.json"
    check = json.loads(chk.read_text()) if chk.exists() else None
    if (run_dir / "check" / "SUMMARY.md").exists():
        shutil.copy(run_dir / "check" / "SUMMARY.md", proj / "CHECK.md")
    manifest = {"rtviewer": 1, "name": job["name"],
                "description": f"Tracked world run {job['name']}: {job.get('note', '')}",
                "maintainer": "rtflow (sionna-rt-weber)", "runs": ["runs"],
                "formats": {"campus_rt.rt_run/4": "docs/RUN_FORMAT_4.md"}, "library": {"rtlib": "."},
                "default_run": f"{site}/{job['name']}"}
    (proj / ".rtviewer").write_text(json.dumps(manifest, indent=1))
    sizes = {p.name: sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) for p in run_dir.iterdir() if p.is_dir()}
    prov = {"project": job["name"], "packed": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "host": info.get("host"),
            "sionna_rt": info.get("sionna_rt"), "code_version": info.get("code_version"),
            "window_ms": [info["time"]["start_ms"], info["time"]["stop_ms"]], "stations": info["stations"],
            "ue_ids": info.get("ue_ids"), "links": info["links"], "seconds_total": info.get("seconds_total"),
            "sessions": info.get("sessions"), "gpu_peak_mib": info.get("gpu_peak_mib"),
            "check_verdict": check["verdict"] if check else None, "sizes_bytes": sizes, "job": job,
            # where the project was made (server commands of the viewer's export use it); the ssh alias is the one
            # of the owner's computer (job field server_alias, default sionna48)
            "server": {"alias": job.get("server_alias", "sionna48"), "project_dir": str(proj.resolve()),
                       "run_dir": str(run_dir.resolve())}}
    (proj / "PROVENANCE.json").write_text(json.dumps(prov, indent=1))
    t = info["time"]
    (proj / "README.md").write_text(f"""# {job['name']}

A tracked world run as a self-contained RT viewer project: {t['start_ms']}–{t['stop_ms']} ms of world
`{job['world'].get('id')}`, stations {', '.join(info['stations'])}, UEs {info.get('ue_ids')}, {info['links']} links,
every first-pass path stored at 1 ms, diffuse pass stored as its scatterer set (re-solved on export).
{job.get('note', '')}

- Check verdict: **{check['verdict'] if check else 'not checked'}** (CHECK.md; criteria in docs/TRACK_PIPELINE.md).
- Engine sionna-rt {info.get('sionna_rt')}, rtflow code {info.get('code_version')}, host {info.get('host')}.
- Open: start the viewer (`rt_viewer/start_viewer.cmd`), Project +, give this folder; or
  `python -s server.py --project <this folder>` from rt_viewer.
- Export: the viewer's Run panel (Export tab) writes channels and paths to `exports/` in this folder.
- Format: docs/RUN_FORMAT_4.md. What made it: code/ (job.json, track_run.py) and PROVENANCE.json.
""")
    print(f"packed {proj}")


if __name__ == "__main__":
    main()
