"""Projects: one run with everything needed to look at it, check it and export from it, on any computer.

    pack_project("projects/my_run", run="runs/x/my_run", job="jobs/static/my_run.json")
    project_problems("projects/my_run")        what is not as it should be; an empty list for a sound project

doc/source/simulation/project.md of the repository describes the folder. Packing again is safe: the run, code/ and exports/ are kept, the manifest,
the reader (rtlib/), docs/ and the pages are written anew. Whatever fails on the way leaves the project as it was.
"""
from __future__ import annotations

import importlib
import importlib.util
import json
import os
import re
import shutil
import sys
from pathlib import Path

from . import site
from .export import export_problems
from .exportlock import writing
from .files import now, read_json, sha256, write_json, write_text
from .jobspec import Job
from .formats import MOVING, STILL
from .run import Run

LAYOUT = 1
PAGES = ("run_format.md", "project.md", "antennas.md", "export.md")
MANUAL = "https://github.com/Weber-PKU/sionna-rt-weber/blob/weber/main/doc/source/simulation"
KINDS = {STILL: "static", MOVING: "tracked"}
REQUIRED = {".rtviewer", "README.md", "CHECK.md", "PROVENANCE.json", "job.json", "code", "docs", "exports", "rtlib", "runs"}
OPTIONAL = {"STATUS", "pipeline.json", "pipeline.lock", "pipeline.log", "DOCTOR.md", "visual"}
STAGE = ".packing"            # where a packing prepares what is new
READER = ("rawpaths", "synth", "trackrun", "exportspec")          # modules a viewer needs of rtlib


class ProjectError(ValueError):
    """The project cannot be packed; the message says why."""


# ------------------------------------------------------------------------------------------------ packing
def pack_project(project, job=None, run=None) -> dict:
    """Make `project` a standard project, or renew what packing writes. Returns its record (PROVENANCE.json).

    job   the job file that made the run; by default the one that the run keeps, or the project's own job.json
    run   a finished run to copy in first; by default the project already holds it at runs/<site>/<name>/

    A project holds one run for good: another run, or a job that did not make this one, is refused before anything is touched.
    All that is new is prepared in <project>/.packing and checked there. Only then it takes the place of what was there before."""
    project, run = Path(project), None if run is None else Path(run)
    if run is None and not project.is_dir():
        raise ProjectError(f"no project at {project}, and no run to make one of")
    new = not project.exists()
    try:
        with writing(project, "pack.lock", tidy=False):
            return _pack(project, job, run)
    finally:
        if new and not any(project.iterdir()):                                      # refused: nothing has come of it
            project.rmdir()


def _pack(project: Path, job, run: Path | None) -> dict:
    stage = project / STAGE
    _clear(project, stage)
    source = _held(project) if run is None else _finished(run)
    folder = _place_for(project, source)
    job, job_text = _job_for(project, source, job)
    try:
        _prepare(project, stage, source, folder)
        for name in ("rtlib", "docs", "code", "visual"):
            if (stage / name).exists():
                _put(stage / name, project / name, stage)
        if (stage / "run").exists():
            folder.parent.mkdir(parents=True, exist_ok=True)
            _put(stage / "run", folder, stage)
    finally:
        _clear(project, stage)
    (project / "exports").mkdir(exist_ok=True)
    write_text(project / "job.json", job_text)
    return _write_pages(project, folder, job, source.info)


def renew(project: Path, public: bool = False) -> dict:
    """Write the manifest, the pages and the record of a project anew for the run and the job it holds. public: without where and on
    which computer it was made (publish.py)."""
    run = _held(project)
    return _write_pages(project, run.folder, Job(read_json(project / "job.json")), run.info, public)


def _clear(project: Path, stage: Path):
    """Remove what is left of a packing. If it was cut off between taking an old folder away and putting the new one there, the
    old one comes back first."""
    for old in stage.glob("*.old") if stage.is_dir() else ():
        if not (project / old.stem).exists():
            old.rename(project / old.stem)
    shutil.rmtree(stage, ignore_errors=True)


def _put(new: Path, place: Path, stage: Path):
    """Give a finished folder its place. The old one is only moved aside, and moved back if this fails."""
    old = stage / f"{place.name}.old"
    if place.exists():
        place.rename(old)
    try:
        new.rename(place)
    except OSError:
        if old.exists():
            old.rename(place)
        raise


def _finished(folder: Path) -> Run:
    """The run in a folder, if it can be a project."""
    run = Run.open(folder)
    if not run.complete:
        raise ProjectError(f"{folder} is not complete")
    missing = run.missing()
    if missing:
        raise ProjectError(f"{folder} is damaged: {missing[0]} is missing" + (f", and {len(missing) - 1} more" if missing[1:] else ""))
    return run


def _held(project: Path) -> Run:
    """The run that a project already holds."""
    runs = [f.parent for f in project.glob("runs/*/*/run.json")]
    if len(runs) != 1:
        raise ProjectError(f"{project} holds {len(runs) or 'no'} runs; it must hold one" if len(runs) > 1 else f"no run in {project}")
    return _finished(runs[0])


def _place_for(project: Path, source: Run) -> Path:
    """Where the run belongs in the project. ProjectError if the project holds another one, or a copy that is not whole."""
    folder = project / "runs" / (source.info.get("site") or site.site_id()) / source.name
    for held in project.glob("runs/*/*/run.json"):
        there = Run.open(held.parent)
        if there.identity != source.identity:
            raise ProjectError(f"{project} already holds another run ({there.name}, made {there.info.get('created')}); give this one a project of its own")
    if folder.exists() and folder.resolve() != source.folder.resolve():
        ours, theirs = _sizes(folder), _sizes(source.folder)
        wrong = [f for f in theirs if ours.get(f) != theirs[f] and not f.startswith("check/")]
        if wrong:
            raise ProjectError(f"the copy of this run in {folder} is not whole ({wrong[0]}): remove that folder and pack again")
    return folder


def _job_for(project: Path, run: Run, given) -> tuple[Job, str]:
    """The job of the run and the text of its file. ProjectError if the job that is given, or the one the project has, did not make
    this run."""
    kept, file = run.folder / "job.json", Path(given) if given else project / "job.json"
    if not kept.exists():
        raise ProjectError(f"{run.folder} is damaged: job.json is missing")
    if not file.exists():
        if given:
            raise ProjectError(f"no job file at {file}")
        file = kept
    text = file.read_text(encoding="utf-8")
    job = Job(json.loads(text))
    differ = job.differences(Job(read_json(kept)))
    if differ:
        raise ProjectError(f"{file} is not the job that made this run: it differs in {', '.join(differ)}")
    return job, text


def _prepare(project: Path, stage: Path, source: Run, folder: Path):
    """Everything new, whole and checked, in the stage."""
    stage.mkdir()
    if not folder.exists():
        shutil.copytree(source.folder, stage / "run", ignore=shutil.ignore_patterns("*.lock", "*.new"))
        copy = _inventory(stage / "run")
        broken = [f for f, x in _inventory(source.folder).items() if copy.get(f) != x]
        if broken:
            raise ProjectError(f"{broken[0]} was not copied rightly")
    shutil.copytree(Path(__file__).resolve().parent, stage / "rtlib", ignore=shutil.ignore_patterns("__pycache__"))
    _write_docs(stage / "docs")
    if not (project / "code").exists():
        _copy_code(stage / "code")
    _copy_visual(stage / "visual", source.info)
    wrong = _reader(stage / "rtlib")
    if wrong:
        raise ProjectError(wrong[0])


def _sizes(folder: Path) -> dict:
    return {f.relative_to(folder).as_posix(): f.stat().st_size for f in sorted(folder.rglob("*"))
            if f.is_file() and f.suffix not in (".lock", ".new") and "__pycache__" not in f.parts}


def _inventory(folder: Path) -> dict:
    """{file: [bytes, SHA-256]} of a run."""
    return {name: [size, sha256(folder / name)] for name, size in _sizes(folder).items()}


def _write_docs(docs: Path):
    """docs/: the pages of the manual about the files of a project. Their links to other pages lead to the web. Where the
    manual is not at hand (an installed package) all of them do."""
    manual = site.CODE.parents[3] / "doc" / "source" / "simulation"
    docs.mkdir()
    for page in PAGES:
        if (manual / page).exists():
            text = (manual / page).read_text(encoding="utf-8")
            text = re.sub(r"\]\((?!https?:|#)([^)]+)\)", lambda m: m[0] if m[1].split("#")[0] in PAGES else f"]({MANUAL}/{m[1]})", text)
        else:
            text = f"This page is at {MANUAL}/{page}\n"
        (docs / page).write_text(text, encoding="utf-8", newline="\n")


def _copy_code(code: Path):
    """code/: the engine at hand and its commit. It is copied once, when the run is first packed. That is not always the engine that
    made the run, so PROVENANCE.json tells whether both are of one commit."""
    shutil.copytree(site.CODE, code / "sim", ignore=shutil.ignore_patterns("__pycache__", "data", "*.html"))
    (code / "CODE_VERSION").write_text((site.code_version() or "unknown") + "\n", encoding="utf-8", newline="\n")


def _copy_visual(visual: Path, info: dict):
    """visual/: the finely modelled scene for the viewer, if the site at hand has one for this version of the scene."""
    root, version = site.site_root(required=False), (info.get("scene") or {}).get("version")
    source = root / f"modeling/{info.get('site')}/{version}/visual" if root and version else None
    if source is not None and source.is_dir():
        shutil.copytree(source, visual)


def _write_pages(project: Path, folder: Path, job: Job, info: dict, public: bool = False) -> dict:
    """The manifest, the pages for people and the record, which comes last and lists every file but the exports."""
    summary, note = folder / "check" / "SUMMARY.md", job.fields.get("note", "")
    if summary.exists():
        write_text(project / "CHECK.md", summary.read_text(encoding="utf-8"))
    else:
        (project / "CHECK.md").unlink(missing_ok=True)
    record = _record(project, folder, job.fields, info, public)
    _write_manifest(project, record, note)
    write_text(project / "README.md", _readme(record, info, note, read_json(folder / "links.json")[0]["id"]))
    record["other_files"] = {f"{name}/{f}": x for name in ("rtlib", "docs", "code", "visual") if (project / name).is_dir() for f, x in _inventory(project / name).items()}
    record["other_files"].update({name: [(project / name).stat().st_size, sha256(project / name)] for name in ("job.json", "README.md", "CHECK.md", ".rtviewer") if (project / name).exists()})
    write_json(project / "PROVENANCE.json", record)
    return record


def _record(project: Path, folder: Path, job: dict, info: dict, public: bool) -> dict:
    old, check, kind = read_json(project / "PROVENANCE.json", {}), read_json(folder / "check" / "check.json"), KINDS[info["format"]]
    made = {k: info.get(k) for k in ("sionna_rt", "code_version", "site_version", *(() if public else ("host",)), "created", "gpu_peak_mib", "sessions")}
    server = {"alias": job.get("server_alias"), "project_dir": str(project.resolve()), "run_dir": str(folder.resolve()), "gpu": os.environ.get("CUDA_VISIBLE_DEVICES")}
    record = {"layout": LAYOUT, "kind": kind, "project": info["name"], "site": folder.parent.name, "packed": old.get("packed", now()),
              "made_with": {**made, "seconds": info.get("seconds_total", info.get("seconds"))},
              "scene": {**(info.get("scene") or {}), "library_version": info.get("library_version")}, "system": info.get("system"),
              "stations": info["stations"], "links": len(read_json(folder / "links.json"))}
    if kind == "tracked":
        record.update(window_ms=[info["time"]["start_ms"], info["time"]["stop_ms"]], ue_ids=info.get("ue_ids"))
    files = {(folder.relative_to(project) / f).as_posix(): x for f, x in _inventory(folder).items()}
    copied = (project / "code" / "CODE_VERSION").read_text(encoding="utf-8").strip()
    return {**record, "check": {k: check.get(k) for k in ("verdict", "checked")} if check else None, "reader": {"version": site.code_version(), "date": now()},
            "code": {"version": copied, "made_the_run": copied == info.get("code_version")},
            **({} if public else {"server": old.get("server") or server}), "job": job, "run_files": files}


def _write_manifest(project: Path, record: dict, note: str):
    """.rtviewer, by which the viewer knows the folder."""
    name = record["project"]
    run_format = read_json(project / "runs" / record["site"] / name / "run.json")["format"]
    write_json(project / ".rtviewer", {
        "rtviewer": 1, "layout": LAYOUT, "kind": record["kind"], "name": name, "description": note, "maintainer": "sionna-rt-weber", "runs": ["runs"],
        "formats": {run_format: "docs/run_format.md"}, "library": {"rtlib": "."}, "default_run": f"{record['site']}/{name}"})


def _readme(record: dict, info: dict, note: str, link: int) -> str:
    t, panel, scene, moving = info.get("time") or {}, info["system"]["panel"], record["scene"], record["kind"] == "tracked"
    what = f"{(t['stop_ms'] - t['start_ms']) / 1000:g} s of a moving scene, every path stored every {t.get('solve_ms', 1):g} ms" if moving else "users at fixed places, one instant"
    where = scene.get("file") or f"{info.get('site')} {scene.get('version')}, material library v{scene.get('library_version')}"
    time_arg = f", t_ms={t['start_ms']}" if moving else ""
    return f"""# {record['project']}

A ray-tracing project: {what}. {record['links']} links from stations {', '.join(info['stations'])}.
{f'{chr(10)}{note}{chr(10)}' if note else ''}
- **Look at it:** in the RT viewer, Project +, give this folder.
- **Export from it:** the viewer's Export view; results go to `exports/`.
- **Use it in Python**, from this folder. `docs/` describes the files, `rtlib/` reads them (NumPy; torch if you have it):

  ```python
  from rtlib import Run
  run = Run.open("runs/{record['site']}/{record['project']}")
  H = run.channel(link={link}{time_arg})        # [frequency, user port, station port]
  ```

- **Check:** {(record['check'] or {}).get('verdict') or 'not checked'} (CHECK.md).
- **Scene:** {where}.
- **Antennas as run:** {panel['num_rows']} x {panel['num_cols']} {panel['pattern']}, {panel['polarization']}; user {'' if (u := info['system']['ue'])['num_rows'] * u['num_cols'] == 1 else str(u['num_rows']) + ' x ' + str(u['num_cols']) + ' '}{u['polarization']}.
- **Made with:** sionna-rt {info.get('sionna_rt')}, code {info.get('code_version')}{f", on {info['host']}" if info.get('host') else ''}.
"""


# ------------------------------------------------------------------------------------------------ checking
def is_project(folder) -> bool:
    return (Path(folder) / ".rtviewer").exists()


def run_of(folder) -> Path:
    """The folder of the run that a project holds; a folder that is no project is returned as it is."""
    return Path(folder) / "runs" / read_json(Path(folder) / ".rtviewer")["default_run"] if is_project(folder) else Path(folder)


def project_problems(project, quick: bool = False) -> list[str]:
    """What is wrong with a project: files of the layout, the manifest, the records of the run, every file against the size and
    SHA-256 written when it was packed (quick: sizes only), and the exports. Nothing in the project is run, its reader included."""
    project = Path(project)
    have = {p.name for p in project.iterdir()} if project.is_dir() else set()
    bad = [f"missing {n}" for n in sorted(REQUIRED - have)] + [f"unexpected {n}" for n in sorted(have - REQUIRED - OPTIONAL)]
    if not {".rtviewer", "PROVENANCE.json", "runs"} <= have:
        return bad
    manifest, record = read_json(project / ".rtviewer"), read_json(project / "PROVENANCE.json")
    if manifest.get("layout") != LAYOUT:
        return bad + [f"layout {manifest.get('layout')!r}, the current one is {LAYOUT}: pack it again"]
    runs = [f.parent for f in (project / "runs").rglob("run.json")]
    if len(runs) != 1:
        return bad + [f"{len(runs)} runs; a project holds one"]
    return bad + _names(project, runs[0], manifest, record) + _files(project, runs[0], record, quick) + _exports(project / "exports")


def _names(project: Path, run: Path, manifest: dict, record: dict) -> list[str]:
    info, at, bad = read_json(run / "run.json"), run.relative_to(project / "runs").as_posix(), []
    if info.get("format") not in KINDS:
        return [f"its run has the format {info.get('format')!r}; this version reads {' and '.join(KINDS)} only"]
    if not KINDS[info["format"]] == manifest.get("kind") == record.get("kind"):
        bad.append(f"kind {manifest.get('kind')!r} in the manifest, {record.get('kind')!r} in PROVENANCE, run {info['format']}")
    if manifest.get("default_run") != at or at != f"{info.get('site')}/{info['name']}" or manifest.get("name") != info["name"]:
        bad.append(f"names disagree: manifest {manifest.get('name')} ({manifest.get('default_run')}), run at {at}, named {info['name']}")
    if not info.get("complete"):
        bad.append("the run is not complete")
    verdict = (record.get("check") or {}).get("verdict")
    if verdict != "pass":
        bad.append(f"the run did not pass its check ({verdict})" if verdict else "the run was never checked: check it, then pack again")
    return bad + [f"missing {page}" for page in (manifest.get("formats") or {}).values() if not (project / page).exists()]


def _files(project: Path, run: Path, record: dict, quick: bool) -> list[str]:
    files = {**(record.get("run_files") or {}), **(record.get("other_files") or {})}
    folders = [run, *(project / name for name in ("rtlib", "docs", "code", "visual") if (project / name).is_dir())]
    here = {(d.relative_to(project) / f).as_posix() for d in folders for f in _sizes(d)} | {f for f in files if "/" not in f and (project / f).exists()}
    bad = [f"missing {f}" for f in sorted(set(files) - here)[:5]] + [f"not in PROVENANCE: {f}" for f in sorted(here - set(files))[:5]]
    return bad + [f"changed since packing: {f}" for f in sorted(set(files) & here)
                  if (project / f).stat().st_size != files[f][0] or not quick and sha256(project / f) != files[f][1]]


def _reader(folder: Path) -> list[str]:
    """Whether the reader that packing has just copied from this very code can be imported from where it lies now, as the README of a
    project does. Never for a project that comes from elsewhere."""
    name = "project_rtlib"
    try:
        spec = importlib.util.spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
        for module in READER:
            importlib.import_module(f"{name}.{module}")
    except Exception as e:  # noqa: BLE001 (whatever it is, it is reported)
        return [f"the reader rtlib does not import: {e!r}"]
    finally:
        for k in [k for k in sys.modules if k.split(".")[0] == name]:
            del sys.modules[k]
    return []


def _exports(folder: Path) -> list[str]:
    bad = []
    for d in sorted(d for d in folder.iterdir() if d.is_dir()) if folder.is_dir() else []:         # beside them lies the lock of whoever starts one
        record = read_json(d / "export.json")
        if record is None:
            bad.append(f"exports/{d.name} has no export.json")
        elif record.get("status", "done") != "done":
            bad.append(f"exports/{d.name} is not finished (continue or discard it in the viewer)")
        else:
            bad += [f"exports/{d.name}: {why}" for why in export_problems(d, record)]
    return bad
