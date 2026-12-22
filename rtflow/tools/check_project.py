"""Check that a folder is a standard RT viewer project (docs/PROJECT.md).

Usage: python -s <rtflow>/tools/check_project.py <project_dir> [...] [--quick]
Checks the files of the layout, the manifest, that the run is complete and its records agree, that every run file has the
size and SHA-256 written when it was packed (--quick: sizes only), that the reader imports, and that every export says
what it holds. Prints one line per problem; exits 1 if there is any.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[1]          # rtflow/ (this checkout)
sys.path.insert(0, str(CODE / "tools"))
from pack_project import FORMAT_DOCS, KINDS, LAYOUT, sha256  # noqa: E402

REQUIRED = {".rtviewer", "README.md", "CHECK.md", "PROVENANCE.json", "job.json", "code", "docs", "exports", "rtlib", "runs"}
OPTIONAL = {"STATUS", "pipeline.log"}


def problems(proj: Path, quick: bool = False) -> list[str]:
    bad = []
    have = {p.name for p in proj.iterdir()} if proj.is_dir() else set()
    bad += [f"missing {n}" for n in sorted(REQUIRED - have)] + [f"unexpected {n}" for n in sorted(have - REQUIRED - OPTIONAL)]
    if not {".rtviewer", "PROVENANCE.json", "runs"} <= have:
        return bad
    m = json.loads((proj / ".rtviewer").read_text(encoding="utf-8"))
    prov = json.loads((proj / "PROVENANCE.json").read_text(encoding="utf-8"))
    if m.get("layout") != LAYOUT:
        return bad + [f"layout {m.get('layout')!r}, the current one is {LAYOUT}: pack it again with tools/pack_project.py"]
    runs = [f.parent for f in (proj / "runs").rglob("run.json")]
    if len(runs) != 1:
        return bad + [f"{len(runs)} runs; a project holds one"]
    run, info = runs[0], json.loads((runs[0] / "run.json").read_text(encoding="utf-8"))
    rel = run.relative_to(proj / "runs").as_posix()
    if KINDS.get(info["format"]) != m.get("kind") or prov.get("kind") != m.get("kind"):
        bad.append(f"kind {m.get('kind')!r} in the manifest, {prov.get('kind')!r} in PROVENANCE, run {info['format']}")
    if m.get("default_run") != rel or rel != f"{info.get('site')}/{info['name']}" or m.get("name") != info["name"]:
        bad.append(f"names disagree: manifest {m.get('name')} ({m.get('default_run')}), run at {rel}, named {info['name']}")
    if not info.get("complete", m.get("kind") == "static"):
        bad.append("the run is not complete")
    if (prov.get("check") or {}).get("verdict") != "pass":
        bad.append(f"check verdict {(prov.get('check') or {}).get('verdict')!r}")
    for d in FORMAT_DOCS[info["format"]]:
        if not (proj / "docs" / d).exists():
            bad.append(f"missing docs/{d}")
    files = prov.get("run_files") or {}
    on_disk = {f.relative_to(proj).as_posix() for f in run.rglob("*") if f.is_file()}
    bad += [f"missing {f}" for f in sorted(set(files) - on_disk)[:5]]
    bad += [f"not in PROVENANCE: {f}" for f in sorted(on_disk - set(files))[:5]]
    for f in sorted(set(files) & on_disk):
        size, digest = files[f]
        if (proj / f).stat().st_size != size or not quick and sha256(proj / f) != digest:
            bad.append(f"changed since packing: {f}")
    try:
        spec = importlib.util.spec_from_file_location("project_rtlib", proj / "rtlib" / "__init__.py",
                                                      submodule_search_locations=[str(proj / "rtlib")])
        mod = importlib.util.module_from_spec(spec)
        sys.modules["project_rtlib"] = mod
        spec.loader.exec_module(mod)
        for sub in ("rawpaths", "synth", "trackrun", "exportspec"):
            importlib.import_module(f"project_rtlib.{sub}")
    except Exception as e:  # noqa: BLE001
        bad.append(f"the reader rtlib does not import: {e!r}")
    finally:
        for k in [k for k in sys.modules if k.split(".")[0] == "project_rtlib"]:
            del sys.modules[k]
    for d in sorted(p for p in (proj / "exports").iterdir()) if "exports" in have else []:
        if not (d / "export.json").exists():
            bad.append(f"exports/{d.name} has no export.json")
        elif json.loads((d / "export.json").read_text(encoding="utf-8")).get("status", "done") != "done":
            bad.append(f"exports/{d.name} is not finished (continue or discard it in the viewer)")
    return bad


def main():
    quick = "--quick" in sys.argv
    n = 0
    for p in [Path(a) for a in sys.argv[1:] if not a.startswith("--")]:
        bad = problems(p, quick)
        n += len(bad)
        print(f"{p.name}: " + ("OK" if not bad else f"{len(bad)} problem(s)"))
        for b in bad:
            print("  - " + b)
    sys.exit(1 if n else 0)


if __name__ == "__main__":
    main()
