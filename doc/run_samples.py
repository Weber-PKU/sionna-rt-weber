"""Run the samples of the manual as they are printed, and put what they print into the pages.

    python doc/run_samples.py <work folder> [page ...]        by default every page that has samples; needs a GPU
    CAMPUS=<folder> python doc/run_samples.py ...             with the samples of the campus example as well

In a page, a comment before a code block says what it is:
    <!-- sample -->               shell commands (or Python, as a script); all samples of a page run in one folder, in order
    <!-- sample: name.py -->      the same, saved under this name first
    <!-- sample, exit code 1 -->  the commands may end with this code ("0 or 1": either)
    <!-- output -->               the block below is replaced by what the last sample, or a named one, printed
    <!-- campus sample: ... -->  and <!-- campus output ... -->: the same for samples that need the campus of a release. They run in the
                                 folder CAMPUS, where both are unpacked; without it they are left as they are.
A sample that fails stops the page. Afterwards look at the changes with git diff.
"""
import os
import re
import shutil
import stat
import subprocess
import sys
from pathlib import Path

PAGES = Path(__file__).resolve().parent / "source" / "simulation"
CAMPUS = os.environ.get("CAMPUS")
BLOCK = re.compile(r"<!-- (?P<campus>campus )?(?P<what>sample|output)(?:: (?P<name>[\w.]+))?(?:, exit code (?P<codes>[\d or]+))? -->\n```(?P<kind>\w+)\n(?P<body>.*?)```\n", re.S)


def environment(work: Path) -> dict:
    """`python` in a sample is the Python that runs this script, and finds this repository."""
    tools = work / ".bin"
    tools.mkdir(parents=True, exist_ok=True)
    python = tools / "python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" -s "$@"\n')
    python.chmod(python.stat().st_mode | stat.S_IEXEC)
    env = {**os.environ, "PATH": f"{tools}{os.pathsep}{os.environ['PATH']}", "PYTHONPATH": str(PAGES.parents[2] / "src"), "PYTHONWARNINGS": "ignore"}
    env.pop("RT_SITE_ROOT", None)
    return env


def run(kind: str, name: str | None, body: str, folder: Path, codes: set, env: dict) -> str:
    """What one sample prints."""
    script = folder / (name or f"sample.{'py' if kind == 'python' else 'sh'}")
    script.write_text(body, encoding="utf-8")
    command = ["python", script.name] if kind == "python" else ["bash", "-e", script.name]
    r = subprocess.run(command, cwd=folder, env=env, capture_output=True, text=True, encoding="utf-8")
    print(f"--- {name or body.strip().splitlines()[-1][:90]}: exit code {r.returncode}", flush=True)
    if r.returncode not in codes:
        sys.exit(f"{r.stdout}\n{r.stderr}\nthe sample ended with {r.returncode}")
    return r.stdout.replace(str(folder) + os.sep, "")


def page(path: Path, work: Path):
    folder, text = work / path.stem, path.read_text(encoding="utf-8")
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    printed, last, env, parts, at = {}, "", environment(work), [], 0
    for m in BLOCK.finditer(text):
        if m["campus"] and not CAMPUS:
            continue
        if m["what"] == "sample":
            last = printed[m["name"]] = run(m["kind"], m["name"], m["body"], Path(CAMPUS) if m["campus"] else folder, {int(c) for c in (m["codes"] or "0").split(" or ")}, env)
        else:
            parts += [text[at:m.start("body")], printed[m["name"]] if m["name"] else last]
            at = m.end("body")
    path.write_text("".join(parts) + text[at:], encoding="utf-8", newline="\n")


def main():
    work, names = Path(sys.argv[1]).resolve(), sys.argv[2:]
    for path in [PAGES / f"{n.removesuffix('.md')}.md" for n in names] or [p for p in sorted(PAGES.glob("*.md")) if "<!-- sample" in p.read_text(encoding="utf-8")]:
        print(f"=== {path.name}", flush=True)
        page(path, work)


if __name__ == "__main__":
    main()
