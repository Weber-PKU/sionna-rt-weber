"""The manual agrees with the code and with itself: generated tables, links, page list, names of commands, printed samples."""
import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "doc"))                       # run_samples
PAGES = sorted((ROOT / "doc" / "source" / "simulation").glob("*.md"))
TEXTS = [*PAGES, ROOT / "README.md", ROOT / "weber" / "PATCHES.md"]
text_of = lambda path: path.read_text(encoding="utf-8")


@pytest.mark.slow
def test_tables_help_and_signatures_follow_the_code():
    r = subprocess.run([sys.executable, "-s", ROOT / "doc" / "generate.py", "--check"], capture_output=True, text=True)
    assert r.returncode == 0, f"{r.stdout}{r.stderr}\nrun: python doc/generate.py"


def test_every_page_is_in_the_contents():
    contents = re.search(r"```\{toctree\}\n(.*?)```", text_of(PAGES[0].with_name("index.md")), re.S)[1]
    assert {line for line in contents.split() if not line.startswith(":") and not line.isdigit()} == {p.stem for p in PAGES} - {"index"}


@pytest.mark.parametrize("path", TEXTS, ids=lambda p: p.relative_to(ROOT).as_posix())
def test_links_lead_somewhere(path):
    heading = lambda line: re.sub(r"[^\w\- ]", "", line.lstrip("# ").lower()).strip().replace(" ", "-")
    for target in re.findall(r"\]\(([^)\s]+)\)", text_of(path)):
        if re.match(r"\w+:", target):
            continue
        name, _, anchor = target.partition("#")
        to = (path.parent / name).resolve() if name else path
        assert to.exists(), f"{path.name}: {target}"
        assert not anchor or anchor in [heading(line) for line in text_of(to).splitlines() if line.startswith("#")], f"{path.name}: {target}"


def test_samples_can_be_started_again():
    """A script of the manual goes on where it was when it is started again. On Windows, the processes that check a run with several
    stations read the script again, too."""
    from run_samples import BLOCK
    scripts = [(p.name, m["body"]) for p in PAGES for m in BLOCK.finditer(text_of(p)) if m["kind"] == "python"]
    assert [name for name, body in scripts if re.search(r"\.save\(\"[^\"]+\"\)", body)] == [], "Job.save needs overwrite=True here"
    assert [body for name, body in scripts if name == "moving.md" and "check_run(" in body and "\n    print(\"check:" not in body.partition('if __name__ == "__main__":')[2]] == []


def test_named_sheets_are_in_the_library():
    from sionna.rt.sim.data import fields
    from sionna.rt.sim.propagation.materials import load_library
    from sionna.rt.sim.propagation.transmission import check_entries
    named = {n for p in PAGES for m in re.finditer(r'"transmit_entries": \[([^\]]*)\]', text_of(p)) for n in re.findall(r'"(\w+)"', m[1])}
    named |= set(fields.SHEETS)
    assert named == {"glass_shelter", "vehicle_glass", "vehicle_film_glass"}
    check_entries(load_library(fields.default("library_version")), named)


def test_named_commands_exist():
    from sionna.rt.sim import cli
    known = set(next(a for a in cli._parser()._actions if isinstance(getattr(a, "choices", None), dict)).choices)
    for path in TEXTS:
        used = set(re.findall(r"python -m sionna\.rt\.sim ([a-z]+)", text_of(path)))
        assert used <= known, f"{path.name}: {used - known}"


@pytest.mark.parametrize("path", [p for p in PAGES if "<!-- sample" in text_of(p)], ids=lambda p: p.stem)
def test_samples_are_code_and_their_output_was_filled_in(path):
    from run_samples import BLOCK
    blocks = list(BLOCK.finditer(text_of(path)))
    assert len(blocks) == len(re.findall(r"<!-- (?:campus )?(?:sample|output)", text_of(path))), "a marked block does not have the form run_samples.py reads"
    for m in blocks:
        if m["kind"] == "python":
            compile(m["body"], m["name"] or path.name, "exec")
        assert m["body"].strip() and "Traceback" not in m["body"]
