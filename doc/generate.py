"""Write the parts of the manual that follow from the code: tables of job fields, help of commands, signatures of functions.

    python doc/generate.py            rewrite them
    python doc/generate.py --check    exit code 1 if a page is out of date (test/sim/data/test_manual.py runs this)

A page marks such a part with two comments, and everything between them is replaced:
    <!-- generated: fields pass1 -->       every field whose path begins with pass1
    <!-- generated: ranges -->             every field with a recommended range or a risky value
    <!-- generated: materials -->          the values of every material at every band, how they are known, and their sources
    <!-- generated: commands -->           the help of the command line
    <!-- generated: api Run paths channel -->         signature and docstring of a name of sionna.rt.sim, or with its module (check.check_run,
                                                      supervise.judge, steer.start)
                                                      of one of sim.data, and of the named methods
    <!-- end -->
"""
import inspect
import re
import sys
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAGES = ROOT / "doc" / "source" / "simulation"
PART = re.compile(r"(<!-- generated: (?P<what>[^>]+?) -->\n).*?(<!-- end -->)", re.S)
sys.path.insert(0, str(ROOT / "src"))


# ------------------------------------------------------------------------------------------------ job fields
def value(x) -> str:
    """A default, limit or choice as one writes it in a job file."""
    if x is None:
        return "–"
    if isinstance(x, bool):
        return str(x).lower()
    if isinstance(x, (int, float)):
        return f"{x:.4g}" if abs(x) >= 1e5 or isinstance(x, float) else str(x)
    return f'"{x}"' if x != "" else '""'


def limits(f: dict) -> str:
    from sionna.rt.sim.data.fields import in_words
    if f["choices"]:
        return ", ".join(value(c) for c in f["choices"]) if f["words"] is None else ", ".join(in_words(f))
    low, high = value(f["min"]), value(f["max"])
    return "" if low == high == "–" else f"{low} to {high}" if "–" not in (low, high) else f"from {low}" if high == "–" else f"up to {high}"


def fields_table(prefixes: list) -> str:
    from sionna.rt.sim.data.fields import FIELDS
    where = {"both": "", "static": "still", "tracked": "moving"}
    chosen = [f for f in FIELDS if any(f["path"] == p or f["path"].startswith(p + ".") for p in prefixes)]
    lines = ["| Field | Default | Values | Meaning |", "|---|---|---|---|"]
    for f in chosen:
        notes = [f"**{f['label']}.** {f['what']}", *([f"*{where[f['for']].capitalize()} scenes only.*"] if where[f["for"]] else [])]
        lines.append(f"| `{f['path']}` | {value(f['default'])} | {' '.join(x for x in (limits(f), f['unit']) if x)} | {' '.join(notes)} |")
    return "\n".join(lines)


def ranges_table() -> str:
    from sionna.rt.sim.data.fields import FIELDS
    lines = ["| Field | Default | Recommended | Risky | Why |", "|---|---|---|---|---|"]
    for f in FIELDS:
        good = "" if f["good"] is None else value(f["good"][0]) if f["good"][0] == f["good"][1] else f"{value(f['good'][0])} to {value(f['good'][1])}"
        risky = [f"below {value(f['risky_below'])}" if f["kind"] != "bool" else "false"] if f["risky_below"] is not None else []
        risky += [f"above {value(f['risky_above'])}"] if f["risky_above"] is not None else []
        if good or risky:
            lines.append(f"| `{f['path']}` | {value(f['default'])} {f['unit']} | {good} | {', '.join(risky)} | {f['risk'] or f['what']} |")
    return "\n".join(lines)


def materials() -> str:
    from sionna.rt.sim.data.fields import default
    from sionna.rt.sim.data.options import materials as listed
    from sionna.rt.sim.propagation.materials import evidence
    known = evidence(default("library_version"))
    bands, mark = known["bands"], {"formula": "", "measured": "", "estimated": " *e*", "assumed": " *a*"}
    lines = ["Permittivity, and conductivity in S/m:", "", "| Material | " + " | ".join(b["label"] for b in bands) + " | Source |", "|---|" + "---|" * (len(bands) + 1)]
    rows = listed(default("library_version"))
    of = lambda m, what: ", ".join(k for k in dict.fromkeys(what(m["bands"][b["id"]]) for b in bands))
    for m in rows:
        cells = [f"{x['eps_r']:.3g} / {x['sigma']:.2g}{mark[x['kind']]}" for x in (m["bands"][b["id"]] for b in bands)]
        lines.append(f"| `{m['id']}` | {' | '.join(cells)} | {of(m, lambda x: x['source'])} |")
    lines += ["", "Scattering coefficient, for materials that scatter:", "", "| Material | " + " | ".join(b["label"] for b in bands) + " | Source |", "|---|" + "---|" * (len(bands) + 1)]
    for m in rows:
        cells = [x["scattering"] for x in (m["bands"][b["id"]] for b in bands)]
        if any(s["S"] for s in cells):
            lines.append(f"| `{m['id']}` | {' | '.join(f'{s['S']:g}{mark[s['kind']]}' for s in cells)} | {of(m, lambda x: x['scattering']['source'])} |")
    lines += ["", "Sources:", ""]
    for k, s in known["sources"].items():
        read = {"full": "read in full", "table seen": "the values were read in it", "abstract only": "only its abstract was read"}[s["read"]]
        lines.append(f'- **{k}.** {s["title"]}, {s["year"]}. {s["where"]}' + (f", <{s['url']}>" if s["url"] else "") + f" ({read}).")
    return "\n".join(lines).rstrip()


# ------------------------------------------------------------------------------------------------ commands and functions
def commands() -> str:
    import os
    from sionna.rt.sim import cli
    os.environ["COLUMNS"] = "110"
    parser = cli._parser()
    each = next(a for a in parser._actions if hasattr(a, "choices") and isinstance(a.choices, dict)).choices
    return "\n\n".join(f"## {name}\n\n```text\n{p.format_help().strip()}\n```" for name, p in each.items())


def signature(name: str, x) -> str:
    """The call as one writes it: without the object itself, with short types and with the quotes of texts."""
    written = lambda a: a if isinstance(a, str) else inspect.formatannotation(a)
    type_of = lambda a: re.sub(r"\bsionna(\.\w+)*\.(\w+)", r"\2", written(a)).replace("numpy.", "np.").replace("'", "").replace('"', "")
    s, parts, star = inspect.signature(x), [], False
    for p in s.parameters.values():
        if p.name in ("self", "cls"):
            continue
        if p.kind is p.KEYWORD_ONLY and not star:
            parts.append("*")
        star |= p.kind in (p.KEYWORD_ONLY, p.VAR_POSITIONAL)
        text = {p.VAR_POSITIONAL: "*", p.VAR_KEYWORD: "**"}.get(p.kind, "") + p.name
        typed = p.annotation is not p.empty
        text += f": {type_of(p.annotation)}" if typed else ""
        parts.append(text + ("" if p.default is p.empty else f" = {p.default!r}" if typed else f"={p.default!r}"))
    returns = "" if s.return_annotation is s.empty else f" -> {type_of(s.return_annotation)}"
    return f"{name}({', '.join(parts)}){returns}"


def api(spec: str) -> str:
    target, *methods = spec.split()
    module, _, name = target.rpartition(".")
    source = "sionna.rt.sim" + (f".{'' if module in ('supervise', 'steer') else 'data.'}{module}" if module else "")
    x = getattr(import_module(source), name)
    parts = [f"### {name}\n\n`from {source} import {name}`\n\n```text\n{signature(name, x) if not hasattr(x, '__dataclass_fields__') else name}\n\n{inspect.getdoc(x)}\n```"]
    for m in methods:
        f = inspect.getattr_static(x, m)
        doc = inspect.getdoc(getattr(x, m) if not isinstance(f, property) else f)
        parts.append(f"```text\n{f'{name}.{m}' if isinstance(f, property) else signature(f'{name}.{m}', getattr(x, m))}\n\n{doc}\n```")
    return "\n\n".join(parts)


def content(what: str) -> str:
    kind, _, rest = what.partition(" ")
    return {"fields": lambda: fields_table(rest.split()), "ranges": ranges_table, "commands": commands, "materials": materials, "api": lambda: api(rest)}[kind]()


def main():
    stale = []
    for page in sorted(PAGES.glob("*.md")):
        text = page.read_text(encoding="utf-8")
        new = PART.sub(lambda m: f"{m[1]}{content(m['what'])}\n{m[3]}", text)
        if new != text:
            stale.append(page.name)
            if "--check" not in sys.argv:
                page.write_text(new, encoding="utf-8", newline="\n")
    print(("out of date: " if "--check" in sys.argv else "rewritten: ") + ", ".join(stale) if stale else "the manual follows the code")
    sys.exit(1 if stale and "--check" in sys.argv else 0)


if __name__ == "__main__":
    main()
