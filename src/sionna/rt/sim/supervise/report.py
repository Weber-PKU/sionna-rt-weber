"""What the doctor says: one of five words, the points behind it, and what to do next.

    READY       a job that can start here now
    RUNNING     under way, and as it should be
    SOUND       finished, complete, and every check passed
    ATTENTION   it goes on, or could, but someone should look
    FAILED      it stopped, it is broken, or a check failed

A point is "ok", or "look", which makes it ATTENTION, or "wrong", which makes it FAILED. The two last ones say what to do.
"""
from __future__ import annotations

import textwrap
from dataclasses import asdict, dataclass, field

READY, RUNNING, SOUND, ATTENTION, FAILED = "READY", "RUNNING", "SOUND", "ATTENTION", "FAILED"
EXIT_CODE = {READY: 0, RUNNING: 0, SOUND: 0, FAILED: 1, ATTENTION: 2}
OK, LOOK, WRONG = "ok", "look", "wrong"
WIDTH = 150                             # of the printed page
MOST_ROWS = 40                          # links in the printed table; the JSON has them all


@dataclass
class Point:
    """One thing that was looked at."""
    what: str
    state: str
    says: str
    do: str = ""


@dataclass
class Report:
    kind: str                           # "job", "project" or "run"
    name: str
    good: str                           # the verdict if no point objects: READY, RUNNING or SOUND
    headline: str = ""
    points: list[Point] = field(default_factory=list)
    next: str = ""                      # what to do if no point objects
    progress: dict | None = None
    links: list[dict] | None = None     # what every link got, of a finished run
    better_wait: bool = False           # a job: it could start, but would probably not get far

    def ok(self, what: str, says: str):
        self.points.append(Point(what, OK, says))

    def look(self, what: str, says: str, do: str, better_wait: bool = False):
        self.points.append(Point(what, LOOK, says, do))
        self.better_wait |= better_wait

    def wrong(self, what: str, says: str, do: str):
        self.points.append(Point(what, WRONG, says, do))

    @property
    def verdict(self) -> str:
        states = {p.state for p in self.points}
        return FAILED if WRONG in states else ATTENTION if LOOK in states else self.good

    @property
    def could_start(self) -> bool:
        """A job that nothing forbids to start."""
        return self.kind == "job" and self.verdict in (READY, ATTENTION)

    @property
    def may_start(self) -> bool:
        """A job that `sim start` starts: READY, or ATTENTION for something that does not stop it."""
        return self.could_start and not self.better_wait

    def objections(self) -> list[Point]:
        """The points that need somebody, the worst first."""
        return [p for state in (WRONG, LOOK) for p in self.points if p.state == state]

    def to_dict(self) -> dict:
        objections = self.objections()
        return {"verdict": self.verdict, "what": f"{self.kind} {self.name}", "kind": self.kind, "name": self.name, "headline": self.headline, "may_start": self.may_start,
                "points": [asdict(p) for p in self.points], "next": objections[0].do if objections else self.next, "progress": self.progress, "links": self.links}

    def text(self) -> str:
        """The page for people: the verdict in the first line, then what needs somebody, then the rest."""
        lines = [f"{self.verdict}  {self.kind} {self.name}" + (f": {self.headline}" if self.headline else "")]
        for p in [*self.objections(), *(p for p in self.points if p.state == OK)]:
            lines += _wrapped(f"  {p.state:<6}{p.what:<9} ", p.says)
            lines += _wrapped(" " * 18 + "-> ", p.do) if p.do else []
        lines += [f"Next: {self.next}"] if self.next and not self.objections() else []
        return "\n".join(lines + (_table(self.links) if self.links else []))


def _wrapped(begin: str, text: str) -> list[str]:
    return textwrap.wrap(text, WIDTH, initial_indent=begin, subsequent_indent=" " * len(begin), break_long_words=False, break_on_hyphens=False)


def _table(links: list[dict]) -> list[str]:
    """What every link got. Of many links only those with the least path gain, which are the first to look at."""
    known = lambda x, form: "-" if x is None else format(x, form)
    rows = links if len(links) <= MOST_ROWS else sorted(links, key=lambda l: -1e9 if l["gain_db"] is None else l["gain_db"])[:MOST_ROWS // 4]
    lines = [""] + ([f"  The {len(rows)} weakest of {len(links)} links:"] if len(rows) < len(links) else [])
    lines.append("  link  station   user   has paths  line of sight  path gain, dB                paths")
    for l in rows:
        spread = f" ({l['gain_db_low']:.1f} to {l['gain_db_high']:.1f})" if l.get("gain_db_low") is not None else ""
        lines.append(f"  {l['id']:>4}  {l['station']:<8}  {l['user']:>4}  {known(l['has_paths'], '9.0%')}  {known(l['line_of_sight'], '13.0%'):>13}  "
                     f"{known(l['gain_db'], '6.1f') + spread:<26}  {l['paths']:>6.0f}")
    return lines
