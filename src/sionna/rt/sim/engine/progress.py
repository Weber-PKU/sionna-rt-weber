"""How far a run is, for people and for programs (doc/source/simulation/developing.md).

progress.json is replaced every few seconds, for whoever looks at a page, and summary.log gets a line at every summary. A run is a list of steps of a few kinds (a launch, a
solved instant, ...), and what is left is estimated kind by kind: steps to do times what one took lately, or what the estimate
of the job says of a kind that was not measured yet. A share of the
work done so far would mislead, since a run launches well ahead of what it solves, and its first steps compile programs.
"""
from __future__ import annotations

import os
import re
import shutil
import time
from collections import Counter, defaultdict, deque
from datetime import datetime
from pathlib import Path
from statistics import fmean, median

from ..data.files import write_json

RECORD_S = 5                  # between two progress.json, at least
RECENT = 20                   # steps of a kind that its typical time is taken from
UNEVEN = ("launch from users",)    # kinds of steps most of which have nothing to do: their mean counts, not their median
FIRST_SUMMARY_S = 30          # the first line comes early: it shows that the run runs
TEMPORARY = "state"           # the folder of the checkpoint (checkpoint.py)
LEAST_ROOM = 1e9              # bytes free on the disk below which a warning is due


class StepTimes:
    """What a step of each kind takes, and the time left for a number of steps of each kind."""

    def __init__(self, expected: dict[str, float] | None = None):
        """expected: seconds of a step by kind, for as long as it was not measured. Only their proportions count: a card that is slower
        or shared is slower for all of them."""
        self.expected = expected or {}
        self._recent = defaultdict(lambda: deque(maxlen=RECENT))
        self._seen, self._sound = Counter(), False

    def add(self, kind: str, seconds: float) -> None:
        self._seen[kind] += 1
        if self._seen[kind] == 2:                         # the first one was slower than all others: it compiled
            self._recent[kind].clear()
        self._recent[kind].append(seconds)

    def _measured(self, kind: str) -> bool:
        """The first step of a kind compiles, and does not count where something else is known."""
        return self._seen[kind] > (kind in self.expected)

    def _usual(self, kind: str) -> float:
        return (fmean if kind in UNEVEN else median)(self._recent[kind])

    def typical(self, kinds) -> dict[str, float]:
        """Seconds of a step of each of these kinds: measured, or expected in proportion to those that were. Kinds of which nothing is
        known are left out."""
        both = [k for k in self.expected if self._measured(k)]
        expected = sum(self.expected[k] for k in both)
        slower = sum(map(self._usual, both)) / expected if expected else 1.0
        return {k: self._usual(k) if self._measured(k) else slower * self.expected[k] for k in kinds if self._measured(k) or k in self.expected}

    def left(self, todo: Counter) -> float | None:
        """Seconds for these steps; None until half of it rests on measured steps once. From then on it is always told: what is not
        measured is then known in proportion."""
        each = self.typical(todo)
        weight = {k: n * (each.get(k, 0.0) if len(each) == len(todo) else 1.0) for k, n in todo.items()}      # by number if a time is unknown
        self._sound = self._sound and len(each) == len(todo) or sum(w for k, w in weight.items() if self._measured(k)) >= 0.5 * sum(weight.values())
        if not self._sound:
            return None
        return sum(n * each.get(k, 0.0) for k, n in todo.items())

    def done(self, todo: Counter, whole: Counter) -> float:
        """The share of the work of a run that is done, by time: `todo` of its `whole` steps are left."""
        each = self.typical(whole)
        everything = sum(n * each.get(k, 0.0) for k, n in whole.items())
        return 1 - sum(n * each.get(k, 0.0) for k, n in todo.items()) / everything if everything else 0.0


class Progress:
    def __init__(self, folder: Path, name: str, every_s: float, sessions: int, before_s: float, cards: list[int] | None = None, work: float = 0.0):
        """sessions: with this one. before_s: working time of the ones before. cards: that the run was given. work: share of it that is done
        already."""
        self.folder, self.name, self.every_s = folder, name, every_s
        self.total, self.unit, self.stage, self.done = 0, "ms", "loading the scene", 0
        self.sessions, self.before_s, self.start = sessions, before_s, time.time()
        self.times, self.cards, self.pids = StepTimes(), cards_in_use() if cards is None else cards, [os.getpid()]       # pids: all processes of the run
        self.work, self._whole = work, Counter()
        self.warnings: list[str] = []
        self._tight = False                               # the warning about the disk is there already
        self._next, self._next_record = self.start + min(FIRST_SUMMARY_S, every_s), self.start          # when the next line and the next record are due
        self._bytes = 0                                   # what the run kept at the last summary; counting its files is slow
        self._record("starting", None)

    def measures(self, total: int, unit: str, whole: Counter = Counter(), expected: dict[str, float] | None = None) -> None:
        """How much there is to do: `total` in `unit`, "ms" or "stations", and all steps of the run by kind, with the seconds expected of each."""
        self.total, self.unit, self._whole, self.times = total, unit, whole, StepTimes(expected)

    @property
    def elapsed_s(self) -> float:
        """Working time so far, over all sessions."""
        return self.before_s + time.time() - self.start

    def warn(self, text: str) -> None:
        """Something that whoever waits for the run should know; the next update() reports it at once."""
        if text not in self.warnings:
            self.warnings.append(text)
            self._next = 0.0

    def update(self, stage: str, done: int, todo: Counter) -> None:
        """After every step: writes the record and a summary, each when it is due."""
        self.stage, self.done, now = stage, done, time.time()
        self.work = max(self.work, self.times.done(todo, self._whole))       # better knowledge of the times never takes back what was told
        if now >= self._next:
            self._next = now + self.every_s
            self._write("running", self.times.left(todo))
        elif now >= self._next_record:
            self._record("running", self.times.left(todo))

    def pausing(self) -> None:
        """Somebody asked for a pause, and the state is being saved."""
        self._record("pausing", None)

    def end(self, state: str, todo: Counter = Counter()) -> None:
        """The last summary of this session: "done", "paused" or "failed"."""
        if state == "done":
            self.done, self.work = self.total, 1.0
        self._write(state, self.times.left(todo) if todo else 0.0 if state == "done" else None)

    def _write(self, state: str, left_s: float | None) -> None:
        """A summary: the size of the run is counted, and both files are written."""
        self._bytes = self._size()
        self._record(state, left_s)
        with open(self.folder / "summary.log", "a", encoding="utf-8") as f:
            f.write(self._line(datetime.now().astimezone(), state, left_s, self._bytes) + "\n")

    def _record(self, state: str, left_s: float | None) -> None:
        """progress.json, whole or not at all, so that a reader never meets half of it."""
        self._next_record = time.time() + RECORD_S
        in_ms = self.unit == "ms"
        write_json(self.folder / "progress.json", {
            "state": state, "stage": self.stage, "done_ms": self.done if in_ms else 0, "total_ms": self.total if in_ms else 0,
            "done": self.done, "total": self.total, "unit": self.unit, "work": round(self.work, 4), "elapsed_s": round(self.elapsed_s, 1),
            "left_s": None if left_s is None else round(left_s, 1), "bytes": self._bytes, "warnings": self.warnings,
            "updated": datetime.now().astimezone().isoformat(timespec="seconds"), "sessions": self.sessions, "cards": self.cards, "pids": self.pids})

    def _size(self) -> int:
        """The bytes that the run keeps. Its checkpoint goes when it is finished, and does not count. But it needs room on the disk
        until then, more than the results at first; when that gets short, a warning says so."""
        size = {False: 0, True: 0}
        for file in self.folder.rglob("*"):
            size[TEMPORARY in file.relative_to(self.folder).parts] += _bytes_of(file)
        if not self._tight and shutil.disk_usage(self.folder).free < max(size[True], LEAST_ROOM):
            self._tight = True
            self.warnings.append(f"the disk is nearly full; until it is finished this run needs {size[True] / 1e9:.1f} GB for its "
                                 "checkpoint beside its results")
        return size[False]

    def _line(self, now: datetime, state: str, left_s: float | None, size: int) -> str:
        ending = {"running": "time left not known yet" if left_s is None else f"about {duration(left_s)} left",
                  "paused": "paused, start it again to go on", "done": "finished", "failed": "failed"}[state]
        troubles = "; ".join(self.warnings) or "no warnings"
        return (f"[{now:%H:%M}] {self.name}  {self.stage}  {100 * self.done / max(self.total, 1):.0f}% "
                f"({self.done} / {self.total} {self.unit})"
                f"  {duration(self.elapsed_s)} used, {ending}  {size / 1e9:.2f} GB  {troubles}")


def cards_in_use() -> list[int] | None:
    """The graphics cards this process was given, by the numbers of nvidia-smi; None if nobody said which."""
    named = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    return [int(c) for c in named.split(",")] if re.fullmatch(r"\d+(,\d+)*", named) else None


def _bytes_of(path: Path) -> int:
    """The size of a file; 0 for a folder, and for a file that the pen has replaced or removed since it was listed."""
    try:
        return path.stat().st_size if path.is_file() else 0
    except OSError:
        return 0


def duration(seconds: float) -> str:
    """Two figures of it: 40 s, 28 min, 3 h 20 min."""
    if seconds < 60:
        return f"{seconds:.0f} s"
    minutes = round(seconds / 60)
    return f"{minutes} min" if minutes < 60 else f"{minutes // 60} h {minutes % 60} min"
