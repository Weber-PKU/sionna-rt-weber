"""Summaries of a run: honest about the time left, one line each, and at once when something goes wrong. No GPU."""
import json
from collections import Counter
from types import SimpleNamespace

import pytest

from sionna.rt.sim.data.files import read_json
from sionna.rt.sim.engine import progress as module
from sionna.rt.sim.engine.progress import Progress, StepTimes, duration


@pytest.fixture
def clock(monkeypatch):
    now = [1000.0]
    monkeypatch.setattr(module.time, "time", lambda: now[0])
    return now


def test_time_left_counts_kinds_of_steps_and_forgets_the_first_of_each():
    times = StepTimes()
    assert times.left(Counter(solve=10)) is None
    times.add("launch", 40.0)                                            # compiled programs
    for _ in range(5):
        times.add("launch", 2.0)
    assert times.left(Counter(launch=3, solve=100)) is None              # most of what is left was never seen
    times.add("solve", 5.0)
    times.add("solve", 0.1)
    assert times.left(Counter(launch=3, solve=100)) == pytest.approx(3 * 2 + 100 * 0.1)


def test_kinds_not_measured_yet_are_judged_by_the_estimate():
    """A card three times slower than expected is that for all kinds. The time left is told once half of it rests on measured steps."""
    times = StepTimes({"launch": 1.0, "solve": 0.1, "store": 0.0})
    whole = Counter(launch=20, solve=100, store=1)                       # 20 s and 10 s, as expected
    assert times.left(whole) is None and times.done(Counter(launch=10, solve=100, store=1), whole) == pytest.approx(1 / 3)
    times.add("launch", 40.0)                                            # it compiled
    assert times.left(whole) is None and times.typical(["solve"]) == {"solve": 0.1}
    times.add("launch", 3.0)
    assert times.left(Counter(launch=2, solve=100)) is None              # most of that would be a guess
    assert times.left(Counter(launch=18, solve=100, store=1)) == pytest.approx(18 * 3 + 100 * 0.3)
    assert times.left(Counter(launch=2, solve=100)) == pytest.approx(2 * 3 + 100 * 0.3)      # it was sound once, and does not go away again
    times.add("solve", 9.0), times.add("solve", 0.6)
    assert times.left(Counter(launch=2, solve=99)) == pytest.approx(2 * 3 + 99 * 0.6)
    assert StepTimes().done(whole, whole) == 0.0


def test_the_work_done_never_falls_and_begins_with_the_first_step(tmp_path, clock):
    """Steps that turn out to take longer than expected do not take back what was told, nor does a pause."""
    read = lambda: json.loads((tmp_path / "progress.json").read_text())
    p, whole = Progress(tmp_path, "r", every_s=300, sessions=1, before_s=0.0), Counter(launch=10, solve=50)
    p.measures(100, "ms", whole, {"launch": 1.0, "solve": 0.1})
    todo, seen = Counter(whole), [read()["work"]]
    for kind, seconds in [("launch", 1.0)] * 10 + [("solve", 5.0)] * 50:
        clock[0] += 6
        p.times.add(kind, seconds)
        todo[kind] -= 1
        p.update(kind, 0 if kind == "launch" else 2 * (50 - todo["solve"]), todo)
        seen.append(read()["work"])
    assert seen[0] == 0 < seen[1] and seen == sorted(seen) and seen[10] == pytest.approx(10 / 15, abs=1e-3) and seen[-1] == 1 and read()["done"] == 100
    again = Progress(tmp_path, "r", every_s=300, sessions=2, before_s=0.0, work=0.4)
    assert read()["work"] == 0.4
    again.measures(100, "ms", whole, {"launch": 1.0, "solve": 0.1}), again.end("paused", whole)
    assert read()["work"] == 0.4


def test_a_line_when_due_and_at_once_for_a_warning(tmp_path, clock):
    p = Progress(tmp_path, "my_run", every_s=300, sessions=2, before_s=600.0)
    p.measures(2000, "ms")
    log = tmp_path / "summary.log"
    p.times.add("solve", 0.1)
    p.update("solve", 0, Counter(solve=1990))
    assert not log.exists()
    clock[0] += 31
    p.update("solve", 10, Counter(solve=1990))                           # the first one comes early
    p.update("solve", 20, Counter(solve=1980))
    assert len(log.read_text().splitlines()) == 1
    p.warn("a launch was repeated 5 times")
    p.update("solve", 30, Counter(solve=1970))
    clock[0] += 299
    p.update("solve", 40, Counter(solve=1960))
    assert len(log.read_text().splitlines()) == 2
    clock[0] += 1
    p.update("solve", 760, Counter(solve=1240))
    line = log.read_text().splitlines()[-1]
    assert "my_run  solve  38% (760 / 2000 ms)" in line and "about 2 min left" in line and "repeated 5 times" in line
    record = json.loads((tmp_path / "progress.json").read_text())
    assert record["state"] == "running" and record["done_ms"] == 760 and record["total_ms"] == 2000 and record["sessions"] == 2
    assert record["elapsed_s"] == 600 + 331 and record["left_s"] == 124 and "T" in record["updated"]


def test_the_record_is_fresh_between_two_lines(tmp_path, clock, monkeypatch):
    """Every five seconds and not at every step, with the size of the last line: files are counted only for that."""
    counted = []
    monkeypatch.setattr(Progress, "_size", lambda self: counted.append(1) or 1000 * len(counted))
    p, read = Progress(tmp_path, "r", every_s=300, sessions=1, before_s=0.0), lambda: json.loads((tmp_path / "progress.json").read_text())
    p.measures(1000, "ms")
    clock[0] += 31
    p.update("solve", 1, Counter(solve=9))
    seen = []
    for k in range(2, 22):                                               # a step every second
        clock[0] += 1
        p.update("solve", k, Counter(solve=9))
        seen.append(read()["done"])
    assert sorted(set(seen)) == [1, 6, 11, 16, 21] and read()["bytes"] == 1000 and counted == [1]
    assert read()["elapsed_s"] == 51 and len((tmp_path / "summary.log").read_text().splitlines()) == 1
    p.warn("something"), p.update("solve", 22, Counter(solve=9))
    assert read()["warnings"] == ["something"] and read()["bytes"] == 2000 and len((tmp_path / "summary.log").read_text().splitlines()) == 2


def test_a_reader_never_meets_half_a_record(tmp_path, monkeypatch):
    """One thread reads as fast as it can while the run writes, on Windows as well, where a file that is read cannot be replaced."""
    import threading
    monkeypatch.setattr(module, "RECORD_S", 0)
    p, over, read, broken = Progress(tmp_path, "r", every_s=1e9, sessions=1, before_s=0.0), threading.Event(), [], []

    def look():
        while not over.is_set():
            try:
                read.append(read_json(tmp_path / "progress.json")["done"])
            except Exception as e:  # noqa: BLE001
                broken.append(e)
    reader = threading.Thread(target=look)
    reader.start()
    for k in range(300):
        p.update("solve", k, Counter(solve=1))
    over.set(), reader.join()
    assert not broken and len(set(read)) > 10 and read == sorted(read) and not list(tmp_path.glob("*.new"))


def test_the_end_is_always_written(tmp_path, clock):
    p = Progress(tmp_path, "r", every_s=300, sessions=1, before_s=0.0)
    p.measures(4, "stations")
    p.end("done")
    assert json.loads((tmp_path / "progress.json").read_text())["state"] == "done"
    assert "100% (4 / 4 stations)" in (tmp_path / "summary.log").read_text()


def test_the_size_is_what_the_run_keeps(tmp_path, clock, monkeypatch):
    """The checkpoint goes at the end. It is told of only where the disk may not have room for it, and once."""
    free = [50e9]
    monkeypatch.setattr(module.shutil, "disk_usage", lambda _: SimpleNamespace(free=free[0]))
    for name, size in (("paths/A/0000000.npz", 3000), ("state/block_0_00001.npz", 2_000_000), ("scene/state.ply", 500)):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(bytes(size))
    p = Progress(tmp_path, "r", every_s=0, sessions=1, before_s=0.0)
    own = lambda: sum((tmp_path / name).stat().st_size for name in ("progress.json", "summary.log") if (tmp_path / name).exists())
    before = own()
    p.update("solve", 1, Counter(solve=9))
    record = json.loads((tmp_path / "progress.json").read_text())
    assert record["bytes"] == 3500 + before and record["warnings"] == []
    free[0] = 0.5e9
    p.update("solve", 2, Counter(solve=8))
    p.update("solve", 3, Counter(solve=7))
    last = (tmp_path / "summary.log").read_text().splitlines()[-1]
    assert last.count("the disk is nearly full") == 1 and "0.0 GB for its checkpoint" in last


def test_durations():
    assert [duration(s) for s in (12.4, 90, 1700, 12000)] == ["12 s", "2 min", "28 min", "3 h 20 min"]
