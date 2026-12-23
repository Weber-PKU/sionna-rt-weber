"""One writer per folder, across processes, and nothing left behind."""
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from sionna.rt.sim.data import exportlock
from sionna.rt.sim.data.exportlock import Busy, writing
from sionna.rt.sim.data.files import write_whole

HOLD = """import importlib.util, sys
spec = importlib.util.spec_from_file_location("lock", sys.argv[1]); lock = importlib.util.module_from_spec(spec); spec.loader.exec_module(lock)
with lock.writing(sys.argv[2], "run.lock"):
    print("in", flush=True); sys.stdin.readline()"""


def test_a_second_process_is_refused_and_a_killed_one_leaves_no_lock(tmp_path):
    folder = tmp_path / "run"
    other = subprocess.Popen([sys.executable, "-c", HOLD, exportlock.__file__, str(folder)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
    assert other.stdout.readline().strip() == "in"
    with pytest.raises(Busy, match=f"process {other.pid} on"):
        with writing(folder, "run.lock"):
            pass
    assert exportlock.holder(folder, "run.lock")["pid"] == other.pid and exportlock.holder(folder) is None          # locks go by their names
    other.kill(), other.wait()
    (folder / "half.npz.123-4.new").write_bytes(b"half")
    with writing(folder, "run.lock"):
        assert exportlock.holder(folder, "run.lock") and [f.name for f in folder.iterdir()] == ["run.lock"]
    assert not list(folder.iterdir())


def test_the_lock_is_given_back_when_the_work_fails(tmp_path):
    with pytest.raises(KeyError):
        with writing(tmp_path):
            raise KeyError
    with writing(tmp_path):
        pass


def test_two_writers_of_one_file_do_not_share_the_unfinished_one(tmp_path):
    """Both begin, then both end: the file is one of the two, never a mixture."""
    begun = threading.Barrier(2)

    def write(text):
        def slowly(f):
            f.write(text[:5]), f.flush(), begun.wait(10), f.write(text[5:])
        try:
            write_whole(tmp_path / "x", slowly)
        except PermissionError:                                        # Windows, if both replace it at the very same moment
            pass
    texts = [b"a" * 1000, b"b" * 1000]
    threads = [threading.Thread(target=write, args=(t,)) for t in texts]
    [t.start() for t in threads], [t.join() for t in threads]
    assert (tmp_path / "x").read_bytes() in texts and [f.name for f in Path(tmp_path).iterdir()] == ["x"]


def test_looking_keeps_nobody_from_writing(tmp_path, monkeypatch):
    """Whoever asks who writes a folder must not hold the lock while asking, not even for a moment."""
    monkeypatch.setattr(exportlock, "WAIT_S", 0)
    over, seen = threading.Event(), []

    def look():
        while not over.is_set():
            seen.append(exportlock.holder(tmp_path, "run.lock"))
    lookers = [threading.Thread(target=look) for _ in range(3)]
    [t.start() for t in lookers]
    try:
        for _ in range(300):
            with exportlock.writing(tmp_path, "run.lock"):
                assert exportlock.holder(tmp_path, "run.lock")["pid"] == os.getpid()
    finally:
        over.set()
        [t.join() for t in lookers]
    assert any(seen) and exportlock.holder(tmp_path, "run.lock") is None


def test_a_lock_that_is_held_for_a_moment_is_waited_for(tmp_path):
    first = exportlock.acquire(tmp_path, "run.lock")
    threading.Timer(0.15, first.close).start()
    with exportlock.writing(tmp_path, "run.lock"):
        pass
    begun, held = time.monotonic(), exportlock.acquire(tmp_path, "run.lock")
    assert exportlock.acquire(tmp_path, "run.lock") is None and time.monotonic() - begun < 5
    held.close()
