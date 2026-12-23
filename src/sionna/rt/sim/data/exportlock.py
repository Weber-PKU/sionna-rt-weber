"""One writer per folder: a lock the operating system holds for as long as the writing process lives.

    with writing("runs/my_run", "run.lock"):          the only writer of this folder, or Busy
        ...

An export and a run take it before they write anything. It is gone when the process ends, however it ends. So whoever looks
at a folder (another viewer, a restarted one, a second command) can tell one that is being written from one that was cut off,
and two processes never write the same files. Standard library only: it is taken before the slow imports."""
from __future__ import annotations

import json
import os
import socket
import struct
import time
from contextlib import contextmanager
from pathlib import Path

NAME = "export.lock"
BUSY = 3                                            # exit code of a command that found the folder taken
_AT = 1 << 20                                       # the locked byte lies beyond the text, which stays readable
WAIT_S = 0.5                                        # that a writer waits for a lock: where one can only look by locking, a look takes it for a moment


class Busy(RuntimeError):
    """Another process is writing this folder."""


@contextmanager
def writing(folder, name: str = NAME, tidy: bool = True):
    """Makes this process the only writer of `folder` while the block runs; Busy names the process that already is. The folder is
    made if it is not there. The lock file is gone afterwards.

    tidy: remove half-written files (files.write_whole) that a killed process left. Not for a folder in which others have folders
    of their own to write, as the exports of a project."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    lock = acquire(folder, name)
    if lock is None:
        who = holder(folder, name) or {}
        raise Busy(f"another process is writing {folder} (process {who.get('pid')} on {who.get('host')})")
    try:
        for half in folder.rglob("*.new") if tidy else ():
            half.unlink(missing_ok=True)
        yield
    finally:
        if os.name != "nt":
            (folder / name).unlink(missing_ok=True)                # while it is still held; acquire() sees that it is gone
        lock.close()
        if os.name == "nt":                                        # here an open file cannot be removed
            try:
                (folder / name).unlink(missing_ok=True)
            except PermissionError:                                # the next writer has it already
                pass


def _lock(f) -> bool:
    """Take the lock of an open file, if it is free."""
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(_AT)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            if hasattr(fcntl, "F_OFD_SETLK"):                      # Linux: a lock of the open file, as flock is, which one can also ask about
                fcntl.fcntl(f.fileno(), fcntl.F_OFD_SETLK, _record(fcntl))
            else:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def _record(fcntl) -> bytes:
    """struct flock: a writer's lock on the whole file. On Linux."""
    return struct.pack("hhqqi4x", fcntl.F_WRLCK, os.SEEK_SET, 0, 0, 0)


def _held(f) -> bool:
    """Whether somebody holds the lock of an open file. Asked without taking it, except on systems that know no such question (macOS)."""
    if os.name == "nt":
        f.seek(_AT)
        try:
            f.read(1)                                               # beyond the end there is nothing to read, unless it is locked
            return False
        except OSError:
            return True
    import fcntl
    if hasattr(fcntl, "F_OFD_GETLK"):
        return struct.unpack("hhqqi4x", fcntl.fcntl(f.fileno(), fcntl.F_OFD_GETLK, _record(fcntl)))[0] != fcntl.F_UNLCK
    return not _lock(f)                                             # closing the file gives it back


def acquire(folder, name: str = NAME, wait_s: float | None = None):
    """The open lock file (keep it: closing it ends the lock), or None when another process is writing this folder. A lock that is held is tried
    again for wait_s, WAIT_S if it is left out."""
    path, until = Path(folder) / name, time.monotonic() + (WAIT_S if wait_s is None else wait_s)
    while True:
        f = open(path, "a+b")
        if not _lock(f):
            f.close()
            if time.monotonic() >= until:
                return None
            time.sleep(0.01)
            continue
        try:
            if os.path.samestat(os.fstat(f.fileno()), os.stat(path)):
                break
        except FileNotFoundError:
            pass
        f.close()                                                  # its last holder removed the file while we opened it: begin again
    f.seek(0); f.truncate()
    f.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode()); f.flush()
    return f


def holder(folder, name: str = NAME) -> dict | None:
    """{pid, host} of the process writing this folder now, or None."""
    p = Path(folder) / name
    try:
        f = open(p, "rb", buffering=0)              # reading is enough: whoever asks may not be allowed to write here
    except OSError:
        return None
    with f:
        if not _held(f):                            # free: nobody writes
            return None
        f.seek(0)
        try:
            return json.loads(f.read(4096))
        except (OSError, ValueError):
            return {"pid": None, "host": None}
