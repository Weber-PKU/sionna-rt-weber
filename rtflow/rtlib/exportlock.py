"""One writer per export folder: a lock the operating system holds for as long as the exporting process lives.

tools/track_export.py takes it before anything else and never gives it back; it is gone when the process ends, however it
ends. So whoever looks at a folder (another viewer, a restarted one, a second command) can tell an export that is running
from one that was cut off, and two processes never write the same files. Standard library only: it is taken before the
slow imports."""
from __future__ import annotations

import json
import os
import socket
from pathlib import Path

NAME = "export.lock"
_AT = 1 << 20                                       # the locked byte lies beyond the text, which stays readable


def _lock(f) -> bool:
    try:
        if os.name == "nt":
            import msvcrt
            f.seek(_AT)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError:
        return False


def acquire(folder):
    """The open lock file (keep it: closing it ends the lock), or None when another process is writing this folder."""
    f = open(Path(folder) / NAME, "a+b")
    if not _lock(f):
        f.close()
        return None
    f.seek(0); f.truncate()
    f.write(json.dumps({"pid": os.getpid(), "host": socket.gethostname()}).encode()); f.flush()
    return f


def holder(folder) -> dict | None:
    """{pid, host} of the process writing this folder now, or None."""
    p = Path(folder) / NAME
    try:
        f = open(p, "r+b")
    except OSError:
        return None
    with f:
        if _lock(f):                                # free: nobody writes (closing gives it back)
            return None
        f.seek(0)
        try:
            return json.loads(f.read(4096))
        except (OSError, ValueError):
            return {"pid": None, "host": None}
