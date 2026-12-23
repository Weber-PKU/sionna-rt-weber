"""Processes that outlive whoever starts them, and ending exactly the ones that are meant.

A number does not name a process for good: it is given to another one some time after the first has ended. What names the process
of a run is the lock on its folder (data/exportlock.py), which the operating system takes back when the process ends. So a process
is ended only while it holds that lock, and through a handle, which never comes to mean another process.
"""
from __future__ import annotations

import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

from .data.exportlock import holder

PARENT = "SIM_PARENT"                   # in the environment of a process that must not outlive the one with this number
CLI = Path(__file__).resolve().parent / "cli.py"
WINDOWS = os.name == "nt"


class Elsewhere(RuntimeError):
    """The process runs on another computer, which shares this folder."""


def command(*words) -> list[str]:
    """A command of `sim` for a new process, with this Python and this copy of the engine."""
    return [sys.executable, *(["-s"] if sys.flags.no_user_site else []), str(CLI), *map(str, words)]


def start_alone(words: list[str], folder: Path, env: dict, log: Path) -> subprocess.Popen:
    """Start a process that goes on when this one, its terminal or its connection ends. What it prints goes to `log`."""
    how = {"start_new_session": True}
    if WINDOWS:                                                        # a console that nobody sees, which its own processes share
        how = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP}
    with open(log, "ab") as out:
        return subprocess.Popen(words, cwd=folder, env=env, stdin=subprocess.DEVNULL, stdout=out, stderr=out, close_fds=True, **how)


# ------------------------------------------------------------------------------------------------ ending the right one
def end_holder(folder: Path, lock: str, patience_s: float = 20) -> int | None:
    """End the process that holds this lock on `folder`, and wait until it is gone. Returns its number; None if nobody holds it."""
    until, ended = time.monotonic() + patience_s, None
    while (who := holder(folder, lock)) is not None:
        if who.get("host") not in (None, socket.gethostname()):
            raise Elsewhere(f"process {who.get('pid')} on the computer {who['host']} works on {folder}: stop it there")
        if who.get("pid") and who["pid"] != ended:
            ended = _end(who["pid"], lambda: holder(folder, lock) == who)
        if time.monotonic() > until:
            raise RuntimeError(f"process {who.get('pid')} works on {folder} and does not end")
        time.sleep(0.05)
    return ended


def _end(pid: int, still_meant) -> int | None:
    """End process `pid` if still_meant() holds once we have a handle on it. None if it was gone, or not the one that is meant."""
    if WINDOWS:
        import ctypes
        kernel, terminate = ctypes.WinDLL("kernel32", use_last_error=True), 0x0001
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.OpenProcess(terminate, False, pid))
        if not handle:
            return _refused(pid) if ctypes.get_last_error() == 5 else None
        try:
            return pid if still_meant() and kernel.TerminateProcess(handle, 1) else None
        finally:
            kernel.CloseHandle(handle)
    try:
        if not hasattr(os, "pidfd_open"):                              # macOS
            return os.kill(pid, signal.SIGKILL) or pid if still_meant() else None
        handle = os.pidfd_open(pid)
        try:
            return signal.pidfd_send_signal(handle, signal.SIGKILL) or pid if still_meant() else None
        finally:
            os.close(handle)
    except ProcessLookupError:
        return None
    except PermissionError:
        return _refused(pid)


def _refused(pid: int):
    raise PermissionError(f"process {pid} belongs to another user of this computer, and only they can end it")


# ------------------------------------------------------------------------------------------------ ending with the parent
def tied(env: dict) -> dict:
    """The environment for a process that is to end as soon as this one does."""
    return {**env, PARENT: str(os.getpid())}


def end_with_parent() -> None:
    """In a process that was started with tied(): from now on it ends when the one that started it does, however that ends."""
    parent = int(os.environ.pop(PARENT, 0))
    if not parent:
        return
    if WINDOWS:
        import ctypes
        kernel, wait = ctypes.WinDLL("kernel32"), 0x00100000
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(kernel.OpenProcess(wait, False, parent))
        gone = (lambda: kernel.WaitForSingleObject(handle, -1)) if handle else (lambda: None)
    else:
        if sys.platform == "linux":
            import ctypes
            ctypes.CDLL(None).prctl(1, signal.SIGKILL)                 # PR_SET_PDEATHSIG: the system does it, whatever we are busy with

        def gone():
            while os.getppid() == parent:
                time.sleep(1)
        if os.getppid() != parent:
            os._exit(1)
    threading.Thread(target=lambda: (gone(), os._exit(1)), daemon=True).start()
