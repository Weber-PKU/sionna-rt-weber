"""The memory of the graphics card: who holds it, and what to say when it does not suffice."""
from __future__ import annotations

import os
import subprocess
import threading
from collections import Counter

from ..data.fields import about


class CardFull(RuntimeError):
    """The graphics card has too little free memory. The message says so in plain words, with numbers and what to do."""


def is_short(error: BaseException | None) -> bool:
    """Whether an error of Dr.Jit or torch means that memory ran out. Dr.Jit may say so in the cause of the error only."""
    while error is not None:
        if "out of memory" in str(error).lower().replace("_", " "):                    # also CUDA_ERROR_OUT_OF_MEMORY
            return True
        error = error.__cause__ or error.__context__
    return False


def give_back() -> None:
    """Returns the memory that Dr.Jit keeps for later use to the card."""
    import drjit as dr
    dr.sync_thread()
    dr.flush_malloc_cache()


def held() -> dict | None:
    """Bytes on the card of this process: {total, free, mine, others}; None if nvidia-smi does not tell."""
    apps = {pid: (uuid, int(mib)) for pid, uuid, mib in _ask("pid,gpu_uuid,used_memory", "compute-apps") if mib.isdigit()}
    cards = {uuid: (int(t), int(f)) for uuid, t, f in _ask("uuid,memory.total,memory.free", "gpu") if t.isdigit() and f.isdigit()}
    mine = apps.get(str(os.getpid()))
    if mine is None or mine[0] not in cards:
        return None
    total, free = cards[mine[0]]
    return {k: v * 2 ** 20 for k, v in {"total": total, "free": free, "mine": mine[1], "others": total - free - mine[1]}.items()}


def _ask(columns: str, of: str) -> list[list[str]]:
    """The rows that nvidia-smi gives for these columns; whatever else it prints, such as a warning, is left out."""
    try:
        out = subprocess.run(["nvidia-smi", f"--query-{of}={columns}", "--format=csv,noheader,nounits"], capture_output=True,
                             text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = [line.split(", ") for line in out.stdout.splitlines()]
    return [row for row in rows if len(row) == columns.count(",") + 1]


def shortage(task: str, needs: float | None = None) -> CardFull:
    """The error to raise when `task` found no room. needs: bytes it would take, if known."""
    now, gb = held(), lambda b: f"{b / 1e9:.1f} GB"
    asked = f"{task} needs {'more memory' if needs is None else f'about {gb(needs)}'}"
    state = "than the graphics card has free" if now is None else (
        f"and the graphics card has {gb(now['free'])} free: this run holds {gb(now['mine'])}, other programs {gb(now['others'])}")
    return CardFull(about(f"{asked}, {state}. Wait until the other programs are done or choose another card (CUDA_VISIBLE_DEVICES). "
                          "Fewer rays per launch or fewer bounces along a path also need less.", "pass1.samples_per_src", "pass1.max_depth"))


class GpuPeak(threading.Thread):
    """Samples how much memory of a card these processes hold, once a second. mib: the most on any one card."""

    def __init__(self, pids: list[int]):
        super().__init__(daemon=True)
        self.mib, self.pids = 0, set(map(str, pids))
        self._over = threading.Event()

    def __enter__(self) -> "GpuPeak":
        self.start()
        return self

    def __exit__(self, *_):
        self._over.set()

    def run(self):
        while not self._over.wait(1.0):
            held = Counter()
            for pid, card, mib in _ask("pid,gpu_uuid,used_memory", "compute-apps"):
                if pid in self.pids and mib.isdigit():
                    held[card] += int(mib)
            self.mib = max(self.mib, *held.values(), 0)
