"""What this computer has for a simulation: graphics cards, packages, and room on the disk."""
from __future__ import annotations

import shutil
import time
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from ..engine.memory import _ask

# What a run needs. Mitsuba and Dr.Jit must be exactly these (pyproject.toml): the ray tracer is made for them.
PACKAGES = {"mitsuba": "3.9.1", "drjit": "1.5.0", "numpy": None, "scipy": None, "torch": None, "PyYAML": None}
OLDEST_DRIVER = 570                     # older ones lack a function that every trace needs (LESSONS 40)
BUSY = 0.5                              # a card that works for more than this share of the time slows a run down


def gb(size: float) -> str:
    return f"{size / 1e9:.1f} GB" if size >= 1e8 else f"{size / 1e6:.0f} MB"


def cards(looks: int = 1) -> list[dict]:
    """[{index, uuid, name, driver, total, free, busy, programs: [{pid, bytes}]}]: every card, its memory in bytes, the share of time it works
    now, and who holds memory on it. Empty if nvidia-smi does not answer. looks: over how many moments the work is averaged, since a program
    that waits for the disk for a second looks idle."""
    programs = [(uuid, {"pid": int(pid), "bytes": int(mib) * 2 ** 20}) for pid, uuid, mib in _ask("pid,gpu_uuid,used_memory", "compute-apps") if mib.isdigit()]
    number, work = lambda x: int(x) if x.isdigit() else 0, {}
    for _ in range(looks - 1):
        for uuid, busy in _ask("uuid,utilization.gpu", "gpu"):
            work.setdefault(uuid, []).append(number(busy))
        time.sleep(0.2)
    return [{"index": int(i), "uuid": uuid, "name": name, "driver": driver, "total": number(total) * 2 ** 20, "free": number(free) * 2 ** 20,
             "busy": sum(all_ := [number(busy), *work.get(uuid, [])]) / len(all_) / 100, "programs": [p for at, p in programs if at == uuid]}
            for i, uuid, name, driver, total, free, busy in _ask("index,uuid,name,driver_version,memory.total,memory.free,utilization.gpu", "gpu")]


def lacking_packages() -> list[str]:
    """What this Python lacks for a run."""
    bad = []
    for name, wanted in PACKAGES.items():
        try:
            have = version(name)
        except PackageNotFoundError:
            bad.append(f"{name} is missing")
            continue
        if wanted and have != wanted:
            bad.append(f"{name} is {have}, and must be {wanted}")
    return bad


def free_bytes(folder: Path) -> int:
    """Room on the disk that holds a folder, which need not exist yet."""
    folder = folder.absolute()
    return shutil.disk_usage(next(d for d in (folder, *folder.parents) if d.exists())).free
