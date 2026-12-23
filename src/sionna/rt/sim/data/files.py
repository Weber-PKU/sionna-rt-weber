"""Small helpers for the files of runs, exports and projects."""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from pathlib import Path

import numpy as np


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path, missing=None):
    """The content of a JSON file; `missing` if there is none."""
    path = Path(path)
    for k in range(20):
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return missing
        except PermissionError:                                      # Windows, at the moment when a writer replaces the file
            if k == 19 or os.name != "nt" or not path.is_file():
                raise
            time.sleep(0.01)


def with_extension(stem, extension: str) -> str:
    """The name of a file from its whole stem. Path.with_suffix would take a dot in the stem for the beginning of an extension, and
    two stems such as A.1_pass1 and A.2_pass1 would share one file."""
    return f"{stem}{extension}"


def is_file_name(name) -> bool:
    """Whether a name can be (part of) the name of a file or folder on every system: letters, digits, - _ and dots within it, and
    not one of the names that Windows keeps for devices."""
    plain = isinstance(name, str) and re.fullmatch(r"[A-Za-z0-9_-]([A-Za-z0-9._-]{0,62}[A-Za-z0-9_-])?", name)
    return bool(plain) and not re.fullmatch(r"(con|prn|aux|nul|com\d|lpt\d)(\..*)?", name, re.I)


def write_whole(path, write):
    """Write a file whole or not at all: write(file) fills a new one beside it, which then takes its place. A reader, or a
    crash, never meets half of it. The new one is named after this process and thread, so two writers never share it."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}-{threading.get_ident()}.new")
    try:
        with open(part, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        _replace(part, path)
    finally:
        part.unlink(missing_ok=True)


def write_arrays(path, arrays: dict, compressed: bool = True):
    """Write an .npz file, whole or not at all."""
    save = np.savez_compressed if compressed else np.savez
    write_whole(path, lambda f: save(f, **arrays))


def write_text(path, text: str):
    """Write a text file, whole or not at all."""
    write_whole(path, lambda f: f.write(text.encode("utf-8")))


def write_json(path, content):
    """Write a JSON file, whole or not at all."""
    write_whole(path, lambda f: f.write(json.dumps(strict(content), indent=1, ensure_ascii=False).encode("utf-8")))


def _replace(part: Path, path: Path):
    for k in range(20):                                              # Windows: a reader may hold the old file open
        try:
            return os.replace(part, path)
        except PermissionError:
            time.sleep(0.05 * (k + 1))
    os.replace(part, path)


def strict(x):
    """The same content as plain JSON: NumPy values become numbers and lists, NaN and infinity null, keys text."""
    if isinstance(x, dict):
        return {str(k): strict(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [strict(v) for v in x]
    if isinstance(x, np.ndarray):
        return strict(x.tolist())
    if isinstance(x, np.generic):
        x = x.item()
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return str(x) if isinstance(x, Path) else x


def now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S %z")
