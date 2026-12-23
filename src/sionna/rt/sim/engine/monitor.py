"""monitor.jsonl of a moving run: what its launches found and missed, one JSON line per check (docs: RUN_FORMAT)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from ..data.files import strict


class Monitor:
    def __init__(self, path: Path):
        self.path, self._file = path, None

    def write(self, **values) -> None:
        self._file.write(json.dumps(strict(values)) + "\n")

    def size(self) -> int:
        """Bytes so far: what a checkpoint keeps of the file."""
        self._file.flush()
        return self._file.tell()

    def cut(self, size: int) -> None:
        """Opens the file with only its first `size` bytes: the lines after a checkpoint are written again."""
        self.close()
        with open(self.path, "ab") as f:
            f.truncate(size)
        self._file = open(self.path, "a", encoding="utf-8", newline="\n")
        self._file.seek(0, 2)

    def close(self) -> None:
        if self._file is not None:
            self._file.close()


def share_per_link(link: np.ndarray, power: np.ndarray, part: np.ndarray) -> dict[int, float]:
    """{link: share of its power that lies on the paths `part`}."""
    links, row = np.unique(link, return_inverse=True)
    whole = np.bincount(row, power, len(links))
    return dict(zip(links.tolist(), (np.bincount(row, power * part, len(links)) / np.maximum(whole, 1e-300)).tolist()))
