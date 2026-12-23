"""What an unfinished run needs to go on: a journal in <run>/state/.

state.json holds the small things and names the part files that belong to it. A checkpoint first writes new parts and then
replaces state.json, which is the one step that makes them count. A run killed at any moment so finds the state of its
last whole checkpoint; parts that state.json does not name are leftovers of a kill and are removed.
Parts are never changed, so a checkpoint costs what is new since the last one, not what the run holds.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np

from ..data.files import write_arrays, write_json


class Checkpoint:
    def __init__(self, folder: Path):
        self.folder = folder
        self._file = folder / "state.json"
        self.parts: list[str] = []            # of the last whole checkpoint, in the order they were written
        self._next = 0

    def load(self) -> tuple[dict, list[str]] | None:
        """(state, names of its parts in the order they were written), or None if there is nothing to go on from."""
        if not self._file.exists():
            return None
        record = json.loads(self._file.read_text(encoding="utf-8"))
        self.parts, self._next = record["parts"], record["next"]
        self._tidy()
        return record["state"], list(self.parts)

    def read(self, part: str) -> dict:
        with np.load(self.folder / part, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def save(self, state: dict, parts: dict[str, dict], obsolete=()) -> None:
        """Makes `state` the one to go on from. parts: {kind: arrays} to add, written as <kind>_<number>.npz;
        obsolete: names of earlier parts that this state does not need any more."""
        self.folder.mkdir(parents=True, exist_ok=True)
        for kind, arrays in parts.items():
            name = f"{kind}_{self._next:05d}.npz"
            write_arrays(self.folder / name, arrays, compressed=False)
            self.parts.append(name)
            self._next += 1
        gone = set(obsolete)
        self.parts = [p for p in self.parts if p not in gone]
        write_json(self._file, {"state": state, "parts": self.parts, "next": self._next})
        self._tidy()

    def clear(self) -> None:
        """The run is finished: its state is not part of the result."""
        shutil.rmtree(self.folder, ignore_errors=True)

    def _tidy(self):
        for file in self.folder.glob("*"):
            if file.name != self._file.name and file.name not in self.parts:
                file.unlink()
